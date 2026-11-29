"""
Megabot authentication
======================

- Sign-up saves users (with a salted, hashed password) in the database.
- Sign-in only works for users that exist in the database.
- Short-lived JWT access tokens.
- Long-lived JWT refresh tokens with ROTATION: every refresh returns a
  brand-new refresh token and the old one stops working.
- Reuse detection: if an old (already used) refresh token is shown again,
  we assume it was stolen and revoke the whole session ("token family").
"""
import base64
import hashlib
import hmac
import os
import re
import secrets
import threading
import time
import uuid
from datetime import datetime, timedelta, timezone
from typing import Optional

import jwt
from dotenv import load_dotenv
from fastapi import APIRouter, Depends, HTTPException
from fastapi.security import HTTPAuthorizationCredentials, HTTPBearer
from pydantic import BaseModel, Field

from database import create_user, db, get_user_by_email, get_user_by_id, now_ts

load_dotenv()


# ============================================================
# 1. SETTINGS
# ============================================================

JWT_ALGORITHM = "HS256"
ACCESS_TOKEN_MINUTES = int(os.getenv("ACCESS_TOKEN_MINUTES", "15"))
REFRESH_TOKEN_DAYS = int(os.getenv("REFRESH_TOKEN_DAYS", "7"))

JWT_SECRET = os.getenv("JWT_SECRET")
if not JWT_SECRET:
    # Fine for local testing, but everyone is signed out on every restart.
    JWT_SECRET = secrets.token_urlsafe(48)
    print(
        "[WARNING] JWT_SECRET is not set. Using a temporary random secret. "
        "Add JWT_SECRET to your .env file."
    )

# Login throttling: too many wrong passwords locks the email for a while.
MAX_FAILED_LOGINS = 5
LOCKOUT_SECONDS = 300

# Sign-up rules
NAME_MAX_LENGTH = 50
PASSWORD_MIN_LENGTH = 8
PASSWORD_MAX_LENGTH = 128
EMAIL_PATTERN = re.compile(r"^[^@\s]+@[^@\s]+\.[^@\s]+$")


# ============================================================
# 2. PASSWORD HASHING
# ============================================================
# Passwords are NEVER stored. We store a salted scrypt hash instead,
# written as:  scrypt$N$r$p$salt$hash
# Keeping the settings inside the string means we can make the hashing
# stronger later and old passwords still work.

SCRYPT_N = 2 ** 15
SCRYPT_R = 8
SCRYPT_P = 1
SCRYPT_MAX_MEMORY = 128 * 1024 * 1024


def hash_password(password: str) -> str:
    salt = secrets.token_bytes(16)   # a different salt for every user
    digest = hashlib.scrypt(
        password.encode(),
        salt=salt,
        n=SCRYPT_N,
        r=SCRYPT_R,
        p=SCRYPT_P,
        maxmem=SCRYPT_MAX_MEMORY,
        dklen=32,
    )
    return "scrypt${}${}${}${}${}".format(
        SCRYPT_N,
        SCRYPT_R,
        SCRYPT_P,
        base64.b64encode(salt).decode(),
        base64.b64encode(digest).decode(),
    )


def verify_password(password: str, stored_hash: str) -> bool:
    try:
        scheme, n, r, p, salt_b64, hash_b64 = stored_hash.split("$")
        if scheme != "scrypt":
            return False

        expected = base64.b64decode(hash_b64)
        actual = hashlib.scrypt(
            password.encode(),
            salt=base64.b64decode(salt_b64),
            n=int(n),
            r=int(r),
            p=int(p),
            maxmem=SCRYPT_MAX_MEMORY,
            dklen=len(expected),
        )
    except (ValueError, TypeError):
        return False

    # compare_digest takes the same time however many characters match.
    return hmac.compare_digest(actual, expected)


# A fake hash, used so that a login for an unknown email takes the same
# time as a real one (otherwise response time reveals which emails exist).
DUMMY_HASH = hash_password("not-a-real-password")


def authenticate(email: str, password: str) -> Optional[dict]:
    """Return the user if the email + password match the database."""
    user = get_user_by_email(email)

    stored_hash = user["password_hash"] if user else DUMMY_HASH
    password_ok = verify_password(password, stored_hash)

    if user is not None and password_ok:
        return {"id": user["id"], "name": user["name"], "email": user["email"]}
    return None


# ============================================================
# 3. LOGIN THROTTLING
# ============================================================

_failed_logins = {}
_failed_lock = threading.Lock()


def check_throttle(email: str):
    now = time.time()
    with _failed_lock:
        recent = [t for t in _failed_logins.get(email, []) if now - t < LOCKOUT_SECONDS]
        _failed_logins[email] = recent

        if len(recent) >= MAX_FAILED_LOGINS:
            wait = int(LOCKOUT_SECONDS - (now - recent[0])) + 1
            raise HTTPException(
                status_code=429,
                detail=f"Too many failed attempts. Try again in {wait} seconds.",
                headers={"Retry-After": str(wait)},
            )


def record_failure(email: str):
    with _failed_lock:
        _failed_logins.setdefault(email, []).append(time.time())


def clear_failures(email: str):
    with _failed_lock:
        _failed_logins.pop(email, None)


# ============================================================
# 4. TOKENS
# ============================================================

def unauthorized(message: str) -> HTTPException:
    return HTTPException(
        status_code=401,
        detail=message,
        headers={"WWW-Authenticate": "Bearer"},
    )


def create_access_token(user: dict) -> str:
    now = datetime.now(timezone.utc)
    payload = {
        "sub": user["id"],
        "email": user["email"],
        "type": "access",
        "jti": str(uuid.uuid4()),
        "iat": now,
        "exp": now + timedelta(minutes=ACCESS_TOKEN_MINUTES),
    }
    return jwt.encode(payload, JWT_SECRET, algorithm=JWT_ALGORITHM)


def create_refresh_token(conn, user_id: str, family_id: str) -> str:
    """Create a refresh token and remember it in the database."""
    now = datetime.now(timezone.utc)
    expires = now + timedelta(days=REFRESH_TOKEN_DAYS)
    jti = str(uuid.uuid4())

    conn.execute(
        "INSERT INTO refresh_tokens (jti, user_id, family_id, expires_at) "
        "VALUES (?, ?, ?, ?)",
        (jti, user_id, family_id, int(expires.timestamp())),
    )

    payload = {
        "sub": user_id,
        "type": "refresh",
        "jti": jti,
        "fid": family_id,   # the "session" this token belongs to
        "iat": now,
        "exp": expires,
    }
    return jwt.encode(payload, JWT_SECRET, algorithm=JWT_ALGORITHM)


def issue_tokens(conn, user: dict, family_id: Optional[str] = None) -> dict:
    """A new login starts a new family; a refresh keeps the same family."""
    family_id = family_id or str(uuid.uuid4())

    return {
        "access_token": create_access_token(user),
        "refresh_token": create_refresh_token(conn, user["id"], family_id),
        "token_type": "bearer",
        "expires_in": ACCESS_TOKEN_MINUTES * 60,
        "user": {"email": user["email"], "name": user["name"]},
    }


# ============================================================
# 5. PROTECTING ENDPOINTS
# ============================================================

bearer_scheme = HTTPBearer(auto_error=False)


def get_current_user(
    credentials: Optional[HTTPAuthorizationCredentials] = Depends(bearer_scheme),
) -> dict:
    """Add `user = Depends(get_current_user)` to any endpoint to protect it."""
    if credentials is None:
        raise unauthorized("Not authenticated")

    try:
        payload = jwt.decode(
            credentials.credentials,
            JWT_SECRET,
            algorithms=[JWT_ALGORITHM],
            options={"require": ["exp", "sub"]},
        )
    except jwt.ExpiredSignatureError:
        raise unauthorized("Access token expired")
    except jwt.InvalidTokenError:
        raise unauthorized("Invalid access token")

    # A refresh token must not be usable as an access token.
    if payload.get("type") != "access":
        raise unauthorized("Invalid token type")

    # The user must still exist in the database.
    user = get_user_by_id(payload["sub"])
    if user is None:
        raise unauthorized("User not found")

    return user


# ============================================================
# 6. AUTH ENDPOINTS
# ============================================================

router = APIRouter(prefix="/auth", tags=["auth"])


class SignupRequest(BaseModel):
    name: str = Field(..., max_length=200)
    email: str = Field(..., max_length=254)
    password: str = Field(..., max_length=PASSWORD_MAX_LENGTH)


class LoginRequest(BaseModel):
    email: str = Field(..., max_length=254)
    password: str = Field(..., max_length=PASSWORD_MAX_LENGTH)


class RefreshRequest(BaseModel):
    refresh_token: str


@router.post("/signup", status_code=201)
def signup(body: SignupRequest):
    """Create an account. The user then signs in with it."""
    name = " ".join(body.name.split())   # trims and collapses extra spaces
    email = body.email.strip().lower()

    if not 1 <= len(name) <= NAME_MAX_LENGTH:
        raise HTTPException(
            status_code=400,
            detail=f"Name must be 1 to {NAME_MAX_LENGTH} characters.",
        )

    if not EMAIL_PATTERN.match(email):
        raise HTTPException(status_code=400, detail="Please enter a valid email address.")

    if len(body.password) < PASSWORD_MIN_LENGTH:
        raise HTTPException(
            status_code=400,
            detail=f"Password must be at least {PASSWORD_MIN_LENGTH} characters.",
        )

    user = create_user(name, email, hash_password(body.password))
    if user is None:
        raise HTTPException(
            status_code=409,
            detail="An account with this email already exists.",
        )

    return {"message": "Account created. You can sign in now."}


@router.post("/login")
def login(body: LoginRequest):
    email = body.email.strip().lower()

    check_throttle(email)

    user = authenticate(email, body.password)
    if user is None:
        record_failure(email)
        # Same message for "wrong email" and "wrong password".
        raise HTTPException(status_code=401, detail="Invalid email or password")

    clear_failures(email)

    with db() as conn:
        # Housekeeping: forget refresh tokens that have expired anyway.
        conn.execute("DELETE FROM refresh_tokens WHERE expires_at < ?", (now_ts(),))
        return issue_tokens(conn, user)


@router.post("/refresh")
def refresh(body: RefreshRequest):
    """Swap a refresh token for a new access token AND a new refresh token."""
    try:
        payload = jwt.decode(
            body.refresh_token,
            JWT_SECRET,
            algorithms=[JWT_ALGORITHM],
            options={"require": ["exp", "sub", "jti"]},
        )
    except jwt.ExpiredSignatureError:
        raise unauthorized("Session expired. Please sign in again.")
    except jwt.InvalidTokenError:
        raise unauthorized("Invalid refresh token")

    family_id = payload.get("fid")
    user = get_user_by_id(payload["sub"])

    if payload.get("type") != "refresh" or not family_id or user is None:
        raise unauthorized("Invalid refresh token")

    jti = payload["jti"]
    tokens = None
    known_but_dead = False

    with db() as conn:
        # Atomically "use up" the token. This only succeeds if it has not
        # been used before and the session has not been revoked.
        cursor = conn.execute(
            "UPDATE refresh_tokens SET used = 1 "
            "WHERE jti = ? AND used = 0 AND revoked = 0",
            (jti,),
        )

        if cursor.rowcount == 1:
            tokens = issue_tokens(conn, user, family_id)
        else:
            row = conn.execute(
                "SELECT jti FROM refresh_tokens WHERE jti = ?", (jti,)
            ).fetchone()

            if row is not None:
                # A token we issued earlier is being replayed: possible
                # theft. Kill every token in this session.
                conn.execute(
                    "UPDATE refresh_tokens SET revoked = 1 WHERE family_id = ?",
                    (family_id,),
                )
                known_but_dead = True

    if tokens is not None:
        return tokens

    if known_but_dead:
        raise unauthorized("Session is no longer valid. Please sign in again.")

    raise unauthorized("Invalid refresh token")


@router.post("/logout")
def logout(body: RefreshRequest):
    """End the session by revoking every refresh token in its family."""
    try:
        payload = jwt.decode(
            body.refresh_token,
            JWT_SECRET,
            algorithms=[JWT_ALGORITHM],
            options={"verify_exp": False},   # expired tokens can still log out
        )
    except jwt.InvalidTokenError:
        return {"ok": True}

    family_id = payload.get("fid")
    if payload.get("type") == "refresh" and family_id:
        with db() as conn:
            conn.execute(
                "UPDATE refresh_tokens SET revoked = 1 WHERE family_id = ?",
                (family_id,),
            )

    return {"ok": True}


@router.get("/me")
def me(user: dict = Depends(get_current_user)):
    return {"email": user["email"], "name": user["name"]}