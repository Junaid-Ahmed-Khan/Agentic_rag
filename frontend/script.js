// ============================================================
// Megabot frontend - with sign-in (JWT access + refresh tokens)
// ============================================================
//
// How sign-in works here:
//   - The ACCESS token (short-lived) is kept in a variable, in memory.
//   - The REFRESH token (long-lived) is kept in localStorage so you stay
//     signed in after reloading the page.
//   - Every request sends the access token. When it expires, the server
//     answers 401, we swap the refresh token for a new pair, and retry.
//   - Chat history lives on the server, per user.

// Address of your FastAPI backend
const API_URL = "http://localhost:8000";

const REFRESH_KEY = "megabotRefreshToken";

// ---------- Grab the elements we need from the page ----------
const loadingPage = document.getElementById("loadingPage");
const loginPage = document.getElementById("loginPage");
const signupPage = document.getElementById("signupPage");
const welcomePage = document.getElementById("welcomePage");
const chatPage = document.getElementById("chatPage");

const loginForm = document.getElementById("loginForm");
const emailInput = document.getElementById("emailInput");
const passwordInput = document.getElementById("passwordInput");
const loginError = document.getElementById("loginError");
const loginNotice = document.getElementById("loginNotice");
const loginBtn = document.getElementById("loginBtn");
const showSignupBtn = document.getElementById("showSignupBtn");

const signupForm = document.getElementById("signupForm");
const signupName = document.getElementById("signupName");
const signupEmail = document.getElementById("signupEmail");
const signupPassword = document.getElementById("signupPassword");
const signupConfirm = document.getElementById("signupConfirm");
const signupError = document.getElementById("signupError");
const signupBtn = document.getElementById("signupBtn");
const showLoginBtn = document.getElementById("showLoginBtn");

const getStartedBtn = document.getElementById("getStartedBtn");

const sidebar = document.getElementById("sidebar");
const menuBtn = document.getElementById("menuBtn");
const newChatBtn = document.getElementById("newChatBtn");
const historyList = document.getElementById("historyList");

const uploadBtn = document.getElementById("uploadBtn");
const uploadLabel = document.getElementById("uploadLabel");
const uploadHint = document.getElementById("uploadHint");
const fileInput = document.getElementById("fileInput");

const userAvatar = document.getElementById("userAvatar");
const userName = document.getElementById("userName");
const userEmail = document.getElementById("userEmail");
const logoutBtn = document.getElementById("logoutBtn");

const messagesBox = document.getElementById("messages");
const emptyState = document.getElementById("emptyState");
const chatForm = document.getElementById("chatForm");
const questionInput = document.getElementById("questionInput");
const sendBtn = document.getElementById("sendBtn");

const webSearchBtn = document.getElementById("webSearchBtn");
const wikiBadge = document.getElementById("wikiBadge");

// ---------- Data ----------
let accessToken = null;   // lives only in memory
let currentUser = null;   // { email, name }

let chats = [];           // [ { id, title } ] - loaded from the server
let currentChat = null;   // { id, title } or null for a brand new chat

let webSearchOn = false;  // is the Wikipedia Search switch on?

let refreshPromise = null; // makes sure only ONE refresh runs at a time


// ============================================================
// Small helpers
// ============================================================

// Show one page and hide the others
function showPage(page) {
  for (const p of [loadingPage, loginPage, signupPage, welcomePage, chatPage]) {
    p.classList.add("hidden");
  }
  page.classList.remove("hidden");
}

// A new random id for a chat
function newId() {
  if (window.crypto && crypto.randomUUID) {
    return crypto.randomUUID();
  }
  return "c" + Date.now().toString(36) + Math.random().toString(36).slice(2);
}

// Gets the error message the server sent (or a fallback)
async function readError(response, fallback) {
  try {
    const data = await response.json();
    if (typeof data.detail === "string") {
      return data.detail;
    }
  } catch (error) {
    // the response had no JSON body
  }
  return fallback;
}

function showLoginError(message) {
  loginNotice.classList.add("hidden");
  loginError.textContent = message;
  loginError.classList.remove("hidden");
}

// A green message on the sign-in page (e.g. "Account created")
function showLoginNotice(message) {
  loginError.classList.add("hidden");
  loginNotice.textContent = message;
  loginNotice.classList.remove("hidden");
}

function showSignupError(message) {
  signupError.textContent = message;
  signupError.classList.remove("hidden");
}


// ============================================================
// Session handling (tokens)
// ============================================================

function saveSession(data) {
  accessToken = data.access_token;
  currentUser = data.user;
  // The server gives us a NEW refresh token every time. Always keep the latest.
  localStorage.setItem(REFRESH_KEY, data.refresh_token);
}

function clearSession() {
  accessToken = null;
  currentUser = null;
  localStorage.removeItem(REFRESH_KEY);
}

// Trades the refresh token for a new access token + new refresh token
async function doRefresh() {
  const token = localStorage.getItem(REFRESH_KEY);

  // No token, or the server rejected it: the session is over
  const expired = new Error("Session expired");
  expired.sessionExpired = true;

  if (!token) {
    throw expired;
  }

  const response = await fetch(API_URL + "/auth/refresh", {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({ refresh_token: token })
  });

  if (response.status === 401) {
    throw expired;
  }
  if (!response.ok) {
    throw new Error("Could not refresh the session (server error).");
  }

  saveSession(await response.json());
}

// If several requests fail at once, they all share ONE refresh call.
// (Refresh tokens are single-use, so two refreshes at once would break.)
function refreshTokens() {
  if (!refreshPromise) {
    refreshPromise = doRefresh().finally(function () {
      refreshPromise = null;
    });
  }
  return refreshPromise;
}

// Like fetch(), but adds the access token and handles expiry for us
async function apiFetch(path, options) {
  options = options || {};

  function send() {
    const headers = Object.assign({}, options.headers);
    if (accessToken) {
      headers["Authorization"] = "Bearer " + accessToken;
    }
    return fetch(API_URL + path, Object.assign({}, options, { headers: headers }));
  }

  let response = await send();

  if (response.status === 401) {
    // The access token probably expired. Get a new one and try again.
    try {
      await refreshTokens();
    } catch (error) {
      if (error.sessionExpired) {
        forceLogout("Your session expired. Please sign in again.");
      }
      throw error;
    }

    response = await send();

    if (response.status === 401) {
      forceLogout("Your session expired. Please sign in again.");
      const expired = new Error("Session expired");
      expired.sessionExpired = true;
      throw expired;
    }
  }

  return response;
}

// Wipes everything about the signed-in user from the screen
function endSession() {
  clearSession();
  chats = [];
  startNewChat();
  emailInput.value = "";
  passwordInput.value = "";
}

// Sends the user back to the sign-in page
function forceLogout(message) {
  endSession();
  showPage(loginPage);
  if (message) {
    showLoginError(message);
  }
}

async function logout() {
  const token = localStorage.getItem(REFRESH_KEY);

  // Tell the server to cancel this session (ignore errors)
  if (token) {
    try {
      await fetch(API_URL + "/auth/logout", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ refresh_token: token })
      });
    } catch (error) {
      // offline - we still sign out locally below
    }
  }

  endSession();
  loginError.classList.add("hidden");
  showPage(loginPage);
}

function fillUserInfo() {
  if (!currentUser) {
    return;
  }
  userName.textContent = currentUser.name;
  userEmail.textContent = currentUser.email;
  userAvatar.textContent = currentUser.name.charAt(0).toUpperCase();
}


// ============================================================
// Chat history (loaded from the server)
// ============================================================

async function loadChats() {
  try {
    const response = await apiFetch("/chats");
    chats = response.ok ? await response.json() : [];
  } catch (error) {
    chats = [];
  }
}

function renderHistory() {
  historyList.innerHTML = "";

  // the server already sends the newest chat first
  for (const chat of chats) {
    const item = document.createElement("li");
    item.className = "history-item";
    if (currentChat && currentChat.id === chat.id) {
      item.classList.add("active");
    }

    const title = document.createElement("span");
    title.textContent = chat.title;

    const deleteBtn = document.createElement("button");
    deleteBtn.className = "delete-btn";
    deleteBtn.textContent = "×";

    // click on the item -> open that chat
    item.addEventListener("click", function () {
      openChat(chat.id);
    });

    // click on × -> delete that chat
    deleteBtn.addEventListener("click", function (event) {
      event.stopPropagation(); // don't also open the chat
      deleteChat(chat.id);
    });

    item.appendChild(title);
    item.appendChild(deleteBtn);
    historyList.appendChild(item);
  }
}

// Puts a chat at the top of the history list
function moveChatToTop(chat) {
  chats = chats.filter(function (c) {
    return c.id !== chat.id;
  });
  chats.unshift({ id: chat.id, title: chat.title });
  renderHistory();
}

async function openChat(id) {
  try {
    const response = await apiFetch("/chats/" + encodeURIComponent(id));
    if (!response.ok) {
      throw new Error(await readError(response, "Could not open this chat."));
    }

    const chat = await response.json();
    currentChat = { id: chat.id, title: chat.title };

    // clear the screen and draw the saved messages
    if (finishTyping) {
      finishTyping();
    }
    messagesBox.innerHTML = "";
    for (const message of chat.messages) {
      drawMessage(message.role, message.content);
    }

    renderHistory();
    sidebar.classList.remove("open");

  } catch (error) {
    if (!error.sessionExpired) {
      alert(error.message);
    }
  }
}

async function deleteChat(id) {
  try {
    const response = await apiFetch("/chats/" + encodeURIComponent(id), {
      method: "DELETE"
    });
    if (!response.ok) {
      throw new Error(await readError(response, "Could not delete this chat."));
    }

    chats = chats.filter(function (chat) {
      return chat.id !== id;
    });

    if (currentChat && currentChat.id === id) {
      startNewChat();
    } else {
      renderHistory();
    }

  } catch (error) {
    if (!error.sessionExpired) {
      alert(error.message);
    }
  }
}

function startNewChat() {
  currentChat = null;
  if (finishTyping) {
    finishTyping();
  }
  messagesBox.innerHTML = "";
  messagesBox.appendChild(emptyState); // show the floating bot again
  renderHistory();
  sidebar.classList.remove("open");
}


// ============================================================
// Showing messages (formatted answers + typing animation)
// ============================================================

// Answers from Gemini are written in Markdown (**bold**, lists, tables...).
// "marked" turns that into HTML and "DOMPurify" removes anything unsafe.
if (window.marked) {
  marked.setOptions({ gfm: true, breaks: true });
}

if (window.DOMPurify) {
  // Links inside answers open in a new tab
  DOMPurify.addHook("afterSanitizeAttributes", function (node) {
    if (node.tagName === "A") {
      node.setAttribute("target", "_blank");
      node.setAttribute("rel", "noopener noreferrer");
    }
  });
}

// People who turned animations off in their system get no typing effect
const reduceMotion = window.matchMedia("(prefers-reduced-motion: reduce)").matches;

// Call this to instantly finish the answer that is being typed (if any)
let finishTyping = null;

function escapeHtml(text) {
  return text
    .replace(/&/g, "&amp;")
    .replace(/</g, "&lt;")
    .replace(/>/g, "&gt;");
}

// Markdown text -> safe HTML
function renderMarkdown(text) {
  if (window.marked && window.DOMPurify) {
    // Images are not allowed in answers: the browser would fetch whatever
    // address the text contains, which could be used to leak information.
    return DOMPurify.sanitize(marked.parse(text), {
      FORBID_TAGS: ["img", "picture", "source", "style"]
    });
  }
  // The libraries did not load: show plain text instead
  return escapeHtml(text).replace(/\n/g, "<br>");
}

function scrollToBottom() {
  messagesBox.scrollTop = messagesBox.scrollHeight;
}

function removeEmptyState() {
  if (emptyState.parentNode === messagesBox) {
    messagesBox.removeChild(emptyState); // hide the welcome bot
  }
}

// Adds a "Copy" button to every code block in an answer
function addCopyButtons(bubble) {
  for (const pre of bubble.querySelectorAll("pre")) {
    const button = document.createElement("button");
    button.type = "button";
    button.className = "copy-btn";
    button.textContent = "Copy";

    button.addEventListener("click", function () {
      const code = pre.querySelector("code") || pre;
      navigator.clipboard.writeText(code.innerText).then(function () {
        button.textContent = "Copied!";
        setTimeout(function () {
          button.textContent = "Copy";
        }, 1500);
      }).catch(function () {
        button.textContent = "Failed";
      });
    });

    pre.appendChild(button);
  }
}

// Shows the complete, final answer in a bubble
function showFullAnswer(bubble, text) {
  bubble.classList.remove("typing");
  bubble.innerHTML = renderMarkdown(text);
  addCopyButtons(bubble);
}

// Puts the blinking cursor at the very end of the text typed so far
// (inside the last list item / paragraph, not on a line of its own)
function placeCursor(bubble) {
  let target = bubble;
  while (target.lastElementChild) {
    target = target.lastElementChild;
  }

  const cursor = document.createElement("span");
  cursor.className = "cursor";
  target.appendChild(cursor);
}

// Types the answer out a few characters at a time.
// (Click the answer to skip the animation.)
function typeOut(bubble, text) {
  if (finishTyping) {
    finishTyping(); // finish the previous answer first
  }

  const total = text.length;
  const step = Math.max(3, Math.ceil(total / 120)); // long answers still take ~2.5s
  let shown = 0;
  let timer = null;

  bubble.classList.add("typing");

  function finish() {
    clearInterval(timer);
    bubble.removeEventListener("click", finish);
    finishTyping = null;
    showFullAnswer(bubble, text);
    if (bubble.isConnected) {
      scrollToBottom();
    }
  }

  finishTyping = finish;
  bubble.addEventListener("click", finish);

  timer = setInterval(function () {
    shown = Math.min(total, shown + step);

    // only follow the text down if the reader is already at the bottom
    const atBottom =
      messagesBox.scrollHeight - messagesBox.scrollTop - messagesBox.clientHeight < 80;

    bubble.innerHTML = renderMarkdown(text.slice(0, shown));
    placeCursor(bubble);

    if (atBottom) {
      scrollToBottom();
    }
    if (shown >= total) {
      finish();
    }
  }, 20);
}

// Copies the bot drawing (the <symbol id="bot"> in index.html) into every
// <svg class="bot">, so CSS can animate the head, arms and eyes separately.
function hydrateBots(root) {
  const template = document.getElementById("bot");
  if (!template) {
    return;
  }
  for (const svg of root.querySelectorAll("svg.bot")) {
    if (svg.dataset.ready) {
      continue;
    }
    // big + medium robots become real 3D (bot3d.js); tiny badges stay flat SVG
    if (!svg.classList.contains("tiny") && window.Bot3D) {
      window.Bot3D.replace(svg);
      continue;
    }
    svg.setAttribute("viewBox", "0 0 200 220");
    svg.innerHTML = "";
    for (const child of template.children) {
      svg.appendChild(child.cloneNode(true));
    }
    svg.dataset.ready = "1";
  }
}

// Builds a row for the bot: small bot badge + an empty bubble
function makeBotRow() {
  removeEmptyState();

  const row = document.createElement("div");
  row.className = "row bot";
  row.innerHTML =
    '<div class="avatar-bot"><svg class="bot tiny"><use href="#bot"></use></svg></div>';
  hydrateBots(row);

  const bubble = document.createElement("div");
  bubble.className = "message bot";
  row.appendChild(bubble);

  return { row: row, bubble: bubble };
}

// Puts one message on the screen and returns its row.
// animate = true makes a bot answer type itself out.
function drawMessage(role, text, animate) {
  removeEmptyState();

  let row;

  if (role === "bot") {
    const parts = makeBotRow();
    row = parts.row;
    messagesBox.appendChild(row);

    if (animate && !reduceMotion) {
      typeOut(parts.bubble, text);
    } else {
      showFullAnswer(parts.bubble, text);
    }

  } else {
    row = document.createElement("div");
    row.className = "row user";

    const bubble = document.createElement("div");
    bubble.className = "message user";
    bubble.textContent = text;   // plain text: never treated as HTML
    row.appendChild(bubble);

    messagesBox.appendChild(row);
  }

  scrollToBottom();
  return row;
}

// Three bouncing dots: "Megabot is thinking"
function drawTyping() {
  const parts = makeBotRow();
  parts.bubble.innerHTML = '<span class="dots"><i></i><i></i><i></i></span>';
  messagesBox.appendChild(parts.row);
  scrollToBottom();
  return parts.row;
}

// A small grey status line from the bot (e.g. while uploading)
function drawStatus(text) {
  const parts = makeBotRow();
  parts.bubble.classList.add("status");
  parts.bubble.textContent = text;
  messagesBox.appendChild(parts.row);
  scrollToBottom();
  return parts.row;
}


// ============================================================
// Sending a question to the backend
// ============================================================

async function sendQuestion(question) {
  // First message of a new chat? Give it an id (the server saves it).
  if (currentChat === null) {
    currentChat = { id: newId(), title: question.slice(0, 30) };
  }

  drawMessage("user", question);

  // three bouncing dots while we wait for the answer
  const thinking = drawTyping();
  sendBtn.disabled = true;

  try {
    const response = await apiFetch("/askMegabot", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({
        question: question,
        thread_id: currentChat.id,
        allow_web_search: webSearchOn
      })
    });

    if (!response.ok) {
      throw new Error(await readError(response, "Server error " + response.status));
    }

    const data = await response.json();

    thinking.remove();
    drawMessage("bot", data.answer, true);   // true = type the answer out
    moveChatToTop(currentChat);

  } catch (error) {
    thinking.remove();
    // (if the session expired we are already back on the sign-in page)
    if (!error.sessionExpired) {
      drawMessage("bot", "Sorry, something went wrong: " + error.message);
    }
  }

  sendBtn.disabled = false;
  questionInput.focus();
}


// ============================================================
// Uploading documents
// ============================================================

async function uploadFiles(fileList) {
  // Keep only PDF files
  const pdfFiles = [...fileList].filter(function (file) {
    return file.name.toLowerCase().endsWith(".pdf");
  });

  if (pdfFiles.length === 0) {
    drawMessage("bot", "Please choose PDF files only.");
    return;
  }

  const formData = new FormData();
  for (const file of pdfFiles) {
    formData.append("files", file);
  }

  // Show a loading state on the button
  uploadBtn.disabled = true;
  uploadLabel.textContent = "Uploading...";
  uploadHint.textContent = "Please wait";

  const notice = drawStatus("Uploading " + pdfFiles.length + " file(s)...");

  try {
    const response = await apiFetch("/uploadDocuments", {
      method: "POST",
      body: formData
    });

    if (!response.ok) {
      throw new Error(await readError(response, "Server error " + response.status));
    }

    const result = await response.json();

    // Build a short report: what worked, what was skipped, what failed
    let report = "";
    if (result.uploaded.length > 0) {
      report += "Uploaded: " + result.uploaded.join(", ") + ". You can ask me about them now!\n";
    }
    if (result.skipped.length > 0) {
      report += "Skipped: " + result.skipped.join(", ") + "\n";
    }
    if (result.failed.length > 0) {
      report += "Failed: " + result.failed.join(", ") + "\n";
    }

    notice.remove();
    drawMessage("bot", report.trim());

  } catch (error) {
    notice.remove();
    if (!error.sessionExpired) {
      drawMessage("bot", "Upload failed: " + error.message);
    }
  }

  // Put the button back to normal
  uploadBtn.disabled = false;
  uploadLabel.textContent = "Upload Documents";
  uploadHint.textContent = "PDF files • click or drag here";
}


// ============================================================
// Sign in
// ============================================================

loginForm.addEventListener("submit", async function (event) {
  event.preventDefault();

  loginError.classList.add("hidden");
  loginNotice.classList.add("hidden");
  loginBtn.disabled = true;
  loginBtn.textContent = "Signing in...";

  try {
    const response = await fetch(API_URL + "/auth/login", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({
        email: emailInput.value.trim(),
        password: passwordInput.value
      })
    });

    if (!response.ok) {
      throw new Error(await readError(response, "Sign in failed."));
    }

    saveSession(await response.json());
    passwordInput.value = "";

    await loadChats();   // get this user's chat history ready
    fillUserInfo();
    showPage(welcomePage);   // after sign-in: welcome page

  } catch (error) {
    if (error instanceof TypeError) {
      showLoginError("Cannot reach the server. Is the backend running?");
    } else {
      showLoginError(error.message);
    }
  }

  loginBtn.disabled = false;
  loginBtn.textContent = "Sign In";
});

logoutBtn.addEventListener("click", logout);


// ============================================================
// Sign up
// ============================================================

// Switch between the sign-in and sign-up pages
showSignupBtn.addEventListener("click", function () {
  loginError.classList.add("hidden");
  loginNotice.classList.add("hidden");
  signupError.classList.add("hidden");
  showPage(signupPage);
  signupName.focus();
});

showLoginBtn.addEventListener("click", function () {
  signupError.classList.add("hidden");
  showPage(loginPage);
});

signupForm.addEventListener("submit", async function (event) {
  event.preventDefault();

  signupError.classList.add("hidden");

  const name = signupName.value.trim();
  const email = signupEmail.value.trim();

  // Check the easy things here so the user gets instant feedback
  if (name === "") {
    showSignupError("Please enter your name.");
    return;
  }
  if (signupPassword.value.length < 8) {
    showSignupError("Password must be at least 8 characters.");
    return;
  }
  if (signupPassword.value !== signupConfirm.value) {
    showSignupError("The two passwords do not match.");
    return;
  }

  signupBtn.disabled = true;
  signupBtn.textContent = "Creating account...";

  try {
    const response = await fetch(API_URL + "/auth/signup", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({
        name: name,
        email: email,
        password: signupPassword.value
      })
    });

    if (!response.ok) {
      throw new Error(await readError(response, "Could not create the account."));
    }

    // Success: clear the form and send the user to sign in
    signupForm.reset();
    emailInput.value = email;
    passwordInput.value = "";
    showPage(loginPage);
    showLoginNotice("Account created! Sign in to continue.");
    passwordInput.focus();

  } catch (error) {
    if (error instanceof TypeError) {
      showSignupError("Cannot reach the server. Is the backend running?");
    } else {
      showSignupError(error.message);
    }
  }

  signupBtn.disabled = false;
  signupBtn.textContent = "Create Account";
});


// ============================================================
// Button + form events
// ============================================================

// Welcome page -> chat page
getStartedBtn.addEventListener("click", function () {
  showPage(chatPage);
  renderHistory();
  questionInput.focus();
});

// Send button
chatForm.addEventListener("submit", function (event) {
  event.preventDefault(); // stop the page from reloading

  const question = questionInput.value.trim();
  if (question === "" || sendBtn.disabled) {
    return;
  }

  questionInput.value = "";
  questionInput.style.height = "auto"; // shrink the box back
  sendQuestion(question);
});

// Enter sends the message, Shift+Enter makes a new line
questionInput.addEventListener("keydown", function (event) {
  if (event.key === "Enter" && !event.shiftKey) {
    event.preventDefault();
    chatForm.requestSubmit();
  }
});

// Make the text box grow as you type
questionInput.addEventListener("input", function () {
  questionInput.style.height = "auto";
  questionInput.style.height = Math.min(questionInput.scrollHeight, 150) + "px";
});

// Suggestion buttons (the orange pills) send their text as a question
for (const chip of document.querySelectorAll(".chip")) {
  chip.addEventListener("click", function () {
    if (!sendBtn.disabled) {
      sendQuestion(chip.textContent);
    }
  });
}

// Wikipedia Search ON/OFF switch
webSearchBtn.addEventListener("click", function () {
  webSearchOn = !webSearchOn;
  webSearchBtn.classList.toggle("on", webSearchOn);
  wikiBadge.textContent = webSearchOn ? "ON" : "OFF";
});

// New chat button
newChatBtn.addEventListener("click", startNewChat);

// Upload button opens the file picker
uploadBtn.addEventListener("click", function () {
  fileInput.click();
});

// When files are chosen, upload them
fileInput.addEventListener("change", function () {
  if (fileInput.files.length > 0) {
    uploadFiles(fileInput.files);
    fileInput.value = ""; // reset so the same file can be chosen again
  }
});

// Drag and drop files onto the upload button
uploadBtn.addEventListener("dragover", function (event) {
  event.preventDefault();
  uploadBtn.classList.add("dragging");
});

uploadBtn.addEventListener("dragleave", function () {
  uploadBtn.classList.remove("dragging");
});

uploadBtn.addEventListener("drop", function (event) {
  event.preventDefault();
  uploadBtn.classList.remove("dragging");
  if (event.dataTransfer.files.length > 0) {
    uploadFiles(event.dataTransfer.files);
  }
});

// Menu button (phones only) opens/closes the sidebar
menuBtn.addEventListener("click", function () {
  sidebar.classList.toggle("open");
});

// Three more ways to close the sidebar on phones:

// 1. the ✕ button inside the sidebar
document.getElementById("closeSidebarBtn").addEventListener("click", function () {
  sidebar.classList.remove("open");
});

// 2. tapping the dark area outside the sidebar
document.getElementById("backdrop").addEventListener("click", function () {
  sidebar.classList.remove("open");
});

// 3. pressing the Escape key
document.addEventListener("keydown", function (event) {
  if (event.key === "Escape") {
    sidebar.classList.remove("open");
  }
});


// ============================================================
// Start-up: are we already signed in?
// ============================================================

async function init() {
  // Old versions kept chat history in this browser for everyone.
  // History now lives on the server per user, so remove the old copy.
  localStorage.removeItem("megabotChats");

  if (!localStorage.getItem(REFRESH_KEY)) {
    showPage(loginPage);
    return;
  }

  try {
    await refreshTokens();   // restore the session from the saved refresh token
    await loadChats();
    fillUserInfo();
    showPage(chatPage);      // already signed in: go straight to the chat
    renderHistory();

  } catch (error) {
    if (error.sessionExpired) {
      clearSession();
    } else {
      showLoginError("Cannot reach the server. Please try again in a moment.");
    }
    showPage(loginPage);
  }
}

hydrateBots(document);
init();