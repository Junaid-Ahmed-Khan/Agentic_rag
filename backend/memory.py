"""
Short-term memory helpers for Megabot
=====================================

Two jobs:
1. Rebuild the agent's memory from the saved chat (SQLite) after the
   server restarts. The agent's own memory lives in RAM and is wiped on
   restart, but the chat is still saved in the database.
2. Keep only the most recent messages when talking to Gemini, so very
   long chats don't keep getting slower and more expensive.
"""
from langchain_core.messages import AIMessage, HumanMessage


def to_langchain_messages(rows):
    """Turn saved rows ({role, content}) into LangChain messages."""
    messages = []
    for row in rows:
        if row["role"] == "user":
            messages.append(HumanMessage(content=row["content"]))
        elif row["role"] == "bot":
            messages.append(AIMessage(content=row["content"]))
    return messages


def trim_history(messages, limit):
    """
    Return the last `limit` messages, adjusted so the list starts with a
    user message (Gemini needs that, and a tool result must never appear
    without the AI message that asked for it).

    This only changes what is SENT to the model. The full conversation is
    still stored.
    """
    if len(messages) <= limit:
        return messages

    window = messages[-limit:]
    for i, message in enumerate(window):
        if isinstance(message, HumanMessage):
            return window[i:]

    # The window holds no user message (one huge tool-using turn):
    # start from the most recent user message instead.
    for i in range(len(messages) - 1, -1, -1):
        if isinstance(messages[i], HumanMessage):
            return messages[i:]

    return messages