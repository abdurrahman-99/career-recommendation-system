"""Streamlit front end for the Career Recommendation System.

It uses the same agent, tools and memory as chat.py.
Run with:  streamlit run app.py
"""
import streamlit as st
from langchain.messages import HumanMessage

from agent import agent, memory, store
from memory import Context, clear_memories, get_memories

st.set_page_config(page_title="Career Recommendation System", page_icon="🎓")
st.title("🎓 Career Recommendation System")
st.caption("Tell me about your skills and interests, and I will suggest careers.")

# ---- Sidebar: who is chatting ----------------------------------------------
with st.sidebar:
    st.header("Student")
    user_id = st.text_input("Your name", value="student").strip().lower() or "student"
    st.caption("Each name has its own saved chats and memories.")

# One student can have many chats (threads). Memories are shared by all of them.
chat_key = f"chat_no_{user_id}"
st.session_state.setdefault(chat_key, 1)
thread_id = f"{user_id}-chat{st.session_state[chat_key]}"

with st.sidebar:
    st.write(f"Current chat: **{st.session_state[chat_key]}**")
    if st.button("New chat (I still remember you)"):
        st.session_state[chat_key] += 1
        st.rerun()
    if st.button("Clear this chat"):
        memory.delete_thread(thread_id)
        st.rerun()

config = {"configurable": {"thread_id": thread_id}}


# ---- Load the saved chat of this thread ------------------------------------
def load_history() -> list[tuple[str, str]]:
    """Return [(role, text), ...] for the saved chat. Tool steps are skipped."""
    state = agent.get_state(config)
    messages = state.values.get("messages", []) if state and state.values else []
    shown = []
    for m in messages:
        if m.additional_kwargs.get("lc_source") == "summarization":
            continue  # the automatic summary is not a real student message
        if m.type == "human":
            shown.append(("user", m.text))
        elif m.type == "ai" and m.text:
            shown.append(("assistant", m.text))
    return shown


history = load_history()
if not history:
    with st.chat_message("assistant"):
        st.write("Hi! I am your career advisor. What subjects or activities do you enjoy?")
for role, text in history:
    with st.chat_message(role):
        st.write(text)


# ---- Stream one answer -------------------------------------------------------
def stream_reply(user_text: str, status):
    """Yield the model's text as it is written. Tool calls and results are
    written into the `status` box LIVE, while the agent is working."""
    inputs = {"messages": [HumanMessage(user_text)]}  # only the NEW message
    for chunk in agent.stream(
        inputs,
        config,
        context=Context(user_id=user_id),
        stream_mode=["updates", "messages"],
        version="v2",
    ):
        if chunk["type"] == "messages":
            token, metadata = chunk["data"]
            if metadata.get("langgraph_node") == "model" and token.text:
                yield token.text
        elif chunk["type"] == "updates":
            for node, update in chunk["data"].items():
                if not isinstance(update, dict) or "messages" not in update:
                    continue
                msg = update["messages"][-1]
                if node == "model" and getattr(msg, "tool_calls", None):
                    for call in msg.tool_calls:
                        status.write(f"Calling tool **{call['name']}** with `{call['args']}`")
                elif node == "tools":
                    result = str(msg.content)
                    short = result if len(result) <= 300 else result[:300] + " ..."
                    status.write(f"Tool **{msg.name}** returned:")
                    status.code(short, language=None)


# ---- Chat box ---------------------------------------------------------------
user_text = st.chat_input("Type your message here...")
if user_text:
    with st.chat_message("user"):
        st.write(user_text)
    with st.chat_message("assistant"):
        status = st.status("Agent is working...", expanded=True)
        st.write_stream(stream_reply(user_text, status))
        status.update(label="Agent steps (click to open)", state="complete", expanded=False)

# ---- Sidebar: what the agent remembers (drawn last so it is up to date) ----
with st.sidebar:
    st.divider()
    st.subheader("What I remember about you")
    facts = get_memories(store, user_id)
    if facts:
        for key, fact in facts:
            st.write(f"**{key}:** {fact}")
    else:
        st.caption("Nothing saved yet.")
    if facts and st.button("Forget everything about me"):
        clear_memories(store, user_id)
        st.rerun()
