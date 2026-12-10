"""Streamlit front end for the Career Recommendation System.

It uses the same agent, tools and memory as chat.py.
Run with:  streamlit run app.py
"""
import streamlit as st
from langchain.messages import HumanMessage

from agent import agent, memory

st.set_page_config(page_title="Career Recommendation System", page_icon="🎓")
st.title("🎓 Career Recommendation System")
st.caption("Tell me about your skills and interests, and I will suggest careers.")

# ---- Sidebar: who is chatting (thread id) ---------------------------------
with st.sidebar:
    st.header("Student")
    thread_id = st.text_input("Your name", value="student").strip() or "student"
    st.caption("Each name has its own saved chat.")
    if st.button("Clear this chat"):
        memory.delete_thread(thread_id)
        st.rerun()

config = {"configurable": {"thread_id": thread_id}}


# ---- Load the saved chat of this student ----------------------------------
def load_history() -> list[tuple[str, str]]:
    """Return [(role, text), ...] for the saved chat. Tool steps are skipped."""
    state = agent.get_state(config)
    messages = state.values.get("messages", []) if state and state.values else []
    shown = []
    for m in messages:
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


# ---- Stream one answer ------------------------------------------------------
def stream_reply(user_text: str, steps: list[str]):
    """Yield the model's text as it is written; collect tool steps in `steps`."""
    inputs = {"messages": [HumanMessage(user_text)]}  # only the NEW message
    for chunk in agent.stream(
        inputs, config, stream_mode=["updates", "messages"], version="v2"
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
                        steps.append(f"Asked for tool: {call['name']}({call['args']})")
                elif node == "tools":
                    steps.append(f"Tool {msg.name} returned a result")


# ---- Chat box ---------------------------------------------------------------
user_text = st.chat_input("Type your message here...")
if user_text:
    with st.chat_message("user"):
        st.write(user_text)
    steps: list[str] = []
    with st.chat_message("assistant"):
        st.write_stream(stream_reply(user_text, steps))
        if steps:
            with st.expander("Steps the agent took"):
                for s in steps:
                    st.write(s)
