from langchain.messages import HumanMessage

from agent import agent, store
from memory import Context, clear_memories, get_memories


def ask(user_input: str, user_id: str, thread_id: str) -> None:
    """Send one message and print the answer as it is written."""
    config = {"configurable": {"thread_id": thread_id}}
    inputs = {"messages": [HumanMessage(user_input)]}  # only the NEW message

    print("Advisor: ", end="", flush=True)
    for chunk in agent.stream(
        inputs,
        config,
        context=Context(user_id=user_id),
        stream_mode=["updates", "messages"],
        version="v2",
    ):
        if chunk["type"] == "messages":
            # typing effect: print the text of the model's tokens
            token, metadata = chunk["data"]
            if metadata.get("langgraph_node") == "model" and token.text:
                print(token.text, end="", flush=True)

        elif chunk["type"] == "updates":
            # show the steps: which tool was asked for and what it returned
            for node, update in chunk["data"].items():
                if not isinstance(update, dict) or "messages" not in update:
                    continue
                msg = update["messages"][-1]
                if node == "model" and getattr(msg, "tool_calls", None):
                    for call in msg.tool_calls:
                        print(f"\n  [model asks for] {call['name']}({call['args']})")
                elif node == "tools":
                    print(f"  [tool {msg.name} returned]")
                    print("Advisor: ", end="", flush=True)
    print()


def main() -> None:
    print("Career Recommendation System")
    print("Commands: /new (new chat, same student), /switch (other student),")
    print("          /memory (what I remember), /forget (delete memories), /exit\n")

    user_id = input("Who is chatting? ").strip().lower() or "student"
    chat_no = 1

    while True:
        user_input = input(f"\n{user_id}: ").strip()
        if not user_input:
            continue
        if user_input == "/exit":
            break
        if user_input == "/new":
            chat_no += 1
            print(f"(new chat started, I still remember {user_id})")
            continue
        if user_input == "/switch":
            user_id = input("Who is chatting now? ").strip().lower() or "student"
            chat_no = 1
            continue
        if user_input == "/memory":
            facts = get_memories(store, user_id)
            print("\n".join(f"  {k}: {v}" for k, v in facts) or "  (nothing saved yet)")
            continue
        if user_input == "/forget":
            clear_memories(store, user_id)
            print("(all memories deleted)")
            continue
        ask(user_input, user_id, f"{user_id}-chat{chat_no}")


if __name__ == "__main__":
    main()
