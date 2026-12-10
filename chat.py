from langchain.messages import HumanMessage

from agent import agent


def ask(user_input: str, thread_id: str) -> None:
    """Send one message and print the answer as it is written."""
    config = {"configurable": {"thread_id": thread_id}}
    inputs = {"messages": [HumanMessage(user_input)]}  # only the NEW message

    print("Advisor: ", end="", flush=True)
    for chunk in agent.stream(
        inputs, config, stream_mode=["updates", "messages"], version="v2"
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
    print("Commands: /switch (change student), /exit (quit)\n")
    thread_id = input("Who is chatting? ").strip() or "student"

    while True:
        user_input = input(f"\n{thread_id}: ").strip()
        if not user_input:
            continue
        if user_input == "/exit":
            break
        if user_input == "/switch":
            thread_id = input("Who is chatting now? ").strip() or "student"
            continue
        ask(user_input, thread_id)


if __name__ == "__main__":
    main()
