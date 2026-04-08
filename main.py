import argparse
from langchain_core.messages import HumanMessage
from src.agents.full_agent.graph import full_agent


def run_agent(query: str, thread_id: str = "1"):
    """
    Runs the full research agent pipeline.
    """
    config = {"configurable": {"thread_id": thread_id}}

    result = full_agent.invoke(
        {"messages": [HumanMessage(content=query)]},
        config=config
    )

    return result


def main():
    parser = argparse.ArgumentParser(description="Deep Researcher Agent CLI")

    parser.add_argument(
        "--query",
        type=str,
        required=True,
        help="Research query to run"
    )

    parser.add_argument(
        "--thread_id",
        type=str,
        default="1",
        help="Thread ID for memory tracking"
    )

    args = parser.parse_args()

    result = run_agent(args.query, args.thread_id)

    # Print final output nicely
    print("\n" + "=" * 80)
    print("🧠 FINAL OUTPUT")
    print("=" * 80 + "\n")

    if "messages" in result:
        for msg in result["messages"]:
            print(msg.content)
            print("\n" + "-" * 80 + "\n")
    else:
        print(result)


if __name__ == "__main__":
    main()