"""Chat with the docs from the terminal. Conversations persist in Postgres by thread id.

  uv run chat                          # new conversation, interactive
  uv run chat --thread demo            # continue (or start) the conversation "demo"
  uv run chat --thread demo "what about phone?"   # one message, then exit
"""

import argparse
import time
import uuid

from langgraph.checkpoint.postgres import PostgresSaver

from support_rag.config import settings
from support_rag.graph import ask, build


def show(state: dict, seconds: float) -> None:
    print(f"\n{state['messages'][-1].content}\n")
    flags = [f for f in ("is_follow_up", "topic_shift") if state.get(f)]
    top = state["hits"][0]["score"] if state.get("hits") else None
    print(f"  [route: {state.get('route')} | searched: \"{state.get('question')}\" | "
          f"top score: {top} | {' '.join(flags) or 'new question'} | {seconds:.1f}s]\n")


def main() -> None:
    ap = argparse.ArgumentParser(description="Ask the Supabase docs.")
    ap.add_argument("message", nargs="?", help="send one message and exit")
    ap.add_argument("--thread", default=None, help="conversation id (default: a new one)")
    args = ap.parse_args()
    thread = args.thread or uuid.uuid4().hex[:8]

    with PostgresSaver.from_conn_string(settings.database_url) as checkpointer:
        checkpointer.setup()  # creates LangGraph's checkpoint tables once; no-op afterwards
        graph = build(checkpointer)
        print(f"thread: {thread}  (model: {settings.chat_model})")
        messages = [args.message] if args.message else iter(lambda: input("you> ").strip(), "exit")
        for msg in messages:
            if not msg:
                continue
            t = time.monotonic()
            show(ask(graph, msg, thread), time.monotonic() - t)


if __name__ == "__main__":
    main()
