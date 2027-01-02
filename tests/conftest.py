import os

# Tests must never send traces to LangSmith: slow, needs network, and clutters the real project.
os.environ["LANGSMITH_TRACING"] = "false"
