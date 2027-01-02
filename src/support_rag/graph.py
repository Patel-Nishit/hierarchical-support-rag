"""Phase 4: the question-answering pipeline as a LangGraph state machine.

    rewrite ──> retrieve ──┬── top score >= min ──> answer ──┬── grounded ──> END
                           │                                 └── not grounded ──┐
                           └── top score <  min ─────────────────────────────> clarify ──> END

- rewrite:  follow-up -> standalone question, spelling fixed, topic shift detected (1 LLM call)
- retrieve: our hybrid search + rerank + parent expansion (no LLM)
- answer:   LLM answers ONLY from numbered sources and cites them; it may say "not answerable"
- clarify:  no LLM: out-of-scope notice, or "did you mean…" built from the closest doc sections

Guardrail, two layers: a reranker-score gate before the LLM, then the LLM's own
answerable flag plus citation validation after it. Memory: LangGraph's Postgres
checkpointer keeps each conversation (thread_id) in the same database as the chunks.
"""

from typing import Annotated, TypedDict

from langchain_core.messages import AIMessage, AnyMessage, HumanMessage
from langgraph.graph import END, START, StateGraph
from langgraph.graph.message import add_messages
from pydantic import BaseModel, Field

from support_rag.config import settings
from support_rag.retrieve import search

SOURCE_CHARS = 1800  # per source sent to the LLM: hit's node + start of its parent


class State(TypedDict, total=False):
    messages: Annotated[list[AnyMessage], add_messages]  # add_messages appends instead of replacing
    question: str  # standalone version of the latest user message
    is_follow_up: bool
    topic_shift: bool
    hits: list[dict]
    on_topic: bool
    route: str  # answer | clarify | out_of_scope | llm_unavailable
    sources: list[dict]  # what the final answer cites
    contexts: list[str]  # the exact source blocks the answer model read (for evals and traces)


# ---------- LLM structured outputs ----------

class Rewrite(BaseModel):
    standalone_question: str = Field(description="The user's latest message rewritten to make sense without the chat history, typos fixed")
    is_follow_up: bool = Field(description="True if the latest message depends on earlier messages")
    topic_shift: bool = Field(description="True if the latest message changes to an unrelated topic")
    on_topic: bool = Field(description="True if it is a question about Supabase or something Supabase docs cover "
                                       "(Postgres, auth, storage, APIs, deployment). False for other products or chit-chat")


class Answer(BaseModel):
    answerable: bool = Field(description="False if the sources do not contain the answer")
    answer: str = Field(description="Answer using only the sources, with [n] markers after the facts they support")
    citations: list[int] = Field(description="Numbers of the sources actually used")


REWRITE_PROMPT = """You prepare questions for a search over the Supabase documentation.

Chat history (oldest first):
{history}

Latest user message: {message}

Rewrite the latest message as one standalone search question. Resolve words like "it", "that" or
"what about phone?" using the history. Fix spelling. Keep product names and error codes exactly.
Keep it short: don't add words the user didn't mean, such as "Supabase" (every document is about Supabase)."""

ANSWER_PROMPT = """You are a Supabase support assistant. Answer the question using ONLY the numbered sources.

Rules:
- Every fact must come from the sources. Put [n] after each fact, n = the source number.
- If the sources do not answer the question, set answerable to false. Do not guess.
- Be brief and practical: steps, settings names and code from the sources are good.

Question: {question}

Sources:
{sources}"""


def llm():
    from langchain_google_genai import ChatGoogleGenerativeAI

    return ChatGoogleGenerativeAI(model=settings.chat_model, google_api_key=settings.gemini_api_key,
                                  temperature=0, max_retries=2, timeout=60)


# ---------- nodes ----------

def rewrite(state: State) -> State:
    # A new turn starts clean: hits/sources saved from the previous turn must not leak into this one.
    return {**_rewrite(state), "hits": [], "sources": [], "contexts": []}


def _rewrite(state: State) -> State:
    message = state["messages"][-1].content
    history = state["messages"][:-1][-settings.history_turns:]
    if not history:  # first message: still worth fixing typos, but skip the call for very short input
        if len(message.split()) < 3:
            return {"question": message, "is_follow_up": False, "topic_shift": False, "on_topic": True}
    text = "\n".join(f"{m.type}: {m.content[:400]}" for m in history) or "(none)"
    try:
        out = llm().with_structured_output(Rewrite).invoke(REWRITE_PROMPT.format(history=text, message=message))
        return {"question": out.standalone_question or message, "is_follow_up": out.is_follow_up,
                "topic_shift": out.topic_shift, "on_topic": out.on_topic}
    except Exception as e:  # quota or outage: search with the raw message rather than fail the turn
        print(f"rewrite skipped ({type(e).__name__}); using the message as-is")
        return {"question": message, "is_follow_up": False, "topic_shift": False, "on_topic": True}


def retrieve(state: State) -> State:
    hits = search(state["question"], k=5)
    return {"hits": [{
        "score": round(h.score, 3), "level": h.level, "url": h.metadata["url"],
        "heading_path": h.metadata["heading_path"], "text": h.text,
        "context": h.context, "parent_context": h.parent_context,
    } for h in hits]}


def route_after_rewrite(state: State) -> str:
    # Off-topic needs no search: "reset my Gmail password" matches Supabase's reset docs word for word.
    return "retrieve" if state.get("on_topic", True) else "clarify"


def route_after_retrieve(state: State) -> str:
    hits = state["hits"]
    return "answer" if hits and hits[0]["score"] >= settings.min_answer_score else "clarify"


def source_blocks(hits: list[dict]) -> list[str]:
    blocks = []
    for i, h in enumerate(hits, 1):
        body = h["context"]
        if h["parent_context"] and len(body) < SOURCE_CHARS // 2:  # small hit: add its parent for context
            body += "\n\n(Surrounding section)\n" + h["parent_context"]
        blocks.append(f"[{i}] {' > '.join(h['heading_path'])}\n{body[:SOURCE_CHARS]}")
    return blocks


def answer(state: State) -> State:
    hits = [h for h in state["hits"] if h["score"] >= settings.min_answer_score] or state["hits"][:1]
    blocks = source_blocks(hits)
    try:
        out = llm().with_structured_output(Answer).invoke(
            ANSWER_PROMPT.format(question=state["question"], sources="\n\n".join(blocks)))
    except Exception as e:  # LLM down or out of quota: still useful, show the best docs
        print(f"answer skipped ({type(e).__name__})")
        links = "\n".join(f"- {' > '.join(h['heading_path'])}: {h['url']}" for h in hits[:3])
        msg = f"I can't write an answer right now, but these docs match your question best:\n{links}"
        return {"route": "llm_unavailable", "sources": hits[:3], "contexts": blocks, "messages": [AIMessage(msg)]}

    cited = sorted({n for n in out.citations if 1 <= n <= len(hits)})  # drop invented source numbers
    if not out.answerable or not cited:
        return {"route": "clarify", "contexts": blocks}  # guardrail layer 2: the LLM could not ground an answer
    sources = [hits[n - 1] for n in cited]
    refs = "\n".join(f"[{n}] {' > '.join(hits[n - 1]['heading_path'])}: {hits[n - 1]['url']}" for n in cited)
    return {"route": "answer", "sources": sources, "contexts": blocks,
            "messages": [AIMessage(f"{out.answer.strip()}\n\nSources:\n{refs}")]}


def route_after_answer(state: State) -> str:
    return "clarify" if state.get("route") == "clarify" else END


def clarify(state: State) -> State:
    hits = state.get("hits") or []
    top = hits[0]["score"] if hits else -99.0
    if not state.get("on_topic", True) or top < settings.out_of_scope_score:
        msg = ("I can only help with questions about Supabase, and I couldn't find anything about that in the docs. "
               "Could you rephrase it as a Supabase question?")
        return {"route": "out_of_scope", "sources": [], "messages": [AIMessage(msg)]}
    seen, options = set(), []
    for h in hits:  # distinct doc sections closest to the question, as "did you mean" options
        label = " > ".join(h["heading_path"][:2])
        if label not in seen:
            seen.add(label)
            options.append(f"- {label} ({h['url']})")
        if len(options) == 3:
            break
    msg = ("I couldn't find a confident answer to that in the Supabase docs. Did you mean one of these?\n"
           + "\n".join(options)
           + "\n\nIf not, tell me a bit more: which feature you're using and the exact error message, if any.")
    return {"route": "clarify", "sources": [], "messages": [AIMessage(msg)]}


def build(checkpointer=None):
    g = StateGraph(State)
    g.add_node("rewrite", rewrite)
    g.add_node("retrieve", retrieve)
    g.add_node("answer", answer)
    g.add_node("clarify", clarify)
    g.add_edge(START, "rewrite")
    g.add_conditional_edges("rewrite", route_after_rewrite, ["retrieve", "clarify"])
    g.add_conditional_edges("retrieve", route_after_retrieve, ["answer", "clarify"])
    g.add_conditional_edges("answer", route_after_answer, ["clarify", END])
    g.add_edge("clarify", END)
    return g.compile(checkpointer=checkpointer)


def ask(graph, message: str, thread_id: str) -> State:
    return graph.invoke(
        {"messages": [HumanMessage(message)]},
        config={"configurable": {"thread_id": thread_id}, "run_name": "support_chat",
                "metadata": {"thread_id": thread_id, "chat_model": settings.chat_model}},
    )
