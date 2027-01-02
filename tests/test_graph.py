from types import SimpleNamespace

import pytest
from langgraph.checkpoint.memory import InMemorySaver

from support_rag import graph as g


class FakeLLM:
    """Returns canned structured outputs and records every prompt it was sent."""

    def __init__(self, rewrite=None, answer=None, fail=False):
        self.outputs = {g.Rewrite: rewrite, g.Answer: answer}
        self.prompts, self.fail = [], fail

    def with_structured_output(self, schema):
        def invoke(prompt):
            self.prompts.append(prompt)
            if self.fail and schema is g.Answer:
                raise RuntimeError("429 RESOURCE_EXHAUSTED")
            return self.outputs[schema]
        return SimpleNamespace(invoke=invoke)


def hit(score, heading="Auth > Passwords"):
    return SimpleNamespace(score=score, level="subsection", text="Reset it in the dashboard.",
                           context="Reset it in the dashboard.", parent_context="",
                           metadata={"url": "https://x/" + heading, "heading_path": heading.split(" > ")})


@pytest.fixture
def run(monkeypatch):
    def _run(*messages, scores=(5.0,), **llm_kwargs):
        fake = FakeLLM(**llm_kwargs)
        monkeypatch.setattr(g, "llm", lambda: fake)
        monkeypatch.setattr(g, "search", lambda q, k=5: [hit(s, f"Page{i} > Section{i}") for i, s in enumerate(scores)])
        app = g.build(InMemorySaver())
        state = None
        for m in messages:
            state = g.ask(app, m, thread_id="t1")
        return state, fake
    return _run


REWRITE = g.Rewrite(standalone_question="how do I reset a password", is_follow_up=False, topic_shift=False, on_topic=True)


def test_grounded_answer_keeps_only_real_citations(run):
    ans = g.Answer(answerable=True, answer="Use the dashboard [1].", citations=[1, 7])  # 7 does not exist
    state, _ = run("how do i reset my pasword", rewrite=REWRITE, answer=ans)
    assert state["route"] == "answer"
    assert len(state["sources"]) == 1
    assert "Sources:\n[1] Page0 > Section0" in state["messages"][-1].content


def test_low_score_asks_to_clarify_without_calling_answer_llm(run):
    state, fake = run("it doesn't work", scores=(0.5, -1.0), rewrite=REWRITE)
    assert state["route"] == "clarify"
    assert "Did you mean one of these?" in state["messages"][-1].content
    assert not any("numbered sources" in p for p in fake.prompts)  # guardrail 1: no answer call


def test_off_topic_is_out_of_scope(run):
    state, _ = run("how do I bake sourdough bread", scores=(-11.0,), rewrite=REWRITE)
    assert state["route"] == "out_of_scope"


def test_llm_says_not_answerable_then_clarify(run):
    ans = g.Answer(answerable=False, answer="", citations=[])
    state, _ = run("configure DynamoDB global tables", scores=(2.2,), rewrite=REWRITE, answer=ans)
    assert state["route"] == "clarify"  # guardrail 2


def test_answer_llm_down_falls_back_to_links(run):
    state, _ = run("how do i reset my password", rewrite=REWRITE, fail=True)
    assert state["route"] == "llm_unavailable"
    assert "https://x/Page0 > Section0" in state["messages"][-1].content


def test_follow_up_sees_history(run):
    ans = g.Answer(answerable=True, answer="Done [1].", citations=[1])
    state, fake = run("how do I reset a password by email", "what about phone?", rewrite=REWRITE, answer=ans)
    last_rewrite = [p for p in fake.prompts if "standalone search question" in p][-1]
    assert "reset a password by email" in last_rewrite  # turn 1 is in the history of turn 2
    assert len(state["messages"]) == 4  # human, ai, human, ai kept by the checkpointer


def test_off_topic_flag_skips_search(run, monkeypatch):
    off = g.Rewrite(standalone_question="how do I reset my Gmail password", is_follow_up=False, topic_shift=False, on_topic=False)
    state, fake = run("how do I reset my Gmail password", scores=(5.8,), rewrite=off)
    assert state["route"] == "out_of_scope"
    assert not state.get("hits")  # never searched, so a high score on Supabase's reset docs can't leak through
