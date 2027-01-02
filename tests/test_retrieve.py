import json
from types import SimpleNamespace

from support_rag import rerank as rr
from support_rag.retrieve import Hit, identifiers, rrf


def hit(id: str, text: str = "") -> Hit:
    return Hit(id=id, node_id=id, parent_id=None, level="section", text=text, embed_text=text, metadata={})


def test_rrf_rewards_agreement():
    # "b" is 2nd in both lists; "a" is 1st in one list only. Agreement wins.
    fused = rrf({"vector": [hit("a"), hit("b")], "keyword": [hit("c"), hit("b")]})
    assert [h.id for h in fused][0] == "b"
    assert fused[0].found_by == ["vector", "keyword"]
    assert abs(fused[0].score - 2 / 62) < 1e-9


def test_rerank_uses_cross_encoder(monkeypatch):
    monkeypatch.setattr(rr, "cross_encoder_scores", lambda q, hits: [0.1, 0.9])
    out = rr.rerank("q", [hit("a"), hit("b")])
    assert [h.id for h in out] == ["b", "a"] and out[0].score == 0.9


def boom(*_):
    raise RuntimeError("model failed to load")


def test_rerank_falls_back_to_llm(monkeypatch):
    monkeypatch.setattr(rr, "cross_encoder_scores", boom)
    monkeypatch.setattr(rr.settings, "gemini_api_key", "fake")
    monkeypatch.setattr(rr, "llm_scores", lambda q, hits: [0.2, 0.7])
    assert [h.id for h in rr.rerank("q", [hit("a"), hit("b")])] == ["b", "a"]


def test_rerank_keeps_fused_order_without_key(monkeypatch):
    monkeypatch.setattr(rr, "cross_encoder_scores", boom)
    monkeypatch.setattr(rr.settings, "gemini_api_key", "")
    assert [h.id for h in rr.rerank("q", [hit("a"), hit("b")])] == ["a", "b"]


def test_llm_scores_validates_model_output():
    reply = {"scores": [{"index": 1, "score": 8}, {"index": 7, "score": 10}, {"index": 0, "score": 42}]}
    fake = SimpleNamespace(models=SimpleNamespace(generate_content=lambda **_: SimpleNamespace(text=json.dumps(reply))))
    scores = rr.llm_scores("q", [hit("a"), hit("b"), hit("c")], client=fake)
    assert scores == [1.0, 0.8, 0.0]  # 42 clamped to 10, index 7 ignored, skipped passage = 0


def test_identifiers_pick_out_codes_not_words_or_numbers():
    q = "what does PGRST122 mean, and user_recovery_requested, every 5 minutes in 2025?"
    assert identifiers(q) == ["PGRST122", "user_recovery_requested"]
