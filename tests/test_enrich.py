import pytest

from support_rag import enrich


class FakeModels:
    def __init__(self, errors):
        self.errors, self.calls = list(errors), 0

    def generate_content(self, **_):
        self.calls += 1
        raise self.errors.pop(0) if len(self.errors) > 1 else self.errors[0]


def client(*errors):
    return type("C", (), {"models": FakeModels(errors)})()


def test_daily_quota_is_not_retried(monkeypatch):
    monkeypatch.setattr(enrich.time, "sleep", lambda s: None)
    c = client(RuntimeError("429 RESOURCE_EXHAUSTED GenerateRequestsPerDayPerProjectPerModel-FreeTier"))
    with pytest.raises(enrich.QuotaExhausted):
        enrich.call_llm(c, "prompt")
    assert c.models.calls == 1  # gave up at once: waiting seconds can't fix a daily cap


def test_busy_server_is_retried(monkeypatch):
    monkeypatch.setattr(enrich.time, "sleep", lambda s: None)
    c = client(RuntimeError("503 UNAVAILABLE high demand"))
    with pytest.raises(RuntimeError):
        enrich.call_llm(c, "prompt", retries=3)
    assert c.models.calls == 3
