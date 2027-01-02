"""Rerank fused candidates by reading the query and each chunk *together*.

Embeddings compare two separately-made vectors; a cross-encoder looks at the query and
the passage in one pass, so it is much better at "does this actually answer it?".
Too slow to run over 8,000 chunks, fast enough over the top 20 that hybrid retrieval hands it.

Fallback chain, so search never breaks on a model problem:
  cross-encoder  ->  Gemini batch scorer (if GEMINI_API_KEY is set)  ->  keep the fused order
"""

import os
from functools import cache
from typing import TYPE_CHECKING

from langsmith import traceable
from pydantic import BaseModel

from support_rag.config import settings

if TYPE_CHECKING:
    from support_rag.retrieve import Hit

LLM_PROMPT = """Rate how well each passage answers the support question, from 0 (unrelated) to 10 (directly answers it).

Question: {query}

{passages}

Return one score for every passage index."""


class PassageScore(BaseModel):
    index: int
    score: float


class LLMScores(BaseModel):
    scores: list[PassageScore]


@cache
def cross_encoder():
    import torch
    from sentence_transformers import CrossEncoder

    torch.set_num_threads(os.cpu_count() or 1)  # PyTorch defaults to half the cores; reranking is CPU-bound
    return CrossEncoder(settings.reranker_model, device="cpu", max_length=512)


def cross_encoder_scores(query: str, hits: list["Hit"]) -> list[float]:
    return cross_encoder().predict([(query, h.embed_text) for h in hits]).tolist()


def llm_scores(query: str, hits: list["Hit"], client=None) -> list[float]:
    """One Gemini call scores every passage. Scaled to 0-1 so it's comparable with the cross-encoder."""
    if client is None:
        from google import genai

        client = genai.Client(api_key=settings.gemini_api_key)
    passages = "\n\n".join(f"[{i}] {h.embed_text[:800]}" for i, h in enumerate(hits))
    resp = client.models.generate_content(
        model=settings.llm_model,
        contents=LLM_PROMPT.format(query=query, passages=passages),
        config={"response_mime_type": "application/json", "response_schema": LLMScores},
    )
    scores = [0.0] * len(hits)  # a passage the model skipped counts as irrelevant
    for s in LLMScores.model_validate_json(resp.text).scores:
        if 0 <= s.index < len(hits):  # ignore invented indexes
            scores[s.index] = max(0.0, min(s.score, 10.0)) / 10
    return scores


@traceable(name="rerank")
def rerank(query: str, hits: list["Hit"]) -> list["Hit"]:
    if not hits:
        return hits
    try:
        scores = cross_encoder_scores(query, hits)
    except Exception as e:
        print(f"cross-encoder failed ({type(e).__name__}: {e}); trying LLM scorer")
        if not settings.gemini_api_key:
            return hits  # already sorted by RRF: degraded, but still a sensible order
        try:
            scores = llm_scores(query, hits)
        except Exception as e2:
            print(f"LLM scorer failed ({type(e2).__name__}: {e2}); keeping fused order")
            return hits
    for h, s in zip(hits, scores, strict=True):
        h.score = float(s)
    return sorted(hits, key=lambda h: h.score, reverse=True)
