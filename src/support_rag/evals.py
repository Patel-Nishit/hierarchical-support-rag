"""Phase 5, part 1: retrieval eval on the golden set. No LLM: free, fast, runs in CI.

  uv run eval-retrieval                  # hybrid + rerank, the production setting
  uv run eval-retrieval --no-rerank      # compare configurations
  uv run eval-retrieval --min-hit5 0.8   # exit 1 if hit@5 (section) drops below 0.8: the CI gate
"""

import argparse
import json
import statistics
import sys
import time
from collections import defaultdict
from pathlib import Path

from support_rag.config import settings
from support_rag.retrieve import search
from support_rag.store import connect

GOLDEN = Path("evals/golden.jsonl")
RESULTS = Path("evals/results")


def load_golden() -> list[dict]:
    return [json.loads(line) for line in GOLDEN.open()]


def page(url: str) -> str:
    return url.split("#")[0]


def first_rank(urls: list[str], expected: list[str], level: str) -> int | None:
    """1-based rank of the first retrieved URL matching an expected one, at section or page level."""
    norm = (lambda u: u) if level == "section" else page
    want = {norm(u) for u in expected}
    return next((i for i, u in enumerate(urls, 1) if norm(u) in want), None)


def summarize(ranks: list[int | None]) -> dict:
    n = len(ranks)
    return {
        "hit@1": sum(r == 1 for r in ranks) / n,
        "hit@5": sum(r is not None for r in ranks) / n,
        "mrr": sum(1 / r for r in ranks if r) / n,
    }


def run(k: int = 5, use_rerank: bool = True) -> dict:
    golden = load_golden()
    rows = []
    with connect() as conn:
        search("warm up", conn=conn)  # load both models before timing
        for g in golden:
            t = time.monotonic()
            hits = search(g["question"], k=k, use_rerank=use_rerank, conn=conn)
            ms = (time.monotonic() - t) * 1000
            urls = [h.metadata["url"] for h in hits]
            top = hits[0].score if hits else None
            rows.append({
                "id": g["id"], "category": g["category"], "question": g["question"], "answerable": g["answerable"],
                "expected": g["expected_urls"], "retrieved": urls, "top_score": top, "ms": round(ms),
                "rank_section": first_rank(urls, g["expected_urls"], "section") if g["answerable"] else None,
                "rank_page": first_rank(urls, g["expected_urls"], "page") if g["answerable"] else None,
            })

    ans = [r for r in rows if r["answerable"]]
    una = [r for r in rows if not r["answerable"]]
    gate = settings.min_answer_score
    by_cat = defaultdict(list)
    for r in ans:
        by_cat[r["category"]].append(r["rank_section"])
    # scores only mean something after the cross-encoder; RRF scores are all tiny
    gate_stats = {
        "answerable_blocked": sum(r["top_score"] < gate for r in ans),  # would wrongly ask to clarify
        "unanswerable_passed": sum(r["top_score"] >= gate for r in una),  # left to the LLM self-check
        "unanswerable_out_of_scope": sum(r["top_score"] < settings.out_of_scope_score for r in una),
    } if use_rerank else None
    return {
        "config": {"k": k, "rerank": use_rerank, "reranker": settings.reranker_model, "embedding": settings.embedding_model,
                   "min_answer_score": gate, "out_of_scope_score": settings.out_of_scope_score},
        "n_answerable": len(ans), "n_unanswerable": len(una),
        "section": summarize([r["rank_section"] for r in ans]),
        "page": summarize([r["rank_page"] for r in ans]),
        "by_category": {c: summarize(v) for c, v in sorted(by_cat.items())},
        "guardrail_gate": gate_stats,
        "median_ms": statistics.median(r["ms"] for r in rows),
        "rows": rows,
    }


def main() -> None:
    ap = argparse.ArgumentParser(description="Retrieval eval on evals/golden.jsonl")
    ap.add_argument("-k", type=int, default=5)
    ap.add_argument("--no-rerank", action="store_true")
    ap.add_argument("--min-hit5", type=float, help="fail (exit 1) if section hit@5 is below this")
    args = ap.parse_args()

    res = run(args.k, not args.no_rerank)
    RESULTS.mkdir(parents=True, exist_ok=True)
    name = "retrieval" + ("_norerank" if args.no_rerank else "")
    (RESULTS / f"{name}.json").write_text(json.dumps(res, indent=1))

    s, p = res["section"], res["page"]
    print(f"{res['n_answerable']} answerable questions, k={args.k}, rerank={not args.no_rerank}")
    print(f"  section  hit@1 {s['hit@1']:.2f}  hit@5 {s['hit@5']:.2f}  MRR {s['mrr']:.2f}")
    print(f"  page     hit@1 {p['hit@1']:.2f}  hit@5 {p['hit@5']:.2f}  MRR {p['mrr']:.2f}")
    if res["guardrail_gate"]:
        g = res["guardrail_gate"]
        print(f"  gate {settings.min_answer_score}: blocks {g['answerable_blocked']}/{res['n_answerable']} answerable, "
              f"lets {g['unanswerable_passed']}/{res['n_unanswerable']} unanswerable through to the LLM "
              f"({g['unanswerable_out_of_scope']} flagged out of scope)")
    print(f"  median latency {res['median_ms']:.0f} ms   -> {RESULTS / f'{name}.json'}")
    misses = [r for r in res["rows"] if r["answerable"] and r["rank_section"] is None]
    for r in misses:
        print(f"  miss {r['id']} [{r['category']}] {r['question'][:60]}  (page rank: {r['rank_page']})")
    if args.min_hit5 is not None and s["hit@5"] < args.min_hit5:
        print(f"FAIL: section hit@5 {s['hit@5']:.2f} < {args.min_hit5}")
        sys.exit(1)


if __name__ == "__main__":
    main()
