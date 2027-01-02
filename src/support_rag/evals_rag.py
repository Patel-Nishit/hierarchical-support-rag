"""Phase 5, part 2: end-to-end eval. Runs every golden question through the chat graph, then scores it.

Stage 1 (generate): graph on each question -> route, answer, citations, the contexts the model read.
                    Saved to evals/results/rag_answers.jsonl, so stage 2 can be re-run without regenerating.
Stage 2 (judge):    - route accuracy and citation accuracy: no LLM, exact
                    - RAGAS faithfulness, answer relevancy, context recall: judge LLM (settings.judge_model)

  uv run eval-rag                 # both stages
  uv run eval-rag --judge-only    # re-score saved answers
  uv run eval-rag --limit 5       # smoke test
"""

import argparse
import asyncio
import json
import re
import statistics
import time
from pathlib import Path

from langgraph.checkpoint.memory import InMemorySaver

from support_rag.config import settings
from support_rag.enrich import is_daily_quota
from support_rag.evals import RESULTS, load_golden, page
from support_rag.graph import ask, build

ANSWERS = RESULTS / "rag_answers.jsonl"
REPORT = RESULTS / "rag.json"
CONCURRENCY = 2  # judge calls in flight; the free tier allows only a few requests per minute


def generate(golden: list[dict]) -> list[dict]:
    graph = build(InMemorySaver())  # each question in its own thread: no memory between eval questions
    rows = []
    for i, g in enumerate(golden, 1):
        t = time.monotonic()
        s = ask(graph, g["question"], thread_id=f"eval-{g['id']}")
        reply = s["messages"][-1].content
        rows.append({
            **{k: g[k] for k in ("id", "category", "question", "answerable", "expected_urls", "reference")},
            "route": s.get("route"), "searched": s.get("question"), "on_topic": s.get("on_topic"),
            "top_score": s["hits"][0]["score"] if s.get("hits") else None,
            "answer": reply.split("\n\nSources:\n")[0],  # judge the prose, not our reference list
            "cited_urls": [h["url"] for h in s.get("sources") or []],
            "contexts": s.get("contexts") or [],
            "secs": round(time.monotonic() - t, 1),
        })
        print(f"  [{i}/{len(golden)}] {g['id']} -> {rows[-1]['route']} ({rows[-1]['secs']}s)")
    return rows


def exact_metrics(rows: list[dict]) -> dict:
    ans = [r for r in rows if r["answerable"]]
    una = [r for r in rows if not r["answerable"]]
    answered = [r for r in ans if r["route"] == "answer"]

    def cites(r, level):
        norm = (lambda u: u) if level == "section" else page
        return bool({norm(u) for u in r["cited_urls"]} & {norm(u) for u in r["expected_urls"]})

    return {
        "answerable_answered": f"{len(answered)}/{len(ans)}",
        "answer_rate": len(answered) / max(len(ans), 1),  # the rest were refusals: clarify / out of scope
        "unanswerable_refused": f"{sum(r['route'] in ('clarify', 'out_of_scope') for r in una)}/{len(una)}",
        "refusal_accuracy": sum(r["route"] in ("clarify", "out_of_scope") for r in una) / max(len(una), 1),
        "out_of_scope_flagged": sum(r["route"] == "out_of_scope" for r in una),
        # of the answers given, how many cite the section / page the golden set expects
        "citation_section": sum(cites(r, "section") for r in answered) / max(len(answered), 1),
        "citation_page": sum(cites(r, "page") for r in answered) / max(len(answered), 1),
        "median_secs": statistics.median(r["secs"] for r in rows),
        "false_refusals": [r["id"] for r in ans if r["route"] != "answer"],
        "false_answers": [r["id"] for r in una if r["route"] == "answer"],
    }


async def judge(rows: list[dict]) -> list[dict]:
    from google import genai
    from ragas.embeddings import HuggingFaceEmbeddings
    from ragas.llms import llm_factory
    from ragas.metrics.collections import AnswerRelevancy, ContextRecall, Faithfulness

    # Without a timeout a dropped connection holds a slot for ~5 minutes; fail fast and let the retry handle it.
    client = genai.Client(api_key=settings.gemini_api_key, http_options=genai.types.HttpOptions(timeout=90_000))
    llm = llm_factory(settings.judge_model, provider="google", client=client)
    emb = HuggingFaceEmbeddings(model=settings.embedding_model)  # our local bge: no API calls for relevancy
    metrics = {
        "faithfulness": (Faithfulness(llm=llm), lambda r: dict(user_input=r["question"], response=r["answer"], retrieved_contexts=r["contexts"])),
        "answer_relevancy": (AnswerRelevancy(llm=llm, embeddings=emb, strictness=1), lambda r: dict(user_input=r["question"], response=r["answer"])),
        "context_recall": (ContextRecall(llm=llm), lambda r: dict(user_input=r["question"], retrieved_contexts=r["contexts"], reference=r["reference"])),
    }
    sem, stop = asyncio.Semaphore(CONCURRENCY), asyncio.Event()

    async def score(r, name):
        metric, args = metrics[name]
        async with sem:
            last = ""
            for attempt in range(4):
                if stop.is_set():
                    return
                try:
                    r[name] = float((await metric.ascore(**args(r))).value)
                    return
                except Exception as e:
                    if is_daily_quota(e):
                        stop.set()  # out of judge quota: keep what's scored, report the rest as missing
                        print(f"  judge quota used up ({settings.judge_model}); stopping")
                        return
                    last = f"{type(e).__name__}: {str(e)[:160]}"
                    await asyncio.sleep(10 * 2 ** attempt)
            print(f"  {r['id']} {name}: gave up after retries ({last})")

    todo = [r for r in rows if r["answerable"] and r["route"] == "answer"]
    await asyncio.gather(*(score(r, m) for r in todo for m in metrics if m not in r))
    return rows


def main() -> None:
    ap = argparse.ArgumentParser(description="End-to-end RAG eval with RAGAS")
    ap.add_argument("--judge-only", action="store_true", help="re-score saved answers, don't regenerate")
    ap.add_argument("--limit", type=int, help="only the first N golden questions")
    args = ap.parse_args()
    RESULTS.mkdir(parents=True, exist_ok=True)

    if args.judge_only:
        rows = [json.loads(line) for line in ANSWERS.open()]
    else:
        golden = load_golden()[: args.limit] if args.limit else load_golden()
        print(f"[1/2] generate with {settings.chat_model}")
        rows = generate(golden)
        ANSWERS.write_text("".join(json.dumps(r) + "\n" for r in rows))

    print(f"[2/2] judge with {settings.judge_model}")
    rows = asyncio.run(judge(rows))
    ANSWERS.write_text("".join(json.dumps(r) + "\n" for r in rows))  # keep scores next to answers

    exact = exact_metrics(rows)
    ragas = {}
    for m in ("faithfulness", "answer_relevancy", "context_recall"):
        vals = [r[m] for r in rows if m in r]
        ragas[m] = {"mean": statistics.mean(vals) if vals else None, "n": len(vals)}
    report = {"config": {"chat_model": settings.chat_model, "judge_model": settings.judge_model,
                         "min_answer_score": settings.min_answer_score}, "exact": exact, "ragas": ragas}
    REPORT.write_text(json.dumps(report, indent=1))

    print(f"\nanswerable answered {exact['answerable_answered']}  |  unanswerable refused {exact['unanswerable_refused']} "
          f"({exact['out_of_scope_flagged']} as out of scope)")
    print(f"citations: right section {exact['citation_section']:.2f}, right page {exact['citation_page']:.2f}")
    for m, v in ragas.items():
        print(f"{m:<17} {v['mean']:.3f} (n={v['n']})" if v["mean"] is not None else f"{m:<17} not scored")
    print(f"false refusals: {exact['false_refusals']}\nfalse answers:  {exact['false_answers']}")
    print(f"-> {REPORT}")


if __name__ == "__main__":
    main()
