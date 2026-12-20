"""Evaluate the writeups agent.

  python evals/run_eval.py --vault content                 # retrieval only, offline, free
  python evals/run_eval.py --vault content --mode agent    # end-to-end, calls the Claude API

Retrieval mode asks: does one search with the raw question surface the right
writeup? Agent mode asks the questions that matter for users: did the answer
cite the right writeup, did it cite anything that doesn't exist, and did it
admit when the writeups don't cover a question?
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from writeups_agent.corpus import load_corpus  # noqa: E402
from writeups_agent.search import SearchIndex  # noqa: E402

HERE = Path(__file__).parent
REFUSAL_MARKERS = ("don't cover", "do not cover", "doesn't cover", "not covered", "no writeup")


def load_questions(path: Path) -> list[dict]:
    return [json.loads(line) for line in path.read_text().splitlines() if line.strip()]


def eval_retrieval(corpus, questions: list[dict], k: int = 5) -> dict:
    index = SearchIndex(corpus)
    rows, hit1, hitk, rr = [], 0, 0, 0.0
    scored = [q for q in questions if q["expected"]]
    for q in scored:
        ranked = []
        for hit in index.search(q["question"], top_k=k * 2, per_note=1):
            if hit.note_id not in ranked:
                ranked.append(hit.note_id)
        ranked = ranked[:k]
        rank = next((i + 1 for i, n in enumerate(ranked) if n in q["expected"]), None)
        hit1 += rank == 1
        hitk += rank is not None
        rr += 1 / rank if rank else 0
        rows.append({"id": q["id"], "rank": rank, "top": ranked[:3]})
    n = len(scored)
    return {"mode": "retrieval", "n": n, "hit@1": hit1 / n, f"hit@{k}": hitk / n, "mrr": rr / n, "rows": rows}


def eval_agent(corpus, questions: list[dict], model: str) -> dict:
    from writeups_agent.agent import WriteupsAgent

    agent = WriteupsAgent(corpus, model=model)
    rows = []
    for q in questions:
        agent.reset()
        start = time.time()
        try:
            r = agent.ask(q["question"])
        except Exception as e:  # keep going so one API error doesn't sink the run
            rows.append({"id": q["id"], "error": repr(e)})
            continue
        cited = set(r.cited_notes)
        if q.get("out_of_scope"):
            passed = not cited and any(m in r.answer.lower() for m in REFUSAL_MARKERS)
        else:
            passed = bool(cited & set(q["expected"]))
        rows.append(
            {
                "id": q["id"],
                "pass": passed,
                "cited": sorted(cited),
                "invalid_citations": [f"{c.note_id} § {c.section}" for c in r.invalid_citations],
                "tool_calls": len(r.tool_calls),
                "turns": r.turns,
                "tokens": r.input_tokens + r.output_tokens,
                "seconds": round(time.time() - start, 1),
                "answer": r.answer,
            }
        )
        print(f"{'PASS' if passed else 'FAIL'}  {q['id']}", file=sys.stderr)
    ok = [x for x in rows if "error" not in x]
    in_scope = [x for x, q in zip(rows, questions, strict=True) if "error" not in x and not q.get("out_of_scope")]
    oos = [x for x, q in zip(rows, questions, strict=True) if "error" not in x and q.get("out_of_scope")]
    return {
        "mode": "agent",
        "model": model,
        "n": len(rows),
        "errors": len(rows) - len(ok),
        "cites_right_writeup": sum(x["pass"] for x in in_scope) / max(len(in_scope), 1),
        "admits_out_of_scope": sum(x["pass"] for x in oos) / max(len(oos), 1),
        "answers_with_invalid_citations": sum(bool(x["invalid_citations"]) for x in ok),
        "avg_tool_calls": sum(x["tool_calls"] for x in ok) / max(len(ok), 1),
        "avg_tokens": sum(x["tokens"] for x in ok) / max(len(ok), 1),
        "rows": rows,
    }


def main() -> int:
    p = argparse.ArgumentParser()
    p.add_argument("--vault", default="content")
    p.add_argument("--questions", default=str(HERE / "questions.jsonl"))
    p.add_argument("--mode", choices=["retrieval", "agent"], default="retrieval")
    p.add_argument("--model", default=None)
    p.add_argument("--out", default=None, help="Write full results JSON here")
    args = p.parse_args()

    corpus = load_corpus(args.vault)
    questions = load_questions(Path(args.questions))
    if args.mode == "retrieval":
        report = eval_retrieval(corpus, questions)
    else:
        from writeups_agent.agent import DEFAULT_MODEL

        report = eval_agent(corpus, questions, args.model or DEFAULT_MODEL)

    summary = {k: (round(v, 3) if isinstance(v, float) else v) for k, v in report.items() if k != "rows"}
    print(json.dumps(summary, indent=2))
    if args.mode == "retrieval":
        for row in report["rows"]:
            if row["rank"] != 1:
                print(f"  rank {row['rank']}: {row['id']}  top={row['top']}")
    if args.out:
        Path(args.out).write_text(json.dumps(report, indent=2, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
