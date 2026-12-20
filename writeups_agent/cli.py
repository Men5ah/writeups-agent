"""Command line: `writeups-agent ask|chat|search|list`."""

from __future__ import annotations

import argparse
import json
import os
import sys

from .agent import DEFAULT_MODEL, AgentResult, WriteupsAgent
from .corpus import load_corpus
from .search import SearchIndex


def _print_result(result: AgentResult, verbose: bool) -> None:
    print(result.answer)
    if result.invalid_citations:
        bad = ", ".join(f"{c.note_id} § {c.section}" for c in result.invalid_citations)
        print(f"\n! Citations that don't match a real writeup section: {bad}", file=sys.stderr)
    if verbose:
        print(
            f"\n[{result.turns} turns, {len(result.tool_calls)} tool calls, "
            f"{result.input_tokens} in / {result.output_tokens} out tokens"
            + (", stopped at turn limit" if result.stopped_early else "")
            + "]",
            file=sys.stderr,
        )


def _trace(kind: str, data: dict) -> None:
    if kind == "tool_call":
        print(f"  → {data['name']}({json.dumps(data['input'], ensure_ascii=False)})", file=sys.stderr)
    elif kind == "tool_result" and data["is_error"]:
        print(f"  ✗ {data['name']} returned an error", file=sys.stderr)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="writeups-agent", description="Ask questions about your security writeups.")
    parser.add_argument("--vault", default=os.environ.get("WRITEUPS_VAULT", "content"), help="Folder of Markdown writeups (default: $WRITEUPS_VAULT or ./content)")
    parser.add_argument("--spoilers", action="store_true", help="Show flags and passwords instead of redacting them")
    parser.add_argument("--include-unpublished", action="store_true", help="Also load notes marked publish: false")
    sub = parser.add_subparsers(dest="command", required=True)

    for name, help_text in [("ask", "Ask one question"), ("chat", "Interactive session with follow-ups")]:
        p = sub.add_parser(name, help=help_text)
        if name == "ask":
            p.add_argument("question")
        p.add_argument("--model", default=DEFAULT_MODEL)
        p.add_argument("--max-turns", type=int, default=8)
        p.add_argument("-v", "--verbose", action="store_true", help="Show tool calls and token usage")

    p = sub.add_parser("search", help="Run the search tool directly (no API call)")
    p.add_argument("query")
    p.add_argument("-k", type=int, default=5)
    sub.add_parser("list", help="List loaded writeups (no API call)")

    args = parser.parse_args(argv)
    try:
        corpus = load_corpus(args.vault, spoilers=args.spoilers, include_unpublished=args.include_unpublished)
    except (FileNotFoundError, ValueError) as e:
        print(f"error: {e}", file=sys.stderr)
        return 2

    if args.command == "list":
        for note in corpus.notes.values():
            print(f"{note.id}  ({note.category or 'uncategorised'})")
        print(f"\n{len(corpus.notes)} writeups", file=sys.stderr)
        return 0
    if args.command == "search":
        for hit in SearchIndex(corpus).search(args.query, top_k=args.k):
            print(f"{hit.score:6.2f}  {hit.note_id} § {hit.section}\n        {hit.snippet}\n")
        return 0

    if not os.environ.get("ANTHROPIC_API_KEY"):
        print("error: set ANTHROPIC_API_KEY (see .env.example)", file=sys.stderr)
        return 2
    agent = WriteupsAgent(corpus, model=args.model, max_turns=args.max_turns, on_event=_trace if args.verbose else None)

    if args.command == "ask":
        _print_result(agent.ask(args.question), args.verbose)
        return 0

    print(f"Loaded {len(corpus.notes)} writeups. Ask a question, '/reset' to start over, Ctrl-D to quit.")
    while True:
        try:
            question = input("\n> ").strip()
        except (EOFError, KeyboardInterrupt):
            print()
            return 0
        if not question:
            continue
        if question == "/reset":
            agent.reset()
            print("(conversation cleared)")
            continue
        _print_result(agent.ask(question), args.verbose)


if __name__ == "__main__":
    raise SystemExit(main())
