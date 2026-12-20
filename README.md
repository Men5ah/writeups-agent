# writeups-agent

A small agent built on the Claude API that answers questions about my security writeups: picoCTF solutions, OverTheWire Bandit notes and Forage job simulations. It runs on the same Markdown vault that powers [men5ah.github.io/Writeups](https://men5ah.github.io/Writeups/).

Claude decides what to search for and which writeups to read through tool use, then answers with citations to specific sections. The code checks every citation against the real vault and flags any that don't exist.

```text
# example of the -v trace format
$ writeups-agent ask -v "How did I get admin access on the factory login page?"
  → search_writeups({"query": "factory login admin"})
  → read_writeup({"note_id": "CTFs/picoCTF/picoCTF2019/logon"})
...answer with citations like [CTFs/picoCTF/picoCTF2019/logon § Solution]
[3 turns, 2 tool calls, … tokens]
```

## How it works

```
question ──► Claude ──tool_use──► search_writeups / read_writeup / list_writeups
               ▲                              │
               └──────── tool_result ◄────────┘    (repeat, up to --max-turns)
               │
               ▼
        answer + [note_id § Section] citations ──► checked against the vault
```

| File | What it does |
|---|---|
| `writeups_agent/corpus.py` | Loads the Obsidian/Quartz vault: front matter, `Category:`/`Level:` fields, tags, wikilinks. Splits each note into sections at `##` headings. Skips templates and `publish: false` notes. Redacts spoilers. |
| `writeups_agent/search.py` | BM25 keyword search over sections, with title, category and tags folded into each section. |
| `writeups_agent/tools.py` | The three tool schemas Claude sees, and the code that runs them. |
| `writeups_agent/agent.py` | The agent loop, the system prompt, and citation parsing and validation. |
| `writeups_agent/cli.py` | `ask`, `chat`, `search` and `list` commands. |
| `evals/` | Question set and eval runner (offline retrieval, or live end-to-end). |

## Design decisions

- **Sections, not files, are the unit of search and citation.** Every writeup has the same shape (Challenge, Analysis, Solution, Key Takeaways), so section-level hits let Claude read just the part it needs. A citation like `logon § Key Takeaways` is also easy to check.
- **BM25 instead of embeddings.** The vault has about 50 notes and 450 sections. Keyword search needs no vector database or extra API, and its results are easy to explain. Its weakness is synonyms, so the tool description tells Claude to rephrase and search again. The eval measures how much that matters.
- **Citations are verified, not trusted.** Each `[note_id § Section]` in the answer is resolved against the corpus. Invalid ones are reported in the CLI and counted in the eval as a direct measure of hallucinated sources.
- **Tool errors go back to the model.** A bad note id or missing section comes back as an `is_error` tool result with a hint (such as the list of valid sections), so Claude can recover instead of the run crashing.
- **Bounded loop.** After `--max-turns`, the last call is made with `tool_choice: none`, so the agent always returns its best answer instead of looping.
- **Spoilers off by default.** Flags, split flag fragments and Bandit passwords are redacted before Claude sees them, and the prompt says to explain the method instead. `--spoilers` turns redaction off. Redaction is pattern-based and best-effort.

## Setup

```bash
git clone https://github.com/Men5ah/writeups-agent && cd writeups-agent
git clone https://github.com/Men5ah/Writeups ../Writeups      # the vault
python -m venv .venv && source .venv/bin/activate
pip install -e ".[dev]"
cp .env.example .env    # add your ANTHROPIC_API_KEY, then: set -a; source .env; set +a
```

## Usage

```bash
writeups-agent ask "Which challenge split the flag across HTML, CSS and JavaScript?"
writeups-agent ask -v "How do I filter netcat output for just the flag?"   # show tool calls and tokens
writeups-agent chat                     # follow-up questions keep context; /reset clears it
writeups-agent search "wireshark udp"   # run the search tool directly, no API call
writeups-agent list
```

Options: `--vault PATH` (or `WRITEUPS_VAULT`), `--model` (or `WRITEUPS_MODEL`; default `claude-sonnet-5-5`, and `claude-haiku-5-5` is cheaper), `--max-turns`, `--spoilers`, `--include-unpublished`.

## Evaluation

`evals/questions.jsonl` has 18 questions: 16 paraphrased the way someone would actually ask them, plus 2 on topics the vault doesn't cover, to test whether the agent admits that instead of making something up.

**Offline retrieval** (free, runs in CI): does one search using the raw question surface the right writeup?

```bash
python evals/run_eval.py --vault ../Writeups/content
```

| Metric | Result |
|---|---|
| hit@1 | 0.875 (14/16) |
| hit@5 | 1.00 (16/16) |
| MRR | 0.938 |

The two rank-2 misses are close neighbours: "Let's Warm Up" outranks "PW Crack 2" for a hex/`chr()` question, and "Insp3ct0r" outranks "dont-use-client-side" for a client-side JavaScript question. In the full agent, Claude reads both candidates and picks the right one, which is what the live eval checks.

**End-to-end agent** (calls the API): did the answer cite the right writeup, did it cite anything that doesn't exist, and did it say "not covered" for out-of-scope questions?

```bash
python evals/run_eval.py --vault ../Writeups/content --mode agent --out evals/results/run.json
```

Reports `cites_right_writeup`, `admits_out_of_scope`, `answers_with_invalid_citations`, `avg_tool_calls` and `avg_tokens`.

<!-- TODO: paste the summary from your first live run here, with the model name and date. -->

## Tests

```bash
pytest -q
```

The 15 offline tests use a scripted fake client in place of the API. They cover parsing, redaction, search, tool errors, tool-result pairing, citation validation, the forced final turn and multi-turn history.

## What I'd add next

- Hybrid search (BM25 plus embeddings) if the eval shows synonym misses that rephrasing doesn't recover.
- An MCP server wrapping the same three tools, so Claude Desktop or Claude Code can query the vault directly.
- Prompt caching on the system prompt and tool definitions to cut cost in long chat sessions.

## License

MIT
