"""Offline tests. A scripted fake client stands in for the Claude API."""

from __future__ import annotations

import json
from types import SimpleNamespace as NS

import pytest

from writeups_agent.agent import WriteupsAgent
from writeups_agent.corpus import load_corpus, parse_note, redact
from writeups_agent.search import SearchIndex, tokenize
from writeups_agent.tools import Toolbox, ToolError

ROBOTS = """---
publish: true
---

# where are the robots

Category: #Web_Exploitation
Level: #Easy
Tags: None

---

## Challenge

> Can you find the robots?

## Analysis

The robots.txt file disallows `/secret.html`, so the flag is probably there.

## Flag

```
picoCTF{s3cr3t_r0b0ts}
```

## Key Takeaways

- Disallowed paths in robots.txt are not protected.
"""

BANDIT = """---
tags:
  - otw
  - bandit
publish: true
---
# Bandit Level 4 → 5

## Approach

- Ran `file ./*` and found the one ASCII text file. Password was 4oQYVPkxZOOEOO5pTW81FB8j8lxXGUQw

## Password Found

```
4oQYVPkxZOOEOO5pTW81FB8j8lxXGUQw
```
"""

DRAFT = """---
publish: false
---
# Unfinished note

## Analysis

Work in progress.
"""


@pytest.fixture
def vault(tmp_path):
    (tmp_path / "CTFs").mkdir()
    (tmp_path / "Bandit").mkdir()
    (tmp_path / "Templates").mkdir()
    (tmp_path / "CTFs" / "robots.md").write_text(ROBOTS)
    (tmp_path / "Bandit" / "Level 4 - Level 5.md").write_text(BANDIT)
    (tmp_path / "Bandit" / "draft.md").write_text(DRAFT)
    (tmp_path / "Templates" / "CTF Template.md").write_text("# Template\n\n## Flag\n\n")
    return tmp_path


# --- corpus -----------------------------------------------------------------


def test_load_skips_templates_and_unpublished(vault):
    corpus = load_corpus(vault)
    assert set(corpus.notes) == {"CTFs/robots", "Bandit/Level 4 - Level 5"}
    assert "Bandit/draft" in load_corpus(vault, include_unpublished=True).notes


def test_parses_metadata_and_sections(vault):
    note = load_corpus(vault).get("CTFs/robots")
    assert note.title == "where are the robots"
    assert note.category == "Web Exploitation"
    assert note.level == "Easy"
    assert [s.heading for s in note.sections] == ["Challenge", "Analysis", "Flag", "Key Takeaways"]
    bandit = load_corpus(vault).get("Bandit/Level 4 - Level 5")
    assert bandit.tags == ["otw", "bandit"]


def test_spoilers_redacted_by_default(vault):
    corpus = load_corpus(vault)
    robots, bandit = corpus.get("CTFs/robots").render(), corpus.get("Bandit/Level 4 - Level 5").render()
    assert "s3cr3t_r0b0ts" not in robots
    assert "4oQYVPkxZOOEOO5pTW81FB8j8lxXGUQw" not in bandit  # in the Password section and inline
    assert "s3cr3t_r0b0ts" in load_corpus(vault, spoilers=True).get("CTFs/robots").render()


def test_redact_keeps_md5_hashes_and_catches_split_flags():
    md5 = "5f4dcc3b5aa765d61d8327deb882cf99"
    assert redact(f"hash {md5}") == f"hash {md5}"
    assert "t3ct1ve" not in redact("/* part 2/3 of the flag: t3ct1ve_0r_ju5t */")
    assert "tru3" not in redact("<!-- 1/3 of the flag: picoCTF{tru3_d3 -->")


def test_get_accepts_title_or_filename(vault):
    corpus = load_corpus(vault)
    assert corpus.get("where are the robots").id == "CTFs/robots"
    assert corpus.get("CTFs/robots.md").id == "CTFs/robots"
    with pytest.raises(KeyError):
        corpus.get("nope")


def test_section_prefix_match():
    note, _ = parse_note(ROBOTS, "x")
    assert note.section("key").heading == "Key Takeaways"


# --- search & tools -----------------------------------------------------------


def test_tokenize_stems_and_drops_stopwords():
    assert tokenize("How do the cookies work?") == ["cooky", "work"]
    assert tokenize("files") == ["file"]


def test_search_ranks_relevant_note_first(vault):
    hits = SearchIndex(load_corpus(vault)).search("robots.txt disallow")
    assert hits[0].note_id == "CTFs/robots"
    assert SearchIndex(load_corpus(vault)).search("the of and") == []


def test_search_category_filter(vault):
    index = SearchIndex(load_corpus(vault))
    assert index.search("file", category="Web_Exploitation")
    assert all(h.category == "Web Exploitation" for h in index.search("file", category="Web Exploitation"))


def test_tools_run_and_report_errors(vault):
    tools = Toolbox(load_corpus(vault))
    assert json.loads(tools.run("search_writeups", {"query": "robots"}))["results"][0]["note_id"] == "CTFs/robots"
    assert "Key Takeaways" in tools.run("read_writeup", {"note_id": "CTFs/robots", "section": "Key Takeaways"})
    assert json.loads(tools.run("list_writeups", {}))["count"] == 2
    with pytest.raises(ToolError, match="Sections:"):
        tools.run("read_writeup", {"note_id": "CTFs/robots", "section": "Nonexistent"})
    with pytest.raises(ToolError):
        tools.run("delete_everything", {})


def test_tool_schemas_list_categories(vault):
    schemas = {s["name"]: s for s in Toolbox(load_corpus(vault)).schemas}
    assert schemas["search_writeups"]["input_schema"]["properties"]["category"]["enum"] == ["Web Exploitation"]


# --- agent loop -------------------------------------------------------------


class FakeClient:
    """Replays scripted responses and records every request."""

    def __init__(self, responses):
        self.responses = list(responses)
        self.requests = []
        self.messages = self

    def create(self, **kwargs):
        self.requests.append(json.loads(json.dumps(kwargs, default=str)))
        return self.responses.pop(0)


def tool_use(id_, name, input_):
    return NS(type="tool_use", id=id_, name=name, input=input_)


def text(t):
    return NS(type="text", text=t)


def reply(stop, *blocks):
    return NS(stop_reason=stop, content=list(blocks), usage=NS(input_tokens=100, output_tokens=20))


def test_agent_runs_tools_and_validates_citations(vault):
    client = FakeClient(
        [
            reply("tool_use", text("Searching."), tool_use("t1", "search_writeups", {"query": "robots"})),
            reply("tool_use", tool_use("t2", "read_writeup", {"note_id": "CTFs/robots"})),
            reply(
                "end_turn",
                text(
                    "Check /robots.txt for disallowed paths [CTFs/robots § Analysis]. "
                    "They aren't protected [CTFs/robots § Key Takeaways]. "
                    "Also see [CTFs/made-up § Solution]."
                ),
            ),
        ]
    )
    agent = WriteupsAgent(load_corpus(vault), client=client)
    result = agent.ask("Where do robots hide pages?")

    assert result.turns == 3
    assert [c.name for c in result.tool_calls] == ["search_writeups", "read_writeup"]
    assert result.cited_notes == ["CTFs/robots"]
    assert [c.note_id for c in result.invalid_citations] == ["CTFs/made-up"]
    assert (result.input_tokens, result.output_tokens) == (300, 60)

    # Tool results go back in a user turn, paired with the right tool_use id.
    third = client.requests[2]["messages"]
    assert third[-1]["role"] == "user"
    assert third[-1]["content"][0]["tool_use_id"] == "t2"
    assert "s3cr3t_r0b0ts" not in third[-1]["content"][0]["content"]


def test_agent_returns_tool_errors_to_model(vault):
    client = FakeClient(
        [
            reply("tool_use", tool_use("t1", "read_writeup", {"note_id": "CTFs/nope"})),
            reply("end_turn", text("The writeups don't cover this.")),
        ]
    )
    result = WriteupsAgent(load_corpus(vault), client=client).ask("?")
    sent = client.requests[1]["messages"][-1]["content"][0]
    assert sent["is_error"] is True and "Unknown writeup id" in sent["content"]
    assert result.tool_calls[0].is_error
    assert result.citations == []


def test_agent_forces_answer_on_last_turn(vault):
    loop = [reply("tool_use", tool_use(f"t{i}", "search_writeups", {"query": "x"})) for i in range(2)]
    client = FakeClient(loop + [reply("end_turn", text("Best answer so far."))])
    result = WriteupsAgent(load_corpus(vault), client=client, max_turns=3).ask("?")
    assert result.answer == "Best answer so far."
    assert result.stopped_early
    assert [r["tool_choice"]["type"] for r in client.requests] == ["auto", "auto", "none"]


def test_follow_up_keeps_history_and_reset_clears_it(vault):
    client = FakeClient([reply("end_turn", text("one")), reply("end_turn", text("two"))])
    agent = WriteupsAgent(load_corpus(vault), client=client)
    agent.ask("first")
    agent.ask("second")
    assert [m["role"] for m in client.requests[1]["messages"]] == ["user", "assistant", "user"]
    agent.reset()
    assert agent.history == []
