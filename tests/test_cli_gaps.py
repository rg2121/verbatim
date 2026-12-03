"""M6: `verbatim gaps` runs through v2's gaps graph, and shows what it found as v1 does.

Its flags stay: --limit caps the gaps proposed and --queries each Falsifier's
searches. --hide goes through the scoped corpus, so a hidden paper reaches no
agent, and a paper the corpus does not hold is refused, where v1 hid nothing. A
run that is not complete is marked first (I2).
"""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from helpers import chunked_corpus
from test_ask_graph import Embedder, Model, cite
from test_gaps_graph import CLAIM, FIRST, PAPERS, QUERIES, QUOTE, TOPIC, VAGUE
from verbatim import config
from verbatim.agents import graphs
from verbatim.cli import run as cli
from verbatim.corpus import CorpusStore


@pytest.fixture
def corpus(tmp_path: Path, monkeypatch) -> Path:
    with chunked_corpus(tmp_path, PAPERS):
        pass
    monkeypatch.setattr(config, "CHECKPOINTS_PATH", tmp_path / "checkpoints.db")
    monkeypatch.setattr("verbatim.cli.FastEmbedEmbedder", lambda **options: Embedder())
    return tmp_path / "corpus.db"


def gaps(monkeypatch, corpus: Path, model: Model, *argv: str) -> list[str | None]:
    """Run `verbatim gaps` on a scripted model; returns the --llm each client was built with."""
    built: list[str | None] = []

    def roles(llm=None, **options):
        built.append(llm)
        return model

    monkeypatch.setattr("verbatim.cli.RoleCompletion", roles)
    monkeypatch.setattr("sys.argv", ["verbatim", "gaps", *argv, "--state", str(corpus)])
    cli()
    return built


def chunk_of(corpus: Path, paper: str) -> str:
    with CorpusStore(corpus) as store:
        return store.chunks_for_paper(paper)[0].chunk_id


def runs(corpus: Path) -> list[dict]:
    with CorpusStore(corpus) as store:
        rows = store.connection.execute(
            "SELECT outputs_json, ok FROM runs WHERE command = 'gaps' ORDER BY started_at").fetchall()
    return [{"outputs": json.loads(o or "{}"), "ok": ok} for o, ok in rows]


def test_gaps_runs_through_v2_and_shows_what_it_found_as_v1_does(corpus: Path, monkeypatch, capsys) -> None:
    refutes = cite(f"{QUOTE} [1].", (1, chunk_of(corpus, FIRST), QUOTE))
    built = gaps(monkeypatch, corpus, Model(f"GAP: {CLAIM}\nGAP: {VAGUE}\n", QUERIES, refutes), TOPIC,
                 "--llm", "a-model")
    out = capsys.readouterr().out
    # v1's own rendering: the counts, each finding, and what was never checkable.
    assert out.startswith(f"{TOPIC}\n\n  1 gap(s) proposed, 1 refuted, 0 stood, 0 unproven\n")
    assert f'  [REFUTED] {CLAIM}\n    refuted by {FIRST}: "{QUOTE}"\n' in out
    assert f"  1 claim(s) rejected as unfalsifiable:\n    {VAGUE}\n" in out
    assert "  the team: prospector, falsifier, writer\n  3 model calls" in out
    assert built == ["a-model"]
    [recorded] = runs(corpus)
    assert recorded["ok"] == 1 and recorded["outputs"] == {
        "status": "complete", "proposed": 1, "refuted": 1, "stood": 0, "unfalsifiable": 1, "calls": 3}


def test_a_hidden_paper_reaches_no_agent_and_the_output_says_so(corpus: Path, monkeypatch, capsys) -> None:
    refutes = cite(f"{QUOTE} [1].", (1, chunk_of(corpus, FIRST), QUOTE))
    model = Model(f"GAP: {CLAIM}\n", QUERIES, refutes)
    gaps(monkeypatch, corpus, model, TOPIC, "--hide", FIRST)
    out = capsys.readouterr().out
    assert "[REFUTED]" not in out and "  1 paper(s) were hidden from every agent." in out
    assert all(PAPERS[FIRST][0] not in user for _, _, user in model.calls)


def test_a_paper_to_hide_must_be_in_the_corpus(corpus: Path, monkeypatch) -> None:
    with pytest.raises(SystemExit, match="no paper 2699.99999 in this corpus to hide"):
        gaps(monkeypatch, corpus, Model(), TOPIC, "--hide", "2699.99999v1")


def test_the_limit_and_queries_flags_reach_the_run(corpus: Path, monkeypatch) -> None:
    seen: dict = {}

    def capture(topic, deps, **options):
        seen.update(topic=topic, deps=deps)
        return graphs.Outcome("complete", None, None, "", None, (), {"findings": [], "rejected": []})

    monkeypatch.setattr(graphs, "run", capture)
    gaps(monkeypatch, corpus, Model(), TOPIC, "--limit", "2", "--queries", "3")
    assert (seen["topic"], seen["deps"].limit, seen["deps"].queries, seen["deps"].claims) == (TOPIC, 2, 3, ())


def test_a_gaps_run_that_fails_is_marked_and_fails_the_command(corpus: Path, monkeypatch, capsys) -> None:
    with pytest.raises(RuntimeError, match="the model server went away"):
        gaps(monkeypatch, corpus, Model(RuntimeError("the model server went away")), TOPIC)
    out = capsys.readouterr().out
    assert out.splitlines()[0] == "[failed] RuntimeError: the model server went away"
    assert "  the team: prospector\n" in out and runs(corpus)[0]["ok"] == 0
