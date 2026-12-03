"""M6: `verbatim gaps` runs through v2's gaps graph, and shows what it found as v1 does.

Its flags stay: --limit caps the gaps proposed and --queries each Falsifier's
searches. --hide goes through the scoped corpus, so a hidden paper reaches no
agent, and a paper the corpus does not hold is refused, where v1 hid nothing. A
run that is not complete is marked first (I2). One stopped short goes on with
--resume, with the settings it was asked with, as a report does.
"""

from __future__ import annotations

import json
import re
from pathlib import Path

import pytest

from helpers import chunked_corpus
from test_ask_graph import Embedder, Model, cite
from test_cli_ask import DECLINED
from test_gaps_graph import CLAIM, FIRST, PAPERS, QUERIES, QUOTE, TOPIC, TWO, VAGUE
from verbatim import config
from verbatim.agents import runner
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
            "SELECT inputs_json, outputs_json, ok FROM runs WHERE command = 'gaps' ORDER BY started_at").fetchall()
    return [{"inputs": json.loads(i), "outputs": json.loads(o or "{}"), "ok": ok} for i, o, ok in rows]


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
        return runner.Outcome("complete", None, None, "", None, (), {"findings": [], "rejected": []})

    monkeypatch.setattr(runner, "run", capture)
    gaps(monkeypatch, corpus, Model(), TOPIC, "--limit", "2", "--queries", "3")
    assert (seen["topic"], seen["deps"].limit, seen["deps"].queries, seen["deps"].claims) == (TOPIC, 2, 3, ())


def test_a_gaps_run_that_fails_is_marked_fails_the_command_and_can_be_resumed(corpus: Path, monkeypatch,
                                                                              capsys) -> None:
    with pytest.raises(RuntimeError, match="the model server went away"):
        gaps(monkeypatch, corpus, Model(RuntimeError("the model server went away")), TOPIC)
    captured = capsys.readouterr()
    assert captured.out.splitlines()[0] == "[failed] RuntimeError: the model server went away"
    assert "  the team: prospector\n" in captured.out and runs(corpus)[0]["ok"] == 0
    assert "the run is saved: go on with `verbatim gaps --resume" in captured.err
    refutes = cite(f"{QUOTE} [1].", (1, chunk_of(corpus, FIRST), QUOTE))
    gaps(monkeypatch, corpus, Model(f"GAP: {CLAIM}\n", QUERIES, refutes), "--resume")
    out = capsys.readouterr().out
    assert f"  [REFUTED] {CLAIM}\n" in out
    assert "  4 model calls" in out  # the Prospector's twice, its failed call counted with the rest (I5)
    assert [run["inputs"]["resumed"] for run in runs(corpus)] == [False, True]


# -- stopped gaps runs ----------------------------------------------------------------------


def stop(monkeypatch, corpus: Path, capsys, *argv: str) -> str:
    """Find a topic's gaps, stopping in the second Falsifier's writer call as Ctrl-C would; returns its id."""
    with pytest.raises(SystemExit) as stopped:
        gaps(monkeypatch, corpus, Model(TWO, QUERIES, DECLINED, QUERIES, KeyboardInterrupt()), TOPIC, *argv)
    assert stopped.value.code == 130
    return capsys.readouterr().err.split("--resume ")[1].split("`")[0]


def test_stopped_gaps_runs_are_listed_resumed_and_discarded_apart_from_reports(corpus: Path, monkeypatch,
                                                                              capsys) -> None:
    older, newer = stop(monkeypatch, corpus, capsys), stop(monkeypatch, corpus, capsys)
    gaps(monkeypatch, corpus, Model(), "--stopped")
    lines = capsys.readouterr().out.splitlines()
    assert lines[0] == "2 stopped gaps runs, the latest first; go on with one with `verbatim gaps --resume RUN`"
    assert [line.split()[0] for line in lines[1:]] == [newer, older]
    # The Prospector's call, the first Falsifier's two, and the second's two that Ctrl-C cut short (I5).
    assert lines[1].endswith(f"  5 model calls  {TOPIC}")
    monkeypatch.setattr("sys.argv", ["verbatim", "report", "--stopped", "--state", str(corpus)])
    cli()
    assert capsys.readouterr().out == "no stopped reports\n"
    gaps(monkeypatch, corpus, Model(QUERIES, DECLINED), "--resume")
    captured = capsys.readouterr()
    assert captured.err.startswith(f"going on with gaps run {newer}: {TOPIC}\n")
    assert "  2 gap(s) proposed, 0 refuted, 2 stood, 0 unproven\n" in captured.out
    assert "  7 model calls" in captured.out  # the second Falsifier's two again, every call once
    gaps(monkeypatch, corpus, Model(), "--discard", older)
    assert capsys.readouterr().out == f"discarded {older}\n"
    gaps(monkeypatch, corpus, Model(), "--stopped")
    assert capsys.readouterr().out == "no stopped gaps runs\n"


def test_a_resumed_gaps_run_keeps_the_settings_it_was_asked_with(corpus: Path, monkeypatch, capsys) -> None:
    embedders: list[str] = []
    monkeypatch.setattr("verbatim.cli.FastEmbedEmbedder",
                        lambda model_name, **options: embedders.append(model_name) or Embedder())
    thread = stop(monkeypatch, corpus, capsys, "--limit", "2", "--queries", "3", "--hide", FIRST,
                  "--model", "an-embedder", "--llm", "a-model")
    seen: dict = {}

    def capture(topic, deps, **options):
        seen.update(topic=topic, deps=deps, **options)
        return runner.Outcome("complete", None, None, "", None, (), {"findings": [], "rejected": []})

    monkeypatch.setattr(runner, "run", capture)
    built = gaps(monkeypatch, corpus, Model(), "--resume", thread)
    deps = seen["deps"]
    assert (seen["topic"], seen["thread_id"], seen["resume"]) == (TOPIC, thread, True)
    assert (deps.limit, deps.queries, deps.scope.hidden) == (2, 3, ("2609.00001",))
    assert (embedders, built) == (["an-embedder", "an-embedder"], ["a-model"])
    assert "  1 paper(s) were hidden from every agent." in capsys.readouterr().out


def test_a_paper_hidden_when_a_run_began_stays_hidden_when_it_goes_on(corpus: Path, monkeypatch, capsys) -> None:
    stop(monkeypatch, corpus, capsys, "--hide", FIRST)
    model = Model(QUERIES, cite(f"{QUOTE} [1].", (1, chunk_of(corpus, FIRST), QUOTE)))
    gaps(monkeypatch, corpus, model, "--resume")
    out = capsys.readouterr().out
    # The Falsifier going on searches all but the hidden paper, so it cannot cite it (I11).
    assert "[REFUTED]" not in out and "  1 paper(s) were hidden from every agent." in out
    assert all(PAPERS[FIRST][0] not in user for _, _, user in model.calls)


def test_a_gaps_run_goes_on_only_on_the_corpus_it_read(corpus: Path, monkeypatch, capsys, tmp_path: Path) -> None:
    stop(monkeypatch, corpus, capsys)
    monkeypatch.setattr("sys.argv", ["verbatim", "gaps", "--resume", "--state", str(tmp_path / "other.db")])
    with pytest.raises(SystemExit, match=re.escape(f"this gaps run read {corpus.resolve()}: resume it with --state")):
        cli()


@pytest.mark.parametrize(("argv", "says"), [
    ([TOPIC, "--stopped"], "--stopped lists the stopped gaps runs; drop the topic"),
    ([TOPIC, "--resume"], "--resume goes on with a stopped gaps run's own topic; drop the topic"),
    (["--stopped", "--resume"], "name one of --resume, --stopped and --discard"),
    (["--resume", "--limit", "2"], "--limit has no effect with --resume"),
    (["--resume", "--hide", FIRST], "--hide has no effect with --resume"),
    (["--discard", "abc123", "--queries", "2"], "--queries has no effect with --discard"),
    (["--discard", "abc123"], "no stopped run abc123"),
    (["--resume"], "no stopped gaps run to resume"),
    (["--resume", "abc123"], "no stopped gaps run abc123"),
    ([], "gaps needs a topic, or --resume to go on with a stopped gaps run"),
])
def test_listing_resuming_and_discarding_refuse_what_they_would_ignore(corpus: Path, monkeypatch, argv,
                                                                       says) -> None:
    with pytest.raises(SystemExit, match=says):
        gaps(monkeypatch, corpus, Model(), *argv)
