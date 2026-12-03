"""M4: `verbatim team` answers through v2's Lead, asked to work as v1's team did.

v1's team planned at most --tasks tasks, searched each and searched against it,
and wanted --needs passages a task; --max-steps capped its board's steps. v2's
Lead is asked to split the question into at most --tasks parts, research each
with a BRIEF of its own and have a skeptic test what most needs it, and is told
how many passages each research step found against --needs; --max-steps caps its
turns. A team run researches first, on ask --deep's budget, and is shown, saved
and resumed as an ask is.
"""

from __future__ import annotations

import json
from pathlib import Path
from types import SimpleNamespace

import pytest

from test_ask_graph import FIRST, GOOD, QUESTION, Model, cite
from test_cli_ask import ask, chunk_of, corpus  # noqa: F401 - corpus is a fixture
from verbatim import config
from verbatim.agents import ask_graph, runner
from verbatim.agents.runtime import checkpoints
from verbatim.agents.state import Evidence, Found
from verbatim.cli import from_skeptic, run as cli
from verbatim.corpus import CorpusStore

RESEARCH = ("NEXT: researcher, skeptic\nBRIEF: the BLEU score\nCLAIM: it translates well",
            "CALL: search_chunks\nquery: BLEU", "DONE: the score",
            "CALL: search_chunks\nquery: dropout", "DONE: nothing against it")


def team(monkeypatch, corpus: Path, model: Model, *argv: str) -> None:
    monkeypatch.setattr("verbatim.cli.RoleCompletion", lambda llm=None, **options: model)
    monkeypatch.setattr("sys.argv", ["verbatim", "team", *argv, "--state", str(corpus)])
    cli()


def recorded(corpus: Path) -> list[tuple[str, dict, dict]]:
    with CorpusStore(corpus) as store:
        rows = store.connection.execute(
            "SELECT command, inputs_json, outputs_json FROM runs ORDER BY started_at").fetchall()
    return [(command, json.loads(i), json.loads(o or "{}")) for command, i, o in rows]


def test_team_researches_each_part_tests_one_and_answers_as_ask_shows_it(corpus: Path, monkeypatch,
                                                                          capsys) -> None:
    first = chunk_of(corpus, FIRST)
    # Once research has run, code sends the run to the writer, as v1's team writes (the review of option 1).
    model = Model("Machine translation results", *RESEARCH, cite(f"{GOOD} [1].", (1, first, GOOD)))
    team(monkeypatch, corpus, model, QUESTION, "--tasks", "2", "--needs", "3")
    view = model.calls[1][2]
    assert ("ASKED OF YOU: Split the question into the parts that must be established before it can be "
            "answered, at most 2.") in view
    assert "has found at least 3 passages for it" in view
    assert "LIMITS: 29 model calls left, 25 of them for research; 6 writer attempts left" in view  # ask --deep's
    assert "STEPS YOU CAN QUEUE: researcher, skeptic, writer, verifier\n" in view  # research first
    printed = capsys.readouterr().out
    assert printed.startswith(f"{GOOD} [1].\n")
    assert "\n  0 of 1 citation rest on a passage only the skeptic found\n" in printed
    assert "  the team: describer, lead, researcher (2 calls), skeptic (2 calls), writer\n" in printed
    [(command, inputs, outputs)] = recorded(corpus)
    assert command == "team" and inputs["tasks"] == 2 and outputs["status"] == "complete"


def test_max_steps_caps_the_leads_turns(corpus: Path, monkeypatch, capsys) -> None:
    first = chunk_of(corpus, FIRST)
    team(monkeypatch, corpus, Model("Machine translation results", f"INSPECT: {first}", f"INSPECT: {first}"),
         QUESTION, "--max-steps", "2")
    assert capsys.readouterr().out.splitlines()[0] == "[incomplete (budget)] the Lead took its 2 turns"


def test_a_question_that_starts_with_a_dash_is_a_question(corpus: Path, monkeypatch, capsys) -> None:
    # Nothing matches it, so no subject is described; a team run researches before it may abstain.
    model = Model("NEXT: researcher\nBRIEF: deep", "CALL: search_chunks\nquery: deep", "DONE: nothing",
                  "ABSTAIN: not here")
    monkeypatch.setattr("verbatim.cli.RoleCompletion", lambda llm=None, **options: model)
    monkeypatch.setattr("sys.argv", ["verbatim", "team", "--state", str(corpus), "--", "--deep?"])
    cli()
    assert capsys.readouterr().out.splitlines()[0] == "[declined: the corpus does not answer this] not here"
    assert model.calls[0][2].startswith("QUESTION: --deep?\n")


def test_the_team_brief_names_the_queues_limit() -> None:
    from verbatim.agents.contract import MAX_QUEUE

    assert f"(a NEXT line holds at most {MAX_QUEUE} steps)" in ask_graph.TEAM_INSTRUCTION.format(tasks=3, needs=2)


@pytest.mark.parametrize("flag", ["--tasks", "--needs", "--max-steps"])
def test_a_count_below_one_is_refused(corpus: Path, monkeypatch, flag: str) -> None:
    with pytest.raises(SystemExit, match=f"error: {flag} must be at least 1"):
        team(monkeypatch, corpus, Model(), QUESTION, flag, "0")


def test_a_stopped_team_run_is_listed_as_such_and_resumed_as_a_team(corpus: Path, monkeypatch, capsys) -> None:
    first = chunk_of(corpus, FIRST)
    declined = {"answer": "Not said.", "citations": []}  # not clean, so the Lead is asked again
    with pytest.raises(SystemExit) as stopped:
        team(monkeypatch, corpus, Model("Machine translation results", "NEXT: writer", declined,
                                        KeyboardInterrupt()), QUESTION, "--tasks", "2")
    assert stopped.value.code == 130
    thread = capsys.readouterr().err.split("--resume ")[1].split("`")[0]
    ask(monkeypatch, corpus, Model(), "--stopped")
    assert f"{thread}  " in (listed := capsys.readouterr().out) and f"{QUESTION}  (team)" in listed
    resumed = Model("NEXT: writer", cite(f"{GOOD} [1].", (1, first, GOOD)))
    ask(monkeypatch, corpus, resumed, "--resume", thread)
    assert "at most 2." in resumed.calls[0][2]  # the Lead still reads the team's brief
    printed = capsys.readouterr().out
    assert printed.startswith(f"{GOOD} [1].\n") and "rest on a passage only the skeptic found" in printed
    assert [command for command, _, _ in recorded(corpus)] == ["team", "team"]
    with checkpoints(config.CHECKPOINTS_PATH) as saver:
        assert runner.latest_thread(saver) is None


def test_the_skeptics_share_counts_citations_on_passages_only_it_found() -> None:
    def found(agent: str, stance: str = "direct") -> Found:
        return Found(round=1, task="t", query="q", rank=1, agent=agent, stance=stance)

    board = [Evidence("a", "p1", (found("opening"),)),
             Evidence("b", "p2", (found("skeptic", "adversarial"),)),
             Evidence("c", "p3", (found("researcher"), found("skeptic", "adversarial")))]
    cited = SimpleNamespace(citations=[SimpleNamespace(chunk_id=chunk) for chunk in ("a", "b", "c", "b")])
    assert from_skeptic(board, cited) == (2, 4)  # b twice; c a researcher found too
    assert from_skeptic(board, SimpleNamespace(citations=[])) == (0, 0)


def test_team_settings_are_asks_with_the_teams_flags(corpus: Path) -> None:
    from verbatim.cli import build_parser, team_settings

    args = build_parser().parse_args(["team", QUESTION, "--state", str(corpus), "--llm", "a-model",
                                      "--tasks", "4", "--needs", "1", "--max-steps", "20"])
    settings = team_settings(args)
    asked = build_parser().parse_args(["ask", QUESTION, "--state", str(corpus), "--llm", "a-model"])
    from verbatim.cli import ask_settings

    assert settings == ask_settings(asked) | {"team": {"tasks": 4, "needs": 1, "max_steps": 20}}
    deps = ask_graph.ask_deps(settings, None, None, None)
    assert (deps.budget, deps.max_turns, deps.needs, deps.plain) == (ask_graph.TEAM_BUDGET, 20, 1, False)
    assert deps.v1_moves and deps.research_once  # the M4a pilot: v1's moves, and research once before writing
    assert deps.instructions == (ask_graph.TEAM_INSTRUCTION.format(tasks=4, needs=1),)
    plain = ask_graph.ask_deps(ask_settings(asked), None, None, None)
    assert (plain.max_turns, plain.needs) == (ask_graph.MAX_LEAD_TURNS, None)
    assert plain.v1_moves and not plain.research_once
