"""M5c: `verbatim report` writes through v2's report graph.

Every v1 flag stays (plan, "How v1 flags map to v2"): --sections, --passages,
--max-per-paper, --use-compare and --no-subject-check as v1 has them; --workers
sections at once; --agents every round on ask --deep's budget; --critic sending
back a section whose passages leave a subject uncovered; --max-tokens and
--max-seconds bounding the run, and --max-attempts the rounds of sections.
--supervisor is refused: v2 has one supervisor. A report that is not complete is
marked first (I2), and one stopped short is resumed with --resume.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pytest

from test_ask_graph import FIRST, GOOD, SECOND, Model, cite
from test_cli_ask import chunk_of, corpus  # noqa: F401
from test_report_graph import DROPOUT, PLAN, REGULARISE, TOPIC, TRANSLATE
from verbatim.agents import runner
from verbatim.contracts import Budget
from verbatim.retrieval import default_search_options
from verbatim.cli import run as cli
from verbatim.corpus import CorpusStore


def written(corpus: Path) -> list[tuple[Any, ...]]:
    """Each section's replies for a clean draft: the subject, then the answer."""
    return [("Machine translation", cite(f"{GOOD} [1].", (1, chunk_of(corpus, FIRST), GOOD))),
            ("Regularisation", cite(f"{DROPOUT} [1].", (1, chunk_of(corpus, SECOND), DROPOUT)))]


def report(monkeypatch, corpus: Path, models: list[Model], *argv: str) -> list[str | None]:
    """Run `verbatim report` on scripted models: the first client built is the
    Editor's, each later one a section's, in the order they run. Returns the
    --llm each was built with."""
    built: list[str | None] = []
    given = iter(models)

    def roles(llm=None, **options):
        built.append(llm)
        return next(given)

    monkeypatch.setattr("verbatim.cli.RoleCompletion", roles)
    monkeypatch.setattr("sys.argv", ["verbatim", "report", *argv, "--state", str(corpus)])
    cli()
    return built


def runs(corpus: Path) -> list[dict]:
    with CorpusStore(corpus) as store:
        rows = store.connection.execute(
            "SELECT inputs_json, outputs_json, ok FROM runs WHERE command = 'report' ORDER BY started_at").fetchall()
    return [{"inputs": json.loads(i), "outputs": json.loads(o or "{}"), "ok": ok} for i, o, ok in rows]


# -- writing ------------------------------------------------------------------------------


def test_report_writes_through_v2s_report_graph(corpus: Path, monkeypatch, capsys) -> None:
    report(monkeypatch, corpus, [Model(PLAN), *(Model(*replies) for replies in written(corpus))], TOPIC)
    out = capsys.readouterr().out
    # Progress as v1 prints it, then v1's markdown, then how it was made.
    assert out.startswith(f"  [1/2] {TRANSLATE}\n  [2/2] {REGULARISE}\n\n# {TOPIC}\n")
    assert f"## {TRANSLATE}\n\n{GOOD} [1]." in out and f"## {REGULARISE}\n\n{DROPOUT} [2]." in out
    assert "\n## References\n" in out and "\n## How this review was made\n" in out
    assert "  the team: editor, describer, writer, describer, writer" in out
    assert "  5 model calls, 50 tokens in, 25 out" in out
    [recorded] = runs(corpus)
    assert recorded["ok"] == 1 and recorded["inputs"]["resumed"] is False
    assert recorded["outputs"] == {"status": "complete", "sections": 2, "citations": 2, "rejected": 0,
                                   "declined": 0, "escalations": 0, "calls": 5}


def test_a_report_that_is_not_complete_is_marked_first_and_in_its_file(corpus: Path, monkeypatch, capsys,
                                                                       tmp_path: Path) -> None:
    out_file = tmp_path / "review.md"
    report(monkeypatch, corpus, [Model(PLAN), Model(*written(corpus)[0])], TOPIC, "--max-attempts", "1",
           "--out", str(out_file))
    mark = (f'[incomplete (budget)] section 2, "{REGULARISE}", ended budget_exhausted: the report\'s limit of 1 '
            "section attempt was reached")
    out = capsys.readouterr().out
    assert out.splitlines()[1:3] == [mark, f"Wrote {out_file}"]
    assert out_file.read_text().startswith(f"{mark}\n\n# {TOPIC}\n")
    assert runs(corpus)[0]["outputs"]["status"] == "budget_exhausted"


def test_a_report_that_fails_is_marked_fails_the_command_and_can_be_resumed(corpus: Path, monkeypatch,
                                                                            capsys) -> None:
    first, second = written(corpus)
    with pytest.raises(RuntimeError, match="the model server went away"):
        report(monkeypatch, corpus, [Model(PLAN), Model(*first), Model(second[0], RuntimeError(
            "the model server went away"))], TOPIC)
    captured = capsys.readouterr()
    assert "[failed] RuntimeError: the model server went away" in captured.out
    assert "go on with `verbatim report --resume" in captured.err
    assert runs(corpus)[0]["ok"] == 0
    again = Model(second[1])
    report(monkeypatch, corpus, [Model(), again], "--resume")
    assert f"## {REGULARISE}\n\n{DROPOUT} [2]." in capsys.readouterr().out
    assert [kind for kind, _, _ in again.calls] == ["complete"]
    assert [r["inputs"]["resumed"] for r in runs(corpus)] == [False, True]


# -- the flags ----------------------------------------------------------------------------


def asked(monkeypatch, corpus: Path, *flags: str) -> dict:
    """What `report` hands runner.run, the run itself left out."""
    seen: dict = {}

    def capture(topic, deps, **options):
        seen.update(topic=topic, deps=deps, **options)
        return runner.Outcome("complete", None, None, "", None, (), {"topic": topic})

    monkeypatch.setattr(runner, "run", capture)
    seen["llm"] = report(monkeypatch, corpus, [Model(), Model()], TOPIC, *flags)
    return seen


def test_by_default_a_report_is_v1s_report_agents_written_by_plain_asks(corpus: Path, monkeypatch) -> None:
    deps = asked(monkeypatch, corpus)["deps"]
    assert deps.search == {"limit": 6, "max_per_paper": 2, **default_search_options(), "use_compare": False}
    assert (deps.sections, deps.workers, deps.subject_check, deps.deep, deps.critic) == (4, 1, True, False, False)
    assert deps.budget == Budget()


@pytest.mark.parametrize(("flags", "check"), [
    (["--sections", "3"], lambda deps: deps.sections == 3),
    (["--passages", "5", "--max-per-paper", "1"],
     lambda deps: (deps.search["limit"], deps.search["max_per_paper"]) == (5, 1)),
    (["--use-compare"], lambda deps: deps.search["use_compare"] and deps.retrieval["use_compare"]),
    (["--no-subject-check"], lambda deps: not deps.subject_check),
    (["--workers", "2"], lambda deps: deps.workers == 2),
    (["--agents"], lambda deps: deps.deep),
    (["--agents", "--use-compare"], lambda deps: deps.deep and deps.search["use_compare"]),  # v1 refused this
    (["--critic"], lambda deps: deps.critic),
    (["--max-tokens", "900", "--max-seconds", "60", "--max-attempts", "7"],
     lambda deps: (deps.budget.max_tokens, deps.budget.max_seconds, deps.budget.max_attempts) == (900, 60.0, 7)),
])
def test_each_flag_reaches_the_run(corpus: Path, monkeypatch, flags: list[str], check) -> None:
    assert check(asked(monkeypatch, corpus, *flags)["deps"])


def test_the_model_flag_builds_every_client_on_it(corpus: Path, monkeypatch) -> None:
    first, second = written(corpus)
    built = report(monkeypatch, corpus, [Model(PLAN), Model(*first), Model(*second)], TOPIC, "--llm", "a-model")
    assert built == ["a-model"] * 3  # the Editor's and each section's


def test_supervisor_is_refused_v2_has_one(corpus: Path, monkeypatch) -> None:
    with pytest.raises(SystemExit, match="--supervisor is gone"):
        report(monkeypatch, corpus, [], TOPIC, "--supervisor", "langgraph")


# -- stopped reports ----------------------------------------------------------------------


def stop(monkeypatch, corpus: Path, capsys) -> str:
    """Write a report, stopping at its section's writer as Ctrl-C would; returns its id."""
    with pytest.raises(SystemExit) as stopped:
        report(monkeypatch, corpus, [Model(TRANSLATE), Model("Machine translation", KeyboardInterrupt())], TOPIC)
    assert stopped.value.code == 130
    return capsys.readouterr().err.split("--resume ")[1].split("`")[0]


def test_stopped_reports_are_listed_resumed_and_discarded_apart_from_asks(corpus: Path, monkeypatch,
                                                                          capsys) -> None:
    older, newer = stop(monkeypatch, corpus, capsys), stop(monkeypatch, corpus, capsys)
    report(monkeypatch, corpus, [], "--stopped")
    lines = capsys.readouterr().out.splitlines()
    assert lines[0] == "2 stopped reports, the latest first; go on with one with `verbatim report --resume RUN`"
    assert [line.split()[0] for line in lines[1:]] == [newer, older]
    assert lines[1].endswith(f"  3 model calls  {TOPIC}")  # the plan, the subject check, the call Ctrl-C stopped
    monkeypatch.setattr("sys.argv", ["verbatim", "ask", "--stopped", "--state", str(corpus)])
    cli()
    assert capsys.readouterr().out == "no stopped runs\n"
    report(monkeypatch, corpus, [Model(), Model(written(corpus)[0][1])], "--resume")
    assert f"## {TRANSLATE}\n\n{GOOD} [1]." in capsys.readouterr().out
    report(monkeypatch, corpus, [], "--discard", older)
    assert capsys.readouterr().out == f"discarded {older}\n"
    report(monkeypatch, corpus, [], "--stopped")
    assert capsys.readouterr().out == "no stopped reports\n"


@pytest.mark.parametrize(("argv", "says"), [
    ([TOPIC, "--stopped"], "--stopped lists the stopped reports; drop the topic"),
    ([TOPIC, "--resume"], "--resume goes on with a stopped report's own topic; drop the topic"),
    (["--stopped", "--resume"], "name one of --resume, --stopped and --discard"),
    (["--resume", "--sections", "3"], "--sections has no effect with --resume"),
    (["--discard", "abc123", "--critic"], "--critic has no effect with --discard"),
    (["--discard", "abc123"], "no stopped run abc123"),
    (["--resume"], "no stopped report to resume"),
    ([], "report needs a topic, or --resume to go on with a stopped report"),
])
def test_listing_resuming_and_discarding_refuse_what_they_would_ignore(corpus: Path, monkeypatch, argv,
                                                                       says) -> None:
    with pytest.raises(SystemExit, match=says):
        report(monkeypatch, corpus, [], *argv)
