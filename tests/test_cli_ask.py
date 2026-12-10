"""M3: `verbatim ask` answers through v2's team.

Every v1 flag stays (plan, "How v1 flags map to v2"): --deep is a larger budget,
--plan and --tools are what the asker asks of the Lead, --arxiv-id keeps the run
to one paper, with no research step, and the retrieval flags reach every search.
--supervisor is refused: v2 has one supervisor. Every result that is not complete
is marked (I2), and a run stopped short is resumed with --resume.
"""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from helpers import chunked_corpus
from test_ask_graph import FIRST, GOOD, OTHER, PASSAGE, QUESTION, SECOND, Embedder, Model, cite
from verbatim import config
from verbatim.agents import ask_graph, runner
from verbatim.agents.contract import LEAD_STEPS
from verbatim.agents.runtime import checkpoints
from verbatim.answers import FormatError
from verbatim.cli import run as cli
from verbatim.corpus import CorpusStore
from verbatim.retrieval import default_search_options


@pytest.fixture
def corpus(tmp_path: Path, monkeypatch) -> Path:
    with chunked_corpus(tmp_path, {FIRST: [PASSAGE], SECOND: [OTHER]}):
        pass
    monkeypatch.setattr(config, "CHECKPOINTS_PATH", tmp_path / "checkpoints.db")
    monkeypatch.setattr("verbatim.cli.FastEmbedEmbedder", lambda **options: Embedder())
    return tmp_path / "corpus.db"


def ask(monkeypatch, corpus: Path, model: Model, *argv: str) -> dict:
    """Run `verbatim ask` on a scripted model; returns what RoleCompletion was given."""
    given: dict = {}

    def roles(llm=None, **options):
        given["llm"] = llm
        return model

    monkeypatch.setattr("verbatim.cli.RoleCompletion", roles)
    monkeypatch.setattr("sys.argv", ["verbatim", "ask", *argv, "--state", str(corpus)])
    cli()
    return given


def chunk_of(corpus: Path, paper: str) -> str:
    with CorpusStore(corpus) as store:
        return store.chunks_for_paper(paper)[0].chunk_id


def runs(corpus: Path) -> list[dict]:
    with CorpusStore(corpus) as store:
        rows = store.connection.execute(
            "SELECT inputs_json, outputs_json, ok FROM runs WHERE command = 'ask' ORDER BY started_at").fetchall()
    return [{"inputs": json.loads(i), "outputs": json.loads(o or "{}"), "ok": ok} for i, o, ok in rows]


# -- answering ----------------------------------------------------------------------------


def test_ask_answers_through_the_team(corpus: Path, monkeypatch, capsys) -> None:
    first = chunk_of(corpus, FIRST)
    model = Model("Machine translation results", cite(f"{GOOD} [1].", (1, first, GOOD)))
    ask(monkeypatch, corpus, model, QUESTION)
    printed = capsys.readouterr().out
    assert printed.startswith(f"{GOOD} [1].\n")  # complete: no mark
    assert "\nReferences\n" in printed and "2608.11111" in printed
    # Code sends a plain ask to the writer (the fourth dev pilot) and returns the clean attempt (M3c).
    assert "  the team: describer, writer\n" in printed
    assert "  2 model calls, 20 tokens in, 10 out" in printed
    with checkpoints(config.CHECKPOINTS_PATH) as saver:
        assert runner.latest_thread(saver) is None  # a finished run keeps no checkpoint
    [recorded] = runs(corpus)
    assert recorded["ok"] == 1
    assert recorded["outputs"] == {"status": "complete", "attempts": 1, "calls": 2, "passages": 2,
                                   "papers": 2, "citations": 1, "rejected": 0, "declined": False}


DECLINED = {"answer": "The passages do not say.", "citations": []}  # a plain ask returns it, as v1 does
# A first answer that could not be read, twice: what sends a plain ask to the Lead.
UNREADABLE = (FormatError("no", "an answer"),) * 2


@pytest.mark.parametrize(("replies", "first_line"), [
    (("Machine translation results", *UNREADABLE, "ABSTAIN: the passages discuss another subject"),
     "[declined: the corpus does not answer this] the passages discuss another subject"),
    (("Machine translation results", *UNREADABLE, "I am thinking.", "Still thinking."),
     "[incomplete (protocol)] the Lead's replies could not be used, twice"),
])
def test_a_result_that_is_not_complete_is_marked(corpus: Path, monkeypatch, capsys, replies, first_line) -> None:
    ask(monkeypatch, corpus, Model(*replies), QUESTION)
    assert capsys.readouterr().out.splitlines()[0] == first_line


def test_a_returned_answer_that_cites_nothing_is_marked_declined_and_still_shown(corpus: Path, monkeypatch,
                                                                                  capsys) -> None:
    ask(monkeypatch, corpus, Model("Machine translation results", DECLINED), QUESTION)
    assert capsys.readouterr().out.splitlines()[:2] == [
        "[declined: the corpus does not answer this] the answer cites no passage", "The passages do not say."]
    [recorded] = runs(corpus)
    assert (recorded["outputs"]["status"], recorded["outputs"]["declined"]) == ("abstained", True)


def test_a_failed_run_is_marked_fails_the_command_and_can_be_resumed(corpus: Path, monkeypatch, capsys) -> None:
    # Review of M3a: it exited 0 and was recorded as a success; v1's failure was neither.
    first = chunk_of(corpus, FIRST)
    failing = Model("Machine translation results", RuntimeError("the model server went away"))
    with pytest.raises(RuntimeError, match="the model server went away"):
        ask(monkeypatch, corpus, failing, QUESTION)
    captured = capsys.readouterr()
    assert captured.out.splitlines()[0] == "[failed] RuntimeError: the model server went away"
    assert "  the team: describer, writer" in captured.out
    assert "go on with `verbatim ask --resume" in captured.err
    [recorded] = runs(corpus)
    assert recorded["ok"] == 0 and recorded["outputs"]["status"] == "error"
    resumed = Model(cite(f"{GOOD} [1].", (1, first, GOOD)))
    ask(monkeypatch, corpus, resumed, "--resume")
    assert capsys.readouterr().out.startswith(f"{GOOD} [1].\n")
    assert [kind for kind, _, _ in resumed.calls] == ["complete"]


def test_a_stopped_run_is_resumed_with_the_settings_it_was_asked_with(corpus: Path, monkeypatch, capsys) -> None:
    first = chunk_of(corpus, FIRST)
    stopping = Model("Machine translation results", "NEXT: writer", KeyboardInterrupt())
    with pytest.raises(SystemExit) as stopped:
        ask(monkeypatch, corpus, stopping, QUESTION, "--deep", "--llm", "a-model")
    assert stopped.value.code == 130
    thread = capsys.readouterr().err.split("--resume ")[1].split("`")[0]
    seen: dict = {}
    real = ask_graph.ask_deps

    def recording(settings, *args, **options):
        seen["deps"] = real(settings, *args, **options)
        return seen["deps"]

    monkeypatch.setattr(ask_graph, "ask_deps", recording)
    given = ask(monkeypatch, corpus, Model(cite(f"{GOOD} [1].", (1, first, GOOD)), "FINAL: 1"),
                "--resume", thread)
    assert given["llm"] == "a-model" and seen["deps"].budget == ask_graph.DEEP_BUDGET
    assert capsys.readouterr().out.startswith(f"{GOOD} [1].\n")
    assert [r["inputs"]["resumed"] for r in runs(corpus)] == [False, True]


# -- the flags ----------------------------------------------------------------------------


def asked(monkeypatch, corpus: Path, *flags: str) -> dict:
    """What `ask` hands runner.run, the run itself left out."""
    seen: dict = {}

    def capture(question, deps, **options):
        seen.update(question=question, deps=deps, **options)
        return runner.Outcome("abstained", None, None, "stopped here", None, (), {})

    monkeypatch.setattr(runner, "run", capture)
    seen["llm"] = ask(monkeypatch, corpus, Model(), QUESTION, *flags)["llm"]
    return seen


def test_by_default_the_team_answers_on_a_small_budget_searching_as_v1(corpus: Path, monkeypatch) -> None:
    seen = asked(monkeypatch, corpus)
    deps = seen["deps"]
    ranking = {**default_search_options(), "use_compare": False}
    assert deps.budget == ask_graph.ASK_BUDGET and deps.steps == LEAD_STEPS and deps.instructions == ()
    assert deps.search == {"limit": config.ASK_PASSAGES, "arxiv_id": None,
                           "max_per_paper": config.ASK_MAX_PER_PAPER, "include_references": False, **ranking}
    assert deps.retrieval == {**ranking, "include_references": False}
    assert deps.subject_check and seen["llm"] is None and seen["resume"] is False
    assert deps.plain  # the M3b trial: a plain ask writes before it researches
    assert deps.v1_moves and not deps.research_once  # the M3c pilot: it takes v1's two moves
    assert seen["settings"]["passages"] == config.ASK_PASSAGES and seen["settings"]["deep"] is False


@pytest.mark.parametrize(("flags", "check"), [
    (["--deep"], lambda deps: deps.budget == ask_graph.DEEP_BUDGET and not (deps.plain or deps.v1_moves)),
    (["--plan"], lambda deps: deps.instructions == (ask_graph.PLAN_INSTRUCTION,) and not (deps.plain or deps.v1_moves)),
    (["--tools"],
     lambda deps: deps.instructions == (ask_graph.TOOLS_INSTRUCTION,) and not (deps.plain or deps.v1_moves)),
    (["--no-rerank"], lambda deps: deps.search["reranker"] is None and deps.retrieval["reranker"] is None),
    (["--no-graph"], lambda deps: not deps.search["use_graph"] and not deps.retrieval["use_graph"]),
    (["--use-compare"], lambda deps: deps.search["use_compare"] and deps.retrieval["use_compare"]),
    (["--include-references"],
     lambda deps: deps.search["include_references"] and deps.retrieval["include_references"]),
    (["--passages", "5", "--max-per-paper", "2"],
     lambda deps: (deps.search["limit"], deps.search["max_per_paper"]) == (5, 2)),
    (["--no-subject-check"], lambda deps: not deps.subject_check),
    (["--arxiv-id", "2608.11111v1"],
     lambda deps: deps.search["arxiv_id"] == "2608.11111v1" and deps.steps == ("writer", "verifier")
     and deps.instructions == (ask_graph.ONE_PAPER_INSTRUCTION.format(arxiv_id="2608.11111v1"),)),
])
def test_each_flag_reaches_the_run(corpus: Path, monkeypatch, flags: list[str], check) -> None:
    monkeypatch.setattr(config, "RERANKER", "colbert")  # the shipped default; the suite turns it off
    assert check(asked(monkeypatch, corpus, *flags)["deps"])


def test_the_reranker_is_on_unless_turned_off(corpus: Path, monkeypatch) -> None:
    from verbatim.reranking import shared_reranker

    monkeypatch.setattr(config, "RERANKER", "colbert")
    deps = asked(monkeypatch, corpus)["deps"]
    assert deps.search["reranker"] is shared_reranker("colbert") is deps.retrieval["reranker"]


def test_the_team_line_names_each_agent_once_for_a_run_of_its_calls() -> None:
    from verbatim.agents import runner
    from verbatim.agents.state import Step

    def team(ledger) -> str:
        return runner.team_line(runner.Outcome("complete", None, None, "", None, tuple(ledger), {}))

    names = ["describer", "lead", "researcher", "researcher", "researcher", "lead", "writer", "lead"]
    ledger = [Step(key=(n,), kind="model", name=name) for n, name in enumerate(names)]
    ledger.insert(3, Step(key=(2, 1), kind="tool", name="search_chunks"))
    assert team(ledger) == "describer, lead, researcher (3 calls), lead, writer, lead"
    assert team([]) == "no model call"


def test_the_model_flag_names_every_roles_model(corpus: Path, monkeypatch) -> None:
    assert asked(monkeypatch, corpus, "--llm", "from-flag")["llm"] == "from-flag"


@pytest.mark.parametrize(("argv", "says"), [
    ([QUESTION, "--supervisor", "langgraph"], "--supervisor is gone"),
    ([QUESTION, "--supervisor", "builtin"], "--supervisor is gone"),
    ([QUESTION, "--arxiv-id", "2608.11111v1", "--plan"], "--plan has no effect with --arxiv-id"),
    ([QUESTION, "--arxiv-id", "2608.11111v1", "--tools"], "--tools has no effect with --arxiv-id"),
    ([], "ask needs a question"),
    ([QUESTION, "--resume"], "--resume goes on with a stopped run's own question"),
    (["--resume", "--deep"], "--deep has no effect with --resume"),
    (["--resume", "--no-graph"], "--no-graph has no effect with --resume"),
    (["--resume", "abc123"], "no stopped run abc123"),
    (["--resume"], "no stopped run to resume"),
])
def test_ask_refuses_what_it_would_otherwise_ignore(corpus: Path, monkeypatch, argv, says) -> None:
    with pytest.raises(SystemExit, match=says):
        ask(monkeypatch, corpus, Model(), *argv)


def test_quoted_phrases_the_check_changed_are_shown(corpus: Path, monkeypatch, capsys) -> None:
    from verbatim.answers import Answer
    from verbatim.quotations import QuotationProblem

    answer = Answer(
        question="q", text="Flux threads every ring it meets [1].", citations=[], rejected=[],
        quotation_problems=[
            QuotationProblem(quote="threads every ring it meets", marker=1, found_in=None),
            QuotationProblem(quote="decohere quickly at higher temperatures", marker=1, found_in=2),
        ],
    )
    monkeypatch.setattr(runner, "run", lambda question, deps, **options: runner.Outcome(
        "complete", answer, None, "", None, (), {}))
    ask(monkeypatch, corpus, Model(), QUESTION)
    printed = capsys.readouterr().out
    assert ("! not word for word in a cited passage, so shown without quotation marks: "
            "'threads every ring it meets'") in printed
    assert "! quoted from [2], not [1]: 'decohere quickly at higher temperatures'" in printed



# -- the review of M3a ---------------------------------------------------------------------


def test_a_run_is_resumed_only_on_the_corpus_it_read(corpus: Path, tmp_path: Path, monkeypatch, capsys) -> None:
    import shutil

    stopping = Model("Machine translation results", KeyboardInterrupt())
    with pytest.raises(SystemExit):
        ask(monkeypatch, corpus, stopping, QUESTION)
    other = tmp_path / "other" / "corpus.db"
    other.parent.mkdir()
    shutil.copy(corpus, other)
    monkeypatch.setattr("sys.argv", ["verbatim", "ask", "--resume", "--state", str(other)])
    with pytest.raises(SystemExit, match=f"this run read {corpus.resolve()}: resume it with --state"):
        cli()


def test_ask_prints_what_the_answer_rests_on_and_what_it_rejected(corpus: Path, monkeypatch, capsys) -> None:
    first, second = chunk_of(corpus, FIRST), chunk_of(corpus, SECOND)
    flagged = cite(f"{GOOD} [1]. Dropout was applied to every sub-layer [2].",
                   (1, first, GOOD), (2, second, "Dropout of 0.2 was applied"))
    # v1's one repair writes the same draft again, and code returns the earlier of the two.
    model = Model("Machine translation results", flagged, "NEXT: writer", flagged)
    monkeypatch.setattr(config, "SUBJECT_WARN_BELOW", 1.5)  # closeness is 1.0 here
    ask(monkeypatch, corpus, model, QUESTION)
    printed = capsys.readouterr().out
    assert "  Answered from 2 passages in 2 papers." in printed
    assert "  Those passages are about: Machine translation results" in printed
    assert "  ! these passages are about: Machine translation results" in printed
    assert ("! rejected citation (quoted text does not appear in the cited passage): "
            "'Dropout of 0.2 was applied'") in printed


def test_what_an_answer_rests_on_is_the_returned_attempts_passages(corpus: Path, monkeypatch, capsys) -> None:
    second = chunk_of(corpus, SECOND)
    sentence = "Dropout of 0.1 was applied to the output of each sub-layer of the model"
    model = Model("Machine translation results", *UNREADABLE, f"NEXT: writer\nPASSAGES: {second}",
                  cite(f"{sentence} [1].", (1, second, sentence)))
    ask(monkeypatch, corpus, model, QUESTION)
    assert "  Answered from 1 passages in 1 paper." in capsys.readouterr().out
    [recorded] = runs(corpus)
    assert (recorded["outputs"]["passages"], recorded["outputs"]["papers"]) == (1, 1)


def test_with_no_answer_it_says_what_was_searched_not_answered(corpus: Path, monkeypatch, capsys) -> None:
    ask(monkeypatch, corpus, Model("Machine translation results", *UNREADABLE, "ABSTAIN: off topic"), QUESTION)
    printed = capsys.readouterr().out
    assert "  Searched 2 passages in 2 papers." in printed and "Answered from" not in printed
    [recorded] = runs(corpus)
    assert recorded["outputs"]["declined"] is True and recorded["outputs"]["status"] == "abstained"
    assert recorded["inputs"]["thread"] and recorded["inputs"]["resumed"] is False


def test_the_embedding_model_flag_reaches_the_run(corpus: Path, monkeypatch) -> None:
    named: list = []
    monkeypatch.setattr("verbatim.cli.FastEmbedEmbedder",
                        lambda model_name=None, **options: named.append(model_name) or Embedder())
    ask(monkeypatch, corpus, Model("Machine translation results", *UNREADABLE, "ABSTAIN: off topic"), QUESTION,
        "--model", "another/embedder")
    assert named == ["another/embedder"]


def test_the_budgets_are_the_ones_the_pilot_checks() -> None:
    # The pilot measures them against the cost and budget gates; a change is a decision.
    from verbatim.contracts import Budget

    assert ask_graph.ASK_BUDGET == Budget(max_calls=12, max_attempts=3)
    assert ask_graph.DEEP_BUDGET == Budget(max_calls=30, max_attempts=6)


def test_the_image_keeps_every_data_path_on_its_volume() -> None:
    # Review of M3a: the checkpoint file was written inside the container, which
    # `docker compose run --rm` throws away, so a stopped run could not be resumed.
    import re

    root = Path(__file__).resolve().parent.parent
    image = dict(re.findall(r"(VERBATIM_[A-Z_]+)=(\S+)", (root / "Dockerfile").read_text()))
    kept = re.findall(r'_path\("(VERBATIM_[A-Z_]+)", "data/', (root / "src/verbatim/config.py").read_text())
    assert "VERBATIM_CHECKPOINTS_PATH" in kept
    assert [name for name in kept if not image.get(name, "").startswith("/data/")] == []


# -- M3b: stopped runs, listed and discarded; a run going on elsewhere ----------------------


def stop(monkeypatch, corpus: Path, capsys) -> str:
    """Ask, stopping at the writer as Ctrl-C would; returns the run's id."""
    with pytest.raises(SystemExit):
        ask(monkeypatch, corpus, Model("Machine translation results", KeyboardInterrupt()), QUESTION)
    return capsys.readouterr().err.split("--resume ")[1].split("`")[0]


def test_stopped_runs_are_listed_newest_first_and_discarded(corpus: Path, monkeypatch, capsys) -> None:
    older, newer = stop(monkeypatch, corpus, capsys), stop(monkeypatch, corpus, capsys)
    ask(monkeypatch, corpus, Model(), "--stopped")
    lines = capsys.readouterr().out.splitlines()
    assert lines[0] == "2 stopped runs, the latest first; go on with one with `verbatim ask --resume RUN`"
    assert [line.split()[0] for line in lines[1:]] == [newer, older]
    assert lines[1].endswith(f"  2 model calls  {QUESTION}")  # the subject check, and the call Ctrl-C stopped
    ask(monkeypatch, corpus, Model(), "--discard", older, newer)
    assert capsys.readouterr().out.splitlines() == [f"discarded {older}", f"discarded {newer}"]
    ask(monkeypatch, corpus, Model(), "--stopped")
    assert capsys.readouterr().out == "no stopped runs\n"


def test_a_stopped_run_on_another_corpus_says_which(corpus: Path, tmp_path: Path, monkeypatch, capsys) -> None:
    import shutil

    thread = stop(monkeypatch, corpus, capsys)
    other = tmp_path / "other" / "corpus.db"
    other.parent.mkdir()
    shutil.copy(corpus, other)
    monkeypatch.setattr("sys.argv", ["verbatim", "ask", "--stopped", "--state", str(other)])
    cli()
    [line] = capsys.readouterr().out.splitlines()[1:]
    assert line.startswith(thread) and line.endswith(f"  (read {corpus.resolve()})")


def test_a_run_still_going_elsewhere_is_neither_resumed_nor_discarded(corpus: Path, monkeypatch, capsys) -> None:
    from helpers import held_elsewhere

    thread = stop(monkeypatch, corpus, capsys)
    with checkpoints(config.CHECKPOINTS_PATH) as saver, held_elsewhere(saver, thread):
        for argv in (["--resume", thread], ["--discard", thread]):
            with pytest.raises(SystemExit, match=f"error: run {thread} is still going in another process"):
                ask(monkeypatch, corpus, Model(), *argv)
        with pytest.raises(SystemExit, match="no stopped run to resume"):  # the latest passes it by
            ask(monkeypatch, corpus, Model(), "--resume")
        ask(monkeypatch, corpus, Model(), "--stopped")
        assert "  still going  " in capsys.readouterr().out
    assert [r["inputs"]["resumed"] for r in runs(corpus)] == [False]  # nothing refused was recorded


@pytest.mark.parametrize(("argv", "says"), [
    ([QUESTION, "--stopped"], "--stopped lists the stopped runs; drop the question"),
    ([QUESTION, "--discard", "abc123"], "--discard removes stopped runs; drop the question"),
    (["--stopped", "--resume"], "name one of --resume, --stopped and --discard"),
    (["--discard", "abc123", "--resume"], "name one of --resume, --stopped and --discard"),
    (["--stopped", "--deep"], "--deep has no effect with --stopped"),
    (["--discard", "abc123", "--llm", "a-model"], "--llm has no effect with --discard"),
    (["--discard", "abc123"], "no stopped run abc123"),
])
def test_listing_and_discarding_refuse_what_they_would_ignore(corpus: Path, monkeypatch, argv, says) -> None:
    with pytest.raises(SystemExit, match=says):
        ask(monkeypatch, corpus, Model(), *argv)


def test_the_cli_says_how_a_run_is_asked_for_anyone_who_runs_one_as_it_does(corpus: Path, monkeypatch) -> None:
    # The eval's v2 worker builds its settings this way rather than copying the defaults.
    from verbatim.cli import ask_settings, build_parser

    seen = asked(monkeypatch, corpus, "--llm", "a-model")
    parsed = build_parser().parse_args(["ask", "--state", str(corpus), "--llm", "a-model"])
    assert ask_settings(parsed) == seen["settings"]


# -- the review of M3b -----------------------------------------------------------------------


def test_two_resumes_at_once_leave_no_failed_run_on_record(corpus: Path, monkeypatch, capsys) -> None:
    # Both looked before either held the run: one ran, and the other was recorded as a failed ask.
    from helpers import held_elsewhere

    thread = stop(monkeypatch, corpus, capsys)
    monkeypatch.setattr("verbatim.agents.runtime.running", lambda saver, thread_id: False)
    with checkpoints(config.CHECKPOINTS_PATH) as saver, held_elsewhere(saver, thread):
        with pytest.raises(SystemExit, match=f"error: run {thread} is still going in another process"):
            ask(monkeypatch, corpus, Model(), "--resume", thread)
    assert [r["inputs"]["resumed"] for r in runs(corpus)] == [False]


def test_a_resumed_run_says_which_run_and_question_it_goes_on_with(corpus: Path, monkeypatch, capsys) -> None:
    first = chunk_of(corpus, FIRST)
    thread = stop(monkeypatch, corpus, capsys)
    ask(monkeypatch, corpus, Model(cite(f"{GOOD} [1].", (1, first, GOOD))), "--resume")
    assert f"going on with run {thread}: {QUESTION}" in capsys.readouterr().err


def test_a_run_saved_before_runs_kept_their_corpus_says_so(corpus: Path, monkeypatch, capsys) -> None:
    from test_ask_graph import Embedder as Stub
    from verbatim.agents.scoped import ScopedCorpus

    with CorpusStore(corpus) as store, checkpoints(config.CHECKPOINTS_PATH) as saver:
        deps = ask_graph.Deps(scope=ScopedCorpus(store), embedder=Stub(),
                              search={"limit": 8, **default_search_options()},
                              model=Model("Machine translation results", "NEXT: writer", KeyboardInterrupt()))
        with pytest.raises(KeyboardInterrupt):
            runner.run(QUESTION, deps, saver=saver, thread_id="old123", settings={"passages": 8})
    with pytest.raises(SystemExit, match="run old123 was saved before runs kept the corpus they read"):
        ask(monkeypatch, corpus, Model(), "--resume", "old123")
    ask(monkeypatch, corpus, Model(), "--stopped")
    assert capsys.readouterr().out.splitlines()[1].endswith(f"{QUESTION}  (corpus not recorded)")


@pytest.fixture
def kathmandu(monkeypatch):
    """Local time five hours and three quarters from UTC, so it cannot pass for UTC."""
    import time

    monkeypatch.setenv("TZ", "Asia/Kathmandu")
    time.tzset()
    yield
    monkeypatch.undo()
    time.tzset()


def test_one_stopped_run_is_listed_in_the_singular_and_in_local_time(corpus: Path, monkeypatch, capsys,
                                                                      kathmandu) -> None:
    from zoneinfo import ZoneInfo

    with pytest.raises(SystemExit):  # stopped at its first call, the subject check's: one model call made
        ask(monkeypatch, corpus, Model(KeyboardInterrupt()), QUESTION)
    thread = capsys.readouterr().err.split("--resume ")[1].split("`")[0]
    ask(monkeypatch, corpus, Model(), "--stopped")
    lines = capsys.readouterr().out.splitlines()
    with checkpoints(config.CHECKPOINTS_PATH) as saver:
        [listed] = runner.stopped(saver)
    assert lines[0] == "1 stopped run, the latest first; go on with one with `verbatim ask --resume RUN`"
    saved = listed.saved.astimezone(ZoneInfo("Asia/Kathmandu"))
    assert lines[1] == f"{thread}  {saved:%Y-%m-%d %H:%M}  1 model call  {QUESTION}"

