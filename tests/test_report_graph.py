"""M5a: the report graph, on scripted runs.

The Editor plans with v1's own call; each section is a plain ask of its heading
through the answer graph (v1's moves), on its share of the budget, through a
connection and a model client of its own; the report keeps every section under
its plan index, checks every citation it shows again when it ends, and takes its
worst section's state (I2). v1's render_markdown shows it.
"""

from __future__ import annotations

from dataclasses import replace
from pathlib import Path
import threading
from typing import Any

import pytest

from helpers import chunked_corpus
from test_ask_graph import Embedder, Model, chunk_of, cite
from test_cli_ask import DECLINED, UNREADABLE
from verbatim.agents.contract import ABSTAINED, BUDGET_EXHAUSTED, COMPLETE, ERROR, PROTOCOL_FAILURE
from verbatim.agents import runner
from verbatim.agents.ask_graph import ASK_BUDGET, DEEP_BUDGET
from verbatim.agents.report_graph import (
    ReportDeps,
    ReportTrace,
    SectionBrief,
    build_report,
    as_report,
    recheck,
    report_deps,
    section_deps,
    shown_round,
)
from verbatim.agents.runner import run
from verbatim.agents.runtime import Deadline, checkpoints
from verbatim.agents.scoped import ScopedCorpus
from verbatim.agents.state import Allowance, SectionResult, Tally, spent
from verbatim.answers import Answer, answer_from_matches
from verbatim.contracts import Budget
from verbatim.corpus import CorpusStore
from verbatim.report import plan_sections, render_markdown
from verbatim.retrieval import default_search_options, hybrid_search

FIRST, SECOND = "2608.11111v1", "2608.22222v1"
PASSAGE = ("Transformers replace recurrence with attention. "
           "The model reaches 28.4 BLEU on the English-to-German translation task. "
           "Training took three and a half days on eight GPUs.")
OTHER = "Dropout of 0.1 was applied to the output of each sub-layer of the model."
GOOD = "The model reaches 28.4 BLEU on the English-to-German translation task"
DROPOUT = "Dropout of 0.1 was applied to the output of each sub-layer"
TOPIC = "Machine translation with attention"
TRANSLATE, REGULARISE = "How well does the model translate?", "What dropout does the model use?"
PLAN = f"{TRANSLATE}\n{REGULARISE}"
REPORT_SEARCH = {"limit": 6, "max_per_paper": 2, **default_search_options()}  # v1's report: --passages 6


@pytest.fixture
def store(tmp_path: Path):
    corpus = chunked_corpus(tmp_path, {FIRST: [PASSAGE], SECOND: [OTHER]})
    with corpus:
        yield corpus


def drafts(store) -> list[tuple[Any, ...]]:
    """Each section's replies for a clean draft: the subject, then the answer."""
    return [("Machine translation", cite(f"{GOOD} [1].", (1, chunk_of(store, FIRST), GOOD))),
            ("Regularisation", cite(f"{DROPOUT} [1].", (1, chunk_of(store, SECOND), DROPOUT)))]


def clean(store) -> list[Model]:
    return [Model(*replies) for replies in drafts(store)]


def report(store, editor: Model, models: list[Model], *, budget: Budget | None = None, workers: int = 1,
           saver: Any = None, thread_id: str = "report", resume: bool = False, **options: Any):
    deps = ReportDeps(scope=ScopedCorpus(store), embedder=Embedder(), model=editor,
                      section_model=lambda index: models[index], search=REPORT_SEARCH,
                      budget=budget or Budget(), workers=workers, **options)
    return run(None if resume else TOPIC, deps, saver=saver, thread_id=thread_id, resume=resume)


# -- the plan, and each section as v1's report writes it ---------------------------------


def test_the_editor_plans_with_v1s_own_call_and_each_section_is_a_plain_ask(store) -> None:
    editor, sections = Model(PLAN), clean(store)
    outcome = report(store, editor, sections)
    assert outcome.status == COMPLETE and outcome.reason == ""
    # The Editor's call is v1's planning call, word for word, read as v1 reads it.
    v1 = Model(PLAN)
    assert plan_sections(v1.complete_text, TOPIC) == [TRANSLATE, REGULARISE]
    assert editor.calls == v1.calls
    for model, heading in zip(sections, (TRANSLATE, REGULARISE), strict=True):
        # v1's moves: a clean draft is returned with no Lead call.
        assert [kind for kind, _, _ in model.calls] == ["judge", "complete"]
        # I3: the Writer's call is v1's report section's, on v1's report search.
        v1 = Model(DECLINED)
        answer_from_matches(store, v1, heading, hybrid_search(store, Embedder(), heading, **REPORT_SEARCH),
                            reflection=False)
        assert model.calls[1] == v1.calls[0]
    assert [(section.index, section.heading, section.status, section.answer.text)
            for section in outcome.sections] == [(0, TRANSLATE, COMPLETE, f"{GOOD} [1]."),
                                                 (1, REGULARISE, COMPLETE, f"{DROPOUT} [1].")]


def test_the_editor_plans_at_most_the_sections_asked_for(store) -> None:
    sections = clean(store)
    outcome = report(store, Model(f"{PLAN}\nWhat remains open?"), sections, sections=2)
    assert [section.heading for section in outcome.sections] == [TRANSLATE, REGULARISE]


def test_a_plan_that_fails_falls_back_to_the_topic_as_v1s_does(store) -> None:
    editor = Model(RuntimeError("the model went away"))
    section = Model("Machine translation", cite(f"{GOOD} [1].", (1, chunk_of(store, FIRST), GOOD)))
    outcome = report(store, editor, [section])
    assert [(item.heading, item.status) for item in outcome.sections] == [(TOPIC, COMPLETE)]
    assert [step.name for step in outcome.ledger] == ["editor", "describer", "writer"]  # the failed call counts


# -- the ledger and the budget (I5) ------------------------------------------------------


def test_every_call_is_a_ledger_step_once_keyed_where_its_section_ran(store) -> None:
    outcome = report(store, Model(PLAN), clean(store))
    assert [step.name for step in outcome.ledger] == ["editor", "describer", "writer", "describer", "writer"]
    editor, *steps = outcome.ledger
    assert editor.key[1] == "editor"
    assert [step.key[1:3] for step in steps] == [("section_team", 0)] * 2 + [("section_team", 1)] * 2
    assert spent(outcome.ledger).calls == 5


def test_a_section_past_its_share_of_the_budget_marks_the_report_incomplete(store) -> None:
    # 4 calls: the Editor's, then the 3 left in shares, 2 for the first section and 1 for the second.
    sections = clean(store)
    outcome = report(store, Model(PLAN), sections, budget=Budget(max_calls=4))
    assert [(item.status, item.answer is not None) for item in outcome.sections] == [
        (COMPLETE, True), (BUDGET_EXHAUSTED, False)]
    assert [kind for kind, _, _ in sections[1].calls] == ["judge"]
    assert outcome.status == BUDGET_EXHAUSTED
    assert outcome.reason == f'section 2, "{REGULARISE}", ended budget_exhausted: the run\'s 1 model calls are spent'
    assert spent(outcome.ledger).calls == 4
    # With no calls left to write it again, it is not sent back.
    assert [(item.index, item.round) for item in outcome.state["sections"]] == [(0, 0), (1, 0)]
    assert outcome.state["consistency"].incomplete == (1,)


def test_a_section_the_corpus_does_not_answer_leaves_the_report_complete(store) -> None:
    sections = [clean(store)[0], Model("Regularisation", DECLINED)]  # a plain ask returns v1's decline
    outcome = report(store, Model(PLAN), sections)
    assert [item.status for item in outcome.sections] == [COMPLETE, ABSTAINED]
    assert (outcome.status, outcome.reason) == (COMPLETE, "")
    assert outcome.sections[1].answer.text == "The passages do not say."
    # An abstention is a terminal answer, not an incomplete one: it is not sent back.
    assert [(item.index, item.round) for item in outcome.state["sections"]] == [(0, 0), (1, 0)]


def test_with_no_call_for_the_editor_the_report_ends_before_any_section(store) -> None:
    editor, sections = Model(PLAN), clean(store)
    outcome = report(store, editor, sections, budget=Budget(max_calls=0))
    assert (outcome.status, outcome.reason, outcome.sections) == (
        BUDGET_EXHAUSTED, "the run's 0 model calls are spent", ())
    assert editor.calls == [] and all(model.calls == [] for model in sections)


# -- sections at once (I9) ---------------------------------------------------------------


class Meeting(Model):
    """A section's model whose subject call waits for the other section's: the two
    meet only if they run at once."""

    def __init__(self, barrier: threading.Barrier, *replies: Any) -> None:
        super().__init__(*replies)
        self.barrier, self.met = barrier, False

    def judge(self, system: str, user: str) -> Any:
        self.barrier.wait(timeout=10)
        self.met = True
        return super().judge(system, user)


def test_sections_run_at_once_each_counting_only_its_own_calls(store) -> None:
    barrier = threading.Barrier(2)
    sections = [Meeting(barrier, *replies) for replies in drafts(store)]
    outcome = report(store, Model(PLAN), sections, workers=2)
    assert all(model.met for model in sections) and outcome.status == COMPLETE
    # Each step is one call of 10 tokens in and 5 out: no section counted another's.
    assert {(step.cost.calls, step.cost.tokens_in, step.cost.tokens_out) for step in outcome.ledger} == {(1, 10, 5)}


class Counted(Model):
    """A section's model that counts the sections at work, from its first call to its last."""

    working = 0
    most = 0

    def judge(self, system: str, user: str) -> Any:
        Counted.working += 1
        Counted.most = max(Counted.most, Counted.working)
        return super().judge(system, user)

    def complete(self, system: str, user: str, schema: dict) -> Any:
        Counted.working -= 1
        return super().complete(system, user, schema)


def test_with_one_worker_sections_are_written_one_at_a_time_in_plan_order(store) -> None:
    Counted.working = Counted.most = 0
    sections = [Counted(*replies) for replies in drafts(store)]
    outcome = report(store, Model(PLAN), sections)  # one worker, as v1's report has by default
    assert outcome.status == COMPLETE and Counted.most == 1


def without_times(outcome) -> tuple[Any, ...]:
    """A report with its steps' times and its citations' retrieval times taken out:
    no two runs share them."""
    return ([(step.key, step.kind, step.name, step.cost.calls, step.cost.tokens_in, step.cost.tokens_out)
             for step in outcome.ledger],
            [replace(section, answer=replace(section.answer, citations=[
                replace(citation, retrieved_at="") for citation in section.answer.citations]))
             for section in outcome.sections], outcome.status, outcome.reason)


def test_the_same_replies_give_the_same_report(store) -> None:
    first, second = (report(store, Model(PLAN), clean(store), workers=2) for _ in range(2))
    assert without_times(first) == without_times(second)


# -- failing, going on, and finishing ----------------------------------------------------


def test_a_report_that_fails_in_a_section_goes_on_without_redoing_what_was_done(store, tmp_path: Path) -> None:
    (subject, written), (other, _) = drafts(store)
    sections = [Model(subject, written), Model(other, RuntimeError("the model went away"))]
    with checkpoints(tmp_path / "checkpoints.db") as saver:
        failed = report(store, Model(PLAN), sections, saver=saver, thread_id="r")
        assert failed.status == ERROR and isinstance(failed.error, RuntimeError)
        # Every step it took, the failed call included (I5).
        assert [step.name for step in failed.ledger] == ["editor", "describer", "writer", "describer", "writer"]
        again = [Model(), Model(drafts(store)[1][1])]
        outcome = report(store, Model(), again, saver=saver, thread_id="r", resume=True)
    assert outcome.status == COMPLETE
    # Neither the plan nor the finished section is done again; the other goes on at its writer.
    assert again[0].calls == [] and [kind for kind, _, _ in again[1].calls] == ["complete"]
    assert [step.name for step in outcome.ledger] == ["editor", "describer", "writer", "describer", "writer"]
    # The failed call, which reached no state, is counted once with the rest (I5): 6 calls were made.
    assert [step.name for step in outcome.lost] == ["writer"] and spent([*outcome.ledger, *outcome.lost]).calls == 6


def test_a_finished_report_leaves_no_checkpoint_behind(store, tmp_path: Path) -> None:
    with checkpoints(tmp_path / "checkpoints.db") as saver:
        outcome = report(store, Model(PLAN), clean(store), saver=saver, thread_id="r")
        assert outcome.status == COMPLETE
        assert saver.conn.execute("SELECT count(*) FROM checkpoints").fetchone()[0] == 0  # the sections' too


def rewrite(path: Path, chunk_id: str) -> None:
    """Change a passage in the store, as a re-sync would, through a connection of its own."""
    with CorpusStore(path) as other:
        other.connection.execute("UPDATE chunks SET text = ? WHERE chunk_id = ?",
                                 ("A passage rewritten since.", chunk_id))
        other.connection.commit()


def test_every_citation_is_checked_again_when_the_report_ends(store) -> None:
    outcome = report(store, Model(PLAN), clean(store))
    section, scope = outcome.sections[0], ScopedCorpus(store)
    assert recheck(scope, section) is section  # every quote is still word for word in its passage
    rewrite(store.path, chunk_of(store, FIRST))
    shown = recheck(scope, section).answer
    # I1: a quote no longer in its passage is shown as v1 shows a failed one.
    assert shown.citations == [] and shown.text == "The model reaches 28.4 BLEU on the English-to-German " \
                                                   "translation task [unverified]."
    assert [item.quoted_text for item in shown.rejected] == [GOOD]


class Rewrites(Model):
    """A section's model that changes another section's passage while it works."""

    def __init__(self, change: Any, *replies: Any) -> None:
        super().__init__(*replies)
        self.change = change

    def judge(self, system: str, user: str) -> Any:
        self.change()
        return super().judge(system, user)


def test_the_report_shows_no_quote_its_passage_no_longer_holds(store) -> None:
    (subject, written), (other, dropout) = drafts(store)
    first = chunk_of(store, FIRST)
    sections = [Model(subject, written), Rewrites(lambda: rewrite(store.path, first), other, dropout)]
    outcome = report(store, Model(PLAN), sections)
    assert outcome.sections[0].answer.citations == []
    assert [item.quoted_text for item in outcome.sections[0].answer.rejected] == [GOOD]
    assert len(outcome.sections[1].answer.citations) == 1


# -- the review: code's one send-back, and I10's choice of round (M5b) -------------------


def test_one_worker_writes_the_same_report_as_two_each_section_in_a_step_of_its_own(store) -> None:
    plan = f"{PLAN}\nWhich data was the model trained on?"
    one, two = (report(store, Model(plan), [*clean(store), Model(*drafts(store)[0])], workers=workers)
                for workers in (1, 2))
    # The same sections, steps and trace; only where the sections ran differs.
    assert without_times(one)[1:] == without_times(two)[1:] and len(one.sections) == 3
    assert [step.name for step in one.ledger] == [step.name for step in two.ledger]
    assert ReportTrace(one).render_markdown() == ReportTrace(two).render_markdown()
    ran = [sorted({step.key[0] for step in outcome.ledger if step.key[1] == "section_team"}) for outcome in (one, two)]
    assert ran == [[2, 3, 4], [2]]  # one after the other, a step each; or all at once, in one


def test_with_one_worker_each_section_is_saved_when_written_so_a_kill_loses_only_the_one_being_written(
        store, tmp_path: Path) -> None:
    # A kill runs no handler: what survives it is what the checkpoint file holds when it comes.
    path, seen = tmp_path / "checkpoints.db", []

    class Watched(Model):
        """A section's model that, at its writer's call, reads the file as the next process would."""

        def complete(self, system: str, user: str, schema: dict) -> Any:
            with checkpoints(path) as other:
                values = build_report(other).get_state({"configurable": {"thread_id": "r"}}).values
            seen.append([(item.index, item.round, item.status) for item in values.get("sections", [])])
            return super().complete(system, user, schema)

    (subject, written), (other, dropout) = drafts(store)
    with checkpoints(path) as saver:
        outcome = report(store, Model(PLAN), [Model(subject, written), Watched(other, dropout)], saver=saver,
                         thread_id="r")
    assert outcome.status == COMPLETE
    # While the second section was being written, the first was on disk already.
    assert seen == [[(0, 0, COMPLETE)]]


def unreadable(store) -> Model:
    """A section whose writer's answer cannot be read and whose Lead cannot reply in
    the format, twice each, so it ends incomplete (protocol); then, sent back, it is
    written."""
    (other, dropout) = drafts(store)[1]
    return Model(other, *UNREADABLE, "Hello.", "Hello.", other, dropout)


def test_a_section_that_ends_incomplete_goes_back_once_and_its_better_round_is_shown(store) -> None:
    (subject, written), _ = drafts(store)
    second = unreadable(store)
    outcome = report(store, Model(PLAN), [Model(subject, written), second])
    assert [(item.index, item.round, item.status) for item in outcome.state["sections"]] == [
        (0, 0, COMPLETE), (1, 0, PROTOCOL_FAILURE), (1, 1, COMPLETE)]
    # Sent back as a fresh plain ask: the subject check and the writer again.
    assert [kind for kind, _, _ in second.calls] == [
        "judge", "complete", "revise", "text", "text", "judge", "complete"]
    # Round 1 has the only attempt, so it is shown, and the report is complete.
    assert [(item.round, item.status) for item in outcome.sections] == [(0, COMPLETE), (1, COMPLETE)]
    assert (outcome.status, outcome.reason) == (COMPLETE, "")
    assert outcome.sections[1].answer.text == f"{DROPOUT} [1]."
    # Every call counted once, each round's steps keyed where that round ran.
    second_steps = [step.key[:3] for step in outcome.ledger if step.key[1:3] == ("section_team", 1)]
    assert len(set(second_steps)) == 2 and spent(outcome.ledger).calls == 1 + 2 + 7


def test_a_section_goes_back_only_once(store) -> None:
    (subject, written), (other, _) = drafts(store)
    twice = Model(other, *UNREADABLE, "Hello.", "Hello.", other, *UNREADABLE, "Hello.", "Hello.")
    outcome = report(store, Model(PLAN), [Model(subject, written), twice])
    assert [(item.index, item.round) for item in outcome.state["sections"]] == [(0, 0), (1, 0), (1, 1)]
    # Neither round returned an attempt: the latest is shown (shown_round), and the report is incomplete.
    assert outcome.sections[1].round == 1 and outcome.status == PROTOCOL_FAILURE
    assert outcome.reason.startswith(f'section 2, "{REGULARISE}", ended incomplete_protocol_failure: ')


class Late(Model):
    """A section's model whose writer call takes the run past its deadline."""

    def __init__(self, now: list[float], *replies: Any) -> None:
        super().__init__(*replies)
        self.now = now

    def complete(self, system: str, user: str, schema: dict) -> Any:
        self.now[0] = 1000.0
        return super().complete(system, user, schema)


def test_with_no_time_left_a_section_is_not_sent_back(store) -> None:
    now = [0.0]
    (subject, written), (other, _) = drafts(store)
    outcome = report(store, Model(PLAN), [Model(subject, written), Late(now, other, *UNREADABLE)],
                     deadline=Deadline(at=100.0, clock=lambda: now[0]))
    assert [(item.index, item.round, item.status) for item in outcome.state["sections"]] == [
        (0, 0, COMPLETE), (1, 0, BUDGET_EXHAUSTED)]


def test_a_section_sent_back_runs_on_ask_deeps_budget_or_its_share(store) -> None:
    scope = ScopedCorpus(store)
    deps = ReportDeps(scope=scope, embedder=Embedder(), model=Model(), section_model=lambda index: Model())

    def budget(round_: int, share: Allowance) -> tuple[int | None, int | None]:
        given = section_deps(deps, scope, SectionBrief(index=0, heading=TRANSLATE, round=round_, allowance=share,
                                                       instructions=[]), [])
        return given.budget.max_calls, given.budget.max_attempts

    assert budget(0, Allowance()) == (ASK_BUDGET.max_calls, ASK_BUDGET.max_attempts)
    assert budget(1, Allowance()) == (DEEP_BUDGET.max_calls, DEEP_BUDGET.max_attempts)
    assert budget(1, Allowance(calls=7)) == (7, DEEP_BUDGET.max_attempts)


def round_result(round_: int, status: str, tally: Tally | None) -> SectionResult:
    answer = None if tally is None else Answer(question=TRANSLATE, text=f"Round {round_}.", citations=[], rejected=[])
    return SectionResult(index=0, heading=TRANSLATE, status=status, round=round_, answer=answer, tally=tally)


def test_the_round_a_report_shows_is_the_first_by_i10s_rank_not_the_latest() -> None:
    complete = round_result(1, COMPLETE, Tally(verified=1))
    more = round_result(0, BUDGET_EXHAUSTED, Tally(verified=2, failed=1))
    assert shown_round([more, complete]) is more  # neither dominates: the most verified first
    assert shown_round([round_result(0, BUDGET_EXHAUSTED, Tally(verified=1, failed=1)), complete]) is complete
    assert shown_round([round_result(0, BUDGET_EXHAUSTED, None), complete]) is complete  # the one with an attempt
    nothing = [round_result(0, BUDGET_EXHAUSTED, None), round_result(1, PROTOCOL_FAILURE, None)]
    assert shown_round(nothing) is nothing[1]  # with none, the latest


def test_the_report_keeps_its_facts_across_sections(store) -> None:
    first, second = chunk_of(store, FIRST), chunk_of(store, SECOND)
    one = cite(f"{GOOD} [1].", (1, first, GOOD))
    two = cite(f"{GOOD} [1]. {DROPOUT} [2].", (1, first, GOOD), (2, second, DROPOUT))
    outcome = report(store, Model(PLAN), [Model("Translation", one), Model("Regularisation", two)])
    facts = outcome.state["consistency"]
    # Passages cited by more than one section, verified citations and papers per section, sections not complete.
    assert (facts.shared, facts.verified, facts.papers, facts.incomplete) == (((first, (0, 1)),), (1, 2), (1, 2), ())


# -- how a report is asked: v1's flags (M5c) ---------------------------------------------

SETTINGS = {"sections": 4, "passages": 6, "max_per_paper": 2, "use_compare": False, "no_subject_check": False,
            "workers": 1, "agents": False, "critic": False, "max_tokens": None, "max_seconds": None,
            "max_attempts": None}  # `verbatim report`'s defaults


def asked(store, editor: Model, models: list[Model], **changes: Any):
    deps = report_deps({**SETTINGS, **changes}, ScopedCorpus(store), Embedder(), editor, lambda index: models[index])
    return run(TOPIC, deps)


def test_a_report_searches_and_spends_as_its_flags_say(store) -> None:
    deps = report_deps({**SETTINGS, "passages": 5, "max_per_paper": 1, "use_compare": True, "sections": 3,
                        "workers": 2, "max_tokens": 900, "max_seconds": 60.0, "max_attempts": 7,
                        "no_subject_check": True}, ScopedCorpus(store), Embedder(), Model(), lambda index: Model())
    ranking = {**default_search_options(), "use_compare": True}
    # A section searches as v1's report searches one: --passages, --max-per-paper, --use-compare.
    assert deps.search == {"limit": 5, "max_per_paper": 1, **ranking}
    assert deps.retrieval == {**ranking, "include_references": False}
    assert (deps.sections, deps.workers, deps.subject_check, deps.deep, deps.critic) == (3, 2, False, False, False)
    assert (deps.budget.max_tokens, deps.budget.max_seconds, deps.budget.max_attempts) == (900, 60.0, 7)
    defaults = report_deps(SETTINGS, ScopedCorpus(store), Embedder(), Model(), lambda index: Model())
    assert defaults.search == {"limit": 6, "max_per_paper": 2, **default_search_options(), "use_compare": False}
    assert defaults.budget == Budget()


def test_with_agents_every_round_runs_on_ask_deeps_budget(store) -> None:
    scope = ScopedCorpus(store)
    deps = report_deps({**SETTINGS, "agents": True}, scope, Embedder(), Model(), lambda index: Model())
    given = section_deps(deps, scope, SectionBrief(index=0, heading=TRANSLATE, round=0, allowance=Allowance(),
                                                   instructions=[]), [])
    assert (given.budget.max_calls, given.budget.max_attempts) == (DEEP_BUDGET.max_calls, DEEP_BUDGET.max_attempts)


def test_max_attempts_caps_the_rounds_of_sections_a_report_writes(store) -> None:
    # As v1's --max-attempts capped the attempts across every section: a section never
    # written is shown as not written, out of budget.
    sections = clean(store)
    outcome = asked(store, Model(PLAN), sections, max_attempts=1)
    assert [(item.index, item.status, item.answer is None) for item in outcome.sections] == [
        (0, COMPLETE, False), (1, BUDGET_EXHAUSTED, True)]
    assert outcome.sections[1].reason == "the report's limit of 1 section attempt was reached"
    assert sections[1].calls == [] and outcome.status == BUDGET_EXHAUSTED
    # No round is left to send an incomplete section back in.
    (subject, written), _ = drafts(store)
    outcome = asked(store, Model(PLAN), [Model(subject, written), unreadable(store)], max_attempts=2)
    assert [(item.index, item.round) for item in outcome.state["sections"]] == [(0, 0), (1, 0)]


def test_with_the_critic_a_section_whose_passages_miss_a_subject_goes_back_to_research_it(store) -> None:
    (subject, written), (other, dropout) = drafts(store)
    # The Editor's model plans, then names each section's subjects for v1's critic, in plan order.
    editor = Model(PLAN, "quantum gravity", "dropout")
    first = Model(subject, written, subject, "NEXT: writer", written)
    outcome = asked(store, editor, [first, Model(other, dropout)], critic=True)
    assert [(item.index, item.round) for item in outcome.state["sections"]] == [(0, 0), (0, 1), (1, 0)]
    assert outcome.state["sections"][0].uncovered == ("quantum gravity",)
    # Sent back, its Lead is asked first, and told what the passages did not cover.
    assert [kind for kind, _, _ in first.calls] == ["judge", "complete", "judge", "text", "complete"]
    assert "ASKED OF YOU: The opening passages mention none of: quantum gravity." in first.calls[3][2]
    assert [step.name for step in outcome.ledger].count("critic") == 2 and outcome.status == COMPLETE


def test_a_section_whose_answer_cites_nothing_is_abstained_and_the_report_still_complete(store) -> None:
    sections = [clean(store)[0], Model("Regularisation", DECLINED, "FINAL: 1")]
    outcome = report(store, Model(PLAN), sections)
    assert [(item.status, item.answer.text) for item in outcome.sections] == [
        (COMPLETE, f"{GOOD} [1]."), (ABSTAINED, "The passages do not say.")]
    assert (outcome.status, outcome.reason) == (COMPLETE, "")


def test_with_the_critic_a_section_that_cites_nothing_is_read_as_v1s_critic_reads_it(store) -> None:
    # Abstained, by v1's own definition, it is still a section v1's critic read: a subject no
    # passage mentions sends it back to research it, as it would send back a complete one.
    (subject, written), (other, dropout) = drafts(store)
    editor = Model(PLAN, "quantum gravity", "dropout")
    first = Model(subject, DECLINED, subject, "NEXT: writer", written)
    outcome = asked(store, editor, [first, Model(other, dropout)], critic=True)
    assert [(item.index, item.round, item.status) for item in outcome.state["sections"]] == [
        (0, 0, ABSTAINED), (0, 1, COMPLETE), (1, 0, COMPLETE)]
    assert outcome.state["sections"][0].uncovered == ("quantum gravity",)


# -- what the front ends read: progress, stopped reports, and how a report was made -----


def test_a_report_tells_whoever_asks_how_it_is_going_one_section_at_a_time(store) -> None:
    seen: list[tuple[str, Any]] = []
    sections = clean(store)
    deps = ReportDeps(scope=ScopedCorpus(store), embedder=Embedder(), model=Model(PLAN),
                      section_model=lambda index: sections[index], search=REPORT_SEARCH,
                      progress=lambda name, data: seen.append((name, data.get("index"))))
    run(TOPIC, deps)
    assert seen == [("planned", None), ("working", 0), ("section", 0), ("working", 1), ("section", 1),
                    ("report", None)]


def test_a_stopped_report_is_found_and_resumed_as_a_report_not_an_ask(store, tmp_path: Path) -> None:
    subject, written = drafts(store)[0]
    with checkpoints(tmp_path / "checkpoints.db") as saver:
        with pytest.raises(KeyboardInterrupt):
            report(store, Model(TRANSLATE), [Model(subject, KeyboardInterrupt())], saver=saver, thread_id="r")
        [stopped] = runner.stopped(saver, "report")
        # The plan, the subject check, and the writer's call Ctrl-C stopped (I5).
        assert (stopped.thread, stopped.question, stopped.calls) == ("r", TOPIC, 3)
        assert runner.stopped(saver) == [] and runner.latest_thread(saver) is None
        assert runner.latest_thread(saver, "report") == "r"
        assert runner.saved_settings(saver, "r", "report") == (TOPIC, {})
        assert runner.saved_settings(saver, "r") is None
        outcome = report(store, Model(), [Model(written)], saver=saver, thread_id="r", resume=True)
    assert outcome.status == COMPLETE and outcome.sections[0].answer.text == f"{GOOD} [1]."


def test_the_trace_says_how_each_section_was_written_as_v1s_ledger_does(store) -> None:
    (subject, written), _ = drafts(store)
    outcome = report(store, Model(PLAN), [Model(subject, written), unreadable(store)])
    trace = ReportTrace(outcome).render_markdown()
    assert trace.startswith("## How this review was made\n\n")
    assert (f"- **{TRANSLATE}** - complete: 1 verified citation from 1 paper\n"
            "  - round 1 (shown): complete, 2 model calls\n") in trace
    assert (f"- **{REGULARISE}** - complete: 1 verified citation from 1 paper\n"
            "  - round 1: incomplete (protocol), 5 model calls: the Lead's replies could not be used, twice\n"
            "  - round 2 (shown): complete, 2 model calls") in trace
    first = chunk_of(store, FIRST)
    both = cite(f"{GOOD} [1].", (1, first, GOOD))
    shared = ReportTrace(report(store, Model(PLAN), [Model(subject, both), Model(subject, both)])).render_markdown()
    assert shared.endswith(f"\n- Passages cited by more than one section: arXiv:{FIRST} (sections 1 and 2)")
    # Two rounds that returned no attempt show the latest (shown_round).
    other = drafts(store)[1][0]
    twice = Model(other, *UNREADABLE, "Hello.", "Hello.", other, *UNREADABLE, "Hello.", "Hello.")
    trace = ReportTrace(report(store, Model(PLAN), [Model(subject, written), twice])).render_markdown()
    assert ("  - round 1: incomplete (protocol), 5 model calls: the Lead's replies could not be used, twice\n"
            "  - round 2 (shown): incomplete (protocol), 5 model calls: the Lead's replies could not be used, twice"
            ) in trace


# -- as v1 shows it ----------------------------------------------------------------------


def test_v1s_render_markdown_shows_the_report_and_marks_a_section_not_complete(store) -> None:
    outcome = report(store, Model(PLAN), clean(store), budget=Budget(max_calls=4))
    shown = render_markdown(as_report(outcome, store))
    assert shown.startswith(f"# {TOPIC}\n")
    assert f"## {TRANSLATE}\n\n{GOOD} [1].\n\n> Answered from 2 passages in 2 papers." in shown
    assert f"## {REGULARISE}\n\nThis section was not written.\n\n> [incomplete (budget)] the run's 1 model " \
           "calls are spent. Searched 2 passages in 2 papers." in shown
    assert "\n## References\n" in shown


# -- a report streamed to a front end (M7b) -------------------------------------------


def test_a_streamed_report_with_one_worker_shows_each_section_from_the_inside_without_deadlocking(store) -> None:
    # Streaming adds LangGraph's waiter to the pool --workers sizes: with one worker, once a deadlock.
    import threading

    from test_ask_graph import streamed

    done: dict[str, Any] = {}
    sections = clean(store)  # made here: the fixture's connection is this thread's alone

    def go() -> None:
        try:
            with ScopedCorpus.per_thread(store.path) as scope:
                deps = ReportDeps(scope=scope, embedder=Embedder(), model=Model(PLAN),
                                  section_model=lambda index: sections[index], search=REPORT_SEARCH)
                done["seen"], done["outcome"] = streamed(runner.stream(TOPIC, deps))
        except BaseException as failure:  # noqa: BLE001 - shown by the assertion below
            done["failure"] = failure

    worker = threading.Thread(target=go, daemon=True)
    worker.start()
    worker.join(30)
    assert not worker.is_alive(), "the streamed report deadlocked"
    assert "failure" not in done, done.get("failure")
    names = [name for name, _ in done["seen"]]
    assert done["outcome"].status == COMPLETE and len(done["outcome"].sections) == 2
    # Each section's own answer-graph events, from inside it, between its start and its end.
    assert names[0] == "planned" and names[-1] == "report"
    first = names[names.index("working"):names.index("section") + 1]
    assert first[0] == "working" and "drafted" in first and first[-1] == "section"
