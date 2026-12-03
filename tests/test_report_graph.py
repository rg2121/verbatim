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
from test_cli_ask import DECLINED
from verbatim.agents.contract import ABSTAINED, BUDGET_EXHAUSTED, COMPLETE, ERROR
from verbatim.agents.graphs import ReportDeps, as_report, recheck, run
from verbatim.agents.runtime import checkpoints
from verbatim.agents.scoped import ScopedCorpus
from verbatim.agents.state import spent
from verbatim.answers import answer_from_matches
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


def test_a_section_the_corpus_does_not_answer_leaves_the_report_complete(store) -> None:
    sections = [clean(store)[0], Model("Regularisation", DECLINED, "ABSTAIN: no passage gives the dropout rate")]
    outcome = report(store, Model(PLAN), sections)
    assert [item.status for item in outcome.sections] == [COMPLETE, ABSTAINED]
    assert (outcome.status, outcome.reason) == (COMPLETE, "") and outcome.sections[1].answer is None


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


# -- as v1 shows it ----------------------------------------------------------------------


def test_v1s_render_markdown_shows_the_report_and_marks_a_section_not_complete(store) -> None:
    outcome = report(store, Model(PLAN), clean(store), budget=Budget(max_calls=4))
    shown = render_markdown(as_report(outcome, store))
    assert shown.startswith(f"# {TOPIC}\n")
    assert f"## {TRANSLATE}\n\n{GOOD} [1].\n\n> Answered from 2 passages in 2 papers." in shown
    assert f"## {REGULARISE}\n\nThis section was not written.\n\n> [incomplete (budget)] the run's 1 model " \
           "calls are spent. Searched 2 passages in 2 papers." in shown
    assert "\n## References\n" in shown
