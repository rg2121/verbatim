"""M2d: the answer graph, in LangGraph, on scripted runs.

The opening search and the subject check run as v1's plain ask runs them; the
Lead decides each step through the real line protocol and contract; the
Writer and Verifier are M2c's attempt, as nodes; assembly returns a legal
attempt, and every run ends in a terminal state (I1-I5, I9-I11).
"""

from __future__ import annotations

from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest

from helpers import chunked_corpus
from verbatim.agents.contract import (
    ABSTAINED,
    BUDGET_EXHAUSTED,
    COMPLETE,
    ERROR,
    PROTOCOL_FAILURE,
    marking,
)
from verbatim.agents.ask_graph import Deps
from verbatim.agents.runner import run, stream
from verbatim.agents.runtime import checkpoints
from verbatim.agents.scoped import ScopedCorpus
from verbatim.agents.state import Abstain, Inspect, Next
from verbatim.answers import Usage, answer_from_matches
from verbatim.contracts import Budget
from verbatim.retrieval import default_search_options, hybrid_search

FIRST, SECOND = "2608.11111v1", "2608.22222v1"
PASSAGE = ("Transformers replace recurrence with attention. "
           "The model reaches 28.4 BLEU on the English-to-German translation task. "
           "Training took three and a half days on eight GPUs.")
OTHER = "Dropout of 0.1 was applied to the output of each sub-layer of the model."
QUESTION = "How well does the model translate?"
GOOD = "The model reaches 28.4 BLEU on the English-to-German translation task"
SEARCH = {"limit": 8, **default_search_options()}


class Embedder:
    """No vectors are stored, so the vector leg finds nothing; every text embeds alike."""

    model = SimpleNamespace(model_id="none", dimensions=3)

    def embed_query(self, text: str) -> list[float]:
        return [1.0, 0.0, 0.0]


class Model:
    """Every role's model at once, replying from one script in call order and
    recording each call: (kind, system, user)."""

    def __init__(self, *replies: Any) -> None:
        self.replies = list(replies)
        self.calls: list[tuple[str, str, str]] = []
        self.usage = Usage()

    def for_role(self, name: str) -> Model:
        return self

    def complete(self, system: str, user: str, schema: dict) -> Any:
        return self._reply("complete", system, user)

    def revise(self, system: str, user: str, schema: dict) -> Any:
        return self._reply("revise", system, user)

    def complete_text(self, system: str, user: str) -> Any:
        return self._reply("text", system, user)

    def judge(self, system: str, user: str) -> Any:
        return self._reply("judge", system, user)

    def _reply(self, kind: str, system: str, user: str) -> Any:
        self.calls.append((kind, system, user))
        self.usage.record({"prompt_eval_count": 10, "eval_count": 5})
        if not self.replies:
            raise AssertionError(f"the script ran out at a {kind} call")
        reply = self.replies.pop(0)
        if isinstance(reply, BaseException):  # KeyboardInterrupt too, as Ctrl-C raises it
            raise reply
        return reply


@pytest.fixture
def store(tmp_path: Path):
    corpus = chunked_corpus(tmp_path, {FIRST: [PASSAGE], SECOND: [OTHER]})
    with corpus:
        yield corpus


def chunk_of(store, paper: str) -> str:
    return store.chunks_for_paper(paper)[0].chunk_id


def cite(answer: str, *citations: tuple[int, str, str]) -> dict:
    return {"answer": answer, "citations": [
        {"marker": marker, "chunk_id": chunk_id, "quoted_text": quote}
        for marker, chunk_id, quote in citations]}


def ask(store, model: Model, *, hidden=(), budget: Budget | None = None, **options: Any):
    deps = Deps(scope=ScopedCorpus(store, hidden), embedder=Embedder(), model=model,
                search=SEARCH, budget=budget or Budget(), **options)
    return run(QUESTION, deps)


# -- the shortest path, and where it matches v1 -----------------------------------------


def test_the_shortest_path_is_v1s_plain_ask_and_two_lead_calls(store) -> None:
    first = chunk_of(store, FIRST)
    model = Model("Machine translation results", "NEXT: writer", cite(f"{GOOD} [1].", (1, first, GOOD)),
                  "FINAL: 1")
    outcome = ask(store, model)
    assert outcome.status == COMPLETE and outcome.returned == 1
    assert [kind for kind, _, _ in model.calls] == ["judge", "text", "complete", "text"]  # 4 calls
    # I3: the Writer's call is v1's plain ask, word for word, on v1's own search.
    v1 = Model(cite(f"{GOOD} [1].", (1, first, GOOD)))
    answer_from_matches(store, v1, QUESTION, hybrid_search(store, Embedder(), QUESTION, **SEARCH),
                        reflection=False)
    assert model.calls[2] == v1.calls[0]
    # I4: what is shown is the checked attempt, unreworded.
    assert outcome.answer.text == f"{GOOD} [1]." and len(outcome.answer.citations) == 1
    # I5: every model call is a ledger step, in the order made, and so is each decision.
    assert [(step.kind, step.name) for step in outcome.ledger] == [
        ("model", "describer"), ("model", "lead"), ("decision", "lead"), ("model", "writer"),
        ("model", "lead"), ("decision", "lead")]
    assert sum(step.cost.calls for step in outcome.ledger) == 4


def test_the_lead_reads_the_facts_and_may_inspect_a_passage(store) -> None:
    first = chunk_of(store, FIRST)
    model = Model("Machine translation results", f"INSPECT: {first}", "NEXT: writer",
                  cite(f"{GOOD} [1].", (1, first, GOOD)), "FINAL: 1")
    outcome = ask(store, model)
    assert outcome.status == COMPLETE
    first_view, second_view = model.calls[1][2], model.calls[2][2]
    assert "Machine translation results" in first_view and first in first_view
    # The inspected passage comes back word for word, marked as data (I7).
    assert f'<passage id="{first}">{PASSAGE}</passage>' in second_view
    assert "<passage" not in first_view.split("PASSAGES ON THE BOARD")[0]


# -- repairs, and I10 -------------------------------------------------------------------


def failed_draft(store) -> dict:
    first, second = chunk_of(store, FIRST), chunk_of(store, SECOND)
    return cite(f"{GOOD} [1]. Dropout was applied to every sub-layer [2].",
                (1, first, GOOD), (2, second, "Dropout of 0.2 was applied"))


def test_a_draft_the_check_flags_goes_to_the_verifier_and_back_for_repair(store) -> None:
    first = chunk_of(store, FIRST)
    repaired = cite(f"{GOOD} [1].", (1, first, GOOD))
    model = Model("Machine translation results", "NEXT: writer", failed_draft(store),
                  "ACTION: [2] repair\nNEXT: writer", repaired, "FINAL: 2")
    outcome = ask(store, model)
    assert outcome.status == COMPLETE and outcome.returned == 2
    assert [kind for kind, _, _ in model.calls] == ["judge", "text", "complete", "text", "revise", "text"]
    assert "What the checker found:" in model.calls[4][2]  # v1's repair prompt
    assert [d.revises for d in outcome.state["drafts"]] == [None, 1]


def test_a_revision_that_loses_a_verified_passage_cannot_be_returned(store) -> None:
    second = chunk_of(store, SECOND)
    worse = cite("Dropout of 0.1 was applied to the output of each sub-layer of the model [1].",
                 (1, second, "Dropout of 0.1 was applied to the output of each sub-layer of the model"))
    model = Model("Machine translation results", "NEXT: writer", failed_draft(store),
                  "ACTION: [2] repair\nNEXT: writer", worse, "FINAL: 2", "FINAL: 1")
    outcome = ask(store, model)
    assert outcome.status == COMPLETE and outcome.returned == 1
    assert "loses the verified citation" in model.calls[-1][2]  # the refusal went back to the Lead


# -- v1's decline: an attempt returned that cites nothing (outside review, finding 2) ------


def test_a_returned_attempt_that_cites_nothing_ends_the_run_abstained_and_is_still_shown(store) -> None:
    # v1's own decline (reflection.abstains): no citation, not even one that failed its check.
    model = Model("Machine translation results", "NEXT: writer", cite("The passages do not say."), "FINAL: 1")
    outcome = ask(store, model)
    assert (outcome.status, outcome.reason, outcome.returned) == (ABSTAINED, "the answer cites no passage", 1)
    assert outcome.answer.text == "The passages do not say." and outcome.answer.citations == []


def test_an_answer_whose_citations_all_failed_is_shown_unverified_and_is_not_a_decline(store) -> None:
    unverified = cite("Dropout was applied to every sub-layer [1].",
                      (1, chunk_of(store, FIRST), "words that are in no passage"))
    model = Model("Machine translation results", "NEXT: writer", unverified, "ACTION: [1] drop\nNEXT: done",
                  "FINAL: 1")
    outcome = ask(store, model)
    assert outcome.status == COMPLETE and outcome.answer.citations == outcome.answer.rejected == []
    assert outcome.answer.text == "Dropout was applied to every sub-layer [unverified]."


def test_a_dropped_citation_is_shown_unverified_never_verified(store) -> None:
    model = Model("Machine translation results", "NEXT: writer", failed_draft(store),
                  "ACTION: [2] drop\nNEXT: done", "FINAL: 1")
    outcome = ask(store, model)
    assert outcome.status == COMPLETE
    # I1: the dropped citation is not listed, and its claim is marked unverified.
    assert len(outcome.answer.citations) == 1 and outcome.answer.rejected == []
    assert outcome.answer.text == f"{GOOD} [1]. Dropout was applied to every sub-layer [unverified]."
    assert outcome.tally.verified == 1


# -- every terminal state (I2) ----------------------------------------------------------


def test_the_lead_may_abstain(store) -> None:
    model = Model("Optimizer schedules", "ABSTAIN: the passages discuss another subject")
    outcome = ask(store, model)
    assert outcome.status == ABSTAINED and outcome.answer is None
    assert outcome.reason == "the passages discuss another subject"
    assert marking(outcome.status)


def test_a_run_out_of_calls_returns_its_best_attempt_marked_incomplete(store) -> None:
    first = chunk_of(store, FIRST)
    model = Model("Machine translation results", "NEXT: writer", cite(f"{GOOD} [1].", (1, first, GOOD)))
    outcome = ask(store, model, budget=Budget(max_calls=3))
    assert outcome.status == BUDGET_EXHAUSTED and outcome.returned == 1
    assert len(model.calls) == 3 and marking(outcome.status) == "incomplete (budget)"


def test_a_retry_cannot_pass_the_call_budget(store) -> None:
    # The Lead's reply is unusable, and its one retry would be the fourth call of three.
    model = Model("Machine translation results", "I am thinking.")
    outcome = ask(store, model, budget=Budget(max_calls=2))
    assert outcome.status == BUDGET_EXHAUSTED and len(model.calls) == 2


def test_a_lead_that_cannot_reply_in_the_format_ends_the_run(store) -> None:
    first = chunk_of(store, FIRST)
    model = Model("Machine translation results", "NEXT: writer", cite(f"{GOOD} [1].", (1, first, GOOD)),
                  "I think we are done.", "Yes, finished.")
    outcome = ask(store, model)
    assert outcome.status == PROTOCOL_FAILURE and outcome.returned == 1
    assert marking(outcome.status) == "incomplete (protocol)"


def test_a_run_that_fails_ends_in_error_with_no_answer(store) -> None:
    model = Model("Machine translation results", "NEXT: writer", RuntimeError("the model server went away"))
    outcome = ask(store, model)
    assert outcome.status == ERROR and outcome.answer is None
    assert "the model server went away" in outcome.reason


def test_with_nothing_found_the_writer_is_refused_and_the_lead_abstains(store) -> None:
    model = Model("NEXT: writer", "ABSTAIN: nothing in the corpus matches")
    deps = Deps(scope=ScopedCorpus(store, [FIRST, SECOND]), embedder=Embedder(), model=model,
                search=SEARCH)
    outcome = run(QUESTION, deps)
    assert outcome.status == ABSTAINED
    assert "no passages to write from" in model.calls[1][2]  # no subject check on nothing


# -- I9, I11 and checkpoints ------------------------------------------------------------


def without_times(answer):
    """An answer with its citations' retrieval times taken out: no two runs share them."""
    return replace(answer, citations=[replace(c, retrieved_at="") for c in answer.citations])


def test_the_same_replies_give_the_same_state(store) -> None:
    # I9, compared without the times no two runs share: seconds and retrieval stamps.
    def once():
        first = chunk_of(store, FIRST)
        model = Model("Machine translation results", "NEXT: writer", failed_draft(store),
                      "ACTION: [2] repair\nNEXT: writer", cite(f"{GOOD} [1].", (1, first, GOOD)), "FINAL: 2")
        state = ask(store, model).state
        return {**state,
                "ledger": [replace(s, cost=replace(s.cost, seconds=0.0)) for s in state["ledger"]],
                "drafts": [replace(d, answer=without_times(d.answer)) for d in state["drafts"]],
                "result": without_times(state["result"])}

    assert once() == once()


def test_a_hidden_paper_never_reaches_the_lead_or_the_writer(store) -> None:
    second = chunk_of(store, SECOND)
    model = Model("Machine translation results", f"INSPECT: {chunk_of(store, FIRST)}", "NEXT: writer",
                  cite("Dropout of 0.1 was applied to the output of each sub-layer of the model [1].",
                       (1, second, "Dropout of 0.1 was applied to the output of each sub-layer of the model")),
                  "FINAL: 1")
    outcome = ask(store, model, hidden=[FIRST])
    assert outcome.status == COMPLETE
    assert all("2608.11111" not in user and "28.4 BLEU" not in user for _, _, user in model.calls)


def test_a_finished_run_leaves_no_checkpoint_behind(store, tmp_path: Path) -> None:
    # Every checkpoint holds the whole state, so a run that ended keeps none (plan, M3).
    first = chunk_of(store, FIRST)
    model = Model("Machine translation results", "NEXT: writer", cite(f"{GOOD} [1].", (1, first, GOOD)),
                  "FINAL: 1")
    with checkpoints(tmp_path / "checkpoints.db") as saver:
        deps = Deps(scope=ScopedCorpus(store), embedder=Embedder(), model=model, search=SEARCH)
        outcome = run(QUESTION, deps, saver=saver, thread_id="job-1")
        assert saver.get_tuple({"configurable": {"thread_id": "job-1"}}) is None
    assert outcome.status == COMPLETE and outcome.state["returned"] == 1


# -- the paths between: problems, caps and the Lead's passages ---------------------------


def test_a_call_that_fails_is_still_counted(store) -> None:
    from verbatim.answers import FormatError

    first = chunk_of(store, FIRST)
    model = Model("Machine translation results", "NEXT: writer", FormatError("no ANSWER line", "hmm"),
                  cite(f"{GOOD} [1].", (1, first, GOOD)), "FINAL: 1")
    outcome = ask(store, model)
    assert outcome.status == COMPLETE
    assert [step.name for step in outcome.ledger if step.kind == "model"] == [
        "describer", "lead", "writer", "writer", "lead"]


def test_a_writer_that_cannot_write_in_the_format_hands_back_to_the_lead(store) -> None:
    from verbatim.answers import FormatError

    # The rest of the queue is dropped: there is no draft for the verifier.
    model = Model("Machine translation results", "NEXT: writer, verifier", FormatError("no", "a"),
                  FormatError("no", "b"), "ABSTAIN: the writer could not answer")
    outcome = ask(store, model)
    assert outcome.status == ABSTAINED
    assert '<note from="writer">its write could not be read, twice</note>' in model.calls[-1][2]


def test_the_verifiers_research_request_reaches_the_lead_as_a_note(store) -> None:
    model = Model("Machine translation results", "NEXT: writer", failed_draft(store),
                  "ACTION: [2] keep_unverified\nNEXT: done\nRESEARCH: who measured dropout", "FINAL: 1")
    outcome = ask(store, model)
    assert outcome.status == COMPLETE
    assert '<note from="verifier">on attempt 1, asks for research: who measured dropout</note>' in model.calls[-1][2]


def test_a_repair_goes_to_the_lead_not_back_to_the_verifier(store) -> None:
    # v1 repairs once; a flagged repair is the Lead's to judge, not another loop.
    first = chunk_of(store, FIRST)
    flagged = cite(f"{GOOD} [1]. Larger ensembles would generalise better across languages.",
                   (1, first, GOOD))
    model = Model("Machine translation results", "NEXT: writer", failed_draft(store),
                  "ACTION: [2] repair\nNEXT: writer", flagged, "FINAL: 2")
    outcome = ask(store, model)
    assert outcome.status == COMPLETE
    assert [kind for kind, _, _ in model.calls][-2:] == ["revise", "text"]


def test_the_lead_can_give_the_writer_other_passages(store) -> None:
    second = chunk_of(store, SECOND)
    model = Model("Machine translation results", f"NEXT: writer\nPASSAGES: {second}",
                  cite("Dropout of 0.1 was applied to the output of each sub-layer of the model [1].",
                       (1, second, "Dropout of 0.1 was applied to the output of each sub-layer of the model")),
                  "FINAL: 1")
    outcome = ask(store, model)
    assert outcome.status == COMPLETE
    writer_prompt = model.calls[2][2]
    assert second in writer_prompt and chunk_of(store, FIRST) not in writer_prompt


def test_the_leads_turns_are_capped(store) -> None:
    from verbatim.agents.ask_graph import MAX_LEAD_TURNS

    first = chunk_of(store, FIRST)
    looping = Model("Machine translation results", f"INSPECT: {first}", f"INSPECT: {first}")
    outcome = ask(store, looping, max_turns=2)
    assert outcome.status == BUDGET_EXHAUSTED and outcome.reason == "the Lead took its 2 turns"
    assert len(looping.calls) == 3
    assert Deps(scope=None, embedder=None, model=None).max_turns == MAX_LEAD_TURNS == 12  # unless team sets it


def test_a_lead_that_calls_no_model_is_capped_by_its_turns(store) -> None:
    # The turn cap counts decisions, not model calls, so a rule policy cannot loop.
    class Inspecting:
        def decide(self, view, facts, refuse, ask):
            return Inspect(ids=(first,))

    first = chunk_of(store, FIRST)
    outcome = ask(store, Model("Machine translation results"), policy=Inspecting())
    assert outcome.status == BUDGET_EXHAUSTED and "12 turns" in outcome.reason
    assert sum(step.kind == "decision" for step in outcome.ledger) == 12


def test_a_draft_with_no_attempt_left_is_not_sent_to_the_verifier(store) -> None:
    # Nothing could go back, so the Verifier is not paid for; the Lead sees no attempts left.
    model = Model("Machine translation results", "NEXT: writer", failed_draft(store),
                  "NEXT: writer", "FINAL: 1")
    outcome = ask(store, model, budget=Budget(max_attempts=1))
    assert outcome.status == COMPLETE and outcome.returned == 1
    assert [kind for kind, _, _ in model.calls] == ["judge", "text", "complete", "text", "text"]
    assert "1 writer attempt left" in model.calls[1][2] and "0 writer attempts left" in model.calls[3][2]
    assert "no writer attempts are left" in model.calls[4][2]  # the second writer step was refused


def test_a_verifier_the_lead_queues_with_no_attempt_left_cannot_send_back(store) -> None:
    model = Model("Machine translation results", "NEXT: writer, verifier", failed_draft(store),
                  "ACTION: [2] repair\nNEXT: writer", "ACTION: [2] drop\nNEXT: done", "FINAL: 1")
    outcome = ask(store, model, budget=Budget(max_attempts=1))
    assert outcome.status == COMPLETE and len(outcome.answer.citations) == 1
    assert "THE DRAFT CANNOT GO BACK" in model.calls[3][2]
    assert "nothing can be repaired" in model.calls[4][2]


# -- the review of M2d and M2e: what the local model wrote, and the paths it found --------


def test_a_next_line_that_names_inspect_is_read_as_inspect(store) -> None:
    # Live, the Lead's first reply was NEXT: INSPECT: <ids> in 8 runs of 8.
    first = chunk_of(store, FIRST)
    model = Model("Machine translation results", f"NEXT: INSPECT: {first}", "NEXT: writer",
                  cite(f"{GOOD} [1].", (1, first, GOOD)), "FINAL: 1")
    outcome = ask(store, model)
    assert outcome.status == COMPLETE
    assert f'<passage id="{first}">{PASSAGE}</passage>' in model.calls[2][2]


def test_the_lead_reads_an_excerpt_of_each_passage_and_what_the_writer_gets(store) -> None:
    # Live, the Lead tried to inspect in 11 of 12 first turns: its view had ids and no words.
    model = Model("Machine translation results", "ABSTAIN: off topic")
    ask(store, model)
    view = model.calls[1][2]
    assert f"- {chunk_of(store, FIRST)}  2608.11111v1, p. 1  found by opening (rank 1)" in view
    assert f"  <passage>{PASSAGE}</passage>" in view and f"  <passage>{OTHER}</passage>" in view
    assert "the writer gets the first 2 passages listed" in view
    assert "STEPS YOU CAN QUEUE: researcher, skeptic, writer, verifier" in view


def test_after_research_the_writer_gets_what_it_found_after_the_opening_passages(store) -> None:
    first, second = chunk_of(store, FIRST), chunk_of(store, SECOND)
    model = Model("Machine translation results",
                  "NEXT: researcher, writer\nBRIEF: how dropout was applied",
                  "CALL: search_chunks\nquery: dropout sub-layer", "DONE: dropout of 0.1",
                  cite(f"{GOOD} [1].", (1, first, GOOD)), "FINAL: 1")
    deps = Deps(scope=ScopedCorpus(store), embedder=Embedder(), model=model,
                search={**SEARCH, "limit": 1})
    outcome = run(QUESTION, deps)
    assert outcome.status == COMPLETE and outcome.state["opening"] == [first]
    assert outcome.state["drafts"][0].brief.passage_ids == (first, second)
    assert "the writer gets the first 2 passages listed" in model.calls[-1][2]


def test_a_writer_with_no_passages_is_not_called(store) -> None:
    # Research first is legal on an empty board; if it finds nothing, nothing is written.
    model = Model("NEXT: researcher, writer\nBRIEF: find anything", "CALL: search_chunks\nquery: BLEU",
                  "DONE: nothing found", "ABSTAIN: nothing in the corpus matches")
    deps = Deps(scope=ScopedCorpus(store, [FIRST, SECOND]), embedder=Embedder(), model=model,
                search=SEARCH)
    outcome = run(QUESTION, deps)
    assert outcome.status == ABSTAINED and "complete" not in [kind for kind, _, _ in model.calls]
    assert '<note from="writer">it was given no passages to write from</note>' in model.calls[-1][2]


def two_passed(store) -> dict:
    first, second = chunk_of(store, FIRST), chunk_of(store, SECOND)
    return cite(f"{GOOD} [1]. Dropout was applied to every sub-layer [2].",
                (1, first, GOOD), (2, second, "Dropout of 0.1 was applied"))


def test_a_repair_of_what_the_verifier_removed_can_be_returned(store) -> None:
    # Review of M2d: a passed citation sent back for repair barred every repair, under
    # v1's refusal, as long as attempts were compared before the Verifier's decisions.
    first = chunk_of(store, FIRST)
    model = Model("Machine translation results", "NEXT: writer", two_passed(store),
                  "NEXT: verifier", "ACTION: [2] repair\nNEXT: writer",
                  cite(f"{GOOD} [1].", (1, first, GOOD)), "FINAL: 2")
    outcome = ask(store, model)
    assert outcome.status == COMPLETE and outcome.returned == 2
    first_attempt = outcome.state["drafts"][0]
    assert (first_attempt.tally.verified, first_attempt.tally.passages) == (1, (first,))


def test_the_lead_reads_the_verifiers_decisions_and_the_counts_as_shown(store) -> None:
    model = Model("Machine translation results", "NEXT: writer", two_passed(store),
                  "NEXT: verifier", "ACTION: [2] drop\nNEXT: done", "FINAL: 1")
    outcome = ask(store, model)
    view = model.calls[-1][2]
    assert "attempt 1 cites it as [2]: check passed; the verifier dropped it" in view
    assert "- attempt 1 (draft): 1 verified citation, 1 failed check" in view
    assert f"  <answer>{GOOD} [1]. Dropout was applied to every sub-layer [unverified].</answer>" in view
    assert outcome.tally.verified == 1 and "[unverified]" in outcome.answer.text


def test_a_run_that_fails_keeps_every_step_it_took(store) -> None:
    # I5: the failed call and the steps before it, though the node that made it failed.
    model = Model("Machine translation results", "NEXT: writer", RuntimeError("the model server went away"))
    outcome = ask(store, model)
    assert outcome.status == ERROR
    assert [(step.kind, step.name) for step in outcome.ledger] == [
        ("model", "describer"), ("model", "lead"), ("decision", "lead"), ("model", "writer")]
    assert sum(step.cost.calls for step in outcome.ledger) == 3


def test_the_time_limit_is_the_budgets(store) -> None:
    model = Model()
    outcome = ask(store, model, budget=Budget(max_seconds=0))
    assert outcome.status == BUDGET_EXHAUSTED and "deadline" in outcome.reason and model.calls == []


def test_the_verifier_may_decide_on_a_marker_with_no_cite_line(store) -> None:
    # Live, both first Verifier replies on such a draft decided on that marker, and were refused.
    first = chunk_of(store, FIRST)
    dangling = cite(f"{GOOD} [1]. Training took three and a half days [2].", (1, first, GOOD))
    model = Model("Machine translation results", "NEXT: writer", dangling,
                  "ACTION: [2] drop\nNEXT: done", "FINAL: 1")
    outcome = ask(store, model)
    assert outcome.status == COMPLETE and len(model.calls) == 5


def test_the_subject_threshold_is_the_configured_one(store, monkeypatch) -> None:
    from verbatim import config

    monkeypatch.setattr(config, "SUBJECT_WARN_BELOW", 0.5)
    model = Model("Machine translation results", "ABSTAIN: off topic")
    ask(store, model)
    assert "Below 0.50 they are probably about another subject" in model.calls[1][2]


# -- the paths between steps, each held by a test (the review's mutations) ----------------


def test_the_leads_passages_are_for_the_next_writer_step(store) -> None:
    first, second = chunk_of(store, FIRST), chunk_of(store, SECOND)
    model = Model("Machine translation results", f"NEXT: writer, writer\nPASSAGES: {second}",
                  cite("Dropout of 0.1 was applied [1].", (1, second, "Dropout of 0.1 was applied")),
                  cite(f"{GOOD} [1].", (1, first, GOOD)), "FINAL: 2")
    outcome = ask(store, model)
    assert [d.brief.passage_ids for d in outcome.state["drafts"]] == [(second,), (first, second)]


def test_a_writer_step_past_the_attempts_left_ends_the_run(store) -> None:
    # The contract refuses a queue with more writer steps than attempts left, but a
    # send-back can spend one of them before the queue's second writer step.
    first = chunk_of(store, FIRST)
    model = Model("Machine translation results", "NEXT: writer, writer", failed_draft(store),
                  "ACTION: [2] repair\nNEXT: writer", cite(f"{GOOD} [1].", (1, first, GOOD)))
    outcome = ask(store, model, budget=Budget(max_attempts=2))
    assert outcome.status == BUDGET_EXHAUSTED and "2 attempts reached the limit" in outcome.reason
    assert len(outcome.state["drafts"]) == 2 and outcome.returned == 2


def test_a_verifier_the_lead_queued_runs_once(store) -> None:
    model = Model("Machine translation results", "NEXT: writer, verifier", failed_draft(store),
                  "ACTION: [2] drop\nNEXT: done", "FINAL: 1")
    outcome = ask(store, model)
    assert outcome.status == COMPLETE
    assert [step.name for step in outcome.ledger if step.kind == "model"].count("verifier") == 1


def test_a_research_request_hands_the_run_back_to_the_lead(store) -> None:
    model = Model("Machine translation results", "NEXT: writer, researcher\nBRIEF: who measured it",
                  failed_draft(store), "ACTION: [2] drop\nNEXT: done\nRESEARCH: who measured dropout",
                  "FINAL: 1")
    outcome = ask(store, model)
    assert outcome.status == COMPLETE and "researcher" not in [s.name for s in outcome.ledger]


def test_a_repair_keeps_the_rest_of_the_queue(store) -> None:
    first = chunk_of(store, FIRST)
    model = Model("Machine translation results", "NEXT: writer, skeptic\nCLAIM: the model reaches 28.4 BLEU",
                  failed_draft(store), "ACTION: [2] repair\nNEXT: writer",
                  cite(f"{GOOD} [1].", (1, first, GOOD)),
                  "CALL: search_chunks\nquery: BLEU fails", "DONE: nothing against it", "FINAL: 2")
    outcome = ask(store, model)
    assert outcome.status == COMPLETE and outcome.returned == 2
    assert "YOUR TASK: the model reaches 28.4 BLEU" in model.calls[5][2]  # the skeptic's claim


def test_an_incomplete_run_returns_the_first_attempt_by_rank_not_the_latest(store) -> None:
    first, second = chunk_of(store, FIRST), chunk_of(store, SECOND)
    sentence = "Dropout of 0.1 was applied to the output of each sub-layer of the model"
    model = Model("Machine translation results", "NEXT: writer", cite(f"{GOOD} [1].", (1, first, GOOD)),
                  f"NEXT: writer\nPASSAGES: {second}", cite(f"{sentence} [1].", (1, second, sentence)))
    outcome = ask(store, model, budget=Budget(max_calls=5))
    assert outcome.status == BUDGET_EXHAUSTED and len(outcome.state["drafts"]) == 2
    assert outcome.returned == 1  # tied on every count, so the earlier


def test_the_board_is_listed_in_the_order_found() -> None:
    from verbatim.agents.ask_graph import board_order, writer_default
    from verbatim.agents.state import Evidence, Found

    def found(chunk_id: str, round_: int, rank: int) -> Evidence:
        return Evidence(chunk_id, "2608.11111v1", (Found(round_, "t", "q", rank, "a"),))

    board = [found("a" * 20, 0, 2), found("b" * 20, 0, 1), found("c" * 20, 3, 2), found("d" * 20, 3, 1)]
    assert board_order(board) == ["b" * 20, "a" * 20, "d" * 20, "c" * 20]
    assert writer_default(["b" * 20, "a" * 20], board) == ("b" * 20, "a" * 20, "d" * 20, "c" * 20)
    many = [found(f"{n:020x}", 5, n) for n in range(1, 30)]
    assert len(writer_default(["b" * 20], [found("b" * 20, 0, 1), *many])) == 12
    assert writer_default([], []) == ()


def test_the_verifier_reviews_the_latest_attempt(store) -> None:
    first, second = chunk_of(store, FIRST), chunk_of(store, SECOND)
    sentence = "Dropout of 0.1 was applied to the output of each sub-layer of the model"
    model = Model("Machine translation results", "NEXT: writer", cite(f"{GOOD} [1].", (1, first, GOOD)),
                  f"NEXT: writer, verifier\nPASSAGES: {second}", cite(f"{sentence} [1].", (1, second, sentence)),
                  "ACTION: [1] keep\nNEXT: done", "FINAL: 2")
    outcome = ask(store, model)
    assert outcome.status == COMPLETE and "DRAFT (attempt 2):" in model.calls[5][2]


def test_decisions_on_one_attempt_are_not_applied_to_another(store) -> None:
    first = chunk_of(store, FIRST)
    model = Model("Machine translation results", "NEXT: writer", failed_draft(store),
                  "ACTION: [1] drop, [2] drop\nNEXT: done", "NEXT: writer",
                  cite(f"{GOOD} [1].", (1, first, GOOD)), "FINAL: 2")
    outcome = ask(store, model)
    assert outcome.status == COMPLETE and outcome.returned == 2
    assert outcome.answer.text == f"{GOOD} [1]." and len(outcome.answer.citations) == 1


def test_a_repair_is_written_from_the_drafts_passages(store) -> None:
    first, second = chunk_of(store, FIRST), chunk_of(store, SECOND)
    flagged = cite("Dropout was applied to every sub-layer [1].", (1, second, "Dropout of 0.2 was applied"))
    sentence = "Dropout of 0.1 was applied to the output of each sub-layer of the model"
    model = Model("Machine translation results", f"NEXT: writer\nPASSAGES: {second}", flagged,
                  "ACTION: [1] repair\nNEXT: writer", cite(f"{sentence} [1].", (1, second, sentence)),
                  "FINAL: 2")
    outcome = ask(store, model)
    assert outcome.status == COMPLETE
    repair = model.calls[4]
    assert repair[0] == "revise" and second in repair[2] and first not in repair[2]


def test_a_verifier_that_cannot_reply_hands_the_run_back_to_the_lead(store) -> None:
    model = Model("Machine translation results", "NEXT: writer, researcher\nBRIEF: who measured it",
                  failed_draft(store), "It looks fine.", "Still fine.", "FINAL: 1")
    outcome = ask(store, model)
    assert outcome.status == COMPLETE
    assert '<note from="verifier">its replies could not be used, twice</note>' in model.calls[-1][2]


def test_the_lead_reads_the_passages_it_inspected_last(store) -> None:
    first, second = chunk_of(store, FIRST), chunk_of(store, SECOND)
    model = Model("Machine translation results", f"INSPECT: {first}", f"INSPECT: {second}",
                  "ABSTAIN: off topic")
    ask(store, model)
    third = model.calls[3][2]
    assert f'<passage id="{second}">' in third and f'<passage id="{first}">' not in third


# -- the review of the fix round ------------------------------------------------------------


def test_the_board_is_listed_in_the_order_found_not_by_id(store) -> None:
    # The opening's first passage has the larger id: "the first N listed" relies on the order.
    first, second = chunk_of(store, FIRST), chunk_of(store, SECOND)
    assert first > second
    model = Model("Machine translation results", "ABSTAIN: off topic")
    ask(store, model)
    view = model.calls[1][2]
    assert view.index(f"- {first}") < view.index(f"- {second}")


def test_the_lead_reads_the_best_of_a_large_board(tmp_path: Path) -> None:
    # Live, a researcher asked for 20 passages a search; with no cap the board ran past the
    # model's context. The Lead reads the writer's passages and the 12 best others.
    papers = {f"2609.{n:05d}v1": [f"Translation quality reported as BLEU number {n}."] for n in range(1, 9)}
    papers |= {f"2609.{n:05d}v1": [f"Benchmark score number {n} on a held-out set."] for n in range(9, 41)}
    corpus = chunked_corpus(tmp_path, papers)
    with corpus:
        model = Model("Translation results", "NEXT: researcher\nBRIEF: benchmark scores",
                      "CALL: search_chunks\nquery: benchmark score held-out set\nlimit: 20",
                      "DONE: twenty scores", "ABSTAIN: stop")
        deps = Deps(scope=ScopedCorpus(corpus), embedder=Embedder(), model=model, search=SEARCH)
        outcome = run("What translation quality is reported?", deps)
    view = model.calls[-1][2]
    board = outcome.state["board"]
    assert len(board) == 28 and view.count("  <passage>") == 24
    assert "PASSAGES ON THE BOARD (28, the first 24 shown here)" in view
    assert "4 more passages, found lower in the searches that found these, are not shown." in view
    assert "the writer gets the first 12 passages listed" in view


def test_the_board_the_lead_reads_keeps_the_writers_passages_what_is_cited_and_each_searchs_best() -> None:
    from verbatim.agents.ask_graph import BOARD_OTHERS, board_shown
    from verbatim.agents.state import Evidence, Found

    def found(n: int, round_: int, rank: int) -> Evidence:
        return Evidence(f"{n:020x}", "2608.11111v1", (Found(round_, "t", "q", rank, "a"),))

    opening = [found(n, 0, n) for n in range(1, 9)]  # 8 opening passages
    research = [found(100 + n, 3, n) for n in range(1, 21)]  # one research step, ranks 1-20
    skeptic = [found(200 + n, 5, n) for n in range(1, 21)]  # a later step, ranks 1-20
    board = [*opening, *research, *skeptic]
    default = tuple(e.chunk_id for e in opening[:8]) + tuple(e.chunk_id for e in research[:4])
    cited = {skeptic[19].chunk_id}  # cited, though last in its search
    shown = board_shown(board, default, cited)
    assert shown[:12] == list(default)  # the writer's, first, as the view says
    assert skeptic[19].chunk_id in shown
    rest = [chunk_id for chunk_id in shown[12:] if chunk_id != skeptic[19].chunk_id]
    assert len(rest) == BOARD_OTHERS == 12
    # Each search's best in turn: the skeptic's 1st-4th, then the 5th to 8th of both.
    assert rest == [e.chunk_id for e in research[4:8]] + [e.chunk_id for e in skeptic[:8]]
    assert board_shown(board[:10], tuple(e.chunk_id for e in board[:10]), set()) == [
        e.chunk_id for e in board[:10]]


def test_a_writer_with_no_passages_ends_the_queue(store) -> None:
    model = Model("NEXT: researcher, writer, skeptic\nBRIEF: find anything\nCLAIM: something holds",
                  "CALL: search_chunks\nquery: BLEU", "DONE: nothing found", "ABSTAIN: nothing matches")
    deps = Deps(scope=ScopedCorpus(store, [FIRST, SECOND]), embedder=Embedder(), model=model,
                search=SEARCH)
    outcome = run(QUESTION, deps)
    assert outcome.status == ABSTAINED and "skeptic" not in [s.name for s in outcome.ledger]
    assert outcome.state["queue"] == []


def test_a_deadline_the_caller_sets_stands(store) -> None:
    from verbatim.agents.runtime import Deadline

    first = chunk_of(store, FIRST)
    model = Model("Machine translation results", "NEXT: writer", cite(f"{GOOD} [1].", (1, first, GOOD)),
                  "FINAL: 1")
    later = Deadline(at=10.0**12)
    outcome = ask(store, model, budget=Budget(max_seconds=0), deadline=later)
    assert outcome.status == COMPLETE


def test_a_lead_turn_that_ends_in_a_protocol_failure_is_a_decision_step(store) -> None:
    model = Model("Machine translation results", "I am thinking.", "Still thinking.")
    outcome = ask(store, model)
    assert outcome.status == PROTOCOL_FAILURE
    assert [(s.kind, s.name) for s in outcome.ledger][-1] == ("decision", "lead")


def test_a_skeptic_with_no_claim_works_from_the_brief(store) -> None:
    model = Model("Machine translation results", "NEXT: skeptic\nBRIEF: the model reaches 28.4 BLEU",
                  "CALL: search_chunks\nquery: BLEU fails", "DONE: nothing against it", "ABSTAIN: stop")
    ask(store, model)
    assert "YOUR TASK: the model reaches 28.4 BLEU" in model.calls[2][2]


def test_a_researcher_is_told_of_at_most_ten_papers_by_name() -> None:
    from verbatim.agents.ask_graph import _known
    from verbatim.agents.state import Evidence, Found

    board = [Evidence(f"{n:020x}", f"2609.{n:05d}v1", (Found(0, "t", "q", n, "opening"),))
             for n in range(1, 14)]
    known = _known(board)
    assert known.startswith("13 passages from 13 papers: 2609.00001v1 (1), ")
    assert known.endswith(", and 3 more") and known.count("(1)") == 10


def test_a_marker_with_no_cite_line_the_verifier_drops_is_removed_in_the_repair(store) -> None:
    first = chunk_of(store, FIRST)
    dangling = cite(f"{GOOD} [1]. Training took three and a half days [2].", (1, first, GOOD))
    model = Model("Machine translation results", "NEXT: writer", dangling,
                  "ACTION: [2] drop\nNEXT: writer", cite(f"{GOOD} [1].", (1, first, GOOD)), "FINAL: 2")
    outcome = ask(store, model)
    assert outcome.status == COMPLETE and outcome.returned == 2
    repair = model.calls[4][2]
    assert "Remove the marker [2]" in repair and "there is no CITE [2] line" not in repair


# -- M3: the plan's scripted runs, and v1's rules as the Lead -------------------------------


def test_v1s_rules_as_the_lead_answer_as_v1s_plain_ask(store) -> None:
    from rule_policy import RulePolicy

    first = chunk_of(store, FIRST)
    model = Model("Machine translation results", cite(f"{GOOD} [1].", (1, first, GOOD)))
    outcome = ask(store, model, policy=RulePolicy())
    assert outcome.status == COMPLETE and outcome.returned == 1
    assert [kind for kind, _, _ in model.calls] == ["judge", "complete"]  # the Lead calls no model
    v1 = Model(cite(f"{GOOD} [1].", (1, first, GOOD)))
    answer_from_matches(store, v1, QUESTION, hybrid_search(store, Embedder(), QUESTION, **SEARCH),
                        reflection=False)
    assert model.calls[1] == v1.calls[0]
    assert sum(step.kind == "decision" for step in outcome.ledger) == 2


def test_v1s_rules_return_the_repair_v1_would_keep(store) -> None:
    from rule_policy import RulePolicy

    first = chunk_of(store, FIRST)
    model = Model("Machine translation results", failed_draft(store), "ACTION: [2] repair\nNEXT: writer",
                  cite(f"{GOOD} [1].", (1, first, GOOD)))
    outcome = ask(store, model, policy=RulePolicy())
    assert outcome.status == COMPLETE and outcome.returned == 2


def test_v1s_rules_abstain_when_nothing_is_found(store) -> None:
    from rule_policy import RulePolicy

    model = Model()
    deps = Deps(scope=ScopedCorpus(store, [FIRST, SECOND]), embedder=Embedder(), model=model,
                search=SEARCH, policy=RulePolicy())
    outcome = run(QUESTION, deps)
    assert outcome.status == ABSTAINED and model.calls == []


def test_a_strategy_retry_researches_and_writes_again(store) -> None:
    # The first attempt cites nothing; the Lead researches, and the second is written
    # from what research found, after the opening passage.
    first, second = chunk_of(store, FIRST), chunk_of(store, SECOND)
    sentence = "Dropout of 0.1 was applied to the output of each sub-layer of the model"
    model = Model("Machine translation results", "NEXT: writer",
                  {"answer": "The passages do not say how the model was regularised.", "citations": []},
                  "NEXT: researcher, writer\nBRIEF: how dropout was applied",
                  "CALL: search_chunks\nquery: dropout sub-layer", "DONE: dropout of 0.1 on each sub-layer",
                  cite(f"{sentence} [1].", (1, second, sentence)), "FINAL: 2")
    deps = Deps(scope=ScopedCorpus(store), embedder=Embedder(), model=model,
                search={**SEARCH, "limit": 1})
    outcome = run(QUESTION, deps)
    assert outcome.status == COMPLETE and outcome.returned == 2
    assert [d.brief.passage_ids for d in outcome.state["drafts"]] == [(first,), (first, second)]
    assert "it has no verified citation" in model.calls[3][2]


def test_a_recency_question_goes_to_the_catalogue(store) -> None:
    first = chunk_of(store, FIRST)
    model = Model("Machine translation results", "NEXT: researcher\nBRIEF: the newest papers on translation",
                  "CALL: list_papers\nlimit: 5", "DONE: 2608.11111v1 and 2608.22222v1 are the newest",
                  "NEXT: writer", cite(f"{GOOD} [1].", (1, first, GOOD)), "FINAL: 1")
    deps = Deps(scope=ScopedCorpus(store), embedder=Embedder(), model=model, search=SEARCH)
    outcome = run("What are the latest results on translation?", deps)
    assert outcome.status == COMPLETE
    assert "By v1's rule the question asks what is new" in model.calls[1][2]
    assert "<data>" in model.calls[3][2]  # the catalogue's records went back as data


def test_the_writer_reads_nothing_but_its_brief(store) -> None:
    # I3: no Lead notes, no INSPECT output and no research note reach the Writer.
    from verbatim.agents.ask_graph import passages_for
    from verbatim.answers import SYSTEM_PROMPT, build_prompt

    first = chunk_of(store, FIRST)
    model = Model("Machine translation results", f"INSPECT: {first}",
                  "NEXT: researcher, writer\nBRIEF: find the BLEU score",
                  "CALL: search_chunks\nquery: BLEU", "DONE: A NOTE FOR THE LEAD ONLY",
                  cite(f"{GOOD} [1].", (1, first, GOOD)), "FINAL: 1")
    outcome = ask(store, model)
    assert outcome.status == COMPLETE
    kind, system, user = next(call for call in model.calls if call[0] == "complete")
    brief = outcome.state["drafts"][0].brief
    assert system == SYSTEM_PROMPT
    assert user == build_prompt(QUESTION, passages_for(ScopedCorpus(store), brief.passage_ids))
    assert "A NOTE FOR THE LEAD ONLY" not in user


def test_the_asker_can_restrict_the_team_and_instruct_the_lead(store) -> None:
    model = Model("Machine translation results", "NEXT: researcher\nBRIEF: x", "ABSTAIN: stop")
    outcome = ask(store, model, steps=("writer", "verifier"), instructions=("Read one paper only.",))
    assert outcome.status == ABSTAINED
    view = model.calls[1][2]
    assert "ASKED OF YOU: Read one paper only." in view
    assert "STEPS YOU CAN QUEUE: writer, verifier" in view
    assert "'researcher' is not a step" in model.calls[2][2]



# -- M3: resuming a run --------------------------------------------------------------------


def stopped_run(store, saver, thread_id: str = "t1") -> Deps:
    """A run stopped at its first draft, as Ctrl-C or a kill stops one: its checkpoint
    holds the opening and the Lead's first decision."""
    stopping = Model("Machine translation results", "NEXT: writer", KeyboardInterrupt())
    deps = Deps(scope=ScopedCorpus(store), embedder=Embedder(), model=stopping, search=SEARCH)
    with pytest.raises(KeyboardInterrupt):
        run(QUESTION, deps, saver=saver, thread_id=thread_id, settings={"passages": 8, "deep": False})
    return deps


def test_a_stopped_run_resumes_where_it_stopped(store, tmp_path: Path) -> None:
    from verbatim.agents.runner import saved_settings

    first = chunk_of(store, FIRST)
    with checkpoints(tmp_path / "checkpoints.db") as saver:
        deps = stopped_run(store, saver)
        assert saved_settings(saver, "t1") == (QUESTION, {"passages": 8, "deep": False})
        resumed = Model(cite(f"{GOOD} [1].", (1, first, GOOD)), "FINAL: 1")
        outcome = run(None, replace(deps, model=resumed), saver=saver, thread_id="t1", resume=True)
        assert saver.get_tuple({"configurable": {"thread_id": "t1"}}) is None
    assert outcome.status == COMPLETE and outcome.returned == 1
    assert [kind for kind, _, _ in resumed.calls] == ["complete", "text"]  # nothing done twice
    assert [s.name for s in outcome.ledger if s.kind == "model"] == ["describer", "lead", "writer", "lead"]


def test_a_resumed_run_has_the_time_its_budget_has_left(store, tmp_path: Path, monkeypatch) -> None:
    from verbatim.agents import runner

    with checkpoints(tmp_path / "checkpoints.db") as saver:
        deps = stopped_run(store, saver)
        monkeypatch.setattr(runner, "time_used", lambda saver, thread_id: 30.0)
        late = replace(deps, model=Model(), budget=Budget(max_seconds=30))
        outcome = run(None, late, saver=saver, thread_id="t1", resume=True)
    assert outcome.status == BUDGET_EXHAUSTED and "deadline" in outcome.reason


def test_only_an_unfinished_run_can_be_resumed(store, tmp_path: Path) -> None:
    deps = Deps(scope=ScopedCorpus(store), embedder=Embedder(), model=Model(), search=SEARCH)
    with pytest.raises(ValueError, match="checkpoint"):
        run(None, deps, resume=True)
    with checkpoints(tmp_path / "checkpoints.db") as saver:
        with pytest.raises(ValueError, match="no run to resume"):
            run(None, deps, saver=saver, thread_id="never", resume=True)


def test_a_failed_run_keeps_its_checkpoint_to_be_resumed(store, tmp_path: Path) -> None:
    from verbatim.agents.runner import latest_thread

    failing = Model("Machine translation results", "NEXT: writer", RuntimeError("the server went away"))
    with checkpoints(tmp_path / "checkpoints.db") as saver:
        deps = Deps(scope=ScopedCorpus(store), embedder=Embedder(), model=failing, search=SEARCH)
        outcome = run(QUESTION, deps, saver=saver, thread_id="t2")
        assert outcome.status == ERROR
        assert saver.get_tuple({"configurable": {"thread_id": "t2"}}) is not None
        # The failed call is counted once, with the steps the checkpoint already held.
        assert [(s.kind, s.name) for s in outcome.ledger] == [
            ("model", "describer"), ("model", "lead"), ("decision", "lead"), ("model", "writer")]
        stopped_run(store, saver, "t3")
        assert latest_thread(saver) == "t3"
    with checkpoints(tmp_path / "empty.db") as saver:
        assert latest_thread(saver) is None


def test_a_resumed_run_that_fails_counts_the_steps_taken_before_it_stopped(store, tmp_path: Path) -> None:
    with checkpoints(tmp_path / "checkpoints.db") as saver:
        deps = stopped_run(store, saver)
        failing = replace(deps, model=Model(RuntimeError("the model server went away")))
        outcome = run(None, failing, saver=saver, thread_id="t1", resume=True)
    assert outcome.status == ERROR
    # Two steps from before the stop, from the checkpoint; the failed call from this process.
    assert [(s.kind, s.name) for s in outcome.ledger] == [
        ("model", "describer"), ("model", "lead"), ("decision", "lead"), ("model", "writer")]


def test_a_run_its_budget_ends_says_so_in_the_runs_terms(store) -> None:
    # Live: "0 of 0 calls spent" was the last step's share, not the run's limit.
    first = chunk_of(store, FIRST)
    model = Model("Machine translation results", "NEXT: writer", cite(f"{GOOD} [1].", (1, first, GOOD)))
    outcome = ask(store, model, budget=Budget(max_calls=3))
    assert outcome.status == BUDGET_EXHAUSTED and outcome.reason == "the run's 3 model calls are spent"
    tokens = ask(store, Model("Machine translation results", "NEXT: writer", cite(f"{GOOD} [1].", (1, first, GOOD))),
                 budget=Budget(max_tokens=40))
    assert tokens.status == BUDGET_EXHAUSTED and tokens.reason == "the run's 40 tokens are spent"


def test_research_the_budget_cannot_run_is_refused_and_the_lead_told_what_is_left(store) -> None:
    first = chunk_of(store, FIRST)
    # Of five calls, the describer and the Lead's decision take two and three are kept
    # for an answer: none for research.
    model = Model("Machine translation results", "NEXT: researcher\nBRIEF: find more", "NEXT: writer",
                  cite(f"{GOOD} [1].", (1, first, GOOD)), "FINAL: 1")
    outcome = ask(store, model, budget=Budget(max_calls=5))
    assert outcome.status == COMPLETE and outcome.returned == 1
    view = model.calls[1][2]
    assert "LIMITS: 4 model calls left, too few for research" in view
    assert "STEPS YOU CAN QUEUE: writer, verifier" in view  # research is not on offer
    assert "no model calls are left for research" in model.calls[2][2]


def test_a_send_back_needs_the_calls_for_its_repair(store) -> None:
    # The Lead queues the Verifier with two calls left: a repair and the Lead's turn after
    # it would not fit, so the draft cannot go back.
    model = Model("Machine translation results", "NEXT: writer, verifier", failed_draft(store),
                  "ACTION: [2] repair\nNEXT: writer", "ACTION: [2] drop\nNEXT: done")
    outcome = ask(store, model, budget=Budget(max_calls=5))
    assert "THE DRAFT CANNOT GO BACK" in model.calls[3][2] and "nothing can be repaired" in model.calls[4][2]
    assert outcome.status == BUDGET_EXHAUSTED and outcome.returned == 1 and len(outcome.state["drafts"]) == 1
    # Two calls left after a flagged draft: the Verifier is not run on its own.
    short = Model("Machine translation results", "NEXT: writer", failed_draft(store), "FINAL: 1")
    outcome = ask(store, short, budget=Budget(max_calls=5))
    assert outcome.status == COMPLETE and [kind for kind, _, _ in short.calls] == ["judge", "text", "complete", "text"]


def test_the_lead_is_told_when_its_decision_is_the_runs_last_call(store) -> None:
    # Live: on the last call the Lead queued a writer step that had no call to run.
    first = chunk_of(store, FIRST)
    model = Model("Machine translation results", "NEXT: writer", cite(f"{GOOD} [1].", (1, first, GOOD)), "FINAL: 1")
    outcome = ask(store, model, budget=Budget(max_calls=4))
    assert outcome.status == COMPLETE
    last = "THIS IS THE RUN'S LAST MODEL CALL: no step can run after it. Return an attempt with FINAL, or ABSTAIN."
    assert last not in model.calls[1][2] and last in model.calls[3][2]
    assert model.calls[3][2].splitlines()[-2] == last



def test_research_queued_after_research_keeps_calls_of_its_own(store) -> None:
    # Of 10 calls: 2 spent, 3 kept for an answer, 2 for the skeptic queued after the
    # researcher, which gets the other 3.
    first = chunk_of(store, FIRST)
    model = Model("Machine translation results",
                  "NEXT: researcher, skeptic\nBRIEF: find the BLEU score\nCLAIM: it reaches 28.4 BLEU",
                  "CALL: search_chunks\nquery: BLEU", "CALL: search_chunks\nquery: BLEU score",
                  "CALL: search_chunks\nquery: translation", "CALL: search_chunks\nquery: BLEU fails",
                  "DONE: nothing against it", "NEXT: writer", cite(f"{GOOD} [1].", (1, first, GOOD)),
                  "FINAL: 1")
    outcome = ask(store, model, budget=Budget(max_calls=10))
    assert outcome.status == COMPLETE and sum(s.cost.calls for s in outcome.ledger) == 10
    assert [(n.agent, n.text) for n in outcome.state["notes"]] == [
        ("researcher", "3 of 3 calls spent"), ("skeptic", "nothing against it")]


def test_a_run_that_does_no_research_says_nothing_of_research(store) -> None:
    model = Model("Machine translation results", "ABSTAIN: off topic")
    ask(store, model, steps=("writer", "verifier"), budget=Budget(max_calls=12))
    assert "\nLIMITS: 11 model calls left\n" in model.calls[1][2]


def test_the_last_call_line_needs_an_attempt_to_return(store) -> None:
    # With nothing written, a writer step is the honest choice even on the last call.
    model = Model("Machine translation results", "ABSTAIN: off topic")
    ask(store, model, budget=Budget(max_calls=2))
    assert "LAST MODEL CALL" not in model.calls[1][2]


def test_whether_a_repair_fits_is_settled_at_each_verifier_reply(store) -> None:
    # Three calls left after the draft: the Verifier follows it. Its first reply cannot be
    # read, so its second leaves one call: a repair would take the Lead's.
    model = Model("Machine translation results", "NEXT: writer", failed_draft(store), "It looks fine.",
                  "ACTION: [2] repair\nNEXT: writer", "FINAL: 1")
    outcome = ask(store, model, budget=Budget(max_calls=6))
    assert outcome.status == COMPLETE and outcome.returned == 1 and len(outcome.state["drafts"]) == 1
    assert '<note from="verifier">its replies could not be used, twice</note>' in model.calls[-1][2]


def test_a_resumed_run_that_fails_in_research_counts_the_research_before_its_stop(store, tmp_path: Path) -> None:
    # Review of M3a: those steps are in the stopped agent's own checkpoint, not yet the run's.
    with checkpoints(tmp_path / "checkpoints.db") as saver:
        stopping = Model("Machine translation results", "NEXT: researcher\nBRIEF: find the BLEU score",
                         "CALL: search_chunks\nquery: BLEU", KeyboardInterrupt())
        deps = Deps(scope=ScopedCorpus(store), embedder=Embedder(), model=stopping, search=SEARCH)
        with pytest.raises(KeyboardInterrupt):
            run(QUESTION, deps, saver=saver, thread_id="t4")
        failing = replace(deps, model=Model(RuntimeError("the model server went away")))
        outcome = run(None, failing, saver=saver, thread_id="t4", resume=True)
    assert outcome.status == ERROR
    assert [(s.kind, s.name) for s in outcome.ledger] == [
        ("model", "describer"), ("model", "lead"), ("decision", "lead"),
        ("model", "researcher"), ("tool", "search_chunks"), ("model", "researcher")]


# -- the review of M3a: slips no test caught -------------------------------------------------


def test_the_verifier_follows_a_draft_with_exactly_the_calls_a_repair_needs(store) -> None:
    # Three calls left after the draft: the Verifier, the repair and the Lead's turn.
    model = Model("Machine translation results", "NEXT: writer", failed_draft(store),
                  "ACTION: [2] drop\nNEXT: done", "FINAL: 1")
    outcome = ask(store, model, budget=Budget(max_calls=6))
    assert outcome.status == COMPLETE and "verifier" in [s.name for s in outcome.ledger]


@pytest.mark.parametrize(("replies", "calls", "where"), [
    ((), 0, "the opening's subject check"),
    (("Machine translation results", "NEXT: writer"), 2, "the writer"),
    (("Machine translation results", "NEXT: writer, verifier"), 3, "the verifier"),
])
def test_every_step_the_budget_stops_gives_the_runs_reason(store, replies, calls, where) -> None:
    model = Model(*replies, *([failed_draft(store)] if where == "the verifier" else []))
    outcome = ask(store, model, budget=Budget(max_calls=calls))
    assert outcome.status == BUDGET_EXHAUSTED
    assert outcome.reason == f"the run's {calls} model calls are spent", where


def test_a_new_run_is_refused_on_a_thread_that_holds_one(store, tmp_path: Path) -> None:
    with checkpoints(tmp_path / "checkpoints.db") as saver:
        deps = stopped_run(store, saver)
        with pytest.raises(ValueError, match="already holds a run"):
            run(QUESTION, deps, saver=saver, thread_id="t1")


def test_a_rule_policy_reads_the_facts_the_lead_reads(store) -> None:
    first, second = chunk_of(store, FIRST), chunk_of(store, SECOND)
    seen = []

    class Recording:
        def decide(self, view, facts, refuse, ask):
            seen.append(facts)
            return Next(("researcher",), briefs=("how dropout was applied",)) if len(seen) == 1 else Abstain("x")

    model = Model("Machine translation results", "CALL: search_chunks\nquery: dropout sub-layer", "DONE: found")
    deps = Deps(scope=ScopedCorpus(store), embedder=Embedder(), model=model, search={**SEARCH, "limit": 1},
                policy=Recording())
    run(QUESTION, deps)
    facts = seen[-1]
    assert first > second and facts.board == (first, second)  # in the order found, not by id
    assert facts.writer_default == (first, second)  # with what research found, not the opening alone
    assert (facts.subject, facts.closeness) == ("Machine translation results", 1.0)


def test_this_month_reads_as_recency() -> None:
    from verbatim.retrieval import question_shape

    assert question_shape("What changed in quantum error correction this month?") == "recency"


def test_a_passage_an_attempt_cites_stays_on_a_large_board(tmp_path: Path) -> None:
    from verbatim.agents import toolbox

    papers = {f"2609.{n:05d}v1": [f"Translation quality reported as BLEU number {n}."] for n in range(1, 9)}
    papers |= {f"2609.{n:05d}v1": [f"Benchmark score number {n} on a held-out set."] for n in range(9, 41)}
    corpus = chunked_corpus(tmp_path, papers)
    with corpus:
        found = toolbox.search_chunks(ScopedCorpus(corpus), Embedder(), "benchmark score held-out set", limit=20)
        lowest = found[-1]  # the research step's 20th find: past the board the Lead reads
        quote = " ".join(lowest["text"].split()[:5])
        model = Model("Translation results", "NEXT: researcher\nBRIEF: benchmark scores",
                      "CALL: search_chunks\nquery: benchmark score held-out set\nlimit: 20", "DONE: scores",
                      f"NEXT: writer\nPASSAGES: {lowest['chunk_id']}",
                      cite(f"{quote} [1].", (1, lowest["chunk_id"], quote)), "ABSTAIN: stop")
        deps = Deps(scope=ScopedCorpus(corpus), embedder=Embedder(), model=model, search=SEARCH)
        run("What translation quality is reported?", deps)
    assert f"- {lowest['chunk_id']}" not in model.calls[-3][2]  # not shown before it was cited
    assert f"- {lowest['chunk_id']}" in model.calls[-1][2] and "attempt 1 cites it as [1]" in model.calls[-1][2]


def test_a_passage_two_searches_found_takes_its_better_rank() -> None:
    from verbatim.agents.ask_graph import BOARD_OTHERS, board_shown
    from verbatim.agents.state import Evidence, Found

    def found(n: int, *ranks: int) -> Evidence:
        return Evidence(f"{n:020x}", "2608.11111v1", tuple(Found(3, "t", f"q{rank}", rank, "a") for rank in ranks))

    board = [found(n, n) for n in range(1, 21)] + [found(99, 30, 1)]
    shown = board_shown(board, (), set())
    assert f"{99:020x}" in shown and len(shown) == BOARD_OTHERS


@pytest.mark.parametrize(("calls", "limits", "offered"), [
    (12, "LIMITS: 11 model calls left, 7 of them for research", "researcher, skeptic, writer, verifier"),
    (6, "LIMITS: 5 model calls left, too few for research", "writer, verifier"),
])
def test_what_research_may_use_leaves_out_the_leads_own_call(store, calls, limits, offered) -> None:
    # Of what is left, this decision's own call and the three kept for an answer.
    model = Model("Machine translation results", "ABSTAIN: off topic")
    ask(store, model, budget=Budget(max_calls=calls))
    assert limits in model.calls[1][2] and f"STEPS YOU CAN QUEUE: {offered}\n" in model.calls[1][2]


# -- M3b: sessions, one process per run, and stopped runs ----------------------------------


def sessions(saver, thread_id: str = "t1") -> list:
    """The session each of a run's checkpoints was written in, nested graphs' included."""
    from verbatim.agents.runtime import SESSION

    return [(saved.config["configurable"]["checkpoint_ns"], saved.metadata.get(SESSION))
            for saved in saver.list({"configurable": {"thread_id": thread_id}})]


def test_every_checkpoint_says_which_session_wrote_it_nested_ones_too(store, tmp_path: Path) -> None:
    from verbatim.agents.runner import stopped

    stopping = Model("Machine translation results", "NEXT: researcher, writer\nBRIEF: how dropout was applied",
                     "CALL: search_chunks\nquery: dropout sub-layer", KeyboardInterrupt())
    with checkpoints(tmp_path / "checkpoints.db") as saver:
        deps = Deps(scope=ScopedCorpus(store), embedder=Embedder(), model=stopping, search=SEARCH)
        with pytest.raises(KeyboardInterrupt):  # stopped inside the researcher's own graph
            run(QUESTION, deps, saver=saver, thread_id="t1")
        first = sessions(saver)
        # The researcher's call is saved in its own graph, and the call Ctrl-C stopped is kept
        # with the run (I5): the listing counts both.
        assert [item.calls for item in stopped(saver)] == [4]
        resumed = Model("DONE: dropout of 0.1", KeyboardInterrupt())
        with pytest.raises(KeyboardInterrupt):
            run(None, replace(deps, model=resumed), saver=saver, thread_id="t1", resume=True)
        both = sessions(saver)
    assert any(namespace for namespace, _ in first)  # the researcher's checkpoints are listed
    assert len({session for _, session in first}) == 1 and None not in {session for _, session in first}
    assert len({session for _, session in both}) == 2 and set(first) < set(both)


def test_a_run_resumed_twice_counts_none_of_the_time_it_sat_stopped(store, tmp_path: Path) -> None:
    import time

    from verbatim.agents.runtime import time_used

    first = chunk_of(store, FIRST)
    with checkpoints(tmp_path / "checkpoints.db") as saver:
        deps = stopped_run(store, saver)  # the first session: stopped at the writer
        time.sleep(0.5)  # stopped
        drafting = Model(cite(f"{GOOD} [1].", (1, first, GOOD)), KeyboardInterrupt())
        with pytest.raises(KeyboardInterrupt):  # the second: drafts, then stops at the Lead
            run(None, replace(deps, model=drafting), saver=saver, thread_id="t1", resume=True)
        used = time_used(saver, "t1")
    # From its first checkpoint to its latest it spans the half second it sat stopped.
    assert 0.0 < used < 0.5


def test_a_run_going_on_in_another_process_is_neither_run_again_nor_picked_as_the_latest(store, tmp_path: Path) -> None:
    from helpers import held_elsewhere
    from verbatim.agents.runner import latest_thread
    from verbatim.agents.runtime import RunInProgress

    with checkpoints(tmp_path / "checkpoints.db") as saver:
        deps = stopped_run(store, saver, "t1")
        stopped_run(store, saver, "t2")
        with held_elsewhere(saver, "t2"):  # as a process resuming it holds it
            with pytest.raises(RunInProgress, match="run t2 is still going in another process"):
                run(None, deps, saver=saver, thread_id="t2", resume=True)
            assert latest_thread(saver) == "t1"
            with held_elsewhere(saver, "t1"):
                assert latest_thread(saver) is None
        assert latest_thread(saver) == "t2"
        outcome = run(None, replace(deps, model=Model(RuntimeError("down"))), saver=saver, thread_id="t2",
                      resume=True)
    assert outcome.status == ERROR  # held for its run, and let go after


def test_stopped_runs_are_listed_newest_first_and_can_be_discarded(store, tmp_path: Path) -> None:
    from helpers import held_elsewhere
    from verbatim.agents.runner import discard, stopped
    from verbatim.agents.runtime import RunInProgress

    with checkpoints(tmp_path / "checkpoints.db") as saver:
        assert stopped(saver) == []
        stopped_run(store, saver, "t1")
        stopped_run(store, saver, "t2")
        with held_elsewhere(saver, "t2"):
            listed = stopped(saver)
            assert [(item.thread, item.question, item.calls, item.running, item.settings) for item in listed] == [
                ("t2", QUESTION, 3, True, {"passages": 8, "deep": False}),  # the call Ctrl-C stopped too
                ("t1", QUESTION, 3, False, {"passages": 8, "deep": False})]
            assert listed[0].saved >= listed[1].saved
            with pytest.raises(RunInProgress, match="t2"):
                discard(saver, "t2")
        discard(saver, "t1")
        assert [item.thread for item in stopped(saver)] == ["t2"]
        assert saver.get_tuple({"configurable": {"thread_id": "t1"}}) is None
        with pytest.raises(ValueError, match="no stopped run t1"):
            discard(saver, "t1")


def test_what_a_result_rests_on_is_its_returned_attempts_passages_or_else_the_opening_search(store) -> None:
    from verbatim.agents.ask_graph import shown_passages

    first, second = chunk_of(store, FIRST), chunk_of(store, SECOND)
    scope = ScopedCorpus(store)
    answered = run(QUESTION, Deps(scope=scope, embedder=Embedder(), search=SEARCH, model=Model(
        "Machine translation results", f"NEXT: writer\nPASSAGES: {first}", cite(f"{GOOD} [1].", (1, first, GOOD)),
        "FINAL: 1")))
    assert [match.chunk.chunk_id for match in shown_passages(scope, answered)] == [first]
    declined = run(QUESTION, Deps(scope=scope, embedder=Embedder(), search=SEARCH, model=Model(
        "Machine translation results", "ABSTAIN: off topic")))
    assert {match.chunk.chunk_id for match in shown_passages(scope, declined)} == {first, second}
    failed = run(QUESTION, Deps(scope=scope, embedder=Embedder(), search=SEARCH, model=Model(RuntimeError("down"))))
    assert failed.status == ERROR and shown_passages(scope, failed) == []


# -- after the M3b trial: a plain ask writes first, and research steps are capped --------------


def test_code_sends_a_plain_ask_to_the_writer_before_the_lead_is_asked(store) -> None:
    # The fourth dev pilot: the Lead's first turn in a plain ask was NEXT: writer in 171 of 181
    # runs (pilots 2-4) and both its replies unusable in 9; v1 writes at once.
    first = chunk_of(store, FIRST)
    model = Model("Machine translation results", cite(f"{GOOD} [1].", (1, first, GOOD)))
    outcome = ask(store, model, plain=True, v1_moves=True)
    assert outcome.status == COMPLETE and outcome.returned == 1
    assert [kind for kind, _, _ in model.calls] == ["judge", "complete"]  # v1's two calls
    assert not any(step.kind == "decision" for step in outcome.ledger)
    # The M8 abstention gate: a decline is returned as v1 returns it, without asking the Lead,
    # which had turned 30 of 134 into answers to questions the corpus cannot answer.
    declined = {"answer": "Not said.", "citations": []}
    model = Model("Machine translation results", declined)
    outcome = ask(store, model, plain=True, v1_moves=True)
    assert outcome.status == ABSTAINED and outcome.returned == 1  # it returns attempt 1, which cites nothing
    assert outcome.reason == "the answer cites no passage"
    assert [kind for kind, _, _ in model.calls] == ["judge", "complete"]  # v1's two calls
    assert not any(step.kind == "decision" for step in outcome.ledger)
    # With --plan, --tools or --deep the Lead still decides what follows a decline.
    model = Model("Machine translation results", "NEXT: writer", declined,
                  "NEXT: researcher\nBRIEF: more on BLEU", "DONE: nothing more", "FINAL: 1")
    outcome = ask(store, model)
    assert outcome.status == ABSTAINED and outcome.returned == 1
    assert [s.name for s in outcome.ledger if s.kind == "model"] == [
        "describer", "lead", "writer", "lead", "researcher", "lead"]


def test_with_nothing_to_write_from_a_run_that_writes_first_may_research_first(store) -> None:
    model = Model("NEXT: researcher, writer\nBRIEF: find anything", "CALL: search_chunks\nquery: BLEU",
                  "DONE: nothing found", "ABSTAIN: nothing in the corpus matches")
    outcome = ask(store, model, hidden=[FIRST, SECOND], plain=True)
    assert outcome.status == ABSTAINED
    assert "STEPS YOU CAN QUEUE: researcher, skeptic, writer, verifier\n" in model.calls[0][2]


# -- after the M3c and M4a pilots: v1's two moves, and a team run that researches once ---------


def test_a_run_that_takes_v1s_moves_returns_a_clean_attempt_without_asking_the_lead(store) -> None:
    # The M3c pilot: after 37 clean first attempts the Lead abstained in 7, which v1 answered.
    first = chunk_of(store, FIRST)
    model = Model("Machine translation results", "NEXT: writer", cite(f"{GOOD} [1].", (1, first, GOOD)))
    outcome = ask(store, model, v1_moves=True)
    assert outcome.status == COMPLETE and outcome.returned == 1
    assert outcome.reason == "attempt 1 may be returned, and the check found nothing in it that v1 would repair"
    assert [s.name for s in outcome.ledger if s.kind == "model"] == ["describer", "lead", "writer"]
    assert sum(s.kind == "decision" for s in outcome.ledger) == 1  # code's return is not the Lead's decision
    # Nor is it a turn: a clean attempt is returned though the Lead's turns are spent.
    model = Model("Machine translation results", "NEXT: writer", cite(f"{GOOD} [1].", (1, first, GOOD)))
    assert ask(store, model, v1_moves=True, max_turns=1).status == COMPLETE
    # Without v1's moves (ask --plan, --tools, --deep) the Lead returns it.
    model = Model("Machine translation results", "NEXT: writer", cite(f"{GOOD} [1].", (1, first, GOOD)), "FINAL: 1")
    outcome = ask(store, model)
    assert outcome.returned == 1 and outcome.reason == ""
    assert [s.name for s in outcome.ledger if s.kind == "model"] == ["describer", "lead", "writer", "lead"]


def test_code_returns_an_attempt_whose_only_problem_is_an_unbacked_sentence(store) -> None:
    # The second dev pilot: v1 returns such an attempt, having no repair for it; the Lead
    # researched in both runs that wrote one (10 and 12 calls, one out of budget).
    first = chunk_of(store, FIRST)
    unbacked = cite(f"{GOOD} [1]. Larger ensembles would generalise better across languages [1].",
                    (1, first, GOOD))
    model = Model("Machine translation results", "NEXT: writer", unbacked)
    outcome = ask(store, model, v1_moves=True)
    assert outcome.status == COMPLETE and outcome.returned == 1
    assert (outcome.tally.unbacked, outcome.tally.failed, outcome.tally.uncited) == (1, 0, 0)
    assert [kind for kind, _, _ in model.calls] == ["judge", "text", "complete"]
    # Without v1's moves the Lead judges it, and is not told it has nothing to fix.
    model = Model("Machine translation results", "NEXT: writer", unbacked, "FINAL: 1")
    assert ask(store, model).returned == 1
    assert "the check found nothing to fix in it" not in model.calls[-1][2].split("ATTEMPTS")[1].split("\n\n")[0]


def test_nothing_queued_runs_after_a_clean_attempt_in_a_run_that_takes_v1s_moves(store) -> None:
    first = chunk_of(store, FIRST)
    clean = cite(f"{GOOD} [1].", (1, first, GOOD))
    for queued in ("NEXT: writer, verifier", "NEXT: writer, writer", "NEXT: writer, researcher\nBRIEF: more"):
        model = Model("Machine translation results", queued, clean)
        outcome = ask(store, model, v1_moves=True)
        assert outcome.status == COMPLETE and outcome.returned == 1
        assert [s.name for s in outcome.ledger if s.kind == "model"] == ["describer", "lead", "writer"]
    # Where they do not hold (ask --plan, --tools, --deep), the queue runs on.
    model = Model("Machine translation results", "NEXT: writer, verifier", clean, "NEXT: done", "FINAL: 1")
    outcome = ask(store, model)
    assert outcome.status == COMPLETE
    assert [s.name for s in outcome.ledger if s.kind == "model"] == ["describer", "lead", "writer", "verifier", "lead"]
    # An attempt with something to fix leaves the queue as it was: the second writer runs,
    # and code returns its clean attempt.
    declined = {"answer": "Not said.", "citations": []}
    model = Model("Machine translation results", "NEXT: writer, writer", declined, clean)
    outcome = ask(store, model, v1_moves=True)
    assert outcome.status == COMPLETE and outcome.returned == 2
    assert [s.name for s in outcome.ledger if s.kind == "model"] == ["describer", "lead", "writer", "writer"]


def test_a_flagged_draft_goes_back_once_whatever_the_verifier_says_in_a_run_that_takes_v1s_moves(store) -> None:
    # The M3c pilot: the Verifier sent back 6 of 23 flagged first attempts, and 10 of the
    # other 17 lost P2 to v1, whose reflection repairs every flagged draft once.
    first = chunk_of(store, FIRST)
    repaired = cite(f"{GOOD} [1].", (1, first, GOOD))
    model = Model("Machine translation results", "NEXT: writer", failed_draft(store),
                  "ACTION: [2] drop\nNEXT: done", repaired)
    outcome = ask(store, model, v1_moves=True)
    assert outcome.status == COMPLETE and outcome.returned == 2
    assert [kind for kind, _, _ in model.calls] == ["judge", "text", "complete", "text", "revise"]
    assert "Remove CITE [2] and its marker [2]" in model.calls[4][2]  # the Verifier's decision, as a fact
    # Without v1's moves the Verifier's "done" stands, and the Lead decides.
    model = Model("Machine translation results", "NEXT: writer", failed_draft(store),
                  "ACTION: [2] drop\nNEXT: done", "FINAL: 1")
    outcome = ask(store, model)
    assert outcome.returned == 1 and [kind for kind, _, _ in model.calls][-2:] == ["text", "text"]


def test_a_flagged_draft_goes_back_with_v1s_findings_when_the_verifier_cannot_reply(store) -> None:
    first = chunk_of(store, FIRST)
    repaired = cite(f"{GOOD} [1].", (1, first, GOOD))
    model = Model("Machine translation results", "NEXT: writer", failed_draft(store),
                  "It looks fine.", "Still fine.", repaired)
    outcome = ask(store, model, v1_moves=True)
    assert outcome.status == COMPLETE and outcome.returned == 2
    assert [kind for kind, _, _ in model.calls] == ["judge", "text", "complete", "text", "text", "revise"]
    # v1's repair, word for word: what the Verifier sends when it asks for one and decides nothing else.
    asked = Model("Machine translation results", "NEXT: writer", failed_draft(store),
                  "ACTION: [2] repair\nNEXT: writer", repaired)
    assert ask(store, asked, v1_moves=True).returned == 2
    assert model.calls[5][1:] == asked.calls[4][1:]


def test_a_fresh_draft_that_goes_back_keeps_no_failed_citation_unverified(store) -> None:
    # The second dev pilot: kept as unverified, a failed citation left v1's findings nothing to
    # send in 5 runs, which went to the Lead (11 to 28 calls; 3 losses to v1, which repairs it).
    first = chunk_of(store, FIRST)
    repaired = cite(f"{GOOD} [1].", (1, first, GOOD))
    model = Model("Machine translation results", "NEXT: writer", failed_draft(store),
                  "ACTION: [2] keep_unverified\nNEXT: done", "ACTION: [2] drop\nNEXT: writer", repaired)
    outcome = ask(store, model, v1_moves=True)
    assert outcome.status == COMPLETE and outcome.returned == 2
    assert [kind for kind, _, _ in model.calls] == ["judge", "text", "complete", "text", "text", "revise"]
    assert "THE DRAFT GOES BACK FOR ONE REPAIR" in model.calls[3][2]
    assert "can only be repair or drop" in model.calls[4][2]  # the refusal went back with the reply
    # Asked twice, the repair gets v1's findings, as when the Verifier cannot reply.
    model = Model("Machine translation results", "NEXT: writer", failed_draft(store),
                  "ACTION: [2] keep_unverified\nNEXT: done", "ACTION: [2] keep_unverified\nNEXT: done", repaired)
    assert ask(store, model, v1_moves=True).returned == 2 and model.calls[-1][0] == "revise"
    # Without v1's moves (ask --plan, --tools, --deep) its decision stands: nothing goes back.
    model = Model("Machine translation results", "NEXT: writer", failed_draft(store),
                  "ACTION: [2] keep_unverified\nNEXT: done", "FINAL: 1")
    outcome = ask(store, model)
    assert outcome.status == COMPLETE and outcome.returned == 1
    assert [kind for kind, _, _ in model.calls] == ["judge", "text", "complete", "text", "text"]
    assert "GOES BACK" not in model.calls[3][2]


def test_v1s_repair_needs_an_attempt_left_and_the_calls_for_it(store) -> None:
    # One attempt allowed: the Verifier does not follow, and the Lead judges the draft.
    model = Model("Machine translation results", "NEXT: writer", failed_draft(store), "FINAL: 1")
    outcome = ask(store, model, v1_moves=True, budget=Budget(max_attempts=1))
    assert outcome.returned == 1 and [kind for kind, _, _ in model.calls] == ["judge", "text", "complete", "text"]
    # A verifier the Lead queues with no attempt left cannot send it back either.
    model = Model("Machine translation results", "NEXT: writer", failed_draft(store), "NEXT: verifier",
                  "ACTION: [2] drop\nNEXT: done", "FINAL: 1")
    outcome = ask(store, model, v1_moves=True, budget=Budget(max_attempts=1))
    assert outcome.returned == 1 and [kind for kind, _, _ in model.calls][-3:] == ["text", "text", "text"]
    # Nor without the calls for the repair and the Lead's turn after it (SEND_BACK_CALLS): with 5,
    # the Verifier does not follow, and the one the Lead queues makes the run's last call.
    model = Model("Machine translation results", "NEXT: writer", failed_draft(store), "NEXT: verifier",
                  "ACTION: [2] drop\nNEXT: done")
    outcome = ask(store, model, v1_moves=True, budget=Budget(max_calls=5))
    assert outcome.status == BUDGET_EXHAUSTED and outcome.returned == 1
    assert [kind for kind, _, _ in model.calls] == ["judge", "text", "complete", "text", "text"]


def test_after_the_one_repair_code_returns_the_better_of_the_draft_and_its_repair(store) -> None:
    # The second dev pilot: after a flagged repair the Lead worked on in 5 runs, once to
    # abstain, and three times to show what it already had, for 4 to 11 more calls.
    first, second = chunk_of(store, FIRST), chunk_of(store, SECOND)
    flagged = cite(f"{GOOD} [1]. Larger ensembles would generalise better across languages.", (1, first, GOOD))
    model = Model("Machine translation results", "NEXT: writer", failed_draft(store),
                  "ACTION: [2] drop\nNEXT: done", flagged)
    outcome = ask(store, model, v1_moves=True)
    assert outcome.status == COMPLETE and outcome.returned == 2  # no failed check, against the draft's one
    assert outcome.reason == ("after the one repair, v1 keeps attempt 2: it has fewer problems than attempt 1, "
                              "keeps its verified passages and adds no unbacked sentence")
    assert [kind for kind, _, _ in model.calls] == ["judge", "text", "complete", "text", "revise"]
    # Nothing the Lead queued runs after it.
    model = Model("Machine translation results", "NEXT: writer, writer", failed_draft(store),
                  "ACTION: [2] drop\nNEXT: done", flagged)
    outcome = ask(store, model, v1_moves=True)
    assert outcome.returned == 2 and [kind for kind, _, _ in model.calls][-1] == "revise"
    # A repair v1's refusals bar leaves the draft to be returned: this one lost its verified passage.
    lost = cite("Dropout was applied to every sub-layer [1].",
                (1, second, "Dropout of 0.1 was applied to the output of each sub-layer of the model"))
    model = Model("Machine translation results", "NEXT: writer", failed_draft(store),
                  "ACTION: [2] drop\nNEXT: writer", lost)
    outcome = ask(store, model, v1_moves=True)
    assert outcome.status == COMPLETE and outcome.returned == 1 and len(model.calls) == 5
    # Without v1's moves the Lead judges the repair, and may have it reviewed.
    model = Model("Machine translation results", "NEXT: writer", failed_draft(store),
                  "ACTION: [2] drop\nNEXT: writer", flagged, "NEXT: verifier", "NEXT: done", "FINAL: 2")
    outcome = ask(store, model)
    assert outcome.returned == 2 and outcome.reason == ""
    assert [kind for kind, _, _ in model.calls].count("revise") == 1


def test_a_repair_that_could_not_be_read_leaves_the_draft_to_be_returned(store) -> None:
    # As in v1, an unreadable repair costs its call and the draft stands.
    from verbatim.answers import FormatError

    model = Model("Machine translation results", "NEXT: writer", failed_draft(store),
                  "ACTION: [2] repair\nNEXT: writer", FormatError("no", "a"))
    outcome = ask(store, model, v1_moves=True)
    assert outcome.status == COMPLETE and outcome.returned == 1
    assert outcome.reason == "the repair could not be read, so attempt 1 stands as written, as v1's draft does"
    assert [kind for kind, _, _ in model.calls] == ["judge", "text", "complete", "text", "revise"]
    # Without v1's moves the Lead hears of it, and decides.
    model = Model("Machine translation results", "NEXT: writer", failed_draft(store),
                  "ACTION: [2] repair\nNEXT: writer", FormatError("no", "a"), "FINAL: 1")
    outcome = ask(store, model)
    assert outcome.returned == 1 and "its repair could not be read" in model.calls[-1][2]


def test_once_research_has_run_code_writes_before_a_team_run_researches_again(store) -> None:
    # The M4a pilot: one team run researched twice before writing and drafted at call 29.
    # Since the review of option 1 code sends it to the writer, as v1's team writes.
    first = chunk_of(store, FIRST)
    model = Model("Machine translation results", "NEXT: researcher\nBRIEF: more on BLEU",
                  "CALL: search_chunks\nquery: BLEU", "DONE: found the BLEU score",
                  failed_draft(store), "ACTION: [2] drop\nNEXT: writer", cite(f"{GOOD} [1].", (1, first, GOOD)))
    outcome = ask(store, model, research_once=True, v1_moves=True)
    assert outcome.status == COMPLETE and outcome.returned == 2
    assert "STEPS YOU CAN QUEUE: researcher, skeptic, writer, verifier\n" in model.calls[1][2]
    assert [s.name for s in outcome.ledger if s.kind == "model"] == [
        "describer", "lead", "researcher", "researcher", "writer", "verifier", "writer"]
    # Once the writer has been tried, an answer that could not be read included, the Lead decides.
    from verbatim.answers import FormatError

    model = Model("Machine translation results", "NEXT: researcher\nBRIEF: more on BLEU",
                  "CALL: search_chunks\nquery: BLEU", "DONE: found the BLEU score",
                  FormatError("no", "a"), FormatError("no", "b"), "NEXT: researcher\nBRIEF: the scores",
                  "CALL: search_chunks\nquery: BLEU scores", "DONE: nothing more", "ABSTAIN: not answered")
    outcome = ask(store, model, research_once=True, v1_moves=True)
    assert outcome.status == ABSTAINED
    assert "STEPS YOU CAN QUEUE: researcher, skeptic, writer, verifier\n" in model.calls[6][2]


def test_a_team_run_with_nothing_to_write_from_after_research_may_abstain(store) -> None:
    model = Model("NEXT: researcher\nBRIEF: find anything", "CALL: search_chunks\nquery: BLEU",
                  "DONE: nothing found", "ABSTAIN: nothing in the corpus matches")
    outcome = ask(store, model, hidden=[FIRST, SECOND], research_once=True, v1_moves=True)
    assert outcome.status == ABSTAINED and len(model.calls) == 4


def test_a_research_step_makes_at_most_five_model_calls(store) -> None:
    # The M3b review: one took six, where the Lead is told up to five; each of its turns was asked twice.
    from verbatim.agents.contract import RESEARCH_CALLS

    model = Model("Machine translation results", "NEXT: researcher\nBRIEF: more on BLEU",
                  "Let me think.", "CALL: search_chunks\nquery: BLEU",
                  "Let me think.", "CALL: search_chunks\nquery: dropout",
                  "Let me think.", "ABSTAIN: nothing more")
    outcome = ask(store, model)
    assert outcome.status == ABSTAINED
    researcher = [step for step in outcome.ledger if step.kind == "model" and step.name == "researcher"]
    assert len(researcher) == RESEARCH_CALLS == 5
    assert '<note from="researcher">' in model.calls[-1][2]  # it said it met its limits


# -- M4: a queue of research steps, each on a line of its own ----------------------------------


def test_each_research_step_queued_works_on_its_own_brief_or_claim(store) -> None:
    model = Model("Machine translation results",
                  "NEXT: researcher, researcher, skeptic\nBRIEF: the BLEU score\nBRIEF: the dropout rate\n"
                  "CLAIM: it translates well", "DONE: the score", "DONE: the rate", "DONE: nothing against it",
                  "ABSTAIN: enough")
    outcome = ask(store, model)
    assert outcome.status == ABSTAINED
    assert [s.name for s in outcome.ledger if s.kind == "model"] == [
        "describer", "lead", "researcher", "researcher", "skeptic", "lead"]
    tasks = [line for call in model.calls[2:5] for line in call[2].splitlines() if line.startswith("YOUR TASK:")]
    assert tasks == ["YOUR TASK: the BLEU score", "YOUR TASK: the dropout rate", "YOUR TASK: it translates well"]
    notes = model.calls[5][2]
    assert notes.index("the score") < notes.index("the rate") < notes.index("nothing against it")


def test_what_each_research_step_found_is_counted_from_the_board() -> None:
    from verbatim.agents.ask_graph import research_found
    from verbatim.agents.state import Evidence, Found, Note

    def way(agent: str, task: str) -> Found:
        return Found(round=1, task=task, query="q", rank=1, agent=agent)

    board = [Evidence("a", "p1", (way("opening", ""), way("researcher", "x"))),
             Evidence("b", "p1", (way("researcher", "x"),)),
             Evidence("c", "p2", (way("skeptic", "y"),)), Evidence("d", "p2", (way("skeptic", "x"),))]
    notes = [Note(("1",), "researcher", "found two", task="x"), Note(("2",), "skeptic", "found one", task="y"),
             Note(("3",), "researcher", "found nothing", task="z"), Note(("4",), "researcher", "again", task="x"),
             Note(("5",), "writer", "its write could not be read")]
    # In the order the steps ran; a brief researched again once; a step that found nothing too.
    assert research_found(notes, board) == [("researcher", "x", 2), ("skeptic", "y", 1), ("researcher", "z", 0)]


def test_langgraphs_recursion_limit_grows_with_the_leads_turns(store, monkeypatch) -> None:
    # team --max-steps can give the Lead more turns than RECURSION_LIMIT was set for.
    from verbatim.agents import ask_graph

    first = chunk_of(store, FIRST)
    monkeypatch.setattr(ask_graph, "RECURSION_LIMIT", 3)
    replies = ("Machine translation results", *[f"INSPECT: {first}"] * 3, "ABSTAIN: enough")
    outcome = ask(store, Model(*replies), max_turns=4)
    assert outcome.status == ABSTAINED


# -- the review of option 1 (2026-11-20): v1's moves, as v1 makes them ------------------------


def test_code_returns_a_draft_in_which_v1_finds_nothing_to_repair(store) -> None:
    # A misquoted quotation in the prose counts as a failed check (I10), but v1's findings have
    # nothing for it, so v1 returns the draft as it is; the Lead was asked instead.
    first = chunk_of(store, FIRST)
    misquoted = cite('The model reaches "Dropout of 0.1 was applied" and 28.4 BLEU [1].', (1, first, GOOD))
    model = Model("Machine translation results", "NEXT: writer", misquoted)
    outcome = ask(store, model, v1_moves=True)
    assert outcome.status == COMPLETE and outcome.returned == 1
    assert (outcome.tally.verified, outcome.tally.failed) == (1, 1)
    assert [kind for kind, _, _ in model.calls] == ["judge", "text", "complete"]


def test_after_the_one_repair_code_keeps_what_v1_keeps_not_the_most_verified(store) -> None:
    # Two more verified citations, but three more failed ones: v1 counts problems, and keeps the draft.
    first, second = chunk_of(store, FIRST), chunk_of(store, SECOND)
    more = cite(f"{GOOD} [1]. {OTHER[:-1]} [2]. Training took three weeks [3]. It used sixteen GPUs [4].",
                (1, first, GOOD), (2, second, OTHER[:-1]), (3, first, "Training took three weeks"),
                (4, first, "sixteen GPUs"))
    model = Model("Machine translation results", "NEXT: writer", failed_draft(store),
                  "ACTION: [2] drop\nNEXT: writer", more)
    outcome = ask(store, model, v1_moves=True)
    drafts = {draft.number: draft for draft in outcome.state["drafts"]}
    assert (drafts[2].tally.verified, drafts[2].tally.failed) == (2, 4)
    assert outcome.status == COMPLETE and outcome.returned == 1
    assert outcome.reason == ("after the one repair, v1 keeps attempt 1 as written: attempt 2 does not have "
                              "fewer problems while keeping its verified passages and adding no unbacked sentence")


def test_a_draft_v1_keeps_is_returned_as_written_not_as_the_verifier_left_it(store) -> None:
    # The Verifier's decisions shape the repair; when no repair is kept, v1's draft stands with
    # its verified citation, where the decisions had left nothing verified.
    from verbatim.answers import FormatError

    first, second = chunk_of(store, FIRST), chunk_of(store, SECOND)
    model = Model("Machine translation results", "NEXT: writer", failed_draft(store),
                  "ACTION: [1] repair\nACTION: [2] repair\nNEXT: writer", FormatError("no", "a"))
    outcome = ask(store, model, v1_moves=True)
    assert outcome.status == COMPLETE and outcome.returned == 1
    assert outcome.reason == "the repair could not be read, so attempt 1 stands as written, as v1's draft does"
    assert [citation.chunk_id for citation in outcome.answer.citations] == [first]
    assert outcome.tally.verified == 1
    # A readable repair v1 does not keep, here one that lost the verified passage, leaves the same.
    lost = cite("Dropout was applied to every sub-layer [1].", (1, second, OTHER[:-1]))
    model = Model("Machine translation results", "NEXT: writer", failed_draft(store),
                  "ACTION: [1] repair\nACTION: [2] repair\nNEXT: writer", lost)
    outcome = ask(store, model, v1_moves=True)
    assert outcome.returned == 1 and [c.chunk_id for c in outcome.answer.citations] == [first]


def test_v1s_repair_keeps_back_only_its_own_call(store) -> None:
    # Code returns right after the repair, so no Lead turn follows it to keep a call for.
    first = chunk_of(store, FIRST)
    repaired = cite(f"{GOOD} [1].", (1, first, GOOD))
    model = Model("Machine translation results", "NEXT: writer", failed_draft(store),
                  "ACTION: [2] drop\nNEXT: writer", repaired)
    outcome = ask(store, model, v1_moves=True, budget=Budget(max_calls=5))
    assert outcome.status == COMPLETE and outcome.returned == 2
    assert [kind for kind, _, _ in model.calls] == ["judge", "text", "complete", "text", "revise"]
    # With 6, a reply sent back still leaves the repair its call.
    model = Model("Machine translation results", "NEXT: writer", failed_draft(store),
                  "ACTION: [2] keep_unverified\nNEXT: done", "ACTION: [2] drop\nNEXT: writer", repaired)
    outcome = ask(store, model, v1_moves=True, budget=Budget(max_calls=6))
    assert outcome.status == COMPLETE and outcome.returned == 2


def test_a_draft_with_nothing_to_send_back_is_not_told_it_goes_back(store) -> None:
    declined = {"answer": "Not said.", "citations": []}
    model = Model("Machine translation results", "NEXT: writer, verifier", declined, "NEXT: done",
                  "ABSTAIN: the corpus does not say")
    outcome = ask(store, model, v1_moves=True)
    assert outcome.status == ABSTAINED
    assert "GOES BACK" not in model.calls[3][2]
    assert [kind for kind, _, _ in model.calls] == ["judge", "text", "complete", "text", "text"]


def test_when_the_draft_goes_back_whatever_is_decided_its_next_line_is_not_refused(store) -> None:
    first = chunk_of(store, FIRST)
    repaired = cite(f"{GOOD} [1].", (1, first, GOOD))
    model = Model("Machine translation results", "NEXT: writer", failed_draft(store),
                  "ACTION: [2] repair\nNEXT: done", repaired)
    outcome = ask(store, model, v1_moves=True)
    assert outcome.status == COMPLETE and outcome.returned == 2
    assert [kind for kind, _, _ in model.calls] == ["judge", "text", "complete", "text", "revise"]


def test_a_draft_that_goes_back_is_told_only_the_decisions_it_may_take(store) -> None:
    first = chunk_of(store, FIRST)
    repaired = cite(f"{GOOD} [1].", (1, first, GOOD))
    model = Model("Machine translation results", "NEXT: writer", failed_draft(store),
                  "ACTION: [2] keep\nNEXT: writer", "ACTION: [2] drop\nNEXT: writer", repaired)
    outcome = ask(store, model, v1_moves=True)
    assert outcome.status == COMPLETE and outcome.returned == 2
    refusal = model.calls[4][2].rsplit("Your reply could not be used:", 1)[1]
    assert "repair or drop" in refusal and "keep_unverified" not in refusal


def test_a_draft_that_goes_back_is_not_asked_for_research_no_lead_would_read(store) -> None:
    first = chunk_of(store, FIRST)
    repaired = cite(f"{GOOD} [1].", (1, first, GOOD))
    model = Model("Machine translation results", "NEXT: writer", failed_draft(store),
                  "ACTION: [2] drop\nNEXT: writer\nRESEARCH: the baselines' scores", repaired)
    outcome = ask(store, model, v1_moves=True)
    assert outcome.status == COMPLETE and outcome.returned == 2
    assert "write no RESEARCH line" in model.calls[3][2]
    assert not any("asks for research" in note.text for note in outcome.state.get("notes", []))


def test_after_research_code_sends_a_team_run_to_the_writer(store) -> None:
    # v1's team writes from what research found; the Lead was asked, and its ABSTAIN refused.
    first = chunk_of(store, FIRST)
    model = Model("Machine translation results", "NEXT: researcher\nBRIEF: more on BLEU",
                  "CALL: search_chunks\nquery: BLEU", "DONE: found the BLEU score",
                  cite(f"{GOOD} [1].", (1, first, GOOD)))
    outcome = ask(store, model, research_once=True, v1_moves=True)
    assert outcome.status == COMPLETE and outcome.returned == 1
    assert [s.name for s in outcome.ledger if s.kind == "model"] == [
        "describer", "lead", "researcher", "researcher", "writer"]
    assert sum(s.kind == "decision" for s in outcome.ledger) == 1


def test_a_team_run_whose_writer_could_not_be_read_may_abstain(store) -> None:
    # An unreadable write records no attempt; the rule waiting for one never lifted.
    from verbatim.answers import FormatError

    model = Model("Machine translation results", "NEXT: researcher\nBRIEF: more on BLEU",
                  "CALL: search_chunks\nquery: BLEU", "DONE: found the BLEU score",
                  FormatError("no", "a"), FormatError("no", "b"), "ABSTAIN: the writer cannot answer")
    outcome = ask(store, model, research_once=True, v1_moves=True)
    assert outcome.status == ABSTAINED
    assert [kind for kind, _, _ in model.calls] == ["judge", "text", "text", "text", "complete", "revise", "text"]


def test_a_team_run_researches_before_it_may_abstain(store) -> None:
    first = chunk_of(store, FIRST)
    model = Model("Machine translation results", "ABSTAIN: nothing", "NEXT: researcher\nBRIEF: more on BLEU",
                  "CALL: search_chunks\nquery: BLEU", "DONE: found the BLEU score",
                  cite(f"{GOOD} [1].", (1, first, GOOD)))
    outcome = ask(store, model, research_once=True, v1_moves=True)
    assert outcome.status == COMPLETE and outcome.returned == 1
    assert "A team run researches before it may ABSTAIN." in model.calls[1][2]
    assert "a team run researches, then writes, before it may abstain" in model.calls[2][2]
    # With no calls for research, it may abstain at once.
    model = Model("Machine translation results", "ABSTAIN: nothing")
    outcome = ask(store, model, research_once=True, v1_moves=True, budget=Budget(max_calls=4))
    assert outcome.status == ABSTAINED and len(model.calls) == 2


def test_a_plain_ask_may_research_once_its_writer_has_been_tried(store) -> None:
    # Code sends the writer first; one whose answer could not be read has gone, and the Lead
    # is asked, with research on offer.
    from verbatim.answers import FormatError

    first = chunk_of(store, FIRST)
    model = Model("Machine translation results", FormatError("no", "a"), FormatError("no", "b"),
                  "NEXT: researcher\nBRIEF: more on BLEU", "CALL: search_chunks\nquery: BLEU",
                  "DONE: found the BLEU score", "NEXT: writer", cite(f"{GOOD} [1].", (1, first, GOOD)))
    outcome = ask(store, model, plain=True, v1_moves=True)
    assert outcome.status == COMPLETE and outcome.returned == 1
    assert "STEPS YOU CAN QUEUE: researcher, skeptic, writer, verifier\n" in model.calls[3][2]


def test_an_inspect_naming_more_than_four_reads_first_the_passages_not_read_before(tmp_path: Path) -> None:
    # Cut to the first four, the same long list read the same four every turn.
    papers = {f"2608.3000{n}v1": [f"The model number {n} translates with attention."] for n in range(1, 7)}
    with chunked_corpus(tmp_path, papers) as corpus:
        ids = [corpus.chunks_for_paper(paper)[0].chunk_id for paper in papers]
        named = "INSPECT: " + ", ".join(ids)
        model = Model("Machine translation results", named, named, "ABSTAIN: nothing")
        assert ask(corpus, model).status == ABSTAINED

    def read(view: str) -> list[str]:
        shown = view.split("PASSAGES YOU INSPECTED")[1].split("LIMITS:")[0]
        return [chunk_id for chunk_id in ids if chunk_id in shown]

    assert read(model.calls[2][2]) == ids[:4]
    assert read(model.calls[3][2]) == ids[4:]


# -- a run streamed to a front end (M7b) ---------------------------------------------


def streamed(events) -> tuple[list[tuple[str, dict]], Any]:
    """A streamed run's events, and the Outcome it ends with, as run returns it."""
    seen = []
    while True:
        try:
            seen.append(next(events))
        except StopIteration as ended:
            return seen, ended.value


def test_a_streamed_run_yields_the_graphs_events_in_order_then_ends_as_run_does(store) -> None:
    first = chunk_of(store, FIRST)
    replies = ("Machine translation results", "NEXT: writer", cite(f"{GOOD} [1].", (1, first, GOOD)), "FINAL: 1")
    with ScopedCorpus.per_thread(store.path) as scope:
        deps = Deps(scope=scope, embedder=Embedder(), model=Model(*replies), search=SEARCH)
        seen, outcome = streamed(stream(QUESTION, deps))
    assert [name for name, _ in seen] == ["searched", "decided", "drafted", "decided", "finished"]
    assert seen[-1][1] == {"status": COMPLETE, "attempt": 1}
    ran = ask(store, Model(*replies))
    assert (outcome.status, outcome.returned, outcome.answer.text) == (ran.status, ran.returned, ran.answer.text)
    assert [step.name for step in outcome.ledger] == [step.name for step in ran.ledger]


def test_a_streamed_run_that_fails_ends_in_error_as_run_does(store) -> None:
    with ScopedCorpus.per_thread(store.path) as scope:
        deps = Deps(scope=scope, embedder=Embedder(), model=Model("Machine translation", RuntimeError("down")),
                    search=SEARCH)
        seen, outcome = streamed(stream(QUESTION, deps))
    assert outcome.status == ERROR and isinstance(outcome.error, RuntimeError)
    assert "finished" not in [name for name, _ in seen]
