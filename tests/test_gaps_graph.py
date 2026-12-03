"""M6: the gaps graph, on scripted runs.

The Prospector proposes gaps with v1's own call, and code rejects those no
single paper could disprove; each Falsifier writes its queries with v1's call,
code runs the searches, and the writer's first draft either cites a passage that
fills the gap or does not. The verdict is v1's, by code, and legal on its
evidence (I6). A hidden paper reaches neither agent (I11).
"""

from __future__ import annotations

from dataclasses import replace
from pathlib import Path
from typing import Any

import pytest

from helpers import chunked_corpus
from test_ask_graph import Embedder, Model, cite
from test_cli_ask import DECLINED
from verbatim.agents import gaps_graph, runner
from verbatim.agents.contract import BUDGET_EXHAUSTED, COMPLETE, legal_verdicts
from verbatim.agents.ask_graph import RECURSION_LIMIT
from verbatim.agents.gaps_graph import GapsDeps
from verbatim.agents.runner import run
from verbatim.agents.runtime import checkpoints, lost_steps
from verbatim.agents.scoped import ScopedCorpus
from verbatim.agents.state import spent
from verbatim.answers import FormatError
from verbatim.contracts import Budget
from verbatim.gaps import PROSPECTOR_SYSTEM, REFUTED, STANDS, UNPROVEN, Gap, falsify, propose_gaps

WORDS = ("alpha", "beta", "gamma", "delta", "epsilon", "zeta", "eta", "theta", "iota")
PAPERS = {f"2609.{number:05d}v1": [f"Magnetic flux in the {word} ring was measured at four kelvin."]
          for number, word in enumerate(WORDS, start=1)}
FIRST = "2609.00001v1"
TOPIC = "magnetic flux in rings"
CLAIM = "no paper measures magnetic flux in rings colder than one kelvin"
VAGUE = "more work is needed on flux"
QUOTE = "Magnetic flux in the alpha ring was measured at four kelvin"
# Three queries reaching all nine papers: the effort floor a standing gap needs.
QUERIES = "QUERY: alpha beta gamma delta\nQUERY: epsilon zeta eta theta\nQUERY: iota\n"
OTHER = "no paper measures flux in rings made of graphene sheets"
TWO = f"GAP: {CLAIM}\nGAP: {OTHER}\n"  # the Prospector's reply naming two gaps


@pytest.fixture
def store(tmp_path: Path):
    corpus = chunked_corpus(tmp_path, PAPERS)
    with corpus:
        yield corpus


def chunk_of(store, paper: str) -> str:
    return store.chunks_for_paper(paper)[0].chunk_id


def refutes(store) -> dict:
    return cite(f"{QUOTE} [1].", (1, chunk_of(store, FIRST), QUOTE))


def gaps(store, model: Model, *, claims: tuple[str, ...] = (), hidden=(), budget: Budget | None = None,
         saver: Any = None, thread_id: str = "gaps", resume: bool = False, **options):
    deps = GapsDeps(scope=ScopedCorpus(store, hidden), embedder=Embedder(), model=model, claims=claims,
                    budget=budget or Budget(), **options)
    return run(None if resume else TOPIC, deps, saver=saver, thread_id=thread_id, resume=resume)


def findings(outcome) -> list[tuple[str, str]]:
    return [(item.claim, item.verdict) for item in outcome.state["findings"]]


# -- v1's moves ---------------------------------------------------------------------------


def test_the_prospector_proposes_with_v1s_call_and_rejects_what_no_paper_could_disprove(store) -> None:
    proposed = f"GAP: {CLAIM}\nGAP: {VAGUE}\n"
    model = Model(proposed, QUERIES, DECLINED)
    outcome = gaps(store, model)
    assert outcome.status == COMPLETE
    assert (outcome.state["gaps"], outcome.state["rejected"]) == ([CLAIM], [VAGUE])
    # The Prospector's call is v1's, word for word, on v1's search.
    v1 = Model(proposed)
    assert [gap.claim for gap in propose_gaps(store, Embedder(), v1.complete_text, TOPIC, limit=4)[0]] == [CLAIM]
    assert model.calls[0] == v1.calls[0] and model.calls[0][1] == PROSPECTOR_SYSTEM


def test_each_falsifier_makes_v1s_calls_and_reaches_v1s_verdict(store) -> None:
    model = Model(QUERIES, DECLINED)
    outcome = gaps(store, model, claims=(CLAIM,))
    v1 = Model(QUERIES, DECLINED)
    expected = falsify(store, Embedder(), v1, v1.complete_text, Gap(topic=TOPIC, claim=CLAIM), queries=4)
    assert model.calls == v1.calls  # the queries, then the writer's first draft, word for word
    [found] = outcome.state["findings"]
    assert (found.verdict, found.reason) == (expected.verdict, expected.reason) == (STANDS, expected.reason)
    assert (found.queries, found.papers, found.passages) == (
        expected.effort.queries, expected.effort.papers, expected.effort.passages)


def test_a_refutation_is_a_verified_quote_or_nothing(store) -> None:
    invented = cite(f"{QUOTE} [1].", (1, chunk_of(store, FIRST), "words that are in no passage"))
    assert findings(gaps(store, Model(QUERIES, invented), claims=(CLAIM,))) == [(CLAIM, STANDS)]
    outcome = gaps(store, Model(QUERIES, refutes(store)), claims=(CLAIM,))
    [found] = outcome.state["findings"]
    assert found.verdict == REFUTED and found.citation.quoted_text == QUOTE
    # I6: the verdict is one the evidence makes legal.
    assert found.verdict in legal_verdicts(refutation_verified=True, queries=len(found.queries),
                                           papers=len(found.papers))


def test_a_verdict_the_evidence_does_not_make_legal_is_never_shown(store, monkeypatch) -> None:
    # I6, enforced by code whatever decides the verdict: "refuted" with no verified citation.
    from verbatim.gaps import Finding

    monkeypatch.setattr(gaps_graph, "judged",
                        lambda gap, effort, answer: Finding(gap=gap, verdict=REFUTED, effort=effort))
    outcome = gaps(store, Model(QUERIES, DECLINED), claims=(CLAIM,))
    assert outcome.status == "error" and "not legal on its evidence (I6)" in outcome.reason


def test_a_falsifier_that_does_not_try_hard_enough_leaves_the_gap_unproven(store) -> None:
    outcome = gaps(store, Model("QUERY: alpha\n", DECLINED), claims=(CLAIM,))
    assert findings(outcome) == [(CLAIM, UNPROVEN)]
    assert "did not try hard enough" in outcome.state["findings"][0].reason


def test_a_writer_reply_that_cannot_be_read_refutes_nothing(store) -> None:
    # v1's falsify raised here and lost the run; v2 judges the gap on the effort made.
    outcome = gaps(store, Model(QUERIES, FormatError("no ANSWER line", "Here is my answer.")), claims=(CLAIM,))
    assert outcome.status == COMPLETE and findings(outcome) == [(CLAIM, STANDS)]


def test_a_hidden_paper_reaches_no_agent(store) -> None:
    hidden_text = PAPERS[FIRST][0]
    model = Model(f"GAP: {CLAIM}\n", QUERIES, refutes(store))
    outcome = gaps(store, model, hidden=[FIRST])
    # I11: neither the Prospector nor the Falsifier's writer reads it, so nothing can cite it.
    assert all(hidden_text not in user for _, _, user in model.calls)
    [found] = outcome.state["findings"]
    assert found.verdict != REFUTED and FIRST not in found.papers
    v1 = Model(QUERIES, refutes(store))
    planted = falsify(store, Embedder(), v1, v1.complete_text, Gap(topic=TOPIC, claim=CLAIM), queries=4,
                      hidden=[FIRST])
    assert (found.verdict, found.papers) == (planted.verdict, planted.effort.papers)


def test_gaps_given_are_falsified_as_they_are_with_none_proposed(store) -> None:
    model = Model(QUERIES, DECLINED, QUERIES, refutes(store))
    outcome = gaps(store, model, claims=(CLAIM, "no paper measures flux in rings made of graphene sheets"))
    assert [kind for kind, _, _ in model.calls] == ["text", "complete", "text", "complete"]  # no Prospector
    assert [verdict for _, verdict in findings(outcome)] == [STANDS, REFUTED]


# -- the ledger, the budget and the terminal state (I2, I5) -------------------------------


def test_every_call_is_a_ledger_step_keyed_where_its_falsifier_ran(store) -> None:
    other = "no paper measures flux in rings made of graphene sheets"
    outcome = gaps(store, Model(f"GAP: {CLAIM}\nGAP: {other}\n", QUERIES, DECLINED, QUERIES, DECLINED))
    assert [step.name for step in outcome.ledger] == ["prospector", "falsifier", "writer", "falsifier", "writer"]
    assert len({step.key for step in outcome.ledger}) == 5 and spent(outcome.ledger).calls == 5


def test_a_falsifier_out_of_calls_leaves_its_gap_unproven_and_the_run_incomplete(store) -> None:
    # 3 calls: the Prospector's, then 1 for each of two falsifiers: their queries, and no draft.
    # A gap no draft was written for has not been tested, however wide its search.
    other = "no paper measures flux in rings made of graphene sheets"
    outcome = gaps(store, Model(f"GAP: {CLAIM}\nGAP: {other}\n", QUERIES, QUERIES), budget=Budget(max_calls=3))
    assert [(item.verdict, item.status) for item in outcome.state["findings"]] == [
        (UNPROVEN, BUDGET_EXHAUSTED), (UNPROVEN, BUDGET_EXHAUSTED)]
    assert outcome.status == BUDGET_EXHAUSTED and outcome.reason.startswith("gap 1 ended budget_exhausted: ")
    outcome = gaps(store, Model(), budget=Budget(max_calls=0))
    assert (outcome.status, outcome.state.get("findings", [])) == (BUDGET_EXHAUSTED, [])


def test_a_run_tries_every_gap_however_many_and_past_langgraphs_own_step_limit(store) -> None:
    # Each gap is tried in a step of its own: more gaps than LangGraph's step limit allows must still
    # all be tried. One call each, their queries, so no draft: each gap is left unproven.
    claims = tuple(f"no paper measures flux in ring number {number}" for number in range(RECURSION_LIMIT))
    outcome = gaps(store, Model(*["QUERY: alpha\n"] * RECURSION_LIMIT), claims=claims,
                   budget=Budget(max_calls=RECURSION_LIMIT))
    assert outcome.status == BUDGET_EXHAUSTED and len(outcome.state["findings"]) == RECURSION_LIMIT


def test_with_nothing_found_on_the_topic_no_gap_is_proposed(store) -> None:
    deps = GapsDeps(scope=ScopedCorpus(store), embedder=Embedder(), model=Model())
    outcome = run("quantum chromodynamics lattice", deps)
    assert outcome.status == COMPLETE and outcome.state["gaps"] == [] and outcome.ledger == ()


def test_a_gaps_run_kept_in_checkpoints_is_told_apart_from_a_report(store, tmp_path: Path) -> None:
    with checkpoints(tmp_path / "checkpoints.db") as saver:
        with pytest.raises(KeyboardInterrupt):
            run(TOPIC, GapsDeps(scope=ScopedCorpus(store), embedder=Embedder(), model=Model(KeyboardInterrupt())),
                saver=saver, thread_id="g")
        assert runner.kind_of(saver, "g") == "gaps" and runner.stopped(saver, "report") == []


# -- stopping and going on: the findings made are kept, and the budget is the run's (I5) -----


def test_a_run_stopped_inside_a_falsifier_keeps_the_findings_made_and_goes_on_with_the_rest(
        store, tmp_path: Path) -> None:
    with checkpoints(tmp_path / "checkpoints.db") as saver:
        with pytest.raises(KeyboardInterrupt):  # Ctrl-C in the second Falsifier's writer call
            gaps(store, Model(TWO, QUERIES, DECLINED, QUERIES, KeyboardInterrupt()), saver=saver, thread_id="g")
        # Its two calls, in a node that never finished, reached no checkpoint: kept for going on.
        assert [step.name for step in lost_steps(saver, "g")] == ["falsifier", "writer"]
        again = Model(QUERIES, refutes(store))
        outcome = gaps(store, again, saver=saver, thread_id="g", resume=True)
    # Neither the Prospector nor the first Falsifier runs again; the second starts over.
    assert [kind for kind, _, _ in again.calls] == ["text", "complete"]
    assert outcome.status == COMPLETE and findings(outcome) == [(CLAIM, STANDS), (OTHER, REFUTED)]
    assert [step.name for step in outcome.ledger] == ["prospector", "falsifier", "writer", "falsifier", "writer"]
    # Every call made, once: the five the run's state holds, and the two Ctrl-C cut short.
    assert [step.name for step in outcome.lost] == ["falsifier", "writer"]
    assert spent([*outcome.ledger, *outcome.lost]).calls == 7


def test_each_finding_is_saved_when_its_falsifier_ends_so_a_kill_loses_only_the_gap_being_tested(
        store, tmp_path: Path) -> None:
    # A kill runs no handler: what survives it is what the checkpoint file holds when it comes.
    path, seen = tmp_path / "checkpoints.db", []

    class Watched(Model):
        """At each writer's call, reads the file as the next process would, through a connection of its own."""

        def complete(self, system: str, user: str, schema: dict) -> Any:
            with checkpoints(path) as other:
                values = gaps_graph.build_gaps(other).get_state({"configurable": {"thread_id": "g"}}).values
            seen.append([(item.claim, item.verdict) for item in values.get("findings", [])])
            return super().complete(system, user, schema)

    with checkpoints(path) as saver:
        outcome = gaps(store, Watched(TWO, QUERIES, DECLINED, QUERIES, DECLINED), saver=saver, thread_id="g")
    assert outcome.status == COMPLETE
    # While the second gap was being tested, the first's finding was on disk already.
    assert seen == [[], [(CLAIM, STANDS)]]


def test_a_falsifier_that_goes_on_has_only_what_is_left_of_its_share(store, tmp_path: Path) -> None:
    # 5 calls: the Prospector's, then 2 for each Falsifier. The second spent its 2 before Ctrl-C stopped
    # it, so going on it has none: its gap is left untested, not tested on calls the run has not got.
    with checkpoints(tmp_path / "checkpoints.db") as saver:
        with pytest.raises(KeyboardInterrupt):
            gaps(store, Model(TWO, QUERIES, DECLINED, QUERIES, KeyboardInterrupt()), budget=Budget(max_calls=5),
                 saver=saver, thread_id="g")
        again = Model(QUERIES, refutes(store))
        outcome = gaps(store, again, budget=Budget(max_calls=5), saver=saver, thread_id="g", resume=True)
    assert again.calls == []
    assert [(item.verdict, item.status) for item in outcome.state["findings"]] == [
        (STANDS, COMPLETE), (UNPROVEN, BUDGET_EXHAUSTED)]
    assert outcome.status == BUDGET_EXHAUSTED and spent([*outcome.ledger, *outcome.lost]).calls == 5


def test_a_run_stopped_before_its_gaps_were_named_shares_out_what_the_budget_has_left(
        store, tmp_path: Path) -> None:
    # Ctrl-C in the Prospector's call, which counts: going on, 4 of the 5 calls are left; the
    # Prospector takes 1 of them, and the 3 left are shared 2 and 1, too few for the second draft.
    with checkpoints(tmp_path / "checkpoints.db") as saver:
        with pytest.raises(KeyboardInterrupt):
            gaps(store, Model(KeyboardInterrupt()), budget=Budget(max_calls=5), saver=saver, thread_id="g")
        again = Model(TWO, QUERIES, DECLINED, QUERIES)
        outcome = gaps(store, again, budget=Budget(max_calls=5), saver=saver, thread_id="g", resume=True)
    assert [kind for kind, _, _ in again.calls] == ["text", "text", "complete", "text"]
    assert [(item.verdict, item.status) for item in outcome.state["findings"]] == [
        (STANDS, COMPLETE), (UNPROVEN, BUDGET_EXHAUSTED)]
    assert [step.name for step in outcome.lost] == ["prospector"]
    assert spent([*outcome.ledger, *outcome.lost]).calls == 5


def options_reach(store, **given: Any) -> GapsDeps:
    return gaps_graph.gaps_deps({"limit": 4, "queries": 4, **given}, ScopedCorpus(store), Embedder(), Model())


def test_the_limit_and_queries_flags_reach_the_run(store) -> None:
    deps = options_reach(store, limit=2, queries=3)
    assert (deps.limit, deps.queries) == (2, 3)
    model = Model(f"GAP: {CLAIM}\nGAP: no paper measures flux in rings made of graphene sheets\n", QUERIES, DECLINED)
    outcome = run(TOPIC, replace(deps, model=model, limit=1))
    assert outcome.state["gaps"] == [CLAIM]  # at most --limit gaps
