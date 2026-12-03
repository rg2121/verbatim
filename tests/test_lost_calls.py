"""I5 across sessions: a call made in a node that never finished is counted once.

A failed or interrupted node writes nothing to the run's state, so its calls
reach no checkpoint. runner.run keeps them in the checkpoint file when the run
stops (on a failure or Ctrl-C, not a kill), and a resumed run counts them: in
what it shows it spent, against its budget, and in a stopped run's listing. A
run that finishes, or is discarded, leaves none behind.
"""

from __future__ import annotations

from pathlib import Path

import pytest

from test_ask_graph import FIRST, GOOD, QUESTION, SEARCH, Embedder, Model, chunk_of, cite, store  # noqa: F401
from verbatim.agents import runner
from verbatim.agents.contract import BUDGET_EXHAUSTED, COMPLETE, ERROR
from verbatim.agents.ask_graph import Deps
from verbatim.agents.runner import run
from verbatim.agents.runtime import checkpoints, forget_lost, keep_lost, lost_steps
from verbatim.agents.scoped import ScopedCorpus
from verbatim.agents.state import Step, spent
from verbatim.contracts import Budget, Cost


def plain(store, model: Model, budget: Budget | None = None) -> Deps:
    """A plain ask, as the CLI asks one: code sends it to the writer first."""
    return Deps(scope=ScopedCorpus(store), embedder=Embedder(), model=model, search=SEARCH,
                budget=budget or Budget(), plain=True, v1_moves=True)


def written(store) -> dict:
    return cite(f"{GOOD} [1].", (1, chunk_of(store, FIRST), GOOD))


def test_a_call_lost_to_a_failure_is_counted_once_when_the_run_goes_on(store, tmp_path: Path) -> None:
    with checkpoints(tmp_path / "checkpoints.db") as saver:
        failed = run(QUESTION, plain(store, Model("Machine translation", RuntimeError("down"))), saver=saver,
                     thread_id="t")
        assert failed.status == ERROR and [step.name for step in failed.ledger] == ["describer", "writer"]
        [stopped] = runner.stopped(saver)
        assert stopped.calls == 2  # the writer's failed call is counted with the rest
        again = run(None, plain(store, Model(written(store))), saver=saver, thread_id="t", resume=True)
        assert lost_steps(saver, "t") == []  # a finished run leaves none behind
    assert again.status == COMPLETE
    assert [step.name for step in again.ledger] == ["describer", "writer"]
    assert [step.name for step in again.lost] == ["writer"]  # the call the first session lost
    assert spent([*again.ledger, *again.lost]).calls == 3  # every call made, once


def test_a_lost_call_counts_against_the_budget_of_the_run_that_goes_on(store, tmp_path: Path) -> None:
    # Two calls: the subject check and the writer's, which failed. Going on, none is left.
    with checkpoints(tmp_path / "checkpoints.db") as saver:
        run(QUESTION, plain(store, Model("Machine translation", RuntimeError("down")), Budget(max_calls=2)),
            saver=saver, thread_id="t")
        again = run(None, plain(store, Model(written(store)), Budget(max_calls=2)), saver=saver, thread_id="t",
                    resume=True)
    assert again.status == BUDGET_EXHAUSTED and spent([*again.ledger, *again.lost]).calls == 2


def test_a_call_lost_to_ctrl_c_is_counted_too(store, tmp_path: Path) -> None:
    with checkpoints(tmp_path / "checkpoints.db") as saver:
        with pytest.raises(KeyboardInterrupt):
            run(QUESTION, plain(store, Model("Machine translation", KeyboardInterrupt())), saver=saver,
                thread_id="t")
        assert [step.name for step in lost_steps(saver, "t")] == ["writer"]
        again = run(None, plain(store, Model(written(store))), saver=saver, thread_id="t", resume=True)
    assert again.status == COMPLETE and [step.name for step in again.lost] == ["writer"]


def test_a_run_that_stops_twice_keeps_both_sessions_lost_calls(store, tmp_path: Path) -> None:
    with checkpoints(tmp_path / "checkpoints.db") as saver:
        run(QUESTION, plain(store, Model("Machine translation", RuntimeError("down"))), saver=saver, thread_id="t")
        run(None, plain(store, Model(RuntimeError("down again"))), saver=saver, thread_id="t", resume=True)
        again = run(None, plain(store, Model(written(store))), saver=saver, thread_id="t", resume=True)
    assert [step.name for step in again.lost] == ["writer", "writer"]
    assert spent([*again.ledger, *again.lost]).calls == 4


def test_a_discarded_run_leaves_no_lost_calls_behind(store, tmp_path: Path) -> None:
    with checkpoints(tmp_path / "checkpoints.db") as saver:
        run(QUESTION, plain(store, Model("Machine translation", RuntimeError("down"))), saver=saver, thread_id="t")
        runner.discard(saver, "t")
        assert lost_steps(saver, "t") == []


def test_lost_calls_kept_twice_are_counted_once(tmp_path: Path) -> None:
    steps = [Step(key=(3, "writer", -1, 0), kind="model", name="writer", cost=Cost(calls=1, tokens_in=10)),
             Step(key=(5, "lead", -1, 0), kind="model", name="lead", cost=Cost(calls=1))]
    with checkpoints(tmp_path / "checkpoints.db") as saver:
        keep_lost(saver, "t", 1.5, steps)
        keep_lost(saver, "t", 1.5, steps)  # the same session's again: nothing new
        keep_lost(saver, "t", 2.5, steps[:1])  # another session's: a call of its own
        assert lost_steps(saver, "t") == [*steps, steps[0]]
        assert lost_steps(saver, "other") == []
        forget_lost(saver, "t")
        assert lost_steps(saver, "t") == []
