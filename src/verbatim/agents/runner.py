"""The one entry point to v2's graphs, and what a run leaves behind.

run asks a question, writes a report, or tries a topic's gaps, through the graph its
context names (Deps, ReportDeps, GapsDeps), and says how the run ended (Outcome, I2).
A run kept in a checkpoint file is found again by its kind, resumed with the settings
it was asked with, or discarded.
"""

from __future__ import annotations

from collections.abc import Generator, Mapping
from contextlib import nullcontext
from dataclasses import dataclass, replace
from datetime import datetime
import itertools
import time
from typing import Any

from langgraph.types import StateSnapshot

from verbatim.agents.ask_graph import MAX_LEAD_TURNS, RECURSION_LIMIT, SUPERSTEPS_PER_TURN, Deps, build_ask
from verbatim.agents.contract import ERROR, TERMINAL_STATES
from verbatim.agents.gaps_graph import GapsDeps, build_gaps
from verbatim.agents.report_graph import ReportDeps, build_report
from verbatim.agents.runtime import (
    SESSION,
    Deadline,
    Serialized,
    forget_lost,
    holding,
    keep_lost,
    less,
    lost_steps,
    refuse_used_thread,
    running,
    threads,
    time_used,
)
from verbatim.agents.state import SectionResult, Step, Tally, spent
from verbatim.answers import Answer
from verbatim.contracts import Cost


@dataclass(frozen=True)
class Outcome:
    """How a run ended (I2): its terminal state, what is shown, and why; for a
    report, what it shows of each section, in plan order. `error` is what failed
    a run that ended in `error`, for a front end to report as v1 reported a
    failure; it is never checkpointed. `lost` are the calls its earlier, stopped
    sessions made in nodes that never finished, which its ledger cannot hold:
    every call it made is in one or the other, once (I5)."""

    status: str
    answer: Answer | None
    returned: int | None
    reason: str
    tally: Tally | None
    ledger: tuple[Step, ...]
    state: dict[str, Any]
    error: Exception | None = None
    sections: tuple[SectionResult, ...] = ()
    lost: tuple[Step, ...] = ()

    @property
    def cost(self) -> Cost:
        """What the run spent over every session: its ledger and its lost calls."""
        return spent([*self.ledger, *self.lost])


def run(request: str | None, deps: Deps | ReportDeps | GapsDeps, *, saver: Any = None, thread_id: str = "ask",
        settings: Mapping[str, Any] | None = None, resume: bool = False) -> Outcome:
    """Ask a question through the answer graph, or, with ReportDeps, write a report
    on a topic through the report graph, or, with GapsDeps, propose a topic's gaps
    and try to refute them through the gaps graph; the one entry point.

    A run with a checkpointer takes a thread of its own, and keeps `settings`
    (plain values: how it was asked) with its state, since Deps are never saved:
    whoever resumes it rebuilds them from those (saved_settings). With `resume`,
    the unfinished run the thread holds goes on from its last checkpoint, with no
    question. Its time limit is what the budget's max_seconds leaves after the
    time it already used, unless the caller set a deadline. Once it ends in a
    terminal state its checkpoints are deleted, since each holds the whole state;
    a run stopped short keeps them. Any failure of the machinery ends it in
    `error`, keeping its checkpoints, with every step it took in its ledger, the
    failed node's included (I5). While it runs, this process holds it, and a run
    another process holds is refused (runtime.RunInProgress); each of its
    checkpoints names the session that wrote it, so its time is counted session
    by session. A report's sections run `workers` at a time; a gaps run tries its
    gaps one at a time, each a step of its own (gaps_graph)."""
    events = _runs(request, deps, saver=saver, thread_id=thread_id, settings=settings, resume=resume, streamed=False)
    while True:
        try:
            next(events)
        except StopIteration as ended:
            return ended.value


def stream(request: str | None, deps: Deps | ReportDeps | GapsDeps, *, saver: Any = None,
           thread_id: str = "ask", settings: Mapping[str, Any] | None = None,
           resume: bool = False) -> Generator[tuple[str, dict[str, Any]], None, Outcome]:
    """`run`, streamed to a front end that shows a run as it goes: the events the
    graph's nodes emit, from any depth, in the order emitted, then the Outcome
    `run` would return, as the generator's value. LangGraph runs even one node of
    a streamed run on a thread of its pool, so the corpus it reads gives each
    thread a connection of its own (ScopedCorpus.per_thread); and a streamed
    report takes one thread more than its workers, for the waiter streaming adds,
    which with one worker deadlocked."""
    return (yield from _runs(request, deps, saver=saver, thread_id=thread_id, settings=settings, resume=resume,
                             streamed=True))


def _runs(request: str | None, deps: Deps | ReportDeps | GapsDeps, *, saver: Any, thread_id: str,
          settings: Mapping[str, Any] | None, resume: bool,
          streamed: bool) -> Generator[tuple[str, dict[str, Any]], None, Outcome]:
    """A run, invoked or streamed: `run` and `stream` are this."""
    report, gapping = isinstance(deps, ReportDeps), isinstance(deps, GapsDeps)
    turns = deps.max_turns if isinstance(deps, Deps) else MAX_LEAD_TURNS
    config: dict[str, Any] = {"configurable": {"thread_id": thread_id},
                              "recursion_limit": max(RECURSION_LIMIT, SUPERSTEPS_PER_TURN * turns),
                              "metadata": {SESSION: time.time()}}
    if isinstance(deps, ReportDeps):
        config["max_concurrency"] = deps.workers + streamed
    elif isinstance(deps, GapsDeps):  # LangGraph counts every step: each gap's, the Prospector's, the end, the input
        config["recursion_limit"] = max(config["recursion_limit"], max(deps.limit, len(deps.claims)) + 3)
    with holding(saver, thread_id) if saver is not None else nullcontext():
        options: dict[str, Any] = {}
        used = 0.0
        inputs: dict[str, Any] = {"topic" if report or gapping else "question": request,
                                  "settings": dict(settings or {})}
        if isinstance(deps, GapsDeps):
            inputs["claims"] = list(deps.claims)
        if resume:
            if saver is None:
                raise ValueError("only a run with a checkpoint file can be resumed")
            if saver.get_tuple(config) is None:
                raise ValueError(f"thread {thread_id!r} holds no run to resume")
            used = time_used(saver, thread_id)
        elif saver is not None:
            refuse_used_thread(saver, config)
        if saver is not None:  # LangGraph 1.2.11 fails on `durability` without a checkpointer
            options["durability"] = "sync"
        if deps.deadline.at is None and deps.budget.max_seconds is not None:
            deps = replace(deps, deadline=Deadline.for_budget(deps.budget, used, clock=deps.deadline.clock))
        if isinstance(deps, ReportDeps) and deps.workers > 1:
            deps = replace(deps, embedder=Serialized(deps.embedder))
        # The calls earlier sessions lost (I5): counted against the budget, and kept with the run.
        lost = tuple(lost_steps(saver, thread_id)) if saver is not None and resume else ()
        if lost:
            gone = spent(lost)
            deps = replace(deps, budget=replace(deps.budget, max_calls=less(deps.budget.max_calls, gone.calls),
                                                max_tokens=less(deps.budget.max_tokens, gone.tokens)))
            if not isinstance(deps, Deps):  # a section or falsifier counts its own against its share
                deps = replace(deps, lost=lost)
        sink: list[Step] = []
        deps = replace(deps, sink=sink)
        graph = build_report(saver) if report else build_gaps(saver) if gapping else build_ask(saver)
        try:
            if streamed:
                state: dict[str, Any] = {}
                for namespace, mode, data in graph.stream(None if resume else inputs, config, context=deps,
                                                          stream_mode=["custom", "values"], subgraphs=True, **options):
                    if mode == "values":
                        if not namespace:  # the run's own state, not a section's or an agent's
                            state = data
                    elif isinstance(data, dict) and "event" in data:
                        yield data["event"], {key: value for key, value in data.items() if key != "event"}
            else:
                state = graph.invoke(None if resume else inputs, config, context=deps, **options)
        except BaseException as stopped:  # noqa: BLE001 - every failure ends in a terminal state
            # What the checkpoints hold, at every depth; any other call this session made was in a node
            # that never finished, and is kept for when the run goes on (Ctrl-C too, which then goes on).
            held = _steps_in(graph.get_state(config, subgraphs=True)) if saver is not None else []
            if saver is not None:
                keys = {step.key for step in held}
                keep_lost(saver, thread_id, config["metadata"][SESSION],
                          [step for step in sink if step.key not in keys])
            if not isinstance(stopped, Exception):
                raise
            steps = {step.key: step for step in (*held, *sink)}
            return Outcome(ERROR, None, None, f"{type(stopped).__name__}: {stopped}", None,
                           tuple(steps[key] for key in sorted(steps)), {}, stopped, lost=lost)
        if saver is not None and state.get("status") in TERMINAL_STATES:
            saver.delete_thread(thread_id)
            forget_lost(saver, thread_id)
    if report or gapping:
        return Outcome(state["status"], None, None, state.get("reason", ""), None, tuple(state.get("ledger", ())),
                       state, sections=tuple(state.get("shown", ())), lost=lost)
    return Outcome(state["status"], state.get("result"), state.get("returned"),
                   state.get("reason", ""), state.get("shown"), tuple(state.get("ledger", ())), state, lost=lost)


def _steps_in(snapshot: StateSnapshot) -> list[Step]:
    """Every ledger step a run's checkpoints hold, each once: the run's own, and,
    at every depth, those of a graph stopped inside a node (an agent, a report's
    section), which reach the run's ledger only when that node ends. Their keys
    are the run's (Deps.at), so a step held at two depths is one step."""
    steps = {step.key: step for step in snapshot.values.get("ledger", [])}
    for task in snapshot.tasks:
        if isinstance(task.state, StateSnapshot):
            steps.update((step.key, step) for step in _steps_in(task.state))
    return [steps[key] for key in sorted(steps)]


def team_line(outcome: Outcome) -> str:
    """Which agents made a run's calls, in order, a run of calls by one agent once,
    and how many more its stopped sessions made in nodes that never finished
    (Outcome.lost): what every front end shows as the team."""
    names = [step.name for step in outcome.ledger if step.kind == "model"]
    runs = [(name, len(list(group))) for name, group in itertools.groupby(names)]
    team = ", ".join(name if count == 1 else f"{name} ({count} calls)" for name, count in runs) or "no model call"
    lost = len(outcome.lost)
    return team + (f"; {lost} more call{'s' if lost != 1 else ''} made in a session that stopped" if lost else "")


def spent_line(cost: Cost) -> str:
    """What a run cost, from its ledger, as v1's clients' counters printed it."""
    return (f"{cost.calls} model call{'s' if cost.calls != 1 else ''}, {cost.tokens_in:,} tokens in, "
            f"{cost.tokens_out:,} out, {cost.seconds:.1f}s in the model")


REQUESTS = {"ask": "question", "report": "topic", "gaps": "topic"}  # what each kind of run is asked, by its key


def kind_of(saver: Any, thread_id: str) -> str | None:
    """Whether a thread holds an ask (a team run is one), a report or a gaps run,
    read from its latest checkpoint: a question, or a topic, with claims to falsify
    for gaps; None if it holds none of them, or nothing."""
    saved = saver.get_tuple({"configurable": {"thread_id": thread_id}})
    values = saved.checkpoint["channel_values"] if saved is not None else {}
    if "question" in values:
        return "ask"
    return ("gaps" if "claims" in values else "report") if "topic" in values else None


def _graph(kind: str, saver: Any) -> Any:
    return {"report": build_report, "gaps": build_gaps}.get(kind, build_ask)(saver)


def saved_settings(saver: Any, thread_id: str, kind: str = "ask") -> tuple[str, dict[str, Any]] | None:
    """What an unfinished run of this kind was asked, its question or topic, and
    its settings; None if the thread holds no such run."""
    if kind_of(saver, thread_id) != kind:
        return None
    values = _graph(kind, saver).get_state({"configurable": {"thread_id": thread_id}}).values
    return values[REQUESTS[kind]], dict(values.get("settings") or {})


def latest_thread(saver: Any, kind: str = "ask") -> str | None:
    """The run of this kind checkpointed last that no process is running now, or
    None: finished runs keep no checkpoint, so this is the latest stopped short."""
    return next((thread for thread in threads(saver) if kind_of(saver, thread) == kind
                 and not running(saver, thread)), None)


@dataclass(frozen=True)
class StoppedRun:
    """A run stopped short, as its latest checkpoint holds it."""

    thread: str
    saved: datetime  # when its latest checkpoint was written
    question: str  # or, for a report or a gaps run, its topic
    calls: int  # the model calls it has spent, those of an agent or section stopped inside its node included
    running: bool  # another process is running it now
    settings: dict[str, Any]


def stopped(saver: Any, kind: str = "ask") -> list[StoppedRun]:
    """Every run of this kind the checkpoint file holds, the latest saved first:
    runs stopped short, and runs another process is running now."""
    graph, found = _graph(kind, saver), []
    for thread in threads(saver):
        if kind_of(saver, thread) != kind:
            continue
        snapshot = graph.get_state({"configurable": {"thread_id": thread}}, subgraphs=True)
        values = snapshot.values
        found.append(StoppedRun(thread, datetime.fromisoformat(snapshot.created_at), values[REQUESTS[kind]],
                                spent([*_steps_in(snapshot), *lost_steps(saver, thread)]).calls,
                                running(saver, thread), dict(values.get("settings") or {})))
    return found


def discard(saver: Any, thread_id: str) -> None:
    """Delete a stopped run's checkpoints. One another process is running is
    refused (runtime.RunInProgress), and one the file does not hold."""
    if saver.get_tuple({"configurable": {"thread_id": thread_id}}) is None:
        raise ValueError(f"no stopped run {thread_id}")
    with holding(saver, thread_id):
        saver.delete_thread(thread_id)
        forget_lost(saver, thread_id)
