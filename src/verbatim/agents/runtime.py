"""What every v2 graph runs on: the checkpoint file, the run's limits, where a
call was made, and v1's events.

Calls and tokens are worked out from the ledger, not from the model clients'
counters: the ledger is checkpointed, so a resumed run, or one in another
process, sees what was already spent. Before a fan-out each branch gets an equal
share of what is left, less what is kept back for the steps after the join; what
a branch leaves unspent is there again at the join. Time is one deadline for the
whole run, which every branch checks before each call; a resumed run gets only
what its budget has left after the time it already used, counted session by
session so the time it sat stopped is not.

One thread holds one run: a new run takes a new thread id, and an unfinished one
is resumed with no input. One process runs a run at a time: it holds the run
while it runs it (`holding`).
"""

from __future__ import annotations

from collections.abc import Callable, Iterable, Iterator, Sequence
from contextlib import contextmanager
import dataclasses
from datetime import datetime
import json
import os
from pathlib import Path
import sqlite3
import threading
import time
import typing
from typing import Any
from urllib.parse import quote

try:
    import fcntl
except ImportError:  # Windows has no flock; there a run is not held
    fcntl = None  # type: ignore[assignment]

from langgraph.checkpoint.serde.jsonplus import JsonPlusSerializer
from langgraph.checkpoint.sqlite import SqliteSaver
from langgraph.config import get_config
from langgraph.types import Command

from verbatim.agents.state import RECORDS, Allowance, Step, spent
from verbatim.contracts import Budget, Cost

BUSY_TIMEOUT = 30  # seconds a writer waits for another process instead of failing
# Checkpoint metadata: when the session that wrote the checkpoint began. runner.run
# stamps it on every checkpoint of a run, nested graphs' too.
SESSION = "session_started"


@dataclasses.dataclass(frozen=True)
class Deadline:
    """One time limit for the whole run. None is no limit."""

    at: float | None = None
    clock: Callable[[], float] = time.time

    @classmethod
    def for_budget(cls, budget: Budget, used: float = 0.0,
                   clock: Callable[[], float] = time.time) -> Deadline:
        """The deadline of a run under `budget` that has already used `used`
        seconds: 0 for a new run, `time_used` for a resumed one."""
        if budget.max_seconds is None:
            return cls(None, clock)
        return cls(clock() + max(budget.max_seconds - used, 0.0), clock)

    def passed(self) -> bool:
        return self.at is not None and self.clock() >= self.at


def position(at: Sequence[int | str] = (), branch: int = -1) -> tuple[int | str, ...]:
    """Where the running node is in its run: the position handed down by the graph
    that runs it (`at`; empty at the top), then its own superstep, name and branch.

    LangGraph numbers supersteps the same whatever order branches finish in, and
    after a resume, so ledger keys made from this come out the same every run and
    sort in the order the run went.
    """
    metadata = get_config()["metadata"]
    return (*at, metadata["langgraph_step"], metadata["langgraph_node"], branch)


def shares(budget: Budget, ledger: Sequence[Step], branches: int, *,
           keep_calls: int = 0, keep_tokens: int = 0) -> tuple[Allowance, ...]:
    """Split what the budget has left after the ledger, less what is kept back for
    the steps after the join, into equal shares, the remainder going to the first
    branches; never below zero. No branches, no shares."""
    if branches < 1:
        return ()
    used = spent(ledger)

    def split(limit: int | None, taken: int) -> list[int | None]:
        if limit is None:
            return [None] * branches
        each, extra = divmod(max(limit - taken, 0), branches)
        return [each + (i < extra) for i in range(branches)]

    return tuple(Allowance(calls, tokens) for calls, tokens in zip(
        split(budget.max_calls, used.calls + keep_calls),
        split(budget.max_tokens, used.tokens + keep_tokens), strict=True))


def limit_reached(allowance: Allowance, steps: Sequence[Step], deadline: Deadline) -> str | None:
    """Why a branch must stop before its next call, or None to go on.

    Calls are checked before a call, since each is one. Tokens are checked once
    spent, since a call's size is known only after it, so a branch can go past
    its token share by one call.
    """
    if deadline.passed():
        return "the deadline passed"
    used = spent(steps)
    if allowance.calls is not None and used.calls + 1 > allowance.calls:
        return ("no model calls were left for it" if allowance.calls == 0
                else f"{used.calls} of {allowance.calls} calls spent")
    if allowance.tokens is not None and used.tokens >= allowance.tokens:
        return f"{used.tokens:,} of {allowance.tokens:,} tokens spent"
    return None


class Serialized:
    """One embedder for branches running at once, one call at a time, as v1's
    report shares its embedder between its worker threads."""

    def __init__(self, embedder: Any) -> None:
        self._embedder, self._lock = embedder, threading.Lock()

    @property
    def model(self) -> Any:
        with self._lock:
            return self._embedder.model

    def embed_query(self, text: str) -> list[float]:
        with self._lock:
            return self._embedder.embed_query(text)

    def embed_passages(self, texts: Any) -> list[list[float]]:
        with self._lock:
            return self._embedder.embed_passages(texts)


class OutOfBudget(Exception):
    """A model call the run's limits do not allow."""


def calls_left(budget: Budget, steps: Sequence[Step]) -> int | None:
    """The model calls `budget` has left after `steps`; None: no limit."""
    return None if budget.max_calls is None else max(budget.max_calls - spent(steps).calls, 0)


def out_of(budget: Budget, steps: Sequence[Step], stop: OutOfBudget) -> str:
    """Why the budget ended a run, in the run's terms; a step's own share
    would read "0 of 0 calls spent". The deadline says so in its own words."""
    used = spent(steps)
    if budget.max_calls is not None and used.calls >= budget.max_calls:
        return f"the run's {budget.max_calls} model calls are spent"
    if budget.max_tokens is not None and used.tokens >= budget.max_tokens:
        return f"the run's {budget.max_tokens:,} tokens are spent"
    return str(stop)


def least(*limits: int | None) -> int | None:
    """The tightest of these limits; None, no limit, if none is set."""
    given = [limit for limit in limits if limit is not None]
    return min(given) if given else None


def less(limit: int | None, used: int) -> int | None:
    """A limit less what was used already, never below zero; None stays no limit."""
    return None if limit is None else max(limit - used, 0)


def finish(status: str, update: dict[str, Any], reason: str = "") -> Command:
    """End a run in a terminal state (I2): to its finalize node, saying why."""
    return Command(goto="finalize", update={**update, "status": status, "reason": reason})


class Metered:
    """A model client that checks a branch's limits before every call, counting
    the calls `before` it, and records every call, failed ones too, as a ledger
    step after it (I5). `at` is where the calls are made (`position()`). Each
    step also goes to `sink`, the run's log, which keeps it if the node that made
    the call fails before its steps reach the state."""

    def __init__(self, client: Any, allowance: Allowance, deadline: Deadline, name: str,
                 at: Sequence[int | str], before: Sequence[Step] = (),
                 sink: list[Step] | None = None) -> None:
        self.client, self.allowance, self.deadline, self.name = client, allowance, deadline, name
        self.at, self.before, self.sink = tuple(at), list(before), sink
        self.steps: list[Step] = []

    def complete(self, system: str, user: str, schema: dict[str, Any]) -> Any:
        return self._call("complete", system, user, schema)

    def revise(self, system: str, user: str, schema: dict[str, Any]) -> Any:
        return self._call("revise", system, user, schema)

    def complete_text(self, system: str, user: str) -> str:
        return self._call("complete_text", system, user)

    def judge(self, system: str, user: str) -> str:
        return self._call("judge", system, user)

    def _call(self, method: str, *arguments: Any) -> Any:
        if why := limit_reached(self.allowance, [*self.before, *self.steps], self.deadline):
            raise OutOfBudget(why)
        before = self.client.usage.snapshot()
        try:
            return getattr(self.client, method)(*arguments)
        finally:
            used = self.client.usage.since(before)
            step = Step(key=(*self.at, len(self.steps)), kind="model", name=self.name,
                        cost=Cost(calls=max(used.calls, 1), tokens_in=used.prompt_tokens,
                                  tokens_out=used.output_tokens, seconds=used.seconds))
            self.steps.append(step)
            if self.sink is not None:
                self.sink.append(step)


def serializer(records: Iterable[type] = RECORDS) -> JsonPlusSerializer:
    """Rebuilds LangGraph's own types and the records named here; any other class
    in a checkpoint comes back as its fields, never as an object."""
    return JsonPlusSerializer(
        allowed_msgpack_modules=[(record.__module__, record.__name__) for record in records])


def require_checkpointable(*schemas: Any, records: Iterable[type] = RECORDS) -> None:
    """Refuse state a checkpoint would not give back as itself, when a graph is
    built rather than at the first resume: a dataclass outside `records` would come
    back as a dict of its fields, and a tuple outside a record as a list. `schemas`
    are state TypedDicts and the briefs Send carries."""
    allowed, seen, problems = set(records), set(), []

    def walk(hint: Any, where: str, in_record: bool) -> None:
        origin = typing.get_origin(hint)
        if origin is not None:
            if origin is tuple and not in_record:
                problems.append(f"{where} is a tuple, which comes back as a list")
            for arg in typing.get_args(hint):
                walk(arg, where, in_record)
        elif isinstance(hint, type) and hint not in seen:
            seen.add(hint)
            if dataclasses.is_dataclass(hint):
                if hint not in allowed:
                    problems.append(f"{hint.__name__} is not in RECORDS, so it comes back as a dict")
                for name, value in typing.get_type_hints(hint).items():
                    walk(value, f"{hint.__name__}.{name}", True)
            elif typing.is_typeddict(hint):
                for name, value in typing.get_type_hints(hint, include_extras=True).items():
                    walk(value, f"{hint.__name__}.{name}", in_record)

    for schema in schemas:
        walk(schema, getattr(schema, "__name__", repr(schema)), False)
    if problems:
        raise TypeError("a checkpoint would not give this state back as itself: "
                        + "; ".join(problems))


@contextmanager
def checkpoints(path: Path, records: Iterable[type] = RECORDS) -> Iterator[SqliteSaver]:
    """The checkpoint file every run, job and process shares, with its tables made:
    LangGraph's, and one for the calls of nodes that never finished (keep_lost).
    WAL lets readers work beside a writer, and a writer waits BUSY_TIMEOUT for
    another instead of failing with "database is locked"."""
    path.parent.mkdir(parents=True, exist_ok=True)
    connection = sqlite3.connect(path, check_same_thread=False, timeout=BUSY_TIMEOUT)
    try:
        _use_wal(connection)
        saver = SqliteSaver(connection, serde=serializer(records))
        saver.setup()
        with saver.lock, connection:
            connection.execute("CREATE TABLE IF NOT EXISTS lost_steps (thread_id TEXT NOT NULL, session REAL NOT NULL, "
                               "key TEXT NOT NULL, step TEXT NOT NULL, PRIMARY KEY (thread_id, session, key))")
        yield saver
    finally:
        connection.close()


def keep_lost(saver: Any, thread_id: str, session: float, steps: Iterable[Step]) -> None:
    """Keep the calls a run made in nodes that never finished, which reach no
    checkpoint, for when it goes on (I5), all at once: one session's steps, each
    once, so keeping them again counts nothing twice. `session` is when the
    session began (SESSION)."""
    rows = [(thread_id, session, json.dumps(list(step.key)), json.dumps(
        {"key": list(step.key), "kind": step.kind, "name": step.name, "cost": dataclasses.asdict(step.cost)}))
        for step in steps]
    with saver.lock, saver.conn:
        saver.conn.executemany("INSERT OR IGNORE INTO lost_steps VALUES (?, ?, ?, ?)", rows)


def lost_steps(saver: Any, thread_id: str) -> list[Step]:
    """The calls a run's stopped sessions made in nodes that never finished, the
    earliest session first, each session's in the order kept."""
    with saver.lock:
        rows = saver.conn.execute("SELECT step FROM lost_steps WHERE thread_id = ? ORDER BY session, rowid",
                                  (thread_id,)).fetchall()
    steps = [json.loads(row[0]) for row in rows]
    return [Step(key=tuple(step["key"]), kind=step["kind"], name=step["name"], cost=Cost(**step["cost"]))
            for step in steps]


def lost_at(lost: Sequence[Step], at: Sequence[int | str]) -> list[Step]:
    """The lost calls made where `at` names, by the start of their keys; none for no place."""
    return [step for step in lost if at and step.key[:len(at)] == tuple(at)]


def forget_lost(saver: Any, thread_id: str) -> None:
    """Drop a run's lost calls, as its checkpoints go: it finished, or was discarded."""
    with saver.lock, saver.conn:
        saver.conn.execute("DELETE FROM lost_steps WHERE thread_id = ?", (thread_id,))


def _use_wal(connection: sqlite3.Connection) -> None:
    """Switching a new file to WAL needs the only lock on it, and SQLite fails at
    once, without the busy timeout, while another process is switching it too."""
    give_up = time.monotonic() + BUSY_TIMEOUT
    while True:
        try:
            connection.execute("PRAGMA journal_mode=WAL")
            return
        except sqlite3.OperationalError as error:
            if "database is locked" not in str(error) or time.monotonic() >= give_up:
                raise
            time.sleep(0.01)


def refuse_used_thread(checkpointer: Any, config: dict[str, Any]) -> None:
    """A new run needs a new thread. One that already holds a run would carry its
    ledger, board and sections into the new run, and its spend into the new
    budget; an unfinished run is resumed instead, with no input."""
    if checkpointer is not None and checkpointer.get_tuple(config) is not None:
        raise ValueError(f"thread {config['configurable']['thread_id']!r} already holds a run: "
                         "start the new run under a new thread id, or resume this one")


def time_used(checkpointer: Any, thread_id: str) -> float:
    """Wall time a run has used over every session that ran it: from each
    session's start (SESSION) to its latest checkpoint, nested graphs' included,
    so the time a run sat stopped between sessions is not counted. Time after a
    session's latest checkpoint, up to a kill, is lost. Checkpoints with no
    session count from the first of them to the last."""
    sessions: dict[float | None, list[float]] = {}
    for saved in checkpointer.list({"configurable": {"thread_id": thread_id}}):
        at = datetime.fromisoformat(saved.checkpoint["ts"]).timestamp()
        sessions.setdefault((saved.metadata or {}).get(SESSION), []).append(at)
    return sum(max(stamps) - (min(stamps) if began is None else min(began, *stamps))
               for began, stamps in sessions.items())


class RunInProgress(RuntimeError):
    """A run another process is running now."""


_HELD: set[tuple[Path, int]] = set()  # the holds this process has, by hold file and thread


def _hold_file(saver: Any, thread_id: str) -> Path | None:
    """Where a run's hold lives: beside the checkpoint file the saver writes.
    None for a saver with no file, which no other process can reach."""
    connection = getattr(saver, "conn", None)
    if fcntl is None or not isinstance(connection, sqlite3.Connection):
        return None
    files = [row[2] for row in connection.execute("PRAGMA database_list") if row[1] == "main"]
    if not files or not files[0]:
        return None
    return Path(f"{files[0]}.runs") / f"{quote(thread_id, safe='')}.lock"


@contextmanager
def holding(saver: Any, thread_id: str) -> Iterator[None]:
    """Hold a run while this process runs it, so no other process runs it too:
    two processes resuming one run would each spend its budget and write its
    checkpoints. The system lets go of a hold when its process ends, however it
    ends, so a killed run is not left held. The thread that holds a run holds it
    still when it takes it again, as `ask` holds a run before it records and runs
    it; any other thread is refused, as another process is."""
    path = _hold_file(saver, thread_id)
    if path is None:
        yield
        return
    held = (path, threading.get_ident())
    if held in _HELD:
        yield
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    while True:
        handle = path.open("a")
        try:
            fcntl.flock(handle, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            handle.close()
            raise RunInProgress(f"run {thread_id} is still going in another process") from None
        try:
            if os.stat(path).st_ino == os.fstat(handle.fileno()).st_ino:
                break
        except FileNotFoundError:
            pass
        handle.close()  # a run that just ended removed this file: hold the one there now
    _HELD.add(held)
    try:
        yield
    finally:
        _HELD.discard(held)
        path.unlink(missing_ok=True)  # while still held, so no one holds a removed file
        handle.close()


def running(saver: Any, thread_id: str) -> bool:
    """Whether another process, or another thread, is running the run now."""
    try:
        with holding(saver, thread_id):
            return False
    except RunInProgress:
        return True


def threads(saver: Any) -> list[str]:
    """Every thread the checkpoint file holds a run for, the latest saved first:
    checkpoint ids sort in the order they were written."""
    rows = saver.conn.execute("SELECT thread_id FROM checkpoints WHERE checkpoint_ns = '' "
                              "GROUP BY thread_id ORDER BY max(checkpoint_id) DESC").fetchall()
    return [row[0] for row in rows]


def v1_events(graph: Any, inputs: Any, config: dict[str, Any],
              **options: Any) -> Iterator[tuple[str, dict[str, Any]]]:
    """A run as v1's events: what the nodes emit, from any depth, in the order
    emitted, then `done`. A run that fails, or stops short of a terminal status
    (waiting at an interrupt, or with nothing left to run), ends with `failed`
    first, so a half-written run never looks finished. Stream items without an
    event name are not v1 events and are skipped."""
    final: dict[str, Any] = {}
    try:
        for namespace, mode, data in graph.stream(
                inputs, config, stream_mode=["custom", "values"], subgraphs=True, **options):
            if mode == "values":
                if not namespace:
                    final = data
            elif isinstance(data, dict) and "event" in data:
                yield data["event"], {key: value for key, value in data.items() if key != "event"}
    # Broad on purpose, as in v1's web page: anything else would end with `done`.
    except Exception as error:  # noqa: BLE001
        yield "failed", {"message": f"{type(error).__name__}: {error}"}
    else:
        if "__interrupt__" in final:
            yield "failed", {"message": "the run stopped to wait for input"}
        elif not final.get("status"):
            yield "failed", {"message": "the run stopped without a terminal state"}
    yield "done", {}
