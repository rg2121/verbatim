"""The run's state: frozen records, and the reducers that make parallel work exact.

Every list a branch adds to is merged by key, never by arrival, so the same
inputs and replies give the same state whatever order branches finish in (I9),
and a write applied twice changes nothing. The state keeps no counters: counts
come from the ledger, so a resumed or forked run cannot add them up twice.

A checkpoint gives back plain values (strings, numbers, None, lists, dicts) and
the records in RECORDS, and nothing else as itself: a tuple outside a record
comes back as a list, and any other dataclass as a dict of its fields.
`runtime.require_checkpointable` refuses state that holds either.
"""

from __future__ import annotations

from collections.abc import Iterable
from dataclasses import dataclass, field, fields
from typing import Any

from verbatim.answers import Answer, RejectedCitation
from verbatim.citations import Citation
from verbatim.contracts import Cost
from verbatim.quotations import QuotationProblem


def _tuples(value: Any) -> Any:
    if isinstance(value, (list, tuple)):
        return tuple(_tuples(item) for item in value)
    return value


class Record:
    """For frozen dataclasses kept in state. A checkpoint stores every tuple as a
    list, so lists are turned back into tuples here, and a record comes back from
    a checkpoint equal to what was saved, and hashable."""

    def __post_init__(self) -> None:
        for item in fields(self):  # type: ignore[arg-type]
            value = getattr(self, item.name)
            if isinstance(value, list):
                object.__setattr__(self, item.name, _tuples(value))


@dataclass(frozen=True)
class Step(Record):
    """One model or tool call, with what it cost (I5).

    `key` is where the call was made (`runtime.position`), then its number within
    that node: unique in a run, and the order the ledger is kept in, which is the
    order the run went.
    """

    key: tuple[int | str, ...]
    kind: str
    name: str
    cost: Cost = Cost()


@dataclass(frozen=True, order=True)
class Found(Record):
    """One way a passage was found: in which round, for which task, by whom."""

    round: int
    task: str
    query: str
    rank: int
    agent: str
    stance: str = "direct"


@dataclass(frozen=True)
class Evidence(Record):
    """A passage on the board, under its chunk id, with every way it was found."""

    chunk_id: str
    arxiv_id: str
    found: tuple[Found, ...] = ()

    @property
    def key(self) -> str:
        return self.chunk_id

    @property
    def direct(self) -> bool:
        return any(way.stance == "direct" for way in self.found)


@dataclass(frozen=True)
class SectionResult(Record):
    """What one round of a section returns: its terminal state and why, the
    attempt it returned as shown, with its counts (ask_graph.finalize), what its
    passages are about, and the passages that attempt was written from; with
    report --critic, what v1's critic found in it. Kept under (plan index,
    round), so a section sent back keeps every attempt, and which one a report
    shows is decided after the join (I10), never by which arrived last."""

    index: int
    heading: str
    status: str
    round: int = 0
    # Left out of the hash, which v1's lists cannot take; still compared.
    answer: Answer | None = field(default=None, hash=False)
    reason: str = ""
    subject: str | None = None
    closeness: float | None = None
    passages: tuple[str, ...] = ()
    tally: Tally | None = None
    uncovered: tuple[str, ...] = ()  # subjects of its heading no passage mentions
    conflicts: tuple[tuple[str, str], ...] = ()  # cited passages a model flagged as disagreeing

    @property
    def key(self) -> tuple[int, int]:
        return (self.index, self.round)


@dataclass(frozen=True)
class GapFinding(Record):
    """What a Falsifier found for one gap, kept under its place in the run: the
    verdict, legal on its evidence (I6, contract.legal_verdicts), why, what it
    searched and reached, the citation a refutation rests on, and how its
    falsification ended (a terminal state)."""

    index: int
    claim: str
    verdict: str
    status: str
    reason: str = ""
    queries: tuple[str, ...] = ()
    papers: tuple[str, ...] = ()
    passages: int = 0
    # Left out of the hash, which v1's lists cannot take; still compared.
    citation: Citation | None = field(default=None, hash=False)

    @property
    def key(self) -> int:
        return self.index


@dataclass(frozen=True)
class Consistency(Record):
    """Facts across a report's sections, as shown, by plan index
    (toolbox.report_consistency): each passage cited by more than one section,
    with the sections citing it; each section's verified citations and the papers
    they cite; and the sections not complete."""

    shared: tuple[tuple[str, tuple[int, ...]], ...] = ()
    verified: tuple[int, ...] = ()
    papers: tuple[int, ...] = ()
    incomplete: tuple[int, ...] = ()


@dataclass(frozen=True)
class Allowance(Record):
    """A branch's share of what the run has left. None is unbounded."""

    calls: int | None = None
    tokens: int | None = None


@dataclass(frozen=True)
class Tally(Record):
    """What the check found in one attempt: the counts I10 compares, and the
    passages the attempt has a verified citation for (contract.tally)."""

    verified: int = 0
    failed: int = 0
    unbacked: int = 0
    uncited: int = 0
    passages: tuple[str, ...] = ()


@dataclass(frozen=True)
class Attempt(Record):
    """One draft or revision, numbered in the order written; `revises` is the
    attempt it repairs, if any."""

    number: int
    tally: Tally
    revises: int | None = None


# -- the Lead's decisions; contract.lead_action_refused says when each is legal --


@dataclass(frozen=True)
class Next(Record):
    """Take these steps in order. `briefs` say what each researcher must find,
    and `claims` what each skeptic must test, in the order they are queued
    (contract.skeptic_claims); `passages` are a writer step's passages, the
    board's first when empty (ask_graph.writer_default)."""

    steps: tuple[str, ...]
    briefs: tuple[str, ...] = ()
    passages: tuple[str, ...] = ()
    claims: tuple[str, ...] = ()


@dataclass(frozen=True)
class Inspect(Record):
    """Read these passages' exact text before deciding."""

    ids: tuple[str, ...]


@dataclass(frozen=True)
class Final(Record):
    """Finish, returning this attempt."""

    attempt: int


@dataclass(frozen=True)
class Abstain(Record):
    """Finish without an answer: the corpus does not answer the question."""

    reason: str


# -- one attempt: what the Writer is given, what it wrote, and what the check found --


@dataclass(frozen=True)
class WriterBrief(Record):
    """Everything the Writer is given (I3): the task, its passages in order, write
    or repair, and for a repair the attempt it repairs and the checker's facts,
    rendered by code."""

    task: str
    passage_ids: tuple[str, ...]
    mode: str = "write"
    repair_facts: tuple[str, ...] = ()
    draft: int | None = None


@dataclass(frozen=True)
class Draft(Record):
    """One attempt as the Writer wrote it (`payload`) and as the check found it:
    the checked answer, v1's repair findings in v1's order, the markers its text
    uses with no CITE line (`dangling`, as v1 finds them), and its tally, which
    the Verifier's decisions lower to what is shown (attempts.as_decided)."""

    number: int
    brief: WriterBrief
    # Left out of the hash, which a dict and v1's lists cannot take; still compared.
    payload: dict[str, Any] = field(hash=False)
    answer: Answer = field(hash=False)
    tally: Tally = Tally()
    findings: tuple[str, ...] = ()
    revises: int | None = None
    dangling: tuple[str, ...] = ()

    @property
    def key(self) -> int:
        return self.number

    @property
    def attempt(self) -> Attempt:
        return Attempt(self.number, self.tally, self.revises)


@dataclass(frozen=True)
class CitationRecord(Record):
    """One CITE line of one attempt, by its place among them: what the check
    found and what the Verifier decided. How it is shown is never stored:
    contract.visible_status derives it from the two (I1)."""

    attempt: int
    line: int
    marker: int
    chunk_id: str
    quote: str
    check: str
    reason: str = ""
    decision: str | None = None

    @property
    def key(self) -> tuple[int, int]:
        return (self.attempt, self.line)


@dataclass(frozen=True)
class CitationDecision(Record):
    marker: int
    decision: str


@dataclass(frozen=True)
class ToolCall(Record):
    """An agent's call: one of its tools, with the arguments it gave, in order."""

    tool: str
    arguments: tuple[tuple[str, Any], ...] = ()


@dataclass(frozen=True)
class Done(Record):
    """An agent's last word: what it found, for the Lead."""

    note: str


@dataclass(frozen=True)
class Turn(Record):
    """One turn of a ReAct agent: the call it made and what code showed it back."""

    number: int
    call: ToolCall
    shown: str

    @property
    def key(self) -> int:
        return self.number


@dataclass(frozen=True)
class Note(Record):
    """What an agent says for the Lead, under its own name: one of the NOTES,
    never a fact. `at` is where it was written; `task` is a research step's
    brief or claim, so code can count what that step found."""

    at: tuple[int | str, ...]
    agent: str
    text: str
    task: str = ""

    @property
    def key(self) -> tuple[int | str, ...]:
        return self.at


@dataclass(frozen=True)
class Verification(Record):
    """The Verifier's decisions on one attempt: per citation, whether it goes
    back to the Writer, and what research it asks the Lead for, if any."""

    decisions: tuple[CitationDecision, ...] = ()
    repair: bool = False
    research: str = ""


# Every record a checkpoint may hold; the serializer rebuilds these and no others.
# v1's Answer and what it holds come with a checked draft.
RECORDS: tuple[type, ...] = (Step, Found, Evidence, SectionResult, GapFinding, Consistency, Allowance, Tally, Attempt,
                             Next, Inspect, Final, Abstain, WriterBrief, Draft, CitationRecord,
                             CitationDecision, Verification, Note, ToolCall, Done, Turn, Cost,
                             Answer, Citation,
                             RejectedCitation, QuotationProblem)


def keyed_append(left: list[Any] | None, right: list[Any] | None) -> list[Any]:
    """One record per key, in key order; a later write for a key replaces it."""
    merged = {item.key: item for item in left or ()}
    for item in right or ():
        merged[item.key] = item
    return [merged[key] for key in sorted(merged)]


def ledger_append(left: list[Step] | None, right: list[Step] | None) -> list[Step]:
    """keyed_append for the ledger, which refuses two different steps under one
    key: one of them would go uncounted (I5). Keys come from LangGraph's step
    numbers, so only a bug can make two; the refusal ends that run for good, since
    LangGraph saves a write before it merges it."""
    merged = {step.key: step for step in left or ()}
    for step in right or ():
        if merged.get(step.key, step) != step:
            raise ValueError(f"two different ledger steps under the key {step.key}")
        merged[step.key] = step
    return [merged[key] for key in sorted(merged)]


def merge_evidence(left: list[Evidence] | None, right: list[Evidence] | None) -> list[Evidence]:
    """The board: one entry per passage whoever found it, every way it was found
    kept once and sorted, entries in chunk-id order."""
    merged: dict[str, Evidence] = {}
    for evidence in (*(left or ()), *(right or ())):
        held = merged.get(evidence.chunk_id)
        found = set(evidence.found) | (set(held.found) if held else set())
        merged[evidence.chunk_id] = Evidence(
            evidence.chunk_id, held.arxiv_id if held else evidence.arxiv_id, tuple(sorted(found)))
    return [merged[key] for key in sorted(merged)]


def spent(steps: Iterable[Step]) -> Cost:
    """What the steps cost together: the only count a run keeps."""
    calls = tokens_in = tokens_out = 0
    seconds = 0.0
    for step in steps:
        calls += step.cost.calls
        tokens_in += step.cost.tokens_in
        tokens_out += step.cost.tokens_out
        seconds += step.cost.seconds
    return Cost(calls=calls, tokens_in=tokens_in, tokens_out=tokens_out, seconds=seconds)
