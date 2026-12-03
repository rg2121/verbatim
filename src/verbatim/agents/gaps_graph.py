"""The gaps graph, v2's `gaps`, in LangGraph.

    prospector -> falsifier, once for each gap, each try a step of its own -> finalize

As in a report, code makes v1's moves (the M5 decisions): the models make v1's two
choices, the gaps the Prospector names and the queries each Falsifier writes, and code
runs the searches, the writer's first draft and the verdict, legal on its evidence (I6).
The gaps are tried one at a time, as v1 tries them, and each try is a step: its finding
is checkpointed before the next gap is tried, so a run stopped in any way, a kill too,
loses at most the gap it was trying. (As branches of one step, every finding would wait
for the last: LangGraph saves a branch's writes on the pool that runs the branches,
which has one worker when they run one at a time.)
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass, field
from typing import Annotated, Any, TypedDict

from langgraph.graph import END, START, StateGraph
from langgraph.runtime import Runtime
from langgraph.types import Command

from verbatim.agents.contract import BUDGET_EXHAUSTED, COMPLETE, REFUTED, UNPROVEN, legal_verdicts, report_status
from verbatim.agents.runtime import (
    Deadline,
    Metered,
    OutOfBudget,
    finish,
    lost_at,
    out_of,
    position,
    require_checkpointable,
    shares,
)
from verbatim.agents.scoped import ScopedCorpus
from verbatim.agents.state import Allowance, GapFinding, Step, keyed_append, ledger_append
from verbatim.answers import Answer, FormatError, answer_from_matches
from verbatim.contracts import Budget
from verbatim.corpus import ChunkMatch
from verbatim.gaps import Gap, effort_of, falsifier_queries, judged, prospect

PROSPECTOR_PASSAGES = 12  # what v1's Prospector reads of the topic (gaps.propose_gaps)
FALSIFIER_PASSAGES = 6  # what each of a Falsifier's searches returns (gaps.falsify's per_query)


@dataclass
class GapsDeps:
    """A gaps run's context, never checkpointed: whoever resumes a run supplies
    it. `model` makes every call: the Prospector's and each Falsifier's queries,
    the planner's, and the writer's draft. Every agent reads through `scope`, so a
    paper it hides reaches none of them (I11). `claims`, when given, are falsified
    as they are, with no gap proposed (the evaluation's frozen claims); `limit`
    caps the gaps proposed, and `queries` each Falsifier's searches. `sink` is the
    run's log of ledger steps, which runner.run gives each run."""

    scope: ScopedCorpus
    embedder: Any
    model: Any
    claims: tuple[str, ...] = ()
    limit: int = 4  # gaps --limit
    queries: int = 4  # gaps --queries
    budget: Budget = field(default_factory=Budget)
    deadline: Deadline = field(default_factory=Deadline)
    lost: tuple[Step, ...] = ()  # calls its stopped sessions made in nodes that never finished (runner.run)
    sink: list[Step] | None = None


def gaps_deps(settings: Mapping[str, Any], scope: ScopedCorpus, embedder: Any, model: Any) -> GapsDeps:
    """A gaps run's context from how it was asked: gaps' flags as plain values.
    Its --hide is the scope's."""
    return GapsDeps(scope=scope, embedder=embedder, model=model, limit=settings["limit"],
                    queries=settings["queries"])


class GapBrief(TypedDict):
    """What the Prospector gives a Falsifier: plain values and a record."""

    index: int
    topic: str
    claim: str
    allowance: Allowance


class GapsState(TypedDict, total=False):
    topic: str
    claims: list[str]  # given: falsified as they are, with none proposed
    gaps: list[str]  # the claims falsified, in order
    rejected: list[str]  # proposed claims no single paper could disprove (gaps.checkable)
    briefs: list[GapBrief]  # each gap's try, in order; the next is the first with no finding
    ledger: Annotated[list[Step], ledger_append]
    findings: Annotated[list[GapFinding], keyed_append]  # by each gap's place in `gaps`
    status: str
    reason: str
    settings: dict[str, Any]


def prospector(state: GapsState, runtime: Runtime[GapsDeps]) -> Command:
    """The gaps to falsify: those given, or those v1's Prospector proposes from a
    search of the topic, less those no single paper could disprove (v1's own call
    and filter, gaps.prospect); then a Falsifier for each in turn, each with an
    equal share of what the budget has left."""
    deps = runtime.context
    ledger, steps = state.get("ledger", []), []
    claims = list(state.get("claims") or [])
    rejected: list[str] = []
    if not claims:
        meter = Metered(deps.model, shares(deps.budget, ledger, 1)[0], deps.deadline, "prospector", position(),
                        sink=deps.sink)
        with deps.scope.for_thread() as scope:
            matches = scope.search(deps.embedder, state["topic"], limit=PROSPECTOR_PASSAGES, max_per_paper=2)
        try:
            proposed, rejected = prospect(meter.complete_text, state["topic"], matches, limit=deps.limit)
        except OutOfBudget as stop:
            return finish(BUDGET_EXHAUSTED, {"ledger": meter.steps, "gaps": []},
                           out_of(deps.budget, [*ledger, *meter.steps], stop))
        claims, steps = [gap.claim for gap in proposed], meter.steps
    update = {"gaps": claims, "rejected": rejected, "ledger": steps}
    if not claims:
        return Command(goto="finalize", update=update)
    allowances = shares(deps.budget, [*ledger, *steps], len(claims))
    briefs = [GapBrief(index=index, topic=state["topic"], claim=claim, allowance=share)
              for index, (claim, share) in enumerate(zip(claims, allowances, strict=True))]
    return Command(goto="falsifier", update={**update, "briefs": briefs})


def falsifier(state: GapsState, runtime: Runtime[GapsDeps]) -> Command:
    """The next gap, as v1's Falsifier tries it (gaps.falsify): its queries, the
    searches code runs on them through the scope, and the writer's first draft on
    what they found, which refutes the gap only with a verified citation. The
    verdict is v1's, by code, and checked legal on its evidence (I6). A draft that
    cannot be read refutes nothing, where v1 lost the run; one the budget cannot
    pay for leaves the gap unproven, since nothing was tested. Then the next gap,
    or the end."""
    deps = runtime.context
    tried, briefs = len(state.get("findings", [])), state["briefs"]
    brief = briefs[tried]
    gap, at = Gap(topic=brief["topic"], claim=brief["claim"]), position(branch=brief["index"])
    steps: list[Step] = []
    searches: list[str] = []
    seen: dict[str, ChunkMatch] = {}
    answer: Answer | None = None
    stopped: OutOfBudget | None = None
    try:
        lost = lost_at(deps.lost, at)  # calls a stopped session made here, counted against its share
        asking = Metered(deps.model, brief["allowance"], deps.deadline, "falsifier", (*at, 0), before=lost,
                         sink=deps.sink)
        try:
            searches = falsifier_queries(asking.complete_text, gap, queries=deps.queries)
        finally:
            steps += asking.steps
        with deps.scope.for_thread() as scope:
            for query in searches:
                for match in scope.search(deps.embedder, query, limit=FALSIFIER_PASSAGES, max_per_paper=2):
                    seen.setdefault(match.chunk.chunk_id, match)
            if seen:
                writing = Metered(deps.model, brief["allowance"], deps.deadline, "writer", (*at, 1),
                                  before=[*lost, *steps], sink=deps.sink)
                try:
                    answer = answer_from_matches(
                        scope, writing, gap.as_question(), list(seen.values()),  # type: ignore[arg-type]
                        reflection=False)
                except FormatError:
                    answer = None
                finally:
                    steps += writing.steps
    except OutOfBudget as stop:
        stopped = stop
    effort = effort_of(searches, seen)
    found = judged(gap, effort, answer)
    verdict, reason = found.verdict, found.reason
    if stopped is not None:
        verdict, reason = UNPROVEN, f"its share of the budget ran out before a draft was written ({stopped})"
    if verdict not in legal_verdicts(refutation_verified=bool(answer and answer.citations),
                                     queries=len(effort.queries), papers=len(effort.papers)):
        raise ValueError(f"a {verdict} verdict is not legal on its evidence (I6)")
    finding = GapFinding(index=brief["index"], claim=gap.claim, verdict=verdict,
                         status=BUDGET_EXHAUSTED if stopped else COMPLETE, reason=reason, queries=effort.queries,
                         papers=effort.papers, passages=effort.passages,
                         citation=found.citation if verdict == REFUTED else None)
    return Command(goto="falsifier" if tried + 1 < len(briefs) else "finalize",
                   update={"ledger": steps, "findings": [finding]})


def finish_gaps(state: GapsState, runtime: Runtime[GapsDeps]) -> dict[str, Any]:
    """The run's terminal state (I2): complete only if every falsification is;
    otherwise its worst one's, and which gaps ended so."""
    found = state.get("findings", [])
    status = state.get("status") or (report_status(item.status for item in found) if found else COMPLETE)
    reason = state.get("reason") or "; ".join(f"gap {item.index + 1} ended {item.status}: {item.reason}"
                                              for item in found if item.status != COMPLETE)
    return {"status": status, "reason": reason}


def build_gaps(checkpointer: Any = None) -> Any:
    require_checkpointable(GapsState, GapBrief)
    graph = StateGraph(GapsState, context_schema=GapsDeps)
    graph.add_node("prospector", prospector, destinations=("falsifier", "finalize"))
    graph.add_node("falsifier", falsifier, destinations=("falsifier", "finalize"))
    graph.add_node("finalize", finish_gaps)
    graph.add_edge(START, "prospector")
    graph.add_edge("finalize", END)
    return graph.compile(checkpointer=checkpointer)
