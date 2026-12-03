"""The answer graph, v2's `ask`, and the report graph, v2's `report`, in LangGraph.

    opening -> lead -> the steps the Lead queues (researcher, skeptic, writer, verifier) -> ... -> finalize

- opening (code): v1's plain-ask search, through the scope, and v1's subject
  check, which the Lead reads as a fact.
- lead (agent): queues steps, inspects passages, returns an attempt or abstains.
  It is consulted again when its queue ends or a step reports a problem. In a
  plain ask and a team run code takes v1's moves (Deps.v1_moves): it returns a
  draft in which v1's check finds nothing to repair without asking, sends a
  flagged fresh draft back once, and after that repair returns what v1 keeps of
  the draft, as written, and its repair. Code sends a plain ask to the writer
  before the Lead is asked (Deps.plain), and a team run once its research has run
  (Deps.research_once).
- researcher, skeptic (agents): search for what the Lead's BRIEF or CLAIM asks,
  adding what they find to the board.
- writer (agent): drafts with v1's prompt, or repairs. By default it is given the
  opening search's passages, then what research found (writer_default). Code
  checks every draft, and the verifier follows a draft the check flags, where
  v1 would have repaired, while attempts are left.
- verifier (agent): decides the check's findings, and may send the draft back.
  Its decisions lower the attempt's counts to what is shown.
- finalize (code): the terminal state, and what is shown: the attempt the Lead
  returned, or by I10's rank when the run ended incomplete, decisions applied.

Every model call goes through Metered, which checks the run's limits before it,
the second call of a retry included, and records it in the ledger after (I5);
each of the Lead's decisions is a ledger step too, costing nothing, so its turns
are counted whoever decides them.

    editor -> section_team, one for each section, at once -> review -> (section_team ->) finalize

- editor (code): v1's report plan, v1's own call (report.plan_sections).
- section_team: a plain ask of the section's heading through the answer graph,
  taking v1's moves, on its share of the report's budget.
- review (code): a section that ended incomplete goes back once, on ask --deep's
  budget, as v1's report retries a section that failed.
- finalize (code): which round of each section is shown (I10), every citation
  shown checked again, the facts across sections (toolbox.report_consistency),
  and the report's terminal state, its worst section's (contract.report_status).
"""

from __future__ import annotations

from collections import Counter
from collections.abc import Callable, Collection, Mapping, Sequence
from contextlib import nullcontext
from dataclasses import dataclass, field, replace
from datetime import UTC, datetime
import time
from typing import Annotated, Any, TypedDict

from langgraph.config import get_stream_writer
from langgraph.graph import END, START, StateGraph
from langgraph.runtime import Runtime
from langgraph.types import Command, Send, StateSnapshot

from verbatim import tools
from verbatim.agents import toolbox
from verbatim.agents.attempts import (
    REPAIR_MODE,
    WRITE_MODE,
    as_decided,
    assemble,
    check,
    decide,
    needs_verifier,
    repair_facts,
    undecided,
    v1_keeps,
    verify,
    write,
)
from verbatim.agents.contract import (
    ABSTAINED,
    BUDGET_EXHAUSTED,
    COMPLETE,
    ERROR,
    PROTOCOL_FAILURE,
    LEAD_STEPS,
    MAX_INSPECT,
    MAX_QUEUE,
    RESEARCH_CALLS,
    RESEARCH_MIN,
    REFUTED,
    RESEARCH_STEPS,
    TERMINAL_STATES,
    UNPROVEN,
    code_returns,
    first_by_rank,
    kept_after_repair,
    legal_verdicts,
    lead_action_refused,
    marking,
    report_status,
    researches_first,
    skeptic_claims,
    tally,
    writes_next,
)
from verbatim.agents.lead import AgentPolicy, LeadFacts, LeadPolicy, lead_view
from verbatim.agents.react import PROTOCOL, AgentSpec, build_agent
from verbatim.agents.roster import RESEARCHER, SKEPTIC
from verbatim.agents.runtime import (
    SESSION,
    Deadline,
    Metered,
    OutOfBudget,
    Serialized,
    forget_lost,
    holding,
    keep_lost,
    lost_steps,
    position,
    refuse_used_thread,
    require_checkpointable,
    running,
    shares,
    threads,
    time_used,
)
from verbatim.agents.scoped import ScopedCorpus
from verbatim.agents.state import (
    Abstain,
    Allowance,
    Attempt,
    CitationRecord,
    Consistency,
    GapFinding,
    Draft,
    Evidence,
    Final,
    Found,
    Inspect,
    Next,
    Note,
    SectionResult,
    Step,
    Tally,
    WriterBrief,
    keyed_append,
    ledger_append,
    merge_evidence,
    spent,
)
from verbatim.answers import (
    Answer,
    FormatError,
    answer_from_matches,
    answer_from_payload,
    subject_check,
    verify_quote,
)
from verbatim.contracts import Budget, Cost, Gathered
from verbatim.corpus import ChunkMatch, CorpusStore
from verbatim.critique import critique
from verbatim.evidence import describe_evidence
from verbatim.gaps import Gap, effort_of, falsifier_queries, judged, prospect
from verbatim.reflection import passage_texts
from verbatim.report import Report, ReportSection, plan_sections
from verbatim.retrieval import default_search_options, question_shape

STEPS = LEAD_STEPS  # researcher, skeptic, writer, verifier
MAX_LEAD_TURNS = 12  # a step cap: past it the run ends budget_exhausted (team --max-steps sets its own)
RECURSION_LIMIT = 200  # LangGraph's own, set past anything MAX_LEAD_TURNS allows
SUPERSTEPS_PER_TURN = 10  # a Lead turn, its queue, and a step's retries: what one turn can take
WRITER_PASSAGES = 12  # v1's team writes its answer from at most 12 passages (team.write_final)
BOARD_OTHERS = 12  # passages the Lead reads beyond the writer's and those cited: about 120 tokens each
RESEARCH_KEEPS = 3  # calls research leaves for an answer after it: a Lead turn, the Writer, a Lead turn
SEND_BACK_CALLS = 2  # what a send-back needs after the Verifier: the repair and the Lead's turn (_send_back_calls)
DECISION = "decision"  # the kind of ledger step a Lead's decision is
KNOWN_PAPERS = 10  # papers named in what a researcher is told is on the board


@dataclass
class Deps:
    """A run's context, never checkpointed: whoever resumes a run supplies it.
    `model` serves every role (RoleCompletion): complete and revise write,
    judge describes, for_role names the other roles' clients. `search` is the
    opening search's options, as v1's CLI sets them, and `retrieval` how every
    agent's search ranks (default_search_options when None). `steps` are the
    agents the Lead may queue, and `instructions` what the asker asked of it.
    `sink` is the run's log of ledger steps, which graphs.run gives each run."""

    scope: ScopedCorpus
    embedder: Any
    model: Any
    search: dict[str, Any] = field(default_factory=dict)
    subject_check: bool = True
    budget: Budget = field(default_factory=Budget)
    deadline: Deadline = field(default_factory=Deadline)
    policy: LeadPolicy = field(default_factory=AgentPolicy)
    retrieval: dict[str, Any] | None = None
    steps: tuple[str, ...] = LEAD_STEPS
    instructions: tuple[str, ...] = ()
    sink: list[Step] | None = None
    max_turns: int = MAX_LEAD_TURNS  # the Lead's turns: a step cap (team --max-steps)
    needs: int | None = None  # passages a part wants, for each research brief (team --needs)
    # A plain ask (not --plan, --tools or --deep), after the M3b trial and the fourth dev
    # pilot: code sends it to the writer before the Lead is asked, as v1's ask writes from
    # its opening search (contract.writes_next).
    plain: bool = False
    # v1's fixed moves, in a plain ask and a team run, after the M3c and M4a pilots and
    # the second dev pilot: code returns a draft in which v1's check finds nothing to
    # repair (contract.code_returns), and nothing queued runs after it; a fresh draft it
    # flags goes back for one repair, whatever the Verifier says of the draft as a
    # whole: it repairs or drops each failed citation, keeping none, and if its replies
    # cannot be used the repair is sent v1's findings; and once the repair is written,
    # or could not be read, code returns what v1 keeps of the draft, as written, and its
    # repair (_after_repair).
    v1_moves: bool = False
    # A team run, after the M4a pilot and the second dev pilot: it researches before it
    # may abstain, and once research has run code sends it to the writer
    # (contract.researches_first, writes_next).
    research_once: bool = False
    # Where the run that holds this one ran (a report's section): every key its steps take starts
    # there, so they match where the holding run keeps them, and no two of its runs share one.
    at: tuple[int | str, ...] = ()


# How v1's ask flags map to a run (plan: "How v1 flags map to v2"). The budgets
# are the M3 pilot's to check: calls and latency within 3x v1's, and budget_exhausted
# in at most 5% of runs.
ASK_BUDGET = Budget(max_calls=12, max_attempts=3)  # the team on a small budget
DEEP_BUDGET = Budget(max_calls=30, max_attempts=6)  # ask --deep
PLAN_INSTRUCTION = ("Split the question into its parts, and research each part (a researcher "
                    "step with a BRIEF of its own) before the writer writes.")  # ask --plan
TOOLS_INSTRUCTION = ("The catalogue may answer this better than passages: a researcher can list "
                     "recent papers (list_papers) or look a named paper up (get_paper).")  # ask --tools
ONE_PAPER_INSTRUCTION = ("Answer from paper {arxiv_id} alone: every passage on the board is from it, "
                         "and there is no research step.")  # ask --arxiv-id
# `verbatim team` (M4): v1's team planned at most --tasks tasks, searched each and
# searched against it, and wanted --needs passages a task; --max-steps capped its board's
# steps, as it caps the Lead's turns here. It researches first, on ask --deep's budget.
TEAM_BUDGET = DEEP_BUDGET
TEAM_INSTRUCTION = ("Split the question into the parts that must be established before it can be answered, "
                    "at most {tasks}. Queue a researcher for each part, each with a BRIEF line of its own, and "
                    "a skeptic with a CLAIM line for the part that most needs testing (a NEXT line holds at "
                    f"most {MAX_QUEUE} steps). A part is established once research has found at least {{needs}} "
                    "passages for it. Then the writer answers the whole question.")


def ask_deps(settings: Mapping[str, Any], scope: ScopedCorpus, embedder: Any, model: Any) -> Deps:
    """A run's context from how it was asked: ask's flags as plain values (the
    CLI's settings, which a stopped run keeps, so a resumed run is rebuilt the
    same). The retrieval flags rank every search, the opening and the agents';
    a run kept to one paper does no research, which would leave it."""
    ranking = {**default_search_options(), "use_graph": settings["use_graph"],
               "use_compare": settings["use_compare"]}
    if settings["no_rerank"]:
        ranking["reranker"] = None
    one_paper = settings.get("arxiv_id")
    team = settings.get("team")  # a team run's --tasks, --needs and --max-steps
    plain = not (settings["plan"] or settings["tools"] or settings["deep"] or team)
    instructions = [*([PLAN_INSTRUCTION] if settings["plan"] else []),
                    *([TOOLS_INSTRUCTION] if settings["tools"] else []),
                    *([ONE_PAPER_INSTRUCTION.format(arxiv_id=one_paper)] if one_paper else []),
                    *([TEAM_INSTRUCTION.format(tasks=team["tasks"], needs=team["needs"])] if team else [])]
    return Deps(scope=scope, embedder=embedder, model=model,
                search={"limit": settings["passages"], "arxiv_id": one_paper,
                        "max_per_paper": settings["max_per_paper"],
                        "include_references": settings["include_references"], **ranking},
                retrieval={**ranking, "include_references": settings["include_references"]},
                subject_check=not settings["no_subject_check"],
                budget=TEAM_BUDGET if team else DEEP_BUDGET if settings["deep"] else ASK_BUDGET,
                steps=("writer", "verifier") if one_paper else LEAD_STEPS,
                instructions=tuple(instructions),
                max_turns=team["max_steps"] if team else MAX_LEAD_TURNS,
                needs=team["needs"] if team else None,
                plain=plain, v1_moves=plain or bool(team), research_once=bool(team))


class AskState(TypedDict, total=False):
    question: str
    opening: list[str]  # the opening search's passages, in rank order: the Writer's default
    board: Annotated[list[Evidence], merge_evidence]
    subject: str
    closeness: float
    drafts: Annotated[list[Draft], keyed_append]
    citations: Annotated[list[CitationRecord], keyed_append]
    ledger: Annotated[list[Step], ledger_append]
    notes: Annotated[list[Note], keyed_append]
    queue: list[str]  # the steps the Lead queued and not yet taken
    briefs: list[str]  # what each researcher still queued must find, in order
    claims: list[str]  # what each skeptic still queued must test, in order
    passages: list[str]  # the Lead's PASSAGES for the next writer step
    repair: WriterBrief | None  # a repair the Verifier asked for, for the next writer step
    inspected: list[str]  # the passages the Lead's last INSPECT read
    read: list[str]  # every passage the Lead has inspected: an INSPECT reads those not read before first
    status: str
    reason: str
    returned: int | None
    result: Answer | None
    shown: Tally | None
    settings: dict[str, Any]  # how the run was asked, plain values, so it can be resumed


def _meter(deps: Deps, client: Any, ledger: Sequence[Step], name: str) -> Metered:
    """A metered client for one sequential step: it may spend what the run has left."""
    return Metered(client, shares(deps.budget, ledger, 1)[0], deps.deadline, name, (*deps.at, *position()),
                   sink=deps.sink)


def _log(deps: Deps | ReportDeps, *steps: Step) -> None:
    if deps.sink is not None:
        deps.sink.extend(steps)


def passages_for(scope: ScopedCorpus, ids: Sequence[str]) -> list[ChunkMatch]:
    """The passages a brief names, in its order, read through the scope."""
    found = {chunk.chunk_id: chunk for chunk in scope.chunks_by_id(list(ids))}
    missing = [chunk_id for chunk_id in ids if chunk_id not in found]
    if missing:
        raise ValueError(f"passage {missing[0]} cannot be read")
    return [ChunkMatch(chunk=found[chunk_id], score=0.0, snippet="") for chunk_id in ids]


def board_order(board: Sequence[Evidence]) -> list[str]:
    """The board's passages in the order found: the opening search's in rank
    order, then each research step's, best first, ties by id."""
    def found(evidence: Evidence) -> tuple[int, int, str]:
        first = min(((way.round, way.rank) for way in evidence.found), default=(0, 0))
        return (*first, evidence.chunk_id)

    return [evidence.chunk_id for evidence in sorted(board, key=found)]


def writer_default(opening: Sequence[str], board: Sequence[Evidence]) -> tuple[str, ...]:
    """The writer's passages when the Lead names none: v1's, the opening search's
    in rank order, then what research found, in the order found, up to
    WRITER_PASSAGES in all. With no research it is v1's input exactly."""
    held = set(opening)
    found = [chunk_id for chunk_id in board_order(board) if chunk_id not in held]
    return (*opening, *found[:max(WRITER_PASSAGES - len(opening), 0)])


def research_found(notes: Sequence[Note], board: Sequence[Evidence]) -> list[tuple[str, str, int]]:
    """Each research step's brief, in the order the steps ran, with how many
    passages on the board that step found; a brief researched again is counted
    once, with whatever either found."""
    found: dict[tuple[str, str], int] = {}
    for note in notes:
        if note.task:  # only a research step's note names a task
            step = (note.agent, note.task)
            found[step] = sum(any((way.agent, way.task) == step for way in evidence.found) for evidence in board)
    return [(agent, task, count) for (agent, task), count in found.items()]


def board_shown(board: Sequence[Evidence], default: Sequence[str], cited: Collection[str]) -> list[str]:
    """The passages the Lead reads, in the order found: the writer's default
    passages (which come first), every passage an attempt cites, and BOARD_OTHERS
    more, taking each search's best in turn: every search's first find not yet
    shown, then every second. A board of research finds would otherwise run past
    the model's context."""
    chosen = {*default, *cited}
    rest = sorted((evidence for evidence in board if evidence.chunk_id not in chosen),
                  key=lambda evidence: (min((way.rank for way in evidence.found), default=0),
                                        min((way.round for way in evidence.found), default=0),
                                        evidence.chunk_id))
    chosen.update(evidence.chunk_id for evidence in rest[:BOARD_OTHERS])
    return [chunk_id for chunk_id in board_order(board) if chunk_id in chosen]


def _finish(status: str, update: dict[str, Any], reason: str = "") -> Command:
    return Command(goto="finalize", update={**update, "status": status, "reason": reason})


def _settled(deps: Deps, drafts: Sequence[Draft]) -> tuple[int, str] | None:
    """What code returns without asking the Lead, and why, in a run that takes
    v1's moves (Deps.v1_moves): a draft in which v1's check finds nothing to
    repair. None while the next step is another's."""
    if deps.v1_moves and (number := code_returns(drafts)) is not None:
        return number, f"attempt {number} may be returned, and the check found nothing in it that v1 would repair"
    return None


def _after_repair(deps: Deps, state: AskState, update: dict[str, Any], draft: Draft,
                  repair: Draft | None, matches: Sequence[ChunkMatch]) -> Command:
    """v1's last move (Deps.v1_moves): after the one repair, readable (`repair`) or
    not, code returns what v1 keeps of `draft`, as written, and its repair, when
    I10 allows it. A draft kept is shown as v1 shows it, without the Verifier's
    decisions, which were for the repair."""
    written = undecided(draft, matches)
    kept = v1_keeps(written, repair, matches).number
    attempts = [written.attempt if other.number == draft.number else other.attempt
                for other in state.get("drafts", [])] + ([repair.attempt] if repair else [])
    number = kept_after_repair(attempts, kept)
    if number != kept:
        reason = (f"v1 would keep attempt {kept}, but attempt {number} is at least as good on every count "
                  "and better on one (I10)")
    elif repair is None:
        reason = f"the repair could not be read, so attempt {number} stands as written, as v1's draft does"
    elif number == repair.number:
        reason = (f"after the one repair, v1 keeps attempt {number}: it has fewer problems than attempt "
                  f"{draft.number}, keeps its verified passages and adds no unbacked sentence")
    else:
        reason = (f"after the one repair, v1 keeps attempt {number} as written: attempt {repair.number} does not "
                  "have fewer problems while keeping its verified passages and adding no unbacked sentence")
    if number == draft.number:
        records = [replace(record, decision=None) for record in state.get("citations", [])
                   if record.attempt == draft.number]
        update = {**update, "drafts": [*update.get("drafts", []), written],
                  "citations": [*update.get("citations", []), *records]}
    return _finish(COMPLETE, {**update, "returned": number}, reason)


def _send_back_calls(deps: Deps) -> int:
    """The calls a send-back needs after the Verifier: the repair, and the Lead's
    turn after it, which a run that takes v1's moves skips, code returning at once."""
    return 1 if deps.v1_moves else SEND_BACK_CALLS


def _next(queue: Sequence[str]) -> str:
    return queue[0] if queue else "lead"


def _attempts_left(deps: Deps, drafts: Sequence[Draft]) -> int | None:
    limit = deps.budget.max_attempts
    return None if limit is None else max(limit - len(drafts), 0)


def _calls_left(deps: Deps, steps: Sequence[Step]) -> int | None:
    """The model calls the run's budget has left after `steps`; None: no limit."""
    limit = deps.budget.max_calls
    return None if limit is None else max(limit - spent(steps).calls, 0)


def _research_calls(deps: Deps, steps: Sequence[Step], after: int = 0) -> int | None:
    """What research could spend once `after` more calls are made: what is left
    less RESEARCH_KEEPS."""
    calls = _calls_left(deps, steps)
    return None if calls is None else max(calls - after - RESEARCH_KEEPS, 0)


def _out_of(deps: Deps | ReportDeps, steps: Sequence[Step], stop: OutOfBudget) -> str:
    """Why the budget ended the run, in the run's terms; a step's own share
    would read "0 of 0 calls spent". The deadline says so in its own words."""
    used, budget = spent(steps), deps.budget
    if budget.max_calls is not None and used.calls >= budget.max_calls:
        return f"the run's {budget.max_calls} model calls are spent"
    if budget.max_tokens is not None and used.tokens >= budget.max_tokens:
        return f"the run's {budget.max_tokens:,} tokens are spent"
    return str(stop)


# -- nodes ------------------------------------------------------------------------------


def opening(state: AskState, runtime: Runtime[Deps]) -> Command:
    deps = runtime.context
    question = state["question"]
    matches = deps.scope.search(deps.embedder, question, **deps.search)
    update: dict[str, Any] = {
        "opening": [match.chunk.chunk_id for match in matches],
        "board": [Evidence(match.chunk.chunk_id, match.chunk.arxiv_id, (Found(
            round=0, task="question", query=question, rank=rank, agent="opening"),))
            for rank, match in enumerate(matches, start=1)],
        "queue": [], "passages": [], "inspected": [], "read": [], "repair": None}
    get_stream_writer()({"event": "searched", "passages": len(matches)})
    if matches and deps.subject_check:  # as v1, which checks no subject with no passages
        meter = _meter(deps, deps.model, state.get("ledger", []), "describer")
        try:
            subject, closeness = subject_check(meter, deps.embedder, question, matches)
        except OutOfBudget as stop:
            return _finish(BUDGET_EXHAUSTED, {**update, "ledger": meter.steps},
                           _out_of(deps, [*state.get("ledger", []), *meter.steps], stop))
        update["ledger"] = meter.steps
        if subject:
            update.update(subject=subject, closeness=closeness)
    return Command(goto="lead", update=update)


def lead(state: AskState, runtime: Runtime[Deps]) -> Command:
    deps = runtime.context
    drafts = state.get("drafts", [])
    attempts = [draft.attempt for draft in drafts]
    if (settled := _settled(deps, drafts)) is not None:
        return _finish(COMPLETE, {"returned": settled[0]}, settled[1])
    board, notes = state.get("board", []), state.get("notes", [])
    researched = any(note.agent in RESEARCH_STEPS for note in notes)
    tried = bool(drafts) or any(note.agent == "writer" for note in notes)  # an unreadable answer was tried
    if writes_next(plain=deps.plain, research_once=deps.research_once, researched=researched, tried=tried,
                   board=bool(board)):
        return Command(goto="writer", update={"queue": ["writer"], "passages": []})  # as v1 writes
    ledger = state.get("ledger", [])
    turns = sum(step.kind == DECISION for step in ledger)
    if turns >= deps.max_turns:
        return _finish(BUDGET_EXHAUSTED, {}, f"the Lead took its {deps.max_turns} turns")
    left = _attempts_left(deps, drafts)
    default = writer_default(state.get("opening", []), board)
    citations = state.get("citations", [])
    listed = board_shown(board, default, {record.chunk_id for record in citations})
    research = _research_calls(deps, ledger, after=1) if set(deps.steps) & set(RESEARCH_STEPS) else None
    # Research the budget cannot run is not on offer; the contract says why, if asked for.
    affordable = research is None or research >= RESEARCH_MIN
    offered = tuple(step for step in deps.steps if step not in RESEARCH_STEPS or affordable)
    research_first = researches_first(research_once=deps.research_once, researched=researched,
                                      research=affordable and bool(set(deps.steps) & set(RESEARCH_STEPS)))
    meter = _meter(deps, deps.model.for_role("lead"), ledger, "lead")
    view = lead_view(
        state["question"], subject=state.get("subject"), closeness=state.get("closeness"),
        board=_board_rows(deps.scope, board, listed), drafts=drafts, records=citations,
        inspected=toolbox.inspect(deps.scope, state.get("inspected", [])),
        notes=notes, steps=offered, limits=_limits(meter, deps.deadline, left, research),
        writer_default=len(default), hidden=len(board) - len(listed),
        answers={draft.number: _shown(deps.scope, draft, citations).text for draft in drafts},
        instructions=deps.instructions, shape=question_shape(state["question"]),
        last_call=_calls_left(deps, ledger) == 1 and bool(drafts),
        research=research_found(notes, board), needs=deps.needs, research_first=research_first)
    ids = {evidence.chunk_id for evidence in board}
    facts = LeadFacts(question=state["question"], board=tuple(board_order(board)), writer_default=default,
                      attempts=tuple(attempts), subject=state.get("subject"), closeness=state.get("closeness"))
    try:
        action = deps.policy.decide(view, facts, lambda action: lead_action_refused(
            action, board=ids, attempts=attempts, steps=deps.steps, attempts_left=left,
            research_calls=_research_calls(deps, [*ledger, *meter.steps]), research_first=research_first),
            meter.complete_text)
    except OutOfBudget as stop:
        return _finish(BUDGET_EXHAUSTED, {"ledger": meter.steps}, _out_of(deps, [*ledger, *meter.steps], stop))
    decided = Step(key=(*meter.at, len(meter.steps)), kind=DECISION, name="lead")
    _log(deps, decided)
    update: dict[str, Any] = {"ledger": [*meter.steps, decided]}
    get_stream_writer()({"event": "decided", "action": type(action).__name__ if action else None})
    if action is None:
        return _finish(PROTOCOL_FAILURE, update, "the Lead's replies could not be used, twice")
    if isinstance(action, Next):
        return Command(goto=action.steps[0], update={
            **update, "queue": list(action.steps), "briefs": list(action.briefs),
            "claims": list(skeptic_claims(action)), "passages": list(action.passages)})
    if isinstance(action, Inspect):  # at most MAX_INSPECT, those not read before first
        read = state.get("read", [])
        fresh = [chunk_id for chunk_id in action.ids if chunk_id not in read]
        chosen = (fresh or list(action.ids))[:MAX_INSPECT]
        read = [*read, *(chunk_id for chunk_id in chosen if chunk_id not in read)]
        return Command(goto="lead", update={**update, "inspected": chosen, "read": read})
    if isinstance(action, Final):
        return _finish(COMPLETE, {**update, "returned": action.attempt})
    assert isinstance(action, Abstain)
    return _finish(ABSTAINED, update, action.reason)


def writer(state: AskState, runtime: Runtime[Deps]) -> Command:
    deps = runtime.context
    queue = list(state.get("queue", []))[1:]
    drafts = state.get("drafts", [])
    limit = deps.budget.max_attempts
    if limit is not None and len(drafts) >= limit:
        return _finish(BUDGET_EXHAUSTED, {}, f"{len(drafts)} attempts reached the limit")
    brief = state.get("repair") or WriterBrief(
        task=state["question"], passage_ids=tuple(
            state.get("passages") or writer_default(state.get("opening", []), state.get("board", []))))
    if not brief.passage_ids:  # v1 makes no model call with no passages to answer from
        note = Note(at=(*position(), 0), agent="writer", text="it was given no passages to write from")
        return Command(goto="lead", update={"queue": [], "passages": [], "notes": [note]})
    matches = passages_for(deps.scope, brief.passage_ids)
    meter = _meter(deps, deps.model, state.get("ledger", []), "writer")
    repaired = next((draft for draft in drafts if draft.number == brief.draft), None)
    try:
        payload = write(meter, brief, matches, repaired)
    except OutOfBudget as stop:
        return _finish(BUDGET_EXHAUSTED, {"ledger": meter.steps},
                       _out_of(deps, [*state.get("ledger", []), *meter.steps], stop))
    update: dict[str, Any] = {"ledger": meter.steps, "queue": queue, "repair": None, "passages": []}
    if payload is None:  # a problem: back to the Lead, whatever was queued
        note = Note(at=(*meter.at, 0), agent="writer",
                    text=f"its {brief.mode} could not be read" + (", twice" if brief.mode == WRITE_MODE else ""))
        if deps.v1_moves and repaired is not None:  # as in v1, the draft stands
            return _after_repair(deps, state, {**update, "notes": [note]}, repaired, None, matches)
        return Command(goto="lead", update={**update, "queue": [], "notes": [note]})
    number = max((draft.number for draft in drafts), default=0) + 1
    papers = deps.scope.papers_by_id(sorted({match.chunk.arxiv_id for match in matches}))
    checked = check(number, brief, payload, matches, papers)
    update.update(drafts=[checked.draft], citations=list(checked.records))
    get_stream_writer()({"event": "drafted", "attempt": number})
    if deps.v1_moves and repaired is not None:
        return _after_repair(deps, state, update, repaired, checked.draft, matches)
    if _settled(deps, [*drafts, checked.draft]) is not None:
        return Command(goto="lead", update={**update, "queue": []})  # nothing queued runs: code returns
    # The Verifier follows where a repair could: an attempt left, and the calls for
    # it and for the send-back.
    calls = _calls_left(deps, [*state.get("ledger", []), *meter.steps])
    can_repair = (limit is None or number < limit) and (calls is None or calls >= _send_back_calls(deps) + 1)
    if brief.mode == WRITE_MODE and needs_verifier(checked.draft) and can_repair and queue[:1] != ["verifier"]:
        queue = ["verifier", *queue]
        update["queue"] = queue
    return Command(goto=_next(queue), update=update)


def verifier(state: AskState, runtime: Runtime[Deps]) -> Command:
    deps = runtime.context
    queue = list(state.get("queue", []))[1:]
    latest = max(state["drafts"], key=lambda draft: draft.number)
    records = [record for record in state.get("citations", []) if record.attempt == latest.number]
    matches = passages_for(deps.scope, latest.brief.passage_ids)
    texts = passage_texts(matches)
    calls = _calls_left(deps, state.get("ledger", []))
    attempt_left = _attempts_left(deps, state["drafts"]) != 0
    meter = _meter(deps, deps.model.for_role("verifier"), state.get("ledger", []), "verifier")
    send_back = _send_back_calls(deps)

    def repair_fits() -> bool:
        """After the reply being read (or the first, to come), the calls a send-back
        needs; a reply sent back spends one of them."""
        return attempt_left and (calls is None or calls - max(len(meter.steps), 1) >= send_back)

    # v1's move (Deps.v1_moves): a fresh draft in which v1's check finds something to repair goes back once.
    once = deps.v1_moves and latest.brief.mode == WRITE_MODE and needs_verifier(latest)
    try:
        verification, _ = verify(meter.complete_text, latest, records, texts, can_repair=repair_fits,
                                 goes_back=once)
    except OutOfBudget as stop:
        return _finish(BUDGET_EXHAUSTED, {"ledger": meter.steps},
                       _out_of(deps, [*state.get("ledger", []), *meter.steps], stop))
    update: dict[str, Any] = {"ledger": meter.steps, "queue": queue}
    if verification is None:
        note = Note(at=(*meter.at, 0), agent="verifier", text="its replies could not be used, twice")
        facts = repair_facts(latest, records) if once and repair_fits() else ()  # v1's findings, as v1 sends them
        if facts:
            return Command(goto="writer", update={**update, "queue": ["writer"], "notes": [note],
                                                  "repair": _repair(latest, facts)})
        return Command(goto="lead", update={**update, "queue": [], "notes": [note]})
    decided = decide(records, verification)
    papers = deps.scope.papers_by_id(sorted({match.chunk.arxiv_id for match in matches}))
    update.update(citations=list(decided), drafts=[as_decided(latest, decided, matches, papers)])
    facts = repair_facts(latest, decided, verification.decisions)
    back = bool(facts) and (verification.repair or (once and repair_fits()))
    # A problem: the Lead hears of it once any repair is written, unless code then returns (v1's move).
    if verification.research and not (once and back):
        update["notes"] = [Note(at=(*meter.at, 0), agent="verifier",
                                text=f"on attempt {latest.number}, asks for research: {verification.research}")]
        queue = []
    if back:
        update["repair"] = _repair(latest, facts)
        queue = ["writer", *queue]
    update["queue"] = queue
    return Command(goto=_next(queue), update=update)


def _repair(draft: Draft, facts: Sequence[str]) -> WriterBrief:
    """A repair of `draft`, from its own passages, sent `facts`."""
    return WriterBrief(task=draft.brief.task, passage_ids=draft.brief.passage_ids, mode=REPAIR_MODE,
                       draft=draft.number, repair_facts=tuple(facts))


def researching(spec: AgentSpec) -> Any:
    """The node that runs one ReAct agent's subgraph on its own state, with its
    task from the Lead (spec.brief_from) and a summary of what the board holds:
    what it finds goes on the board, and its last word to the Lead as a note. It
    may spend what the run has left less RESEARCH_KEEPS calls, so an answer can
    still be written after it, and at most RESEARCH_CALLS, as the Lead is told a
    research step costs. An agent that met its limits says so in that note:
    whether the run can go on is the next metered call's to say. One whose
    replies could not be used hands the run back to the Lead."""
    agent = build_agent(spec)

    def node(state: AskState, runtime: Runtime[Deps]) -> Command:
        deps = runtime.context
        queue = list(state.get("queue", []))[1:]
        at = [*deps.at, *position()]
        pending = list(state.get(spec.brief_from) or [])  # type: ignore[misc]
        task = pending[0] if pending else ""
        # Kept back: an answer's calls, and the calls each research step queued after it needs.
        keep = RESEARCH_KEEPS + RESEARCH_MIN * sum(step in RESEARCH_STEPS for step in queue)
        out = agent.invoke({"question": state["question"], "brief": task,
                            "known": _known(state.get("board", [])), "at": at,
                            "allowance": _capped(shares(deps.budget, state.get("ledger", []), 1,
                                                        keep_calls=keep)[0]),
                            "turns": [], "board": [], "ledger": []})
        update: dict[str, Any] = {"board": out.get("board", []), "ledger": out.get("ledger", []),
                                  "queue": queue, spec.brief_from: pending[1:]}
        if out["status"] == PROTOCOL:
            update.update(queue=[], notes=[Note(at=(*at, 0), agent=spec.name,
                                                 text="its replies could not be used, twice", task=task)])
            return Command(goto="lead", update=update)
        update["notes"] = [Note(at=(*at, 0), agent=spec.name, text=out.get("note", ""), task=task)]
        get_stream_writer()({"event": "researched", "agent": spec.name,
                             "passages": len(out.get("board", []))})
        return Command(goto=_next(queue), update=update)

    return node


def _capped(share: Allowance) -> Allowance:
    """A research step's share, at most RESEARCH_CALLS model calls."""
    return replace(share, calls=RESEARCH_CALLS if share.calls is None else min(share.calls, RESEARCH_CALLS))


def finalize(state: AskState, runtime: Runtime[Deps]) -> dict[str, Any]:
    deps = runtime.context
    status = state["status"]
    drafts = {draft.number: draft for draft in state.get("drafts", [])}
    if status == COMPLETE:
        returned = state["returned"]
    elif status in (BUDGET_EXHAUSTED, PROTOCOL_FAILURE):
        returned = first_by_rank([draft.attempt for draft in drafts.values()])
    else:
        returned = None
    update: dict[str, Any] = {"returned": returned, "result": None, "shown": None}
    if returned is not None:
        draft = drafts[returned]
        answer = _shown(deps.scope, draft, state.get("citations", []))
        update.update(result=answer, shown=tally(answer, passage_texts(
            passages_for(deps.scope, draft.brief.passage_ids))))
    get_stream_writer()({"event": "finished", "status": status, "attempt": returned})
    return update


def _shown(scope: ScopedCorpus, draft: Draft, citations: Sequence[CitationRecord]) -> Answer:
    """An attempt as it would be shown: unreworded, less what the Verifier's
    decisions on it remove (attempts.assemble)."""
    records = [record for record in citations if record.attempt == draft.number]
    matches = passages_for(scope, draft.brief.passage_ids)
    papers = scope.papers_by_id(sorted({match.chunk.arxiv_id for match in matches}))
    return assemble(draft, records, matches, papers)


def _board_rows(scope: ScopedCorpus, board: Sequence[Evidence], listed: Sequence[str]) -> list[dict[str, Any]]:
    """The passages `listed` as rows the Lead reads, in that order, each with how
    it was found."""
    found = {evidence.chunk_id: evidence for evidence in board}
    rows = {row["chunk_id"]: row
            for row in tools.passage_rows(scope, scope.chunks_by_id(list(listed)))}  # type: ignore[arg-type]
    for chunk_id, row in rows.items():
        row["found"] = ", ".join(f"{way.agent} (rank {way.rank})" for way in sorted(found[chunk_id].found))
    return [rows[chunk_id] for chunk_id in listed if chunk_id in rows]


def _known(board: Sequence[Evidence]) -> str:
    """What a researcher is told the board holds as it starts: how many passages,
    from which papers, most first."""
    papers = Counter(evidence.arxiv_id for evidence in board)
    if not papers:
        return "nothing yet"
    named = sorted(papers.items(), key=lambda item: (-item[1], item[0]))[:KNOWN_PAPERS]
    more = f", and {len(papers) - KNOWN_PAPERS} more" if len(papers) > KNOWN_PAPERS else ""
    return (f"{len(board)} passage{'s' * (len(board) != 1)} from {len(papers)} "
            f"paper{'s' * (len(papers) != 1)}: " + ", ".join(f"{paper} ({count})" for paper, count in named) + more)


def _limits(meter: Metered, deadline: Deadline, attempts: int | None, research: int | None = None) -> str:
    allowance = meter.allowance
    left = []
    if allowance.calls is not None:
        left.append(f"{allowance.calls} model calls left" + (
            "" if research is None else f", {research} of them for research" if research >= RESEARCH_MIN
            else ", too few for research"))
    if allowance.tokens is not None:
        left.append(f"{allowance.tokens:,} tokens left")
    if deadline.at is not None:
        left.append(f"{max(deadline.at - deadline.clock(), 0):.0f} seconds left")
    if attempts is not None:
        left.append(f"{attempts} writer attempt{'s' * (attempts != 1)} left")
    return "; ".join(left) or "none"


# -- the report graph -------------------------------------------------------------------
#
# After the three dev pilots, code makes v1's moves in a report too (the M5 decisions):
# the Editor's plan is v1's own call, and each section is a plain ask, as v1's report
# writes a section from its own search.

SECTION_BUDGET = ASK_BUDGET  # a section is a plain ask, on at most its share of the report's budget
SECOND_ROUND_BUDGET = DEEP_BUDGET  # a section that ended incomplete goes back once, on ask --deep's budget
SECOND_ROUND_MIN = 2  # the fewest calls a section is written in: the subject check and the writer
CRITIC_INSTRUCTION = ("The opening passages mention none of: {subjects}. Research each (a researcher step with "
                      "a BRIEF of its own) before the writer writes.")  # report --critic, on a section sent back


@dataclass
class ReportDeps:
    """A report run's context, never checkpointed: whoever resumes a run supplies
    it. `model` makes the Editor's call, v1's planning call, and the critic's.
    `section_model(index)` gives each section a client of its own: Metered counts a
    call by reading its client's counters before and after it, so two sections
    running at once on one client would each count the other's. `search`,
    `retrieval` and `subject_check` are each section's, as Deps holds them;
    `sections` is how many the Editor may plan, `workers` how many run at once,
    and `sink` the run's log of ledger steps, which graphs.run gives each run. The
    budget's max_attempts caps the rounds of sections written; `deep` writes every
    round on ask --deep's budget, and `critic` runs v1's critic on each section."""

    scope: ScopedCorpus
    embedder: Any
    model: Any
    section_model: Callable[[int], Any]
    search: dict[str, Any] = field(default_factory=dict)
    retrieval: dict[str, Any] | None = None
    subject_check: bool = True
    sections: int = 4  # v1's --sections
    budget: Budget = field(default_factory=Budget)
    deadline: Deadline = field(default_factory=Deadline)
    workers: int = 1  # v1's --workers
    deep: bool = False  # v1's --agents: the larger section budget
    critic: bool = False  # v1's --critic
    # Told each report event as it happens (the CLI's progress lines). Not LangGraph's
    # stream: a streamed run's waiter takes a thread of the pool --workers sizes.
    progress: Callable[[str, dict[str, Any]], None] | None = None
    lost: tuple[Step, ...] = ()  # calls its stopped sessions made in nodes that never finished (graphs.run)
    sink: list[Step] | None = None


def report_deps(settings: Mapping[str, Any], scope: ScopedCorpus, embedder: Any, model: Any,
                section_model: Callable[[int], Any],
                progress: Callable[[str, dict[str, Any]], None] | None = None) -> ReportDeps:
    """A report run's context from how it was asked: report's flags as plain values
    (the CLI's settings, which a stopped report keeps, so a resumed one is rebuilt
    the same). A section searches as v1's report searches one, with --passages,
    --max-per-paper and --use-compare; --max-tokens and --max-seconds bound the run,
    and --max-attempts the rounds of sections it writes, as v1's bounded the
    attempts across all sections; --agents writes every round on ask --deep's
    budget, and --critic sends back a section whose passages leave a subject of its
    heading uncovered, its Lead told to research it."""
    ranking = {**default_search_options(), "use_compare": settings["use_compare"]}
    return ReportDeps(scope=scope, embedder=embedder, model=model, section_model=section_model,
                      search={"limit": settings["passages"], "max_per_paper": settings["max_per_paper"], **ranking},
                      retrieval={**ranking, "include_references": False},
                      subject_check=not settings["no_subject_check"], sections=settings["sections"],
                      budget=Budget(max_tokens=settings["max_tokens"], max_seconds=settings["max_seconds"],
                                    max_attempts=settings["max_attempts"]),
                      workers=settings["workers"], deep=settings["agents"], critic=settings["critic"],
                      progress=progress)


def _tell(deps: ReportDeps, event: str, **fields: Any) -> None:
    """A report event, for whoever streams the run (the web page) and whoever asked
    to be told (ReportDeps.progress)."""
    get_stream_writer()({"event": event, **fields})
    if deps.progress is not None:
        deps.progress(event, fields)


class ReportState(TypedDict, total=False):
    topic: str
    plan: list[str]  # the sections' headings, in the Editor's order
    ledger: Annotated[list[Step], ledger_append]
    sections: Annotated[list[SectionResult], keyed_append]  # every round of every section, by (index, round)
    shown: list[SectionResult]  # what the report shows of each section, in plan order, checked again
    consistency: Consistency | None  # the facts across what it shows
    status: str
    reason: str
    settings: dict[str, Any]  # how the run was asked, plain values, so it can be resumed


class SectionBrief(TypedDict):
    """What the Editor or the review sends a section: plain values and a record,
    never a tuple. `instructions` are what its Lead is asked, which has it asked
    first (report --critic)."""

    index: int
    heading: str
    round: int
    allowance: Allowance
    instructions: list[str]


def editor(state: ReportState, runtime: Runtime[ReportDeps]) -> Command:
    """The plan, by v1's own call (report.plan_sections: v1's prompt and parser, and
    the topic alone if the call fails), then a section for each heading, as many as
    the rounds the budget allows, each with an equal share of what it has left."""
    deps = runtime.context
    ledger = state.get("ledger", [])
    meter = Metered(deps.model, shares(deps.budget, ledger, 1)[0], deps.deadline, "editor", position(),
                    sink=deps.sink)
    try:
        plan = plan_sections(meter.complete_text, state["topic"], max_sections=deps.sections)
    except OutOfBudget as stop:
        return _finish(BUDGET_EXHAUSTED, {"ledger": meter.steps}, _out_of(deps, [*ledger, *meter.steps], stop))
    sent = plan[:deps.budget.max_attempts]  # a slice to None is the whole plan
    _tell(deps, "planned", sections=plan)
    if not sent:
        return Command(goto="finalize", update={"plan": plan, "ledger": meter.steps})
    allowances = shares(deps.budget, [*ledger, *meter.steps], len(sent))
    return Command(goto=[Send("section_team", SectionBrief(index=index, heading=heading, round=0, allowance=share,
                                                           instructions=[]))
                         for index, (heading, share) in enumerate(zip(sent, allowances, strict=True))],
                   update={"plan": plan, "ledger": meter.steps})


def section_team(brief: SectionBrief, runtime: Runtime[ReportDeps]) -> dict[str, Any]:
    """One section: a plain ask of its heading through the answer graph, through a
    connection of its own, since it may run on another thread. It returns only keys
    with a reducer: its result, kept under (index, round), and its ledger, each step
    keyed from the start where the section ran (Deps.at), so no two sections share a
    key and its own checkpoints hold them as the run does. Its steps reach the run's
    log however it ends (I5)."""
    deps = runtime.context
    at = position(branch=brief["index"])
    taken: list[Step] = []
    _tell(deps, "working", index=brief["index"], heading=brief["heading"])
    try:
        with deps.scope.for_thread() as scope:
            state = ANSWER.invoke({"question": brief["heading"], "settings": {}},
                                  context=section_deps(deps, scope, brief, taken, at=at))
    finally:
        _log(deps, *taken)
    result = section_result(brief, state)
    _tell(deps, "section", index=result.index, heading=result.heading, status=result.status)
    return {"sections": [result], "ledger": list(state.get("ledger", []))}


def section_deps(deps: ReportDeps, scope: ScopedCorpus, brief: SectionBrief, sink: list[Step], *,
                 at: tuple[int | str, ...] = ()) -> Deps:
    """A section's context: a plain ask of its heading, taking v1's moves, with a
    model client of its own and the run's deadline, on the plain ask's budget, or
    ask --deep's when it was sent back or asked with --agents, or its share of the
    report's, whichever is less, less what its stopped sessions lost (I5). A section
    given instructions has its Lead asked first, to read them. `at` is where it runs
    (section_team), which every key of its steps starts with."""
    share = brief["allowance"]
    limits = SECOND_ROUND_BUDGET if brief["round"] or deps.deep else SECTION_BUDGET
    lost = spent(_lost_at(deps.lost, at))
    budget = Budget(max_calls=_less(_least(limits.max_calls, share.calls), lost.calls),
                    max_tokens=_less(_least(limits.max_tokens, share.tokens), lost.tokens),
                    max_attempts=limits.max_attempts)
    instructions = tuple(brief["instructions"])
    return Deps(scope=scope, embedder=deps.embedder, model=deps.section_model(brief["index"]), search=deps.search,
                retrieval=deps.retrieval, subject_check=deps.subject_check, budget=budget, deadline=deps.deadline,
                sink=sink, instructions=instructions, plain=not instructions, v1_moves=True, at=tuple(at))


def section_result(brief: SectionBrief, state: Mapping[str, Any]) -> SectionResult:
    """What a section's run shows: its terminal state and why, the attempt it
    returned as shown, with its counts, and the passages that attempt was written
    from, the opening search's when it returned none."""
    drafts = {draft.number: draft for draft in state.get("drafts", [])}
    returned = state.get("returned")
    passages = drafts[returned].brief.passage_ids if returned in drafts else state.get("opening", [])
    return SectionResult(index=brief["index"], heading=brief["heading"], round=brief["round"],
                         status=state["status"], answer=state.get("result"), reason=state.get("reason", ""),
                         subject=state.get("subject"), closeness=state.get("closeness"),
                         passages=tuple(passages), tally=state.get("shown"))


def recheck(scope: ScopedCorpus, section: SectionResult) -> SectionResult:
    """A section as the report shows it, every citation checked again against its
    passage as the store holds it now (I1 on the final text). A quote no longer word
    for word there is shown as v1 shows a failed one, rejected and its marker
    [unverified], by v1's check run again on the answer as shown; with every quote
    still there, the section is returned as it was."""
    answer = section.answer
    if answer is None or not answer.citations:
        return section
    held = {chunk.chunk_id: chunk for chunk in scope.chunks_by_id(
        [*section.passages, *(citation.chunk_id for citation in answer.citations)])}
    if all(citation.chunk_id in held and verify_quote(citation.quoted_text, held[citation.chunk_id].text) is None
           for citation in answer.citations):
        return section
    matches = [ChunkMatch(chunk=held[chunk_id], score=0.0, snippet="")
               for chunk_id in section.passages if chunk_id in held]
    payload = {"answer": answer.text, "citations": [
        {"marker": number, "chunk_id": citation.chunk_id, "quoted_text": citation.quoted_text}
        for number, citation in enumerate(answer.citations, start=1)]}
    checked = answer_from_payload(section.heading, matches, payload,
                                  scope.papers_by_id(sorted({match.chunk.arxiv_id for match in matches})))
    return replace(section, answer=replace(checked, rejected=[*answer.rejected, *checked.rejected]))


def review(state: ReportState, runtime: Runtime[ReportDeps]) -> Command:
    """Code's review after each round (the M5 decisions): a section whose first
    round ended incomplete goes back once, as a fresh plain ask, as v1's report
    retries a section that failed, on ask --deep's budget or its share of what the
    report has left. With --critic, v1's critic reads each complete first round,
    and one whose passages leave a subject of its heading uncovered goes back too,
    its Lead told to research it, as v1 retried such a section with another
    search. While time is left, as many go back, in plan order, as the rounds left
    allow and the calls left can each write (SECOND_ROUND_MIN); then the report is
    finished."""
    deps = runtime.context
    ledger, sections = state.get("ledger", []), state.get("sections", [])
    if any(section.round for section in sections):  # the sections sent back have been written
        return Command(goto="finalize")
    steps: list[Step] = []
    critiqued: list[SectionResult] = []
    back: list[tuple[SectionResult, list[str]]] = []
    for latest in (rounds[-1] for _, rounds in sorted(_rounds(sections).items())):
        if latest.status not in (COMPLETE, ABSTAINED):
            back.append((latest, []))
        elif deps.critic and latest.status == COMPLETE and latest.answer is not None:
            meter = Metered(deps.model, shares(deps.budget, [*ledger, *steps], 1)[0], deps.deadline, "critic",
                            position(branch=latest.index), sink=deps.sink)
            with deps.scope.for_thread() as scope:  # a streamed run runs even one node on a thread of the pool
                gathered = Gathered(latest.heading, tuple(passages_for(scope, latest.passages)), "hybrid")
            try:
                found = critique(latest.heading, latest.answer, gathered, complete_text=meter.complete_text)
            except OutOfBudget:
                steps += meter.steps
                break
            steps += meter.steps
            critiqued.append(replace(latest, uncovered=found.unaddressed, conflicts=found.conflicts))
            if found.unaddressed:
                back.append((latest, [CRITIC_INSTRUCTION.format(subjects=", ".join(found.unaddressed))]))
    left, rounds_left = _calls_left(deps, [*ledger, *steps]), deps.budget.max_attempts
    if deps.deadline.passed():
        back = []
    if left is not None:
        back = back[:left // SECOND_ROUND_MIN]
    if rounds_left is not None:
        back = back[:max(rounds_left - len(sections), 0)]
    update = {"ledger": steps, "sections": critiqued}
    if not back:
        return Command(goto="finalize", update=update)
    _tell(deps, "sent_back", sections=[section.index for section, _ in back])
    allowances = shares(deps.budget, [*ledger, *steps], len(back))
    return Command(goto=[Send("section_team", SectionBrief(index=section.index, heading=section.heading, round=1,
                                                           allowance=share, instructions=told))
                         for (section, told), share in zip(back, allowances, strict=True)], update=update)


def shown_round(rounds: Sequence[SectionResult]) -> SectionResult:
    """Which of a section's rounds a report shows (I10), never by which ended last:
    of the rounds that returned an attempt, those no other dominates, counted as
    shown, the first by rank (most verified citations, then fewest failed checks,
    then fewest unbacked sentences, then the earliest); the latest round when none
    returned one."""
    answered = [section for section in rounds if section.answer is not None]
    chosen = first_by_rank([Attempt(section.round + 1, section.tally) for section in answered
                            if section.tally is not None])
    return next((section for section in answered if section.round + 1 == chosen), rounds[-1])


def finish_report(state: ReportState, runtime: Runtime[ReportDeps]) -> dict[str, Any]:
    """The report's terminal state (I2) and what it shows: each section's round by
    I10's rank, every citation checked again, and the facts across them. It is
    complete only if every section is complete or abstained; otherwise it takes its
    worst section's state, and says which sections ended so."""
    deps = runtime.context
    rounds = _rounds(state.get("sections", []))
    with deps.scope.for_thread() as scope:  # a streamed run runs even one node on a thread of the pool
        shown = [recheck(scope, shown_round(rounds[index])) if index in rounds else _not_written(deps, index, heading)
                 for index, heading in enumerate(state.get("plan", []))]
    status = state.get("status") or report_status(section.status for section in shown)
    reason = state.get("reason") or "; ".join(
        f'section {section.index + 1}, "{section.heading}", ended {section.status}: {section.reason}'
        for section in shown if section.status not in (COMPLETE, ABSTAINED))
    _tell(deps, "report", status=status, sections=len(shown))
    return {"status": status, "reason": reason, "shown": shown, "consistency": toolbox.report_consistency(shown)}


def _not_written(deps: ReportDeps, index: int, heading: str) -> SectionResult:
    """A section the report had no round left to write (--max-attempts)."""
    limit = deps.budget.max_attempts
    return SectionResult(index=index, heading=heading, status=BUDGET_EXHAUSTED,
                         reason=f"the report's limit of {limit} section attempt{'s' * (limit != 1)} was reached")


def _rounds(sections: Sequence[SectionResult]) -> dict[int, list[SectionResult]]:
    """Each section's rounds in order, by plan index."""
    rounds: dict[int, list[SectionResult]] = {}
    for section in sections:  # kept in (index, round) order
        rounds.setdefault(section.index, []).append(section)
    return rounds


def _lost_at(lost: Sequence[Step], at: Sequence[int | str]) -> list[Step]:
    """The lost calls (graphs.run) made where `at` names, by the start of their keys;
    none for no place."""
    return [step for step in lost if at and step.key[:len(at)] == tuple(at)]


def _less(limit: int | None, used: int) -> int | None:
    """A limit less what was used already, never below zero; None stays no limit."""
    return None if limit is None else max(limit - used, 0)


def _least(*limits: int | None) -> int | None:
    """The tightest of these limits; None, no limit, if none is set."""
    given = [limit for limit in limits if limit is not None]
    return min(given) if given else None


def build_report(checkpointer: Any = None) -> Any:
    require_checkpointable(ReportState, SectionBrief)
    graph = StateGraph(ReportState, context_schema=ReportDeps)
    graph.add_node("editor", editor, destinations=("section_team", "finalize"))
    graph.add_node("section_team", section_team)
    graph.add_node("review", review, destinations=("section_team", "finalize"))
    graph.add_node("finalize", finish_report)
    graph.add_edge(START, "editor")
    graph.add_edge("section_team", "review")
    graph.add_edge("finalize", END)
    return graph.compile(checkpointer=checkpointer)


# -- the gaps graph ---------------------------------------------------------------------
#
#     prospector -> falsifier, one for each gap, one at a time -> finalize
#
# As in a report, code makes v1's moves (the M5 decisions): the models make v1's two
# choices, the gaps the Prospector names and the queries each Falsifier writes, and code
# runs the searches, the writer's first draft and the verdict, legal on its evidence (I6).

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
    run's log of ledger steps, which graphs.run gives each run."""

    scope: ScopedCorpus
    embedder: Any
    model: Any
    claims: tuple[str, ...] = ()
    limit: int = 4  # gaps --limit
    queries: int = 4  # gaps --queries
    budget: Budget = field(default_factory=Budget)
    deadline: Deadline = field(default_factory=Deadline)
    lost: tuple[Step, ...] = ()  # calls its stopped sessions made in nodes that never finished (graphs.run)
    sink: list[Step] | None = None


def gaps_deps(settings: Mapping[str, Any], scope: ScopedCorpus, embedder: Any, model: Any) -> GapsDeps:
    """A gaps run's context from how it was asked: gaps' flags as plain values.
    Its --hide is the scope's."""
    return GapsDeps(scope=scope, embedder=embedder, model=model, limit=settings["limit"],
                    queries=settings["queries"])


class GapsState(TypedDict, total=False):
    topic: str
    claims: list[str]  # given: falsified as they are, with none proposed
    gaps: list[str]  # the claims falsified, in order
    rejected: list[str]  # proposed claims no single paper could disprove (gaps.checkable)
    ledger: Annotated[list[Step], ledger_append]
    findings: Annotated[list[GapFinding], keyed_append]  # by each gap's place in `gaps`
    status: str
    reason: str
    settings: dict[str, Any]


class GapBrief(TypedDict):
    """What the Prospector sends a Falsifier: plain values and a record."""

    index: int
    topic: str
    claim: str
    allowance: Allowance


def prospector(state: GapsState, runtime: Runtime[GapsDeps]) -> Command:
    """The gaps to falsify: those given, or those v1's Prospector proposes from a
    search of the topic, less those no single paper could disprove (v1's own call
    and filter, gaps.prospect); then a Falsifier for each, each with an equal
    share of what the budget has left."""
    deps = runtime.context
    ledger, steps = state.get("ledger", []), []
    claims, rejected = list(state.get("claims") or []), []
    if not claims:
        meter = Metered(deps.model, shares(deps.budget, ledger, 1)[0], deps.deadline, "prospector", position(),
                        sink=deps.sink)
        with deps.scope.for_thread() as scope:
            matches = scope.search(deps.embedder, state["topic"], limit=PROSPECTOR_PASSAGES, max_per_paper=2)
        try:
            proposed, rejected = prospect(meter.complete_text, state["topic"], matches, limit=deps.limit)
        except OutOfBudget as stop:
            return _finish(BUDGET_EXHAUSTED, {"ledger": meter.steps, "gaps": []},
                           _out_of(deps, [*ledger, *meter.steps], stop))
        claims, steps = [gap.claim for gap in proposed], meter.steps
    update = {"gaps": claims, "rejected": rejected, "ledger": steps}
    if not claims:
        return Command(goto="finalize", update=update)
    allowances = shares(deps.budget, [*ledger, *steps], len(claims))
    return Command(goto=[Send("falsifier", GapBrief(index=index, topic=state["topic"], claim=claim, allowance=share))
                         for index, (claim, share) in enumerate(zip(claims, allowances, strict=True))], update=update)


def falsifier(brief: GapBrief, runtime: Runtime[GapsDeps]) -> dict[str, Any]:
    """One gap, as v1's Falsifier tries it (gaps.falsify): its queries, the
    searches code runs on them through the scope, and the writer's first draft on
    what they found, which refutes the gap only with a verified citation. The
    verdict is v1's, by code, and checked legal on its evidence (I6). A draft that
    cannot be read refutes nothing, where v1 lost the run; one the budget cannot
    pay for leaves the gap unproven, since nothing was tested."""
    deps = runtime.context
    gap, at = Gap(topic=brief["topic"], claim=brief["claim"]), position(branch=brief["index"])
    steps: list[Step] = []
    searches: list[str] = []
    seen: dict[str, ChunkMatch] = {}
    answer: Answer | None = None
    stopped: OutOfBudget | None = None
    try:
        lost = _lost_at(deps.lost, at)  # calls a stopped session made here, counted against its share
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
    return {"ledger": steps, "findings": [GapFinding(
        index=brief["index"], claim=gap.claim, verdict=verdict, status=BUDGET_EXHAUSTED if stopped else COMPLETE,
        reason=reason, queries=effort.queries, papers=effort.papers, passages=effort.passages,
        citation=found.citation if verdict == REFUTED else None)]}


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
    graph.add_node("falsifier", falsifier)
    graph.add_node("finalize", finish_gaps)
    graph.add_edge(START, "prospector")
    graph.add_edge("falsifier", "finalize")
    graph.add_edge("finalize", END)
    return graph.compile(checkpointer=checkpointer)


# -- the graph and its one entry point --------------------------------------------------


def build_ask(checkpointer: Any = None) -> Any:
    require_checkpointable(AskState)
    graph = StateGraph(AskState, context_schema=Deps)
    steps = ("lead", *STEPS, "finalize")
    graph.add_node("opening", opening, destinations=("lead", "finalize"))
    graph.add_node("lead", lead, destinations=steps)
    graph.add_node("researcher", researching(RESEARCHER), destinations=steps)
    graph.add_node("skeptic", researching(SKEPTIC), destinations=steps)
    graph.add_node("writer", writer, destinations=steps)
    graph.add_node("verifier", verifier, destinations=steps)
    graph.add_node("finalize", finalize)
    graph.add_edge(START, "opening")
    graph.add_edge("finalize", END)
    return graph.compile(checkpointer=checkpointer)


# The answer graph each report section runs. Named here, at module level, so LangGraph
# finds it inside section_team: a stopped report's state then holds its sections' too.
ANSWER = build_ask()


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
    by session. A report's sections run `workers` at a time, and gaps one at a
    time, as v1 falsifies them, on one model client."""
    report, gapping = isinstance(deps, ReportDeps), isinstance(deps, GapsDeps)
    turns = deps.max_turns if isinstance(deps, Deps) else MAX_LEAD_TURNS
    config: dict[str, Any] = {"configurable": {"thread_id": thread_id},
                              "recursion_limit": max(RECURSION_LIMIT, SUPERSTEPS_PER_TURN * turns),
                              "metadata": {SESSION: time.time()}}
    if report or gapping:
        config["max_concurrency"] = deps.workers if isinstance(deps, ReportDeps) else 1
    with holding(saver, thread_id) if saver is not None else nullcontext():
        options: dict[str, Any] = {}
        used = 0.0
        inputs: dict[str, Any] | None = {"topic" if report or gapping else "question": request,
                                         "settings": dict(settings or {})}
        if isinstance(deps, GapsDeps):
            inputs["claims"] = list(deps.claims)
        if resume:
            if saver is None:
                raise ValueError("only a run with a checkpoint file can be resumed")
            if saver.get_tuple(config) is None:
                raise ValueError(f"thread {thread_id!r} holds no run to resume")
            used, inputs = time_used(saver, thread_id), None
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
            deps = replace(deps, budget=replace(deps.budget, max_calls=_less(deps.budget.max_calls, gone.calls),
                                                max_tokens=_less(deps.budget.max_tokens, gone.tokens)))
            if not isinstance(deps, Deps):  # a section or falsifier counts its own against its share
                deps = replace(deps, lost=lost)
        sink: list[Step] = []
        deps = replace(deps, sink=sink)
        graph = build_report(saver) if report else build_gaps(saver) if gapping else build_ask(saver)
        try:
            state = graph.invoke(inputs, config, context=deps, **options)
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


def as_report(outcome: Outcome, corpus: CorpusStore) -> Report:
    """A report run as v1's Report, for v1's render_markdown: each section's answer
    as shown, or a line saying it was not written, then what it rests on, as v1's
    report shows it, led by the section's mark when it is not complete (I2)."""
    sections = []
    for section in outcome.sections:
        told = section_evidence(corpus, section)
        if mark := marking(section.status):
            told = [f"[{mark}] {section.reason.rstrip('.')}." if section.reason else f"[{mark}]", *told]
        sections.append(ReportSection(
            heading=section.heading, subject=section.subject, subject_closeness=section.closeness,
            answer=section.answer or Answer(question=section.heading, text="This section was not written.",
                                            citations=[], rejected=[], declined=True),
            evidence_lines=tuple(told)))
    return Report(topic=outcome.state.get("topic", ""), sections=sections,
                  generated_at=datetime.now(UTC).strftime("%Y-%m-%d"))


def section_evidence(corpus: CorpusStore, section: SectionResult) -> list[str]:
    """What a section rests on, as v1 accounts for an answer's evidence: the
    passages it was answered from, or searched when it shows no answer."""
    matches = [ChunkMatch(chunk=chunk, score=0.0, snippet="") for chunk in corpus.chunks_by_id(list(section.passages))]
    return describe_evidence(corpus, section.heading, matches, subject=section.subject,
                             closeness=section.closeness).lines(answered=section.answer is not None)


@dataclass(frozen=True)
class ReportTrace:
    """How a report was made, for v1's render_markdown to end with, as it ends v1's
    report --agents with its ledger: each section's rounds, with the state and model
    calls of each and which one is shown, and what v1's critic found; then the
    passages more than one section cites."""

    outcome: Outcome

    def render_markdown(self) -> str:
        rounds, calls = _rounds(self.outcome.state.get("sections", [])), _round_calls(self.outcome.ledger)
        lines = ["## How this review was made", "",
                 "Each section was asked as a question of its own: searched, written, and every citation checked "
                 "against its passage. A section that ended incomplete went back once on a larger budget, and of "
                 "its rounds the one shown is the best by its counts. Every citation shown was checked again when "
                 "the review was put together.", ""]
        for section in self.outcome.sections:
            answer = section.answer
            lines.append(f"- **{section.heading}** - {marking(section.status) or COMPLETE}: "
                         f"{_counted(len(answer.citations) if answer else 0, 'verified citation')} from "
                         f"{_counted(answer.supporting_papers if answer else 0, 'paper')}")
            for held in rounds.get(section.index, []):
                shown = " (shown)" if held.round == section.round else ""
                why = f": {held.reason}" if held.status != COMPLETE else ""
                lines.append(f"  - round {held.round + 1}{shown}: {marking(held.status) or COMPLETE}, "
                             f"{_counted(calls.get((held.index, held.round), 0), 'model call')}{why}")
                if held.uncovered:
                    lines.append("    - no passage covers: " + ", ".join(held.uncovered))
                if held.conflicts:
                    lines.append(f"    - {_counted(len(held.conflicts), 'pair')} of cited passages disagree")
            if section.index not in rounds:
                lines.append(f"  - not written: {section.reason}")
        facts = self.outcome.state.get("consistency")
        if facts is not None and facts.shared:
            papers = {citation.chunk_id: citation.arxiv_id for section in self.outcome.sections if section.answer
                      for citation in section.answer.citations}
            lines.append("- Passages cited by more than one section: " + "; ".join(
                f"arXiv:{papers[chunk_id]} (sections {_listed([str(index + 1) for index in indexes])})"
                for chunk_id, indexes in facts.shared))
        return "\n".join(lines)


def _round_calls(ledger: Sequence[Step]) -> dict[tuple[int, int], int]:
    """Each section round's model calls, by (plan index, round): a round's steps
    are keyed where it ran, and a section's rounds ran in later steps of the run."""
    by_step: dict[int, dict[Any, int]] = {}
    for step in ledger:
        if len(step.key) > 2 and step.key[1] == "section_team":
            ran = by_step.setdefault(int(step.key[2]), {})
            ran[step.key[0]] = ran.get(step.key[0], 0) + step.cost.calls
    return {(index, number): count for index, ran in by_step.items()
            for number, (_, count) in enumerate(sorted(ran.items()))}


def _counted(number: int, noun: str) -> str:
    return f"{number} {noun}{'s' * (number != 1)}"


def _listed(items: Sequence[str]) -> str:
    return items[0] if len(items) == 1 else f"{', '.join(items[:-1])} and {items[-1]}"


def shown_passages(scope: ScopedCorpus, outcome: Outcome) -> list[ChunkMatch]:
    """The passages a result rests on, as the front ends show them: the returned
    attempt's, else the opening search's; none for a run that failed, which keeps
    no state."""
    drafts = {draft.number: draft for draft in outcome.state.get("drafts", [])}
    return passages_for(scope, drafts[outcome.returned].brief.passage_ids if outcome.returned in drafts
                        else outcome.state.get("opening", []))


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
    question: str  # or, for a report, its topic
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
