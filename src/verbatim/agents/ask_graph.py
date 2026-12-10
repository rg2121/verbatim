"""The answer graph, v2's `ask` and `team`, in LangGraph.

    opening -> lead -> the steps the Lead queues (researcher, skeptic, writer, verifier) -> ... -> finalize

- opening (code): v1's plain-ask search, through the scope, and v1's subject
  check, which the Lead reads as a fact.
- lead (agent): queues steps, inspects passages, returns an attempt or abstains.
  It is consulted again when its queue ends or a step reports a problem. In a
  plain ask and a team run code takes v1's moves (Deps.v1_moves): it returns a
  draft in which v1's check finds nothing to repair without asking, sends a
  flagged fresh draft back once, and after that repair returns what v1 keeps of
  the draft, as written, and its repair. Code sends a plain ask to the writer
  before the Lead is asked (Deps.plain), and returns its decline as v1 does, and
  sends a team run to the writer once its research has run (Deps.research_once).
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
"""

from __future__ import annotations

from collections import Counter
from collections.abc import Collection, Mapping, Sequence
from dataclasses import dataclass, field, replace
from typing import TYPE_CHECKING, Annotated, Any, TypedDict

from langgraph.config import get_stream_writer
from langgraph.graph import END, START, StateGraph
from langgraph.runtime import Runtime
from langgraph.types import Command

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
    LEAD_STEPS,
    MAX_INSPECT,
    MAX_QUEUE,
    PROTOCOL_FAILURE,
    RESEARCH_CALLS,
    RESEARCH_MIN,
    RESEARCH_STEPS,
    code_declines,
    code_returns,
    first_by_rank,
    kept_after_repair,
    lead_action_refused,
    researches_first,
    skeptic_claims,
    tally,
    writes_next,
)
from verbatim.agents.lead import AgentPolicy, LeadFacts, LeadPolicy, lead_view
from verbatim.agents.react import PROTOCOL, AgentSpec, build_agent
from verbatim.agents.roster import RESEARCHER, SKEPTIC
from verbatim.agents.runtime import (
    Deadline,
    Metered,
    OutOfBudget,
    calls_left,
    finish,
    out_of,
    position,
    require_checkpointable,
    shares,
)
from verbatim.agents.scoped import ScopedCorpus
from verbatim.agents.state import (
    Abstain,
    Allowance,
    CitationRecord,
    Draft,
    Evidence,
    Final,
    Found,
    Inspect,
    Next,
    Note,
    Step,
    Tally,
    WriterBrief,
    keyed_append,
    ledger_append,
    merge_evidence,
)
from verbatim.answers import Answer, subject_check
from verbatim.contracts import Budget
from verbatim.corpus import ChunkMatch
from verbatim.reflection import abstains, passage_texts
from verbatim.retrieval import default_search_options, question_shape

if TYPE_CHECKING:
    from verbatim.agents.runner import Outcome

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
    `sink` is the run's log of ledger steps, which runner.run gives each run."""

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
    # its opening search (contract.writes_next). After the M8 abstention gate, a decline
    # it writes is returned, as v1's is, without asking the Lead (contract.code_declines).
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


def _log(deps: Deps, *steps: Step) -> None:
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


def _settled(deps: Deps, drafts: Sequence[Draft]) -> tuple[int, str] | None:
    """What code returns without asking the Lead, and why: in a run that takes
    v1's moves (Deps.v1_moves), a draft in which v1's check finds nothing to
    repair; in a plain ask, the Writer's decline. None while the next step is
    another's."""
    if deps.v1_moves and (number := code_returns(drafts)) is not None:
        return number, f"attempt {number} may be returned, and the check found nothing in it that v1 would repair"
    if deps.plain and (number := code_declines(drafts)) is not None:
        return number, f"attempt {number} declines, and a plain ask returns its decline as v1's does"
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
    return finish(COMPLETE, {**update, "returned": number}, reason)


def _send_back_calls(deps: Deps) -> int:
    """The calls a send-back needs after the Verifier: the repair, and the Lead's
    turn after it, which a run that takes v1's moves skips, code returning at once."""
    return 1 if deps.v1_moves else SEND_BACK_CALLS


def _next(queue: Sequence[str]) -> str:
    return queue[0] if queue else "lead"


def _attempts_left(deps: Deps, drafts: Sequence[Draft]) -> int | None:
    limit = deps.budget.max_attempts
    return None if limit is None else max(limit - len(drafts), 0)


def _research_calls(deps: Deps, steps: Sequence[Step], after: int = 0) -> int | None:
    """What research could spend once `after` more calls are made: what is left
    less RESEARCH_KEEPS."""
    calls = calls_left(deps.budget, steps)
    return None if calls is None else max(calls - after - RESEARCH_KEEPS, 0)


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
            return finish(BUDGET_EXHAUSTED, {**update, "ledger": meter.steps},
                           out_of(deps.budget, [*state.get("ledger", []), *meter.steps], stop))
        update["ledger"] = meter.steps
        if subject:
            update.update(subject=subject, closeness=closeness)
    return Command(goto="lead", update=update)


def lead(state: AskState, runtime: Runtime[Deps]) -> Command:
    deps = runtime.context
    drafts = state.get("drafts", [])
    attempts = [draft.attempt for draft in drafts]
    if (settled := _settled(deps, drafts)) is not None:
        return finish(COMPLETE, {"returned": settled[0]}, settled[1])
    board, notes = state.get("board", []), state.get("notes", [])
    researched = any(note.agent in RESEARCH_STEPS for note in notes)
    tried = bool(drafts) or any(note.agent == "writer" for note in notes)  # an unreadable answer was tried
    if writes_next(plain=deps.plain, research_once=deps.research_once, researched=researched, tried=tried,
                   board=bool(board)):
        return Command(goto="writer", update={"queue": ["writer"], "passages": []})  # as v1 writes
    ledger = state.get("ledger", [])
    turns = sum(step.kind == DECISION for step in ledger)
    if turns >= deps.max_turns:
        return finish(BUDGET_EXHAUSTED, {}, f"the Lead took its {deps.max_turns} turns")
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
        last_call=calls_left(deps.budget, ledger) == 1 and bool(drafts),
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
        return finish(BUDGET_EXHAUSTED, {"ledger": meter.steps}, out_of(deps.budget, [*ledger, *meter.steps], stop))
    decided = Step(key=(*meter.at, len(meter.steps)), kind=DECISION, name="lead")
    _log(deps, decided)
    update: dict[str, Any] = {"ledger": [*meter.steps, decided]}
    get_stream_writer()({"event": "decided", "action": type(action).__name__ if action else None})
    if action is None:
        return finish(PROTOCOL_FAILURE, update, "the Lead's replies could not be used, twice")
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
        return finish(COMPLETE, {**update, "returned": action.attempt})
    assert isinstance(action, Abstain)
    return finish(ABSTAINED, update, action.reason)


def writer(state: AskState, runtime: Runtime[Deps]) -> Command:
    deps = runtime.context
    queue = list(state.get("queue", []))[1:]
    drafts = state.get("drafts", [])
    limit = deps.budget.max_attempts
    if limit is not None and len(drafts) >= limit:
        return finish(BUDGET_EXHAUSTED, {}, f"{len(drafts)} attempts reached the limit")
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
        return finish(BUDGET_EXHAUSTED, {"ledger": meter.steps},
                       out_of(deps.budget, [*state.get("ledger", []), *meter.steps], stop))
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
    calls = calls_left(deps.budget, [*state.get("ledger", []), *meter.steps])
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
    calls = calls_left(deps.budget, state.get("ledger", []))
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
        return finish(BUDGET_EXHAUSTED, {"ledger": meter.steps},
                       out_of(deps.budget, [*state.get("ledger", []), *meter.steps], stop))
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
        pending = list(state.get(spec.brief_from) or [])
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


CITES_NOTHING = "the answer cites no passage"  # why a returned attempt that abstains ends the run abstained


def finalize(state: AskState, runtime: Runtime[Deps]) -> dict[str, Any]:
    """What the run shows, by its terminal state (I2): the attempt returned, or the
    best by rank when it ran out or its Lead could not be read; none when it failed
    or the Lead abstained. A returned attempt that cites nothing is v1's decline
    (reflection.abstains): the run ends abstained, the attempt still shown."""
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
        if status == COMPLETE and abstains(answer):  # v1's decline: shown as v1 shows it, but not as an answer
            status = ABSTAINED
            update.update(status=status, reason=CITES_NOTHING)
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


def shown_passages(scope: ScopedCorpus, outcome: Outcome) -> list[ChunkMatch]:
    """The passages a result rests on, as the front ends show them: the returned
    attempt's, else the opening search's; none for a run that failed, which keeps
    no state."""
    drafts = {draft.number: draft for draft in outcome.state.get("drafts", [])}
    return passages_for(scope, drafts[outcome.returned].brief.passage_ids if outcome.returned in drafts
                        else outcome.state.get("opening", []))
