"""The report graph, v2's `report`, in LangGraph.

    editor -> section_team, one for each section -> review -> (section_team ->) finalize

- editor (code): v1's report plan, v1's own call (report.plan_sections).
- section_team: a plain ask of the section's heading through the answer graph,
  taking v1's moves, on its share of the report's budget.
- review (code): a section that ended incomplete goes back once, on ask --deep's
  budget, as v1's report retries a section that failed.
- finalize (code): which round of each section is shown (I10), every citation
  shown checked again, the facts across sections (toolbox.report_consistency),
  and the report's terminal state, its worst section's (contract.report_status).

After the three dev pilots, code makes v1's moves in a report too (the M5 decisions):
the Editor's plan is v1's own call, and each section is a plain ask, as v1's report
writes a section from its own search. A report is shown as v1 shows one: as_report
makes the run v1's Report, for v1's render_markdown, and ReportTrace says how it was
made.

With one worker (--workers 1, the default), a round's sections are written one at a
time, each a step of its own: each sends the next when it is written, so it is
checkpointed before the next is begun, and a run stopped in any way, a kill too, loses
only the section being written. With more, they run at once, as branches of one step;
then a kill can also lose sections written but not yet saved, since LangGraph saves a
branch's writes on the pool that runs the branches, which --workers sizes.
"""

from __future__ import annotations

from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, field, replace
from datetime import UTC, datetime
from typing import TYPE_CHECKING, Annotated, Any, TypedDict

from langgraph.config import get_stream_writer
from langgraph.graph import END, START, StateGraph
from langgraph.runtime import Runtime
from langgraph.types import Command, Send

from verbatim.agents import toolbox
from verbatim.agents.ask_graph import ANSWER, ASK_BUDGET, DEEP_BUDGET, Deps, passages_for
from verbatim.agents.contract import ABSTAINED, BUDGET_EXHAUSTED, COMPLETE, first_by_rank, marking, report_status
from verbatim.agents.runtime import (
    Deadline,
    Metered,
    OutOfBudget,
    calls_left,
    finish,
    least,
    less,
    lost_at,
    out_of,
    position,
    require_checkpointable,
    shares,
)
from verbatim.agents.scoped import ScopedCorpus
from verbatim.agents.state import (
    Allowance,
    Attempt,
    Consistency,
    SectionResult,
    Step,
    keyed_append,
    ledger_append,
    spent,
)
from verbatim.answers import Answer, answer_from_payload, verify_quote
from verbatim.contracts import Budget, Gathered
from verbatim.corpus import ChunkMatch, CorpusStore
from verbatim.critique import critique
from verbatim.evidence import describe_evidence
from verbatim.report import Report, ReportSection, plan_sections
from verbatim.retrieval import default_search_options

if TYPE_CHECKING:
    from verbatim.agents.runner import Outcome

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
    and `sink` the run's log of ledger steps, which runner.run gives each run. The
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
    lost: tuple[Step, ...] = ()  # calls its stopped sessions made in nodes that never finished (runner.run)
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
    first (report --critic). `then` are the round's sections to write after it,
    one at a time, each sent by the one before (--workers 1); none when they run
    at once."""

    index: int
    heading: str
    round: int
    allowance: Allowance
    instructions: list[str]
    then: list[SectionBrief]


def _send(deps: ReportDeps, briefs: Sequence[SectionBrief]) -> list[Send]:
    """A round's sections: all at once, with more than one worker; with one, the
    first, carrying the rest, so each is a step of its own (section_team)."""
    if deps.workers > 1:
        return [Send("section_team", brief) for brief in briefs]
    first, *rest = briefs
    return [Send("section_team", {**first, "then": rest})]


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
        return finish(BUDGET_EXHAUSTED, {"ledger": meter.steps}, out_of(deps.budget, [*ledger, *meter.steps], stop))
    sent = plan[:deps.budget.max_attempts]  # a slice to None is the whole plan
    _tell(deps, "planned", sections=plan)
    if not sent:
        return Command(goto="finalize", update={"plan": plan, "ledger": meter.steps})
    allowances = shares(deps.budget, [*ledger, *meter.steps], len(sent))
    return Command(goto=_send(deps, [SectionBrief(index=index, heading=heading, round=0, allowance=share,
                                                  instructions=[], then=[])
                                     for index, (heading, share) in enumerate(zip(sent, allowances, strict=True))]),
                   update={"plan": plan, "ledger": meter.steps})


def section_team(state: SectionBrief, runtime: Runtime[ReportDeps]) -> Command:
    """One section: a plain ask of its heading through the answer graph, through a
    connection of its own, since it may run on another thread. It returns only keys
    with a reducer: its result, kept under (index, round), and its ledger, each step
    keyed from the start where the section ran (Deps.at), so no two sections share a
    key and its own checkpoints hold them as the run does. Its steps reach the run's
    log however it ends (I5). Then the next section, when they are written one at a
    time, or the review."""
    deps = runtime.context
    at = position(branch=state["index"])
    taken: list[Step] = []
    _tell(deps, "working", index=state["index"], heading=state["heading"])
    try:
        with deps.scope.for_thread() as scope:
            answered = ANSWER.invoke({"question": state["heading"], "settings": {}},
                                     context=section_deps(deps, scope, state, taken, at=at))
    finally:
        if deps.sink is not None:
            deps.sink.extend(taken)
    result = section_result(state, answered)
    _tell(deps, "section", index=result.index, heading=result.heading, status=result.status)
    update = {"sections": [result], "ledger": list(answered.get("ledger", []))}
    then = state.get("then", [])  # none in a brief a report stopped before there was `then` saved
    if then:
        return Command(goto=Send("section_team", {**then[0], "then": then[1:]}), update=update)
    return Command(goto="review", update=update)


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
    lost = spent(lost_at(deps.lost, at))
    budget = Budget(max_calls=less(least(limits.max_calls, share.calls), lost.calls),
                    max_tokens=less(least(limits.max_tokens, share.tokens), lost.tokens),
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
    report has left. With --critic, v1's critic reads each first round that
    returned an answer, a decline too, as v1's did, and one whose passages leave a
    subject of its heading uncovered goes back too, its Lead told to research it,
    as v1 retried such a section with another search. While time is left, as many
    go back, in plan order, as the rounds left allow and the calls left can each
    write (SECOND_ROUND_MIN); then the report is finished."""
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
        elif deps.critic and latest.status in (COMPLETE, ABSTAINED) and latest.answer is not None:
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
    left, rounds_left = calls_left(deps.budget, [*ledger, *steps]), deps.budget.max_attempts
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
    return Command(goto=_send(deps, [SectionBrief(index=section.index, heading=section.heading, round=1,
                                                  allowance=share, instructions=told, then=[])
                                     for (section, told), share in zip(back, allowances, strict=True)]),
                   update=update)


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


def build_report(checkpointer: Any = None) -> Any:
    require_checkpointable(ReportState, SectionBrief)
    graph = StateGraph(ReportState, context_schema=ReportDeps)
    graph.add_node("editor", editor, destinations=("section_team", "finalize"))
    graph.add_node("section_team", section_team, destinations=("section_team", "review"))
    graph.add_node("review", review, destinations=("section_team", "finalize"))
    graph.add_node("finalize", finish_report)
    graph.add_edge(START, "editor")
    graph.add_edge("finalize", END)
    return graph.compile(checkpointer=checkpointer)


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
