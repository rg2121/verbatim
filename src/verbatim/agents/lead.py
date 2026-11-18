"""The Lead: what it reads, and who decides for it.

Its view is split as the control contract says. FACTS are rendered by code: what
the opening passages are about, the passages on the board with a short excerpt,
how each was found and cited and what the Verifier decided, how many the writer
gets by default, each attempt's counts and text as shown and whether it may be
returned (I10), the passages it inspected, and the limits left. NOTES are what other
agents wrote: their opinion, under their name. Paper text is marked as data (I7).

A LeadPolicy makes the decision, from the view, or from the same facts in fields
(LeadFacts). AgentPolicy asks a model in the line protocol and sends an unusable
or illegal reply back once; the RulePolicy test fixture applies v1's rules under
the same contract.
"""

from __future__ import annotations

from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from typing import Any, Protocol

from verbatim import config
from verbatim.agents.contract import (
    DROP,
    FAILED,
    KEEP,
    KEEP_UNVERIFIED,
    PASSED,
    REPAIR,
    nothing_to_fix,
    return_refused,
)
from verbatim.agents.protocol import ProtocolError, ask_twice, parse_lead
from verbatim.agents.roster import LEAD_SYSTEM
from verbatim.agents.state import Abstain, Attempt, CitationRecord, Draft, Final, Inspect, Next, Note
from verbatim.agents.toolbox import as_data, excerpt

Action = Next | Inspect | Final | Abstain
DECIDED = {KEEP: "kept it", REPAIR: "sent it back for repair", DROP: "dropped it",
           KEEP_UNVERIFIED: "kept it as unverified"}
# What v1's rule reads in a question (retrieval.question_shape), as a hint; "open" says nothing.
SHAPES = {
    "recency": "asks what is new: the catalogue (list_papers) answers that better than passages",
    "comparison": "compares things: each side may need a search of its own",
    "definitional": "asks what something is: the paper it is named after may define it",
}


@dataclass(frozen=True)
class LeadFacts:
    """The facts of the Lead's view in fields, for a policy that applies rules
    rather than reading text: the board's passages in the order found, the
    writer's default passages, and each attempt with its counts as shown."""

    question: str
    board: tuple[str, ...]
    writer_default: tuple[str, ...]
    attempts: tuple[Attempt, ...]
    subject: str | None = None
    closeness: float | None = None


class LeadPolicy(Protocol):
    """Who decides the Lead's next action, from the view or its facts. `refuse`
    says why an action is not legal, or None; `ask` calls the Lead's model,
    checked against the budget."""

    def decide(self, view: str, facts: LeadFacts, refuse: Callable[[Action], str | None],
               ask: Callable[[str, str], str]) -> Action | None: ...


class AgentPolicy:
    """The Lead as a model replying in the line protocol. A reply it cannot use,
    or an illegal decision, goes back once with the reason; None after two."""

    def decide(self, view: str, facts: LeadFacts, refuse: Callable[[Action], str | None],
               ask: Callable[[str, str], str]) -> Action | None:
        def read(reply: str) -> Action:
            action = parse_lead(reply)
            if why := refuse(action):
                raise ProtocolError(why)
            return action

        return ask_twice(ask, LEAD_SYSTEM, view, read)[0]


def lead_view(question: str, *, subject: str | None, closeness: float | None,
              board: Sequence[Mapping[str, Any]], drafts: Sequence[Draft],
              records: Sequence[CitationRecord], inspected: Sequence[Mapping[str, Any]],
              notes: Sequence[Note], limits: str, steps: Sequence[str], writer_default: int = 0,
              answers: Mapping[int, str] | None = None, hidden: int = 0,
              instructions: Sequence[str] = (), shape: str | None = None, last_call: bool = False,
              later: Sequence[str] = (), research_over: int | None = None,
              research: Sequence[tuple[str, str, int]] = (), needs: int | None = None) -> str:
    """What the Lead reads before each decision. `board` and `inspected` are
    passage rows (tools.passage_rows), the board's in the order found, each with
    how it was found; the writer's default passages are the first
    `writer_default` of them, and `hidden` more are on the board, not shown
    (graphs.board_shown). `answers` holds each attempt's text as it would be
    shown. Passages, answers and notes are each marked as data (I7).
    `instructions` are what the asker asked of the run (ask --plan, --tools),
    and `shape` the question's shape by v1's rule, a hint. `last_call` says this
    decision is the run's last model call. `later` are research steps a plain ask
    offers once its first attempt is written, and `research_over` the clean attempt
    that leaves it only FINAL or ABSTAIN (contract.lead_action_refused). `research`
    is each research step's brief with how many passages it found
    (graphs.research_found), and `needs` the passages a part wants (team --needs)."""
    shown = [f"QUESTION: {question}", *(f"ASKED OF YOU: {line}" for line in instructions),
             "", "FACTS (computed by code):"]
    if shape in SHAPES:
        shown.append(f"By v1's rule the question {SHAPES[shape]}.")
    if subject:
        close = f"; closeness to the question {closeness:.2f}" if closeness is not None else ""
        shown.append(f'The opening passages are about: "{subject}"{close}. '
                     f"Below {config.SUBJECT_WARN_BELOW:.2f} they are probably about another subject.")
    counted = f"{len(board) + hidden}, the first {len(board)} shown here" if hidden else f"{len(board)}"
    shown += ["", f"PASSAGES ON THE BOARD ({counted}), in the order found:"]
    cited: dict[str, list[str]] = {}
    for record in records:
        check = "passed" if record.check == PASSED else "failed" if record.check == FAILED else "not checked"
        decided = f"; the verifier {DECIDED[record.decision]}" if record.decision else ""
        cited.setdefault(record.chunk_id, []).append(
            f"attempt {record.attempt} cites it as [{record.marker}]: check {check}{decided}")
    for row in board:
        uses = "; ".join(cited.get(row["chunk_id"], ())) or "not cited yet"
        shown.append(f"- {row['chunk_id']}  {row['arxiv_id']}, {row['locator']}  "
                     f"found by {row['found']}  ({uses})")
        shown.append("  " + as_data("passage", excerpt(row["text"])))
    if hidden:
        shown.append(f"{_count(hidden, 'more passage')}, found lower in the searches that found these, "
                     f"{'are' if hidden != 1 else 'is'} not shown.")
    shown.append(f"Unless a PASSAGES line names others, the writer gets the first {writer_default} "
                 "passages listed." if board else
                 "There are no passages yet: a writer step needs research before it.")
    if research:
        shown += ["", "RESEARCH (each step's brief, and the passages on the board it found):"]
        for agent, task, count in research:
            short = (f"; fewer than the {needs} a part wants" if needs is not None and agent == "researcher"
                     and count < needs else "")
            shown.append(f'- {agent}, "{task}": {_count(count, "passage")}{short}')
    attempts = [draft.attempt for draft in drafts]
    shown += ["", "ATTEMPTS (counted as shown, after the verifier's decisions):" if drafts
              else "ATTEMPTS: none yet"]
    for draft in drafts:
        tally = draft.tally
        made = f"repair of attempt {draft.revises}" if draft.revises is not None else "draft"
        why = return_refused(draft.number, attempts)
        clean = ("; the check found nothing to fix in it" if why is None and nothing_to_fix(tally)
                 else "; it has no verified citation" if not tally.verified else "")
        shown.append(f"- attempt {draft.number} ({made}): {_count(tally.verified, 'verified citation')}, "
                     f"{_count(tally.failed, 'failed check')}, {_count(tally.unbacked, 'unbacked sentence')}, "
                     f"{_count(tally.uncited, 'uncited claim')}; "
                     + ("it may be returned" if why is None else f"it may not be returned: {why}") + clean)
        if answers and draft.number in answers:
            shown.append("  " + as_data("answer", answers[draft.number]))
    if inspected:
        shown += ["", "PASSAGES YOU INSPECTED:"]
        shown += [as_data("passage", row["text"], id=row["chunk_id"]) for row in inspected]
    shown += ["", f"LIMITS: {limits}", "", "NOTES (written by other agents):" if notes else "NOTES: none"]
    shown += [as_data("note", note.text, **{"from": note.agent}) for note in notes]
    if research_over is not None:
        shown += ["", f"Research is over: attempt {research_over} may be returned and the check found nothing "
                  f"to fix in it. Return it with FINAL: {research_over} if it answers the question, or "
                  "ABSTAIN: with the reason if it does not.",
                  "Start your reply with one decision line: FINAL: or ABSTAIN:."]
        return "\n".join(shown)
    shown += ["", f"STEPS YOU CAN QUEUE: {', '.join(steps)}"
              + (f"; {' and '.join(later)} after the first attempt" if later else ""),
              "Return an attempt with FINAL once one may be returned, the check found nothing to fix "
              "in it, and it answers the question.",
              *(["THIS IS THE RUN'S LAST MODEL CALL: no step can run after it. Return an attempt with "
                 "FINAL, or ABSTAIN."] if last_call else []),
              "Start your reply with one decision line: NEXT:, INSPECT:, FINAL: or ABSTAIN:. Below a NEXT "
              "line, on lines of their own: a BRIEF: for each researcher and a CLAIM: for each skeptic, in "
              "the order they are queued, and PASSAGES: only to give the writer other passages than its "
              "default."]
    return "\n".join(shown)


def _count(number: int, noun: str) -> str:
    return f"{number} {noun}{'s' * (number != 1)}"
