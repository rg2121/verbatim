"""One attempt's life: the Writer drafts it, code checks it, the Verifier decides
what the check found, and a repair is written the way v1's reflection writes one.

Every call the Writer makes is v1's (I3): a draft from answers.SYSTEM_PROMPT and
build_prompt, sent back once when it has no ANSWER line; a repair from
SYSTEM_PROMPT + REPAIR_RULES with the draft and the checker's facts, which v1
never sends back. The facts are v1's findings, rendered by code; the Verifier
chooses which of them go, never what they say. It runs where v1 would have
repaired, when the findings are not empty, which they never are for an answer
that cites nothing: that is how v1's Writer declines.
"""

from __future__ import annotations

from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, replace
import re
from typing import Any

from verbatim.agents import contract
from verbatim.agents.contract import DROP, FAILED, PASSED, REMOVED, REPAIR, visible_status
from verbatim.agents.protocol import ProtocolError, ask_twice, parse_verification
from verbatim.agents.roster import VERIFIER_SYSTEM
from verbatim.agents.state import CitationDecision, CitationRecord, Draft, Verification, WriterBrief
from verbatim.agents.toolbox import as_data
from verbatim.answers import (
    ANSWER_SCHEMA,
    SYSTEM_PROMPT,
    Answer,
    FormatError,
    answer_from_payload,
    build_prompt,
    verify_quote,
)
from verbatim.corpus import ChunkMatch
from verbatim.critique import CITED, MARKER, unbacked_sentences
from verbatim.quotations import mask_quoted_brackets
from verbatim.reflection import (
    NO_ANSWER_LINE,
    REPAIR_RULES,
    as_written,
    better,
    closest_words,
    dangling,
    findings,
    passage_texts,
)

WRITE_MODE, REPAIR_MODE = "write", "repair"
# Fixed lines for what v1's findings never say. A passed citation the Verifier
# sends back, and one it drops: v1's rules keep every CITE line not mentioned.
PASSED_BUT_REPAIR = ("CITE [{marker}] quotes its passage word for word, but the passage does not "
                     "say what its sentence claims: cite a passage that does, or remove the claim.")
DROPPED = ("Remove CITE [{marker}] and its marker [{marker}]: keep its sentence only if another "
           "citation backs it, otherwise remove the sentence.")
DROPPED_MARKER = ("Remove the marker [{marker}]: keep its sentence only if another citation backs it, "
                  "otherwise remove the sentence.")



@dataclass(frozen=True)
class Checked:
    """An attempt as the check found it, and a record for each of its CITE lines."""

    draft: Draft
    records: tuple[CitationRecord, ...]


def write(completion: Any, brief: WriterBrief, matches: Sequence[ChunkMatch],
          draft: Draft | None = None) -> dict[str, Any] | None:
    """The Writer's call, exactly v1's, on `brief`'s passages in its order; a
    repair is given the `draft` its brief names. None when no readable reply came back."""
    _held_to(brief, matches)
    prompt = build_prompt(brief.task, list(matches))
    if brief.mode == REPAIR_MODE:
        if draft is None or draft.number != brief.draft:
            raise ValueError(f"the brief repairs attempt {brief.draft}, not the draft given")
        listed = "\n".join(f"{n}. {fact}" for n, fact in enumerate(brief.repair_facts, start=1))
        try:
            return completion.revise(
                SYSTEM_PROMPT + REPAIR_RULES,
                f"{prompt}\n\nYour draft:\n{as_written(draft.payload)}\n\n"
                f"What the checker found:\n{listed}",
                ANSWER_SCHEMA)
        except FormatError:
            return None  # as in v1, an unreadable repair costs the call, not the draft
    try:
        return completion.complete(SYSTEM_PROMPT, prompt, ANSWER_SCHEMA)
    except FormatError as failure:
        try:
            return completion.revise(
                SYSTEM_PROMPT,
                f"{prompt}\n\nYour reply began:\n{failure.reply[:600]}\n\n{NO_ANSWER_LINE}",
                ANSWER_SCHEMA)
        except FormatError:
            return None


def check(number: int, brief: WriterBrief, payload: dict[str, Any],
          matches: Sequence[ChunkMatch], papers: Mapping[str, Any]) -> Checked:
    """The check after every draft, by code: v1's quote check, the attempt's
    tally (I10), v1's repair findings, and a record for each CITE line (I1). A
    repair revises the attempt its brief names, so v1's refusals always apply."""
    _held_to(brief, matches)
    passages = list(matches)
    answer = answer_from_payload(brief.task, passages, payload, dict(papers))
    rejected = {(item.chunk_id, item.quoted_text): item.reason for item in answer.rejected}
    records = []
    for line, raw in enumerate(payload.get("citations", []), start=1):
        cited = (raw.get("chunk_id", ""), raw.get("quoted_text", ""))
        records.append(CitationRecord(
            attempt=number, line=line, marker=int(raw.get("marker") or line),
            chunk_id=cited[0], quote=cited[1], check=FAILED if cited in rejected else PASSED,
            reason=rejected.get(cited, "")))
    texts = passage_texts(passages)
    draft = Draft(number=number, brief=brief, payload=payload, answer=answer,
                  tally=contract.tally(answer, texts),
                  findings=tuple(findings(payload, answer, passages)),
                  revises=brief.draft if brief.mode == REPAIR_MODE else None,
                  dangling=tuple(dangling(payload, list(texts.values()))))
    return Checked(draft, tuple(records))


def _held_to(brief: WriterBrief, matches: Sequence[ChunkMatch]) -> None:
    """Refuse passages other than the brief's, or a repair that names no draft."""
    if brief.mode not in (WRITE_MODE, REPAIR_MODE):
        raise ValueError(f"{brief.mode!r} is neither {WRITE_MODE} nor {REPAIR_MODE}")
    if brief.mode == REPAIR_MODE and brief.draft is None:
        raise ValueError("a repair's brief names the attempt it repairs")
    if tuple(match.chunk.chunk_id for match in matches) != brief.passage_ids:
        raise ValueError("the passages given are not the brief's, in its order")


def needs_verifier(draft: Draft) -> bool:
    """Whether the check found something v1 would have repaired."""
    return bool(draft.findings)


def decide(records: Sequence[CitationRecord], verification: Verification) -> tuple[CitationRecord, ...]:
    """The records with the Verifier's decisions on them."""
    chosen = {decided.marker: decided.decision for decided in verification.decisions}
    return tuple(replace(record, decision=chosen.get(record.marker, record.decision))
                 for record in records)


def repair_facts(draft: Draft, records: Sequence[CitationRecord],
                 decisions: Sequence[CitationDecision] = ()) -> tuple[str, ...]:
    """What a repair is sent: v1's findings in v1's order, less those about failed
    citations, or markers with no CITE line, that the Verifier chose to drop or
    show as unverified; then a fixed line for each passed citation it sent back,
    and one for each citation or marker it dropped. `records` carry the decisions
    on CITE lines; a marker with no CITE line has no record, so its decision is
    read from the Verifier's `decisions`."""
    decision = {(record.chunk_id, record.quote): record.decision for record in records}
    on_marker = {decided.marker: decided.decision for decided in decisions}
    rejected = draft.answer.rejected
    facts = [fact for item, fact in zip(rejected, draft.findings)
             if decision.get((item.chunk_id, item.quoted_text)) in (None, REPAIR)]
    rest = draft.findings[len(rejected):]  # v1 lists the markers with no CITE line next
    missing = list(zip(draft.dangling, rest))
    facts.extend(fact for marker, fact in missing
                 if not marker.isdigit() or on_marker.get(int(marker)) in (None, REPAIR))
    facts.extend(rest[len(missing):])  # uncited claims
    facts.extend(PASSED_BUT_REPAIR.format(marker=record.marker) for record in records
                 if record.check == PASSED and record.decision == REPAIR)
    dropped = dict.fromkeys(record.marker for record in records if record.decision == DROP)
    facts.extend(DROPPED.format(marker=marker) for marker in dropped)
    facts.extend(DROPPED_MARKER.format(marker=int(marker)) for marker, _ in missing
                 if marker.isdigit() and on_marker.get(int(marker)) == DROP)
    return tuple(facts)


def verifier_view(draft: Draft, records: Sequence[CitationRecord], texts: Mapping[str, str],
                  can_repair: bool = True, goes_back: bool = False) -> str:
    """What the Verifier reads, all rendered by code and all in the draft's own
    numbering, the one ACTION names: the draft as written, each citation's check,
    and every other problem the check found. Paper text is marked as data (I7).
    A draft that `goes_back` for one repair whatever is decided says so."""
    cited_as = _cited_as(draft, records)
    shown = [f"QUESTION: {draft.brief.task}", "", f"DRAFT (attempt {draft.number}):",
             as_written(draft.payload), "", "WHAT THE CHECKER FOUND:"]
    for record in records:
        if record.check == PASSED:
            shown.append(f"[{record.marker}] passed")
            continue
        shown.append(f"[{record.marker}] failed: {record.reason}")
        elsewhere = next((chunk_id for chunk_id, text in texts.items() if chunk_id != record.chunk_id
                          and verify_quote(record.quote, text) is None), None)
        if elsewhere is not None:
            cited_there = [as_marker for chunk_id, as_marker in cited_as.values() if chunk_id == elsewhere]
            shown.append(f"    its words are word for word in passage {elsewhere}"
                         + (f", cited as {cited_there[0]}" if cited_there else ""))
        hint = closest_words(record.quote, texts[record.chunk_id]) if record.chunk_id in texts else None
        if hint:
            shown.append(f"    the closest words in its passage: {as_data('passage', hint)}")
    shown.extend(f"- {fact}" for fact in draft.findings[len(draft.answer.rejected):])
    for sentence in unbacked_sentences(draft.answer, dict(texts)):
        # The check renumbered the markers; name the citations as the draft does.
        numbers = dict.fromkeys(int(n) for n in CITED.findall(mask_quoted_brackets(sentence)))
        names = " and ".join(cited_as[n][1] for n in numbers if n in cited_as)
        plain = re.sub(rf"\s*{MARKER.pattern}", "", sentence).strip().rstrip(".")
        shown.append(f'- "{plain}" shares few words with the passage cited as {names}')
    for problem in draft.answer.quotation_problems:
        if problem.marker is None or problem.marker not in cited_as:
            continue
        named = cited_as[problem.marker][1]
        where = (f"quoted from {cited_as[problem.found_in][1]}, not {named}"
                 if problem.found_in in cited_as else f"not word for word in the passage cited as {named}")
        shown.append(f'- The quotation "{problem.quote}" is {where}')
    if not can_repair:
        shown += ["", "THE DRAFT CANNOT GO BACK: the run has no writer attempt, or not the model "
                      "calls, left for a repair. Decide keep, drop or keep_unverified, then write "
                      "NEXT: done."]
    elif goes_back:
        shown += ["", "THE DRAFT GOES BACK FOR ONE REPAIR, as v1 sends back every draft its check flags, "
                      "and the better of it and its repair is returned: decide repair or drop for a "
                      "citation whose check failed, never keep_unverified. No research follows, so write "
                      "no RESEARCH line. Then write NEXT: writer."]
    return "\n".join(shown)


def _cited_as(draft: Draft, records: Sequence[CitationRecord]) -> dict[int, tuple[str, str]]:
    """For each citation as the check numbers it, its passage and the marker the
    draft gave it: the check renumbers once a citation fails."""
    markers: dict[str, list[int]] = {}
    for record in records:
        if record.check == PASSED and record.marker not in markers.setdefault(record.chunk_id, []):
            markers[record.chunk_id].append(record.marker)
    return {number: (citation.chunk_id,
                     " or ".join(f"[{marker}]" for marker in markers.get(citation.chunk_id, ())))
            for number, citation in enumerate(draft.answer.citations, start=1)}


def verify(ask: Callable[[str, str], str], draft: Draft, records: Sequence[CitationRecord],
           texts: Mapping[str, str], *, can_repair: bool | Callable[[], bool] = True,
           goes_back: bool = False) -> tuple[Verification | None, tuple[str, ...]]:
    """The Verifier's decision on one attempt, sent back once if it cannot be read
    or is not legal; None after two, with every reply. A marker the text uses with
    no CITE line behind it is decided as a failed citation is: it is never shown
    as verified. When no repair could follow (`can_repair` false: no writer attempt
    or not the calls left), nothing goes back; a callable is asked again at each
    reply, since a reply sent back spends a call of its own. While the repair
    fits, a draft that `goes_back` for one repair whatever is decided (v1's move)
    keeps no failed citation, and its NEXT line changes nothing."""
    fits = can_repair if callable(can_repair) else (lambda: can_repair)
    checks: dict[int, tuple[str, ...]] = {}
    for record in records:  # every CITE line under a marker: two can share one
        checks[record.marker] = (*checks.get(record.marker, ()), record.check)
    for marker in draft.dangling:
        if marker.isdigit():
            checks.setdefault(int(marker), (FAILED,))

    def read(reply: str) -> Verification:
        verification = parse_verification(reply)
        if not fits() and (verification.repair or any(
                decided.decision == contract.REPAIR for decided in verification.decisions)):
            raise ProtocolError("nothing can be repaired: the run has no writer attempt, or not the "
                                "model calls, left for a repair. Decide keep, drop or keep_unverified, "
                                "and write NEXT: done")
        back = goes_back and fits()
        if why := contract.verification_refused(verification, checks, goes_back=back):
            raise ProtocolError(why)
        if verification.repair and not back and not repair_facts(draft, decide(records, verification),
                                                                 verification.decisions):
            raise ProtocolError("there is nothing left to repair: write NEXT: done")
        return verification

    return ask_twice(ask, VERIFIER_SYSTEM, verifier_view(draft, records, texts, fits(), goes_back), read)


def as_decided(draft: Draft, records: Sequence[CitationRecord], matches: Sequence[ChunkMatch],
               papers: Mapping[str, Any]) -> Draft:
    """The draft with its counts as it is shown once the Verifier's decisions on
    it apply. I10 compares attempts as shown, so a repair that removes what the
    Verifier removed loses nothing v1's refusal protects."""
    shown = assemble(draft, records, matches, papers)
    return replace(draft, tally=contract.tally(shown, passage_texts(matches)))


def undecided(draft: Draft, matches: Sequence[ChunkMatch]) -> Draft:
    """The draft as written and checked, before any Verifier decision: how v1
    returns a draft it keeps."""
    return replace(draft, tally=contract.tally(draft.answer, passage_texts(matches)))


def v1_keeps(draft: Draft, repair: Draft | None, matches: Sequence[ChunkMatch]) -> Draft:
    """Which of a draft, as written, and its one repair v1 keeps (reflection.better):
    the repair only if it keeps every verified passage, adds no unbacked sentence
    and has fewer problems. A tie, or a repair that could not be read (None),
    keeps the draft."""
    if repair is None:
        return draft
    return repair if better(draft.answer, repair.answer, passage_texts(matches)) is repair.answer else draft


def assemble(draft: Draft, records: Sequence[CitationRecord], matches: Sequence[ChunkMatch],
             papers: Mapping[str, Any]) -> Answer:
    """The attempt as shown: its checked answer, unreworded (I4), less the CITE
    lines the Verifier's decisions remove (I1). Their markers then read
    [unverified], as v1 shows any marker with no verified citation behind it."""
    removed = {record.line for record in records
               if visible_status(record.check, record.decision) == REMOVED}
    if not removed:
        return draft.answer
    kept = [raw for line, raw in enumerate(draft.payload.get("citations", []), start=1)
            if line not in removed]
    return answer_from_payload(draft.brief.task, list(matches),
                               {**draft.payload, "citations": kept}, dict(papers))
