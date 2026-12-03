"""The flat line protocol agents reply in.

Native tool calling and structured JSON both failed on the local model, so an
agent replies in lines of the form `KEY: value`, as v1's ANSWER/CITE, TASK,
QUERY and GAP lines are. Anything else in a reply, such as the model's
reasoning, is ignored, and so is a bulleted key line beside a bare one: a model
weighing options lists them. A reply that cannot be read raises ProtocolError,
whose message goes back once with the reply (retry_message); a second failure
ends that step as a protocol failure. Whether a readable decision is legal is
the contract's to say, not the parser's.

The parser reads what the local model was seen to write: a NEXT line that names
another decision (NEXT: INSPECT: <ids>), ids or a BRIEF on the NEXT line, a
CLAIM line written as SKEPTIC:, an optional argument given as None, arguments on
the CALL line, a DONE followed by a list, an ACTIONS: header over its decisions,
a long INSPECT list cut off in its last id (the whole ids are read), a second
decision line under the Lead's first (the reply is read up to it).
"""

from __future__ import annotations

from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, replace
import re
from typing import Any, TypeVar

from verbatim.agents.contract import LEAD_STEPS, MAX_INSPECT
from verbatim.agents.state import (
    Abstain,
    CitationDecision,
    Done,
    Final,
    Inspect,
    Next,
    ToolCall,
    Verification,
)
from verbatim.answers import CHUNK_ID_PATTERN

T = TypeVar("T")

# A key in capitals at the start of a line, however the model dresses it:
# indented, after a bullet or a number, in bold, quotes or backticks. One line per key.
KEY_LINE = re.compile(
    r"^[ \t]*(?P<bullet>(?:[-*>]|\d+[.)])[ \t]+)?(?P<open>[*`\"']*)(?P<key>[A-Z][A-Z_]*)"
    r"[*`\"']*[ \t]*:(?P<value>.*)$", re.MULTILINE)
DRESSING = " \t*`\"'"
EDGE_RUN = re.compile(r"^[*`\"']+\s+|\s+[*`\"']+$")  # "** x" or "x **": set apart by a space
WRAPPED = re.compile(r"(?P<run>[*`\"']+)(?P<inner>.+?)(?P=run)", re.DOTALL)  # **x**, `x`, "x"
STEP_WORD = re.compile(r"[a-z]+")
FILLER = frozenset({"then", "and", "the", "a", "first", "after", "that", "step", "steps"})
HEX_RUN = re.compile(r"\b[0-9a-f]{8,}\b")  # anything that looks like a passage id, whole or cut
NAMED_ATTEMPT = re.compile(r"(?:attempt|draft|#)\s*#?\s*(\d+)", re.IGNORECASE)
NO_PASSAGES = frozenset({"", "none", "default", "n/a", "-"})
LEAD_DECISIONS = ("NEXT", "INSPECT", "FINAL", "ABSTAIN")
# A NEXT line whose first word is another decision: NEXT: INSPECT: <ids>, NEXT: inspect.
OTHER_DECISION = re.compile(r"(?P<word>inspect(?:or|ion)?|final|abstain)\b[\s:*`\"'.-]*(?P<rest>.*)",
                            re.IGNORECASE | re.DOTALL)
NAMED_KEYS = {"i": "INSPECT", "f": "FINAL", "a": "ABSTAIN"}
# What a NEXT line may carry on the line itself, as the model writes it: NEXT: researcher BRIEF: ...
INLINE_KEY = re.compile(r"\b(BRIEF|CLAIM|PASSAGES)[ \t]*:", re.IGNORECASE)
# A line named after a research step is that step's line: SKEPTIC: <claim> is CLAIM: <claim>.
STEP_LINES = {"RESEARCHER": "BRIEF", "SKEPTIC": "CLAIM"}
# Steps written after such a value, set off from it: "BRIEF: find X, then writer".
_STEP = "(?:" + "|".join(LEAD_STEPS) + r")\b"
_JOIN = r"(?:(?:then|and|the)\s+)*"
TRAILING_STEPS = re.compile(
    rf"(?:[,;]|\s+then\b|\s*->)\s*{_JOIN}(?P<steps>{_STEP}(?:\s*(?:,|;|->|\band\b|\bthen\b)\s*{_JOIN}{_STEP})*)"
    r"[\s.]*$", re.IGNORECASE)
# An ACTION line however it is written: any case, plural, with or without the colon.
ACTION_LINE = re.compile(
    r"^[ \t]*(?:(?:[-*>]|\d+[.)])[ \t]+)?[*`\"']*actions?\b[*`\"']*[ \t]*:?(?P<value>.*)$",
    re.IGNORECASE | re.MULTILINE)
# In one decision: a bracketed marker anywhere, or a bare number leading it ("2) drop").
ACTION_MARKER = re.compile(r"\[\s*(\d+)\s*\]|^[^\w\[]*(\d+)(?![\w.])")
ACTION_DECISION = re.compile(r"\b(?:keep[\W_]*(?:as[\W_]*)?unverified|keep|repair|drop)\b",
                             re.IGNORECASE)
# The first of these on the Verifier's NEXT line decides: "no repair needed" is done.
VERIFIER_NEXT = {"writer": True, "repair": True, "done": False, "accept": False, "no": False,
                 "not": False, "none": False, "nothing": False}
NO_DECISIONS = frozenset({"", "none", "nothing", "n/a", "-"})
NO_VALUE = frozenset({"", "none", "null", "nil", "n/a", "-", "any"})  # an argument left out
RETRY_SHOWN = 1500  # characters of an unusable reply shown back with what was wrong
DONE_CHARACTERS = 1500  # of an agent's last word, kept for the Lead
CUT = " [cut]"
PAGE_RUN = re.compile(r"(\d+)(?:\s*(?:-|–|to)\s*(\d+))?")  # 7, or a range: 2-4, 2 to 4
MAX_RUN = 50  # numbers a range reads as, at most


class ProtocolError(ValueError):
    """A reply that cannot be read; the message says how to write it."""


@dataclass(frozen=True)
class Line:
    key: str
    value: str
    bulleted: bool
    end: int = 0  # where the line ends in the reply, line endings made plain
    start: int = 0  # and where it starts


def lines(reply: str) -> list[Line]:
    """Every `KEY: value` line in a reply, in order, its value undressed. Dressing
    opened before the key closes after the colon (**KEY:** x) or at the end of
    the line (**KEY: x**)."""
    found = []
    for match in KEY_LINE.finditer(_plain(reply)):
        value, opened = match["value"].strip(), match["open"]
        if opened and value.startswith(opened):
            value = value[len(opened):]
        elif opened and value.endswith(opened):
            value = value[:-len(opened)]
        found.append(Line(match["key"], undress(value), match["bullet"] is not None, match.end(),
                          match.start()))
    return found


def undress(value: str) -> str:
    """A value with the formatting round it taken off: spaces, a run of dressing
    set apart by a space ("** x"), and dressing wrapped round the whole ("**x**",
    "`x`"). A star in a word stays, as in "Sgr A*"; so does a closing quote."""
    value = value.strip()
    while True:
        before = value
        value = EDGE_RUN.sub("", value).strip()
        wrapped = WRAPPED.fullmatch(value)
        if wrapped is not None and wrapped["run"] not in wrapped["inner"]:
            value = wrapped["inner"].strip()
        if not value.strip(DRESSING):
            return ""
        if value == before:
            return value


def _plain(reply: str) -> str:
    return (reply or "").replace("\r\n", "\n").replace("\r", "\n")


def fields(reply: str) -> list[tuple[str, str]]:
    """Every `KEY: value` line in a reply, as pairs."""
    return [(line.key, line.value) for line in lines(reply)]


def retry_message(error: ProtocolError) -> str:
    """What goes back, once, with a reply that could not be read."""
    return f"Your reply could not be used: {error}. Reply again, in the format asked for."


def ask_twice(ask: Callable[[str, str], str], system: str, user: str,
              read: Callable[[str], T]) -> tuple[T | None, tuple[str, ...]]:
    """One decision from a model. `read` turns a reply into it, raising
    ProtocolError on one it cannot use, an illegal one included; that reply goes
    back once with what was wrong. None after two, with every reply."""
    replies: list[str] = []
    prompt = user
    for _ in range(2):
        reply = ask(system, prompt)
        replies.append(reply)
        try:
            return read(reply), tuple(replies)
        except ProtocolError as error:
            prompt = (f"{user}\n\nYour reply was:\n{reply[:RETRY_SHOWN]}\n\n"
                      f"{retry_message(error)}")
    return None, tuple(replies)


def parse_lead(reply: str) -> Next | Inspect | Final | Abstain:
    """The Lead's one decision: NEXT (with a BRIEF per researcher, a CLAIM per
    skeptic, and PASSAGES), INSPECT, FINAL or ABSTAIN. The reply is asked to
    start with its decision, so of several the first is read, with the lines
    above the next (the fourth dev pilot: a usable NEXT with an INSPECT under it)."""
    found = [replace(line, key=STEP_LINES.get(line.key, line.key)) for line in _named(lines(reply))]
    chosen = _decision(found, LEAD_DECISIONS, "reply with exactly one decision line: NEXT:, "
                                              "INSPECT:, FINAL: or ABSTAIN:", first=True)
    after = next((line.start for line in found if line.start > chosen.start and line.key in LEAD_DECISIONS
                  and line.value and (line.key, line.value) != (chosen.key, chosen.value)), None)
    found = [line for line in found if after is None or line.start < after]
    key, value = chosen.key, chosen.value
    if key == "NEXT":
        return _queue(found, value)
    if key == "INSPECT":
        ids = passage_ids(value, cut_off=True)
        if not ids:
            raise ProtocolError("INSPECT: takes passage ids from the board, e.g. INSPECT: <id>, <id>")
        return Inspect(ids=ids)
    if key == "FINAL":
        return Final(attempt=_attempt(value))
    if not value:
        raise ProtocolError("ABSTAIN: needs the reason the passages do not answer the question")
    return Abstain(reason=value)


def _named(found: list[Line]) -> list[Line]:
    """A NEXT line that names another decision is that decision: NEXT: INSPECT: <ids>
    is INSPECT: <ids>, and NEXT: inspect over an INSPECT: line only announces it."""
    read = []
    for line in found:
        named = OTHER_DECISION.fullmatch(line.value) if line.key == "NEXT" else None
        if named is None:
            read.append(line)
            continue
        key = NAMED_KEYS[named["word"][0].lower()]
        rest = undress(named["rest"])
        if rest or not any(other.key == key for other in found):
            read.append(replace(line, key=key, value=rest))
    return read


def _queue(found: list[Line], value: str) -> Next:
    """A NEXT line's steps, in order, read as words: ids, words in brackets and
    filler are not steps. Ids on the line are a writer step's passages, beside any
    PASSAGES line; BRIEF, CLAIM and PASSAGES may also be written on the line itself."""
    head, inline = _split_inline(value)
    plain = HEX_RUN.sub(" ", re.sub(r"\([^)]*\)", " ", head.lower()))
    steps = tuple(word for word in STEP_WORD.findall(plain) if word not in FILLER)
    if not steps:
        raise ProtocolError("NEXT: names the steps to take, in order, e.g. NEXT: researcher, writer")
    listed = _writer_passages([*_values(found, "PASSAGES"), *inline.get("PASSAGES", [])])
    return Next(steps=steps, briefs=_given(found, "BRIEF", inline), claims=_given(found, "CLAIM", inline),
                passages=tuple(dict.fromkeys((*passage_ids(head), *listed))))


def _split_inline(value: str) -> tuple[str, dict[str, list[str]]]:
    """A NEXT value's steps, and the BRIEF, CLAIM and PASSAGES written on its line.
    Steps written after one of them, set off by a comma or a "then", are steps."""
    parts = INLINE_KEY.split(value)
    head = parts[0]
    inline: dict[str, list[str]] = {}
    for key, text in zip(parts[1::2], parts[2::2], strict=True):
        trailing = TRAILING_STEPS.search(text)
        if trailing is not None:
            head, text = f"{head} {trailing['steps']}", text[:trailing.start()]
        inline.setdefault(key.upper(), []).append(undress(text))
    return head, inline


def _given(found: list[Line], key: str, inline: Mapping[str, list[str]]) -> tuple[str, ...]:
    """A key's values in the order written, those on the NEXT line first: one
    per researcher (BRIEF) or skeptic (CLAIM) queued. An empty one is a heading,
    and one written twice is read once."""
    return tuple(dict.fromkeys(value for value in (*inline.get(key, []), *_values(found, key)) if value))


def parse_verification(reply: str) -> Verification:
    """The Verifier's decisions: an ACTION line per citation it decides on, and
    NEXT: writer, to send the draft back, or NEXT: done; RESEARCH asks the Lead
    for more evidence."""
    found = lines(reply)
    value = _decision(found, ("NEXT",), "reply with exactly one line NEXT: writer, to send "
                                        "the draft back, or NEXT: done").value
    # The first of writer or done decides: "done, no need to send it to the writer" is done.
    said = [word for word in STEP_WORD.findall(value.lower()) if word in VERIFIER_NEXT]
    if not said:
        raise ProtocolError("NEXT: takes writer or done")
    repair = VERIFIER_NEXT[said[0]]
    decisions: dict[int, CitationDecision] = {}
    for text in _action_texts(reply):
        for decided in _actions(text):
            if decided.marker in decisions:
                raise ProtocolError(f"two decisions for [{decided.marker}]: give each citation one")
            decisions[decided.marker] = decided
    return Verification(decisions=tuple(decisions.values()), repair=repair,
                        research=" ".join(_values(found, "RESEARCH")[:1]))


def _action_texts(reply: str) -> list[str]:
    """What each ACTION line decides, and under a bare ACTIONS: header, each line
    below it that names a marker or a decision, up to the first that names
    neither (a blank line, prose) or is a key line."""
    rows = _plain(reply).split("\n")
    texts = []
    for at, row in enumerate(rows):
        header = ACTION_LINE.match(row)
        if header is None:
            continue
        if header["value"].strip(DRESSING + ".:"):
            texts.append(header["value"])
            continue
        for below in rows[at + 1:]:
            if (KEY_LINE.match(below) or ACTION_LINE.match(below)
                    or not (ACTION_MARKER.search(below) or ACTION_DECISION.search(below))):
                break
            texts.append(below)
    return texts


# An argument line under a CALL: a parameter's name, in any case, then its value.
ARGUMENT = re.compile(r"^[ \t]*(?:[-*>][ \t]+)?[*`\"']*(?P<name>[A-Za-z_]+)[*`\"']*[ \t]*:[ \t]*(?P<value>.*)$",
                      re.MULTILINE)


def parse_step(reply: str, tools: Mapping[str, Mapping[str, Any]]) -> ToolCall | Done:
    """A ReAct agent's turn: CALL: <tool> with one line per argument after it, or
    its arguments on the CALL line, each read in its parameter's type; or DONE:
    <what it found>, which runs to the end of the reply. `tools` maps the agent's
    tool names to their schemas (tools.TOOL_SCHEMAS). An argument given as None,
    null or nothing is left out. Of several calls in one reply the first is made,
    with the arguments up to the next: one call a turn."""
    found = lines(reply)
    calls = [line for line in found if line.key == "CALL"]
    if calls and not any(line.key == "DONE" for line in found):
        chosen = ([line for line in calls if not line.bulleted] or calls)[0]
    else:
        # An empty DONE: over a list says something, so no line is skipped here.
        chosen = _decision(found, ("CALL", "DONE"), "reply with exactly one line starting CALL: or DONE:",
                           read_once=False)
    until = next((line.start for line in calls if line.start > chosen.start), None)
    if chosen.key == "DONE":
        note = "\n".join(part for part in (chosen.value, _plain(reply)[chosen.end:].strip()) if part)
        if not note:
            raise ProtocolError("DONE: says what you found, for the lead")
        return Done(note if len(note) <= DONE_CHARACTERS else note[:DONE_CHARACTERS - len(CUT)] + CUT)
    name = next(iter(re.findall(r"[a-z_]+", chosen.value.lower())), "")
    if name not in tools:
        raise ProtocolError(f"{name!r} is not one of your tools: {', '.join(tools)}")
    schema = tools[name].get("parameters", {})
    properties = schema.get("properties", {})
    given = [*_on_the_line(chosen.value, name, properties),
             *((line["name"].lower(), line["value"])
               for line in ARGUMENT.finditer(_plain(reply)[chosen.end:until]))]
    arguments: dict[str, Any] = {}
    for key, raw in given:
        value = undress(raw)
        if key in properties and key not in arguments and value.rstrip(".").lower() not in NO_VALUE:
            arguments[key] = _typed(key, value, properties[key])
    missing = [key for key in schema.get("required", []) if key not in arguments]
    if missing:
        raise ProtocolError(f"{name} needs {', '.join(missing)}: give each on its own line "
                            f"after the CALL line, e.g. {missing[0]}: ...")
    return ToolCall(name, tuple(arguments.items()))


def _on_the_line(value: str, name: str, properties: Mapping[str, Any]) -> list[tuple[str, str]]:
    """Arguments written on the CALL line after the tool's name, in brackets or
    not: search_chunks(query="x", limit=3), or search_chunks query: x; limit: 3.
    A value runs to the next parameter's name, so it may hold commas."""
    rest = value[value.lower().find(name) + len(name):].strip()
    if rest.startswith("(") and ")" in rest:
        rest = rest[1:rest.rfind(")")]
    if not properties or not rest:
        return []
    names = "|".join(re.escape(key) for key in properties)
    spots = list(re.finditer(rf"\b({names})\b[ \t]*[:=]", rest, re.IGNORECASE))
    return [(spot.group(1).lower(),
             rest[spot.end():after.start() if after else len(rest)].strip().rstrip(",;").strip())
            for spot, after in zip(spots, [*spots[1:], None], strict=True)]


def _typed(name: str, value: str, schema: Mapping[str, Any]) -> Any:
    if schema.get("type") == "integer":
        number = re.search(r"-?\d+", value)
        if number is None:
            raise ProtocolError(f"{name} takes a number")
        return int(number.group())
    if schema.get("type") == "array":
        numbers: list[int] = []
        for first, last in PAGE_RUN.findall(value):
            start = int(first)
            stop = min(int(last), start + MAX_RUN - 1) if last and int(last) >= start else start
            numbers.extend(range(start, stop + 1))
        return tuple(dict.fromkeys(numbers))
    return value


def passage_ids(value: str, *, cut_off: bool = False) -> tuple[str, ...]:
    """The passage ids in a value, each once, in order. A run of hex digits too
    short to be an id is one cut short: an error, never a passage dropped, except
    (`cut_off`) the last of more than MAX_INSPECT, ending the value, as a reply cut
    off in a long list ends; the error asks a short list to be copied again."""
    runs = HEX_RUN.findall(value)
    if (cut_off and len(runs) > MAX_INSPECT and not CHUNK_ID_PATTERN.fullmatch(runs[-1])
            and value.rstrip().endswith(runs[-1])):
        runs = runs[:-1]
    ids: list[str] = []
    for run in runs:
        if not CHUNK_ID_PATTERN.fullmatch(run):
            raise ProtocolError(f"passage id {run} is cut short; copy ids whole from the board")
        if run not in ids:
            ids.append(run)
    return tuple(ids)


def _actions(value: str) -> list[CitationDecision]:
    """The decisions on one ACTION line, separated by commas or semicolons. A part
    with neither a marker nor a decision is prose and is skipped; one with only
    one of them, or with more than one of either, cannot be read whole; and a line
    must decide something, unless it says none."""
    decided = []
    for part in re.split(r"[,;]", value):
        markers = [int(bracketed or bare) for bracketed, bare in ACTION_MARKER.findall(part)]
        words = ACTION_DECISION.findall(part)
        if not markers and not words:
            continue
        if len(markers) != 1 or len(words) != 1:
            raise ProtocolError("ACTION: takes one citation's marker and one decision, e.g. "
                                "ACTION: [2] repair; the decisions are keep, repair, drop and "
                                "keep_unverified")
        word = words[0].lower()
        decided.append(CitationDecision(markers[0], "keep_unverified" if "unverified" in word else word))
    if not decided and value.strip(DRESSING + ".:").lower() not in NO_DECISIONS:
        raise ProtocolError("ACTION: takes one citation's marker and one decision, e.g. ACTION: "
                            "[2] repair, or ACTION: none")
    return decided


def _decision(found: Sequence[Line], keys: tuple[str, ...], error: str, *, read_once: bool = True,
              first: bool = False) -> Line:
    """The one decision line among `keys`: a bare line over bulleted ones, which
    a model weighing options writes; with `first`, the first of several bare
    lines. With `read_once`, a line with no value is a heading, not a decision,
    while another line has one, and a decision written twice is read once."""
    decisions = [line for line in found if line.key in keys]
    if read_once:
        if any(line.value for line in decisions):
            decisions = [line for line in decisions if line.value]
        once: dict[tuple[str, str], Line] = {}
        for line in decisions:  # a bare copy over a bulleted one
            held = once.get((line.key, line.value))
            if held is None or (held.bulleted and not line.bulleted):
                once[(line.key, line.value)] = line
        decisions = sorted(once.values(), key=lambda line: line.start)
    bare = [line for line in decisions if not line.bulleted]
    chosen = bare[:1] if first and bare else bare if len(bare) == 1 else decisions
    if len(chosen) != 1:
        raise ProtocolError(f"{error} (this reply had {len(decisions)})")
    return chosen[0]


def _values(found: Sequence[Line], key: str) -> list[str]:
    """A key's values: the bare lines' if any, else the bulleted lines'."""
    bare = [line.value for line in found if line.key == key and not line.bulleted]
    return bare or [line.value for line in found if line.key == key]


def _writer_passages(values: list[str]) -> tuple[str, ...]:
    ids = passage_ids(" ".join(values))
    if ids or all(value.strip(DRESSING + ".").lower() in NO_PASSAGES for value in values):
        return ids
    raise ProtocolError("PASSAGES: takes passage ids from the board; "
                        "leave the line out to give the writer the default passages")


def _attempt(value: str) -> int:
    named = NAMED_ATTEMPT.search(value)
    if named is not None:
        return int(named.group(1))
    numbers = re.findall(r"\d+", value)
    if not numbers:
        raise ProtocolError("FINAL: takes the number of the attempt to return, e.g. FINAL: 2")
    if len(numbers) > 1:
        raise ProtocolError("FINAL: takes one attempt number; write it as FINAL: 2")
    return int(numbers[0])
