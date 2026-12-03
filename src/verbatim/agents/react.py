"""ReAct agents: a specialist that calls one tool a turn until it is done.

build_agent(spec) compiles a subgraph of two nodes. `think` is a model call through
Metered whose reply is a CALL or a DONE line (protocol.parse_step), sent back once
if it cannot be used. `act` runs the call through the toolbox on the scope (I11)
and shows the result back marked as data (I7); a tool that refuses its arguments
answers with the error, as v1's tool agent does. Passages a tool returns go on
the board with how they were found, and every model and tool call is a ledger
step (I5). An agent stops when it is done, or when the run's limits refuse its
next call; one that has made its last tool call gets one more turn, to say DONE.
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
import json
import time
from typing import Annotated, Any, Literal, TypedDict

from langgraph.graph import END, START, StateGraph
from langgraph.runtime import Runtime
from langgraph.types import Command

from verbatim.agents import toolbox
from verbatim.agents.protocol import ProtocolError, ask_twice, parse_step
from verbatim.agents.runtime import Metered, OutOfBudget, position, require_checkpointable
from verbatim.agents.state import (
    Allowance,
    Done,
    Evidence,
    Found,
    Step,
    ToolCall,
    Turn,
    keyed_append,
    ledger_append,
    merge_evidence,
)
from verbatim.contracts import Cost
from verbatim.tools import TOOL_SCHEMAS

DONE, STEP_CAP, BUDGET, PROTOCOL = "done", "step cap", "budget", "protocol failure"
SHOWN_PASSAGES, RECORD_CHARACTERS = 8, 1200


@dataclass(frozen=True)
class AgentSpec:
    """One ReAct agent: its name, the model role it calls, its prompt, the tools
    it may call, its step cap, the stance of what it finds, which of the Lead's
    lines is its task (a researcher's BRIEF, a skeptic's CLAIM), and the prompt
    of its last turn, which only reports (its own prompt when empty)."""

    name: str
    role: str
    system: str
    tools: tuple[str, ...]
    max_steps: int = 4
    stance: str = "direct"
    brief_from: Literal["briefs", "claims"] = "briefs"
    last_turn: str = ""


class AgentState(TypedDict, total=False):
    question: str
    brief: str
    known: str  # what is on the board already, as the agent starts
    at: list[int | str]  # the wrapper's position, which every key in here starts with
    allowance: Allowance
    turns: Annotated[list[Turn], keyed_append]
    pending: ToolCall | None
    board: Annotated[list[Evidence], merge_evidence]
    ledger: Annotated[list[Step], ledger_append]
    note: str
    status: str


def build_agent(spec: AgentSpec) -> Any:
    """The agent's subgraph; its context is the run's (ask_graph.Deps)."""
    schemas = {schema["name"]: schema for schema in TOOL_SCHEMAS if schema["name"] in spec.tools}

    def think(state: AgentState, runtime: Runtime[Any]) -> Command:
        deps = runtime.context
        last = len(state.get("turns", [])) >= spec.max_steps  # its calls are spent: DONE only

        def read(reply: str) -> ToolCall | Done:
            action = parse_step(reply, schemas)
            if last and isinstance(action, ToolCall):
                raise ProtocolError(f"you have made your {spec.max_steps} tool calls: reply with "
                                    "DONE: and what you found")
            return action

        meter = Metered(deps.model.for_role(spec.role), state["allowance"], deps.deadline, spec.name,
                        position(state["at"]), state.get("ledger", []), deps.sink)
        try:
            system = spec.last_turn if last and spec.last_turn else spec.system
            action, _ = ask_twice(meter.complete_text, system, view(spec, schemas, state), read)
        except OutOfBudget as stop:
            return Command(goto=END, update={"ledger": meter.steps, "status": BUDGET, "note": str(stop)})
        update: dict[str, Any] = {"ledger": meter.steps}
        if action is None and last:  # what it found is on the board; only its word is missing
            return Command(goto=END, update={**update, "status": STEP_CAP, "note": (
                f"it made its {spec.max_steps} tool calls and could not say what it found")})
        if action is None:
            return Command(goto=END, update={**update, "status": PROTOCOL})
        if isinstance(action, Done):
            return Command(goto=END, update={**update, "status": DONE, "note": action.note})
        return Command(goto="act", update={**update, "pending": action})

    def act(state: AgentState, runtime: Runtime[Any]) -> Command:
        deps = runtime.context
        call = state["pending"]
        assert call is not None
        arguments = dict(call.arguments)
        started = time.perf_counter()
        try:
            result = toolbox.call(call.tool, arguments, deps.scope, deps.embedder, deps.retrieval)
        except (ValueError, TypeError) as error:
            result = {"error": str(error)}
        step = Step(key=(*position(state["at"]), 0), kind="tool", name=call.tool,
                    cost=Cost(seconds=time.perf_counter() - started))
        if deps.sink is not None:
            deps.sink.append(step)
        query = str(arguments.get("query") or f"{call.tool} {json.dumps(arguments, default=str)}")
        round_ = int(state["at"][0]) if state["at"] else 0
        found = [Evidence(row["chunk_id"], row["arxiv_id"], (Found(
            round=round_, task=state["brief"], query=query, rank=rank, agent=spec.name,
            stance=spec.stance),)) for rank, row in enumerate(passages_in(result), start=1)]
        turn = Turn(number=len(state.get("turns", [])) + 1, call=call, shown=render(result))
        return Command(goto="think", update={"turns": [turn], "board": found, "ledger": [step],
                                             "pending": None})

    require_checkpointable(AgentState)
    graph = StateGraph(AgentState)
    graph.add_node("think", think, destinations=("act", END))
    graph.add_node("act", act, destinations=("think",))
    graph.add_edge(START, "think")
    return graph.compile()


def passages_in(result: Any) -> list[Mapping[str, Any]]:
    """The passages a tool returned: search_chunks' rows, or read_pages' passages."""
    rows = result.get("passages", []) if isinstance(result, dict) else result
    return [row for row in rows or [] if isinstance(row, dict) and "chunk_id" in row]


def render(result: Any) -> str:
    """A tool's result as the agent reads it, paper text marked as data (I7):
    passages as short excerpts, catalogue records compactly, as v1's tool agent
    sends them, and an error as an error."""
    if isinstance(result, dict) and "error" in result:
        return f"error: {result['error']}"
    rows = passages_in(result)
    if rows:
        shown = [toolbox.as_data("passage", toolbox.excerpt(row["text"]), id=row["chunk_id"],
                                 paper=row["arxiv_id"], page=row.get("page", row.get("position")))
                 for row in rows[:SHOWN_PASSAGES]]
        more = f", the first {SHOWN_PASSAGES} shown" if len(rows) > SHOWN_PASSAGES else ""
        return f"{len(rows)} passages{more}:\n" + "\n".join(shown)
    if not result:
        return "nothing found"
    return toolbox.as_data("data", json.dumps(result, default=str)[:RECORD_CHARACTERS])


def view(spec: AgentSpec, schemas: Mapping[str, Mapping[str, Any]], state: AgentState) -> str:
    """What the agent reads each turn: its task, what the board holds already, its
    tools with the arguments each needs, and each call it made, written as a call
    is written, with what came back."""
    shown = [f"QUESTION: {state['question']}", f"YOUR TASK: {state['brief']}",
             f"ALREADY ON THE BOARD: {state.get('known') or 'nothing yet'}", "", "YOUR TOOLS:"]
    for name, schema in schemas.items():
        parameters = schema.get("parameters", {})
        needed = [key for key in parameters.get("properties", {}) if key in parameters.get("required", ())]
        optional = [key for key in parameters.get("properties", {}) if key not in needed]
        listed = "; ".join(part for part in (", ".join(needed),
                                             "optional: " + ", ".join(optional) if optional else "") if part)
        shown.append(f"- {name}({listed}): {schema['description']}")
    turns = state.get("turns", [])
    shown += ["", "WHAT YOU HAVE DONE:" if turns else "WHAT YOU HAVE DONE: nothing yet"]
    for turn in turns:
        shown += [f"{turn.number}. You called:", f"CALL: {turn.call.tool}",
                  *(f"{key}: {_written(value)}" for key, value in turn.call.arguments),
                  "It returned:", turn.shown]
    left = spec.max_steps - len(turns)
    shown += ["", f"TOOL CALLS LEFT: {left}"]
    shown.append("Reply with exactly one decision: CALL: <tool>, then one line per argument; "
                 "or DONE: <what you found, for the lead>." if left > 0 else
                 "Reply with DONE: and what you found, for the lead.")
    return "\n".join(shown)


def _written(value: Any) -> str:
    """An argument as the agent writes it: pages as 2, 3."""
    return ", ".join(str(item) for item in value) if isinstance(value, (list, tuple)) else str(value)
