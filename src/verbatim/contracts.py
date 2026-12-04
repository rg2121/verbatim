"""The data v2's graphs and the critic pass between them: the passages gathered
for a question, a step's cost, a run's budget, and a critique of a section.
"""

from __future__ import annotations

from dataclasses import dataclass

from verbatim.corpus import ChunkMatch


@dataclass(frozen=True)
class Gathered:
    """Passages for one question, and how they were found."""

    question: str
    matches: tuple[ChunkMatch, ...]
    strategy: str

    @property
    def chunk_ids(self) -> tuple[str, ...]:
        return tuple(match.chunk.chunk_id for match in self.matches)

    @property
    def paper_ids(self) -> tuple[str, ...]:
        return tuple(dict.fromkeys(match.chunk.arxiv_id for match in self.matches))


@dataclass(frozen=True)
class Cost:
    """What one step spent. A run outlives a step, so this is a difference."""

    calls: int = 0
    tokens_in: int = 0
    tokens_out: int = 0
    seconds: float = 0.0

    @property
    def tokens(self) -> int:
        return self.tokens_in + self.tokens_out

    def render(self) -> str:
        return f"{self.calls} calls, {self.tokens:,} tokens, {self.seconds:.1f}s"


@dataclass(frozen=True)
class Budget:
    """A ceiling for a whole run. None means unbounded, the default.

    `max_calls` counts model calls. v2 splits calls and tokens between branches
    from its ledger and makes `max_seconds` one deadline
    (agents.runtime.Deadline.for_budget).
    """

    max_tokens: int | None = None
    max_seconds: float | None = None
    max_attempts: int | None = None
    max_calls: int | None = None


@dataclass(frozen=True)
class Critique:
    """What is missing or unsupported in a written section.

    Every field is counted or checked against the passages, never a model's
    opinion: `unsupported` sentences carry no citation, `unaddressed` subjects
    appear in no passage, and `conflicts` are retrieved passages a model
    flagged as disagreeing.
    """

    supported: tuple[str, ...] = ()
    unsupported: tuple[str, ...] = ()
    unaddressed: tuple[str, ...] = ()
    conflicts: tuple[tuple[str, str], ...] = ()
    action: str = "accept"

    @property
    def clean(self) -> bool:
        return not (self.unsupported or self.unaddressed or self.conflicts)

