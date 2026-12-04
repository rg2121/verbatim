"""The data v2's graphs and the critic pass between them."""

from verbatim.answers import Usage
from verbatim.contracts import (
    Cost,
    Gathered,
)


def test_gathered_names_the_sources_it_holds(matched=None) -> None:
    from verbatim.chunking import Chunk
    from verbatim.corpus import ChunkMatch

    def match(chunk_id: str, arxiv_id: str) -> ChunkMatch:
        chunk = Chunk(
            chunk_id=chunk_id, arxiv_id=arxiv_id, source_url="u", license_url=None,
            source_sha256="s", page_number=1, chunk_index=0, char_start=0,
            char_end=1, text="t", chunker_version="v",
        )
        return ChunkMatch(chunk=chunk, score=1.0, snippet="")

    gathered = Gathered(
        "q", (match("a", "2608.1v1"), match("b", "2608.1v1"), match("c", "2608.2v1")),
        strategy="hybrid",
    )

    assert gathered.chunk_ids == ("a", "b", "c")
    # Papers are deduplicated in order, so a ledger line stays readable.
    assert gathered.paper_ids == ("2608.1v1", "2608.2v1")


def test_a_step_is_costed_as_a_difference_not_a_total() -> None:
    """A run outlives a step, so a step's cost is what it added."""
    usage = Usage()
    usage.record({"prompt_eval_count": 900, "eval_count": 100, "total_duration": 9_000_000_000})
    before = usage.snapshot()
    usage.record({"prompt_eval_count": 10, "eval_count": 5, "total_duration": 1_000_000_000})

    step = usage.since(before)

    assert (step.calls, step.prompt_tokens, step.output_tokens) == (1, 10, 5)
    assert step.seconds == 1.0
    assert Cost(1, 10, 5, 1.0).render() == "1 calls, 15 tokens, 1.0s"
