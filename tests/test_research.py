"""Answering a compound question in parts."""

import pytest

from verbatim.research import MAX_PARTS, gather_for_parts, plan_subquestions


def reply(text: str):
    return lambda system, user: text


def test_a_compound_question_is_split_into_its_parts() -> None:
    parts = plan_subquestions(
        reply("what does MOND predict in clusters\nwhat does dark matter predict"),
        "how do MOND and dark matter differ in galaxy clusters?",
    )

    assert parts == [
        "what does MOND predict in clusters",
        "what does dark matter predict",
    ]


def test_a_single_subject_question_is_left_alone() -> None:
    """Splitting one that needs no splitting buys three mediocre retrievals."""
    assert plan_subquestions(reply("what is entropy?"), "what is entropy?") == [
        "what is entropy?"
    ]


def test_planning_failure_falls_back_to_the_question_asked() -> None:
    def broken(system: str, user: str) -> str:
        raise RuntimeError("Cannot reach Ollama")

    assert plan_subquestions(broken, "what is entropy?") == ["what is entropy?"]
    assert plan_subquestions(reply("  \n  "), "what is entropy?") == ["what is entropy?"]


def test_a_runaway_plan_is_capped() -> None:
    parts = plan_subquestions(reply("\n".join(f"part {n}" for n in range(20))), "q")

    assert len(parts) <= MAX_PARTS


def test_repeated_parts_are_not_retrieved_for_twice() -> None:
    parts = plan_subquestions(reply("what is entropy\nWhat is  entropy\nother"), "q")

    assert parts == ["what is entropy", "other"]


def test_every_part_keeps_its_share_of_the_passages(tmp_path) -> None:
    """Fusing lets the better-matching half crowd the other out entirely."""
    from helpers import chunked_corpus

    with chunked_corpus(
        tmp_path,
        {
            "2608.11111v1": ["MOND explains cluster dynamics without dark matter."],
            "2608.22222v1": ["Dark matter haloes dominate cluster mass profiles."],
        },
    ) as corpus:
        matches = gather_for_parts(
            corpus,
            _KeywordOnly(corpus),
            ["MOND clusters", "dark matter haloes"],
            per_part=2,
        )

    assert {m.chunk.arxiv_id for m in matches} == {"2608.11111v1", "2608.22222v1"}


class _KeywordOnly:
    """An embedder stand-in whose vector leg returns nothing."""

    def __init__(self, corpus) -> None:
        from verbatim.corpus import EmbeddingModel

        self.model = EmbeddingModel(
            model_id="stub", dimensions=4, normalized=True, revision="v0"
        )

    def embed_passages(self, texts):
        return [[0.0, 0.0, 0.0, 0.0] for _ in texts]

    def embed_query(self, text):
        return [0.0, 0.0, 0.0, 0.0]


def test_max_parts_must_be_at_least_one() -> None:
    with pytest.raises(ValueError, match="at least 1"):
        plan_subquestions(reply("x"), "q", max_parts=0)
