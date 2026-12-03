"""Claims of absence, and the agent paid to destroy them."""

from __future__ import annotations

from pathlib import Path

import pytest

from verbatim.gaps import (
    MIN_PAPERS,
    MIN_QUERIES,
    REFUTED,
    STANDS,
    UNPROVEN,
    Effort,
    Gap,
    checkable,
    falsify,
    propose_gaps,
)

from helpers import corpus_with
from verbatim.corpus import EmbeddingModel
from verbatim.embedding import embed_pending


class StubEmbedder:
    """Text is close to text that shares its subject word, flux or charge."""

    def __init__(self) -> None:
        self.model = EmbeddingModel(model_id="stub", dimensions=3, normalized=True, revision="v0")

    def _vector(self, text: str) -> list[float]:
        lowered = text.lower()
        raw = [float("flux" in lowered), float("charge" in lowered), 0.0]
        norm = sum(v * v for v in raw) ** 0.5 or 1.0
        return [v / norm for v in raw]

    def embed_passages(self, texts):
        return [self._vector(t) for t in texts]

    def embed_query(self, text):
        return self._vector(text)


def flux_corpus(tmp_path: Path):
    corpus = corpus_with(
        tmp_path,
        {
            "2608.11111v1": ("Flux Paper", ["Magnetic flux threads the ring."]),
            "2608.22222v1": ("Charge Paper", ["Charge moves along the wire."]),
        },
    )
    embed_pending(corpus, StubEmbedder())
    return corpus


def cite(chunk_id: str, quote: str) -> dict:
    return {
        "relevant": True,
        "answer": "Claim [1].",
        "citations": [{"marker": 1, "chunk_id": chunk_id, "quoted_text": quote}],
    }


@pytest.mark.parametrize(
    "claim, ok",
    [
        ("no paper evaluates sparse attention on multilingual retrieval", True),
        ("nothing here measures the energy cost of speculative decoding", True),
        # Unfalsifiable: no single paper can disprove any of these, so they
        # would survive every attempt and be reported as confirmed absence.
        ("evaluation of long-context models is under-explored", False),
        ("more work is needed on tokenizer design", False),
        ("this remains an open question", False),
        ("these passages do not cover evaluation", False),
        ("gaps exist", False),
    ],
)
def test_a_gap_must_be_something_one_paper_could_disprove(claim: str, ok: bool) -> None:
    """The filter that matters most."""
    assert checkable(claim) is ok


def test_the_gap_check_is_not_the_question_check(caplog) -> None:
    """"Nothing here measures X" is right for a gap and wrong for a question."""
    from verbatim.distill import standalone

    claim = "nothing here measures the energy cost of speculative decoding"

    assert standalone(claim) is False  # the question rule rejects it
    assert checkable(claim) is True    # the gap rule keeps it


def test_a_lazy_falsifier_cannot_confirm_a_gap(tmp_path: Path) -> None:
    """The referee is arithmetic, and this is why it exists."""
    class Lazy:
        """Writes a single query and finds nothing to cite."""

        def complete(self, system, user, schema):
            return {"answer": "The passages do not say.", "citations": []}

        def judge(self, system, user):
            return "flux"

    def one_query(system, user):
        return "QUERY: flux\n"

    with flux_corpus(tmp_path) as corpus:
        finding = falsify(
            corpus, StubEmbedder(), Lazy(), one_query,
            Gap(topic="flux", claim="no paper measures flux in cold rings"),
        )

    assert finding.verdict == UNPROVEN
    assert len(finding.effort.queries) < MIN_QUERIES
    assert "did not try hard enough" in finding.reason


def test_a_refutation_has_to_be_a_verified_quote(tmp_path: Path) -> None:
    """A refutation must be a verified quote, not a claim to have found one."""
    with flux_corpus(tmp_path) as corpus:
        chunk = next(c for c in list(corpus.iter_chunks()) if c.arxiv_id == "2608.11111v1")

        class Invents:
            def complete(self, system, user, schema):
                return cite(chunk.chunk_id, "words that are not in any passage")

            def judge(self, system, user):
                return "flux"

        class Quotes:
            def complete(self, system, user, schema):
                return cite(chunk.chunk_id, "Magnetic flux threads the ring.")

            def judge(self, system, user):
                return "flux"

        def four_queries(system, user):
            return "".join(
                f"QUERY: flux {n}\n" for n in ("ring", "thread", "magnet", "charge")
            )

        gap = Gap(topic="flux", claim="no paper measures flux in cold rings")
        invented = falsify(corpus, StubEmbedder(), Invents(), four_queries, gap)
        genuine = falsify(corpus, StubEmbedder(), Quotes(), four_queries, gap)

    # The invented quote fails verification, so it refutes nothing.
    assert invented.verdict != REFUTED
    assert genuine.verdict == REFUTED
    assert genuine.citation is not None
    assert genuine.citation.arxiv_id == "2608.11111v1"


def test_a_falsifier_is_not_sent_back_to_find_a_quote(tmp_path: Path, monkeypatch) -> None:
    """A repair could talk a failed quote into a refutation the search never found."""
    from verbatim import config

    monkeypatch.setattr(config, "REFLECT", True)
    with flux_corpus(tmp_path) as corpus:
        chunk = next(c for c in list(corpus.iter_chunks()) if c.arxiv_id == "2608.11111v1")

        class Repairable:
            revised = 0

            def complete(self, system, user, schema):
                return cite(chunk.chunk_id, "Magnetic flux threads every ring.")

            def judge(self, system, user):
                return "flux"

            def revise(self, system, user, schema):
                self.revised += 1
                return cite(chunk.chunk_id, "Magnetic flux threads the ring.")

        def four_queries(system, user):
            return "".join(
                f"QUERY: flux {n}\n" for n in ("ring", "thread", "magnet", "charge")
            )

        falsifier = Repairable()
        gap = Gap(topic="flux", claim="no paper measures flux in cold rings")
        finding = falsify(corpus, StubEmbedder(), falsifier, four_queries, gap)

    assert falsifier.revised == 0
    assert finding.verdict != REFUTED


def test_effort_is_counted_not_judged() -> None:
    """Whether an attempt was genuine is arithmetic, by contract."""
    thin = Effort(queries=("a", "b"), papers=tuple(f"p{n}" for n in range(20)),
                  passages=40)
    narrow = Effort(queries=("a", "b", "c", "d"), papers=("p1",), passages=3)
    real = Effort(queries=tuple("abcd"), papers=tuple(f"p{n}" for n in range(MIN_PAPERS)),
                  passages=30)

    assert thin.genuine is False     # too few queries
    assert narrow.genuine is False   # too few papers reached
    assert real.genuine is True


def test_a_hidden_paper_is_out_of_the_falsifiers_reach(tmp_path: Path) -> None:
    """How a gap with a known answer is planted, without deleting anything."""
    with flux_corpus(tmp_path) as corpus:
        chunk = next(c for c in list(corpus.iter_chunks()) if c.arxiv_id == "2608.11111v1")

        class Quotes:
            def complete(self, system, user, schema):
                return cite(chunk.chunk_id, "Magnetic flux threads the ring.")

            def judge(self, system, user):
                return "flux"

        def four_queries(system, user):
            return "".join(f"QUERY: flux {n}\n" for n in ("ring", "a", "b", "c"))

        gap = Gap(topic="flux", claim="no paper measures flux threading a ring")
        visible = falsify(corpus, StubEmbedder(), Quotes(), four_queries, gap)
        planted = falsify(
            corpus, StubEmbedder(), Quotes(), four_queries, gap,
            hidden=["2608.11111v1"],
        )

    assert visible.verdict == REFUTED
    # With the paper hidden the Falsifier cannot reach it, so it cannot cite it.
    assert "2608.11111v1" not in planted.effort.papers
    assert planted.verdict != REFUTED


def test_the_prospector_reports_what_it_rejected(tmp_path: Path) -> None:
    """The rejection rate is the signal that the instruction is followed."""
    def proposes(system, user):
        return (
            "GAP: no paper measures flux in superconducting rings below one kelvin\n"
            "GAP: more work is needed on flux\n"
            "GAP: this remains an open question\n"
        )

    with flux_corpus(tmp_path) as corpus:
        gaps, rejected = propose_gaps(corpus, StubEmbedder(), proposes, "flux")

    assert [g.claim for g in gaps] == [
        "no paper measures flux in superconducting rings below one kelvin"
    ]
    assert len(rejected) == 2


def test_a_verdict_does_not_claim_more_than_it_established(tmp_path: Path) -> None:
    """The quote check proves the words are there, not that they answer."""
    from verbatim.gaps import Effort, Finding, render

    stands = Finding(
        gap=Gap(topic="t", claim="no paper measures flux in cold rings"),
        verdict=STANDS,
        effort=Effort(queries=tuple("abcd"), papers=tuple(f"p{n}" for n in range(9)),
                      passages=20),
        reason="survived a bounded adversarial search - which is not the same as "
               "proof of absence",
    )

    text = render([stands], rejected=[])

    assert "adversarial search" in text
    assert "not" in text and "proof" in text
    # The claim the verification cannot support must not appear anywhere.
    assert "does not exist" not in text
    assert "proof the literature lacks it" in text
