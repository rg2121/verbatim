
from verbatim import config


from verbatim.answers import Answer
from verbatim.citations import Citation
from verbatim.quotations import QuotationProblem
from verbatim.report import (
    Report,
    ReportSection,
    plan_sections,
    render_markdown,
)



def test_plan_sections_parses_lines_and_survives_a_dead_model() -> None:
    planned = plan_sections(
        lambda system, user: "1. What is flux?\n- How does charge move?\n",
        "electromagnetism",
    )
    assert planned == ["What is flux?", "How does charge move?"]

    def broken(system: str, user: str) -> str:
        raise RuntimeError("model unreachable")

    assert plan_sections(broken, "electromagnetism") == ["electromagnetism"]


def test_a_section_that_starts_with_a_number_keeps_it() -> None:
    """A list marker is a number followed by '.' or ')'; '3D' and '4-bit' are not."""
    planned = plan_sections(
        lambda system, user: (
            "1. 3D Gaussian splatting for scene reconstruction\n"
            "2) 4-bit quantization of language models\n"
            "- 2024 results on retrieval augmentation\n"
            "* 1.58-bit ternary weights\n"
        ),
        "efficient models",
    )
    assert planned == [
        "3D Gaussian splatting for scene reconstruction",
        "4-bit quantization of language models",
        "2024 results on retrieval augmentation",
        "1.58-bit ternary weights",
    ]


def citation(chunk_id: str, arxiv_id: str) -> Citation:
    return Citation(
        arxiv_id=arxiv_id, base_arxiv_id=arxiv_id.split("v")[0], version=1,
        title=f"Paper {arxiv_id}", authors=["Ada Lovelace"], page_number=1,
        char_start=0, char_end=10, quoted_text="quoted", chunk_id=chunk_id,
        source_sha256="s", source_url=f"https://arxiv.org/abs/{arxiv_id}",
        license_url=None, retrieved_at="2026-09-01T00:00:00Z",
    )


def report_with_shared_citation() -> Report:
    first = ReportSection(
        heading="What is flux?",
        answer=Answer(
            question="What is flux?", text="Flux threads rings [1].",
            citations=[citation("chunk-a", "2608.11111v1")], rejected=[],
        ),
    )
    second = ReportSection(
        heading="How does charge move?",
        answer=Answer(
            question="How does charge move?",
            text="Charge moves [1] while flux threads [2].",
            citations=[
                citation("chunk-b", "2608.22222v1"),
                citation("chunk-a", "2608.11111v1"),
            ],
            rejected=[],
        ),
    )
    return Report(topic="electromagnetism", sections=[first, second], generated_at="2026-09-01")


def test_render_markdown_numbers_one_bibliography_across_sections() -> None:
    markdown = render_markdown(report_with_shared_citation())

    # The second section's [1] is globally [2], and its [2] is the first
    # section's citation, printed once.
    assert "Flux threads rings [1]." in markdown
    assert "Charge moves [2] while flux threads [1]." in markdown
    assert markdown.count("## References") == 1
    assert markdown.count("arXiv:2608.11111v1") == 1
    assert "[1] Lovelace" in markdown and "[2] Lovelace" in markdown


def test_render_markdown_carries_the_subject_warning_per_section() -> None:
    drifted = ReportSection(
        heading="What is flux?",
        answer=Answer(question="What is flux?", text="…", citations=[], rejected=[]),
        subject="tensor slicing libraries",
        subject_closeness=0.31,
    )
    fine = ReportSection(
        heading="How does charge move?",
        answer=Answer(question="How does charge move?", text="…", citations=[], rejected=[]),
        subject="charge transport",
        subject_closeness=0.92,
    )
    markdown = render_markdown(
        Report(topic="t", sections=[drifted, fine], generated_at="2026-09-01")
    )

    assert "tensor slicing libraries" in markdown
    assert "0.31 similarity" in markdown
    assert "charge transport" not in markdown  # no warning above the threshold


def test_the_review_says_what_was_checked(monkeypatch) -> None:
    """It claimed every quotation was verified while only the citation lines were."""
    monkeypatch.setattr(config, "CHECK_QUOTATIONS", True)
    checked = render_markdown(report_with_shared_citation())
    monkeypatch.setattr(config, "CHECK_QUOTATIONS", False)
    unchecked = render_markdown(report_with_shared_citation())

    assert "Every quotation was checked word for word against the passages cited" in checked
    assert "lost their quotation marks" in checked
    assert "Every cited quote was checked word for word against its passage" in unchecked
    assert "quotation marks" not in unchecked
    assert "character-for-character" not in checked + unchecked


def test_a_section_says_when_its_quotation_marks_were_changed() -> None:
    section = ReportSection(
        heading="What is flux?",
        answer=Answer(
            question="What is flux?", text="Flux threads rings [1].",
            citations=[citation("chunk-a", "2608.11111v1")], rejected=[],
            quotation_problems=[
                QuotationProblem(quote="threads every ring it meets", marker=1, found_in=None),
                QuotationProblem(quote="decohere quickly at higher temperatures", marker=1, found_in=2),
            ],
        ),
    )

    markdown = render_markdown(Report(topic="flux", sections=[section], generated_at="2026-11-06"))

    assert "1 quoted phrase(s) in this section were not word for word in a cited passage" in markdown
    assert "1 quoted phrase(s) in this section come from a different source than their marker names" in markdown


def test_merging_the_references_leaves_a_quoted_reference_number_alone() -> None:
    """Sections are renumbered into one bibliography, and that pass rewrote quoted text too."""
    first = ReportSection(
        heading="What is flux?",
        answer=Answer(question="What is flux?", text="Flux threads rings [1].",
                      citations=[citation("chunk-a", "2608.11111v1")], rejected=[]),
    )
    second = ReportSection(
        heading="What fails?",
        answer=Answer(question="What fails?",
                      text='As they put it, "the method of [1] fails at every scale" [1].',
                      citations=[citation("chunk-b", "2608.22222v1")], rejected=[]),
    )

    markdown = render_markdown(Report(topic="flux", sections=[first, second], generated_at="2026-11-06"))

    assert '"the method of [1] fails at every scale" [2].' in markdown
