"""Shared builders for tests that need a populated corpus."""

from __future__ import annotations

from collections.abc import Iterator
from contextlib import contextmanager
from pathlib import Path
import threading
from typing import Any

from verbatim.arxiv import Paper
from verbatim.chunking import extract_pdf_chunks
from verbatim.corpus import CorpusStore
from verbatim.downloads import DownloadedPaper, file_sha256


def paper(arxiv_id: str, *, updated: str = "2026-08-08T10:00:00Z") -> Paper:
    return Paper(
        arxiv_id=arxiv_id,
        title=f"Paper {arxiv_id}",
        summary="A test abstract.",
        authors=["Ada Lovelace"],
        categories=["physics.gen-ph"],
        published="2026-08-01T10:00:00Z",
        updated=updated,
        source_url=f"https://arxiv.org/abs/{arxiv_id}",
        pdf_url=f"https://arxiv.org/pdf/{arxiv_id}",
        license_url=None,
    )


def downloaded(tmp_path: Path, arxiv_id: str) -> DownloadedPaper:
    pdf = tmp_path / f"{arxiv_id.replace('/', '-')}.pdf"
    pdf.write_bytes(f"%PDF-1.7 {arxiv_id}\n%%EOF\n".encode())
    return DownloadedPaper(
        arxiv_id=arxiv_id,
        source_url=f"https://arxiv.org/abs/{arxiv_id}",
        pdf_url=f"https://arxiv.org/pdf/{arxiv_id}",
        license_url=None,
        local_path=str(pdf),
        sha256=file_sha256(pdf),
        byte_count=pdf.stat().st_size,
    )


def chunked_corpus(tmp_path: Path, pages_by_paper: dict[str, list[str]]) -> CorpusStore:
    """Open a corpus already populated with papers, PDFs, and chunks."""
    corpus = CorpusStore(tmp_path / "corpus.db")
    for arxiv_id, pages in pages_by_paper.items():
        record = downloaded(tmp_path, arxiv_id)
        corpus.upsert_papers([paper(arxiv_id)])
        corpus.record_downloads([record])
        corpus.record_chunks(
            extract_pdf_chunks([record], extract_pages=lambda _, captured=pages: captured)
        )
    return corpus


def store_paper(corpus: CorpusStore, tmp_path: Path, arxiv_id: str) -> DownloadedPaper:
    """Store one paper and its PDF, so it is eligible for HTML fetching."""
    record = downloaded(tmp_path, arxiv_id)
    corpus.upsert_papers([paper(arxiv_id)])
    corpus.record_downloads([record])
    return record


def titled_paper(arxiv_id: str, title: str) -> Paper:
    """A paper whose title matters to the test, unlike paper()'s placeholder."""
    return Paper(
        arxiv_id=arxiv_id,
        title=title,
        summary="A test abstract.",
        authors=["Ada Lovelace"],
        categories=["cs.LG"],
        published="2026-08-01T10:00:00Z",
        updated="2026-08-08T10:00:00Z",
        source_url=f"https://arxiv.org/abs/{arxiv_id}",
        pdf_url=f"https://arxiv.org/pdf/{arxiv_id}",
        license_url=None,
    )


def corpus_with(
    tmp_path: Path, papers: dict[str, tuple[str, list[str]]]
) -> CorpusStore:
    """A corpus of titled papers with chunked pages, for title and graph tests."""
    corpus = CorpusStore(tmp_path / "corpus.db")
    for arxiv_id, (title, pages) in papers.items():
        corpus.upsert_papers([titled_paper(arxiv_id, title)])
        if pages:
            record = downloaded(tmp_path, arxiv_id)
            corpus.record_downloads([record])
            corpus.record_chunks(
                extract_pdf_chunks([record], extract_pages=lambda _, captured=pages: captured)
            )
    return corpus


@contextmanager
def held_elsewhere(saver: Any, thread_id: str) -> Iterator[None]:
    """A run held as another process holds it: from a thread of its own, until the
    block ends. A hold is the holder's alone, so a second thread is as far off as a
    second process."""
    from verbatim.agents.runtime import holding

    taken, release, failed = threading.Event(), threading.Event(), []

    def hold() -> None:
        try:
            with holding(saver, thread_id):
                taken.set()
                release.wait(60)
        except BaseException as error:  # noqa: BLE001 - handed to the test
            failed.append(error)
            taken.set()

    holder = threading.Thread(target=hold, daemon=True)
    holder.start()
    taken.wait(30)
    if failed:
        raise failed[0]
    try:
        yield
    finally:
        release.set()
        holder.join(30)

