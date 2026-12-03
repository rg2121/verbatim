"""Command-line entry point."""

from __future__ import annotations

import argparse
from collections.abc import Callable, Sequence
import hashlib
import itertools
import json
from pathlib import Path
import sqlite3
import sys
import time
from typing import Any

from verbatim import config
from verbatim.agents.contract import ABSTAINED, ERROR, marking
from verbatim.agents.state import Step
from verbatim.answers import (
    Answer,
    OllamaCompletion,
    RoleCompletion,
    answer_from_matches,
)
from verbatim.arxiv import (
    MAX_IDS_PER_REQUEST,
    fetch_license,
    fetch_metadata,
    fetch_papers_by_id,
    license_class,
)
from verbatim.chunking import (
    chunker_fingerprint,
    extract_pdf_chunks,
    extract_plain_pages_from_pdf,
    normalize_page_text,
)
from verbatim.citations import render_bibliography, render_locator
from verbatim.contracts import Cost
from verbatim.corpus import ChunkMatch, CorpusStore, PaperFilter
from verbatim.downloads import DownloadedPaper, DownloadReport, download_papers
from verbatim.embedding import FastEmbedEmbedder, embed_pending, embed_pending_papers
from verbatim.evaluation import (
    describe_case_mix,
    evaluate,
    evaluate_compound,
    render_compound_report,
    render_report,
)
from verbatim.evidence import describe_evidence
from verbatim.html_source import (
    MIN_COMPLETENESS,
    HtmlSource,
    completeness,
    extract_html_chunks,
    fetch_html,
    html_url_for,
    parse_html_sections,
)
from verbatim.logs import configure_logging
from verbatim.pipeline import (
    MAX_ROUNDS,
    PRUNE_STAGE,
    STAGES,
    render_left,
    render_rounds,
    run_pipeline,
)
from verbatim.references import references_from_file
from verbatim.reranking import RERANKERS, default_reranker, rerank, shared_reranker
from verbatim.retrieval import default_search_options, hybrid_search, vector_search
from verbatim.runs import ToolCallLog, record_run, recent_runs, render_runs
from verbatim.sampling import export_sample
from verbatim.storage import (
    load_download_manifest,
    load_papers,
    save_chunks,
    save_download_manifest,
    save_papers,
)
from verbatim.harvest import SUBJECTS, format_harvest_report, harvest_subject
from verbatim.sync import format_sync_report, sync_category
from verbatim.vectors import SqlitePaperIndex, SqliteVecIndex


def main() -> None:
    """Entry point: report expected failures as messages, not tracebacks."""
    configure_logging()
    try:
        run()
    except (RuntimeError, ValueError, OSError) as error:
        raise SystemExit(f"error: {error}") from error
    except sqlite3.DatabaseError as error:
        # The base class is a damaged file, OperationalError one that cannot be
        # opened or written. The other kinds are our bugs and keep their traceback.
        if type(error) in (sqlite3.DatabaseError, sqlite3.OperationalError):
            raise SystemExit(f"error: database: {error}") from error
        raise
    except KeyboardInterrupt:
        raise SystemExit("interrupted") from None


AUTHORED_HEADER = """\
# Held-out cases written by `verbatim author-cases` from each paper's title and
# abstract only; no retrieval ran against any question before this file was
# committed. Papers: current, 25-90 body passages, none named by another key,
# taken at a fixed stride per primary category. Questions sharing a 5-word run
# with their abstract were rejected. There are no unanswerable cases: those need
# the corpus inspected, which blind authoring forbids.
"""


# Every committed key; `author-cases` never writes about a paper these name.
SCORED_KEYS = (
    Path("evals/retrieval.jsonl"),
    Path("evals/heldout.jsonl"),
    Path("evals/heldout-generated.jsonl"),
    Path("evals/heldout-generated-2.jsonl"),
    Path("evals/gate.jsonl"),
    Path("evals/breadth/questions.jsonl"),
    Path("evals/conversational.jsonl"),
)


# Help text shared by `search` and `ask`.
NO_GRAPH_HELP = (
    "Skip the citation-graph leg. On by default; it only fires on "
    "definition-shaped questions such as \"what is the Adam optimizer\""
)
USE_COMPARE_HELP = (
    "On comparison-shaped questions, also retrieve from papers whose titles "
    "match. Off by default: its effect on single-paper questions is unmeasured"
)
NO_RERANK_HELP = (
    "Skip the reranker. On by default, it reorders the top passages only where "
    "keyword and vector search disagree on the top paper, never on a "
    "definition-shaped question; VERBATIM_RERANKER=off skips it everywhere"
)


CONVERSATION_HEADER = """\
# Two-turn cases written by `verbatim author-cases --conversational` from each
# paper's title and abstract only; no retrieval ran against them before this
# file was committed. Each row is an opening question and a follow-up that
# refers back without naming the subject; the same paper answers both.
#
# NOT YET SCORED. Commit this file before running any arm against it.
"""


BREADTH_HEADER = """\
# Breadth questions written under evals/breadth/PROTOCOL.md, each from the
# titles and abstracts of two papers joined by a citation, named as
# require_papers. No retrieval ran against them before this file was committed.
#
# NOT YET RUN. Commit this file before running any arm against it.
"""


def build_parser() -> argparse.ArgumentParser:
    """Every command and its flags; evals/v2_arms.py reads `ask`'s defaults here."""
    parser = argparse.ArgumentParser(
        description="A citation-checked literature assistant over a local arXiv corpus."
    )
    subparsers = parser.add_subparsers(dest="command", required=True)
    fetch_parser = subparsers.add_parser("fetch", help="Fetch paper metadata from one arXiv category")
    fetch_parser.add_argument("--category", required=True, help="arXiv category, e.g. physics.gen-ph")
    fetch_parser.add_argument("--max-results", type=int, default=10, help="Number of papers to fetch")
    fetch_parser.add_argument("--output", type=Path, default=config.PAPERS_SNAPSHOT_PATH)

    sync_parser = subparsers.add_parser(
        "sync", help="Fetch metadata and upsert it into the cumulative corpus catalogue")
    sync_parser.add_argument("--category", nargs="+", help="One or more arXiv categories, newest first")
    sync_parser.add_argument(
        "--subject", nargs="+", choices=SUBJECTS,
        help="Whole arXiv subjects, e.g. cs math physics: every paper first submitted "
             "since --since. VERBATIM_SYNC_SUBJECTS makes this the default",
    )
    sync_parser.add_argument(
        "--since", help="With --subject: the first-submission date, YYYY-MM-DD; needed "
                        "the first time, after which a sync resumes where it stopped",
    )
    sync_parser.add_argument("--limit", type=int,
                             help=f"Papers to ingest per category this run (default {config.SYNC_LIMIT})")
    sync_parser.add_argument("--page-size", type=int, help=f"Papers per API request (default {config.SYNC_PAGE_SIZE})")
    sync_parser.add_argument("--delay", type=float, default=config.SYNC_DELAY, help="Seconds between requests")
    sync_parser.add_argument("--full", action="store_true", help="Ignore the watermark and re-walk the category")
    sync_parser.add_argument("--state", type=Path, default=config.STATE_PATH)

    download_parser = subparsers.add_parser("download", help="Download a bounded set of PDFs from a metadata snapshot")
    download_parser.add_argument("--input", type=Path, help="Legacy one-off metadata snapshot; omit to use --state")
    download_parser.add_argument("--state", type=Path, default=config.STATE_PATH)
    download_parser.add_argument("--limit", type=int, default=3, help="Maximum number of PDFs to download")
    download_parser.add_argument("--output-dir", type=Path, default=config.PDF_DIR)
    download_parser.add_argument("--delay", type=float, default=config.DOWNLOAD_DELAY,
                                 help="Seconds between PDF requests")
    download_parser.add_argument(
        "--require-license",
        action="store_true",
        help="Download only papers that report a licence at all (weaker than --license)",
    )
    download_parser.add_argument(
        "--license",
        dest="license_classes",
        nargs="+",
        choices=("open", "noncommercial", "no-derivatives", "arxiv-nonexclusive", "unknown"),
        help="Download only papers whose licence permits this. 'open' is the only "
             "class that permits redistribution or training",
    )

    stats_parser = subparsers.add_parser("stats", help="Show corpus size and work remaining")
    stats_parser.add_argument("--state", type=Path, default=config.STATE_PATH)
    stats_parser.add_argument("--model", default=config.EMBEDDING_MODEL, help="Embedding model")
    stats_parser.add_argument("--chunk-size", type=int, default=config.CHUNK_SIZE)
    stats_parser.add_argument("--overlap", type=int, default=config.CHUNK_OVERLAP)

    eval_parser = subparsers.add_parser("eval", help="Score every retrieval mode on an answer key")
    eval_parser.add_argument(
        "--cases", type=Path, nargs="+", default=[config.EVAL_PATH],
        help="One or more key files, scored as one set. Name both held-out "
             "files to score the whole frozen key",
    )
    eval_parser.add_argument("--state", type=Path, default=config.STATE_PATH)
    eval_parser.add_argument(
        "--rerank", nargs="?", const="cross", choices=sorted(RERANKERS),
        help="Score the shipped default, hybrid+graph+rerank, with this reranker "
             "instead of $VERBATIM_RERANKER's: cross (a bare --rerank) or colbert",
    )
    eval_parser.add_argument("--model", default=config.EMBEDDING_MODEL, help="Embedding model")
    eval_parser.add_argument("--limit", type=int, default=10, help="Results per query")
    eval_parser.add_argument("--max-per-paper", type=int, help="Diversity cap for hybrid")
    eval_parser.add_argument(
        "--llm", default=None,
        help="Ollama model used for query rewriting, unless OLLAMA_MODEL_PLANNER names one"
    )
    eval_parser.add_argument(
        "--rewrites", type=int, default=0,
        help="Also score retrieval over this many model-written rephrasings",
    )
    eval_parser.add_argument(
        "--decompose", action="store_true",
        help="Also score retrieval after splitting each question into parts",
    )
    eval_parser.add_argument(
        "--hyde", action="store_true",
        help="Also score retrieval with a hypothetical answer added to the query",
    )
    eval_parser.add_argument(
        "--min-mrr", type=float,
        help="Exit non-zero if --gate-mode scores below this (used by CI)",
    )
    eval_parser.add_argument(
        "--gate-mode",
        help="Which mode --min-mrr applies to (default: the shipped default, "
             "hybrid+graph+rerank, or hybrid+graph with the reranker off)",
    )
    eval_parser.add_argument(
        "--record", type=Path, nargs="?", const=Path("evals/history.jsonl"),
        help="Append the scores, with the commit and corpus they were measured "
             "on, to this history (default: evals/history.jsonl)",
    )

    answers_parser = subparsers.add_parser(
        "eval-answers",
        help="Score the answers themselves, not whether retrieval named the "
             "expected paper",
    )
    answers_parser.add_argument(
        "--cases", type=Path, nargs="+", default=[config.EVAL_PATH],
        help="One or more key files, scored as one set",
    )
    answers_parser.add_argument("--state", type=Path, default=config.STATE_PATH)
    answers_parser.add_argument("--model", default=config.EMBEDDING_MODEL)
    answers_parser.add_argument(
        "--llm",
        help="Ollama model for every role without its own OLLAMA_MODEL_WRITER, _PLANNER, "
             "_DESCRIBER or _REFLECTOR (default: $OLLAMA_MODEL or the first local model)",
    )
    answers_parser.add_argument(
        "--limit", type=int, default=20, help="Questions to answer; each costs a generation"
    )
    answers_parser.add_argument(
        "--sample", type=int,
        help="Draw this many questions evenly across authoring batches instead "
             "of the first --limit",
    )
    answers_parser.add_argument("--seed", type=int, default=0)
    answers_parser.add_argument(
        "--runs", type=int, default=1,
        help="Repeat the sample this many times, to show run-to-run spread",
    )
    answers_parser.add_argument("--passages", type=int, default=config.ASK_PASSAGES)
    answers_parser.add_argument(
        "--judge", action="store_true",
        help="Also ask a model whether each quote supports its claim, scored "
             "against mismatched control pairs",
    )

    distill_parser = subparsers.add_parser(
        "distill",
        help="Generate training examples from licence-eligible papers",
    )
    distill_parser.add_argument("--state", type=Path, default=config.STATE_PATH)
    distill_parser.add_argument("--out", type=Path, default=config.DISTILL_PATH)
    distill_parser.add_argument("--model", default=config.EMBEDDING_MODEL)
    distill_parser.add_argument("--llm", help="Generation model")
    distill_parser.add_argument(
        "--examples", type=int, default=50,
        help="Examples to keep; each costs at least two generations",
    )
    distill_parser.add_argument(
        "--questions-per-passage", type=int, default=2,
        help="Questions asked of each seed passage",
    )
    distill_parser.add_argument("--passages", type=int, default=config.ASK_PASSAGES)
    distill_parser.add_argument(
        "--seed", type=int, default=0,
        help="Which seed passages are drawn; the same seed draws the same ones",
    )

    author_parser = subparsers.add_parser(
        "author-cases",
        help="Write held-out evaluation cases from titles and abstracts only",
    )
    author_parser.add_argument("--state", type=Path, default=config.STATE_PATH)
    author_parser.add_argument(
        "--out", type=Path, default=Path("evals/heldout-generated.jsonl")
    )
    author_parser.add_argument("--cases", type=int, default=100)
    author_parser.add_argument(
        "--breadth", action="store_true",
        help="Write two-paper questions for the breadth evaluation, under "
             "evals/breadth/PROTOCOL.md",
    )
    author_parser.add_argument(
        "--per-kind", type=int, default=8,
        help="With --breadth: questions of each kind (comparison, limitation, synthesis)",
    )
    author_parser.add_argument(
        "--conversational", action="store_true",
        help="Write two-turn cases (a question and a follow-up) for evaluating "
             "conversations",
    )
    author_parser.add_argument("--llm", help="Generation model")
    author_parser.add_argument(
        "--exclude", type=Path, nargs="*", default=list(SCORED_KEYS),
        help="Existing keys whose papers must not be reused",
    )

    gaps_parser = subparsers.add_parser(
        "gaps",
        help="Propose what a topic's literature is missing, then try to disprove it",
    )
    gaps_parser.add_argument("topic", nargs="?", help="The area to look for gaps in; left out with --resume")
    gaps_parser.add_argument("--state", type=Path, default=config.STATE_PATH)
    gaps_parser.add_argument("--model", default=config.EMBEDDING_MODEL)
    gaps_parser.add_argument("--llm", help="Generation model")
    gaps_parser.add_argument("--limit", type=int, default=4,
                             help="Gaps to propose; each costs a falsification")
    gaps_parser.add_argument("--queries", type=int, default=4,
                             help="Searches the falsifier may run per gap")
    gaps_parser.add_argument(
        "--hide", nargs="*", default=[], metavar="ARXIV_ID",
        help="Hide these papers, in every version, from every agent, to "
             "plant a gap whose answer is known. Nothing is deleted",
    )
    gaps_parser.add_argument(
        "--resume", nargs="?", const=LATEST_RUN, metavar="RUN",
        help="Go on with a gaps run that was stopped short: its id, or the latest when left out",
    )
    gaps_parser.add_argument("--stopped", action="store_true",
                             help="List the gaps runs stopped short, which --resume goes on with")
    gaps_parser.add_argument("--discard", nargs="+", metavar="RUN",
                             help="Delete stopped gaps runs, by id, with everything saved for them")

    team_parser = subparsers.add_parser(
        "team",
        help="Answer through v2's lead, which splits the question into parts, has each researched "
             "and one tested by the skeptic, then has the writer answer",
    )
    team_parser.add_argument("question")
    team_parser.add_argument("--state", type=Path, default=config.STATE_PATH)
    team_parser.add_argument("--model", default=config.EMBEDDING_MODEL)
    team_parser.add_argument(
        "--llm",
        help="Ollama model for every role without its own OLLAMA_MODEL_<ROLE> "
             "(default: $OLLAMA_MODEL or the first local model)",
    )
    team_parser.add_argument("--tasks", type=int, default=3,
                             help="Most parts the lead may split the question into")
    team_parser.add_argument("--needs", type=int, default=2,
                             help="Passages a part wants before it is established")
    team_parser.add_argument("--max-steps", type=int, default=12, help="The lead's turns")

    index_parser = subparsers.add_parser("index", help="Reconcile the vector index")
    index_parser.add_argument("--state", type=Path, default=config.STATE_PATH)
    index_parser.add_argument("--model", default=config.EMBEDDING_MODEL, help="Embedding model")
    index_parser.add_argument(
        "--rebuild", action="store_true", help="Discard and reload, rather than syncing changes"
    )

    licenses_parser = subparsers.add_parser(
        "licenses", help="Look up licences via OAI-PMH, which the query API omits"
    )
    licenses_parser.add_argument("--state", type=Path, default=config.STATE_PATH)
    licenses_parser.add_argument("--limit", type=int, default=50, help="Papers to look up this run")
    licenses_parser.add_argument(
        "--delay", type=float, default=config.LICENSE_LOOKUP_DELAY,
        help="Seconds between requests; arXiv asks for a pause"
    )

    html_parser = subparsers.add_parser(
        "html", help="Fetch arXiv HTML renderings, which keep maths as LaTeX"
    )
    html_parser.add_argument("--state", type=Path, default=config.STATE_PATH)
    html_parser.add_argument("--output-dir", type=Path, default=config.HTML_DIR)
    html_parser.add_argument("--limit", type=int, default=200, help="Papers to fetch this run")
    html_parser.add_argument("--delay", type=float, default=config.DOWNLOAD_DELAY)

    references_parser = subparsers.add_parser(
        "references",
        help="Read bibliographies from HTML renderings and rank what the corpus lacks",
    )
    references_parser.add_argument("--state", type=Path, default=config.STATE_PATH)
    references_parser.add_argument(
        "--limit", type=int, default=2000, help="Papers to read this run"
    )
    references_parser.add_argument(
        "--reading-list", type=int, default=25,
        help="How many uncited-but-absent papers to name at the end",
    )

    runs_parser = subparsers.add_parser(
        "runs", help="What each command did, and whether it finished"
    )
    runs_parser.add_argument("--state", type=Path, default=config.STATE_PATH)
    runs_parser.add_argument(
        "--command", dest="command_filter", help="Only runs of this command"
    )
    runs_parser.add_argument("--limit", type=int, default=20)
    runs_parser.add_argument(
        "--json", action="store_true",
        help="Emit the ledger as JSON",
    )
    runs_parser.add_argument(
        "--mcp", action="store_true",
        help="The MCP server's tool calls, rather than commands; --command names a tool",
    )

    graph_parser = subparsers.add_parser(
        "graph",
        help="Walk the internal citation graph: what cites a paper, what it builds on",
    )
    graph_parser.add_argument(
        "identifier", nargs="?",
        help="arXiv ID or approximate title; omit for corpus-wide graph stats",
    )
    graph_parser.add_argument("--state", type=Path, default=config.STATE_PATH)
    graph_parser.add_argument(
        "--top", type=int, default=10,
        help="Without an identifier: how many most-cited held papers to list",
    )
    graph_parser.add_argument(
        "--limit", type=int, default=25, help="Citing or cited papers to list per direction"
    )

    grow_parser = subparsers.add_parser(
        "grow",
        help="Add the papers this corpus cites most and does not hold",
    )
    grow_parser.add_argument("--state", type=Path, default=config.STATE_PATH)
    grow_parser.add_argument(
        "--limit", type=int, default=100, help="How many papers to add"
    )
    grow_parser.add_argument(
        "--min-citations", type=int, default=2,
        help="Only add papers cited by at least this many held papers",
    )
    grow_parser.add_argument("--delay", type=float, default=config.DOWNLOAD_DELAY)
    grow_parser.add_argument(
        "--dry-run", action="store_true", help="List what would be added and stop"
    )

    serve_parser = subparsers.add_parser(
        "serve", help="Serve the corpus over HTTP, with a search page"
    )
    serve_parser.add_argument("--state", type=Path, default=config.STATE_PATH)
    serve_parser.add_argument("--model", default=config.EMBEDDING_MODEL, help="Embedding model")
    serve_parser.add_argument("--port", type=int, default=8000)
    serve_parser.add_argument(
        "--host", default="127.0.0.1",
        help="Loopback by default: the corpus is other people's papers under mixed licences",
    )

    pipeline_parser = subparsers.add_parser(
        "pipeline",
        help="Run every ingest stage in rounds until nothing is pending",
    )
    pipeline_parser.add_argument("--state", type=Path, default=config.STATE_PATH)
    pipeline_parser.add_argument("--model", default=config.EMBEDDING_MODEL)
    pipeline_parser.add_argument(
        "--max-rounds", type=int,
        help=f"Stop after this many rounds even if work remains (default {MAX_ROUNDS}; "
             "with --batch, when a round makes no progress)",
    )
    pipeline_parser.add_argument(
        "--batch", type=int,
        help="Papers each fetching stage takes per round; with --prune-pdfs this bounds "
             "how many PDFs are on disk at once",
    )
    pipeline_parser.add_argument(
        "--prune-pdfs", action="store_true",
        help="End each round with `verbatim prune`: delete the PDFs fully ingested "
             "papers no longer need, keeping their HTML, passages and vectors",
    )

    prune_parser = subparsers.add_parser(
        "prune",
        help="Delete the PDFs fully ingested papers no longer need; --restore fetches them back",
    )
    prune_parser.add_argument("--state", type=Path, default=config.STATE_PATH)
    prune_parser.add_argument(
        "--model", default=config.EMBEDDING_MODEL,
        help="Embedding model whose vectors a paper must have before its PDF goes",
    )
    prune_parser.add_argument("--limit", type=int, help="Delete or restore at most this many")
    prune_parser.add_argument(
        "--dry-run", action="store_true", help="Say what would be deleted and stop"
    )
    prune_parser.add_argument(
        "--restore", action="store_true",
        help="Download deleted PDFs again and compare them with the checksum recorded before",
    )
    prune_parser.add_argument(
        "--delay", type=float, default=config.DOWNLOAD_DELAY,
        help="Seconds between PDF requests when restoring",
    )

    sample_parser = subparsers.add_parser(
        "sample",
        help="Export a small self-contained corpus that works without an ingest",
    )
    sample_parser.add_argument("--state", type=Path, default=config.STATE_PATH)
    sample_parser.add_argument("--out", type=Path, default=Path("data/sample-export.db"))
    sample_parser.add_argument("--papers", type=int, default=40)
    sample_parser.add_argument("--model", default=config.EMBEDDING_MODEL)

    mcp_parser = subparsers.add_parser(
        "mcp", help="Serve the corpus over the Model Context Protocol, on stdio"
    )
    mcp_parser.add_argument("--state", type=Path, default=config.STATE_PATH)
    mcp_parser.add_argument("--model", default=config.EMBEDDING_MODEL, help="Embedding model")
    mcp_parser.add_argument(
        "--llm",
        help="Also offer ask and report, run as jobs on this Ollama model; "
             "OLLAMA_MODEL_WRITER, _PLANNER, _DESCRIBER and _REFLECTOR still apply, "
             "and a cloud model is refused unless --allow-cloud is given",
    )
    mcp_parser.add_argument(
        "--allow-cloud", action="store_true",
        help="Let the jobs run on an Ollama cloud model, which sends the question "
             "and the passages to Ollama's servers",
    )

    embed_parser = subparsers.add_parser("embed", help="Embed chunks that have no vector yet")
    embed_parser.add_argument("--state", type=Path, default=config.STATE_PATH)
    embed_parser.add_argument(
        "--with-context",
        action="store_true",
        default=config.EMBED_WITH_CONTEXT,
        help="Embed each passage behind its paper title and section heading. "
             "Stored under a separate model id, so both can be measured.",
    )
    embed_parser.add_argument("--model", default=config.EMBEDDING_MODEL)
    embed_parser.add_argument(
        "--only-current", action="store_true",
        help="Skip passages from an older chunker, which the next chunk run replaces",
    )
    embed_parser.add_argument("--batch-size", type=int, default=64)
    embed_parser.add_argument("--limit", type=int, help="Embed at most this many chunks this run")

    search_parser = subparsers.add_parser(
        "search", help="Search the corpus: hybrid by default, or keyword or vector only"
    )
    search_parser.add_argument("query", help="Search terms; 'term*' matches by prefix")
    search_parser.add_argument("--state", type=Path, default=config.STATE_PATH)
    reranking = search_parser.add_mutually_exclusive_group()
    reranking.add_argument(
        "--rerank", nargs="?", const="cross", choices=sorted(RERANKERS),
        help="Rerank with this model instead of $VERBATIM_RERANKER's: cross "
             "(a bare --rerank, as it always meant) or colbert",
    )
    reranking.add_argument("--no-rerank", action="store_true", help=NO_RERANK_HELP)
    search_parser.add_argument("--limit", type=int, default=config.SEARCH_LIMIT, help="Maximum number of passages")
    search_parser.add_argument(
        "--use-titles", action="store_true",
        help="Also retrieve from papers whose title matches (measured worse overall)",
    )
    search_parser.add_argument(
        "--no-graph", dest="use_graph", action="store_false",
        help=NO_GRAPH_HELP,
    )
    search_parser.add_argument(
        "--use-compare", action="store_true",
        help=USE_COMPARE_HELP,
    )
    search_parser.add_argument(
        "--since", help="Only papers published on or after this date (YYYY-MM-DD)"
    )
    search_parser.add_argument(
        "--category", help="Only papers in this arXiv category, e.g. cs.CL"
    )
    search_parser.add_argument("--arxiv-id", help="Restrict the search to one paper version")
    search_parser.add_argument("--full", action="store_true", help="Print whole passages, not snippets")
    search_parser.add_argument(
        "--mode",
        choices=("hybrid", "keyword", "vector"),
        default="hybrid",
        help="hybrid: both, fused by rank (default). keyword: exact terms. vector: meaning",
    )
    search_parser.add_argument(
        "--match",
        choices=("any", "all"),
        default="any",
        help="keyword mode only: rank by matched terms (default), or require every term",
    )
    search_parser.add_argument("--model", default=config.EMBEDDING_MODEL, help="Embedding model for --mode vector")
    search_parser.add_argument(
        "--include-references",
        action="store_true",
        help="Also search bibliographies, which are excluded by default",
    )

    ask_parser = subparsers.add_parser(
        "ask", help="Answer a question from the corpus, with citations, through v2's team of agents")
    ask_parser.add_argument("question", nargs="?", help="The question; left out with --resume")
    ask_parser.add_argument("--state", type=Path, default=config.STATE_PATH)
    ask_parser.add_argument("--passages", type=int, default=config.ASK_PASSAGES,
                            help="Passages the opening search retrieves")
    ask_parser.add_argument("--arxiv-id", help="Answer from one paper version alone, with no research step")
    ask_parser.add_argument("--model", default=config.EMBEDDING_MODEL, help="Embedding model")
    ask_parser.add_argument(
        "--plan", action="store_true",
        help="Ask the Lead to split the question into its parts and research each before writing",
    )
    ask_parser.add_argument(
        "--no-graph", dest="use_graph", action="store_false",
        help=NO_GRAPH_HELP,
    )
    ask_parser.add_argument("--no-rerank", action="store_true", help=NO_RERANK_HELP)
    ask_parser.add_argument(
        "--use-compare", action="store_true",
        help=USE_COMPARE_HELP,
    )
    ask_parser.add_argument(
        "--llm",
        help="Ollama model for every role without its own OLLAMA_MODEL_<ROLE> "
             "(default: $OLLAMA_MODEL or the first local model)",
    )
    # Kept so a script that passes it is told why, rather than that it is unknown.
    ask_parser.add_argument("--supervisor", help=argparse.SUPPRESS)
    ask_parser.add_argument(
        "--deep", action="store_true",
        help="Give the team a larger budget: more research, more attempts",
    )
    ask_parser.add_argument(
        "--tools",
        action="store_true",
        help="Tell the Lead the catalogue may answer the question: recent papers, or a named one",
    )
    ask_parser.add_argument(
        "--include-references",
        action="store_true",
        help="Also search bibliographies, which are excluded by default",
    )
    ask_parser.add_argument(
        "--no-subject-check",
        action="store_true",
        help="Skip naming what the passages are about (saves one short model call)",
    )
    ask_parser.add_argument(
        "--max-per-paper",
        type=int,
        default=config.ASK_MAX_PER_PAPER,
        help="Cap passages the opening search takes from any one paper",
    )
    ask_parser.add_argument(
        "--resume", nargs="?", const=LATEST_RUN, metavar="RUN",
        help="Go on with a run that was stopped short: its id, or the latest when left out",
    )
    ask_parser.add_argument("--stopped", action="store_true",
                            help="List the runs stopped short, which --resume goes on with")
    ask_parser.add_argument("--discard", nargs="+", metavar="RUN",
                            help="Delete stopped runs, by id, with everything saved for them")

    report_parser = subparsers.add_parser(
        "report", help="Write a sectioned literature review with verified citations, through v2's team"
    )
    report_parser.add_argument(
        "topic", nargs="?", help="What the review is about; a phrase, not a question; left out with --resume")
    # Kept so a script that passes it is told why, rather than that it is unknown.
    report_parser.add_argument("--supervisor", help=argparse.SUPPRESS)
    report_parser.add_argument("--state", type=Path, default=config.STATE_PATH)
    report_parser.add_argument("--model", default=config.EMBEDDING_MODEL, help="Embedding model")
    report_parser.add_argument(
        "--llm",
        help="Ollama model for every role without its own OLLAMA_MODEL_WRITER, _PLANNER, "
             "_DESCRIBER or _REFLECTOR (default: $OLLAMA_MODEL or the first local model)",
    )
    report_parser.add_argument(
        "--sections", type=int, default=4, help="Maximum sections to plan"
    )
    report_parser.add_argument(
        "--passages", type=int, default=6, help="Passages retrieved per section"
    )
    report_parser.add_argument(
        "--max-per-paper", type=int, default=2,
        help="Cap passages taken from any one paper within a section",
    )
    report_parser.add_argument(
        "--use-compare", action="store_true",
        help="Enable the comparison-gated title leg for comparison-shaped sections",
    )
    report_parser.add_argument(
        "--no-subject-check", action="store_true",
        help="Skip naming what each section's passages are about (saves one model call per section)",
    )
    report_parser.add_argument(
        "--out", type=Path, help="Write the review to this markdown file instead of printing it"
    )
    report_parser.add_argument(
        "--agents", action="store_true",
        help="Write every section on a larger budget: more research, more attempts",
    )
    report_parser.add_argument(
        "--workers", type=int, default=1, help="Sections written at once",
    )
    report_parser.add_argument(
        "--critic", action="store_true",
        help="Send back a section whose passages leave a subject of its heading uncovered, "
             "its Lead told to research it",
    )
    report_parser.add_argument(
        "--max-tokens", type=int,
        help="Stop the run once this many tokens have been spent",
    )
    report_parser.add_argument(
        "--max-seconds", type=float, help="Stop the run after this long"
    )
    report_parser.add_argument(
        "--max-attempts", type=int,
        help="Stop after this many section attempts across the report",
    )
    report_parser.add_argument(
        "--resume", nargs="?", const=LATEST_RUN, metavar="RUN",
        help="Go on with a report that was stopped short: its id, or the latest when left out",
    )
    report_parser.add_argument("--stopped", action="store_true",
                               help="List the reports stopped short, which --resume goes on with")
    report_parser.add_argument("--discard", nargs="+", metavar="RUN",
                               help="Delete stopped reports, by id, with everything saved for them")

    chunk_parser = subparsers.add_parser(
        "chunk", help="Extract passages from HTML renderings, or from the PDF where there is none"
    )
    chunk_parser.add_argument("--manifest", type=Path, help="Legacy one-off PDF manifest; omit to use --state")
    chunk_parser.add_argument("--state", type=Path, default=config.STATE_PATH)
    chunk_parser.add_argument("--output", type=Path, default=config.CHUNKS_PATH)
    chunk_parser.add_argument("--chunk-size", type=int, default=config.CHUNK_SIZE)
    chunk_parser.add_argument("--overlap", type=int, default=config.CHUNK_OVERLAP)
    chunk_parser.add_argument("--limit", type=int, help="Chunk at most this many PDFs this run")
    chunk_parser.add_argument(
        "--only-checked", action="store_true",
        help="Skip papers whose HTML has not been looked for yet",
    )
    chunk_parser.add_argument("--batch-size", type=int, default=config.CHUNK_BATCH_SIZE,
                              help="PDFs held in memory at once; bounds peak memory")
    return parser


def run() -> None:
    parser = build_parser()
    args = parser.parse_args()

    if args.command == "fetch":
        papers = fetch_metadata(args.category, args.max_results)
        save_papers(papers, args.output)
        print(f"Saved {len(papers)} papers to {args.output}")

    if args.command == "sync":
        if args.subject and args.category:
            raise SystemExit("error: name --category or --subject, not both")
        subjects = args.subject or ([] if args.category else list(config.SYNC_SUBJECTS))
        if not subjects and not args.category:
            raise SystemExit(
                "error: name what to sync: --subject cs math physics --since YYYY-MM-DD "
                "for whole subjects, or --category cs.CL cs.IR. VERBATIM_SYNC_SUBJECTS "
                "sets the subjects a plain sync harvests."
            )
        if subjects:
            _refuse_ignored("--subject", "a subject is harvested by date, not by count", {
                "--full": args.full, "--limit": args.limit is not None,
                "--page-size": args.page_size is not None,
            })
            with (CorpusStore(args.state) as corpus,
                  record_run(corpus, "sync", subjects=subjects, since=args.since) as run):
                kept = 0
                for position, subject in enumerate(subjects):
                    if position:
                        time.sleep(args.delay)
                    try:
                        harvested = harvest_subject(
                            corpus, subject, since=args.since, delay=args.delay,
                            on_progress=lambda done: print(
                                f"  {done.subject}: {done.records:,} records read,"
                                f" {done.kept:,} kept", end="\r", flush=True,
                            ),
                        )
                    except ValueError as error:
                        raise SystemExit(f"error: {error}") from None
                    kept += harvested.kept
                    print(format_harvest_report(harvested))
                run.record(kept=kept)
            return
        _refuse_ignored("--category", "a category sync stops at its own watermark", {
            "--since": args.since is not None,
        })
        with (CorpusStore(args.state) as corpus,
              record_run(corpus, "sync", limit=args.limit, categories=args.category, full=args.full) as run):
            for position, category in enumerate(args.category):
                if position:
                    time.sleep(args.delay)
                report = sync_category(
                    corpus,
                    category,
                    limit=args.limit if args.limit is not None else config.SYNC_LIMIT,
                    page_size=args.page_size if args.page_size is not None else config.SYNC_PAGE_SIZE,
                    delay=args.delay,
                    full=args.full,
                    on_page=lambda done, total: print(
                        f"  {category}: {done}/{total}", end="\r", flush=True
                    ),
                )
                print(format_sync_report(report))

    if args.command == "download":
        manifest_path = args.output_dir / "manifest.json"
        if args.input is not None:
            papers = load_papers(args.input)
            existing_downloads = load_download_manifest(manifest_path) if manifest_path.exists() else []
            report = download_papers(
                papers,
                args.output_dir,
                args.limit,
                require_license=args.require_license,
                existing_downloads=existing_downloads,
            )
            downloads = _merge_downloads(existing_downloads, report.downloaded)
        else:
            with (CorpusStore(args.state) as corpus,
                  record_run(corpus, "download", limit=args.limit, license_classes=args.license_classes) as run):
                papers = corpus.pending_downloads(
                    args.limit,
                    require_license=args.require_license,
                    license_classes=args.license_classes,
                )
                report = (
                    download_papers(
                        papers,
                        args.output_dir,
                        len(papers),
                        require_license=args.require_license,
                        existing_downloads=corpus.all_downloads(),
                        delay=args.delay,
                        # Persist each success as it lands: a run this long
                        # must not lose hours of work to one interruption.
                        on_download=lambda record: corpus.record_downloads([record]),
                    )
                    if papers
                    else DownloadReport(downloaded=[], failed=[])
                )
                # Recorded before reporting failures, so a partial run still
                # leaves every fetched PDF accounted for.
                corpus.record_downloads(report.downloaded)
                # A 404 for a versioned PDF is final; record it so it is not retried.
                settled = [
                    (f.arxiv_id, f.pdf_url, f.reason)
                    for f in report.failed if f.permanent
                ]
                if settled:
                    corpus.record_permanent_download_failures(settled)
                downloads = corpus.all_downloads()
                run.record(downloaded=len(report.downloaded),
                           failed=len(report.failed), held=len(downloads))
        save_download_manifest(downloads, manifest_path)
        print(
            f"Downloaded {len(report.downloaded)} new PDFs; "
            f"corpus manifest has {len(downloads)} PDFs: {manifest_path}"
        )
        for failure in report.failed:
            print(f"  ! {failure.arxiv_id}: {failure.reason}")
        if report.failed:
            print(f"  {len(report.failed)} paper(s) could not be downloaded.")

    if args.command == "stats":
        # Count under the id `embed` writes, which adds "+context" when used.
        model_id = FastEmbedEmbedder(model_name=args.model).model_id
        with CorpusStore(args.state) as corpus:
            fingerprint = chunker_fingerprint(args.chunk_size, args.overlap)
            counts = corpus.pipeline_stats(fingerprint, model_id)
            synced = corpus.sync_summary()
            harvests = corpus.subject_harvests()
            prunable = corpus.prunable_pdfs(fingerprint, model_id)
        print(format_stats(counts))
        if prunable:
            freed = sum(download.byte_count for download in prunable) / 1e9
            many = len(prunable) != 1
            print(f"\n  {len(prunable):,} PDF{'s' if many else ''} ({freed:.1f} GB)"
                  f" {'are' if many else 'is'} no longer read: fully ingested from HTML."
                  " `verbatim prune` deletes them.")
        if synced:
            print("\n  synced categories")
            for category, watermark, seen in synced:
                mark = (watermark or "never")[:19]
                print(f"    {category:<18} {seen:>7,} ingested   up to {mark}")
        if harvests:
            print("\n  harvested subjects")
            for harvest in harvests:
                through = harvest.harvested_through or "not finished yet"
                print(f"    {harvest.subject:<10} since {harvest.since}   "
                      f"{harvest.papers_kept:>7,} kept   harvested through {through}")

    if args.command == "eval":
        from verbatim.evaluation import load_key

        cases = load_key(args.cases)
        embedder = FastEmbedEmbedder(model_name=args.model)
        named = ",".join(str(path) for path in args.cases)
        with (CorpusStore(args.state) as corpus,
              record_run(corpus, "eval", cases=named, model=args.model, limit=args.limit) as run):
            expanding = args.rewrites or args.hyde or args.decompose
            reranker = shared_reranker(args.rerank) if args.rerank else default_reranker()
            options = dict(
                limit=args.limit, max_per_paper=args.max_per_paper,
                reranker=reranker,
                complete=_line_completion(args.llm) if expanding else None,
                rewrites=args.rewrites, hyde=args.hyde,
                decompose=args.decompose,
            )
            scores = evaluate(corpus, embedder, cases, **options)
            compound_scores = (
                evaluate_compound(corpus, embedder, cases, **options)
                if any(case.is_compound for case in cases)
                else []
            )
            best = max(scores, key=lambda score: score.mrr)
            run.record(cases=len(cases), scored=best.cases,
                       best_mode=best.mode, best_mrr=round(best.mrr, 4))
            if args.record:
                from verbatim.evaluation import current_commit, record_history

                record_history(
                    args.record, scores, keys=[str(path) for path in args.cases],
                    state=str(args.state),
                    passages=corpus.connection.execute(
                        "SELECT COUNT(*) FROM chunks"
                    ).fetchone()[0],
                    commit=current_commit(),
                )
        print(named)
        print(describe_case_mix(cases))
        print()
        print(render_report(scores))
        if compound_scores:
            print()
            print(render_compound_report(compound_scores))
        if args.min_mrr is not None:
            gate_mode = args.gate_mode or ("hybrid+graph+rerank" if reranker else "hybrid+graph")
            gated = next((s for s in scores if s.mode == gate_mode), None)
            if gated is None:
                raise SystemExit(
                    f"error: --gate-mode {gate_mode!r} is not one of "
                    f"{', '.join(sorted(s.mode for s in scores))}"
                )
            print(
                f"\n  gate: {gated.mode} scored mrr {gated.mrr:.3f} "
                f"against a floor of {args.min_mrr:.3f}"
            )
            if gated.mrr < args.min_mrr:
                raise SystemExit(
                    f"error: {gated.mode} regressed to mrr {gated.mrr:.3f}, "
                    f"below the floor of {args.min_mrr:.3f}. Either a change made "
                    f"retrieval worse, or the floor needs re-measuring on purpose."
                )

    if args.command == "author-cases" and args.conversational:
        from verbatim.authoring import (
            author_conversations,
            excluded_papers,
            render_rejections,
        )

        out = (
            Path("evals/conversational.jsonl")
            if args.out == Path("evals/heldout-generated.jsonl") else args.out
        )
        if out.exists() and out.read_text(encoding="utf-8").strip():
            # A frozen key is written once; re-authoring takes a deliberate deletion.
            raise SystemExit(
                f"error: {out} already exists. A frozen key is written once; "
                "delete it deliberately if you mean to re-author it."
            )
        completion = OllamaCompletion(args.llm or config.OLLAMA_MODEL)
        exclude = excluded_papers(str(path) for path in args.exclude)
        rejected: dict[str, int] = {}
        with CorpusStore(args.state) as corpus, record_run(
            corpus, "author-cases", conversational=True, cases=args.cases, llm=args.llm
        ) as run:
            try:
                written = list(author_conversations(
                    corpus,
                    lambda system, user: completion.complete_text(system, user),
                    cases=args.cases, exclude=exclude, rejected=rejected,
                ))
            except (RuntimeError, OSError) as error:
                raise SystemExit(
                    f"error: authoring stopped ({error}). Nothing was written: a "
                    "half-written key must never sit on disk looking frozen."
                ) from error
            run.record(written=len(written), rejected=sum(rejected.values()))
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(
            CONVERSATION_HEADER + "".join(case.to_row() + "\n" for case in written),
            encoding="utf-8",
        )
        print(f"{out}\n")
        print(f"  wrote {len(written)}/{args.cases} two-turn case(s)")
        print(render_rejections(rejected))
        print("\n  NOT YET SCORED. Commit this file before running any arm against it.")
        if len(written) < args.cases:
            raise SystemExit(1)
        return

    if args.command == "author-cases" and args.breadth:
        from verbatim.authoring import (
            PAIR_KINDS,
            author_pairs,
            excluded_papers,
            render_rejections,
        )

        out = (
            Path("evals/breadth/questions.jsonl")
            if args.out == Path("evals/heldout-generated.jsonl") else args.out
        )
        if out.exists() and out.read_text(encoding="utf-8").strip():
            # A frozen key is written once; re-authoring takes a deliberate deletion.
            raise SystemExit(
                f"error: {out} already exists. A frozen key is written once; "
                "delete it deliberately if you mean to re-author it."
            )
        completion = OllamaCompletion(args.llm or config.OLLAMA_MODEL)
        exclude = excluded_papers(str(path) for path in args.exclude)
        rejected: dict[str, int] = {}
        with CorpusStore(args.state) as corpus, record_run(
            corpus, "author-cases", breadth=True, per_kind=args.per_kind, llm=args.llm
        ) as run:
            try:
                cases = list(author_pairs(
                    corpus,
                    lambda system, user: completion.complete_text(system, user),
                    per_kind=args.per_kind, exclude=exclude, rejected=rejected,
                ))
            except (RuntimeError, OSError) as error:
                raise SystemExit(
                    f"error: authoring stopped ({error}). Nothing was written: a "
                    "half-written key must never sit on disk looking frozen."
                ) from error
            run.record(written=len(cases), rejected=sum(rejected.values()))
        out.parent.mkdir(parents=True, exist_ok=True)
        # Written only once every case exists, for the same reason.
        out.write_text(
            BREADTH_HEADER + "".join(case.to_row() + "\n" for case in cases),
            encoding="utf-8",
        )
        print(f"{out}\n")
        short = []
        for kind in PAIR_KINDS:
            got = sum(1 for case in cases if case.kind == kind)
            print(f"  {kind:<11} {got}/{args.per_kind}")
            if got < args.per_kind:
                short.append(kind)
        print(render_rejections(rejected))
        if short:
            print(f"\n  SHORT on {', '.join(short)}: the protocol asks for "
                  f"{args.per_kind} of each, and candidate pairs ran out.")
        print("\n  NOT YET RUN. Commit this file before running any arm against it.")
        if short:
            raise SystemExit(1)
        return

    if args.command == "author-cases":
        from verbatim.authoring import author, excluded_papers, render_rejections

        completion = OllamaCompletion(args.llm or config.OLLAMA_MODEL)
        exclude = excluded_papers(str(path) for path in args.exclude)
        args.out.parent.mkdir(parents=True, exist_ok=True)
        existing = [
            line for line in
            (args.out.read_text().splitlines() if args.out.exists() else [])
            if line.strip() and not line.startswith("#")
        ]
        if existing:
            for line in existing:
                for arxiv_id in json.loads(line).get("expect_papers") or []:
                    exclude.add(str(arxiv_id))
            print(f"resuming: {len(existing)} case(s) already in {args.out}")
        rejected: dict[str, int] = {}
        header = args.out.exists() and bool(existing)
        stopped: str | None = None
        written = 0
        with CorpusStore(args.state) as corpus, record_run(
            corpus, "author-cases", cases=args.cases, llm=args.llm
        ) as run, args.out.open("a") as sink:
            if not header:
                sink.write(AUTHORED_HEADER)
            try:
                for case in author(
                    corpus,
                    lambda system, user: completion.complete_text(system, user),
                    cases=args.cases,
                    exclude=exclude,
                    rejected=rejected,
                ):
                    sink.write(case.to_row() + "\n")
                    sink.flush()
                    written += 1
                    print(f"  wrote {written}/{args.cases}", end="\r", flush=True)
            except (RuntimeError, OSError) as error:
                stopped = f"{type(error).__name__}: {error}"
            run.record(written=written, rejected=sum(rejected.values()))
        print(f"{args.out}\n")
        print(f"  wrote {written} case(s)")
        print(render_rejections(rejected))
        print(
            "\n  NOT YET SCORED. Commit this file before running any evaluation"
            " against it:\n  a question that has been retrieved for is no longer"
            " held out."
        )
        if stopped is not None:
            print(f"\n  STOPPED: {stopped}\n  Re-run to resume.")
            raise SystemExit(1)
        return

    if args.command == "team":
        _team_run(args)
        return

    if args.command == "gaps":
        _gaps(args, parser)
        return

    if args.command == "distill":
        from verbatim.distill import (
            Tally,
            attributions,
            generate,
            source_papers,
        )

        completion = OllamaCompletion(args.llm or config.OLLAMA_MODEL)
        embedder = FastEmbedEmbedder(model_name=args.model)
        args.out.parent.mkdir(parents=True, exist_ok=True)
        # Resumed by example id rather than by count: the same seed draws the
        # same passages, so a second run would otherwise regenerate them.
        existing = [
            json.loads(line)
            for line in (args.out.read_text().splitlines() if args.out.exists() else [])
            if line.strip()
        ]
        if existing:
            print(f"resuming: {len(existing)} example(s) already in {args.out}")
        tally = Tally()
        kept = list(existing)
        stopped: str | None = None
        with CorpusStore(args.state) as corpus, record_run(
            corpus, "distill", examples=args.examples, llm=args.llm, seed=args.seed
        ) as run, args.out.open("a") as sink:
            examples_made = generate(
                corpus, embedder, completion,
                complete_text=completion.complete_text,
                generator_model=completion.model,
                examples=args.examples,
                questions_per_passage=args.questions_per_passage,
                seed=args.seed,
                passages=args.passages,
                tally=tally,
                skip=[row["example_id"] for row in existing],
            )
            # Every kept example is already on disk, so a failure stops the run and
            # the same command resumes it.
            try:
                for example in examples_made:
                    record = example.to_dict()
                    sink.write(json.dumps(record) + "\n")
                    sink.flush()
                    kept.append(record)
                    print(f"  kept {tally.kept}/{args.examples}", end="\r", flush=True)
            except (RuntimeError, OSError) as error:
                stopped = f"{type(error).__name__}: {error}"
            run.record(
                kept=tally.kept,
                considered=tally.considered,
                faults=sum(tally.faults.values()),
            )
        print(f"{args.out}\n")
        print(tally.render())
        if stopped is not None:
            print(f"\n  STOPPED: {stopped}")
            print("  Re-run the same command with the same --seed to resume.")
        if tally.faults:
            print("\n  A fault means an ineligible paper reached an answer's"
                  " passages.\n  The licence gate is not holding; do not train"
                  " on this dataset.")
        # Rewritten whole from the file, so a resumed run's ATTRIBUTIONS covers
        # every example in the dataset and not only this run's.
        papers = source_papers(
            paper for record in kept for paper in record["papers"]
        )
        credits = args.out.with_name("ATTRIBUTIONS")
        credits.write_text(attributions(papers))
        print(f"\n  {len(papers)} source paper(s) credited in {credits}")
        if stopped is not None:
            raise SystemExit(1)
        return

    if args.command == "eval-answers":
        from verbatim.answer_eval import (
            AnsweredCase,
            judge_with_control,
            score_answers,
        )
        from verbatim.evaluation import load_key, source_of, stratified_sample

        answerable = [c for c in load_key(args.cases) if not c.expect_none]
        cases = (
            stratified_sample(answerable, size=args.sample, seed=args.seed)
            if args.sample else answerable[: args.limit]
        )
        source_by_question = {c.question: source_of(c) for c in cases}
        embedder = FastEmbedEmbedder(model_name=args.model)
        completion = RoleCompletion(args.llm)
        answered: list = []
        per_run: list[list] = []
        stopped: str | None = None
        total = len(cases) * args.runs
        with CorpusStore(args.state) as corpus, record_run(
            corpus, "eval-answers", cases=len(cases), runs=args.runs, llm=args.llm
        ) as run:
            done = 0
            for _repeat in range(args.runs):
                this_run: list = []
                for case in cases:
                    try:
                        matches = hybrid_search(
                            corpus, embedder, case.question, limit=args.passages,
                            max_per_paper=config.ASK_MAX_PER_PAPER, **default_search_options(),
                        )
                        answer = answer_from_matches(
                            corpus, completion, case.question, matches
                        )
                    except (RuntimeError, OSError) as error:
                        # Score what was answered before the failure.
                        stopped = f"{type(error).__name__}: {error}"
                        break
                    this_run.append(AnsweredCase(
                        question=case.question, answer=answer,
                        expected_papers=case.expect_papers,
                    ))
                    done += 1
                    print(f"  answered {done}/{total}", end="\r", flush=True)
                if this_run:
                    per_run.append(this_run)
                    answered.extend(this_run)
                if stopped is not None:
                    break
            score = score_answers(answered)
            run.record(
                cases=score.cases, declined=score.declined,
                verified=score.with_verified_citation, fully_cited=score.fully_cited,
            )
        print(",".join(str(path) for path in args.cases) + "\n")
        print(score.render())
        if len(per_run) > 1:
            # One run cannot show its own spread.
            print("\n  per run, answers with a verified citation:")
            for number, batch in enumerate(per_run, start=1):
                got = score_answers(batch)
                print(f"    run {number}: {got.with_verified_citation}/{got.cases}"
                      f" ({got.with_verified_citation / max(got.cases, 1):.0%})")
        batches: dict[str, list] = {}
        for case in answered:
            batches.setdefault(source_by_question.get(case.question, "unknown"),
                               []).append(case)
        if len(batches) > 1:
            # How a batch was authored moves its score more than the system does.
            print("\n  by authoring batch:")
            for source, group in sorted(batches.items()):
                got = score_answers(group)
                print(f"    {source:<20} {got.cases:>4} answers, "
                      f"verified {_percent(got.with_verified_citation, got.cases)}, "
                      f"marked {_percent(got.fully_cited, got.cases)}, "
                      f"expected paper {_percent(got.cited_expected_paper, got.cases)}")
        if stopped is not None:
            print(f"\n  STOPPED after {len(answered)} answer(s): {stopped}")
        judge = None
        if args.judge:
            print("\n  Does each cited quote support its claim? Real pairs are scored")
            print("  beside mismatched control pairs.\n")
            # The judge is the measuring instrument, so no role setting moves it.
            judge = OllamaCompletion(args.llm or config.OLLAMA_MODEL)
            report = judge_with_control(
                answered, lambda system, user: judge.complete_text(system, user)
            )
            print(report.render())
        print(f"\n  {_usage_footer(completion, judge)}")

    if args.command == "index":
        embedder = FastEmbedEmbedder(model_name=args.model)
        with (CorpusStore(args.state) as corpus,
              record_run(corpus, "index", model=args.model, rebuild=args.rebuild) as run):
            model = embedder.model
            index = SqliteVecIndex(corpus.connection, model.dimensions)
            papers = SqlitePaperIndex(corpus.connection, model.dimensions)
            # Record the generation built from, so the next search finds it current.
            generation = corpus.chunk_generation()
            if args.rebuild:
                rebuilt = index.rebuild(model.model_id, generation)
                rebuilt_papers = papers.rebuild(model.model_id, generation)
                run.record(rebuilt=rebuilt, rebuilt_papers=rebuilt_papers,
                           model=model.model_id)
                print(
                    f"Rebuilt the index with {rebuilt} passage "
                    f"vectors and {rebuilt_papers} paper vectors."
                )
            else:
                change = index.sync(model.model_id, generation)
                paper_change = papers.sync(model.model_id, generation)
                run.record(added=change.added, removed=change.removed,
                           vectors=index.count(), model=model.model_id,
                           paper_vectors_added=paper_change.added,
                           paper_vectors_removed=paper_change.removed)
                print(f"Index synced: {change.added} added, {change.removed} removed; "
                      f"{index.count()} passage vectors, {papers.count()} paper vectors.")

    if args.command == "licenses":
        # Recorded in the run ledger like every other stage.
        with CorpusStore(args.state) as corpus, record_run(corpus, "licenses", limit=args.limit) as run:
            pending = corpus.base_ids_missing_license(args.limit)
            found = failed = 0
            for position, base_id in enumerate(pending):
                if position:
                    time.sleep(args.delay)  # arXiv asks callers to pace themselves
                try:
                    licence = fetch_license(base_id)
                    corpus.record_license(base_id, licence)
                    found += licence is not None
                except (OSError, ValueError) as error:
                    failed += 1
                    print(f"  ! {base_id}: {error}")
            run.record(looked_up=len(pending), found=found, failed=failed)
            summary = corpus.license_summary()
        print(f"Looked up {len(pending)} papers. Licences across the corpus:")
        for license_url, count in summary.items():
            url = None if license_url == "(none reported)" else license_url
            print(f"  {count:4}  [{license_class(url)}]  {license_url}")
        print(
            "  Only 'open' permits redistribution or training; "
            "'arxiv-nonexclusive' grants arXiv distribution rights, not you."
        )

    if args.command == "html":
        args.output_dir.mkdir(parents=True, exist_ok=True)
        fetched = missing = truncated = deferred = 0
        with CorpusStore(args.state) as corpus, record_run(corpus, "html", limit=args.limit) as run:
            pending = corpus.papers_without_html(args.limit)
            for position, arxiv_id in enumerate(pending):
                if position:
                    time.sleep(args.delay)
                try:
                    payload = fetch_html(arxiv_id)
                except (OSError, RuntimeError, ValueError) as error:
                    print(f"  ! {arxiv_id}: {error}")
                    continue
                # A write can lose a race with a long chunking transaction: defer
                # the paper to the next run rather than abort this one.
                try:
                    if payload is None:
                        # No TeX source, so no rendering; record that so it is not re-asked.
                        corpus.record_html_absent(arxiv_id, html_url_for(arxiv_id))
                        missing += 1
                        continue
                    path = args.output_dir / f"{arxiv_id.replace('/', '-')}.html"
                    path.write_bytes(payload)
                    source = HtmlSource(
                        arxiv_id=arxiv_id, url=html_url_for(arxiv_id), local_path=str(path),
                        sha256=hashlib.sha256(payload).hexdigest(), byte_count=len(payload),
                    )
                    # A rendering is only better input if it is the whole paper.
                    covered = html_completeness(corpus, source)
                    if covered < MIN_COMPLETENESS:
                        corpus.record_html_source(
                            source, usable=False,
                            note=f"rendering covers {covered:.0%} of the PDF text",
                        )
                        truncated += 1
                    else:
                        corpus.record_html_source(source)
                        fetched += 1
                except sqlite3.OperationalError as error:
                    deferred += 1
                    print(f"  ! {arxiv_id} deferred: {error}")
                    continue
                print(f"  fetched {fetched}/{len(pending)}", end="\r", flush=True)
        print(
            f"Fetched {fetched} usable HTML renderings; {missing} papers have none, "
            f"{truncated} were truncated by arXiv's conversion (both use the PDF)."
            + (f" {deferred} deferred to a later run because the database was busy."
               if deferred else "")
        )

    if args.command == "references":
        with CorpusStore(args.state) as corpus, record_run(corpus, "references", limit=args.limit) as run:
            pending = corpus.papers_without_references(args.limit)
            read = entries = 0
            for arxiv_id in pending:
                row = corpus.connection.execute(
                    "SELECT local_path, sha256 FROM html_sources WHERE arxiv_id = ?",
                    (arxiv_id,),
                ).fetchone()
                if row is None or row["local_path"] is None:
                    continue
                try:
                    found = references_from_file(Path(row["local_path"]), arxiv_id)
                except OSError as error:
                    print(f"  ! {arxiv_id}: {error}")
                    continue
                corpus.record_references(found, row["sha256"], for_papers=[arxiv_id])
                read += 1
                entries += len(found)
                print(f"  read {read}/{len(pending)}", end="\r", flush=True)
            total = corpus.reference_count()
            reading_list = corpus.most_cited_absent_papers(limit=args.reading_list)
        print(
            f"Read {entries} references from {read} papers; corpus holds {total}."
        )
        if reading_list:
            print("\nMost cited by this corpus and absent from it:")
            for cited, citations in reading_list:
                print(f"  {citations:>4} citing papers   arXiv:{cited}")

    if args.command == "serve":
        from verbatim.web import serve as serve_http

        serve_http(
            state=args.state, embedding_model=args.model,
            host=args.host, port=args.port,
        )

    if args.command == "sample":
        args.out.parent.mkdir(parents=True, exist_ok=True)
        model_id = FastEmbedEmbedder(model_name=args.model).model_id
        report = export_sample(
            args.state, args.out, papers=args.papers, model_id=model_id
        )
        print(f"Wrote {args.out}: {report.render()}")
        print(f"Try it with:  verbatim search 'your question' --state {args.out}")

    if args.command == "pipeline":
        fingerprint = chunker_fingerprint(config.CHUNK_SIZE, config.CHUNK_OVERLAP)
        model_id = FastEmbedEmbedder(model_name=args.model).model_id

        stages = (*STAGES, PRUNE_STAGE) if args.prune_pdfs else STAGES
        # A batched run needs as many rounds as it has batches.
        max_rounds = (
            args.max_rounds if args.max_rounds is not None
            else None if args.batch else MAX_ROUNDS
        )

        def pending() -> dict[str, int]:
            with CorpusStore(args.state) as corpus:
                counts = corpus.pipeline_stats(fingerprint, model_id)
                if args.prune_pdfs:
                    # Counted only when asked: it reads every passage's vector.
                    counts["pdfs_prunable"] = corpus.prunable_pdf_count(fingerprint, model_id)
                return counts

        rounds = run_pipeline(
            pending,
            state=str(args.state),
            stages=stages,
            max_rounds=max_rounds,
            batch=args.batch,
            # The stages that make, index and prune by vectors use the model counted above.
            stage_arguments={
                "embed": ("--model", args.model),
                "index": ("--model", args.model),
                "prune": ("--model", args.model),
            },
            # A stage takes everything pending, so a large one can run for hours.
            on_start=lambda name, waiting: print(
                f"  ...    {name:<12} "
                + ("running" if waiting is None else f"{waiting:>7,} pending"),
                flush=True,
            ),
            on_stage=lambda stage: print(
                f"  {'ok ' if stage.ok else 'FAILED'} {stage.name:<12}"
                f" {stage.pending_before:>7,} -> {stage.pending_after:>7,}",
                flush=True,
            ),
        )
        print()
        print(render_rounds(rounds))
        print()
        print(render_left(pending(), rounds, max_rounds=max_rounds, stages=stages))

    if args.command == "prune":
        from verbatim.pruning import describe_prune, describe_restore, prune_pdfs, restore_pdfs

        fingerprint = chunker_fingerprint(config.CHUNK_SIZE, config.CHUNK_OVERLAP)
        model_id = FastEmbedEmbedder(model_name=args.model).model_id
        with CorpusStore(args.state) as corpus, record_run(
            corpus, "prune", limit=args.limit, dry_run=args.dry_run, restore=args.restore
        ) as run:
            if args.restore:
                restored = restore_pdfs(corpus, limit=args.limit, delay=args.delay)
                run.record(restored=restored.restored, changed=restored.changed,
                           failed=len(restored.failed))
                message = describe_restore(restored)
            else:
                pruned = prune_pdfs(
                    corpus, fingerprint, model_id, limit=args.limit, dry_run=args.dry_run
                )
                run.record(deleted=pruned.deleted, bytes_freed=pruned.bytes_freed,
                           already_gone=pruned.already_gone, refused=len(pruned.refused))
                message = describe_prune(pruned, dry_run=args.dry_run)
        print(message)

    if args.command == "mcp":
        from verbatim.mcp_server import serve

        serve(state=args.state, embedding_model=args.model, llm=args.llm,
              allow_cloud=args.allow_cloud)

    if args.command == "runs":
        if args.mcp:
            # A model's bad argument is not a failed run, so this never exits non-zero.
            calls = ToolCallLog(args.state).recent(tool=args.command_filter, limit=args.limit)
            print(json.dumps(calls, indent=1) if args.json else render_runs(calls))
            return
        with CorpusStore(args.state) as corpus:
            listed = recent_runs(corpus, command=args.command_filter, limit=args.limit)
        if args.json:
            print(json.dumps(listed, indent=1))
        else:
            print(render_runs(listed))
        # A driver can stop on this rather than parsing prose.
        if any(run["ok"] is False for run in listed):
            raise SystemExit("error: the ledger contains a failed run")

    if args.command == "graph":
        from verbatim.tools import get_citations

        with CorpusStore(args.state) as corpus:
            if args.identifier is None:
                stats = corpus.citation_graph_stats()
                top = corpus.most_cited_held_papers(limit=args.top)
                degree = 2 * stats["edges"] / stats["papers"] if stats["papers"] else 0.0
                print(
                    f"  {stats['edges']:,} edges between held papers; "
                    f"{stats['connected_papers']:,} of {stats['papers']:,} papers "
                    f"({stats['connected_papers'] / (stats['papers'] or 1):.0%}) touch at "
                    f"least one; average degree {degree:.2f}"
                )
                if top:
                    print("\n  Most cited by this corpus, of the papers it holds:")
                    for cited_paper, citations in top:
                        print(
                            f"  {citations:>4} citing papers   "
                            f"arXiv:{cited_paper.arxiv_id}  {cited_paper.title}"
                        )
                return
            try:
                citers = get_citations(corpus, args.identifier, direction="cited_by", limit=args.limit)
            except ValueError as error:
                raise SystemExit(f"error: {error}") from error
            if citers is None:
                raise SystemExit(f"error: no paper in the corpus matches {args.identifier!r}")
            builds_on = get_citations(corpus, args.identifier, direction="references", limit=args.limit)
        print(f"arXiv:{citers['arxiv_id']}  {citers['title']}")
        # The identifier just resolved; the fallback guards a concurrent rewrite.
        cited = builds_on["papers"] if builds_on else []
        for label, related in (
            ("builds on (held here)", cited),
            ("cited by (held here)", citers["papers"]),
        ):
            print(f"\n  {label}: {len(related)}")
            for entry in related:
                print(f"    arXiv:{entry['arxiv_id']}  {entry['title']}")
        print(
            "\n  Only citations resolving into the corpus are shown; the paper's"
            "\n  full bibliography is longer."
        )

    if args.command == "grow":
        with (CorpusStore(args.state) as corpus,
              record_run(corpus, "grow", limit=args.limit, min_citations=args.min_citations) as run):
            wanted = [
                (cited, citations)
                for cited, citations in corpus.most_cited_absent_papers(limit=args.limit)
                if citations >= args.min_citations
            ]
            if not wanted:
                print(
                    "Nothing to add. Run 'verbatim references' first, or lower "
                    "--min-citations."
                )
                return
            if args.dry_run:
                print(f"Would add {len(wanted)} papers:")
                for cited, citations in wanted:
                    print(f"  {citations:>4} citing papers   arXiv:{cited}")
                return
            added = missing = 0
            for start in range(0, len(wanted), MAX_IDS_PER_REQUEST):
                batch = [cited for cited, _ in wanted[start : start + MAX_IDS_PER_REQUEST]]
                if start:
                    time.sleep(args.delay)
                papers = fetch_papers_by_id(batch)
                # arXiv silently omits identifiers it does not recognise, and a
                # reference can name a withdrawn or mistyped one.
                missing += len(batch) - len(papers)
                summary = corpus.upsert_papers(papers)
                added += summary.inserted
                print(f"  added {added}/{len(wanted)}", end="\r", flush=True)
        print(
            f"Added {added} papers the corpus was citing and did not hold"
            + (f"; {missing} identifiers arXiv did not recognise." if missing else ".")
        )
        print("Their PDFs and HTML are not fetched yet: run download, html, chunk, embed.")

    if args.command == "embed":
        embedder = FastEmbedEmbedder(
            model_name=args.model, with_context=args.with_context
        )
        with (CorpusStore(args.state) as corpus,
              record_run(corpus, "embed", model=args.model, batch_size=args.batch_size, limit=args.limit) as run):
            embedded = embed_pending(
                corpus,
                embedder,
                batch_size=args.batch_size,
                limit=args.limit,
                chunker_version=(
                    chunker_fingerprint(config.CHUNK_SIZE, config.CHUNK_OVERLAP)
                    if args.only_current else None
                ),
                on_progress=lambda done, total: print(
                    f"  embedded {done}/{total}", end="\r", flush=True
                ),
            )
            # Abstracts are embedded in the same pass, so the two indexes never drift.
            papers = embed_pending_papers(
                corpus,
                embedder,
                batch_size=args.batch_size,
                on_progress=lambda done, total: print(
                    f"  embedded {done}/{total} abstracts", end="\r", flush=True
                ),
            )
            model = embedder.model
            stored = corpus.embedding_count(model.model_id)
            stored_papers = corpus.paper_embedding_count(model.model_id)
            run.record(chunks_embedded=embedded, abstracts_embedded=papers,
                       vectors=stored, model=model.model_id)
        print(
            f"Embedded {embedded} new chunks and {papers} new abstracts with "
            f"{model.model_id} ({model.dimensions}d); corpus holds {stored} "
            f"passage vectors and {stored_papers} paper vectors."
        )

    if args.command == "search":
        papers = PaperFilter(since=args.since, category=args.category)
        with CorpusStore(args.state) as corpus:
            if args.mode == "keyword":
                matches = corpus.search_chunks(
                    args.query,
                    limit=args.limit,
                    arxiv_id=args.arxiv_id,
                    match=args.match,
                    include_references=args.include_references,
                    papers=papers,
                )
            else:
                search = vector_search if args.mode == "vector" else hybrid_search
                extra = (
                    {**_search_options(args), "use_titles": args.use_titles}
                    if args.mode == "hybrid"
                    else {}
                )
                matches = search(
                    corpus,
                    FastEmbedEmbedder(model_name=args.model),
                    args.query,
                    limit=args.limit,
                    arxiv_id=args.arxiv_id,
                    include_references=args.include_references,
                    papers=papers,
                    **extra,
                )
        # Hybrid search reranks inside its pool; a single leg reranks what it found.
        if args.rerank and args.mode != "hybrid" and matches:
            matches = rerank(
                shared_reranker(args.rerank), args.query, matches, limit=args.limit
            )
        if not matches:
            print(f"No passages matched {args.query!r}.")
        for rank, match in enumerate(matches, start=1):
            print(format_match(rank, match, full=args.full))
    if args.command == "ask":
        _ask(args, parser)

    if args.command == "report":
        _report(args, parser)

    if args.command == "chunk":
        if args.manifest is not None:
            chunks = extract_pdf_chunks(
                load_download_manifest(args.manifest),
                chunk_size=args.chunk_size,
                overlap=args.overlap,
            )
            save_chunks(chunks, args.output)
            print(f"Saved {len(chunks)} page-aware chunks to {args.output}")
        else:
            fingerprint = chunker_fingerprint(args.chunk_size, args.overlap)
            with (CorpusStore(args.state) as corpus,
                  record_run(corpus, "chunk", limit=args.limit, batch_size=args.batch_size) as run):
                # HTML first: a paper with a rendering is never chunked from its PDF.
                html_pending = corpus.html_sources_pending_chunking(
                    fingerprint, limit=args.limit
                )
                html_written = 0
                for start in range(0, len(html_pending), args.batch_size):
                    batch = html_pending[start : start + args.batch_size]
                    produced = extract_html_chunks(
                        batch, chunk_size=args.chunk_size, overlap=args.overlap
                    )
                    corpus.record_chunks(
                        produced, for_papers=[source.arxiv_id for source in batch]
                    )
                    corpus.mark_html_chunked(batch, fingerprint)
                    html_written += len(produced)
                    print(f"  chunked {min(start + len(batch), len(html_pending))}"
                          f"/{len(html_pending)} HTML", end="\r", flush=True)
                remaining = None if args.limit is None else max(args.limit - len(html_pending), 0)
                pending = (
                    [] if remaining == 0
                    else corpus.pending_chunking(
                        fingerprint,
                        limit=remaining,
                        require_html_checked=args.only_checked,
                    )
                )
                # Batches bound peak memory (about 11 MB per PDF) and commit as they
                # go, so an interrupted run resumes.
                written = 0
                for start in range(0, len(pending), args.batch_size):
                    batch = pending[start : start + args.batch_size]
                    produced = extract_pdf_chunks(
                        batch, chunk_size=args.chunk_size, overlap=args.overlap
                    )
                    corpus.record_chunks(
                        produced, for_papers=[download.arxiv_id for download in batch]
                    )
                    corpus.mark_chunked(batch, fingerprint)
                    written += len(produced)
                    print(
                        f"  chunked {min(start + len(batch), len(pending))}/{len(pending)} PDFs",
                        end="\r",
                        flush=True,
                    )
                exported = save_chunks(corpus.iter_chunks(), args.output)
            print(
                f"Chunked {len(html_pending)} HTML renderings and {len(pending)} PDFs "
                f"into {html_written + written} new passages; corpus holds "
                f"{exported}. Exported to {args.output}"
            )


def _search_options(args: argparse.Namespace) -> dict[str, object]:
    """The default search, as `ask` and `search`'s flags adjust it."""
    options = {
        **default_search_options(),
        "use_graph": args.use_graph,
        "use_compare": args.use_compare,
    }
    if args.no_rerank:
        options["reranker"] = None
    elif getattr(args, "rerank", None):
        options["reranker"] = shared_reranker(args.rerank)
    return options


def _flag_quotations(answer: Answer) -> None:
    """Quoted phrases the check changed or found elsewhere, shown as rejected citations are."""
    for problem in answer.quotation_problems:
        print(f"\n! {problem.describe()}: {problem.quote[:80]!r}")


def _refuse_ignored(mode: str, reason: str, given: dict[str, bool]) -> None:
    """Refuse flags a routed `ask` would parse and then silently ignore."""
    named = [flag for flag, present in given.items() if present]
    if named:
        raise SystemExit(
            f"error: {', '.join(named)} has no effect with {mode}; {reason}. "
            f"Drop {'it' if len(named) == 1 else 'them'}, or drop {mode}."
        )


def _percent(part: int, whole: int) -> str:
    return f"{part / max(whole, 1):.0%}"


LATEST_RUN = "latest"  # `ask --resume` with no id: the run stopped last
# ask's settings: how a run was asked, as plain values, kept with its checkpoints;
# with the corpus it read ("state"), on which alone it can be resumed.
ASK_SETTINGS = ("passages", "arxiv_id", "model", "llm", "use_graph", "no_rerank", "use_compare",
                "include_references", "no_subject_check", "max_per_paper", "deep", "plan", "tools")
# What --resume, --stopped and --discard do, for refusing a question or a flag
# one of them would ignore.
ASK_ONLY = {"--resume": ("--resume goes on with a stopped run's own question",
                         "a resumed run keeps the settings it was asked with"),
            "--stopped": ("--stopped lists the stopped runs", "it only lists the stopped runs"),
            "--discard": ("--discard removes stopped runs", "it only deletes stopped runs")}


def ask_settings(args: argparse.Namespace) -> dict[str, Any]:
    """How a run was asked, as plain values kept with its checkpoints: ask's
    settings, and the corpus it reads, on which alone it can be resumed."""
    return {name: getattr(args, name) for name in ASK_SETTINGS} | {"state": str(args.state.resolve())}


def _ask(args: argparse.Namespace, parser: argparse.ArgumentParser) -> None:
    """Answer a question through v2's team, go on with a run stopped short, or
    list or delete the runs stopped short.

    Every result that is not complete says so first (I2), then the answer, its
    references and what it rests on, as v1 shows them, then which agents worked
    and what the run cost, from its ledger (I5).
    """
    from contextlib import ExitStack
    from uuid import uuid4

    from verbatim.agents import runner
    from verbatim.agents.runtime import checkpoints

    if args.supervisor is not None:
        raise SystemExit("error: --supervisor is gone: v2 answers through one supervisor, its Lead. "
                         "Drop --supervisor.")
    named = [flag for flag, given in (("--resume", args.resume is not None), ("--stopped", args.stopped),
                                      ("--discard", args.discard is not None)) if given]
    if len(named) > 1:
        raise SystemExit("error: name one of --resume, --stopped and --discard")
    if named:
        mode = named[0]
        no_question, no_flags = ASK_ONLY[mode]
        if args.question is not None:
            raise SystemExit(f"error: {no_question}; drop the question.")
        parsed, defaults = vars(args), vars(parser.parse_args(["ask"]))
        _refuse_ignored(mode, no_flags, {
            f"--{name.replace('_', '-')}": parsed[name] != defaults[name]
            for name in ASK_SETTINGS if name != "use_graph"} | {"--no-graph": not args.use_graph})
    elif args.question is None:
        raise SystemExit("error: ask needs a question, or --resume to go on with a stopped run.")
    if args.arxiv_id is not None:
        for flag, given in (("--plan", args.plan), ("--tools", args.tools)):
            if given:
                raise SystemExit(f"error: {flag} has no effect with --arxiv-id: a run kept to one "
                                 "paper does no research. Drop one of the two.")
    if args.stopped:
        _list_stopped(args.state)
        return
    if args.discard:
        _discard_stopped(args.discard)
        return
    with (CorpusStore(args.state) as corpus, checkpoints(config.CHECKPOINTS_PATH) as saver,
          ExitStack() as held):
        if args.resume is not None:
            thread = runner.latest_thread(saver) if args.resume == LATEST_RUN else args.resume
            saved = runner.saved_settings(saver, thread) if thread else None
            if saved is None:
                raise SystemExit("error: no stopped run to resume" if thread is None
                                 else f"error: no stopped run {thread}")
            question, settings = saved
            if "state" not in settings:
                raise SystemExit(f"error: run {thread} was saved before runs kept the corpus they read, so "
                                 f"it cannot be held to this one: delete it with `verbatim ask --discard {thread}`")
            if settings["state"] != str(args.state.resolve()):
                raise SystemExit(f"error: this run read {settings['state']}: resume it with "
                                 f"--state {settings['state']}")
        else:
            thread, question = uuid4().hex[:12], args.question
            settings = ask_settings(args)
        _go(corpus, saver, held, thread, question, settings, resumed=args.resume is not None)


def _go(corpus: CorpusStore, saver: Any, held: Any, thread: str, question: str, settings: dict[str, Any], *,
        resumed: bool) -> None:
    """Run a v2 run asked with `settings` (an ask's or a team's) on `thread`, or go
    on with it, and show it: held before anything is recorded, so a run going on
    elsewhere is refused, not failed; recorded in the runs table as its command."""
    from verbatim.agents import ask_graph, runner
    from verbatim.agents.runtime import RunInProgress, holding
    from verbatim.agents.scoped import ScopedCorpus

    try:
        held.enter_context(holding(saver, thread))
    except RunInProgress as error:
        raise SystemExit(f"error: {error}") from None
    if resumed:
        print(f"going on with run {thread}: {question}", file=sys.stderr)
    scope = ScopedCorpus(corpus)
    deps = ask_graph.ask_deps(settings, scope, FastEmbedEmbedder(model_name=settings["model"]),
                              RoleCompletion(settings["llm"]))
    team = settings.get("team")
    with record_run(corpus, "team" if team else "ask", model=settings["model"], llm=settings["llm"],
                    passages=settings["passages"], thread=thread, resumed=resumed,
                    **({"tasks": team["tasks"]} if team else {})) as recorded:
        try:
            outcome = runner.run(question, deps, saver=saver, thread_id=thread, settings=settings, resume=resumed)
        except KeyboardInterrupt:
            print(f"\nstopped: go on with `verbatim ask --resume {thread}`", file=sys.stderr)
            raise SystemExit(130) from None
        drafts = outcome.state.get("drafts", [])
        matches = ask_graph.shown_passages(scope, outcome)
        evidence = describe_evidence(corpus, question, matches, subject=outcome.state.get("subject"),
                                     closeness=outcome.state.get("closeness"))
        answer = outcome.answer
        recorded.record(status=outcome.status, attempts=len(drafts), calls=outcome.cost.calls,
                        passages=len(matches), papers=len({m.chunk.arxiv_id for m in matches}),
                        citations=len(answer.citations) if answer else 0,
                        rejected=len(answer.rejected) if answer else 0,
                        declined=outcome.status == ABSTAINED or bool(answer and answer.declined))
        _print_outcome(outcome, evidence, team=team is not None)
        if outcome.error is not None:
            # As v1 failed: recorded as a failure, and the command exits with it.
            print(f"  the run is saved: go on with `verbatim ask --resume {thread}`", file=sys.stderr)
            raise outcome.error


def team_settings(args: argparse.Namespace) -> dict[str, Any]:
    """A team run's settings: ask's defaults for everything team has no flag for,
    its corpus and models, and its --tasks, --needs and --max-steps. (The question
    is not a setting, and is kept out of ask's parser, which would read one that
    starts with a dash as a flag.)"""
    asked = build_parser().parse_args(["ask", "--state", str(args.state), "--model", args.model,
                                       *(["--llm", args.llm] if args.llm else [])])
    return ask_settings(asked) | {"team": {"tasks": args.tasks, "needs": args.needs, "max_steps": args.max_steps}}


def _team_run(args: argparse.Namespace) -> None:
    """`verbatim team`: v2's Lead, asked to split the question into parts and
    research each, with a skeptic on what most needs testing, then the writer
    (ask_graph.TEAM_INSTRUCTION). It is shown, saved and resumed as an ask is."""
    from contextlib import ExitStack
    from uuid import uuid4

    from verbatim.agents.runtime import checkpoints

    for flag, value in (("--tasks", args.tasks), ("--needs", args.needs), ("--max-steps", args.max_steps)):
        if value < 1:
            raise SystemExit(f"error: {flag} must be at least 1")
    with (CorpusStore(args.state) as corpus, checkpoints(config.CHECKPOINTS_PATH) as saver,
          ExitStack() as held):
        _go(corpus, saver, held, uuid4().hex[:12], args.question, team_settings(args), resumed=False)


# gaps' settings, as report's: how a gaps run was asked, kept with its checkpoints,
# the papers it hides among them, with the corpus it read ("state").
GAPS_SETTINGS = ("limit", "queries", "hide", "model", "llm")
GAPS_ONLY = {"--resume": ("--resume goes on with a stopped gaps run's own topic",
                          "a resumed gaps run keeps the settings it was asked with"),
             "--stopped": ("--stopped lists the stopped gaps runs", "it only lists the stopped gaps runs"),
             "--discard": ("--discard removes stopped gaps runs", "it only deletes stopped gaps runs")}


def gaps_settings(args: argparse.Namespace) -> dict[str, Any]:
    """How a gaps run was asked, as plain values kept with its checkpoints: gaps'
    settings, and the corpus it reads, on which alone it can be resumed."""
    return {name: getattr(args, name) for name in GAPS_SETTINGS} | {"state": str(args.state.resolve())}


def _gaps(args: argparse.Namespace, parser: argparse.ArgumentParser) -> None:
    """Propose a topic's gaps and try to refute each through v2's gaps graph, go on
    with a gaps run stopped short, or list or delete those stopped short."""
    from contextlib import ExitStack
    from uuid import uuid4

    from verbatim.agents import runner
    from verbatim.agents.runtime import checkpoints

    named = [flag for flag, given in (("--resume", args.resume is not None), ("--stopped", args.stopped),
                                      ("--discard", args.discard is not None)) if given]
    if len(named) > 1:
        raise SystemExit("error: name one of --resume, --stopped and --discard")
    if named:
        mode = named[0]
        no_topic, no_flags = GAPS_ONLY[mode]
        if args.topic is not None:
            raise SystemExit(f"error: {no_topic}; drop the topic.")
        parsed, defaults = vars(args), vars(parser.parse_args(["gaps"]))
        _refuse_ignored(mode, no_flags, {f"--{name}": parsed[name] != defaults[name] for name in GAPS_SETTINGS})
    elif args.topic is None:
        raise SystemExit("error: gaps needs a topic, or --resume to go on with a stopped gaps run.")
    if args.stopped:
        _list_stopped(args.state, "gaps")
        return
    if args.discard:
        _discard_stopped(args.discard)
        return
    with (CorpusStore(args.state) as corpus, checkpoints(config.CHECKPOINTS_PATH) as saver,
          ExitStack() as held):
        if args.resume is not None:
            thread = runner.latest_thread(saver, "gaps") if args.resume == LATEST_RUN else args.resume
            saved = runner.saved_settings(saver, thread, "gaps") if thread else None
            if saved is None:
                raise SystemExit("error: no stopped gaps run to resume" if thread is None
                                 else f"error: no stopped gaps run {thread}")
            topic, settings = saved
            if settings["state"] != str(args.state.resolve()):
                raise SystemExit(f"error: this gaps run read {settings['state']}: resume it with "
                                 f"--state {settings['state']}")
        else:
            thread, topic, settings = uuid4().hex[:12], args.topic, gaps_settings(args)
        _find_gaps(corpus, saver, held, thread, topic, settings, resumed=args.resume is not None)


def _find_gaps(corpus: CorpusStore, saver: Any, held: Any, thread: str, topic: str, settings: dict[str, Any], *,
               resumed: bool) -> None:
    """Find a topic's gaps as asked with `settings` on `thread`, or go on with them,
    and show them: held before anything is recorded, so a run going on elsewhere is
    refused, not failed; recorded in the runs table as `gaps`. v1's Prospector and
    Falsifiers, the verdicts by code (I6), and the papers it was asked to hide out of
    every agent's reach in every session (I11). Shown as v1 shows them, led by the
    run's mark when it is not complete (I2), then which agents worked and what it
    cost (I5)."""
    from verbatim.agents import gaps_graph, runner
    from verbatim.agents.runtime import RunInProgress, holding
    from verbatim.agents.scoped import ScopedCorpus
    from verbatim.gaps import REFUTED, STANDS, Effort, Finding, Gap, render

    try:
        held.enter_context(holding(saver, thread))
    except RunInProgress as error:
        raise SystemExit(f"error: {error}") from None
    try:
        scope = ScopedCorpus(corpus, settings["hide"])
    except ValueError as error:  # v1 hid a paper the corpus does not hold, which hid nothing
        raise SystemExit(f"error: {error}") from None
    if resumed:
        print(f"going on with gaps run {thread}: {topic}", file=sys.stderr)
    deps = gaps_graph.gaps_deps(settings, scope, FastEmbedEmbedder(model_name=settings["model"]),
                                RoleCompletion(settings["llm"]))
    with record_run(corpus, "gaps", topic=topic, limit=settings["limit"], llm=settings["llm"], thread=thread,
                    resumed=resumed) as recorded:
        try:
            outcome = runner.run(topic, deps, saver=saver, thread_id=thread, settings=settings, resume=resumed)
        except KeyboardInterrupt:
            print(f"\nstopped: go on with `verbatim gaps --resume {thread}`", file=sys.stderr)
            raise SystemExit(130) from None
        found, rejected = outcome.state.get("findings", []), outcome.state.get("rejected", [])
        recorded.record(status=outcome.status, proposed=len(found),
                        refuted=sum(item.verdict == REFUTED for item in found),
                        stood=sum(item.verdict == STANDS for item in found), unfalsifiable=len(rejected),
                        calls=outcome.cost.calls)
        if mark := marking(outcome.status):
            print(f"[{mark}] {outcome.reason}".rstrip())
        if outcome.status != ERROR:
            print(f"{topic}\n")
            print(render([Finding(gap=Gap(topic=topic, claim=item.claim), verdict=item.verdict,
                                  effort=Effort(item.queries, item.papers, item.passages),
                                  citation=item.citation, reason=item.reason) for item in found], rejected))
            if settings["hide"]:
                print(f"\n  {len(settings['hide'])} paper(s) were hidden from every agent."
                      "\n  A gap that stands here is only absent from what they could reach.")
        print(f"\n  the team: {_team_line(outcome)}")
        print(f"  {_spent_footer(outcome.cost)}")
        if outcome.error is not None:
            # As v1 failed: recorded as a failure, and the command exits with it.
            print(f"  the run is saved: go on with `verbatim gaps --resume {thread}`", file=sys.stderr)
            raise outcome.error


# report's settings, as ask's: how a report was asked, kept with its checkpoints,
# with the corpus it read ("state"). --out is where it is written, not how.
REPORT_SETTINGS = ("sections", "passages", "max_per_paper", "use_compare", "no_subject_check", "workers", "agents",
                   "critic", "max_tokens", "max_seconds", "max_attempts", "model", "llm")
REPORT_ONLY = {"--resume": ("--resume goes on with a stopped report's own topic",
                            "a resumed report keeps the settings it was asked with"),
               "--stopped": ("--stopped lists the stopped reports", "it only lists the stopped reports"),
               "--discard": ("--discard removes stopped reports", "it only deletes stopped reports")}


def report_settings(args: argparse.Namespace) -> dict[str, Any]:
    """How a report was asked, as plain values kept with its checkpoints: report's
    settings, and the corpus it reads, on which alone it can be resumed."""
    return {name: getattr(args, name) for name in REPORT_SETTINGS} | {"state": str(args.state.resolve())}


def _report(args: argparse.Namespace, parser: argparse.ArgumentParser) -> None:
    """Write a review through v2's report graph, go on with one stopped short, or
    list or delete the stopped reports. Each section's start is printed as v1
    printed it, then the review in v1's markdown, led by its mark when it is not
    complete (I2), ending with how it was made; then which agents worked and what
    it cost, from its ledger (I5)."""
    from contextlib import ExitStack
    from uuid import uuid4

    from verbatim.agents import runner
    from verbatim.agents.runtime import checkpoints

    if args.supervisor is not None:
        raise SystemExit("error: --supervisor is gone: v2 writes a report through one graph, its sections planned "
                         "by the Editor and written by the team. Drop --supervisor.")
    named = [flag for flag, given in (("--resume", args.resume is not None), ("--stopped", args.stopped),
                                      ("--discard", args.discard is not None)) if given]
    if len(named) > 1:
        raise SystemExit("error: name one of --resume, --stopped and --discard")
    if named:
        mode = named[0]
        no_topic, no_flags = REPORT_ONLY[mode]
        if args.topic is not None:
            raise SystemExit(f"error: {no_topic}; drop the topic.")
        parsed, defaults = vars(args), vars(parser.parse_args(["report"]))
        given = {f"--{name.replace('_', '-')}": parsed[name] != defaults[name] for name in REPORT_SETTINGS}
        _refuse_ignored(mode, no_flags, given | ({} if mode == "--resume" else {"--out": args.out is not None}))
    elif args.topic is None:
        raise SystemExit("error: report needs a topic, or --resume to go on with a stopped report.")
    if args.stopped:
        _list_stopped(args.state, "report")
        return
    if args.discard:
        _discard_stopped(args.discard)
        return
    with (CorpusStore(args.state) as corpus, checkpoints(config.CHECKPOINTS_PATH) as saver,
          ExitStack() as held):
        if args.resume is not None:
            thread = runner.latest_thread(saver, "report") if args.resume == LATEST_RUN else args.resume
            saved = runner.saved_settings(saver, thread, "report") if thread else None
            if saved is None:
                raise SystemExit("error: no stopped report to resume" if thread is None
                                 else f"error: no stopped report {thread}")
            topic, settings = saved
            if settings["state"] != str(args.state.resolve()):
                raise SystemExit(f"error: this report read {settings['state']}: resume it with "
                                 f"--state {settings['state']}")
        else:
            thread, topic, settings = uuid4().hex[:12], args.topic, report_settings(args)
        _write_report(corpus, saver, held, thread, topic, settings, out=args.out, resumed=args.resume is not None)


def _write_report(corpus: CorpusStore, saver: Any, held: Any, thread: str, topic: str, settings: dict[str, Any], *,
                  out: Path | None, resumed: bool) -> None:
    """Write a report asked with `settings` on `thread`, or go on with it, and show
    it: held before anything is recorded, so one going on elsewhere is refused, not
    failed; recorded in the runs table as `report`. Each section has a model client
    of its own (report_graph.ReportDeps)."""
    from verbatim.agents import report_graph, runner
    from verbatim.agents.runtime import RunInProgress, holding
    from verbatim.agents.scoped import ScopedCorpus
    from verbatim.report import render_markdown

    try:
        held.enter_context(holding(saver, thread))
    except RunInProgress as error:
        raise SystemExit(f"error: {error}") from None
    if resumed:
        print(f"going on with report {thread}: {topic}", file=sys.stderr)
    planned: list[str] = []

    def progress(name: str, data: dict[str, Any]) -> None:
        if name == "planned":
            planned[:] = data["sections"]
        elif name == "working":
            print(f"  [{data['index'] + 1}{f'/{len(planned)}' if planned else ''}] {data['heading']}", flush=True)
        elif name == "sent_back":
            print("  going back to section " + ", ".join(str(index + 1) for index in data["sections"]), flush=True)

    deps = report_graph.report_deps(settings, ScopedCorpus(corpus), FastEmbedEmbedder(model_name=settings["model"]),
                                    RoleCompletion(settings["llm"]), lambda index: RoleCompletion(settings["llm"]),
                                    progress=progress)
    with record_run(corpus, "report", model=settings["model"], llm=settings["llm"], sections=settings["sections"],
                    agents=settings["agents"], thread=thread, resumed=resumed) as recorded:
        try:
            outcome = runner.run(topic, deps, saver=saver, thread_id=thread, settings=settings, resume=resumed)
        except KeyboardInterrupt:
            print(f"\nstopped: go on with `verbatim report --resume {thread}`", file=sys.stderr)
            raise SystemExit(130) from None
        shown = outcome.sections
        recorded.record(status=outcome.status, sections=len(shown),
                        citations=sum(len(section.answer.citations) for section in shown if section.answer),
                        rejected=sum(len(section.answer.rejected) for section in shown if section.answer),
                        declined=sum(section.answer is None or section.answer.declined or section.status == ABSTAINED
                                     for section in shown),
                        escalations=sum(bool(section.round) for section in outcome.state.get("sections", [])),
                        calls=outcome.cost.calls)
        mark = marking(outcome.status)
        lead = f"[{mark}] {outcome.reason}".rstrip() if mark else ""
        if outcome.status == ERROR:
            print(lead)
        else:
            document = render_markdown(report_graph.as_report(outcome, corpus),
                                       ledger=report_graph.ReportTrace(outcome))
            document = f"{lead}\n\n{document}" if lead else document
            if out is not None:
                out.parent.mkdir(parents=True, exist_ok=True)
                out.write_text(document + "\n", encoding="utf-8")
                if lead:
                    print(lead)
                print(f"Wrote {out}")
            else:
                print()
                print(document)
        print(f"\n  the team: {_team_line(outcome)}")
        print(f"  {_spent_footer(outcome.cost)}")
        if outcome.error is not None:
            # As v1 failed: recorded as a failure, and the command exits with it.
            print(f"  the report is saved: go on with `verbatim report --resume {thread}`", file=sys.stderr)
            raise outcome.error


def _list_stopped(state: Path, kind: str = "ask") -> None:
    """The runs of this kind stopped short, the latest first: id, when last saved,
    what they spent, their question or topic, and the corpus each read when it is
    not `state` (or that it is not known, for a run saved before runs kept it)."""
    from verbatim.agents import runner
    from verbatim.agents.runtime import checkpoints

    noun = {"report": "report", "gaps": "gaps run"}.get(kind, "run")
    with checkpoints(config.CHECKPOINTS_PATH) as saver:
        found = runner.stopped(saver, kind)
    if not found:
        print(f"no stopped {noun}s")
        return
    print(f"{len(found)} stopped {noun}{'s' if len(found) != 1 else ''}, the latest first; "
          f"go on with one with `verbatim {kind} --resume RUN`")
    here = str(state.resolve())
    for item in found:
        spent_so_far = "still going" if item.running else f"{item.calls} model call{'s' if item.calls != 1 else ''}"
        read = item.settings.get("state")
        print(f"{item.thread}  {item.saved.astimezone():%Y-%m-%d %H:%M}  {spent_so_far}  {item.question}"
              + ("  (team)" if item.settings.get("team") else "")
              + ("  (corpus not recorded)" if read is None else f"  (read {read})" if read != here else ""))


def _discard_stopped(threads: Sequence[str]) -> None:
    """Delete stopped runs; a run going on in another process is refused."""
    from verbatim.agents import runner
    from verbatim.agents.runtime import RunInProgress, checkpoints

    with checkpoints(config.CHECKPOINTS_PATH) as saver:
        for thread in threads:
            try:
                runner.discard(saver, thread)
            except (RunInProgress, ValueError) as error:
                raise SystemExit(f"error: {error}") from None
            print(f"discarded {thread}")


def _print_outcome(outcome: Any, evidence: Any, *, team: bool = False) -> None:
    """A result as `ask` shows it: its mark if not complete (I2), the answer, its
    references and what it rests on, as v1 shows them, which agents made the
    calls, and what the run cost, from its ledger (I5). A team run says, as v1's
    team did, how many citations rest on a passage only the skeptic found."""
    mark = marking(outcome.status)
    if mark:
        print(f"[{mark}] {outcome.reason}".rstrip())
    answer = outcome.answer
    if answer is not None:
        print(answer.text)
        if answer.citations:
            print("\nReferences")
            print(render_bibliography(answer.citations))
    if outcome.status != ERROR:
        for line in evidence.lines(answered=answer is not None):
            print(f"  {line}")
    subject, closeness = outcome.state.get("subject"), outcome.state.get("closeness")
    if subject and closeness is not None and closeness < config.SUBJECT_WARN_BELOW:
        print(f"\n  ! these passages are about: {subject}")
        print(f"    which may not be what you asked ({closeness:.2f} similarity)")
    if answer is not None:
        for item in answer.rejected:
            print(f"\n! rejected citation ({item.reason}): {item.quoted_text[:80]!r}")
        _flag_quotations(answer)
    if team and answer is not None:
        only, cited = from_skeptic(outcome.state.get("board", []), answer)
        print(f"\n  {only} of {cited} citation{'s' * (cited != 1)} rest on a passage only the skeptic found")
    print(f"\n  the team: {_team_line(outcome)}")
    print(f"  {_spent_footer(outcome.cost)}")


def from_skeptic(board: Sequence[Any], answer: Any) -> tuple[int, int]:
    """The citations resting on a passage only the skeptic found (its finds alone
    are adversarial), and every citation: v1's team reported the same share."""
    adversarial = {evidence.chunk_id for evidence in board if not evidence.direct}
    cited = [citation.chunk_id for citation in answer.citations]
    return sum(chunk in adversarial for chunk in cited), len(cited)


def _team(ledger: Sequence[Step]) -> str:
    """Which agents made the model calls, in order, a run of calls by one agent once."""
    names = [step.name for step in ledger if step.kind == "model"]
    runs = [(name, len(list(group))) for name, group in itertools.groupby(names)]
    return ", ".join(name if count == 1 else f"{name} ({count} calls)" for name, count in runs) or "no model call"


def _team_line(outcome: Any) -> str:
    """Which agents made the run's calls, and how many more its stopped sessions
    made in nodes that never finished (runner.Outcome.lost)."""
    lost = len(outcome.lost)
    return _team(outcome.ledger) + (f"; {lost} more call{'s' if lost != 1 else ''} made in a session that stopped"
                                     if lost else "")


def _spent_footer(cost: Cost) -> str:
    """What a run cost, from its ledger: the footer v1's clients' counters print."""
    return (f"{cost.calls} model call{'s' if cost.calls != 1 else ''}, {cost.tokens_in:,} tokens in, "
            f"{cost.tokens_out:,} out, {cost.seconds:.1f}s in the model")


def _usage_footer(*clients: object) -> str:
    """What the run cost across every client used; clients without usage are skipped."""
    counted = [getattr(client, "usage", None) for client in clients]
    present = [usage for usage in counted if usage is not None]
    if not present:
        return "cost not reported"
    calls = sum(u.calls for u in present)
    return (
        f"{calls} model call{'s' if calls != 1 else ''}, "
        f"{sum(u.prompt_tokens for u in present):,} tokens in, "
        f"{sum(u.output_tokens for u in present):,} out, "
        f"{sum(u.seconds for u in present):.1f}s in the model"
    )


def _line_completion(model: str | None) -> Callable[[str, str], str]:
    """A plain-text completion, for query rewriting: the planner's work."""
    completion = OllamaCompletion(config.role_model("planner", model))
    return lambda system, user: completion.complete_text(system, user)


def format_match(rank: int, match: ChunkMatch, *, full: bool = False) -> str:
    """Render one hit with the paper version, location and URL it came from."""
    chunk = match.chunk
    where_in_paper = render_locator(
        chunk.source_kind, chunk.page_number, chunk.section_path
    )
    header = (
        f"{rank}. arXiv:{chunk.arxiv_id}  {where_in_paper}  "
        f"[chars {chunk.char_start}-{chunk.char_end}]  score {match.score:.2f}"
    )
    # The deepest heading only; the outermost is the paper title.
    section = chunk.section_path.split(" > ")[-1] if chunk.section_path else ""
    where = f"   {chunk.source_url}  ({chunk.license_url or 'no licence reported'})"
    if section and section not in where_in_paper:
        where += f"\n   section: {section}"
    body = chunk.text if full else match.snippet
    return f"{header}\n{where}\n   {body}\n"


def _merge_downloads(
    existing_downloads: list[DownloadedPaper], new_downloads: list[DownloadedPaper]
) -> list[DownloadedPaper]:
    """Merge snapshot downloads, keeping the newest record per paper."""
    by_id = {download.arxiv_id: download for download in existing_downloads}
    by_id.update({download.arxiv_id: download for download in new_downloads})
    return list(by_id.values())


def html_completeness(corpus: CorpusStore, source: HtmlSource) -> float:
    """How much of its PDF's text a rendering covers, by length.

    Plain extraction suffices: only a length is needed, and layout extraction is slow.
    """
    download = corpus.download_for(source.arxiv_id)
    if download is None:
        return 1.0  # no PDF to compare against
    try:
        pdf_text = normalize_page_text(
            " ".join(extract_plain_pages_from_pdf(Path(download.local_path)))
        )
        html_text = " ".join(
            section.text
            for section in parse_html_sections(
                Path(source.local_path).read_text(encoding="utf-8", errors="replace")
            )
        )
    except (OSError, RuntimeError, ValueError):
        return 1.0  # unreadable PDF is not evidence against the rendering
    return completeness(len(html_text), len(pdf_text))


def format_stats(counts: dict[str, int]) -> str:
    """Render pipeline counts as a table of done-versus-remaining per stage."""
    gigabytes = counts["bytes_on_disk"] / 1e9
    rows = [
        ("papers", f"{counts['papers']:,}", f"{counts['papers_current']:,} current", ""),
        ("licences", f"{counts['licences_known']:,} known",
         f"{counts['licences_pending']:,} to look up", "verbatim licenses"),
        ("pdfs",
         f"{counts['downloaded']:,} ({gigabytes:.1f} GB)"
         + (f", {counts['pdfs_pruned']:,} deleted after ingest"
            f" ({counts['bytes_pruned'] / 1e9:.1f} GB freed)"
            if counts.get("pdfs_pruned") else "")
         + (f", {counts['downloads_unavailable']:,} arXiv has none for"
            if counts["downloads_unavailable"] else ""),
         f"{counts['downloads_pending']:,} to fetch", "verbatim download"),
        ("html", f"{counts['html_available']:,} ({counts['html_absent']:,} have none)",
         f"{counts['html_pending']:,} to check", "verbatim html"),
        ("references", f"{counts['references']:,}",
         f"{counts['references_pending']:,} papers to read", "verbatim references"),
        ("chunks", f"{counts['chunks']:,} "
                   f"({counts['chunks_body']:,} body / {counts.get('chunks_tables', 0):,} tables"
                   f" / {counts['chunks_references']:,} refs)",
         f"{counts['chunking_pending']:,} papers to chunk", "verbatim chunk"),
        ("vectors", f"{counts['vectors']:,}",
         f"{counts['embedding_pending']:,} to embed", "verbatim embed"),
    ]
    width = max(len(row[1]) for row in rows)
    lines = [f"  {'stage':<10} {'done':<{width}}  {'remaining':<22} next"]
    for stage, done, remaining, command in rows:
        lines.append(f"  {stage:<10} {done:<{width}}  {remaining:<22} {command}")
    return "\n".join(lines)


if __name__ == "__main__":  # pragma: no cover - module entry point
    # Needed for `python -m verbatim.cli`, which the pipeline uses to run stages.
    main()
