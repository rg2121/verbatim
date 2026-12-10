# Verbatim

A local-first research assistant for arXiv papers, named for the one thing it
guarantees: a quote either appears word for word in the passage it cites, or it
is thrown out.

![Sixty seconds against the sample corpus: stats, a search, an answer whose every quote is verified, the citation graph, and the run ledger](demo/demo.gif)

Verbatim builds a searchable corpus of arXiv papers on your own machine,
answers questions from it with every claim quoted and every quote checked
against its source, and writes literature reviews the same way.

## Features

- **Verified citations.** Every quote is checked character for character
  against the passage it cites. One that fails is rejected and its marker
  becomes `[unverified]`. No model is asked whether a citation is good. A flagged
  answer goes back to the model once, told what the check found, and the repair
  is checked the same way. Words the answer's own text puts in quotation marks
  are held to the same rule: a phrase no cited passage holds loses its quotation
  marks.
- **Traceable sources.** Citations pin the exact arXiv version, the page or
  section, character offsets, source URL and licence.
- **Hybrid retrieval.** Keyword and vector search fused by rank, plus a
  citation-graph leg for definitional questions ("what is the Adam optimizer?").
  Where the two searches disagree on the top paper, ColBERT reranks the top 50.
- **HTML-first ingest.** Papers are read from arXiv's HTML rendering where one
  exists - maths stays LaTeX, tables stay tables - and from the PDF otherwise.
- **Answers that say what they rest on.** Every answer reports how many
  passages and papers it used and what those passages are about.
- **Several ways to answer.** `ask`, `ask --deep` to give the team a larger
  budget, `report` for a sectioned review, `team` and `gaps`.
- **Three front ends.** A CLI, a web page with streaming answers and follow-up
  questions, and an MCP server for other assistants.
- **Local-first and licence-aware.** Models run through Ollama and retrieval
  needs none. Training data is generated only from openly licensed papers.

## Quick start

You need Python 3.11+, [uv](https://docs.astral.sh/uv/), and - for answering -
[Ollama](https://ollama.com) with a local model pulled.

```bash
git clone https://github.com/rg2121/verbatim.git
cd verbatim
mkdir -p data && cp sample/corpus.db data/sample.db
uv run verbatim search "how can a model be finetuned on one GPU" --state data/sample.db
uv run verbatim ask "what is QLoRA?" --state data/sample.db
uv run verbatim graph --state data/sample.db
```

The repository ships a sample corpus - 40 openly licensed papers, 3,139
passages with their vectors, 2,230 bibliography entries, 23 MB - so this works
on a fresh clone. It is used from a copy because commands record their runs in
the corpus, and `data/` is ignored by git. The first search downloads the
embedding model (about 65 MB), and the first that needs reranking the ColBERT
model (about 130 MB). `search` and `graph` need no language model;
`ask` needs Ollama, and uses `OLLAMA_MODEL` or the first local model you have
pulled - a `-cloud` model only when you name it.

Real output from the `ask` above, with the answer shortened:

```
QLoRA is a method for "high-fidelity 4-bit finetuning" [1] that utilizes "Double Quantization" and "4-bit NormalFloat (NF4) quantization" [1]. It is designed to "significantly reduce the required memory for finetuning models" [2] and is the first method that would allow for the finetuning of 7B models on phones and other low resource settings [3]. ...

References
[1] Dettmers et al., "QLoRA: Efficient Finetuning of Quantized LLMs", arXiv:2305.14314v1, section 3 QLoRA Finetuning. https://arxiv.org/abs/2305.14314v1
[2] Dettmers et al., "QLoRA: Efficient Finetuning of Quantized LLMs", arXiv:2305.14314v1, section 4 QLoRA vs. Standard Finetuning. https://arxiv.org/abs/2305.14314v1
[3] Dettmers et al., "QLoRA: Efficient Finetuning of Quantized LLMs", arXiv:2305.14314v1, section 9 Broader Impacts. https://arxiv.org/abs/2305.14314v1
  Answered from 8 passages in 4 papers.
  Those passages are about: QLoRA and algorithmic search neutrality

  2 model calls, 2,528 tokens in, 585 out, 2.3s in the model
```

Ask it something the forty papers do not cover - "what is a neural turing
machine?" - and it says so rather than assembling an answer from the nearest
passages.

## Building your own corpus

```bash
uv run verbatim sync --subject cs math physics --since 2026-10-23   # whole subjects, licences included
uv run verbatim pipeline --prune-pdfs --batch 1000                  # PDFs, HTML, bibliographies, passages, vectors
uv run verbatim stats                                               # what is done and what is left
```

`pipeline` runs every ingest stage in rounds until nothing is left to do. Each
stage takes everything pending, so after a large `sync` it can run for hours:
arXiv asks for a pause between requests. It ends by saying what, if anything,
is left. Each stage is incremental, so an interrupted run resumes, and each can
be run on its own. After `references`, `grow` adds the papers your corpus cites
most and does not yet hold.

- The whole corpus is one SQLite file, `data/corpus.db`. Everything else is
  derived from it.
- `sync --subject` takes every paper in a subject first submitted since
  `--since`, through arXiv's OAI-PMH interface, which lists a day's changed
  records with their licences, about 1,300 a request. The first sync of a
  subject needs `--since`; later ones resume where the last one finished. The
  three subjects above are 95% of arXiv, about 40,000 new papers a month.
- `sync` stops at a stored watermark per category, so re-running it is cheap.
  To go deeper into a category than its first sync did, pass `--full`; a
  `--full` run cannot resume, so deepen a large category in stages.
- `download --license open` keeps only papers whose licence permits
  redistribution. arXiv's default licence grants rights to arXiv, not to you.
- PDFs are most of the disk: 3.6 MB a paper, against about 1 MB for its HTML
  and database rows. `pipeline --prune-pdfs` deletes each PDF once its paper is
  fully ingested from the HTML rendering, keeping the HTML, passages and vectors;
  add `--batch 1000` so only one batch of PDFs is on disk at a time. Answers never
  read the files. `prune --restore` downloads them again and checks the checksum.

## Commands

Every command takes `--help`: `uv run verbatim <command> --help`.

| | command | what it does |
|---|---|---|
| **Build** | `sync` | fetch paper metadata: whole subjects since a date, or categories newest first |
| | `licenses` | look up licences, which arXiv's query API omits |
| | `download`, `html` | fetch PDFs and arXiv HTML renderings |
| | `references` | read bibliographies, and list what the corpus cites and lacks |
| | `chunk`, `embed`, `index` | cut passages, embed them, reconcile the vector index |
| | `grow` | add the papers the corpus cites most and does not hold |
| | `pipeline` | run every stage above until nothing is pending |
| | `prune` | delete the PDFs fully ingested papers no longer need; `--restore` |
| | `fetch` | a one-off metadata snapshot, outside the corpus |
| **Inspect** | `stats` | corpus size and work remaining |
| | `runs` | what each command did, and whether it failed |
| | `graph` | what cites a paper, what it builds on, what the corpus cites most |
| **Answer** | `search` | hybrid by default; `--mode keyword` or `vector` |
| | `ask` | an answer with verified citations |
| | `report` | a sectioned literature review with one bibliography |
| | `team` | the lead splits a question into parts, researches each and tests one |
| | `gaps` | claims of what the literature lacks, which another agent tries to refute |
| **Evaluate** | `eval`, `eval-answers`, `author-cases` | score retrieval, score answers, write held-out questions |
| **Share** | `serve` | the web page and JSON API on `127.0.0.1:8000` |
| | `mcp` | the corpus and the quote check as MCP tools, over stdio; `ask` and `report` too, with `--llm` |
| | `sample` | export a small self-contained corpus |
| | `distill` | training examples from openly licensed papers only |

**Options for `ask`:** a lead agent answers through a small team (a researcher, a
skeptic, the writer and a verifier) on a budget of 12 model calls. The writer
answers first, from the opening search. As in v1, an answer the quote check finds
nothing to repair in is returned at once, and one it flags goes back to the
writer once to be repaired; the repair is returned only if v1 would keep it, and
otherwise the answer stands as written. If the writer declines, the decline is
returned, as in v1; if its answer cannot be read, the lead decides what follows and
may have the team research.
`--deep` gives it 30 calls and lets it research first. `--plan` asks it to split the question and research each part; `--tools`
tells it the catalogue may answer better than passages (what is recent, a named
paper); with these three the lead also decides when an answer is done and whether
to repair it. `--arxiv-id` answers from one paper, with no research.
`--max-per-paper` caps passages per paper (default 3), `--no-rerank` skips the
reranker, and these reach every search the team makes; `--llm` picks the Ollama
model. A result that is not complete says so on its first line. A run stopped
with Ctrl-C or a failure goes on with `ask --resume`, on the corpus it read;
`ask --stopped` lists the stopped runs, and `ask --discard RUN` deletes one. A
run another process is running is neither resumed nor deleted.

**`team`** asks the same lead to split the question into at most `--tasks` parts
(default 3), give each a researcher and have the skeptic test one, wanting
`--needs` passages a part (default 2), on 30 calls; `--max-steps` caps its turns
(default 12). It researches before it may decline, then writes from what it
found, and returns or repairs the answer as `ask` does. A team run is resumed,
listed and deleted with `ask`'s flags.

**`report`** plans up to `--sections` section questions (default 4) and answers
each as a plain `ask` of its heading, one at a time or `--workers` at once. A
section that ends incomplete goes back once on a larger budget; `--agents` writes
every section on that budget, and `--critic` sends back one whose passages leave
a subject of its heading uncovered. The review ends with how it was made: each
section's rounds and which one is shown. `--max-tokens`, `--max-seconds` and
`--max-attempts` bound a run, and a stopped report goes on with `--resume`
(`--stopped`, `--discard`), as `ask` does.

**`serve`** gives a search box, a conversation that resolves follow-up
questions, and a review panel that shows each section as it is written. The
JSON routes are documented at `/docs` once it runs. It binds to loopback unless
`--host` says otherwise.

**`mcp`** serves the corpus to another assistant. Give the client full paths: it
starts the server from a folder of its own, often without `uv` on its `PATH`, and
the server refuses to start without a corpus. For Claude Code:

```bash
claude mcp add --scope user verbatim -- /full/path/to/uv --directory /path/to/verbatim run verbatim mcp
```

For a client's JSON config, such as Claude Desktop's:

```json
{"mcpServers": {"verbatim": {"command": "/full/path/to/uv", "args": ["--directory", "/path/to/verbatim", "run", "verbatim", "mcp"]}}}
```

The client's model writes its own answers, so nothing checks them unless it asks:
`verify_citations` runs the same quote check as `ask`, and `export_citations`
renders the references. Tool calls and resource reads are logged beside the
corpus, and `verbatim runs --mcp` shows them.

Add `--llm` and a local Ollama model, as in `... run verbatim mcp --llm
gemma4:e4b-mlx`, and the client can also run `ask` and `report` themselves,
answered on this machine and checked as the commands check them. They take the
commands' main choices too, `plan` or `deep` and `agents`, and each result says
how the run ended, as the commands mark it. Each returns a job id at once and
`get_job` collects the result, since an answer takes minutes and some clients
give up on a call after one. A job writes a ledger row, as the command would. A cloud model is refused
unless `--allow-cloud` is added too, as in `--llm gemma4:31b-cloud
--allow-cloud`: the question and the passages then go to Ollama's servers.

Prompts, picked in the client, fix who writes: `cite_check` has the client
answer and check every quote, and with `--llm`, `verbatim_answer` and
`literature_review` have Verbatim write and the client pass it on. Two resources
give read-only context: `verbatim://corpus/overview` says what the corpus holds
and lacks, and `verbatim://paper/{arxiv_id}` is one paper's record.

**In a container:** `docker compose run --rm verbatim search "..." --state
sample/corpus.db`, `docker compose up verbatim-web` for the page, and
`--profile ollama` to add a model. The corpus is a mounted volume, not part of
the image.

## Configuration

Copy `.env.example` to `.env`; it documents every setting. An exported
variable overrides the file, so a one-off needs no edit:

```bash
OLLAMA_MODEL=llama3.1 uv run verbatim ask "..."
```

A local model keeps the corpus on your machine. A model whose name ends
`-cloud` is served by Ollama's infrastructure, so the passages in each prompt
leave it - which one you use is your choice, visible in `OLLAMA_MODEL`.

## Limitations

- **It can answer a question the corpus cannot answer.** Every quote is real,
  but a real quote does not prove the passage answers the question. The line
  saying what the passages are about is there so you can judge.
- **On a local model, an answer takes a minute or more.** On gemma4:e4b-mlx over
  the full corpus, a plain answer took a median of 73 s (one in ten over three
  minutes), against v1's 67 s; `team` about ten minutes; and a four-section
  review three to eight minutes. A cloud model is faster, but the passages
  leave your machine.
- **Scanned PDFs yield nothing.** There is no OCR.
- **A corpus built by `sync` starts as a slice of recent papers.** `grow` adds
  the older work it cites.
- **Retrieval quality is corpus-specific**, and at the sample sizes measured
  most retrieval modes cannot be told apart.
- **Licence data is only as good as arXiv's records.** `unknown` means unknown,
  not permitted.

## Documentation

- [docs/architecture.md](docs/architecture.md) - how it works, and why it is
  built this way
- [docs/findings.md](docs/findings.md) - what was measured, including
  everything that did not work
- [TRAINING-POLICY.md](TRAINING-POLICY.md) - what may be trained on, and on
  what terms

## Development

```bash
uv run pytest    # the whole suite, offline, in under a minute
uv run verbatim eval --cases evals/gate.jsonl --state data/sample.db --min-mrr 0.90
```

The suite needs no network, no Ollama and no API key: every model and network
call sits behind an interface the tests replace. CI runs the suite, a
retrieval regression gate over the sample corpus, and a container build on
every push. Before growing a large corpus, read arXiv's API and bulk-access
guidance.

## Licence

**AGPL-3.0-or-later.** Copyright (c) 2026 Rishab Gupta.

The PDF parsing depends on [PyMuPDF](https://pymupdf.readthedocs.io/), which is
dual-licensed AGPL-3.0 or commercial, so this project must be AGPL too. You may
read, run, fork and modify it freely; if you publish a modified version or run
it as a network service, your source must be available under the same terms.

The sample corpus in `sample/` is not covered by the AGPL. It holds text from
40 arXiv papers, each redistributed under its own licence - 38 CC BY 4.0, one
CC BY-SA 4.0 and one CC0 1.0 - and each paper's authors, title, version and
licence are recorded in the corpus and cited with every passage quoted from it.
