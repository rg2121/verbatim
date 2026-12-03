# Architecture

Everything runs on one machine: corpus, index and generation. The property the
whole design serves is that **a claim cannot appear in an answer unless its
quoted words are in the passage it cites**, checked mechanically rather than
trusted.

One rule governs what ships: **anything unmeasured is off by default**, with
its numbers written down - including the ideas that lost. Those numbers are in
[findings.md](findings.md).

## The store

`data/corpus.db` is one SQLite file and the only source of truth. PDFs, HTML
files, the chunk export and the vector index are all derived from it and can be
rebuilt, and nothing downstream writes back into `papers`. An interrupted stage
costs the batch in flight and nothing more.

| table | holds |
|---|---|
| `papers` | every version seen; `is_latest` marks the current one |
| `downloads` / `download_failures` | local PDFs with checksums; the papers arXiv has no PDF for |
| `pruned_pdfs` | PDFs deleted after ingest; their `downloads` rows stay, for a restore |
| `html_sources` | local HTML renderings, and the papers arXiv renders nothing for |
| `chunks` | passages with character offsets, from HTML or PDF, never both |
| `chunks_fts` / `papers_fts` | BM25 over passages and over titles |
| `embeddings` / `paper_embeddings` | one vector per passage and per abstract, keyed by model |
| `vec_chunks` / `vec_papers` | nearest-neighbour indexes, one model at a time |
| `paper_references` | bibliographies read from the HTML: the citation graph |
| `runs` | one row per command, failures included |

## Ingest

`sync → licenses → download → html → references → chunk → embed → index`.
`sync --subject` harvests whole subjects through OAI-PMH, whose records carry
the licence but not the first-submission date (a revision lists an old paper
again), so metadata comes from the query API by identifier and a paper is kept
when `published` reaches the subject's start date, or when it is a new version of
a held paper. The identifier's month rules out most old papers without a lookup;
`subject_harvests`, created on first use, keeps each subject's start and the last
day a finished harvest read.
`pipeline` runs them in rounds, because each creates work for the next, asks
each stage for everything pending (`download` alone takes 3 PDFs a run), and
stops when a round changes nothing rather than when every count reaches zero -
some work never completes, such as the 33 papers that return a truncated PDF
every time. Each stage runs as its own process, so one failure does not end the
ingest. Every stage is incremental: chunking is keyed on
`version:chunk_size:overlap` (plus the cutter, when `VERBATIM_CHUNKER` is not
windows), embedding on `(chunk_id, model_id)`. With `--prune-pdfs` a last
stage deletes the PDFs no stage reads again: the paper has a usable HTML
rendering (so the PDF was only used to check it was not truncated), passages
cut by the current chunker, a vector for every passage and its bibliography
read. The download row keeps the URL and checksum, and `pruned_pdfs`, created on
first use so opening the committed sample never changes it, records the deletion. `--batch` caps each
fetching stage per round, so a large ingest holds one batch of PDFs at a time.

**`sync`** pages a category newest first and stops at a stored watermark, so a
repeat costs one request. A failed run leaves the watermark where it was, so
the pages it missed are not skipped for good. The watermark only looks forward:
`--full` re-walks a category to go deeper, and cannot resume if it fails. A
second, backward cursor is designed (a stored `oldest_updated` date, not a page
offset, since arXiv's offsets shift) and deliberately not built until someone
needs to deepen a category.

**`licenses`** reads each paper's licence from arXiv's OAI-PMH service
(`oaipmh.arxiv.org`), because the query API never returns one. Licences are
grouped by what they permit, not by whether one exists:

| class | meaning |
|---|---|
| `open` | CC-BY, CC-BY-SA, CC0 - redistribution and derivatives permitted |
| `arxiv-nonexclusive` | arXiv's default: **arXiv** may distribute it, you may not |
| `no-derivatives`, `noncommercial` | CC terms that rule out training or commercial use |
| `unknown` | not looked up, or no licence recorded - unknown, not permitted |

A sync that reports no licence never overwrites one already found, and a
failed lookup is never marked done, so it is retried.

**`html` before the PDF.** arXiv renders most recent papers from the author's
TeX, so maths survives as LaTeX, headings are the author's own and a citation
can name a real section instead of an invented page. A paper is chunked from
exactly one source; 94% of the corpus is read from HTML. A rendering that
covers too little of its PDF is set aside, because a truncated rendering is
worse than the PDF. Tables are carried as passages of their own, with spanned
cells placed in their real columns (9,343 tables over 1,547 renderings).
Layout extraction of a PDF runs in a child process with a timeout, because one
paper held a core for 46 minutes; a paper that times out or crashes is skipped
and marked, not retried for ever.

**`references`** reads each bibliography from the HTML and resolves an entry to
an arXiv id only when it states one - a match by title similarity would be a
guess recorded as a fact. The edges between held papers form the citation
graph: `grow` follows them outward to the papers the corpus cites and lacks,
and `graph` inward to what cites what.

## Retrieval

Keyword (BM25) and vector search, fused by Reciprocal Rank Fusion, which
combines rankings by position so two incomparable scores never have to be
reconciled. At most three passages come from one paper by default, so a
corpus-wide question is not answered from a single source. Bibliographies are
kept out unless `--include-references` asks for them; every other kind of
passage, tables included, is searched. `--since` and `--category` narrow the
papers first.

Two more legs run **only on the question shape they were measured to help**,
because each measured worse always-on:

| leg | fires when | why |
|---|---|---|
| citation-graph anchor (on) | the question is definition-shaped *and* a title-matched paper is cited by at least two held papers | 3,152 papers mention Adam; the paper defining it holds 53 passages, so definitions drown in usage |
| comparison titles (off, `--use-compare`) | the question uses comparison vocabulary | "compare A and B" names its papers almost by title |

Both stand down whenever the caller has scoped or filtered the search, since
they name papers of their own.

A **reranker settles the questions fusion cannot**. Where the keyword and
vector legs put different papers first - under a quarter of held-out
questions, holding four in five of the first-place misses - ColBERT reorders the top 50
fused passages by late interaction: each question token is matched to its best
token in the passage, and the matches are summed. Its score replaces the fused
one inside those 50. It stands down on definition-shaped questions, where any
reranker buries the paper a term is named after under the passages that use
it, and wherever a title leg ran, since those legs were measured without it.
`--no-rerank` or `VERBATIM_RERANKER=off` turns it off; one model is loaded per
process, so `serve` and `mcp` pay the load once.

The vector index records **which model's vectors it holds and which corpus
generation it was built from**, and is rebuilt on a mismatch. Two embedding
models of the same width once searched each other's vectors silently, and a
source replacement once left every passage of a paper unsearchable while the
row count still matched. The check counts every vector, so it runs once per
open corpus and again only after a write. Search over the index is brute force
and exact: 0.2 s over 835,743 vectors, but 8.3 s over 2,892,238, once the 17.7
GB database outgrew the 16 GB of memory. It is now the bottleneck.

Keyword search **ranks inside the full-text index first** and reads full rows
only for its best 500 passages, reading every match only when the filters
leave too few; a search within one paper reads only that paper's rows. Reading
every matching row first took 28 s a question on 2.9 million passages. A
question with a prefix term (a word ending in `*`, as in "Sgr A*") builds its
snippets in that first pass, because the index expands the prefix again for
each passage it is later asked about by id: 80 s for 50 passages.

Searches read **only the newest version of a paper that has passages**. The
subject harvest brought newer versions of 225 held papers, and both versions'
near-identical passages were being returned. Older passages stay, so their
citations still verify, and an older version stays searchable while the newer
one has none. Paper filters and scoring compare papers in any version, since a
key names the version held when it was written.

## Answering

Passages go to a model through **Ollama**, the only backend - no API key, no
second client. A local model keeps the corpus on the machine; a model whose
name ends `-cloud` sends each prompt's passages to Ollama's servers. The choice
is the user's, visible in `OLLAMA_MODEL`; left unset, only a local model is
picked. A role can run on a model of its own (`OLLAMA_MODEL_WRITER`, `_LEAD`,
`_VERIFIER` and so on, one per role), so a combination is measured like any
other arm; each kind of call goes to its role, and roles left empty share one
client. The model replies in a flat `ANSWER:` / `CITE` line protocol, because
JSON output and tool calling were unreliable on realistic prompts.

**Every citation is then verified**: the quoted words must appear in the
passage named, forgiving only whitespace and the quotation marks a model wraps
around a quote. A citation that fails is rejected and its marker becomes
`[unverified]`. This is a substring check, never a similarity score and never
a second model call. It proves the words exist in the source. It does not
prove the passage answers the question, and nothing strengthens it into that.

**Quotation marks in the answer's own text** can be held to the same rule
(`quotations.py`, `VERBATIM_CHECK_QUOTATIONS=1`): a phrase of three words or more
that no cited passage holds loses its quotation marks, since it is not a
quotation, and one held by a different cited passage than its marker names is
reported. It forgives what the citation check forgives, and a capital first
letter. A bracket inside a quotation is the quoted text's own, such as a paper's
reference number: renumbering keeps one inside a quotation a retrieved passage
holds word for word, and whatever reads markers afterwards passes over it. The
check is on (`VERBATIM_CHECK_QUOTATIONS=0` turns it off), and `verify_citations`
applies it to a client's answer either way ([findings](findings.md#answers)).

**What the check finds goes back to the model**, once (`reflection.py`;
`VERBATIM_REFLECT=0` turns this off): which quote is not in which passage, with
the closest words that are; a marker with no citation; a claim with no marker;
a reply with no `ANSWER:` line. Only facts code found are fed back, never a
model's opinion of the answer. The revision is verified like the draft and
replaces it only if it still cites every passage the draft cited, has fewer
problems, and adds no unbacked sentence: a marked one with under half of its
content words in the passages it cites (`critique.py`). Shared words cannot prove
that a passage backs a sentence, but too few of them show that it does not. A
draft that cites nothing - not even a quote that failed its check - is an
abstention (`reflection.abstains`) and is never sent back; returned, it ends the
run `abstained`, still shown. Training examples and the gap falsifier take first
drafts only, since for them a repair would turn a failure into a result. It is
on because it passed its rule on questions kept back for it
([findings](findings.md#answers)).

For that second problem the system **reports rather than judges**. Asking a
model whether passages support an answer was measured seven ways and failed
every time - the largest model tried did worst - because passages are
retrieved *because* they match and a model reads that as sufficiency. So each
answer says instead what it rests on: how many passages, from how many papers,
what those passages are about (a model names their subject without seeing the
question, and the two are compared arithmetically), and, for a definitional
question, the paper the subject is named after. Nothing in that account gates
or edits the answer.

**A conversation** is used for one thing only: resolving a follow-up ("why
does it clip?") into a question that stands alone, before retrieval. It never
reaches the model that writes the answer, because prose from an earlier turn
cannot be checked against any paper.

## The team

Every answer, review and gap search runs through one of three LangGraph graphs
(`agents/`), entered through one function, `runner.run`, or `runner.stream` for
a front end that shows a run as it goes. The agents are models; everything that
decides what is true is code.

- **`ask`** (`ask_graph.py`): an opening search, then a **Lead** that queues
  steps - a researcher's search, a skeptic's test of a claim, the writer, the
  verifier - from facts code renders, never from its own reading of a passage.
  A plain ask takes v1's moves by code: the writer goes first, a draft in which
  v1's check finds nothing to repair is returned at once, and a flagged one goes
  back once, after the verifier says what to do with each failed citation. So a
  plain ask makes v1's two calls, and the Lead decides only what v1 had no rule
  for. `--plan` tells the Lead to split the question, `--deep` gives it a larger
  budget, and `team` both, with a skeptic on what most needs testing.
- **`report`** (`report_graph.py`): the Editor's plan is v1's own call; each
  section is a plain ask of its heading, one at a time, each a step of its own,
  or `--workers` at once. A section that ends incomplete goes back once on the
  larger budget, and `--critic` sends back one whose passages miss a subject of
  its heading. Which round a review shows is decided by rank, never by which
  ended last.
- **`gaps`** (`gaps_graph.py`): v1's Prospector names absences, and a Falsifier
  for each tries to refute one with a verified quote, one gap a step. The verdict
  is code's, and only one its evidence makes legal: refuted needs a citation that
  passed, stands needs the effort floor.

A contract (`contract.py`, I1 to I11 in the plan) bounds every agent: a run ends
in one of five states - `complete`, `abstained`, `budget_exhausted`,
`incomplete_protocol_failure`, `error` - and every front end says first when it
is not complete; only a citation whose check passed is shown as verified;
verified text is never reworded; every model call is a step in a ledger, counted
once across every session of a run; and a hidden paper reaches no agent
(`ScopedCorpus`, an allow-list). Replies use the same flat line protocol as the
writer, read by code, and a reply that cannot be read is sent back once.

A run with a checkpoint file can be stopped and resumed. The CLI keeps one for
`ask`, `report` and `gaps` (`--resume`, `--stopped`, `--discard`): a call made in
a node that never finished is kept on a stop or a failure and charged to the run
when it goes on, and a run is checkpointed step by step, so a kill loses only
the step under way. A streamed run gives each thread that reads the corpus a
connection of its own, since LangGraph runs its nodes on a pool.

Measured on the development set, a plain ask matched v1's procedure call for
call; whether the agents are at least as good as v1's rules is decided by an
evaluation pre-registered before v2 existed, run once on held-out sets, with a
fallback written in advance if they are not ([findings](findings.md)).

## Front ends

The CLI, a FastAPI page (`serve`) and an MCP server (`mcp`) run the same graphs
with the commands' own settings, so their behaviour cannot drift; the defaults
each passes are tested too. The page streams the graph's own events: each step
as the team takes it, then how the run ended - said first when it is not
complete - and the answer as shown; a review shows each section in the round it
keeps, never one a later round replaced. Over MCP, `ask` and `report` are jobs
rather than calls, since a ten-minute blocking call is a worse version of the
streaming route and some clients give up after a minute: the call returns a job
id and `get_job` waits a while for the result, which carries the run's status.
The server binds to loopback, and the corpus is never served to a network unless
someone says so.

Over MCP the client's model writes the answer, so the quote check cannot run by
itself as it does in `ask`. `verify_citations` offers the same check, through
`answer_from_payload` so the two cannot drift, and `export_citations` renders
references in code so that no model retypes them. The server's instructions ask
a client to use them, and nothing can make it. Paper text goes out labelled as
data, which lowers the risk of instructions planted in a paper and does not
remove it; rewriting the text would break quoting.

Prompts move the choice of who writes from the client's model to the person.
`cite_check` walks the client through checking its own quotes; with `--llm`,
`verbatim_answer` and `literature_review` spell out the job's call, arguments
and all, so the question reaches Verbatim unreworded. A prompt pushes harder
than the instructions and still guarantees nothing. Two read-only resources give
context: an overview of what the corpus holds and lacks, counted again only once
the corpus changes, since it takes about 2 s on the thread every search waits
for, and one paper's record, found by arXiv ID and never by title.

The MCP tools and resources leave the corpus as they found it. Their calls and
reads go to a small log beside it rather than the ledger: a model's bad argument
is not a failed run, and a chat's searches would push real commands out of what
the health check reads.

Started with `--llm`, the server also runs `ask` and `report` on the model it
names, so the client receives Verbatim's own checked answer rather than writing one.
Jobs run one at a time on their own thread and corpus connection, so searches
still answer, and each job writes the ledger row its command would. A job is
also a row in the call log's database, result included, because a client may
run two copies of the server and either may be asked; one whose process has
gone is reported lost rather than running. Each model call, every agent's
included, first checks whether the job was cancelled; the check raises a
BaseException, so that no fallback in the pipeline can absorb it. Before queueing, every job asks Ollama what it
holds: a cloud model is refused unless the server was started with
`--allow-cloud`, since the question and the passages would leave the machine, and
a stopped Ollama is reported at once rather than after a minute of retries.

Every command writes a row to the run ledger - when, what it was asked, what it
produced, and failures - and `/api/health` reads it, so a corpus whose last
ingest failed reports that rather than a bare 200.

## Licences, the sample and training data

A shipped corpus redistributes papers' text, so the committed sample may hold
only `open` papers; one SQL rule gates every path into it. (The first sample
broke this and the history was rewritten to remove it.) Opening a corpus never
changes it, so the committed sample stays byte-identical after use.

`distill` generates training examples under
[TRAINING-POLICY.md](../TRAINING-POLICY.md): the licence filter is pushed into
both retrieval legs so an ineligible passage never reaches a prompt, one failed
quote rejects a whole example, and every example carries its provenance. A
final check reports a leak as a fault rather than a rejection.

## Testing

The suite runs offline in under a minute with no network, no Ollama and no API
key: every backend sits behind a protocol (`Embedder`, `Completion`,
`VectorIndex`) and tests inject stand-ins; the agents run on scripted models
that answer in call order. The web page's script runs in node against a
stand-in DOM where node is installed. CI lints (ruff), type-checks the agents
(mypy), runs the suite, and adds a retrieval regression gate over the committed
sample and a container build.
