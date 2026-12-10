"""The HTTP front end."""

import json
from pathlib import Path

import pytest

pytest.importorskip("fastapi")

from fastapi.testclient import TestClient

from helpers import chunked_corpus
from test_ask_graph import Model
from test_cli_ask import DECLINED, UNREADABLE
from verbatim.agents import runner
from verbatim.agents.ask_graph import ASK_BUDGET, DEEP_BUDGET
from verbatim.agents.runner import Outcome
from verbatim.retrieval import default_search_options
from verbatim.web import PAGE, create_app

QUBITS = "Superconducting qubits decohere quickly."
SUBJECT = "superconducting qubit decoherence"
REVIEW = "What are superconducting qubits?\nHow quickly do qubits decohere?"  # the Editor's plan


def sse_events(text: str) -> list[tuple[str, dict]]:
    events = []
    for block in text.strip().split("\n\n"):
        fields = dict(line.split(": ", 1) for line in block.splitlines())
        events.append((fields["event"], json.loads(fields["data"])))
    return events


class StubEncoder:
    """Enough embedder for the ask flow, with no ONNX weights to load."""

    # The real embedder names its vectors without loading them, and the app
    # relies on that for /api/stats and /api/health.
    model_id = "stub"

    def __init__(self) -> None:
        from verbatim.corpus import EmbeddingModel

        self.model = EmbeddingModel(
            model_id="stub", dimensions=3, normalized=True, revision="v0"
        )

    def embed_passages(self, texts):
        return [[1.0, 0.0, 0.0] for _ in texts]

    def embed_query(self, text):
        return [1.0, 0.0, 0.0]


def qubits(tmp_path: Path) -> str:
    """One passage, written and closed: the app opens its own connections. Its chunk id."""
    with chunked_corpus(tmp_path, {"2608.11111v1": [QUBITS]}) as store:
        return list(store.iter_chunks())[0].chunk_id


def cited(chunk_id: str, quote: str = QUBITS, text: str = "They decohere quickly [1].") -> dict:
    return {"answer": text, "citations": [{"marker": 1, "chunk_id": chunk_id, "quoted_text": quote}]}


def app_on(tmp_path: Path, model: Model) -> TestClient:
    """The app on the corpus there, every model call answered from `model`'s script."""
    return TestClient(create_app(tmp_path / "corpus.db", completion=model, encoder=StubEncoder()))


def asked(tmp_path: Path, model: Model, **params) -> list[tuple[str, dict]]:
    return sse_events(app_on(tmp_path, model).get("/api/ask", params={"q": "qubits", **params}).text)


def captured(monkeypatch) -> dict:
    """What the page hands runner.stream, the run itself left out."""
    seen: dict = {}

    def stream(request, deps, **options):
        seen.update(request=request, deps=deps, **options)
        return Outcome("complete", None, None, "", None, (), {})
        yield  # a generator, as runner.stream is

    monkeypatch.setattr(runner, "stream", stream)
    return seen


def client(tmp_path: Path) -> TestClient:
    with chunked_corpus(
        tmp_path, {"2608.11111v1": ["Superconducting qubits decohere quickly."]}
    ):
        pass
    return TestClient(create_app(tmp_path / "corpus.db"))


def test_ask_streams_each_step_then_how_the_run_ended_and_the_checked_answer(tmp_path: Path) -> None:
    chunk_id = qubits(tmp_path)
    model = Model(SUBJECT, cited(chunk_id))

    events = asked(tmp_path, model)

    # What the team does as it does it; then how the run ended, first (I2), and what it shows.
    assert [name for name, _ in events] == ["working", "working", "status", "passages", "answer", "subject", "done"]
    assert [payload["step"] for name, payload in events if name == "working"] == [
        "Searched the corpus: 1 passage", "Wrote attempt 1"]
    shown = dict(events)
    assert (shown["status"]["status"], shown["status"]["mark"]) == ("complete", None)
    assert shown["answer"]["text"] == "They decohere quickly [1]."
    assert [c["arxiv_id"] for c in shown["answer"]["citations"]] == ["2608.11111v1"]
    assert shown["passages"]["passages"][0]["arxiv_id"] == "2608.11111v1"
    assert shown["subject"]["subject"] == SUBJECT and "warn" in shown["subject"]
    assert shown["done"]["team"] == "describer, writer" and shown["done"]["cost"].startswith("2 model calls")
    assert [kind for kind, _, _ in model.calls] == ["judge", "complete"]  # v1's two calls


def test_an_answer_short_of_complete_says_so_before_it_is_shown(tmp_path: Path) -> None:
    qubits(tmp_path)

    events = asked(tmp_path, Model(SUBJECT, DECLINED))

    names = [name for name, _ in events]
    assert names.index("status") < names.index("answer")
    assert dict(events)["status"] == {"status": "abstained", "mark": "declined: the corpus does not answer this",
                                      "reason": "the answer cites no passage"}
    assert dict(events)["answer"]["text"] == "The passages do not say."
    # Code returns the decline, as v1 does: the Lead is not asked.
    assert [payload["step"] for name, payload in events if name == "working"] == [
        "Searched the corpus: 1 passage", "Wrote attempt 1"]


def test_ask_shows_a_quote_the_passage_does_not_contain_as_unverified(tmp_path: Path) -> None:
    # Its one repair, as v1 repairs a flagged draft, fails too: v1 keeps the first, marked.
    wrong = cited(qubits(tmp_path), quote="Qubits never decohere at all.", text="Made up [1].")

    answer = dict(asked(tmp_path, Model(SUBJECT, wrong, "It looks fine.", "Still fine.", wrong)))["answer"]

    assert answer["citations"] == [] and len(answer["rejected"]) == 1
    assert "[unverified]" in answer["text"]


def test_a_run_that_fails_ends_with_failed_then_done_and_never_looks_finished(tmp_path: Path) -> None:
    qubits(tmp_path)

    events = asked(tmp_path, Model(RuntimeError("Cannot reach Ollama at http://localhost:11434")))

    names = [name for name, _ in events]
    assert names[-2:] == ["failed", "done"] and "answer" not in names and "status" not in names
    assert dict(events)["failed"]["message"] == "RuntimeError: Cannot reach Ollama at http://localhost:11434"


@pytest.mark.parametrize(("params", "check"), [
    ({}, lambda deps: deps.plain and deps.budget == ASK_BUDGET),
    ({"deep": "true"}, lambda deps: not deps.plain and deps.budget == DEEP_BUDGET),
    # Kept to one paper, every passage may come from it, as v1's page had it; deep may be
    # kept to one too, as the command allows.
    ({"deep": "true", "arxiv_id": "2608.11111v1"},
     lambda deps: deps.search["arxiv_id"] == "2608.11111v1" and deps.search["max_per_paper"] is None),
])
def test_the_page_asks_as_the_command_does(tmp_path: Path, monkeypatch, params, check) -> None:
    seen = captured(monkeypatch)
    qubits(tmp_path)

    app_on(tmp_path, Model()).get("/api/ask", params={"q": "qubits", **params})

    assert seen["request"] == "qubits" and check(seen["deps"])
    shared = default_search_options()
    assert {name: seen["deps"].search[name] for name in shared} == shared  # as every front end searches


def test_a_search_result_can_be_traced_back_to_its_paper(tmp_path: Path) -> None:
    response = client(tmp_path).get("/api/search", params={"q": "qubits", "mode": "keyword"})

    assert response.status_code == 200
    (hit,) = response.json()["results"]
    assert hit["arxiv_id"] == "2608.11111v1"
    assert hit["locator"] == "p. 1"
    assert hit["source_url"].endswith("2608.11111v1")
    assert "license_url" in hit and "chunk_id" in hit


def test_an_unknown_paper_is_a_404_rather_than_an_empty_answer(tmp_path: Path) -> None:
    response = client(tmp_path).get("/api/papers/9999.99999v1")

    assert response.status_code == 404
    assert "9999.99999v1" in response.json()["detail"]


def test_a_known_paper_is_returned_whole(tmp_path: Path) -> None:
    response = client(tmp_path).get("/api/papers/2608.11111v1")

    assert response.status_code == 200
    assert response.json()["arxiv_id"] == "2608.11111v1"


def test_an_empty_query_is_refused_rather_than_scanning_everything(tmp_path: Path) -> None:
    assert client(tmp_path).get("/api/search", params={"q": ""}).status_code == 422


def test_the_limit_is_capped(tmp_path: Path) -> None:
    assert client(tmp_path).get(
        "/api/search", params={"q": "qubits", "limit": 5000}
    ).status_code == 422


def test_an_unknown_mode_is_refused(tmp_path: Path) -> None:
    assert client(tmp_path).get(
        "/api/search", params={"q": "qubits", "mode": "magic"}
    ).status_code == 422


def test_stats_are_served_for_the_page_footer(tmp_path: Path) -> None:
    counts = client(tmp_path).get("/api/stats").json()

    assert counts["papers"] == 1 and counts["chunks"] >= 1


def test_the_page_is_served_and_reaches_no_external_host(tmp_path: Path) -> None:
    """The pipeline runs offline once the corpus is built; the page must too."""
    response = client(tmp_path).get("/")

    assert response.status_code == 200
    assert "verbatim" in response.text
    for scheme in ("https://", "http://"):
        assert scheme not in PAGE.split("<script>")[0].replace(
            'xmlns="http://www.w3.org/1999/xhtml"', ""
        )


def test_a_follow_up_is_resolved_before_retrieval_and_never_sent_to_the_answer(
    tmp_path,
) -> None:
    """History may decide what is looked up. It may not decide what is claimed."""
    with chunked_corpus(tmp_path, {"2608.11111v1": ["PPO clips its objective ratio."]}):
        pass  # written and closed; the app opens its own connection
    model = Model("Why does PPO clip its objective?", "PPO's clipped objective", DECLINED)
    history = json.dumps([{"question": "what is PPO?", "answer": "A policy method."}])

    body = app_on(tmp_path, model).get("/api/ask", params={"q": "why does it clip?", "history": history}).text

    assert "event: resolved" in body and "Why does PPO clip its objective?" in body
    # The rewrite call saw the history; no call of the team's did.
    (rewrite, *team) = [user for _, _, user in model.calls]
    assert "what is PPO?" in rewrite
    assert team and not any("A policy method." in prompt for prompt in team)


def test_malformed_history_gives_a_single_turn_answer_rather_than_an_error(
    tmp_path,
) -> None:
    class NoRewrite(Model):
        def complete_text(self, system: str, user: str) -> str:
            raise AssertionError("malformed history must not trigger a rewrite")

    chunk_id = qubits(tmp_path)
    body = app_on(tmp_path, NoRewrite(SUBJECT, cited(chunk_id))).get(
        "/api/ask", params={"q": "qubits", "history": "{not json"}).text

    assert "event: resolved" not in body and "event: answer" in body


def test_requests_served_from_different_threads_each_work(tmp_path: Path) -> None:
    """FastAPI serves sync endpoints from a pool, so a shared SQLite
    connection fails as soon as a second thread is used. It presented as
    "Connection lost while answering" in the browser, intermittently.
    """
    from concurrent.futures import ThreadPoolExecutor

    from helpers import chunked_corpus

    with chunked_corpus(tmp_path, {"2608.11111v1": ["Dark matter haloes dominate."]}):
        pass

    client = app_on(tmp_path, Model())

    def call(_: int) -> int:
        return client.get("/api/search", params={"q": "dark matter"}).status_code

    # Enough calls to be served from more than one pool thread.
    with ThreadPoolExecutor(max_workers=4) as pool:
        codes = list(pool.map(call, range(12)))

    assert codes == [200] * 12


def test_the_page_javascript_parses() -> None:
    """A syntax error anywhere in the page script would leave every button dead."""
    import re
    import shutil
    import subprocess

    from verbatim.web import PAGE

    script = "\n".join(re.findall(r"<script>(.*?)</script>", PAGE, re.S))
    assert script.strip()

    # The escape that broke once: a regex literal split by a newline reaching the browser.
    assert not re.search(r"split\(/\s*$", script, re.M)

    node = shutil.which("node")
    if node:
        checked = subprocess.run(
            [node, "--check", "-"], input=script, capture_output=True, text=True
        )
        assert checked.returncode == 0, checked.stderr


def test_every_element_the_script_addresses_exists_in_the_markup() -> None:
    """A rename that misses one leaves a dead control and no error anywhere."""
    import re

    from verbatim.web import PAGE

    script = "\n".join(re.findall(r"<script>(.*?)</script>", PAGE, re.S))
    markup = re.sub(r"<script>.*?</script>", "", PAGE, flags=re.S)
    for element in sorted(set(re.findall(r'\$\("([a-zA-Z0-9_-]+)"\)', script))):
        assert f'id="{element}"' in markup, f"script uses #{element}, markup has no such id"


def reviewed(tmp_path: Path, *sections: tuple, **params) -> list[tuple[str, dict]]:
    """`/api/report` on the one passage: the Editor plans REVIEW, then each section's
    replies, in the order the sections are written, one at a time."""
    chunk_id = qubits(tmp_path)
    replies = [reply(chunk_id) if callable(reply) else reply for section in sections for reply in section]
    return sse_events(app_on(tmp_path, Model(REVIEW, *replies)).get(
        "/api/report", params={"topic": "decoherence", **params}).text)


CLEAN = (SUBJECT, cited)  # a section written clean: its subject, then a verified answer


def test_a_review_streams_each_section_as_it_starts_then_each_as_shown(tmp_path: Path) -> None:
    events = reviewed(tmp_path, CLEAN, CLEAN)

    names = [name for name, _ in events]
    assert names == ["working", "working", "status", "section", "section", "report", "done"]
    working = [payload for name, payload in events if name == "working"]
    assert working[0] == {"heading": "What are superconducting qubits?", "done": 1, "total": 2}
    first = next(payload for name, payload in events if name == "section")
    assert (first["heading"], first["status"], first["mark"], first["round"]) == (
        "What are superconducting qubits?", "complete", None, 1)
    assert [c["arxiv_id"] for c in first["citations"]] == ["2608.11111v1"]
    assert first["evidence"] and "Answered from" in first["evidence"][0]
    assembled = dict(events)["report"]
    assert (assembled["complete"], assembled["sections"], assembled["mark"]) == (2, 2, None)
    assert "## What are superconducting qubits?" in assembled["markdown"]
    assert "## How this review was made" in assembled["markdown"]
    assert dict(events)["done"]["team"] == "editor, describer, writer, describer, writer"


def test_a_section_sent_back_is_said_so_and_only_the_round_shown_is_shown(tmp_path: Path) -> None:
    # The second's writer and then its Lead cannot reply in the format, twice each: sent back, it is written.
    unreadable = (SUBJECT, *UNREADABLE, "Hello.", "Hello.")

    events = reviewed(tmp_path, CLEAN, unreadable, CLEAN)

    names = [name for name, _ in events]
    assert names.index("sent_back") < names.index("status")
    assert dict(events)["sent_back"] == {"sections": [2]}
    sections = [payload for name, payload in events if name == "section"]
    assert [(section["round"], section["status"]) for section in sections] == [(1, "complete"), (2, "complete")]
    assert sections[1]["text"] == "They decohere quickly [1]."  # never the round it replaced


def test_a_review_that_fails_ends_with_failed_then_done(tmp_path: Path) -> None:
    events = reviewed(tmp_path, CLEAN, (RuntimeError("Cannot reach Ollama at http://localhost:11434"),))

    names = [name for name, _ in events]
    assert names[-2:] == ["failed", "done"] and "report" not in names and "section" not in names


def test_the_review_endpoint_refuses_an_unbounded_request(tmp_path: Path) -> None:
    qubits(tmp_path)
    client_app = app_on(tmp_path, Model())

    assert client_app.get("/api/report", params={"topic": ""}).status_code == 422
    assert client_app.get(
        "/api/report", params={"topic": "x", "sections": 50}
    ).status_code == 422


def test_health_reports_the_corpus_and_the_last_run_of_each_command(tmp_path: Path) -> None:
    """A served page and an empty or half-ingested corpus look identical."""
    from verbatim.corpus import CorpusStore
    from verbatim.runs import record_run

    with chunked_corpus(tmp_path, {"2608.11111v1": ["Superconducting qubits decohere."]}):
        pass
    with CorpusStore(tmp_path / "corpus.db") as store:
        with record_run(store, "ask") as run:
            run.record(citations=3, rejected=1)
        with pytest.raises(RuntimeError):
            with record_run(store, "embed"):
                raise RuntimeError("Ollama unreachable")

    body = TestClient(
        create_app(tmp_path / "corpus.db", encoder=StubEncoder())
    ).get("/api/health").json()

    assert body["ok"] is False          # the last embed failed
    assert body["failing"] == ["embed"]
    assert body["corpus"]["papers"] == 1 and body["corpus"]["passages"] >= 1
    assert body["last_run"]["embed"]["ok"] is False
    assert "Ollama unreachable" in body["last_run"]["embed"]["error"]
    # The rejection rate is read from the ledger, not recomputed.
    assert body["answers"] == {
        "runs": 1, "citations_verified": 3, "citations_rejected": 1,
        "rejection_rate": 0.25,
    }


def test_search_runs_the_graph_leg_the_other_front_ends_run(tmp_path: Path) -> None:
    """The page's search runs the same default graph leg as the other front ends."""
    from test_graph import TermEmbedder, graph_corpus
    from verbatim.embedding import embed_pending

    with graph_corpus(tmp_path) as corpus:
        embed_pending(corpus, TermEmbedder())

    hits = TestClient(
        create_app(tmp_path / "corpus.db", encoder=TermEmbedder())
    ).get("/api/search", params={"q": "what is the adam optimizer?", "limit": 2}).json()

    assert "1412.6980v1" in {hit["arxiv_id"] for hit in hits["results"]}


def test_a_follow_up_is_answered_as_the_question_it_was_resolved_to(
    tmp_path: Path,
) -> None:
    """The writer answers the resolved question, as retrieval searched for it."""
    with chunked_corpus(tmp_path, {"2608.11111v1": ["PPO clips its objective ratio."]}):
        pass
    model = Model("Why does PPO clip its objective?", "PPO's clipped objective", DECLINED)
    history = json.dumps([{"question": "what is PPO?", "answer": "A policy method."}])

    app_on(tmp_path, model).get("/api/ask", params={"q": "why does it clip?", "history": history})

    (prompt,) = [user for kind, _, user in model.calls if kind == "complete"]
    assert "Question: Why does PPO clip its objective?" in prompt
    assert "A policy method." not in prompt


# -- the page's own behaviour ----------------------------------------------
# The page's real script runs in node against a small DOM and a hand-driven
# EventSource. Skipped where node is absent.

PAGE_HARNESS = r"""
class El {
  constructor(tag) {
    this.tag = tag; this.children = []; this.listeners = {}; this.attrs = {};
    this.className = ""; this.textContent = ""; this.innerHTML = "";
    this.hidden = false; this.value = ""; this.placeholder = "";
    this.disabled = false; this.checked = false;
  }
  appendChild(child) { this.children.push(child); return child; }
  append(...children) { this.children.push(...children); }
  replaceChildren(...children) { this.children = children; }
  addEventListener(type, fn) { this.listeners[type] = fn; }
  setAttribute(key, value) { this.attrs[key] = value; }
  scrollIntoView() {}
  focus() {}
}
const byId = {};
globalThis.document = {
  getElementById: (id) => byId[id] || (byId[id] = new El("#" + id)),
  createElement: (tag) => new El(tag),
  createTextNode: (text) => ({ textContent: text }),
};
document.getElementById("askhint").textContent = "DEFAULT HINT";
const streams = [];
globalThis.EventSource = class {
  constructor(url) { this.url = url; this.listeners = {}; this.closed = false; streams.push(this); }
  addEventListener(name, fn) { this.listeners[name] = fn; }
  close() { this.closed = true; }
  // A closed EventSource delivers nothing more, which is what a reset relies on.
  emit(name, data) {
    if (!this.closed && this.listeners[name]) this.listeners[name]({ data: JSON.stringify(data) });
  }
};
globalThis.fetch = async () => { throw new Error("offline"); };
"""

SCENARIO_HELPERS = r"""
const submit = (question) => {
  document.getElementById("aq").value = question;
  runAsk({ preventDefault() {} });
  return streams[streams.length - 1];
};
const answer = (stream, text) => {
  stream.emit("answer", { text: text, citations: [], rejected: [] });
  stream.emit("done", {});
};
const text = (html) => html.replace(/<[^>]+>/g, " ").replace(/\s+/g, " ").trim();
const report = (value) => console.log(JSON.stringify(value));
"""


def run_page(scenario: str, **data: object) -> dict:
    """Run the page's script, then a scenario against it, and read its report."""
    import re
    import shutil
    import subprocess

    node = shutil.which("node")
    if node is None:
        pytest.skip("node is not installed")
    script = "\n".join(re.findall(r"<script>(.*?)</script>", PAGE, re.S))
    given = "".join(f"const {name} = {json.dumps(value)};\n" for name, value in data.items())
    program = PAGE_HARNESS + script + SCENARIO_HELPERS + given + scenario
    finished = subprocess.run(
        [node, "-"], input=program, capture_output=True, text=True, timeout=60
    )
    assert finished.returncode == 0, finished.stderr
    return json.loads(finished.stdout.strip().splitlines()[-1])


def test_a_review_section_cites_in_the_same_shape_as_an_answer(tmp_path: Path) -> None:
    """One renderer draws both, so both must send what it reads."""
    chunk_id = qubits(tmp_path / "ask")
    answered = dict(asked(tmp_path / "ask", Model(SUBJECT, cited(chunk_id))))["answer"]

    section = next(payload for name, payload in reviewed(tmp_path / "report", CLEAN, CLEAN) if name == "section")

    assert set(section["citations"][0]) == set(answered["citations"][0])


def test_the_page_renders_a_reviews_sources_in_full(tmp_path: Path) -> None:
    section = next(payload for name, payload in reviewed(tmp_path, CLEAN, CLEAN) if name == "section")

    seen = run_page(
        "report({ shown: text(renderSources(section.citations, 'r1')) });",
        section=section,
    )

    assert "undefined" not in seen["shown"]
    assert "Superconducting qubits decohere quickly." in seen["shown"]


def test_the_page_names_authors_the_way_the_bibliography_does() -> None:
    """Surnames, and "et al." only past three - as `format_authors` prints them."""
    def citation(authors: list[str]) -> dict:
        return {
            "arxiv_id": "2305.14314v1", "title": "QLoRA", "authors": authors,
            "source_kind": "html", "page_number": 1, "section_path": "Introduction",
            "source_url": "https://arxiv.org/abs/2305.14314v1", "quoted_text": "q",
        }

    seen = run_page(
        "report({ one: text(renderSources([single], 1)), many: text(renderSources([five], 1)) });",
        single=citation(["Tim Dettmers"]),
        five=citation(["Tim Dettmers", "Artidoro Pagnoni", "Ari Holtzman",
                       "Luke Zettlemoyer", "Someone Else"]),
    )

    assert "Dettmers ·" in seen["one"] and "et al." not in seen["one"]
    assert "Tim " not in seen["one"]
    assert "Dettmers et al. ·" in seen["many"]


def test_the_follow_up_hint_comes_back_after_an_exact_question() -> None:
    """"Asked exactly as written" describes one question, not every one after."""
    seen = run_page(r"""
        answer(submit("what is flux?"), "Flux threads the ring [1].");
        const second = submit("why does it do that?");
        second.emit("resolved", { question: "why does flux thread the ring?" });
        answer(second, "Because [1].");
        const block = document.getElementById("thread").children[1];
        const readAs = block.children.find((child) => child.className === "resolved");
        readAs.children.find((child) => child.tag === "button").onclick();
        const during = document.getElementById("askhint").textContent;
        const asWritten = submit(document.getElementById("aq").value);
        const after = document.getElementById("askhint").textContent;
        answer(asWritten, "Because [1].");
        const next = submit("and what does it cost?");
        report({ during, after, exactSentHistory: asWritten.url.includes("history="),
                 nextSentHistory: next.url.includes("history=") });
    """)

    assert seen["during"] != "DEFAULT HINT"
    assert seen["exactSentHistory"] is False
    assert seen["after"] == "DEFAULT HINT"
    assert seen["nextSentHistory"] is True


def test_start_over_drops_an_answer_still_arriving() -> None:
    """A reset conversation must not inherit the turn it interrupted."""
    seen = run_page(r"""
        answer(submit("what is flux?"), "Flux threads the ring [1].");
        const interrupted = submit("why does it do that?");
        document.getElementById("askreset").listeners.click();
        const usable = !document.getElementById("askgo").disabled;
        answer(interrupted, "A late answer to the old conversation.");
        const fresh = submit("what is charge?");
        const first = document.getElementById("thread").children[0];
        report({ usable, sentHistory: fresh.url.includes("history="),
                 who: first.children[0].textContent });
    """)

    assert seen["usable"] is True
    assert seen["sentHistory"] is False
    assert seen["who"] == "You"


def test_a_listing_answer_is_shown_as_a_list() -> None:
    """A recency answer is catalogue rows, one per line, and must read as rows."""
    seen = run_page(
        "report({ html: renderAnswer(listing, 1) });",
        listing="- 2608.22222v1  2026-08-09  Charge Paper\n- 2608.11111v1  2026-08-08  Flux Paper",
    )

    assert seen["html"].count("<li>") == 2
    assert "Charge Paper" in seen["html"] and "Flux Paper" in seen["html"]


def test_the_page_searches_as_every_front_end_does(tmp_path: Path, monkeypatch) -> None:
    """The graph leg once reached the CLI and not this page; one default keeps them together.
    (The page's answers search inside the graph, as the command's do.)"""
    import verbatim.web as web
    from verbatim import config

    searched: dict = {}
    monkeypatch.setattr(config, "RERANKER", "colbert")
    monkeypatch.setattr(web, "hybrid_search", lambda *args, **options: searched.update(options) or [])
    qubits(tmp_path)

    app_on(tmp_path, Model()).get("/api/search", params={"q": "how do qubits decohere?"})

    shared = default_search_options()
    assert {name: searched[name] for name in shared} == shared


def test_the_page_says_first_when_a_run_did_not_end_complete_and_when_nothing_was_written() -> None:
    seen = run_page(r"""
        const part = (block, name) => block.children.find((child) => (child.className || "").split(" ")[0] === name);
        const declined = submit("what threads the ring?");
        declined.emit("working", { step: "Searched the corpus: 8 passages" });
        const during = part(document.getElementById("thread").children[0], "answer").textContent;
        declined.emit("status", { status: "abstained", mark: "declined: the corpus does not answer this",
                                  reason: "the answer cites no passage" });
        declined.emit("answer", { text: "The passages do not say.", citations: [], rejected: [] });
        declined.emit("done", { team: "describer, writer, lead", cost: "3 model calls" });
        const first = document.getElementById("thread").children[0];
        const empty = submit("what is charge?");
        empty.emit("status", { status: "budget_exhausted", mark: "incomplete (budget)", reason: "out of calls" });
        empty.emit("done", { team: "describer", cost: "1 model call" });
        const second = document.getElementById("thread").children[1];
        const how = first.children.find((child) => child.className === "how");
        report({ during, banner: part(first, "banner").textContent, hidden: part(first, "banner").hidden,
                 answer: part(first, "answer").className, empty: part(second, "answer").textContent,
                 team: how.children.find((child) => child.className === "body").children.map((l) => l.textContent) });
    """)

    assert seen["during"] == "Searched the corpus: 8 passages…"
    assert seen["banner"] == "declined: the corpus does not answer this: the answer cites no passage"
    assert seen["hidden"] is False and seen["answer"] == "answer"
    assert seen["empty"] == "No answer was written."
    assert "Worked on by describer, writer, lead; 3 model calls." in seen["team"]


def test_the_page_says_a_section_went_back_and_which_round_it_shows() -> None:
    seen = run_page(r"""
        document.getElementById("rt").value = "decoherence";
        runReport({ preventDefault() {} });
        const review = streams[streams.length - 1];
        review.emit("sent_back", { sections: [2] });
        const going = document.getElementById("reportstatus").textContent;
        review.emit("status", { status: "complete", mark: null, reason: "" });
        review.emit("section", { heading: "How quickly do qubits decohere?", text: "Fast [1].", citations: [],
                                 rejected: 0, quotation_problems: [], status: "complete", mark: null,
                                 reason: "", round: 2, evidence: [] });
        review.emit("report", { complete: 2, sections: 2, markdown: "# decoherence" });
        const card = document.getElementById("reportout").children[0];
        const how = card.children.find((child) => child.className === "how");
        report({ going, done: document.getElementById("reportstatus").textContent,
                 cards: document.getElementById("reportout").children.length,
                 how: how.children.find((child) => child.className === "body").children.map((l) => l.textContent) });
    """)

    assert seen["going"] == "Going back to section 2…"
    assert seen["done"] == "Done. 2 of 2 sections complete."
    assert seen["cards"] == 2  # the section, then the whole review as markdown: no banner when complete
    assert "Written again: round 2 is the one shown." in seen["how"]


def test_the_page_says_when_quotation_marks_were_removed() -> None:
    """The final answer replaces the streamed draft, so the change must be said, not just made."""
    seen = run_page(r"""
        const stream = submit("what threads the ring?");
        stream.emit("answer", {
            text: "Flux threads every ring it meets [1].", citations: [], rejected: [],
            quotation_problems: [
                { quote: "threads every ring it meets", marker: 1, found_in: null, note: "" },
                { quote: "decohere quickly at higher temperatures", marker: 1, found_in: 2, note: "" },
            ],
        });
        stream.emit("done", {});
        const block = document.getElementById("thread").children[0];
        const box = block.children.find((child) => child.className === "how");
        const body = box.children.find((child) => child.className === "body");
        report({ lines: body.children.map((line) => line.textContent) });
    """)

    assert any("quotation marks were removed" in line for line in seen["lines"])
    assert any("different cited passage" in line for line in seen["lines"])
