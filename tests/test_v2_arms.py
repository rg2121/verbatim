"""M3b: the v2 arm of the evaluation, and the driver that runs both arms.

The v2 worker asks as `verbatim ask` asks, settings read from the CLI's own
parser, and both run here on one scripted model and one fixture corpus: they
must make the same model calls. Its record is the one evals/arm_records.py
defines, plus what v2 reports about its own choices and which v2 code wrote it.
The driver follows the pre-registration in evals/v2_arms.py's header: both arms
back to back, the first alternating, one records file per arm per set, an
infrastructure failure or a dead worker stopping it with the case rerun for both
arms, and a case whose two runs differ in digest rerun for both. It holds the
frozen manifest to its pinned hash, its records folder to one driver, and its
records to one model, digest and version of v2.
"""

from __future__ import annotations

import hashlib
import io
import json
import os
from pathlib import Path
import subprocess
import sys

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "evals"))
import arm_records  # noqa: E402
import score_arms  # noqa: E402
import v2_arms  # noqa: E402

from test_ask_graph import FIRST, GOOD, QUESTION, SECOND, Embedder, Model, cite  # noqa: E402
from test_cli_ask import DECLINED, UNREADABLE, ask, chunk_of, corpus  # noqa: E402, F401
from verbatim import config  # noqa: E402
from verbatim.agents import ask_graph, runner  # noqa: E402
from verbatim.agents.runtime import checkpoints, threads  # noqa: E402
from verbatim.contracts import Budget  # noqa: E402
from verbatim.answers import FormatError  # noqa: E402
from verbatim.corpus import CorpusStore  # noqa: E402

ROOT = Path(__file__).resolve().parent.parent
OTHER_QUESTION = "What dropout was applied to each sub-layer?"
CLAIM = "No model has been trained to translate English to German."
REAL_PROCESS = v2_arms.Process


@pytest.fixture(autouse=True)
def no_real_workers(monkeypatch):
    """No test starts the evaluation's workers: a drive() that got past a refusal it
    should have made would otherwise run real questions on the real corpus and model."""
    def refuse(name, *args, **options):
        raise AssertionError(f"a test started a real {name} worker")

    monkeypatch.setattr(v2_arms, "Process", refuse)


class Named(Model):
    """The scripted model under the name a RoleCompletion reports."""

    model = "scripted"


@pytest.fixture
def manifest(tmp_path: Path) -> Path:
    """Frozen sets of each kind: two questions, the first with its answering paper
    hidden, a pair of the kind the team arm reads, a case hiding a paper the
    corpus does not hold, a topic of the kind the report arm reads, and a claim
    of the kind the gaps arm (M6) reads."""
    sets = {
        "dev": ("questions", [{"question": QUESTION, "expect_papers": [FIRST]},
                              {"question": OTHER_QUESTION, "expect_papers": [SECOND]}]),
        "abst": ("abstention", [{"question": QUESTION, "expect_papers": [FIRST], "hide": [FIRST]}]),
        "pairs": ("breadth", [{"question": "how do the two compare?"}]),
        "unheld": ("abstention", [{"question": QUESTION, "hide": ["2699.99999v1"]}]),
        "talks": ("topics", [{"topic": "machine translation"}]),
        "claims": ("claims", [{"claim": CLAIM, "topic": "Paper 2608.11111v1", "arxiv_id": FIRST}]),
    }
    entries = {}
    for name, (kind, rows) in sets.items():
        data = "".join(json.dumps(row) + "\n" for row in rows).encode()
        (tmp_path / f"{name}.jsonl").write_bytes(data)
        entries[name] = {"path": f"{name}.jsonl", "kind": kind, "sha256": hashlib.sha256(data).hexdigest()}
    path = tmp_path / "manifest.json"
    path.write_text(json.dumps({"sets": entries}))
    return path


@pytest.fixture
def worker(corpus: Path, manifest: Path, tmp_path: Path, monkeypatch):
    """The v2 worker on the fixture corpus; `worker.script["model"]` is set by each test."""
    monkeypatch.setattr(v2_arms, "FastEmbedEmbedder", lambda **options: Embedder())
    monkeypatch.setattr(v2_arms, "model_digests", lambda host: {"scripted": "digest-1"})
    script: dict = {}
    monkeypatch.setattr(v2_arms, "RoleCompletion", lambda llm=None, **options: script["model"])
    with CorpusStore(corpus) as store, checkpoints(tmp_path / "v2-checkpoints.db") as saver:
        made = v2_arms.Worker(store, saver, llm=None, manifest=arm_records.load_manifest(manifest), state=corpus)
        made.script = script
        yield made


def answer(worker, model: Model, set_name: str = "dev", order: int = 1) -> dict:
    worker.script["model"] = model
    arm = "ask" if set_name in ("dev", "abst") else "team"
    return worker.answer({"arm": arm, "set": set_name, "case": arm_records.case_id({"question": QUESTION}),
                          "order": order})


# -- the v2 worker ------------------------------------------------------------------------


def test_the_record_keeps_each_lead_reply_refused_and_why(corpus: Path, worker) -> None:
    # The third pilot: 5 runs ended at the Lead's first turn, both its replies refused and
    # neither kept; 10 reruns of those questions were all accepted. (Code now takes a plain
    # ask's first turn and returns a decline, so here the Lead is asked after an answer that
    # could not be read.)
    record = answer(worker, Named("Machine translation results", *UNREADABLE, "The writer should go first.",
                                  "ABSTAIN: not here"))
    assert record["status"] == "abstained" and record["decisions"] == ["ABSTAIN"]
    [refused] = record["refused"]
    assert (refused["decision"], refused["reply"]) == (0, "The writer should go first.")
    assert "exactly one decision line" in refused["why"]  # the parser's reason


def test_a_reply_the_contract_refuses_is_kept_with_the_contracts_reason(corpus: Path, worker) -> None:
    record = answer(worker, Named("Machine translation results", *UNREADABLE, "FINAL: 2", "ABSTAIN: not here"))
    assert record["refused"] == [{"decision": 0, "reply": "FINAL: 2",
                                  "why": "nothing has been written yet, so there is no attempt to return"}]


def test_a_run_whose_lead_replies_were_both_refused_keeps_both(corpus: Path, worker) -> None:
    record = answer(worker, Named("Machine translation results", *UNREADABLE, "Hello.", "FINAL: 2"))
    assert record["status"] == "incomplete_protocol_failure" and record["decisions"] == ["unusable"]
    assert [(r["decision"], r["reply"]) for r in record["refused"]] == [(0, "Hello."), (0, "FINAL: 2")]


def test_the_worker_asks_exactly_as_verbatim_ask_does(corpus: Path, worker, monkeypatch) -> None:
    first = chunk_of(corpus, FIRST)
    replies = ("Machine translation results", cite(f"{GOOD} [1].", (1, first, GOOD)))
    by_cli, by_worker = Model(*replies), Named(*replies)
    asked: list = []
    real = runner.run

    def recording(question, deps, **options):
        asked.append((question, options["settings"], deps.budget, deps.search, deps.retrieval, deps.steps))
        return real(question, deps, **options)

    monkeypatch.setattr(runner, "run", recording)
    ask(monkeypatch, corpus, by_cli, QUESTION)
    record = answer(worker, by_worker)
    assert record["status"] == "complete"
    assert by_worker.calls == by_cli.calls  # every model call, word for word
    assert asked[0] == asked[1]  # the same question, settings, budget and searches


def test_the_record_holds_what_the_scorer_reads_and_what_v2_reports(corpus: Path, worker, tmp_path: Path) -> None:
    first, second = chunk_of(corpus, FIRST), chunk_of(corpus, SECOND)
    record = answer(worker, Named("Machine translation results", cite(f"{GOOD} [1].", (1, first, GOOD))))
    assert {key: record[key] for key in ("set", "arm", "order", "status", "error_kind", "error", "model",
                                         "digest", "calls", "tokens_in", "tokens_out")} == {
        "set": "dev", "arm": "v2", "order": 1, "status": "complete", "error_kind": None, "error": None,
        "model": "scripted", "digest": "digest-1", "calls": 2, "tokens_in": 20, "tokens_out": 10}
    # The latency gate reads seconds: the whole run, the search's time too, not only the model's.
    assert record["seconds"] > record["model_seconds"] >= 0.0
    assert json.loads(json.dumps(record)) == record  # it goes to the driver as one line of JSON
    assert [(c["marker"], c["chunk_id"], c["quote"]) for c in record["answer"]["citations"]] == [(1, first, GOOD)]
    assert sorted(record["passages"]) == sorted([first, second])  # the opening search, in rank order
    assert record["subject"] == "Machine translation results" and isinstance(record["closeness"], float)
    assert record["evidence"][0].startswith("Answered from")
    assert record["team"] == ["describer", "writer"]
    assert record["decisions"] == []  # code sent it to the writer, and returned the clean attempt
    assert record["refused"] == []  # no Lead reply was refused
    assert record["attempts"] == [{"number": 1, "mode": "write", "revises": None, "passages": 2,
                                   "verified": 1, "failed": 0, "unbacked": 0, "uncited": 0}]
    assert (record["returned"], record["reason"]) == (
        1, "attempt 1 may be returned, and the check found nothing in it that v1 would repair")
    assert record["inspect"] == {"all": 0, "used": 0, "not_accept_after": 0}
    assert record["verifier_decisions"] == {}
    assert record["code"] == v2_arms.code_identity()  # which v2 code wrote it
    # The pinned scorer reads it: the citation checks again against the store.
    with CorpusStore(corpus) as store:
        checked = score_arms.checked(record, score_arms.Passages(store))
    assert checked.verified == {1} and checked.grounding
    with checkpoints(tmp_path / "v2-checkpoints.db") as saver:
        assert threads(saver) == []  # an evaluated run is never resumed, so nothing is kept


def test_each_attempt_at_a_case_is_a_run_of_its_own(corpus: Path, worker) -> None:
    model = Named(*("Machine translation results", DECLINED) * 2)  # the worker keeps one client
    first, again = answer(worker, model), answer(worker, model)
    assert first["thread"] != again["thread"] and first["case"] == again["case"]
    assert first["status"] == again["status"] == "abstained"


@pytest.mark.parametrize(("replies", "budget", "decisions", "inspect", "status"), [
    # An INSPECT with an attempt on the board, followed by returning it. (Code writes a plain
    # ask's first draft, returns a clean one or a decline, and sends a flagged one back, so the
    # Lead sees an attempt only when no repair can follow: here a flagged draft, one attempt allowed.)
    (("FLAGGED", "INSPECT: {first}", "FINAL: 1"), Budget(max_calls=12, max_attempts=1),
     ["INSPECT: 1", "FINAL: 1"], {"all": 1, "used": 1, "not_accept_after": 0}, "complete"),
    # Followed by something else: looking changed course.
    (("FLAGGED", "INSPECT: {first}", "NEXT: researcher\nBRIEF: more on BLEU", "DONE: nothing more", "FINAL: 1"),
     Budget(max_calls=12, max_attempts=1),
     ["INSPECT: 1", "NEXT: researcher", "FINAL: 1"], {"all": 1, "used": 1, "not_accept_after": 1}, "complete"),
    # Before the first attempt (the writer's answer could not be read) nothing can be
    # returned, so it cannot show either way.
    (("UNREADABLE", "UNREADABLE", "INSPECT: {first}", "NEXT: writer\nPASSAGES: {first}", "DRAFT"), None,
     ["INSPECT: 1", "NEXT: writer (PASSAGES: 1)"], {"all": 1, "used": 0, "not_accept_after": 0}, "complete"),
    # The run's last decision: nothing follows it.
    (("FLAGGED", "INSPECT: {first}"), Budget(max_calls=3, max_attempts=1),
     ["INSPECT: 1"], {"all": 1, "used": 0, "not_accept_after": 0}, "budget_exhausted"),
])
def test_inspect_is_counted_with_whether_anything_but_accepting_followed(corpus: Path, worker, monkeypatch, replies,
                                                                       budget, decisions, inspect, status) -> None:
    if budget is not None:
        monkeypatch.setattr(ask_graph, "ASK_BUDGET", budget)
    first = chunk_of(corpus, FIRST)
    drafts = {"DRAFT": cite(f"{GOOD} [1].", (1, first, GOOD)), "FLAGGED": failed_draft(corpus),
              "UNREADABLE": FormatError("no", "an answer")}
    script = [drafts.get(reply) or reply.format(first=first) for reply in replies]
    record = answer(worker, Named("Machine translation results", *script))
    assert record["status"] == status
    assert record["decisions"] == decisions and record["inspect"] == inspect


def failed_draft(corpus: Path) -> dict:
    first, second = chunk_of(corpus, FIRST), chunk_of(corpus, SECOND)
    return cite(f"{GOOD} [1]. Dropout was applied to every sub-layer [2].",
                (1, first, GOOD), (2, second, "Dropout of 0.2 was applied"))


def test_the_verifiers_decisions_on_failed_checks_are_counted_and_each_attempt_kept(corpus: Path, worker) -> None:
    first = chunk_of(corpus, FIRST)
    record = answer(worker, Named("Machine translation results", failed_draft(corpus),
                                  "ACTION: [2] repair\nNEXT: writer", cite(f"{GOOD} [1].", (1, first, GOOD))))
    assert record["status"] == "complete" and record["verifier_decisions"] == {"repair": 1}
    assert record["team"] == ["describer", "writer", "verifier", "writer"]
    assert [(a["number"], a["mode"], a["revises"], a["failed"]) for a in record["attempts"]] == [
        (1, "write", None, 1), (2, "repair", 1, 0)]
    assert record["returned"] == 2 and record["shown"]["verified"] == 1


def test_a_failed_citation_the_verifier_never_saw_is_counted_undecided(corpus: Path, worker, monkeypatch) -> None:
    monkeypatch.setattr(ask_graph, "ASK_BUDGET", Budget(max_calls=12, max_attempts=1))  # no repair could follow
    record = answer(worker, Named("Machine translation results", failed_draft(corpus), "FINAL: 1"))
    assert record["status"] == "complete" and record["verifier_decisions"] == {"undecided": 1}


def test_the_worker_runs_on_the_model_it_is_given_and_reads_its_digest_for_every_run(
        corpus: Path, manifest: Path, tmp_path: Path, monkeypatch) -> None:
    given: list = []
    digests = iter([{"scripted": "before"}, {"scripted": "after"}, {}])  # by the name the model reports

    def roles(llm=None, **options):
        given.append(llm)
        return Named(*("Machine translation results", DECLINED) * 3)

    monkeypatch.setattr(v2_arms, "RoleCompletion", roles)
    monkeypatch.setattr(v2_arms, "FastEmbedEmbedder", lambda **options: Embedder())
    monkeypatch.setattr(v2_arms, "model_digests", lambda host: next(digests))
    with CorpusStore(corpus) as store, checkpoints(tmp_path / "v2-checkpoints.db") as saver:
        made = v2_arms.Worker(store, saver, llm="a-model", manifest=arm_records.load_manifest(manifest),
                              state=corpus)
        request = {"arm": "ask", "set": "dev", "case": arm_records.case_id({"question": QUESTION})}
        records = [made.answer(request) for _ in range(3)]
    assert given == ["a-model"] and made.settings["llm"] == "a-model"
    # A model pulled between two runs shows in the next record; one it cannot read is missing.
    assert [record["digest"] for record in records] == ["before", "after", None]
    assert [record["status"] for record in records] == ["abstained"] * 3


def test_an_abstention_case_hides_its_answering_paper_from_the_run(corpus: Path, worker) -> None:
    first, second = chunk_of(corpus, FIRST), chunk_of(corpus, SECOND)
    model = Named("Dropout settings", *UNREADABLE, "ABSTAIN: the passages are about dropout")
    record = answer(worker, model, "abst")
    assert record["status"] == "abstained" and record["answer"] is None
    assert (record["decisions"], record["reason"]) == (["ABSTAIN"], "the passages are about dropout")
    assert record["evidence"][0].startswith("Searched")  # searched, not answered from
    assert record["passages"] == [second]
    assert not any(first in user or "28.4 BLEU" in user for _, _, user in model.calls)


def test_replies_the_lead_could_not_use_are_recorded_as_such(worker) -> None:
    record = answer(worker, Named("Machine translation results", *UNREADABLE, "I am thinking.", "Still thinking."))
    assert record["status"] == "incomplete_protocol_failure" and record["decisions"] == ["unusable"]


@pytest.mark.parametrize(("raised", "kind"), [
    (ConnectionError("connection refused"), arm_records.INFRASTRUCTURE),
    (RuntimeError("a bug in the arm"), arm_records.ARM),
])
def test_a_failed_run_is_recorded_against_whoever_failed_it(worker, tmp_path: Path, raised, kind) -> None:
    record = answer(worker, Named("Machine translation results", raised))
    assert record["status"] == "error" and record["error_kind"] == kind
    assert record["error"] == f"{type(raised).__name__}: {raised}"
    assert record["calls"] == 2  # the describer's, and the writer's that failed
    with checkpoints(tmp_path / "v2-checkpoints.db") as saver:
        assert threads(saver) == []


def test_the_worker_writes_a_report_exactly_as_verbatim_report_does(corpus: Path, worker, monkeypatch) -> None:
    from test_report_graph import TRANSLATE
    from verbatim.cli import run as cli

    first = chunk_of(corpus, FIRST)
    replies = (TRANSLATE, "Machine translation", cite(f"{GOOD} [1].", (1, first, GOOD)))
    by_cli, by_worker = Model(*replies), Named(*replies)
    monkeypatch.setattr("verbatim.cli.RoleCompletion", lambda llm=None, **options: by_cli)
    monkeypatch.setattr("sys.argv", ["verbatim", "report", "machine translation", "--state", str(corpus)])
    cli()
    worker.script["model"] = by_worker
    record = worker.answer({"arm": "report", "set": "talks", "order": 0,
                            "case": arm_records.case_id({"topic": "machine translation"})})
    assert by_worker.calls == by_cli.calls  # every model call, word for word
    assert (record["status"], record["calls"], record["escalations"]) == ("complete", 3, 0)
    assert record["team"] == ["editor", "describer", "writer"] and record["code"] == worker.code
    # What the pinned scorer reads of a report, section by section, as v1's worker records it.
    [section] = record["sections"]
    assert (section["heading"], section["status"], section["round"]) == (TRANSLATE, "complete", 0)
    assert section["answer"]["text"] == f"{GOOD} [1]." and section["answer"]["citations"][0]["chunk_id"] == first
    assert section["evidence"][0].startswith("Answered from ")
    assert record["consistency"] == {"shared": [], "verified": [1], "papers": [1], "incomplete": []}


def test_the_worker_falsifies_a_frozen_claim_with_its_paper_visible_then_hidden(corpus: Path, worker) -> None:
    first = chunk_of(corpus, FIRST)
    queries, refutes = "QUERY: translation\nQUERY: German\n", cite(f"{GOOD} [1].", (1, first, GOOD))
    worker.script["model"] = Named(queries, refutes, queries)
    record = worker.answer({"arm": "gaps", "set": "claims", "order": 0, "case": arm_records.case_id({"claim": CLAIM})})
    assert (record["status"], record["planted"], record["calls"]) == ("complete", FIRST, 3)
    # No gap proposed; hidden, the searches reach nothing, so no draft is written, as in v1.
    assert record["team"] == ["falsifier", "writer", "falsifier"]
    visible, hidden = record["visible"], record["hidden"]
    assert visible["verdict"] == "refuted" and visible["citation"] == {"chunk_id": first, "arxiv_id": FIRST,
                                                                       "quote": GOOD}
    # The planted paper hidden, the same quote cites a passage the run never reached.
    assert hidden["verdict"] != "refuted" and FIRST not in hidden["papers"] and hidden["citation"] is None
    # What the pinned scorer counts: a refutation only with a quote the store holds.
    with CorpusStore(corpus) as store:
        passages = score_arms.Passages(store)
        assert score_arms.refuted(record, "visible", passages) and not score_arms.refuted(record, "hidden", passages)


def test_serving_stops_at_an_infrastructure_failure(worker) -> None:
    worker.script["model"] = Named("Machine translation results", ConnectionError("connection refused"))
    request = json.dumps({"arm": "ask", "set": "dev", "case": arm_records.case_id({"question": QUESTION})})
    out = io.StringIO()
    assert v2_arms.serve(worker, [request + "\n", request + "\n"], out) == 3
    [line] = out.getvalue().splitlines()
    assert json.loads(line)["error_kind"] == arm_records.INFRASTRUCTURE


def test_the_worker_refuses_a_set_of_another_kind(worker) -> None:
    case = arm_records.case_id({"question": "how do the two compare?"})
    with pytest.raises(ValueError, match="set 'pairs' holds breadth, not ask cases"):
        worker.answer({"arm": "ask", "set": "pairs", "case": case, "order": 0})


def git(repo: Path, *arguments: str) -> str:
    return subprocess.run(["git", "-C", str(repo), "-c", "user.name=test", "-c", "user.email=test@example.invalid",
                           *arguments], check=True, capture_output=True, text=True).stdout.strip()


def test_the_code_a_record_was_written_by_is_told_apart_committed_or_not(tmp_path: Path) -> None:
    repo = tmp_path / "v2"
    (repo / "src" / "verbatim").mkdir(parents=True)
    (repo / "evals").mkdir()
    (repo / "src" / "verbatim" / "graphs.py").write_text("one")
    (repo / "evals" / "v2_arms.py").write_text("driver")
    (repo / "README.md").write_text("words")
    git(repo, "init", "-q")
    git(repo, "add", ".")
    git(repo, "commit", "-q", "-m", "one")
    committed = v2_arms.code_identity(repo)
    assert committed == {"commit": git(repo, "rev-parse", "HEAD"), "clean": True, "sha256": committed["sha256"]}
    (repo / "README.md").write_text("other words")  # not code a worker runs
    assert v2_arms.code_identity(repo) == committed
    (repo / "src" / "verbatim" / "graphs.py").write_text("two")
    changed = v2_arms.code_identity(repo)
    assert not changed["clean"] and changed["sha256"] != committed["sha256"]
    (repo / "src" / "verbatim" / "new.py").write_text("three")  # a new module, not yet committed
    assert v2_arms.code_identity(repo)["sha256"] not in (committed["sha256"], changed["sha256"])


# -- the driver -----------------------------------------------------------------------------


class Fake:
    """A worker scripted per call: "ok", "infra", ("digest", d), ("code", c), a
    callable run before answering, or an exception to raise."""

    def __init__(self, name: str, log: list, *script) -> None:
        self.name, self.log, self.script = name, log, list(script)

    def answer(self, request: dict) -> dict:
        self.log.append((self.name, request["case"], request["order"]))
        step = self.script.pop(0) if self.script else "ok"
        if isinstance(step, BaseException):
            raise step
        if callable(step):
            step()
            step = "ok"
        digest = step[1] if isinstance(step, tuple) and step[0] == "digest" else "d1"
        code = step[1] if isinstance(step, tuple) and step[0] == "code" else "c1"
        infra = step == "infra"
        return {"set": request["set"], "case": request["case"], "arm": self.name, "order": request["order"],
                "status": "error" if infra else "complete",
                "error_kind": arm_records.INFRASTRUCTURE if infra else None,
                "error": "ConnectionError: refused" if infra else None,
                "model": "m", "digest": digest, "calls": 3, "seconds": 1.0,
                **({"code": {"sha256": code}} if self.name == "v2" else {})}


def files(tmp_path: Path) -> dict[str, Path]:
    return {arm: tmp_path / f"dev.{arm}.jsonl" for arm in v2_arms.ARMS}


def drive(tmp_path: Path, log: list, cases, v1=(), v2=(), current=lambda: "d1", said: list | None = None) -> int:
    workers = {"v1": Fake("v1", log, *v1), "v2": Fake("v2", log, *v2)}
    return v2_arms.drive_cases("dev", "ask", cases, workers, files(tmp_path), model="m", digest="d1", code="c1",
                               current=current, say=(said.append if said is not None else lambda line: None))


def cases_in(path: Path) -> list[str]:
    return [json.loads(line)["case"] for line in path.read_text().splitlines()]


def test_each_case_goes_to_both_arms_back_to_back_the_first_alternating(tmp_path: Path) -> None:
    log: list = []
    assert drive(tmp_path, log, ["c1", "c2", "c3"]) == 0
    assert log == [("v1", "c1", 0), ("v2", "c1", 1), ("v2", "c2", 0), ("v1", "c2", 1),
                   ("v1", "c3", 0), ("v2", "c3", 1)]
    assert cases_in(files(tmp_path)["v1"]) == cases_in(files(tmp_path)["v2"]) == ["c1", "c2", "c3"]


def test_a_driver_that_goes_on_skips_finished_cases_and_reruns_a_half_run_one_for_both(tmp_path: Path) -> None:
    log: list = []
    # Stopped as c2's second arm ran: v2 had answered it, v1 had not.
    assert drive(tmp_path, log, ["c1", "c2"], v1=["ok", KeyboardInterrupt()]) == 130
    assert cases_in(files(tmp_path)["v2"]) == ["c1", "c2"] and cases_in(files(tmp_path)["v1"]) == ["c1"]
    log.clear()
    assert drive(tmp_path, log, ["c1", "c2", "c3"]) == 0
    assert log == [("v2", "c2", 0), ("v1", "c2", 1), ("v1", "c3", 0), ("v2", "c3", 1)]


def test_an_infrastructure_failure_stops_the_driver_and_its_case_is_rerun_for_both(tmp_path: Path) -> None:
    log: list = []
    assert drive(tmp_path, log, ["c1", "c2", "c3"], v2=["ok", "infra"]) == 3
    assert log[-1] == ("v2", "c2", 0)  # v1 is not asked once the run has stopped
    log.clear()
    # The second arm's failure stops it too, with both arms' records on file for the case.
    assert drive(tmp_path, log, ["c1", "c2", "c3"], v1=["infra"]) == 3
    assert log == [("v2", "c2", 0), ("v1", "c2", 1)]
    log.clear()
    assert drive(tmp_path, log, ["c1", "c2", "c3"]) == 0
    assert log == [("v2", "c2", 0), ("v1", "c2", 1), ("v1", "c3", 0), ("v2", "c3", 1)]
    log.clear()
    assert drive(tmp_path, log, ["c1", "c2", "c3"]) == 0 and log == []  # each rerun replaced what it reran
    # The scorer takes each arm's last record, and now finds no case the infrastructure broke.
    for arm in v2_arms.ARMS:
        assert sorted(case for _, case in score_arms.load_records(files(tmp_path)[arm], arm)) == ["c1", "c2", "c3"]


def test_a_worker_that_dies_stops_the_driver_and_its_case_is_rerun(tmp_path: Path) -> None:
    log: list = []
    assert drive(tmp_path, log, ["c1"], v2=[v2_arms.WorkerDied("the v2 worker ended (exit code 1)")]) == 3
    log.clear()
    assert drive(tmp_path, log, ["c1"]) == 0
    assert log == [("v1", "c1", 0), ("v2", "c1", 1)]


def test_a_case_whose_runs_differ_in_digest_or_code_is_rerun_for_both(tmp_path: Path) -> None:
    log: list = []
    assert drive(tmp_path, log, ["c1"], v2=[("digest", "d2")]) == 0
    assert log == [("v1", "c1", 0), ("v2", "c1", 1), ("v1", "c1", 0), ("v2", "c1", 1)]
    log.clear()
    assert drive(tmp_path, log, ["c2"], v2=[("digest", "d2"), ("digest", "d2")]) == 4  # twice: it stops
    log.clear()
    assert drive(tmp_path, log, ["c3"], v2=[("code", "c2"), ("code", "c2")]) == 4  # another version of v2


def test_a_model_pulled_before_or_during_a_case_stops_the_driver_there(tmp_path: Path) -> None:
    digest, log, said = ["d1"], [], []
    # Pulled while case 2 ran: its records claim the old digest, so the case is marked
    # broken, as an infrastructure failure is, for both arms to run again.
    assert drive(tmp_path, log, ["c1", "c2"], v1=["ok", lambda: digest.__setitem__(0, "d2")],
                 current=lambda: digest[0], said=said) == 4
    assert log == [("v1", "c1", 0), ("v2", "c1", 1), ("v2", "c2", 0), ("v1", "c2", 1)]
    assert "while case 2 of 2 ran" in said[-1] and "d2" in said[-1]
    for arm in v2_arms.ARMS:
        assert v2_arms.last_records(files(tmp_path)[arm])["c2"]["error_kind"] == arm_records.INFRASTRUCTURE
    log.clear()
    assert drive(tmp_path, log, ["c1", "c2", "c3"], current=lambda: "d2", said=said) == 4
    assert log == [] and "before case 2 of 3" in said[-1]  # nothing runs on the new weights
    assert drive(tmp_path, log, ["c1", "c2", "c3"]) == 0  # the old weights back: case 2 runs again
    assert log == [("v2", "c2", 0), ("v1", "c2", 1), ("v1", "c3", 0), ("v2", "c3", 1)]


def test_a_digest_that_cannot_be_read_stops_the_driver_and_says_so(tmp_path: Path) -> None:
    def unreachable() -> str:
        raise OSError("connection refused")

    log, said = [], []
    assert drive(tmp_path, log, ["c1"], current=unreachable, said=said) == 3 and log == []
    assert "cannot read the model's digest" in said[-1]
    # Neither worker could read it: two runs alike in having no digest finished nothing,
    # so the case runs again, where counting it would refuse the folder.
    assert drive(tmp_path, log, ["c1"], v1=[("digest", None)], v2=[("digest", None)], said=said) == 3
    assert "the v1 worker could not read m's digest" in said[-1]
    log.clear()
    assert drive(tmp_path, log, ["c1"]) == 0 and log == [("v1", "c1", 0), ("v2", "c1", 1)]


def test_cases_finished_on_another_model_digest_or_version_of_v2_are_not_mixed_in(tmp_path: Path) -> None:
    def finished(digest: str = "d1", code: str = "c1") -> None:
        for arm in v2_arms.ARMS:
            row = {"set": "dev", "case": "c1", "arm": arm, "status": "complete", "error_kind": None,
                   "model": "m", "digest": digest}
            if arm == "v2":
                row["code"] = {"sha256": code}
            files(tmp_path)[arm].write_text(json.dumps(row) + "\n")

    for differs in ({"digest": "d0"}, {"code": "c0"}):
        finished(**differs)
        with pytest.raises(SystemExit, match="1 finished case ran on another model, digest or version of v2"):
            drive(tmp_path, [], ["c1", "c2"])
    # A case left unfinished on another digest is only rerun, as a stop on a changed digest leaves one.
    finished(digest="d0")
    files(tmp_path)["v2"].write_text("")
    log: list = []
    assert drive(tmp_path, log, ["c1"]) == 0 and log == [("v1", "c1", 0), ("v2", "c1", 1)]


def test_the_summary_gives_each_arms_medians(tmp_path: Path) -> None:
    rows = {"v1": [(2, 40.0), (3, 50.0), (10, 900.0)], "v2": [(4, 60.0)]}
    for arm, runs in rows.items():
        files(tmp_path)[arm].write_text("".join(json.dumps(
            {"case": f"c{n}", "arm": arm, "status": "complete", "calls": calls, "seconds": seconds}) + "\n"
            for n, (calls, seconds) in enumerate(runs)))
    assert v2_arms.summary(files(tmp_path), ["c0", "c1", "c2"]) == [
        "v1: 3 cases (complete 3); median 3 calls, 50 s", "v2: 1 case (complete 1); median 4 calls, 60 s"]


def test_one_driver_writes_to_a_records_folder_at_a_time(tmp_path: Path) -> None:
    with v2_arms.driving(tmp_path / "out"):
        with pytest.raises(SystemExit, match="another driver is writing to"):
            with v2_arms.driving(tmp_path / "out"):
                pass
    with v2_arms.driving(tmp_path / "out"):  # free again once the first is done
        pass


# -- drive(): the checks and the workers put together ------------------------------------------


class Spawned:
    """A worker process as drive() starts one, answering from a script; every one made is kept."""

    made: list = []

    def __init__(self, name: str, command: list, cwd: Path, env: dict, log: Path) -> None:
        self.name, self.command, self.cwd, self.env, self.log = name, command, cwd, env, log
        self.requests, self.closed = [], None
        Spawned.made.append(self)

    def answer(self, request: dict) -> dict:
        self.requests.append(request)
        if Spawned.interrupt:
            raise KeyboardInterrupt
        return {"set": request["set"], "case": request["case"], "arm": self.name, "order": request["order"],
                "status": "complete", "error_kind": None, "error": None, "model": v2_arms.EVAL_MODEL,
                "digest": "d1", "calls": 2, "seconds": 1.0,
                **({"code": {"sha256": "c1"}} if self.name == "v2" else {})}

    def close(self, *, at_once: bool = False) -> None:
        self.closed = at_once


@pytest.fixture
def driven(corpus: Path, manifest: Path, tmp_path: Path, monkeypatch):
    """drive() with its checks and processes stood in for, recording what each was given."""
    v1 = tmp_path / "verbatim-v1"
    (v1 / ".venv" / "bin").mkdir(parents=True)
    (v1 / ".venv" / "bin" / "python").write_text("")
    calls: dict = {"pinned": [], "shared": [], "settings": []}
    problems: dict = {"pinned": [], "shared": [], "settings": []}

    def report(python, checkout, env, model):
        calls["settings"].append((python, checkout, env, model))
        return {"package": str(checkout / "src" / "verbatim" / "__init__.py"),
                "settings": {"OLLAMA_HOST": "http://localhost:11434", "ASK_PASSAGES": 8},
                "models": {"writer": model}, "general": model}

    monkeypatch.setattr(v2_arms, "pinned_problems",
                        lambda checkout, commit: calls["pinned"].append((checkout, commit)) or problems["pinned"])
    monkeypatch.setattr(v2_arms, "shared_problems",
                        lambda checkout: calls["shared"].append(checkout) or problems["shared"])
    monkeypatch.setattr(v2_arms, "settings_of", lambda *given: report(*given) if not problems["settings"]
                        else {**report(*given), "general": "a-cloud-model"})
    monkeypatch.setattr(v2_arms, "model_digests", lambda host: {v2_arms.EVAL_MODEL: "d1"})
    monkeypatch.setattr(v2_arms, "code_identity", lambda root=None: {"commit": "abc", "clean": True, "sha256": "c1"})
    monkeypatch.setattr(v2_arms, "Process", Spawned)
    monkeypatch.setenv("PYTHONPATH", str(tmp_path))
    Spawned.made, Spawned.interrupt = [], False
    out = tmp_path / "out"

    def run(*extra: str) -> int:
        return v2_arms.main(["drive", "--set", "dev", "--manifest", str(manifest), "--state", str(corpus),
                             "--v1", str(v1), "--out", str(out), *extra])

    return run, v1, out, calls, problems


def test_drive_runs_a_set_through_both_workers_as_pre_registered(driven, corpus: Path) -> None:
    run, v1, out, calls, _ = driven
    assert run("--limit", "1") == 0
    assert calls["pinned"] == [(v1, v2_arms.PINNED)] and calls["shared"] == [v1]
    # Each checkout's settings, read with its own interpreter from its own folder.
    assert [(python, checkout) for python, checkout, _, _ in calls["settings"]] == [
        (v1 / ".venv" / "bin" / "python", v1), (ROOT / ".venv" / "bin" / "python", ROOT)]
    first, second = Spawned.made
    assert (first.name, first.cwd, first.command[:3]) == ("v1", v1, [str(v1 / ".venv/bin/python"),
                                                                      "evals/v1_arms.py", "serve"])
    assert (second.name, second.cwd, second.command[1]) == ("v2", ROOT, "evals/v2_arms.py")
    for spawned in Spawned.made:
        command = spawned.command
        assert command[command.index("--llm") + 1] == v2_arms.EVAL_MODEL == "gemma4:e4b-mlx"
        assert spawned.env["OLLAMA_MODEL"] == v2_arms.EVAL_MODEL and "PYTHONPATH" not in spawned.env
        assert spawned.env["VERBATIM_STATE_PATH"] == str(corpus.resolve())
        assert spawned.env == calls["settings"][0][2] == calls["settings"][1][2]  # one environment
        assert spawned.closed is False and len(spawned.requests) == 1  # --limit 1 of the set's 2
    assert second.command[second.command.index("--checkpoints") + 1] == str(out / "v2-checkpoints.db")
    assert [json.loads(line)["arm"] for line in (out / "dev.v1.jsonl").read_text().splitlines()] == ["v1"]
    assert [json.loads(line)["arm"] for line in (out / "dev.v2.jsonl").read_text().splitlines()] == ["v2"]


def test_drive_refuses_what_would_not_run_alike(driven) -> None:
    run, _, _, _, problems = driven
    problems["pinned"] = ["../verbatim-v1 is at 0123456789ab, not the pinned 415a9c29b8ff"]
    with pytest.raises(SystemExit, match="not the pinned"):
        run()
    problems["pinned"] = []
    problems["shared"] = ["evals/arm_records.py differs from the pinned one"]
    with pytest.raises(SystemExit, match="arm_records.py differs from the pinned one"):
        run()
    problems["shared"] = []
    problems["settings"] = ["the v2 worker's OLLAMA_MODEL is not"]
    with pytest.raises(SystemExit, match="OLLAMA_MODEL is not gemma4:e4b-mlx"):
        run()
    assert Spawned.made == []  # no worker was started


def test_drive_refuses_a_folder_of_another_setups_runs_before_starting_a_worker(driven, capsys) -> None:
    run, _, out, _, _ = driven
    out.mkdir()
    for arm in v2_arms.ARMS:
        row = {"set": "dev", "case": "c0", "arm": arm, "status": "complete", "error_kind": None,
               "model": v2_arms.EVAL_MODEL, "digest": "d1", **({"code": {"sha256": "c0"}} if arm == "v2" else {})}
        (out / f"dev.{arm}.jsonl").write_text(json.dumps(row) + "\n")
    with pytest.raises(SystemExit, match="1 finished case ran on another model, digest or version of v2"):
        run()
    assert Spawned.made == [] and "through both arms" not in capsys.readouterr().err


def test_drive_refuses_a_folder_another_driver_is_writing_to(driven, capsys) -> None:
    run, _, out, _, _ = driven
    with v2_arms.driving(out):
        with pytest.raises(SystemExit, match="another driver is writing to"):
            run()
    assert Spawned.made == [] and "through both arms" not in capsys.readouterr().err  # it never said it began


def test_drive_refuses_a_model_that_is_not_pulled(driven, monkeypatch) -> None:
    run, *_ = driven
    monkeypatch.setattr(v2_arms, "model_digests", lambda host: {"another-model": "d9"})
    with pytest.raises(SystemExit, match="gemma4:e4b-mlx is not pulled"):
        run()


def test_an_interrupted_drive_ends_its_workers_at_once(driven) -> None:
    run, *_ = driven
    Spawned.interrupt = True
    assert run() == 130
    assert [spawned.closed for spawned in Spawned.made] == [True, True]


def test_the_frozen_manifest_is_held_to_its_pinned_hash(driven, manifest: Path, monkeypatch) -> None:
    run, *_ = driven
    monkeypatch.setattr(v2_arms, "MANIFEST", manifest)  # the test's manifest as the frozen one
    monkeypatch.setattr(v2_arms, "MANIFEST_SHA256", "0" * 64)
    with pytest.raises(SystemExit, match=r"hashes to \w{12}, not the pinned 000000000000"):
        run()
    monkeypatch.setattr(v2_arms, "MANIFEST_SHA256", hashlib.sha256(manifest.read_bytes()).hexdigest())
    assert run() == 0


def test_sets_of_another_manifest_run_only_into_a_folder_of_their_own(manifest: Path) -> None:
    with pytest.raises(SystemExit, match="pass --out"):
        v2_arms.main(["drive", "--set", "dev", "--manifest", str(manifest)])


def test_the_pins_are_the_headers(manifest: Path) -> None:
    header = " ".join(v2_arms.__doc__.split())
    assert v2_arms.PINNED in header and v2_arms.MANIFEST_SHA256 in header
    assert f"Every gate runs on {v2_arms.EVAL_MODEL}." in header
    assert hashlib.sha256(v2_arms.MANIFEST.read_bytes()).hexdigest() == v2_arms.MANIFEST_SHA256


def test_the_driver_refuses_a_case_hiding_a_paper_the_corpus_does_not_hold(corpus: Path, manifest: Path,
                                                                          tmp_path: Path) -> None:
    # v2's scope refuses it and v1's filter hides nothing: the arms would differ before they began.
    with pytest.raises(SystemExit, match="no paper 2699.99999 in this corpus to hide"):
        v2_arms.main(["drive", "--set", "unheld", "--manifest", str(manifest), "--state", str(corpus),
                      "--out", str(tmp_path / "out")])


# -- what the driver checks before the first case ---------------------------------------------


def test_both_workers_get_one_environment_naming_the_model_for_every_role() -> None:
    environ = {"PATH": "/bin", "PYTHONPATH": "/src", "VIRTUAL_ENV": "/venv", "PYTHONHOME": "/home",
               "OLLAMA_TIMEOUT": "900", "OLLAMA_MODEL_WRITER": "another-model"}
    dotenv = {"OLLAMA_MODEL": "a-cloud-model", "OLLAMA_TIMEOUT": "300", "VERBATIM_ASK_PASSAGES": "8",
              "HF_HOME": "/hf", "EMPTY": None}
    env = v2_arms.environment("m", Path("/data/corpus.db"), environ=environ, dotenv=dotenv)
    assert env["OLLAMA_MODEL"] == "m"
    assert all(env[f"OLLAMA_MODEL_{role.upper()}"] == "m" for role in config.ROLES)
    assert env["OLLAMA_TIMEOUT"] == "900"  # the environment wins over .env, as config reads them
    assert (env["VERBATIM_ASK_PASSAGES"], env["HF_HOME"], env["PATH"]) == ("8", "/hf", "/bin")
    assert env["VERBATIM_STATE_PATH"] == "/data/corpus.db" and "EMPTY" not in env
    assert not {"PYTHONPATH", "VIRTUAL_ENV", "PYTHONHOME"} & set(env)


def report(checkout: str, **changes) -> dict:
    loaded = {"package": f"{checkout}/src/verbatim/__init__.py",
              "settings": {"ASK_PASSAGES": 8, "OLLAMA_TIMEOUT": 600.0, "ROLES": ["writer"],
                           "ROLE_MODELS": {"writer": "m"}},
              "models": {"writer": "m", "describer": "m"}, "general": "m"}
    return {**loaded, **changes}


def test_a_worker_whose_settings_differ_or_that_could_call_another_model_is_refused() -> None:
    v1, v2 = Path("/v1"), Path("/v2")
    assert v2_arms.mismatches(report("/v1"), report("/v2", models={"lead": "m"}, settings={
        "ASK_PASSAGES": 8, "OLLAMA_TIMEOUT": 600.0, "ROLES": ["writer", "lead"], "CHECKPOINTS_PATH": "x"}),
        "m", v1, v2) == []
    assert v2_arms.mismatches(report("/v1"), report("/v2", settings={"ASK_PASSAGES": 6}), "m", v1, v2) == [
        "a setting both checkouts read differs: ASK_PASSAGES"]
    assert v2_arms.mismatches(report("/v1", models={"writer": "m", "planner": "cloud"}), report("/v2"),
                              "m", v1, v2) == ["the v1 worker could call another model than m: planner"]
    assert v2_arms.mismatches(report("/v1"), report("/v2", general=None), "m", v1, v2) == [
        "the v2 worker's OLLAMA_MODEL is not m"]
    assert v2_arms.mismatches(report("/v2"), report("/v2"), "m", v1, v2) == [
        "the v1 worker would run the verbatim at /v2/src/verbatim/__init__.py, not its own"]


def test_a_checkouts_settings_are_read_as_its_worker_will_read_them(tmp_path: Path) -> None:
    env = v2_arms.environment("m", tmp_path / "corpus.db", environ=dict(os.environ), dotenv={})
    loaded = v2_arms.settings_of(Path(sys.executable), ROOT, env, "m")
    assert set(loaded["models"]) == set(config.ROLES) and set(loaded["models"].values()) == {"m"}
    assert loaded["general"] == "m" and Path(loaded["package"]).is_relative_to(ROOT)
    assert loaded["settings"]["STATE_PATH"] == str(tmp_path / "corpus.db")


def test_the_v1_checkout_must_be_the_pinned_commit_unchanged(tmp_path: Path) -> None:
    repo = tmp_path / "v1"
    repo.mkdir()
    assert v2_arms.pinned_problems(repo, "0" * 40) == [
        f"no checkout at {repo}: make it with `git worktree add --detach {repo} {'0' * 40}`"]
    git(repo, "init", "-q")
    (repo / "file.txt").write_text("pinned")
    git(repo, "add", "file.txt")
    git(repo, "commit", "-q", "-m", "pin")
    commit = git(repo, "rev-parse", "HEAD")
    assert v2_arms.pinned_problems(repo, commit) == []
    assert v2_arms.pinned_problems(repo, "0" * 40) == [f"{repo} is at {commit[:12]}, not the pinned 000000000000"]
    (repo / "file.txt").write_text("changed")
    (repo / "new.txt").write_text("untracked files are not the pinned code's concern")
    assert v2_arms.pinned_problems(repo, commit) == [f"{repo} has changed files: file.txt"]


def test_the_record_format_both_workers_share_is_the_pinned_one(tmp_path: Path) -> None:
    v1 = tmp_path / "v1"
    (v1 / "evals").mkdir(parents=True)
    (v1 / "evals" / "arm_records.py").write_bytes((ROOT / "evals" / "arm_records.py").read_bytes())
    assert v2_arms.shared_problems(v1) == []
    (v1 / "evals" / "arm_records.py").write_text("# another record format\n")
    assert v2_arms.shared_problems(v1) == [
        f"evals/arm_records.py differs from the pinned one in {v1}: both workers write the record it defines"]


ECHO = """
import json, sys
print("starting up", file=sys.stderr, flush=True)
for line in sys.stdin:
    request = json.loads(line)
    if request["case"] == "die":
        sys.exit(5)
    if request["case"] == "chatty":
        print("a library's line", flush=True)
        print(json.dumps({"note": "not a record"}), flush=True)
    if request["case"] == "half":
        sys.stdout.write('{"case": "half", "arm"')
        sys.stdout.flush()
        sys.exit(6)
    answered = "someone else" if request["case"] == "wrong" else request["case"]
    print(json.dumps({"case": answered}), flush=True)
"""


def echo(tmp_path: Path) -> v2_arms.Process:
    return REAL_PROCESS("echo", [sys.executable, "-c", ECHO], tmp_path, dict(os.environ), tmp_path / "echo.log")


def test_a_worker_process_answers_line_by_line_and_its_end_is_noticed(tmp_path: Path) -> None:
    process = echo(tmp_path)
    try:
        assert process.answer({"case": "c1"}) == {"case": "c1"}
        with pytest.raises(v2_arms.WorkerDied, match=r"the echo worker ended \(exit code 5\)"):
            process.answer({"case": "die"})
    finally:
        process.close()
    assert "starting up" in (tmp_path / "echo.log").read_text()  # what it logs goes to its log


def test_lines_a_worker_prints_that_are_not_its_record_are_logged_and_passed_by(tmp_path: Path) -> None:
    process = echo(tmp_path)
    try:
        assert process.answer({"case": "chatty"}) == {"case": "chatty"}
        with pytest.raises(v2_arms.WorkerDied, match="the echo worker answered case someone else, not wrong"):
            process.answer({"case": "wrong"})
    finally:
        process.close()
    logged = (tmp_path / "echo.log").read_text()
    assert "a library's line" in logged and "not a record" in logged


def test_half_a_record_from_a_dying_worker_ends_it_as_a_dead_worker(tmp_path: Path) -> None:
    process = echo(tmp_path)
    try:
        with pytest.raises(v2_arms.WorkerDied, match=r"exit code 6"):
            process.answer({"case": "half"})
    finally:
        process.close()


def test_a_worker_process_can_be_ended_at_once(tmp_path: Path) -> None:
    import time

    busy = REAL_PROCESS("busy", [sys.executable, "-c", "import time; time.sleep(120)"], tmp_path,
                        dict(os.environ), tmp_path / "busy.log")
    started = time.monotonic()
    busy.close(at_once=True)  # a worker in the middle of a case: that case is rerun anyway
    assert time.monotonic() - started < 10 and busy.process.returncode is not None


# -- M4: the team arm -----------------------------------------------------------------------


def test_the_worker_runs_a_teams_case_exactly_as_verbatim_team_does(corpus: Path, worker, monkeypatch,
                                                                     capsys) -> None:
    from test_cli_team import RESEARCH, team

    first = chunk_of(corpus, FIRST)
    replies = ("Machine translation results", *RESEARCH, cite(f"{GOOD} [1].", (1, first, GOOD)))
    by_cli, by_worker = Model(*replies), Named(*replies)
    asked: list = []
    real = runner.run

    def recording(question, deps, **options):
        asked.append((options["settings"], deps.budget, deps.instructions, deps.max_turns, deps.needs, deps.plain))
        return real(question, deps, **options)

    monkeypatch.setattr(runner, "run", recording)
    team(monkeypatch, corpus, by_cli, "how do the two compare?")
    capsys.readouterr()
    worker.script["model"] = by_worker
    record = worker.answer({"arm": "team", "set": "pairs", "order": 0,
                            "case": arm_records.case_id({"question": "how do the two compare?"})})
    assert record["status"] == "complete" and record["arm"] == "v2"
    assert by_worker.calls == by_cli.calls  # every model call, word for word
    assert asked[0] == asked[1] and asked[0][0]["team"] == {"tasks": 3, "needs": 2, "max_steps": 12}
    assert record["team"] == ["describer", "lead", "researcher", "researcher", "skeptic", "skeptic", "writer"]
    assert record["research"] == [["researcher", "the BLEU score", 1], ["skeptic", "it translates well", 1]]
    assert record["from_skeptic"] == [0, 1]
    assert record["decisions"] == ["NEXT: researcher, skeptic"]  # code wrote, then returned the clean attempt
