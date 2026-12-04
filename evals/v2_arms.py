"""Drive both arms of the v2 evaluation. The driver is built at M3; this header is
the evaluation, pre-registered at M0 (plan revision 6) and fixed from here on; any
correction made before a test run is dated under AMENDMENTS.

PINNED
v1, its worker (evals/v1_arms.py), the scorer (evals/score_arms.py) and every
set are fixed at commit 415a9c29b8ff1d325e0adb2a366b41abf5bfad34 on main,
checked out detached at ../verbatim-v1. evals/v2/manifest.json names each set
with its SHA-256; the manifest's own SHA-256 is
19fbb04706af797af9b22053714c8995500f04b20ce19a6a13c242e681b2fe2c.

ARMS
  ask, abstention, human  v1: `verbatim ask` with its CLI defaults (hybrid
                          search, citation-graph leg, gated ColBERT; reflection,
                          quotation check and subject check on). v2: `ask`.
  team                    v1: `verbatim team` (reflection on). v2: `team`.
  reports                 v1: `verbatim report --agents`. v2: `report`.
  gaps                    v1's falsifier and v2's `gaps` falsifier, on the same
                          frozen claims.

HOW THE ARMS RUN
- Two long-lived workers, one per checkout, each in its own environment; the v1
  worker runs in ../verbatim-v1. Both only read the store: the main checkout's
  data/corpus.db, given to both as VERBATIM_STATE_PATH.
- Both workers get the same explicit environment, with gemma4:e4b-mlx as the
  model for every role. Before the first case the driver loads each checkout's
  settings exactly as its worker will, and refuses to start if a setting both
  checkouts have differs or if either could call another model. (The main
  checkout's .env sets OLLAMA_MODEL=gemma4:31b-cloud; the pinned one has none.)
- Each case goes to both workers, back to back. In the set's frozen order the
  first case goes to v1 first, the next to v2 first, and so on.
- Every gate runs on gemma4:e4b-mlx. Each run records the model's digest, and a
  case whose two runs differ in digest is rerun for both arms. A later run of
  the same sets on gemma4:31b-cloud is reported, not gated.

RECORDS
One per arm per case: set, case id, arm, order, status; the answer (text;
citations with marker, chunk id and quote; rejected citations; declined); the
passage ids in rank order; subject and closeness; calls, tokens in and out,
seconds; model and digest; error kind. Team, report and gaps records carry the
same per section or per claim, plus the verdict and effort counts. The pinned
scorer scores both arms from these records alone and trusts neither: a citation
is verified only if its quote is, word for word, in the passage the store holds.

ERRORS
Connection errors, HTTP 401/402/429/5xx and a model that is not pulled stop the
driver, and the case is rerun for both arms when it resumes. Any other exception
counts against the arm that raised it: it scores 0 and counts as incomplete.

SETS (evals/v2; first evaluation | sealed second)                      gate
  dev         60 questions, 9 two-paper questions, 10 claims, and 2
              report topics written at M5; the only data used for
              iterating                                                none
  test        test-a 1,040 | test-b 1,040 (both more if sizing says)   P2, P3
  human       drawn from test-a | from test-b, by the seed "human"     P1
  abstention  400 from test-a with the answering paper hidden, plus
              heldout.jsonl's 5 unanswerable cases | 400 from test-b   abstention
  team        evals/breadth/questions.jsonl, 24 | team-b, 24           team
  reports     reports-a, 10 topics | reports-b, 10                     reports
  gaps        gaps-a, 50 claims | gaps-b, 50                           gaps
A hidden paper is hidden in every version. Any filter turns the title and graph
search legs off in both arms, so the abstention cases that hide a paper run
without them and the 5 unanswerable ones, which hide nothing, run with them.

PRIMARY METRICS (ask; all three must pass)                          margin
  P1  correct and supported: your blind score of 2 (of 0, 1, 2)    10 points
  P2  verified grounding: at least one verified citation, and
      every sentence that makes a claim carries one                  5 points
  P3  a verified citation to an expected paper (any version)         5 points
Decision: v2 is non-inferior if the lower bound of the 95% paired-bootstrap
interval of (v2 - v1) is above -margin, taking the lowest bound over 10 seeds of
10,000 resamples. Requiring all three is an intersection-union test, so a wrong
merge stays at or below 2.5% in one evaluation without adjustment, and at or
below about 4.9% over the two PROCEDURE allows. Superiority is claimed only from
Holm-adjusted tests.

SIZING (fixed after the M3 pilot, before any test run)
- Test sets: n = max(1,040, 13.0 * d_hi / margin^2) for test-a and test-b
  alike: 95% power for a v2 equal to v1. d_hi is the larger of P2's and P3's
  upper ends of d + 1.96 * sqrt(d * (1 - d) / 60), where d is the share of the
  60 dev questions on which the arms disagree on that metric.
- Human sample: n = 1,300 * d_P1, at least 120 and at most 300, where d_P1 is
  the share of your 40 blind dev pairs on which the arms disagree on P1.

OTHER GATES (count rules on small samples: they screen for regressions)
  abstention  the decline-or-warn rate is non-inferior with a margin of 8
              points, by the same bootstrap rule. The scorer recomputes it: no
              verified citation, or subject closeness below 0.65
              (SUBJECT_WARN_BELOW). A failed run does not decline.
  team        blind losses <= blind wins + 4
  reports     blind losses <= blind wins + 4; v2's share of verified claim
              sentences within 7 points of v1's; incomplete v2 reports <= failed
              v1 reports + 1; report wall time <= 3x v1's. Accepted knowingly: a
              7-3 blind loss passes on 10 topics.
  gaps        planted refutations v2 misses that v1 found, minus the reverse,
              <= 4. A refutation counts only with a quote the store holds.
  runtime     protocol failures <= 5% of v2 runs; budget_exhausted <= 5%
  cost        median plain-ask calls and median latency each <= 3x v1's, in the
              same session; checked first at the M3 and M5 pilots

BLIND SCORING
The scorer builds one sheet per set with the arms' labels hidden; the mapping is
sealed outside the repository and not opened before scoring. The sheet's
manifest is committed before any score and your labels after it. Unblinding
refuses a sheet with an answer unscored or a score outside 0-2. No sheet is
built and no gate is scored until both arms have records for every case of the
set.

REPORTED, NOT GATED
Holm-adjusted secondaries (failed checks per answer, unbacked sentences, uncited
claim sentences); false refutations with the planted paper hidden; the
Verifier's decisions on failed checks; INSPECT's use and the share followed by
anything other than accept (under 10% makes it a candidate for removal); size
beside the 1,585 lines it replaces.

PROCEDURE
Every gate runs once on its first set. If any fails, work continues on dev
only, then every gate runs once on its sealed second set. If that fails too
(M9), the cleanup still ships with the RulePolicy Lead (v1's rules as Lead
decisions under the same contract) as the default, the agent Lead behind
`--lead agent`, and the README saying which is the default and why.

ACCEPTED RISKS
A v2 equal to v1 passes the first evaluation about 73% of the time and one of
the two about 93%. The second chance works both ways: a v2 truly worse by a full
margin passes one evaluation at most 2.5% of the time, and one of the two at
most about 4.9% (1 - 0.975^2). A v2 truly 2 points worse on P2 passes that gate
about 58% of the time at 1,040 cases: a 5-point loss is the loss accepted.

AMENDMENTS
2026-11-12, before any test run, after a review: the wrong-merge figure now
counts the sealed second evaluation (at most 2.5% for one evaluation, about 4.9%
over both). No rule, margin, set or size changed.
2026-12-04, before any test run, by SIZING: on dev pilot 5, the design as
frozen, the arms disagree on P2 for 12 of the 60 questions (P3: 1), so d_hi is
0.301 and test-a and test-b grow from 1,040 to 1,567 cases each. The 527 more
in each were written as test-a's authored rows were, by `verbatim author-cases`
on gemma4:e4b-mlx (the digest the manifest records) from titles and abstracts
only, and appended, every paper of every other set and key excluded, the other
test set's and the planted gap claims' too. The abstention sets stay as drawn.
No rule or margin changed. The manifest's SHA-256 is now
c8ed9faa883a40a1734c00dd943a91dace8245c64141cd24293ba74a55b431e1.
2026-12-04, before any test run, by your choice: the human sample is fixed at
300 pairs, drawn from test-a and, if the sealed evaluation runs, from test-b:
the most SIZING allows, set without the 40 dev pairs' labels, which were not
scored. A size fixed before any result cannot be fitted to one, and 300 is at
least what the rule gives for any d_P1, so P1 loses no power. No other rule,
margin, set or size changed.
"""

from __future__ import annotations

import argparse
from collections import Counter
from collections.abc import Callable, Iterable, Iterator, Mapping, Sequence
from contextlib import contextmanager
from dataclasses import dataclass, replace
import hashlib
import json
import os
from pathlib import Path
from statistics import median
import subprocess
import sys
import time
from typing import Any, TextIO
from urllib.request import urlopen
from uuid import uuid4

try:
    import fcntl
except ImportError:  # Windows has no flock; there a records folder is not held
    fcntl = None  # type: ignore[assignment]

from dotenv import dotenv_values

from verbatim import config
from verbatim.agents import ask_graph, gaps_graph, report_graph, runner
from verbatim.agents.contract import FAILED, TERMINAL_STATES
from verbatim.agents.protocol import ProtocolError, parse_lead
from verbatim.agents.runtime import checkpoints
from verbatim.agents.scoped import ScopedCorpus
from verbatim.agents.state import CitationRecord, Draft, Final, Inspect, Next, spent
from verbatim.answers import RoleCompletion
from verbatim.cli import ask_settings, build_parser, from_skeptic, gaps_settings, report_settings, team_settings
from verbatim.corpus import CorpusStore
from verbatim.embedding import FastEmbedEmbedder
from verbatim.evidence import describe_evidence

sys.path.insert(0, str(Path(__file__).resolve().parent))
from arm_records import (  # noqa: E402
    ERROR,
    INFRASTRUCTURE,
    MANIFEST,
    SetEntry,
    answer_fields,
    case_id,
    load_manifest,
    read_set,
    record,
    sha256_of,
)

USAGE = """Run a frozen set through both arms, as the header of evals/v2_arms.py pre-registers.

  drive  both workers, v1 from the pinned checkout and v2 from this one, each case
         to both back to back; records go to OUT/SET.v1.jsonl and OUT/SET.v2.jsonl,
         each worker's log beside them, and the same command again goes on where
         a run stopped. The sets of a manifest of your own run into a folder of
         their own (--out).
  serve  the v2 worker: one JSON request per stdin line, one record per stdout line

  uv run python evals/v2_arms.py drive --set dev --limit 4
"""

ARM_NAME = "v2"
ARMS = ("v1", "v2")
# The pins the header gives, held to it by a test: v1's commit, the frozen
# manifest's hash, and the model every gate runs on.
PINNED = "415a9c29b8ff1d325e0adb2a366b41abf5bfad34"
MANIFEST_SHA256 = "c8ed9faa883a40a1734c00dd943a91dace8245c64141cd24293ba74a55b431e1"
EVAL_MODEL = "gemma4:e4b-mlx"
ROOT = Path(__file__).resolve().parent.parent
V1_CHECKOUT = ROOT.parent / "verbatim-v1"
RESULTS = ROOT / "evals" / "results" / "v2-arms"
# What a record's v2 code is: the package, this worker, the record format, and
# what they run on.
CODE = ("src/verbatim", "evals/v2_arms.py", "evals/arm_records.py", "pyproject.toml", "uv.lock")
SHARED = "evals/arm_records.py"  # the record format both workers write, pinned with v1
DIGEST_RERUNS = 1  # a case whose two runs differ in digest is rerun for both, this many times
STOPPED, DIGEST_CHANGED, INTERRUPTED = 3, 4, 130  # how the driver ends when it ends early
# Variables that could make a worker run another checkout's code; neither gets them.
CLEARED = ("PYTHONPATH", "PYTHONHOME", "VIRTUAL_ENV")


def model_digests(host: str) -> dict[str, str]:
    """Each pulled model's digest, read as v1's worker reads them."""
    with urlopen(f"{host.rstrip('/')}/api/tags", timeout=config.HTTP_TIMEOUT) as response:  # noqa: S310
        body = json.loads(response.read())
    return {item["name"]: item.get("digest", "") for item in body.get("models", [])}


def current_digest(host: str, model: str) -> str | None:
    """The model's digest as the server has it now; None if it is not pulled."""
    digests = model_digests(host)
    return digests.get(model) or digests.get(f"{model}:latest")


def code_identity(root: Path = ROOT) -> dict[str, Any]:
    """Which v2 code a record was written by: the commit, whether the code differs
    from it, and a hash of the code as it is, which tells uncommitted changes apart
    from one another too. The code is the files CODE names, untracked ones included."""
    def git(*arguments: str) -> str:
        return subprocess.run(["git", "-C", str(root), *arguments], capture_output=True, text=True,
                              check=True).stdout

    digest = hashlib.sha256()
    for name in sorted(git("ls-files", "--cached", "--others", "--exclude-standard", "--", *CODE).splitlines()):
        path = root / name
        if path.is_file():  # a tracked file deleted from the tree is gone from the code
            digest.update(name.encode() + b"\0" + path.read_bytes() + b"\0")
    return {"commit": git("rev-parse", "HEAD").strip(),
            "clean": not git("status", "--porcelain", "--", *CODE).strip(),
            "sha256": digest.hexdigest()}


# -- the v2 worker -------------------------------------------------------------------------------


REFUSED_KEPT = 2000  # characters kept of each refused Lead reply


@dataclass(frozen=True)
class Decided:
    """One decision of the Lead's, how many attempts were on the board when it made
    it, and each reply refused on the way to it, with why."""

    action: Any
    attempts: int
    refused: tuple[tuple[str, str], ...] = ()


class Recorded:
    """The Lead's policy, keeping each decision it returns for the record, and each
    reply refused on the way with its reason, which the run itself drops (the third
    pilot's five first-turn protocol failures left no trace). The run decides
    exactly as it would without it."""

    def __init__(self, policy: Any, decisions: list[Decided]) -> None:
        self.policy, self.decisions = policy, decisions

    def decide(self, view: str, facts: Any, refuse: Callable[[Any], str | None],
               ask: Callable[[str, str], str]) -> Any:
        replies: list[str] = []
        reasons: dict[int, str | None] = {}  # by reply: the contract's verdict on what the parser read

        def asking(system: str, user: str) -> str:
            replies.append(ask(system, user))
            return replies[-1]

        def refusing(action: Any) -> str | None:
            reasons[len(replies) - 1] = why = refuse(action)
            return why

        action = self.policy.decide(view, facts, refusing, asking)
        refused = []
        for at, reply in enumerate(replies):
            why = reasons[at] if at in reasons else unreadable(reply)
            if why is not None:
                refused.append((reply[:REFUSED_KEPT], why))
        self.decisions.append(Decided(action, len(facts.attempts), tuple(refused)))
        return action


def unreadable(reply: str) -> str | None:
    """Why the parser refused a Lead reply the contract never saw: what the Lead was told."""
    try:
        parse_lead(reply)
    except ProtocolError as error:
        return str(error)
    return None


def described(action: Any) -> str:
    """One Lead decision as the record keeps it: its key and what it named."""
    if isinstance(action, Next):
        return "NEXT: " + ", ".join(action.steps) + (
            f" (PASSAGES: {len(action.passages)})" if action.passages else "")
    if isinstance(action, Inspect):
        return f"INSPECT: {len(action.ids)}"
    if isinstance(action, Final):
        return f"FINAL: {action.attempt}"
    return "unusable" if action is None else "ABSTAIN"


def inspect_use(decisions: Sequence[Decided]) -> dict[str, int]:
    """INSPECT's use: every INSPECT ("all"), and what the scorer reports as its
    share, the INSPECTs made with an attempt on the board and followed by another
    decision ("used"), of which those followed by anything but returning an
    attempt. One made before the first attempt cannot be followed by returning
    one, and one that ends the run is followed by nothing, so neither can show
    whether looking changed course."""
    every = used = after = 0
    for at, decided in enumerate(decisions):
        if isinstance(decided.action, Inspect):
            every += 1
            if decided.attempts and at + 1 < len(decisions):
                used += 1
                after += not isinstance(decisions[at + 1].action, Final)
    return {"all": every, "used": used, "not_accept_after": after}


def verifier_decisions(citations: Iterable[CitationRecord]) -> dict[str, int]:
    """What became of each citation whose check failed: the Verifier's decision,
    or "undecided" where it made none."""
    return dict(sorted(Counter(item.decision or "undecided" for item in citations
                               if item.check == FAILED).items()))


def attempts(drafts: Iterable[Draft]) -> list[dict[str, Any]]:
    """Each attempt: how it was written, from how many passages, and what the
    check found in it before any decision of the Verifier's."""
    return [{"number": draft.number, "mode": draft.brief.mode, "revises": draft.revises,
             "passages": len(draft.brief.passage_ids), "verified": draft.tally.verified,
             "failed": draft.tally.failed, "unbacked": draft.tally.unbacked, "uncited": draft.tally.uncited}
            for draft in sorted(drafts, key=lambda draft: draft.number)]


class Worker:
    """One v2 process: `verbatim ask`, `team`, `report` or `gaps` on each case, as
    its set's arm says, with the clients the CLI builds kept across
    requests and its runs saved as the CLI saves them, in a
    checkpoint file of the evaluation's own. Each attempt at a case is a thread of
    its own, deleted once recorded, since an evaluated run is never resumed. Every
    record says which v2 code wrote it, and the model's digest as it was then."""

    def __init__(self, corpus: CorpusStore, saver: Any, *, llm: str | None,
                 manifest: dict[str, SetEntry], state: Path) -> None:
        self.corpus, self.saver, self.manifest = corpus, saver, manifest
        # `verbatim ask --state STATE [--llm LLM]`'s settings, read from the CLI's own parser.
        self.settings = ask_settings(build_parser().parse_args(
            ["ask", "--state", str(state), *(["--llm", llm] if llm else [])]))
        # `verbatim team QUESTION --state STATE [--llm LLM]`'s: its defaults for --tasks, --needs, --max-steps.
        self.team_settings = team_settings(build_parser().parse_args(
            ["team", "-", "--state", str(state), *(["--llm", llm] if llm else [])]))
        # `verbatim gaps TOPIC --state STATE [--llm LLM]`'s: its defaults for --limit and --queries.
        self.gaps_settings = gaps_settings(build_parser().parse_args(
            ["gaps", "-", "--state", str(state), *(["--llm", llm] if llm else [])]))
        # `verbatim report TOPIC --state STATE [--llm LLM]`'s, with report's defaults.
        self.report_settings = report_settings(build_parser().parse_args(
            ["report", "-", "--state", str(state), *(["--llm", llm] if llm else [])]))
        self.code = code_identity()
        self._sets: dict[str, dict[str, dict[str, Any]]] = {}
        self._clients: dict[str, Any] = {}

    @property
    def embedder(self) -> Any:
        if "embedder" not in self._clients:
            self._clients["embedder"] = FastEmbedEmbedder(model_name=self.settings["model"])
        return self._clients["embedder"]

    @property
    def completion(self) -> Any:
        if "roles" not in self._clients:
            self._clients["roles"] = RoleCompletion(self.settings["llm"])
        return self._clients["roles"]

    def rows(self, set_name: str) -> dict[str, dict[str, Any]]:
        """A set's rows by case id, read once and only if its hash still matches."""
        if set_name not in self._sets:
            self._sets[set_name] = {case_id(row): row for row in read_set(self.manifest[set_name])}
        return self._sets[set_name]

    def ask(self, case: dict[str, Any], thread: str, decisions: list[Decided],
            arm: str = "ask") -> tuple[runner.Outcome, ScopedCorpus]:
        """`verbatim ask QUESTION`, or for the team arm `verbatim team QUESTION`,
        on one case, the papers it names hidden from the run."""
        settings = self.team_settings if arm == "team" else self.settings
        scope = ScopedCorpus(self.corpus, case.get("hide", ()))
        deps = ask_graph.ask_deps(settings, scope, self.embedder, self.completion)
        deps = replace(deps, policy=Recorded(deps.policy, decisions))
        return runner.run(case["question"], deps, saver=self.saver, thread_id=thread,
                          settings=settings), scope

    def report(self, case: dict[str, Any], thread: str) -> runner.Outcome:
        """`verbatim report TOPIC` on one case: the Editor on the client the CLI
        builds, and each section on a client of its own, as the CLI gives it."""
        settings = self.report_settings
        deps = report_graph.report_deps(settings, ScopedCorpus(self.corpus), self.embedder, self.completion,
                                        lambda index: RoleCompletion(settings["llm"]))
        return runner.run(case["topic"], deps, saver=self.saver, thread_id=thread, settings=settings)

    def report_fields(self, outcome: runner.Outcome, thread: str) -> dict[str, Any]:
        """What the scorer reads of a report, section by section, as v1's worker
        records one, and what v2 reports of how it wrote it: each section's state,
        why, and the round shown; the sections sent back; the facts across them."""
        facts = outcome.state.get("consistency")
        return {
            "sections": [{"heading": section.heading, "answer": answer_fields(section.answer),
                          "subject": section.subject, "closeness": section.closeness,
                          "evidence": report_graph.section_evidence(self.corpus, section), "status": section.status,
                          "reason": section.reason, "round": section.round} for section in outcome.sections],
            "escalations": sum(bool(section.round) for section in outcome.state.get("sections", [])),
            "thread": thread,
            "reason": outcome.reason,
            "team": [step.name for step in outcome.ledger if step.kind == "model"],
            "consistency": None if facts is None else {
                "shared": [[chunk_id, list(indexes)] for chunk_id, indexes in facts.shared],
                "verified": list(facts.verified), "papers": list(facts.papers),
                "incomplete": list(facts.incomplete)},
        }

    def gaps(self, case: dict[str, Any], outcomes: list[runner.Outcome]) -> dict[str, Any]:
        """`verbatim gaps`'s Falsifier on one frozen claim, with its paper visible and
        then hidden, as v1's worker runs v1's: the claim falsified as it is, with no
        gap proposed, each condition a run of its own, appended to `outcomes`. Each
        condition is recorded as v1's worker records it, with how its run ended; a run
        that failed ends the case."""
        payload: dict[str, Any] = {"planted": case["arxiv_id"]}
        for condition, hidden in (("visible", ()), ("hidden", (case["arxiv_id"],))):
            deps = gaps_graph.gaps_deps(self.gaps_settings, ScopedCorpus(self.corpus, hidden), self.embedder,
                                        self.completion)
            outcome = runner.run(case["topic"], replace(deps, claims=(case["claim"],)))
            outcomes.append(outcome)
            if outcome.error is not None:
                break
            [found] = outcome.state["findings"]
            payload[condition] = {
                "verdict": found.verdict, "reason": found.reason, "status": found.status,
                "queries": list(found.queries), "papers": list(found.papers), "passages": found.passages,
                "citation": None if found.citation is None else {
                    "chunk_id": found.citation.chunk_id, "arxiv_id": found.citation.arxiv_id,
                    "quote": found.citation.quoted_text},
            }
        payload["team"] = [step.name for outcome in outcomes for step in outcome.ledger if step.kind == "model"]
        return payload

    def fields(self, case: dict[str, Any], outcome: runner.Outcome, scope: ScopedCorpus,
               decisions: Sequence[Decided], thread: str) -> dict[str, Any]:
        """What the scorer reads, as v1's worker records it, and what v2 reports of its own choices."""
        state, answer = outcome.state, outcome.answer
        evidence = [] if outcome.status == ERROR else describe_evidence(
            self.corpus, case["question"], ask_graph.shown_passages(scope, outcome), subject=state.get("subject"),
            closeness=state.get("closeness")).lines(answered=answer is not None)
        shown = outcome.tally
        return {
            "answer": answer_fields(answer),
            "passages": list(state.get("opening", [])),
            "subject": state.get("subject"),
            "closeness": state.get("closeness"),
            "evidence": list(evidence),
            "thread": thread,
            "returned": outcome.returned,
            "reason": outcome.reason,
            "shown": None if shown is None else {"verified": shown.verified, "failed": shown.failed,
                                                 "unbacked": shown.unbacked, "uncited": shown.uncited},
            "team": [step.name for step in outcome.ledger if step.kind == "model"],
            "decisions": [described(decided.action) for decided in decisions],
            "refused": [{"decision": at, "reply": reply, "why": why}
                        for at, decided in enumerate(decisions) for reply, why in decided.refused],
            "attempts": attempts(state.get("drafts", [])),
            "inspect": inspect_use(decisions),
            "verifier_decisions": verifier_decisions(state.get("citations", [])),
            "research": [list(step) for step in ask_graph.research_found(state.get("notes", []),
                                                                         state.get("board", []))],
            "from_skeptic": None if answer is None else list(from_skeptic(state.get("board", []), answer)),
        }

    def answer(self, request: dict[str, Any]) -> dict[str, Any]:
        """Run one request and return its record, failures included."""
        set_name, case, order = request["set"], request["case"], int(request.get("order", 0))
        entry = self.manifest[set_name]
        if entry.arm != request["arm"]:
            raise ValueError(f"set {set_name!r} holds {entry.kind}, not {request['arm']} cases")
        row = self.rows(set_name)[case]
        thread = f"{set_name}-{case}-{uuid4().hex[:8]}"
        started = time.monotonic()
        outcomes: list[runner.Outcome] = []
        payload: dict[str, Any] = {}
        decisions: list[Decided] = []
        try:
            if entry.arm == "report":
                outcomes = [self.report(row, thread)]
                payload = self.report_fields(outcomes[0], thread)
            elif entry.arm == "gaps":
                payload = self.gaps(row, outcomes)
            else:
                outcome, scope = self.ask(row, thread, decisions, entry.arm)
                outcomes = [outcome]
                payload = self.fields(row, outcome, scope, decisions, thread)
            # Each run's own state; of a gaps case's two runs, the worse.
            status = max((outcome.status for outcome in outcomes), key=TERMINAL_STATES.index)
            error = next((outcome.error for outcome in outcomes if outcome.error is not None), None)
        except Exception as raised:  # noqa: BLE001 - every failure is recorded and classified
            status, error = ERROR, raised
        finally:
            self.saver.delete_thread(thread)
        seconds = time.monotonic() - started
        cost = spent([step for outcome in outcomes for step in (*outcome.ledger, *outcome.lost)])
        model = getattr(self._clients.get("roles"), "model", None)
        return record(
            set_name=set_name, case=case, arm=ARM_NAME, order=order, status=status,
            spent={"calls": cost.calls, "tokens_in": cost.tokens_in, "tokens_out": cost.tokens_out,
                   "model_seconds": round(cost.seconds, 3), "seconds": round(seconds, 3)},
            model=model, digest=self.digest(model), error=error, code=self.code, **payload)

    def digest(self, model: str | None) -> str | None:
        """The model's digest as the server has it after the run, read for every
        record, so a model pulled during an evaluation shows in the next one."""
        if model is None:
            return None
        try:
            return current_digest(config.OLLAMA_HOST, model)
        except Exception:  # noqa: BLE001 - a digest it cannot read is recorded as missing
            return None


def serve(worker: Worker, lines: Iterable[str], out: TextIO) -> int:
    """Answer requests until stdin closes. An infrastructure failure ends the worker."""
    for line in lines:
        if not line.strip():
            continue
        result = worker.answer(json.loads(line))
        out.write(json.dumps(result) + "\n")
        out.flush()
        if result["error_kind"] == INFRASTRUCTURE:
            return STOPPED
    return 0


# -- the driver ----------------------------------------------------------------------------------


class WorkerDied(RuntimeError):
    """A worker's process ended, or answered another case, before it wrote a request's record."""


class Process:
    """One arm's worker in a process of its own, run from its own checkout: one
    JSON request per line in, one record per line out. What it logs goes to `log`,
    and so does any line on its output that is not a record."""

    def __init__(self, name: str, command: Sequence[str], cwd: Path, env: Mapping[str, str],
                 log: Path) -> None:
        self.name = name
        log.parent.mkdir(parents=True, exist_ok=True)
        self._log = log.open("a", encoding="utf-8")
        self.process = subprocess.Popen(list(command), cwd=cwd, env=dict(env), stdin=subprocess.PIPE,
                                        stdout=subprocess.PIPE, stderr=self._log, text=True, bufsize=1)

    def answer(self, request: dict[str, Any]) -> dict[str, Any]:
        assert self.process.stdin is not None and self.process.stdout is not None
        try:
            self.process.stdin.write(json.dumps(request) + "\n")
            self.process.stdin.flush()
        except OSError:  # a broken pipe: the process is gone
            raise WorkerDied(f"the {self.name} worker ended (exit code {self._ended()})") from None
        while True:
            line = self.process.stdout.readline()
            if not line:
                raise WorkerDied(f"the {self.name} worker ended (exit code {self._ended()})")
            try:
                result = json.loads(line)
            except json.JSONDecodeError:
                result = None
            if isinstance(result, dict) and "case" in result:
                if result["case"] != request["case"]:
                    raise WorkerDied(f"the {self.name} worker answered case {result['case']}, "
                                     f"not {request['case']}")
                return result
            # A library's print, or half a record from a worker that is dying.
            self._log.write(f"[driver] not a record, on the {self.name} worker's output: {line.rstrip()[:500]}\n")
            self._log.flush()

    def _ended(self) -> int:
        try:
            return self.process.wait(timeout=30)
        except subprocess.TimeoutExpired:
            self.process.kill()
            return self.process.wait()

    def close(self, *, at_once: bool = False) -> None:
        """Let the worker finish and go, as it does when its input ends; or, `at_once`,
        end it in the middle of a case, which is then rerun."""
        if at_once:
            self.process.kill()
        elif self.process.poll() is None and self.process.stdin is not None:
            try:
                self.process.stdin.close()
            except OSError:
                pass
        self._ended()
        self._log.close()


@contextmanager
def driving(out: Path) -> Iterator[None]:
    """Hold the records folder while this driver writes to it: a second driver
    would append to the same files, and run beside it, which the latency gate
    would measure. The system lets go of the hold when the driver ends."""
    out.mkdir(parents=True, exist_ok=True)
    if fcntl is None:
        yield
        return
    handle = (out / "driver.lock").open("a")
    try:
        fcntl.flock(handle, fcntl.LOCK_EX | fcntl.LOCK_NB)
    except BlockingIOError:
        handle.close()
        raise SystemExit(f"error: another driver is writing to {out}") from None
    try:
        yield
    finally:
        handle.close()


def last_records(path: Path) -> dict[str, dict[str, Any]]:
    """An arm's last record per case: a rerun replaces what it reran, as the scorer reads them."""
    kept: dict[str, dict[str, Any]] = {}
    if path.exists():
        for line in path.read_text(encoding="utf-8").splitlines():
            if line.strip():
                row = json.loads(line)
                kept[row["case"]] = row
    return kept


def finished_on(kept: Mapping[str, Mapping[str, dict[str, Any]]], case: str) -> tuple[Any, ...] | None:
    """The model, digest and v2 code a case finished on: both arms have a record
    for it that the infrastructure did not break, on one model and one digest
    each could read. None if it is not finished."""
    rows = [kept[name].get(case) for name in ARMS]
    if any(row is None or row.get("error_kind") == INFRASTRUCTURE for row in rows):
        return None
    ran_on = {(row.get("model"), row.get("digest")) for row in rows}  # type: ignore[union-attr]
    if len(ran_on) != 1:
        return None
    model, digest = ran_on.pop()
    return None if digest is None else (model, digest, (rows[1].get("code") or {}).get("sha256"))  # type: ignore[union-attr]


def _moved(current: Callable[[], str | None], digest: str, model: str, when: str,
           say: Callable[[str], None]) -> int | None:
    """Why the driver stops, from the model's digest now; None to go on."""
    try:
        now = current()
    except OSError as error:
        say(f"STOPPED {when}: cannot read the model's digest: {error}. Run the same command to go on.")
        return STOPPED
    if now == digest:
        return None
    say(f"STOPPED {when}: {model}'s digest is now {str(now)[:12] if now else 'gone'}, not {digest[:12]}; the "
        f"model was pulled again or removed. The records so far ran on {digest[:12]}: run the new weights "
        "into another --out.")
    return DIGEST_CHANGED


def refuse_mixed(files: Mapping[str, Path], *, model: str, digest: str,
                 code: str) -> dict[str, dict[str, dict[str, Any]]]:
    """Each arm's last records, refusing a folder that holds cases finished on
    another model, digest or v2 code: one records folder holds one setup's runs."""
    kept = {name: last_records(files[name]) for name in ARMS}
    elsewhere = [case for case in sorted(set(kept["v1"]) | set(kept["v2"]))
                 if finished_on(kept, case) not in (None, (model, digest, code))]
    if elsewhere:
        raise SystemExit(
            f"error: {len(elsewhere)} finished case{'s' if len(elsewhere) != 1 else ''} ran on another model, "
            f"digest or version of v2 than this run ({model}, {digest[:12]}, v2 code {code[:12]}); one records "
            f"folder holds one setup's runs. Pass another --out, or move {files['v1'].parent} away to start over.")
    return kept


def drive_cases(set_name: str, arm: str, cases: Sequence[str], workers: Mapping[str, Any],
                files: Mapping[str, Path], *, model: str, digest: str, code: str,
                current: Callable[[], str | None], say: Callable[[str], None]) -> int:
    """Every case not yet finished, through both arms back to back, the first going
    to v1 first, the next to v2 first, and so on in the set's order; each record
    appended to its arm's file as it comes.

    An infrastructure failure, a worker that ends or Ctrl-C stops the driver, and
    the same call later reruns that case for both arms. The model's digest is read
    before and after each case: pulled before one, the driver stops there; pulled
    while one ran, it stops after it, marking that case as the infrastructure's
    failure, to be rerun. A case whose runs differ in digest or v2 code is rerun
    for both, and if they differ again the driver stops. Cases finished on another
    model, digest or v2 code are refused (refuse_mixed)."""
    kept = refuse_mixed(files, model=model, digest=digest, code=code)
    expected = (model, digest, code)
    for index, case in enumerate(cases):
        if finished_on(kept, case) == expected:
            continue
        order = ARMS if index % 2 == 0 else ARMS[::-1]
        where = f"case {index + 1} of {len(cases)}"
        if (stop := _moved(current, digest, model, f"before {where}", say)) is not None:
            return stop
        for rerun in range(DIGEST_RERUNS + 1):
            ran: dict[str, dict[str, Any]] = {}
            try:
                for position, name in enumerate(order):
                    result = workers[name].answer({"arm": arm, "set": set_name, "case": case, "order": position})
                    _append(files[name], result)
                    kept[name][case] = ran[name] = result
                    if result.get("error_kind") == INFRASTRUCTURE:
                        say(f"STOPPED at {where}: the {name} arm met {result.get('error')}. Run the same "
                            "command to go on; this case is rerun for both arms.")
                        return STOPPED
            except WorkerDied as died:
                say(f"STOPPED at {where}: {died}; see its log. Run the same command to go on; this case "
                    "is rerun for both arms.")
                return STOPPED
            except KeyboardInterrupt:
                say(f"stopped at {where}. Run the same command to go on; this case is rerun for both arms.")
                return INTERRUPTED
            if (stop := _moved(current, digest, model, f"while {where} ran", say)) is not None:
                for position, name in enumerate(order):  # its records cannot say which weights ran
                    kept[name][case] = broken = {
                        "set": set_name, "case": case, "arm": name, "order": position, "status": ERROR,
                        "error_kind": INFRASTRUCTURE, "model": model, "digest": None,
                        "error": "the driver: the model's digest changed or could not be read while this case ran"}
                    _append(files[name], broken)
                return stop
            unread = [name for name in order if not ran[name].get("digest")]
            if unread:
                say(f"STOPPED at {where}: the {unread[0]} worker could not read {model}'s digest. Run the "
                    "same command to go on: the workers start again, and this case is rerun for both arms.")
                return STOPPED
            if finished_on(kept, case) == expected:
                break
            if rerun == DIGEST_RERUNS:
                say(f"STOPPED at {where}: the arms' runs differ again in digest or v2 code "
                    f"({', '.join(str(ran[name].get('digest'))[:12] for name in ARMS)}; v2 code "
                    f"{str((ran['v2'].get('code') or {}).get('sha256'))[:12]}, not {code[:12]}).")
                return DIGEST_CHANGED
            say(f"{where}: the arms' runs differ in digest or v2 code; rerunning it for both")
        say(f"[{index + 1}/{len(cases)}] {order[0]} first: " + " | ".join(
            f"{name} {ran[name]['status']}, {ran[name].get('calls', 0)} calls, {ran[name].get('seconds', 0):.0f} s"
            for name in order))
    return 0


def _append(path: Path, row: dict[str, Any]) -> None:
    with path.open("a", encoding="utf-8") as sink:
        sink.write(json.dumps(row) + "\n")


def summary(files: Mapping[str, Path], cases: Sequence[str]) -> list[str]:
    """Each arm's statuses and median calls and seconds over the cases run so far."""
    lines, wanted = [], set(cases)
    for name in ARMS:
        rows = [row for case, row in last_records(files[name]).items() if case in wanted]
        if rows:
            statuses = ", ".join(f"{status} {count}" for status, count in Counter(r["status"] for r in rows).items())
            lines.append(f"{name}: {len(rows)} case{'s' * (len(rows) != 1)} ({statuses}); median "
                         f"{median(r.get('calls', 0) for r in rows):g} calls, "
                         f"{median(r.get('seconds', 0) for r in rows):.0f} s")
    return lines


# -- what the driver checks before the first case ------------------------------------------------


def environment(model: str, state: Path, *, environ: Mapping[str, str],
                dotenv: Mapping[str, str | None]) -> dict[str, str]:
    """The one environment both workers run in: this checkout's .env and its
    environment as its config reads them (the environment winning), `model` for
    every role and as OLLAMA_MODEL, and the store both read. The pinned checkout
    has no .env, so both get the same settings only by getting them here."""
    env = {key: value for key, value in dotenv.items() if value is not None}
    env.update(environ)
    for key in CLEARED:
        env.pop(key, None)
    env["OLLAMA_MODEL"] = model
    env.update({f"OLLAMA_MODEL_{role.upper()}": model for role in config.ROLES})
    env["VERBATIM_STATE_PATH"] = str(state)
    return env


def dotenv_of(checkout: Path) -> dict[str, str | None]:
    """The .env a process started in `checkout` loads: the nearest one up from it."""
    for folder in (checkout, *checkout.parents):
        if (folder / ".env").is_file():
            return dict(dotenv_values(folder / ".env"))
    return {}


# Run by each checkout's interpreter, from its folder, in the workers' environment:
# the settings its worker will run with.
SETTINGS = r"""
import json, sys
from pathlib import Path
import verbatim
from verbatim import config
plain = {}
for name, value in sorted(vars(config).items()):
    if not name.isupper():
        continue
    if isinstance(value, Path):
        value = str(value)
    try:
        json.dumps(value)
    except (TypeError, ValueError):
        continue
    plain[name] = value
print(json.dumps({
    "package": str(Path(verbatim.__file__).resolve()),
    "settings": plain,
    "models": {role: config.role_model(role, sys.argv[1]) for role in config.ROLES},
    "general": config.OLLAMA_MODEL,
}))
"""


def settings_of(python: Path, checkout: Path, env: Mapping[str, str], model: str) -> dict[str, Any]:
    """The settings a checkout's worker will run with, loaded as it will load them."""
    done = subprocess.run([str(python), "-c", SETTINGS, model], cwd=checkout, env=dict(env),
                          capture_output=True, text=True, timeout=300)
    if done.returncode != 0:
        raise SystemExit(f"error: could not read the settings in {checkout}:\n{done.stderr.strip()}")
    return json.loads(done.stdout.strip().splitlines()[-1])


def mismatches(first: Mapping[str, Any], second: Mapping[str, Any], model: str,
               first_checkout: Path, second_checkout: Path) -> list[str]:
    """Why the two workers would not run alike: one would run another checkout's
    code or could call another model, or a setting both read differs. Settings
    are named, never shown."""
    problems = []
    for name, loaded, checkout in ((ARMS[0], first, first_checkout), (ARMS[1], second, second_checkout)):
        if not Path(loaded["package"]).is_relative_to(checkout):
            problems.append(f"the {name} worker would run the verbatim at {loaded['package']}, not its own")
        other = sorted(role for role, chosen in loaded["models"].items() if chosen != model)
        if other:
            problems.append(f"the {name} worker could call another model than {model}: {', '.join(other)}")
        if loaded["general"] != model:
            problems.append(f"the {name} worker's OLLAMA_MODEL is not {model}")
    shared = sorted((set(first["settings"]) & set(second["settings"])) - {"ROLES", "ROLE_MODELS"})
    differ = [key for key in shared if first["settings"][key] != second["settings"][key]]
    if differ:
        problems.append("a setting both checkouts read differs: " + ", ".join(differ))
    return problems


def pinned_problems(checkout: Path, commit: str) -> list[str]:
    """Why `checkout` is not the pinned commit as committed; changes to files git
    does not track are not the pinned code's."""
    if not (checkout / ".git").exists():
        return [f"no checkout at {checkout}: make it with `git worktree add --detach {checkout} {commit}`"]

    def git(*arguments: str) -> str:
        return subprocess.run(["git", "-C", str(checkout), *arguments], capture_output=True, text=True,
                              check=True).stdout

    problems = []
    head = git("rev-parse", "HEAD").strip()
    if head != commit:
        problems.append(f"{checkout} is at {head[:12]}, not the pinned {commit[:12]}")
    changed = [line[3:] for line in git("status", "--porcelain", "--untracked-files=no").splitlines()]
    if changed:
        problems.append(f"{checkout} has changed files: {', '.join(changed)}")
    return problems


def shared_problems(v1_checkout: Path, root: Path = ROOT) -> list[str]:
    """Why the record format this checkout's worker writes is not the pinned one,
    which the v1 worker writes and the scorer reads."""
    if (root / SHARED).read_bytes() != (v1_checkout / SHARED).read_bytes():
        return [f"{SHARED} differs from the pinned one in {v1_checkout}: both workers write the record it defines"]
    return []


def unheld(rows: Iterable[dict[str, Any]], state: Path) -> list[str]:
    """The cases that would hide a paper the corpus does not hold: v2's scope
    refuses one, where v1's filter hides nothing."""
    problems = []
    with CorpusStore(state) as store:
        for row in rows:
            try:
                ScopedCorpus(store, row.get("hide", ()))
            except ValueError as error:
                problems.append(f"case {case_id(row)}: {error}")
    return problems


def refuse(problems: Sequence[str]) -> None:
    if problems:
        raise SystemExit("error: the arms would not run alike:\n  " + "\n  ".join(problems))


def pulled_digest(host: str, model: str) -> str:
    try:
        digest = current_digest(host, model)
    except OSError as error:
        raise SystemExit(f"error: cannot reach Ollama at {host}: {error}") from None
    if not digest:
        raise SystemExit(f"error: {model} is not pulled: run `ollama pull {model}`")
    return digest


def drive(args: argparse.Namespace) -> int:
    """One set through both arms, after checking they would run alike."""
    manifest_path = args.manifest.resolve()
    frozen = manifest_path == MANIFEST.resolve()
    if frozen:
        found = sha256_of(manifest_path.read_bytes())
        if found != MANIFEST_SHA256:
            raise SystemExit(f"error: {manifest_path} hashes to {found[:12]}, not the pinned "
                             f"{MANIFEST_SHA256[:12]}: a changed manifest is a different experiment")
    elif args.out is None:
        raise SystemExit("error: the sets of a manifest other than the frozen one run into a folder of their "
                         "own: pass --out")
    manifest = load_manifest(manifest_path)
    if args.set not in manifest:
        raise SystemExit(f"error: no set {args.set!r} in {manifest_path}")
    entry = manifest[args.set]
    rows = read_set(entry)[:args.limit]
    cases = [case_id(row) for row in rows]
    state = args.state.resolve()
    if not state.is_file():
        raise SystemExit(f"error: no corpus at {state}")
    refuse(unheld(rows, state))
    checkouts = {"v1": args.v1.resolve(), "v2": ROOT}
    python = {name: checkout / ".venv" / "bin" / "python" for name, checkout in checkouts.items()}
    for name, interpreter in python.items():
        if not interpreter.exists():
            raise SystemExit(f"error: no environment in {checkouts[name]}: run `uv sync` there")
    env = environment(args.llm, state, environ=os.environ, dotenv=dotenv_of(ROOT))
    refuse(pinned_problems(checkouts["v1"], PINNED))
    refuse(shared_problems(checkouts["v1"]))
    loaded = {name: settings_of(python[name], checkouts[name], env, args.llm) for name in ARMS}
    refuse(mismatches(loaded["v1"], loaded["v2"], args.llm, checkouts["v1"], checkouts["v2"]))
    host = loaded["v2"]["settings"]["OLLAMA_HOST"]
    digest = pulled_digest(host, args.llm)
    code = code_identity()
    out = (args.out or RESULTS).resolve()
    files = {name: out / f"{args.set}.{name}.jsonl" for name in ARMS}
    serving = ["serve", "--manifest", str(manifest_path), "--llm", args.llm]
    commands = {"v1": [str(python["v1"]), "evals/v1_arms.py", *serving],
                "v2": [str(python["v2"]), "evals/v2_arms.py", *serving,
                       "--checkpoints", str(out / "v2-checkpoints.db")]}

    def say(line: str) -> None:
        print(line, file=sys.stderr, flush=True)

    workers: dict[str, Any] = {}
    result = INTERRUPTED
    with driving(out):
        refuse_mixed(files, model=args.llm, digest=digest, code=code["sha256"])  # before a worker starts
        say(f"{args.set}: {len(cases)} case{'s' * (len(cases) != 1)} through both arms on {args.llm} "
            f"({digest[:12]}), v2 at {code['commit'][:12]}{'' if code['clean'] else ' with uncommitted changes'} "
            f"(code {code['sha256'][:12]}), corpus {state}; records in {out}"
            + ("" if frozen else f"; sets from {manifest_path}, not the frozen manifest"))
        try:
            for name in ARMS:
                workers[name] = Process(name, commands[name], checkouts[name], env, out / f"{args.set}.{name}.log")
            result = drive_cases(args.set, entry.arm, cases, workers, files, model=args.llm, digest=digest,
                                 code=code["sha256"], current=lambda: current_digest(host, args.llm), say=say)
        finally:
            for worker in workers.values():
                worker.close(at_once=result == INTERRUPTED)
    for line in summary(files, cases):
        say(line)
    return result


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=USAGE, formatter_class=argparse.RawDescriptionHelpFormatter)
    commands = parser.add_subparsers(dest="command", required=True)
    serving = commands.add_parser("serve", help="the v2 worker, for the driver")
    serving.add_argument("--manifest", type=Path, default=MANIFEST)
    serving.add_argument("--state", type=Path, default=config.STATE_PATH)
    serving.add_argument("--llm", help="Ollama model for every role (default: as the CLI picks)")
    serving.add_argument("--checkpoints", type=Path, required=True, help="where its runs are saved")
    driving_ = commands.add_parser("drive", help="run a set through both arms")
    driving_.add_argument("--set", required=True, help="the frozen set, by its name in the manifest")
    driving_.add_argument("--limit", type=int, help="only the set's first N cases")
    driving_.add_argument("--llm", default=EVAL_MODEL, help=f"the model every role runs on (default {EVAL_MODEL})")
    driving_.add_argument("--v1", type=Path, default=V1_CHECKOUT, help="the pinned v1 checkout")
    driving_.add_argument("--state", type=Path, default=config.STATE_PATH, help="the corpus both arms read")
    driving_.add_argument("--manifest", type=Path, default=MANIFEST)
    driving_.add_argument("--out", type=Path,
                          help=f"where records and logs go (default {RESULTS.relative_to(ROOT)}, for the "
                               "frozen manifest's sets)")
    args = parser.parse_args(argv)
    if args.command == "serve":
        with CorpusStore(args.state) as corpus, checkpoints(args.checkpoints) as saver:
            worker = Worker(corpus, saver, llm=args.llm, manifest=load_manifest(args.manifest), state=args.state)
            return serve(worker, sys.stdin, sys.stdout)
    try:
        return drive(args)
    except KeyboardInterrupt:
        print("stopped before the first case", file=sys.stderr)
        return INTERRUPTED


if __name__ == "__main__":
    raise SystemExit(main())
