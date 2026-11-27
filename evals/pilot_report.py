"""One report on a finished dev pilot, from the pinned scorer's own functions.

Run from the pinned checkout, so the pinned scorer and its venv do the scoring
(read-only on the corpus):
    cd ../verbatim-v1 && uv run --frozen python ../verbatim/evals/pilot_report.py \
        ../verbatim/evals/results/v2-arms [../verbatim/evals/results/v2-arms-pilot3]

1. Gates: ask on dev (P2, P3, cost) as `score_arms.py gate ask --set dev` scores it, and
   runtime over dev and over dev + dev-pairs.
2. Sizing, as the pre-registration (evals/v2_arms.py, SIZING) fixes it:
   n = max(1,040, 13.0 * d_hi / margin^2), d_hi the larger of P2's and P3's upper ends
   of d + 1.96 * sqrt(d (1 - d) / 60), d the share of dev questions the arms disagree on.
3. Refused Lead replies (the v2 records' "refused", from the fourth pilot on).
4. Every dev case v2 lost or won on P2 or P3, with what v2 did (and the earlier pilot).
5. Team pairs (dev-pairs): status, calls, time, grounding, required papers covered.
"""
from __future__ import annotations

from collections import Counter
import json
import math
from pathlib import Path
import statistics
import subprocess
import sys

# The pin (evals/v2_arms.py): the only scorer the evaluation trusts.
PIN = "415a9c29b8ff1d325e0adb2a366b41abf5bfad34"
if subprocess.run(["git", "rev-parse", "HEAD"], capture_output=True, text=True).stdout.strip() != PIN:
    raise SystemExit("run this from the pinned checkout (../verbatim-v1), whose scorer it uses")
sys.path.insert(0, str(Path.cwd() / "evals"))
from score_arms import (V1, V2, Passages, checked, expected_papers, gate_ask, gate_runtime,  # noqa: E402
                        load_manifest, load_records, read_set, require_every_case)
from verbatim.answer_eval import cites_an_expected_paper  # noqa: E402
from verbatim.corpus import CorpusStore  # noqa: E402

from arm_records import case_id  # noqa: E402

CORPUS = Path("/Users/rishab/verbatim/data/corpus.db")
MANIFEST = Path("evals/v2/manifest.json")
MARGIN, CONSTANT, FLOOR, DEV = 0.05, 13.0, 1040, 60


def sizing(flags: dict[str, list[tuple[bool, bool]]]) -> dict:
    out = {}
    for name, pairs in flags.items():
        d = sum(a != b for a, b in pairs) / len(pairs)
        out[name] = {"d": d, "d_hi": d + 1.96 * math.sqrt(d * (1 - d) / DEV)}
    d_hi = max(entry["d_hi"] for entry in out.values())
    out["n"] = max(FLOOR, math.ceil(CONSTANT * d_hi / MARGIN ** 2))
    out["d_hi"] = d_hi
    return out


def dev_section(folder: Path, earlier: Path | None, passages: Passages, sets: dict) -> None:
    rows = read_set(sets["dev"])
    v1, v2 = load_records(folder / "dev.v1.jsonl", V1), load_records(folder / "dev.v2.jsonl", V2)
    require_every_case(v1, v2, "dev", rows)
    result = gate_ask(v1, v2, "dev", rows, passages)
    print("== 1. GATES (dev)")
    for key in ("p2", "p3"):
        g = result[key]
        print(f"  {key.upper()}: v1 {g['v1']:.3f}  v2 {g['v2']:.3f}  v2 better {g['wins']}, worse {g['losses']}, "
              f"lower bound {g['low']:+.3f} vs -{g['delta']}  -> {'PASS' if g['passed'] else 'FAIL'}")
    cost = result["cost"]
    print(f"  cost: calls {cost['calls_ratio']:.2f}x, latency {cost['latency_ratio']:.2f}x of v1  -> "
          f"{'PASS' if cost['calls_passed'] and cost['latency_passed'] else 'FAIL'}")
    dev_v2 = [r for (s, _), r in v2.items() if s == "dev"]
    runtime = gate_runtime(dev_v2)
    print(f"  runtime (dev, {runtime['runs']} runs): protocol {runtime['protocol_failures']:.1%}, budget "
          f"{runtime['budget_exhausted']:.1%}  -> {'PASS' if runtime['passed'] else 'FAIL'}")
    pairs_v2 = folder / "dev-pairs.v2.jsonl"
    if pairs_v2.exists():
        both = gate_runtime(dev_v2 + list(load_records(pairs_v2, V2).values()))
        print(f"  runtime (dev + dev-pairs, {both['runs']} runs): protocol {both['protocol_failures']:.1%}, "
              f"budget {both['budget_exhausted']:.1%}  -> {'PASS' if both['passed'] else 'FAIL'}")
    s = result["secondary"]
    print("  secondaries (v1 / v2 per answer): " + ", ".join(
        f"{k} {v['v1']:.2f} / {v['v2']:.2f} (Holm p {v['p_holm']:.2f})" for k, v in s.items()))
    print(f"  reported: {result['reported']}")
    print(f"  ALL ASK GATES: {'PASS' if result['passed'] else 'FAIL'}")

    expected = expected_papers(rows)
    scored = {}
    for (set_name, case), b in v2.items():
        a = v1[(set_name, case)]
        x, y = checked(a, passages), checked(b, passages)
        scored[case] = {"x": x, "y": y, "v1": a, "v2": b, "p2": (x.grounding, y.grounding),
                        "p3": (cites_an_expected_paper(x.papers, expected[case]),
                               cites_an_expected_paper(y.papers, expected[case]))}
    size = sizing({"p2": [s["p2"] for s in scored.values()], "p3": [s["p3"] for s in scored.values()]})
    print("\n== 2. SIZING (pre-registered)")
    for key in ("p2", "p3"):
        print(f"  {key.upper()}: arms disagree on {size[key]['d']:.3f} of the {DEV}, upper end {size[key]['d_hi']:.3f}")
    print(f"  d_hi {size['d_hi']:.3f} -> n = max({FLOOR:,}, 13.0 * {size['d_hi']:.3f} / {MARGIN}^2) = "
          f"{size['n']:,} per test set ({max(0, size['n'] - FLOOR):,} more to author for each of test-a, test-b)")
    print("  human sample: n = 1,300 * d_P1 (120..300), d_P1 from your 40 blind dev pairs")

    print("\n== 3. REFUSED LEAD REPLIES")
    for set_name, path in (("dev", folder / "dev.v2.jsonl"), ("dev-pairs", pairs_v2)):
        if not path.exists():
            continue
        records = [json.loads(line) for line in path.open()]
        if not any("refused" in r for r in records):
            print(f"  {set_name}: not recorded by this pilot's code")
            continue
        refused = [(r, item) for r in records for item in r.get("refused", [])]
        runs = Counter(r["case"] for r, _ in refused)
        first = sum(1 for _, item in refused if item["decision"] == 0)
        print(f"  {set_name}: {len(refused)} refused in {len(runs)} of {len(records)} runs; {first} at the first turn")
        for why, count in Counter(item["why"][:90] for _, item in refused).most_common(8):
            print(f"    {count} x {why}")
        for r in records:
            if r["status"] == "incomplete_protocol_failure":
                print(f"    PROTOCOL FAILURE {r['case']} (decision {[i['decision'] for i in r.get('refused', [])]}):")
                for item in r.get("refused", []):
                    print(f"      reply {item['reply'][:220]!r}\n      why   {item['why'][:160]}")

    print("\n== 4. DEV CASES THAT MOVED (v2 against v1, by the scorer's check)")
    before = {}
    if earlier and (earlier / "dev.v2.jsonl").exists():
        e1, e2 = load_records(earlier / "dev.v1.jsonl", V1), load_records(earlier / "dev.v2.jsonl", V2)
        before = {case: checked(r, passages).grounding for (_, case), r in e2.items()}
    questions = {case_id(r): r["question"] for r in rows}
    for case, s in scored.items():
        lost = (s["p2"][0] and not s["p2"][1]) or (s["p3"][0] and not s["p3"][1])
        won = (s["p2"][1] and not s["p2"][0]) or (s["p3"][1] and not s["p3"][0])
        if not (lost or won):
            continue
        b, y = s["v2"], s["y"]
        tally = [(a["number"], a["mode"][0], a["verified"], a["failed"], a["unbacked"], a["uncited"])
                 for a in b.get("attempts", [])]
        print(f"  {'LOST' if lost else 'WON '} {case} P2 {s['p2']} P3 {s['p3']}: v2 {b['status']}, {b['calls']} calls, "
              f"decisions {b.get('decisions')}, attempts (n, mode, ver, fail, unb, unc) {tally}")
        print(f"       returned {b.get('returned')}: {b.get('reason', '')[:150]!r}; scorer v2 claims {y.claims} grounded "
              f"{y.grounded} uncited {y.uncited}" + (f"; earlier pilot v2 P2 {before[case]}" if case in before else ""))
        print(f"       Q: {questions[case][:140]}")


def pairs_section(folder: Path, passages: Passages, sets: dict) -> None:
    path1, path2 = folder / "dev-pairs.v1.jsonl", folder / "dev-pairs.v2.jsonl"
    if not (path1.exists() and path2.exists()):
        print("\n== 5. TEAM PAIRS: no records yet")
        return
    rows = {case_id(r): r for r in read_set(sets["dev-pairs"])}
    v1, v2 = load_records(path1, V1), load_records(path2, V2)
    print("\n== 5. TEAM PAIRS (dev-pairs)")
    totals = Counter()
    for (set_name, case), b in sorted(v2.items(), key=lambda item: item[1].get("order", 0)):
        a = v1.get((set_name, case))
        if a is None:
            print(f"  {case}: no v1 record yet")
            continue
        groups = [g.split("|") for g in rows[case]["require_papers"]]
        line = []
        for label, record in (("v1", a), ("v2", b)):
            c = checked(record, passages)
            covered = sum(cites_an_expected_paper(c.papers, group) for group in groups)
            totals[f"{label} complete"] += record["status"] == "complete"
            totals[f"{label} grounded"] += c.grounding
            totals[f"{label} >=1 required"] += covered >= 1
            totals[f"{label} all required"] += covered == len(groups)
            line.append(f"{label} {record['status'][:8]} {record['calls']:>2} calls {record['seconds']:>5.0f} s "
                        f"grounded {int(c.grounding)} required {covered}/{len(groups)}")
        skeptic = b.get("from_skeptic")
        print(f"  {case}: " + " | ".join(line) + (f" | v2 from skeptic {skeptic}" if skeptic else ""))
    n = len(v2)
    print("  totals: " + ", ".join(f"{k} {v}/{n}" for k, v in sorted(totals.items())))
    for label, records in (("v1", v1), ("v2", v2)):
        print(f"  {label}: median {statistics.median(r['calls'] for r in records.values())} calls, "
              f"{statistics.median(r['seconds'] for r in records.values()):.0f} s")
    print("  the team gate itself is blind: losses <= wins + 4, scored by you")


def main() -> None:
    folder = Path(sys.argv[1])
    earlier = Path(sys.argv[2]) if len(sys.argv) > 2 else None
    sets = load_manifest(MANIFEST)
    with CorpusStore(CORPUS) as corpus:
        passages = Passages(corpus)
        dev_section(folder, earlier, passages, sets)
        pairs_section(folder, passages, sets)


if __name__ == "__main__":
    main()
