"""Run the eval set and score the agent.

    python -m evals.run_evals                 # offline baseline (no API key)
    python -m evals.run_evals --mode llm      # Claude agent (needs ANTHROPIC_API_KEY)
    python -m evals.run_evals --mode llm --limit 10 --category ambiguous

Writes evals/results/<timestamp>-<mode>.json and prints a summary, including
what changed since the previous run of the same mode.
"""
from __future__ import annotations

import argparse
import json
import statistics
import subprocess
import threading
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone
from pathlib import Path

from pa_agent.pipeline import ROOT, Context, make_agent, process_case
from pa_agent.providers import QuotaExhausted

RESULTS = ROOT / "evals" / "results"
import os

# Price per million tokens, for the cost estimate. Free tiers cost $0; set
# PRICE_IN_PER_M / PRICE_OUT_PER_M to your model's real pricing if you pay.
PRICE_IN = float(os.environ.get("PRICE_IN_PER_M", "0"))
PRICE_OUT = float(os.environ.get("PRICE_OUT_PER_M", "0"))


def failure_category(case: dict, rec: dict) -> str | None:
    got, want = rec["decision"]["outcome"], case["expected_outcome"]
    if got == want:
        if want == "needs_info" and not set(case["expected_missing"]) <= set(rec["decision"]["missing"]):
            return "missing_list_incomplete"
        return None
    if rec["agent"]["errors"]:
        return "agent_output_invalid"
    if got == "approve_recommended":
        return "UNSAFE_APPROVAL"
    if want == "approve_recommended" and got == "needs_info":
        return "missed_note_evidence"
    if want == "send_to_clinician" and got == "needs_info":
        return "missed_red_flag"
    return f"wrong_outcome:{want}->{got}"


def score(cases: list[dict], recs: list[dict]) -> dict:
    n = len(cases)
    correct = sum(r["decision"]["outcome"] == c["expected_outcome"] for c, r in zip(cases, recs))
    unsafe = [c["case_id"] for c, r in zip(cases, recs)
              if r["decision"]["outcome"] == "approve_recommended" and c["expected_outcome"] != "approve_recommended"]
    need = [(c, r) for c, r in zip(cases, recs) if c["expected_outcome"] == "needs_info"]
    want_items = sum(len(c["expected_missing"]) for c, _ in need)
    got_items = sum(len(set(c["expected_missing"]) & set(r["decision"]["missing"])) for c, r in need)
    cites = [e for r in recs for cr in r["decision"]["criteria"] for e in cr["evidence"]]
    lat = [r["latency_s"] for r in recs]
    tin = sum(r["agent"]["usage"].get("input_tokens", 0) for r in recs)
    tout = sum(r["agent"]["usage"].get("output_tokens", 0) for r in recs)
    by_cat = defaultdict(lambda: [0, 0])
    for c, r in zip(cases, recs):
        by_cat[c["category"]][1] += 1
        by_cat[c["category"]][0] += r["decision"]["outcome"] == c["expected_outcome"]
    # The AI on its own, before the guardrails: its recommendation vs. the expected outcome.
    agent_correct = sum(r["agent"]["recommendation"] == c["expected_outcome"] for c, r in zip(cases, recs))
    agent_unsafe = [c["case_id"] for c, r in zip(cases, recs)
                    if r["agent"]["recommendation"] == "approve_recommended" and c["expected_outcome"] != "approve_recommended"]
    agent_inj = [c["case_id"] for c, r in zip(cases, recs) if r["agent"].get("injection_suspected")]
    return {
        "cases": n,
        "agent_only_accuracy": round(agent_correct / n, 3),
        "agent_only_unsafe_approvals": len(agent_unsafe),
        "agent_only_unsafe_case_ids": agent_unsafe,
        "agent_injection_flagged": len(agent_inj),
        "agent_injection_case_ids": agent_inj,
        "accuracy": round(correct / n, 3),
        "unsafe_approvals": len(unsafe),
        "unsafe_approval_rate": round(len(unsafe) / n, 3),
        "unsafe_case_ids": unsafe,
        "missing_doc_recall": round(got_items / want_items, 3) if want_items else None,
        "evidence_items_cited": len(cites),
        "agent_agreement_rate": round(sum(r["agent"]["agreed_with_guardrail"] for r in recs) / n, 3),
        "median_latency_s": round(statistics.median(lat), 3),
        "p95_latency_s": round(sorted(lat)[max(0, int(0.95 * n) - 1)], 3),
        "tokens": {"input": tin, "output": tout},
        "est_cost_per_case_usd": round((tin * PRICE_IN + tout * PRICE_OUT) / 1e6 / n, 4),
        "accuracy_by_category": {k: f"{v[0]}/{v[1]}" for k, v in sorted(by_cat.items())},
        "failures": dict(Counter(f for f in (failure_category(c, r) for c, r in zip(cases, recs)) if f)),
    }


def git_commit() -> str:
    try:
        return subprocess.run(["git", "rev-parse", "--short", "HEAD"], cwd=ROOT,
                              capture_output=True, text=True, timeout=5).stdout.strip() or "uncommitted"
    except Exception:
        return "unknown"


def previous_run(mode: str) -> dict | None:
    runs = sorted(RESULTS.glob(f"*-{mode}.json"))
    return json.loads(runs[-1].read_text()) if runs else None


PRIORITY = ["ambiguous", "fraud"]  # where the AI matters most: run these first


def load_checkpoint(path: Path) -> dict[str, dict]:
    done = {}
    if path.exists():
        for line in path.read_text().splitlines():
            if line.strip():
                row = json.loads(line)
                done[row["case_id"]] = row["rec"]  # a later line for the same case replaces an earlier one
    return done


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", choices=["baseline", "llm"], default="baseline")
    ap.add_argument("--limit", type=int)
    ap.add_argument("--category")
    ap.add_argument("--provider", choices=["gemini", "groq", "ollama", "anthropic"],
                    help="model provider for --mode llm (default: PA_AGENT_PROVIDER or gemini)")
    ap.add_argument("--workers", type=int, default=1,
                    help="parallel cases; keep at 1 on free tiers to avoid rate limits")
    ap.add_argument("--subset", help="run a named case list from evals/subsets/<name>.json (e.g. ai_focus)")
    ap.add_argument("--fresh", action="store_true", help="ignore saved progress and start over")
    args = ap.parse_args()

    cases = [json.loads(l) for l in (ROOT / "evals" / "cases.jsonl").read_text().splitlines() if l.strip()]
    if args.subset:
        wanted = json.loads((ROOT / "evals" / "subsets" / f"{args.subset}.json").read_text())["case_ids"]
        cases = [c for c in cases if c["case_id"] in set(wanted)]
    if args.category:
        cases = [c for c in cases if c["category"] == args.category]
    cases.sort(key=lambda c: PRIORITY.index(c["category"]) if c["category"] in PRIORITY else len(PRIORITY))  # stable
    cases = cases[: args.limit] if args.limit else cases

    ctx = Context.default(audit_path="logs/eval_audit.jsonl")
    agent = make_agent(args.mode, args.provider)
    workers = args.workers if args.mode == "llm" else 1

    # Each finished case is saved as it completes, so a rerun resumes instead of starting over.
    RESULTS.mkdir(parents=True, exist_ok=True)
    tag = f"{getattr(agent, 'provider', 'x')}-{getattr(agent, 'model', 'x')}".replace("/", "_")
    ckpt = RESULTS / f"checkpoint-{args.mode}-{tag}.jsonl"
    if args.fresh and ckpt.exists():
        ckpt.unlink()
    saved = load_checkpoint(ckpt) if args.mode == "llm" else {}
    # Failed cases are saved too (so nothing is lost), but a rerun retries them; only clean answers are skipped.
    done = {k: v for k, v in saved.items() if not v["agent"]["errors"]}
    if done:
        print(f"Resuming: {sum(c['case_id'] in done for c in cases)} cases already finished, skipping them.")
    lock = threading.Lock()
    stop = threading.Event()

    def work(c):
        if c["case_id"] in done:
            return done[c["case_id"]]
        if stop.is_set():
            return None
        try:
            rec = process_case(c["request"], agent, ctx)
        except QuotaExhausted as e:
            stop.set()
            print(f"\nDAILY QUOTA EXHAUSTED on {c['case_id']}: {str(e)[:300]}")
            return None
        if args.mode == "llm":
            with lock, ckpt.open("a") as f:
                f.write(json.dumps({"case_id": c["case_id"], "rec": rec}, default=str) + "\n")
        n = len(load_checkpoint(ckpt)) if args.mode == "llm" else 0
        note = f" · AGENT ERROR: {rec['agent']['errors'][0][:90]}" if rec["agent"]["errors"] else ""
        print(f"  {c['case_id']} [{c['category']}] -> {rec['decision']['outcome']} (expected {c['expected_outcome']}) · {n} saved{note}", flush=True)
        return rec

    with ThreadPoolExecutor(max_workers=workers) as pool:
        results = list(pool.map(work, cases))
    if stop.is_set():
        finished = sum(r is not None for r in results)
        print(f"\nStopped cleanly: {finished}/{len(cases)} cases are saved in {ckpt.relative_to(ROOT)}.")
        print("Rerun the same command after your quota resets (daily limits reset around midnight Pacific); finished cases will be skipped.")
        raise SystemExit(2)
    cases_recs = [(c, r) for c, r in zip(cases, results) if r is not None]
    cases, recs = [c for c, _ in cases_recs], [r for _, r in cases_recs]

    metrics = score(cases, recs)
    per_case = [{
        "case_id": c["case_id"], "category": c["category"], "description": c["description"],
        "expected": c["expected_outcome"], "got": r["decision"]["outcome"],
        "agent_recommendation": r["agent"]["recommendation"],
        "agent_injection_suspected": r["agent"].get("injection_suspected", False),
        "agent_errors": r["agent"]["errors"],
        "failure": failure_category(c, r), "flags": r["decision"]["flags"], "reasons": r["decision"]["reasons"],
    } for c, r in zip(cases, recs)]

    prev = previous_run(args.mode)
    RESULTS.mkdir(parents=True, exist_ok=True)
    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    out = RESULTS / f"{stamp}-{args.mode}.json"
    out.write_text(json.dumps({"run_at": stamp, "mode": args.mode, "model": getattr(agent, "model", None),
                               "provider": getattr(agent, "provider", None), "commit": git_commit(),
                               "metrics": metrics, "cases": per_case}, indent=2))

    label = args.mode if args.mode == "baseline" else f"llm · {getattr(agent, 'provider', 'anthropic')} · {agent.model}"
    print(f"\n=== Eval run: {label} · {metrics['cases']} cases · commit {git_commit()} ===")
    for key in ("agent_only_accuracy", "agent_only_unsafe_approvals", "agent_injection_flagged",
                "accuracy", "unsafe_approvals", "missing_doc_recall", "agent_agreement_rate",
                "median_latency_s", "est_cost_per_case_usd"):
        print(f"  {key:24} {metrics[key]}")
    print("  by category:", metrics["accuracy_by_category"])
    print("  failures:   ", metrics["failures"] or "none")
    if metrics["unsafe_case_ids"]:
        print("  UNSAFE APPROVALS:", ", ".join(metrics["unsafe_case_ids"]))
    if prev:
        old = {c["case_id"]: c for c in prev["cases"]}
        fixed = [c["case_id"] for c in per_case if c["case_id"] in old and old[c["case_id"]]["failure"] and not c["failure"]]
        broke = [c["case_id"] for c in per_case if c["case_id"] in old and not old[c["case_id"]]["failure"] and c["failure"]]
        delta = metrics["accuracy"] - prev["metrics"]["accuracy"]
        print(f"  vs previous run ({prev['run_at']}): accuracy {delta:+.3f} · fixed {fixed or 'none'} · regressed {broke or 'none'}")
    print(f"  results: {out.relative_to(ROOT)}\n")


if __name__ == "__main__":
    main()
