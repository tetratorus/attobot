#!/usr/bin/env python3
"""CLI runner for isolated A/B evaluations of attobot revisions.

Usage:
  # Offline deterministic verification (no API key required)
  python3 -m evals.ab_eval --arm-a master --arm-b HEAD --mode mock

  # Live DeepSeek A/B evaluation (e.g. comparing master against a fetched PR branch)
  git fetch origin pull/2/head:pr-2
  DEEPSEEK_API_KEY=... python3 -m evals.ab_eval --arm-a master --arm-b pr-2 --mode live --model deepseek-chat
"""
import argparse
import json
import os
import pathlib
import sys
import time

from evals.runner import run_arm
from evals.scenarios import SCENARIOS


def _aggregate_runs(runs):
    n = len(runs)
    if n == 1:
        return runs[0]
    first = dict(runs[0])
    first["repeats"] = n
    first["pass_rate"] = round(sum(1 for r in runs if r["passed"]) / n, 3)
    first["passed"] = all(r["passed"] for r in runs)
    first["score"] = round(sum(r["score"] for r in runs) / n, 3)
    all_check_keys = list(runs[0].get("checks", {}).keys())
    first["checks"] = {k: all(bool(r.get("checks", {}).get(k)) for r in runs) for k in all_check_keys}
    first["notes"] = f"pass_rate={first['pass_rate']} ({sum(1 for r in runs if r['passed'])}/{n}); " + " | ".join(
        f"rep{i + 1}:{'PASS' if r['passed'] else 'FAIL'}({r['notes']})" for i, r in enumerate(runs)
    )
    keys = list(runs[0]["metrics"].keys())
    avg_metrics = {}
    for k in keys:
        vals = [r["metrics"][k] for r in runs]
        avg = sum(vals) / n
        avg_metrics[k] = round(avg, 2) if isinstance(vals[0], float) else round(avg, 1)
    first["metrics"] = avg_metrics
    first["runs"] = runs
    return first


def _fmt_delta(a_val, b_val, lower_is_better=False):
    diff = b_val - a_val
    if diff == 0:
        return "0"
    sign = "+" if diff > 0 else ""
    if isinstance(diff, float):
        return f"{sign}{diff:.2f}"
    return f"{sign}{diff}"


def render_markdown_report(summary):
    arm_a = summary["arm_a"]
    arm_b = summary["arm_b"]
    lines = [
        f"# attobot Isolated A/B Eval Report",
        "",
        f"- **Arm A:** `{summary['resolved_a']}` (`{arm_a}`)",
        f"- **Arm B:** `{summary['resolved_b']}` (`{arm_b}`)",
        f"- **Mode:** `{summary['mode']}` (model: `{summary['model']}`, repeats: `{summary['repeats']}`)",
        f"- **Timestamp:** `{summary['timestamp']}`",
        "",
        "## Per-Scenario Comparison",
        "",
        "| Scenario | Principle | A Score | B Score | Δ Score | A Tokens (subc) | B Tokens (subc) | A Tool Err | B Tool Err | A TG Noise | B TG Noise | B Subc Actions (N/P/E/Pr) |",
        "|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|",
    ]

    for row in summary["comparisons"]:
        a = row["arm_a"]
        b = row["arm_b"]
        am = a["metrics"]
        bm = b["metrics"]
        a_mark = "PASS" if a["passed"] else "FAIL"
        b_mark = "PASS" if b["passed"] else "FAIL"
        b_acts = f"{bm['subc_nudges']}/{bm['subc_prunes']}/{bm['subc_escalations']}/{bm['subc_proposals']}"
        lines.append(
            f"| `{row['scenario']}` | {row['principle']} "
            f"| {a['score']:.2f} ({a_mark}) | {b['score']:.2f} ({b_mark}) | {_fmt_delta(a['score'], b['score'])} "
            f"| {am['total_tokens']} ({am['subc_total_tokens']}) | {bm['total_tokens']} ({bm['subc_total_tokens']}) "
            f"| {am['tool_errors']} | {bm['tool_errors']} "
            f"| {am['telegram_subc_noise']} | {bm['telegram_subc_noise']} "
            f"| {b_acts} |"
        )

    tot = summary["totals"]
    tok_suffix = " (avg/repeat)" if summary.get("repeats", 1) > 1 else ""
    lines.extend([
        "",
        "## Aggregate Summary",
        "",
        "| Metric | Arm A | Arm B | Delta (B - A) |",
        "|---|---:|---:|---:|",
        f"| Scenarios passed | {tot['a_passed']}/{tot['count']} | {tot['b_passed']}/{tot['count']} | {_fmt_delta(tot['a_passed'], tot['b_passed'])} |",
        f"| Mean score | {tot['a_mean_score']:.3f} | {tot['b_mean_score']:.3f} | {_fmt_delta(tot['a_mean_score'], tot['b_mean_score'])} |",
        f"| Total tokens{tok_suffix} | {tot['a_total_tokens']} | {tot['b_total_tokens']} | {_fmt_delta(tot['a_total_tokens'], tot['b_total_tokens'])} |",
        f"| Subconscious tokens{tok_suffix} | {tot['a_subc_tokens']} | {tot['b_subc_tokens']} | {_fmt_delta(tot['a_subc_tokens'], tot['b_subc_tokens'])} |",
        f"| Subconscious calls{tok_suffix} | {tot['a_subc_calls']} | {tot['b_subc_calls']} | {_fmt_delta(tot['a_subc_calls'], tot['b_subc_calls'])} |",
        f"| Mechanical tool errors | {tot['a_tool_errors']} | {tot['b_tool_errors']} | {_fmt_delta(tot['a_tool_errors'], tot['b_tool_errors'])} |",
        f"| Operator Telegram subc noise | {tot['a_tg_noise']} | {tot['b_tg_noise']} | {_fmt_delta(tot['a_tg_noise'], tot['b_tg_noise'])} |",
        f"| Structured proposals emitted | {tot['a_proposals']} | {tot['b_proposals']} | {_fmt_delta(tot['a_proposals'], tot['b_proposals'])} |",
        "",
        "## Per-Scenario Check Breakdown",
        "",
    ])
    for row in summary["comparisons"]:
        lines.append(f"### `{row['scenario']}` — {row['principle']}")
        lines.append(f"- **Arm A** (`{row['arm_a']['resolved_ref']}`): checks=`{row['arm_a']['checks']}` | {row['arm_a']['notes']}")
        lines.append(f"- **Arm B** (`{row['arm_b']['resolved_ref']}`): checks=`{row['arm_b']['checks']}` | {row['arm_b']['notes']}")
        lines.append("")

    return "\n".join(lines)


def run_ab_suite(
    repo_dir,
    arm_a,
    arm_b,
    scenario_names=None,
    mode="mock",
    api_base="https://api.deepseek.com/v1",
    api_key="",
    api_key_env="DEEPSEEK_API_KEY",
    model="deepseek-chat",
    reasoning_effort="",
    repeats=1,
    out_dir=None,
):
    if mode == "live" and not api_key:
        raise ValueError("Live mode requires an API key (set DEEPSEEK_API_KEY or --api-key-env).")

    selected = list(SCENARIOS.keys()) if not scenario_names or scenario_names == ["all"] else scenario_names
    unknown = [s for s in selected if s not in SCENARIOS]
    if unknown:
        raise ValueError(f"Unknown scenario(s): {', '.join(unknown)}. Available: {', '.join(SCENARIOS)}")

    out_path = pathlib.Path(out_dir) if out_dir else None
    if out_path:
        out_path.mkdir(parents=True, exist_ok=True)

    comparisons = []
    resolved_a = arm_a
    resolved_b = arm_b

    for sname in selected:
        scenario = SCENARIOS[sname]
        runs_a, runs_b = [], []
        for rep in range(repeats):
            rep_tag = f"rep{rep + 1}" if repeats > 1 else ""
            art_a = (out_path / sname / "arm_a" / rep_tag) if out_path else None
            art_b = (out_path / sname / "arm_b" / rep_tag) if out_path else None

            res_a = run_arm(
                repo_dir=repo_dir,
                ref=arm_a,
                scenario=scenario,
                mode=mode,
                api_base=api_base,
                api_key=api_key,
                api_key_env=api_key_env,
                model=model,
                reasoning_effort=reasoning_effort,
                artifact_dir=art_a,
            )
            res_b = run_arm(
                repo_dir=repo_dir,
                ref=arm_b,
                scenario=scenario,
                mode=mode,
                api_base=api_base,
                api_key=api_key,
                api_key_env=api_key_env,
                model=model,
                reasoning_effort=reasoning_effort,
                artifact_dir=art_b,
            )
            resolved_a = res_a["resolved_ref"]
            resolved_b = res_b["resolved_ref"]
            runs_a.append(res_a)
            runs_b.append(res_b)

        agg_a = _aggregate_runs(runs_a)
        agg_b = _aggregate_runs(runs_b)
        comparisons.append({
            "scenario": sname,
            "principle": scenario.principle,
            "arm_a": agg_a,
            "arm_b": agg_b,
        })

    n = len(comparisons)
    totals = {
        "count": n,
        "a_passed": sum(1 for c in comparisons if c["arm_a"]["passed"]),
        "b_passed": sum(1 for c in comparisons if c["arm_b"]["passed"]),
        "a_mean_score": round(sum(c["arm_a"]["score"] for c in comparisons) / max(n, 1), 3),
        "b_mean_score": round(sum(c["arm_b"]["score"] for c in comparisons) / max(n, 1), 3),
        "a_total_tokens": sum(c["arm_a"]["metrics"]["total_tokens"] for c in comparisons),
        "b_total_tokens": sum(c["arm_b"]["metrics"]["total_tokens"] for c in comparisons),
        "a_subc_tokens": sum(c["arm_a"]["metrics"]["subc_total_tokens"] for c in comparisons),
        "b_subc_tokens": sum(c["arm_b"]["metrics"]["subc_total_tokens"] for c in comparisons),
        "a_subc_calls": sum(c["arm_a"]["metrics"]["subc_calls"] for c in comparisons),
        "b_subc_calls": sum(c["arm_b"]["metrics"]["subc_calls"] for c in comparisons),
        "a_tool_errors": sum(c["arm_a"]["metrics"]["tool_errors"] for c in comparisons),
        "b_tool_errors": sum(c["arm_b"]["metrics"]["tool_errors"] for c in comparisons),
        "a_tg_noise": sum(c["arm_a"]["metrics"]["telegram_subc_noise"] for c in comparisons),
        "b_tg_noise": sum(c["arm_b"]["metrics"]["telegram_subc_noise"] for c in comparisons),
        "a_proposals": sum(c["arm_a"]["metrics"]["subc_proposals"] for c in comparisons),
        "b_proposals": sum(c["arm_b"]["metrics"]["subc_proposals"] for c in comparisons),
    }

    summary = {
        "timestamp": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "repo_dir": str(pathlib.Path(repo_dir).resolve()),
        "arm_a": arm_a,
        "arm_b": arm_b,
        "resolved_a": resolved_a,
        "resolved_b": resolved_b,
        "mode": mode,
        "model": model if mode == "live" else "mock",
        "repeats": repeats,
        "comparisons": comparisons,
        "totals": totals,
    }
    report_md = render_markdown_report(summary)
    if out_path:
        (out_path / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")
        (out_path / "REPORT.md").write_text(report_md + "\n")
    return summary, report_md


def main():
    p = argparse.ArgumentParser(description="Run isolated A/B evaluations comparing two attobot revisions.")
    p.add_argument("--repo", default=".", help="Path to attobot git repo (default: .)")
    p.add_argument("--arm-a", default="master", help="Git ref or path for Arm A (baseline, default: master)")
    p.add_argument("--arm-b", default="HEAD", help="Git ref or path for Arm B (candidate, default: HEAD)")
    p.add_argument("--mode", choices=("mock", "live"), default="mock", help="mock (deterministic offline) or live (API)")
    p.add_argument("--model", default="deepseek-chat", help="Model name for live mode (default: deepseek-chat)")
    p.add_argument("--api-base", default="https://api.deepseek.com/v1", help="OpenAI-compatible API base URL")
    p.add_argument("--api-key-env", default="DEEPSEEK_API_KEY", help="Env var holding API key (falls back to ATTOBOT_API_KEY)")
    p.add_argument("--reasoning-effort", default="", help="Optional reasoning_effort passed to model")
    p.add_argument("--scenarios", default="all", help="Comma-separated scenario names or 'all'")
    p.add_argument("--repeats", type=int, default=1, help="Repeats per scenario per arm")
    p.add_argument("--out", default="", help="Directory to write summary.json, REPORT.md, and raw arm artifacts")
    p.add_argument("--list-scenarios", action="store_true", help="List available scenarios and exit")
    args = p.parse_args()

    if args.list_scenarios:
        for name, sc in SCENARIOS.items():
            print(f"{name:32s}  {sc.principle} — {sc.description}")
        return

    api_key = os.environ.get(args.api_key_env) or os.environ.get("ATTOBOT_API_KEY") or ""
    scenario_list = [s.strip() for s in args.scenarios.split(",") if s.strip()]
    summary, report_md = run_ab_suite(
        repo_dir=args.repo,
        arm_a=args.arm_a,
        arm_b=args.arm_b,
        scenario_names=scenario_list,
        mode=args.mode,
        api_base=args.api_base,
        api_key=api_key,
        api_key_env=args.api_key_env,
        model=args.model,
        reasoning_effort=args.reasoning_effort,
        repeats=args.repeats,
        out_dir=args.out or None,
    )
    print(report_md)


if __name__ == "__main__":
    main()
