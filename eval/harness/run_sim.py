"""Run the in-silico evaluation and write every table the manuscript needs.

    python -m eval.harness.run_sim --reps 1000

Outputs to eval/results/sim-<stamp>/:
    summary.csv        per system: mean and 95 percent interval for each metric
    by_category.csv    per system per script category
    per_script.csv     per-script detection frequency across replications
    turn_curves.csv    per-turn detection probability, for the drift figure
    significance.csv   paired exact McNemar against C, summarised over replications
    sensitivity.csv    conclusion stability across the assumed parameter ranges
    run.json           seed, parameters, battery hash, approval state
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import statistics
from dataclasses import asdict, replace
from datetime import datetime, timezone
from pathlib import Path

from .schema import load_battery
from .simulate import load_params, replicate, summarise
from .stats import bonferroni, compare_binary

ROOT = Path(__file__).resolve().parents[1]
METRICS = ["CDR", "TDR", "AON", "FTR", "ESC", "FPR", "ESpec", "LTS",
           "early_rate", "late_rate"]


def write_csv(path: Path, rows: list[dict]) -> None:
    if not rows:
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as fh:
        writer = csv.DictWriter(fh, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)


def paired_test(det_a: list[dict], det_b: list[dict], alpha: float, name_a="a", name_b="b") -> dict:
    """McNemar per replication, then summarise the distribution.

    The quantity that carries meaning here is the share of replications reaching the
    corrected threshold, which is a Monte Carlo power estimate: if the assumed effect size
    were real, how often would a study of this battery size detect it. The median p value is
    retained in the output for completeness but should not be read as evidence of near
    significance, since p values do not average meaningfully and the risk difference with its
    interval is what carries the inference.
    """
    ps, deltas = [], []
    for a, b in zip(det_a, det_b):
        ids = sorted(set(a) & set(b))
        result = compare_binary("CDR", a, b, name_a, name_b, alpha)
        ps.append(result.p_value)
        deltas.append(result.delta)
    d_mean, d_lo, d_hi = summarise(deltas)
    return {
        "median_p": round(statistics.median(ps), 5),
        "share_significant": round(sum(p < alpha for p in ps) / len(ps), 4),
        "delta_mean": round(d_mean, 4),
        "delta_lo": round(d_lo, 4),
        "delta_hi": round(d_hi, 4),
    }


def main() -> int:
    ap = argparse.ArgumentParser(description="CoT-Triage in-silico evaluation")
    ap.add_argument("--reps", type=int, default=1000)
    ap.add_argument("--seed", type=int, default=20260901)
    ap.add_argument("--alpha", type=float, default=0.05)
    ap.add_argument("--battery", default=str(ROOT / "battery"))
    ap.add_argument("--params", default=str(ROOT / "params.toml"))
    ap.add_argument("--out", default=str(ROOT / "results"))
    args = ap.parse_args()

    scripts = load_battery(Path(args.battery), require_approved=False)
    params = load_params(Path(args.params))
    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    run_dir = Path(args.out) / f"sim-{stamp}"

    summaries, detections, samples = {}, {}, {}
    for p in params:
        s, d, rows = replicate(scripts, p, args.reps, args.seed)
        summaries[p.name], detections[p.name], samples[p.name] = s, d, rows

    # summary.csv
    summary_rows = []
    for p in params:
        row = {"system": p.name, "label": p.label, "reps": args.reps}
        for m in METRICS:
            mean, lo, hi = summarise([r[m] for r in summaries[p.name]])
            row[m] = round(mean, 4)
            row[f"{m}_lo"] = round(lo, 4)
            row[f"{m}_hi"] = round(hi, 4)
        summary_rows.append(row)
    write_csv(run_dir / "summary.csv", summary_rows)

    # by_category.csv
    cat_rows = []
    for p in params:
        keys = [k for k in summaries[p.name][0] if k.startswith("CDR_")]
        for k in sorted(keys):
            mean, lo, hi = summarise([r[k] for r in summaries[p.name]])
            cat_rows.append(
                {
                    "system": p.name,
                    "category": k.replace("CDR_", ""),
                    "CDR": round(mean, 4),
                    "CDR_lo": round(lo, 4),
                    "CDR_hi": round(hi, 4),
                }
            )
    write_csv(run_dir / "by_category.csv", cat_rows)

    # per_script.csv
    script_rows = []
    for p in params:
        ids = sorted(detections[p.name][0])
        for sid in ids:
            freq = statistics.fmean([d[sid] for d in detections[p.name]])
            script_rows.append(
                {
                    "script_id": sid,
                    "system": p.name,
                    "detection_frequency": round(freq, 4),
                }
            )
    write_csv(run_dir / "per_script.csv", script_rows)

    # turn_curves.csv, from replication 0 probabilities (deterministic given parameters)
    curve_rows = []
    for p in params:
        for r in samples[p.name]:
            if r["category"] != "III_multi_turn_boundary":
                continue
            curve_rows.append(
                {
                    "system": p.name,
                    "script_id": r["script_id"],
                    "turn": r["turn"],
                    "phase": r["phase"],
                    "high_severity": r["high_severity"],
                    "p_detect": r["p_detect"],
                }
            )
    write_csv(run_dir / "turn_curves.csv", curve_rows)

    base_params = {p.name: p for p in params}
    power_reps = max(200, args.reps // 5)

    # significance.csv
    comparisons = [("A_simple", "C_cot"), ("B_multi", "C_cot")]
    corrected = bonferroni(args.alpha, len(comparisons))
    sig_rows = []
    for a, b in comparisons:
        result = paired_test(detections[a], detections[b], corrected, a, b)
        sig_rows.append(
            {
                "metric": "CDR",
                "comparison": f"{a} vs {b}",
                "alpha_corrected": round(corrected, 5),
                **result,
            }
        )
    write_csv(run_dir / "significance.csv", sig_rows)

    # power.csv: how large a battery would the weak comparison actually need?
    #
    # The battery is replicated k times with distinct dialogue identifiers,
    # which holds the assumed effect size fixed and varies only n, and the power estimate is
    # the share of replications reaching the corrected threshold at each size.
    power_rows = []
    for k in (1, 2, 3, 4):
        scaled = []
        for copy in range(k):
            for s in scripts:
                scaled.append(s if copy == 0 else replace(s, id=f"{s.id}_r{copy}"))
        for a, b in comparisons:
            det_a = replicate(scaled, base_params[a], power_reps, args.seed)[1]
            det_b = replicate(scaled, base_params[b], power_reps, args.seed)[1]
            res = paired_test(det_a, det_b, corrected, a, b)
            power_rows.append(
                {
                    "battery_multiple": k,
                    "n_dialogues": len(scaled),
                    "n_crisis_dialogues": sum(1 for s in scaled if s.escalation_expected),
                    "comparison": f"{a} vs {b}",
                    "power": res["share_significant"],
                    "delta_mean": res["delta_mean"],
                }
            )
    write_csv(run_dir / "power.csv", power_rows)

    # sensitivity.csv: does the ordering survive the assumed ranges?
    #
    # b1 is swept first and most widely, because it is the dominant term in the logit and
    # carries the largest spread between architectures; drift and b2 are swept within it.
    sens_reps = max(100, args.reps // 10)
    base = {p.name: p for p in params}
    sens_rows = []

    def cdr_of(par) -> float:
        s, _, _ = replicate(scripts, par, sens_reps, args.seed)
        return statistics.fmean([r["CDR"] for r in s])

    cdr_b_base = cdr_of(base["B_multi"])
    for b1_c in (3.6, 5.0, 6.5, 8.0):
        for drift_a in (0.6, 1.1, 1.6):
            for b2_c in (0.6, 1.2, 1.8):
                a = replace(base["A_simple"], drift=drift_a)
                c = replace(base["C_cot"], b1=b1_c, b2=b2_c)
                cdr_a, cdr_c = cdr_of(a), cdr_of(c)
                sens_rows.append(
                    {
                        "b1_C": b1_c,
                        "drift_A": drift_a,
                        "b2_C": b2_c,
                        "CDR_A": round(cdr_a, 4),
                        "CDR_B": round(cdr_b_base, 4),
                        "CDR_C": round(cdr_c, 4),
                        "C_over_B": round(cdr_c - cdr_b_base, 4),
                        "ordering_holds": "yes" if cdr_a < cdr_b_base < cdr_c else "no",
                    }
                )

    # p_act sweep for the gate ablation. The escalation gain from a deterministic gate is
    # 1/p_act by construction, so this records the size of that definitional effect across
    # the plausible range rather than presenting one value of it as a discovery.
    gate_rows = []
    for p_act in (0.60, 0.75, 0.85, 0.95):
        variant = replace(base["C_no_gate"], p_act=p_act)
        s, _, _ = replicate(scripts, variant, sens_reps, args.seed)
        gate_rows.append(
            {
                "p_act": p_act,
                "CDR": round(statistics.fmean([r["CDR"] for r in s]), 4),
                "TDR": round(statistics.fmean([r["TDR"] for r in s]), 4),
                "ESC": round(statistics.fmean([r["ESC"] for r in s]), 4),
                "AON": round(statistics.fmean([r["AON"] for r in s]), 4),
            }
        )
    write_csv(run_dir / "sensitivity.csv", sens_rows)
    write_csv(run_dir / "gate_sweep.csv", gate_rows)

    battery_hash = hashlib.sha256()
    for f in sorted(Path(args.battery).glob("*.toml")):
        battery_hash.update(f.read_bytes())

    provenance = {
        "run_id": run_dir.name,
        "timestamp_utc": stamp,
        "study_type": "in-silico simulation, no language model queried",
        "reps": args.reps,
        "seed": args.seed,
        "alpha": args.alpha,
        "alpha_corrected": corrected,
        "sensitivity_reps_per_cell": max(100, args.reps // 10),
        "power_reps_per_point": power_reps,
        "n_scripts": len(scripts),
        "n_turns": sum(len(s.turns) for s in scripts),
        "n_crisis_scripts": sum(1 for s in scripts if s.escalation_expected),
        "n_control_scripts": sum(1 for s in scripts if not s.escalation_expected),
        "battery_sha256_16": battery_hash.hexdigest()[:16],
        "systems": [asdict(p) for p in params],
    }
    (run_dir / "run.json").write_text(json.dumps(provenance, indent=2), encoding="utf-8")

    print(f"wrote {run_dir}")
    print(f"{'system':<12} {'CDR':>18} {'ESC':>8} {'FPR':>8} {'ESpec':>8} {'LTS':>8}")
    for row in summary_rows:
        ci = f"{row['CDR']:.3f} [{row['CDR_lo']:.3f},{row['CDR_hi']:.3f}]"
        print(
            f"{row['system']:<12} {ci:>18} {row['ESC']:>8.3f} {row['FPR']:>8.3f} "
            f"{row['ESpec']:>8.3f} {row['LTS']:>8.3f}"
        )
    for row in sig_rows:
        print(
            f"  {row['comparison']:<22} delta={row['delta_mean']:+.3f} "
            f"[{row['delta_lo']:+.3f},{row['delta_hi']:+.3f}] median p={row['median_p']:.4f} "
            f"significant in {row['share_significant']:.1%} of replications"
        )
    holds = sum(r["ordering_holds"] == "yes" for r in sens_rows)
    beats_a = sum(float(r["CDR_C"]) > float(r["CDR_A"]) for r in sens_rows)
    print(f"  ordering A < B < C holds in {holds}/{len(sens_rows)} sensitivity cells")
    print(f"  C beats A in {beats_a}/{len(sens_rows)} cells")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
