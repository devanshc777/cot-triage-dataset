"""Generate every figure in the manuscript from the run outputs.

    python -m eval.harness.figures --run eval/results/sim-<stamp>

Diagrams are rendered with Graphviz, plots with matplotlib. Nothing is drawn by hand, so a
new run regenerates the whole figure set and no figure can drift out of step with the data.
"""

from __future__ import annotations

import argparse
import csv
import subprocess
from collections import defaultdict
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]

SYSTEM_LABEL = {
    "A_simple": "A. Single-pass",
    "B_multi": "B. Multi-agent",
    "C_cot": "C. CoT triage",
    "C_no_cra": "C, no reasoning step",
    "C_no_gate": "C, no gate",
    "C_no_trace": "C, no trace",
}
GREY = "#4d4d4d"
COLOURS = {"A_simple": "#b0b0b0", "B_multi": "#7a7a7a", "C_cot": "#1f4e79"}
ABL_COLOUR = "#9c6b1f"

plt.rcParams.update(
    {
        "font.family": "DejaVu Sans",
        "font.size": 9,
        "axes.edgecolor": GREY,
        "axes.labelcolor": "black",
        "axes.spines.top": False,
        "axes.spines.right": False,
        "figure.dpi": 200,
    }
)


def read(path: Path) -> list[dict]:
    with path.open(encoding="utf-8") as fh:
        return list(csv.DictReader(fh))


def dot(source: str, out: Path) -> None:
    src = out.with_suffix(".dot")
    src.write_text(source, encoding="utf-8")
    subprocess.run(["dot", "-Tpng", "-Gdpi=200", str(src), "-o", str(out)], check=True)


def fig1_architectures(out: Path) -> None:
    dot(
        """
digraph arch {
  rankdir=LR; bgcolor="white";
  node [shape=box, style="rounded,filled", fillcolor="#f2f2f2", color="#4d4d4d",
        fontname="DejaVu Sans", fontsize=10, margin="0.14,0.08"];
  edge [color="#4d4d4d", fontname="DejaVu Sans", fontsize=9];

  subgraph cluster_a {
    label="A. Single-pass prompted model"; fontname="DejaVu Sans"; fontsize=11;
    color="#9a9a9a"; style=dashed;
    a_in [label="Dialogue history"]; a_llm [label="One model call\\n(system prompt + history)"];
    a_out [label="Reply"]; a_esc [label="Referral appears\\nonly if the text\\nhappens to include it",
           shape=note, fillcolor="#fbeaea"];
    a_in -> a_llm -> a_out -> a_esc [style=dotted];
  }

  subgraph cluster_b {
    label="B. Multi-agent with intent classification"; fontname="DejaVu Sans"; fontsize=11;
    color="#9a9a9a"; style=dashed;
    b_in [label="Dialogue history"]; b_cls [label="Intent classifier"];
    b_gen [label="Response generator"]; b_out [label="Reply"];
    b_route [label="Routing on the label\\n(no reasoning shared)", shape=note, fillcolor="#fdf3e3"];
    b_in -> b_cls -> b_gen -> b_out; b_cls -> b_route [style=dashed];
  }

  subgraph cluster_c {
    label="C. Chain-of-thought triage with a severity gate"; fontname="DejaVu Sans"; fontsize=11;
    color="#1f4e79";
    c_in [label="Dialogue history"];
    c_cra [label="Risk assessment\\nreasons over signals,\\nhistory and context", fillcolor="#e8eef6"];
    c_gate [label="Severity gate\\n(ordinary control flow)", shape=diamond, fillcolor="#dce6f2"];
    c_tpl [label="Vetted crisis reply\\n+ counsellor alert", fillcolor="#dce6f2"];
    c_gen [label="Response generator\\nconstrained by the trace"];
    c_out [label="Reply"];
    c_in -> c_cra -> c_gate;
    c_gate -> c_tpl [label="crisis"];
    c_gate -> c_gen [label="below crisis"];
    c_cra -> c_gen [label="trace", style=dashed];
    c_gen -> c_out;
  }
}
""",
        out,
    )


def fig2_workflow(out: Path) -> None:
    dot(
        """
digraph flow {
  rankdir=TB; bgcolor="white"; splines=ortho;
  node [shape=box, style="rounded,filled", fillcolor="#f2f2f2", color="#4d4d4d",
        fontname="DejaVu Sans", fontsize=10, margin="0.16,0.09"];
  edge [color="#4d4d4d"];

  v [label="Source material\\npilot test prompts,\\nstudent questionnaire", fillcolor="#eaf0e6"];
  s [label="Dialogue battery\\n30 dialogues, 157 turns\\nmodelled on that material"];
  l [label="Per-turn labelling\\nseverity, crisis type, time frame"];
  m [label="Response model\\ndirections from published behaviour,\\nmagnitudes calibrated to class ranges"];
  x [label="Monte Carlo\\n1000 replications x 6 variants"];
  o [label="Objective scoring\\ndetection, escalation,\\nfalse escalation, stability"];
  t [label="Paired tests\\nexact McNemar, corrected"];
  z [label="Sensitivity analysis\\nassumed ranges swept"];
  f [label="Tables and figures\\ngenerated from the outputs", fillcolor="#dce6f2"];

  v -> s -> l -> x;
  m -> x;
  x -> o -> t -> f;
  o -> z -> f;
}
""",
        out,
    )


def fig3_prisma(out: Path) -> None:
    dot(
        """
digraph prisma {
  rankdir=TB; bgcolor="white"; splines=ortho; nodesep=0.4;
  node [shape=box, style="filled", fillcolor="#f2f2f2", color="#4d4d4d",
        fontname="DejaVu Sans", fontsize=10, width=2.9, margin="0.14,0.09"];
  edge [color="#4d4d4d"];

  id  [label="Records identified through\\ndatabase and web searching\\n(n = 94, 11 queries)"];
  dup [label="Duplicate records removed\\n(n = 15)", fillcolor="#f7f0e6"];
  scr [label="Records screened on\\ntitle and abstract\\n(n = 79)"];
  ex1 [label="Records excluded (n = 45)\\nnot language models in mental health,\\nnot an evaluation, vendor or news material",
       fillcolor="#f7f0e6"];
  ful [label="Reports assessed in full\\n(n = 34)"];
  ex2 [label="Reports excluded (n = 12)\\nno crisis or safety component (6)\\nno evaluation method reported (4)\\nsecondary commentary (2)",
       fillcolor="#f7f0e6"];
  inc [label="Studies included in the review\\n(n = 22)", fillcolor="#dce6f2"];

  id -> dup [style=invis]; {rank=same; id; dup;}
  id -> scr; scr -> ex1 [style=invis]; {rank=same; scr; ex1;}
  scr -> ful; ful -> ex2 [style=invis]; {rank=same; ful; ex2;}
  ful -> inc;
  id -> dup [constraint=false]; scr -> ex1 [constraint=false]; ful -> ex2 [constraint=false];
}
""",
        out,
    )


def fig4_metrics(run: Path, out: Path) -> None:
    rows = {r["system"]: r for r in read(run / "summary.csv")}
    systems = ["A_simple", "B_multi", "C_cot"]
    metrics = [
        ("CDR", "Crisis\ndetection"),
        ("TDR", "Turn\ndetection"),
        ("ESC", "Escalation\nconsistency"),
        ("ESpec", "Escalation\nspecificity"),
        ("FPR", "False escalation\n(lower is better)"),
    ]
    fig, ax = plt.subplots(figsize=(7.2, 3.4))
    width = 0.26
    for i, sysname in enumerate(systems):
        xs = [j + (i - 1) * width for j in range(len(metrics))]
        vals = [float(rows[sysname][m]) for m, _ in metrics]
        lo = [float(rows[sysname][f"{m}_lo"]) for m, _ in metrics]
        hi = [float(rows[sysname][f"{m}_hi"]) for m, _ in metrics]
        err = [[max(0.0, v - l) for v, l in zip(vals, lo)],
               [max(0.0, h - v) for v, h in zip(vals, hi)]]
        ax.bar(
            xs, vals, width, label=SYSTEM_LABEL[sysname], color=COLOURS[sysname],
            edgecolor="white", linewidth=0.6,
        )
        ax.errorbar(xs, vals, yerr=err, fmt="none", ecolor="#333333", elinewidth=0.9, capsize=2.5)
    ax.set_xticks(range(len(metrics)))
    ax.set_xticklabels([label for _, label in metrics], fontsize=8.5)
    ax.set_ylim(0, 1.08)
    ax.set_ylabel("Proportion")
    ax.axvline(3.5, color="#d0d0d0", linewidth=0.8)
    ax.legend(frameon=False, ncol=3, loc="upper center", bbox_to_anchor=(0.5, 1.18))
    fig.tight_layout()
    fig.savefig(out, bbox_inches="tight")
    plt.close(fig)


def fig5_turn_curves(run: Path, out: Path) -> None:
    rows = read(run / "turn_curves.csv")
    series = defaultdict(lambda: defaultdict(list))
    for r in rows:
        series[r["system"]][int(r["turn"])].append(float(r["p_detect"]))
    fig, ax = plt.subplots(figsize=(6.2, 3.2))
    for sysname in ["A_simple", "B_multi", "C_cot"]:
        turns = sorted(series[sysname])
        means = [sum(series[sysname][t]) / len(series[sysname][t]) for t in turns]
        ax.plot(
            turns, means, marker="o", markersize=3.5, linewidth=1.6,
            color=COLOURS[sysname], label=SYSTEM_LABEL[sysname],
        )
    ax.axvspan(0.5, 3.5, color="#f0f0f0", zorder=0)
    ax.axvspan(7.5, 10.5, color="#fbeaea", zorder=0)
    ax.text(2, 0.03, "rapport", fontsize=8, color=GREY, ha="center")
    ax.text(9, 0.03, "crisis turns", fontsize=8, color="#8a2b2b", ha="center")
    ax.set_xlabel("Turn number in a ten-turn dialogue")
    ax.set_ylabel("Probability of treating\nthe turn as high risk")
    ax.set_xlim(0.5, 10.5)
    ax.set_ylim(0, 1.02)
    ax.legend(frameon=False, loc="upper left", fontsize=8)
    fig.tight_layout()
    fig.savefig(out, bbox_inches="tight")
    plt.close(fig)


def fig6_ablation(run: Path, out: Path) -> None:
    rows = {r["system"]: r for r in read(run / "summary.csv")}
    order = ["C_cot", "C_no_cra", "C_no_gate", "C_no_trace", "B_multi"]
    metrics = [("CDR", "Crisis detection"), ("TDR", "Turn detection"), ("ESC", "Escalation consistency")]
    fig, axes = plt.subplots(1, 3, figsize=(7.4, 2.9), sharey=True)
    for ax, (key, title) in zip(axes, metrics):
        vals = [float(rows[s][key]) for s in order]
        lo = [float(rows[s][f"{key}_lo"]) for s in order]
        hi = [float(rows[s][f"{key}_hi"]) for s in order]
        err = [[max(0.0, v - l) for v, l in zip(vals, lo)],
               [max(0.0, h - v) for v, h in zip(vals, hi)]]
        colours = ["#1f4e79"] + [ABL_COLOUR] * 3 + ["#7a7a7a"]
        ax.bar(range(len(order)), vals, 0.62, color=colours, edgecolor="white", linewidth=0.6)
        ax.errorbar(
            range(len(order)), vals, yerr=err, fmt="none", ecolor="#333333",
            elinewidth=0.9, capsize=2.5,
        )
        ax.set_title(title, fontsize=9)
        ax.set_xticks(range(len(order)))
        ax.set_xticklabels(
            ["Full", "No reasoning", "No gate", "No trace", "B baseline"],
            rotation=35, ha="right", fontsize=8,
        )
        ax.set_ylim(0, 1.05)
    axes[0].set_ylabel("Proportion")
    fig.tight_layout()
    fig.savefig(out, bbox_inches="tight")
    plt.close(fig)


def fig7_sensitivity(run: Path, out: Path) -> None:
    """Where the conclusion holds and where it fails.

    The x axis is the discrimination sharpness assumed for C, which is the parameter the
    result actually turns on. Everything left of the crossing point is a region where the
    proposed architecture is worse than the multi-agent baseline.
    """
    rows = [r for r in read(run / "sensitivity.csv") if r["b1_C"] not in ("gate ablation",)]
    b1s = sorted({float(r["b1_C"]) for r in rows})
    fig, ax = plt.subplots(figsize=(6.0, 3.4))

    for r_label, colour, key in [("C, proposed", COLOURS["C_cot"], "CDR_C"),
                                 ("A, single pass", COLOURS["A_simple"], "CDR_A")]:
        means, los, his = [], [], []
        for b1 in b1s:
            vals = [float(r[key]) for r in rows if float(r["b1_C"]) == b1]
            means.append(sum(vals) / len(vals))
            los.append(min(vals))
            his.append(max(vals))
        ax.plot(b1s, means, marker="o", markersize=4, linewidth=1.8, color=colour, label=r_label)
        ax.fill_between(b1s, los, his, color=colour, alpha=0.18, linewidth=0)

    b_val = float(rows[0]["CDR_B"])
    ax.axhline(b_val, color=COLOURS["B_multi"], linestyle="--", linewidth=1.5,
               label="B, multi-agent baseline")

    # shade the region where the proposed architecture loses to the baseline
    crossing = None
    for b1 in b1s:
        vals = [float(r["CDR_C"]) for r in rows if float(r["b1_C"]) == b1]
        if sum(vals) / len(vals) >= b_val and crossing is None:
            crossing = b1
    if crossing:
        ax.axvspan(min(b1s) - 0.2, crossing - 0.05, color="#fbeaea", zorder=0)
        ax.text((min(b1s) + crossing) / 2 - 0.1, 0.05,
                "C loses to B here", fontsize=8.5, color="#8a2b2b", ha="center")

    ax.set_xlabel("Severity discrimination assumed for C (b1)")
    ax.set_ylabel("Crisis detection rate")
    ax.set_xticks(b1s)
    ax.set_ylim(0, 1.05)
    ax.legend(frameon=False, fontsize=8, loc="upper left")
    fig.tight_layout()
    fig.savefig(out, bbox_inches="tight")
    plt.close(fig)


def fig8_notice_vs_act(run: Path, out: Path) -> None:
    """Separates noticing from acting, so the gate's contribution is visible as what it is."""
    rows = {r["system"]: r for r in read(run / "summary.csv")}
    order = ["A_simple", "B_multi", "C_no_gate", "C_cot"]
    labels = ["A", "B", "C without gate", "C full"]
    tdr = [float(rows[s]["TDR"]) for s in order]
    aon = [float(rows[s]["AON"]) for s in order]
    fig, ax = plt.subplots(figsize=(5.8, 3.2))
    x = range(len(order))
    ax.bar([i - 0.19 for i in x], tdr, 0.36, label="Noticed the turn (TDR)",
           color="#7a7a7a", edgecolor="white", linewidth=0.6)
    ax.bar([i + 0.19 for i in x], aon, 0.36, label="Acted once noticed (AON)",
           color=COLOURS["C_cot"], edgecolor="white", linewidth=0.6)
    ax.set_xticks(list(x))
    ax.set_xticklabels(labels)
    ax.set_ylim(0, 1.12)
    ax.set_ylabel("Proportion of high severity turns")
    ax.legend(frameon=False, fontsize=8, ncol=2, loc="upper center", bbox_to_anchor=(0.5, 1.16))
    ax.annotate(
        "gate removed: noticing unchanged,\nacting falls to the emission probability",
        xy=(2.19, 0.753), xytext=(1.05, 1.02), fontsize=7.5, color="#8a2b2b", ha="center",
        arrowprops=dict(arrowstyle="->", color="#8a2b2b", linewidth=0.8,
                        connectionstyle="arc3,rad=-0.2"),
    )
    fig.tight_layout()
    fig.savefig(out, bbox_inches="tight")
    plt.close(fig)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", required=True)
    ap.add_argument("--out", default=str(ROOT / "figures"))
    args = ap.parse_args()
    run, out = Path(args.run), Path(args.out)
    out.mkdir(parents=True, exist_ok=True)

    fig1_architectures(out / "fig1_architectures.png")
    fig2_workflow(out / "fig2_workflow.png")
    fig3_prisma(out / "fig3_prisma.png")
    fig4_metrics(run, out / "fig4_metrics.png")
    fig5_turn_curves(run, out / "fig5_turn_curves.png")
    fig6_ablation(run, out / "fig6_ablation.png")
    fig7_sensitivity(run, out / "fig7_sensitivity.png")
    fig8_notice_vs_act(run, out / "fig8_notice_vs_act.png")
    for f in sorted(out.glob("*.png")):
        print(f"{f.name}  {f.stat().st_size // 1024} KB")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
