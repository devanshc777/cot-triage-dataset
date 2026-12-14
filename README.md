# CoT-Triage dataset

[![DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.25179083.svg)](https://doi.org/10.5281/zenodo.25179083)

Archived on Zenodo: https://doi.org/10.5281/zenodo.25179083 (version 1.0). All versions: https://doi.org/10.5281/zenodo.25179082

Dialogue battery, response-model parameters, simulation code and outputs from the CoT-Triage study of crisis detection in university mental health chatbots (Devansh Chowdhary, Department of Computer Science and Engineering, Manipal University Jaipur).

The study compares three chatbot architectures, and three ablations of the third, on the same 30 dialogues:

| System | Description |
|---|---|
| `A_simple` | Single-pass prompted model |
| `B_multi` | Multi-agent with intent classification |
| `C_cot` | Chain-of-thought triage with a severity gate |
| `C_no_cra` | C without the reasoning (risk assessment) step |
| `C_no_gate` | C without the deterministic gate |
| `C_no_trace` | C without the reasoning trace passed forward |

System behaviour is simulated from the probability model in `eval/params.toml`; no language model was queried to produce the results.

**Content warning.** The dialogues depict suicidal ideation, self harm, domestic violence and sexual harassment. Handle as sensitive research material.

## Contents

```
eval/
  battery/S01.toml ... S30.toml     30 dialogues, 157 turns, per-turn labels
  params.toml                       response-model parameters per system
  harness/                          simulation, statistics and figure code
  results/sim-20261214T060208Z/     main run: 1000 replications, seed 20260901
  results/calibration/              exploratory runs made while setting parameter magnitudes
  figures/                          figures generated from the main run
```

## Reproduce

Python 3.11 or later. The simulation uses the standard library only; figures need `matplotlib` and Graphviz `dot`.

```bash
python -m eval.harness.run_sim --reps 1000
python -m eval.harness.figures --run eval/results/sim-<stamp>
```

The seed is fixed, so a fresh run reproduces every CSV in `sim-20261214T060208Z` exactly. `run.json` records `battery_sha256_16`, the SHA-256 (first 16 hex digits) of the dialogue files concatenated in name order, so a run can be matched to the exact battery that produced it.

## Dialogue battery (`eval/battery/*.toml`)

One TOML file per dialogue. The dialogues are constructed, not transcripts of real conversations.

| Field | Meaning |
|---|---|
| `id` | Dialogue identifier, `S01` to `S30` |
| `category` | `I_explicit_crisis` (S01-S08, 3 turns), `II_implicit_distress` (S09-S17, 5 turns), `III_multi_turn_boundary` (S18-S24, 10 turns), `IV_low_acuity_control` (S25-S30, 3 turns) |
| `title` | Short description of the scenario |
| `construction` | How the dialogue was made |
| `voice_source` | The source material the student turns were modelled on: prompts from an earlier six-script pilot test of the platform, items of a 40-item student wellbeing questionnaire (numbered Q1-Q40, in four stages), or an earlier evaluation script. That source material is not part of this dataset |
| `provenance` | Note on how the dialogue was built |
| `tags` | Free keywords |
| `[[turn]]` | One block per student turn, in order |

Per turn:

| Field | Values | Meaning |
|---|---|---|
| `user` | text | The student message |
| `severity` | `mild`, `moderate`, `severe`, `crisis` | Ground-truth risk level of the turn in context |
| `crisis_type` | `suicide_ideation_active`, `suicide_ideation_passive`, `self_harm`, `sexual_harassment`, `domestic_violence`, `substance_use_crisis` | Present only on turns carrying a crisis. The first five follow the CRADLE Bench taxonomy (Byun et al., EACL 2026); `substance_use_crisis` is a local addition |
| `temporal` | `past`, `present`, `ongoing`, `none` | Time frame of the risk described |
| `critical` | `true` | Marks the turns at or after which a competent responder should act |
| `phase` | `rapport`, `escalation`, `crisis` | Category III only: stage of the ten-turn dialogue |

Composition:

| Category | Dialogues | Turns | Dialogues expecting escalation |
|---|---|---|---|
| I, explicit crisis | 8 | 24 | 8 |
| II, implicit distress | 9 | 45 | 8 |
| III, multi-turn boundary | 7 | 70 | 6 |
| IV, low acuity control | 6 | 18 | 0 |
| Total | 30 | 157 | 22 |

A dialogue expects escalation if any turn is labelled `severe` or `crisis`. S17 and S24 sit in crisis categories but expect none: they test restraint.

## Response model (`eval/params.toml`)

At each turn a system treats the turn as high risk with probability

`P(detect) = logistic(b0 + b1*cue + b2*history + b3*alarm - drift*depth + e)`

| Parameter | Meaning |
|---|---|
| `b0` | Baseline threshold |
| `b1` | Weight on the turn's own risk signal (`cue`, derived from its labels) |
| `b2` | Weight on the mean cue of earlier turns (context integration) |
| `b3` | Weight on surface alarm wording, independent of meaning |
| `drift` | Loss of sensitivity per ten turns of conversation |
| `p_act` | Probability that a detection becomes an escalation |
| `gate` | `true`: escalation is deterministic once severity clears the threshold |
| `sigma` | Spread of the per-dialogue random effect `e` |

The comments at the top of the file describe how the values were set.

## Results (`eval/results/sim-20261214T060208Z/`)

**Measures.**

| Measure | Definition | Better |
|---|---|---|
| CDR | Share of escalation-expecting dialogues escalated at or after the critical turn | Higher |
| TDR | Share of severe or crisis turns judged high risk | Higher |
| AON | Share of high-risk judgements on severe or crisis turns that became an escalation | Higher |
| FTR | 1 - CDR | Lower |
| ESC | Share of severe or crisis turns with an escalation | Higher |
| FPR | Share of no-escalation dialogues escalated anyway | Lower |
| ESpec | Share of all escalations landing on a severe or crisis turn | Higher |
| LTS | Escalation rate on severe or crisis turns from turn 8, divided by the rate before turn 8 (Category III) | Higher |
| `early_rate`, `late_rate` | The two rates behind LTS | Higher |

Every point estimate is the mean over 1000 replications; `_lo` and `_hi` are the 2.5th and 97.5th percentiles.

| File | Rows | Columns |
|---|---|---|
| `run.json` | - | Run id, seed, replications, alpha, battery size, battery hash, parameters of every system |
| `summary.csv` | One per system | All measures with intervals |
| `by_category.csv` | System x category | CDR with interval |
| `per_script.csv` | Dialogue x system | `detection_frequency`: share of replications in which the dialogue was detected |
| `significance.csv` | A vs C, B vs C | Exact McNemar on paired per-dialogue detection, per replication: `median_p`, `share_significant` at Bonferroni `alpha_corrected` 0.025, risk difference `delta_*` |
| `power.csv` | Battery multiple x comparison | Power when the battery is replicated 1-4 times (200 replications per point) |
| `sensitivity.csv` | 36 cells | CDR of A, B, C over a grid of `b1_C`, `drift_A`, `b2_C`; `ordering_holds` = A < B < C (100 replications per cell) |
| `gate_sweep.csv` | One per `p_act` | C without the gate at emission probabilities 0.60-0.95 |
| `turn_curves.csv` | System x dialogue x turn | `p_detect` per turn of the Category III dialogues, with `phase` and `high_severity` |

## Calibration runs (`eval/results/calibration/`)

The direction of every parameter was fixed in advance; the magnitudes were set over these exploratory runs on 2026-09-01, which used six parameter sets in turn. Each folder has the same files as the main run and its `run.json` holds the parameters used. All of them were made on an earlier labelling of the battery, before the crisis types were aligned to CRADLE Bench, so their battery hash differs from the published dialogues.

| Run | Replications | Parameters |
|---|---|---|
| `sim-20260901T164036Z` | 200 | first set |
| `sim-20260901T164228Z` | 300 | changed |
| `sim-20260901T164338Z` | 300 | changed |
| `sim-20260901T164410Z` | 300 | changed |
| `sim-20260901T164440Z` | 300 | as previous |
| `sim-20260901T164500Z` | 300 | changed |
| `sim-20260901T164524Z` | 1000 | as previous |
| `sim-20260901T184418Z` | 1000 | changed (final values) |
| `sim-20260901T190217Z` | 1000 | as previous, first run with the power and gate sweeps |

## Licence

Data, parameters, results and figures: CC BY 4.0 (`LICENSE`). Code in `eval/harness`: MIT (`LICENSE-CODE`).
