# conformal-gate

[![CI](https://github.com/aniketatgithub/conformal-gate/actions/workflows/ci.yml/badge.svg)](https://github.com/aniketatgithub/conformal-gate/actions/workflows/ci.yml) [![License: MIT](https://img.shields.io/badge/license-MIT-blue.svg)](LICENSE) [![Python 3.10+](https://img.shields.io/badge/python-3.10%2B-blue.svg)](pyproject.toml)

**The guarantee, first, because it is narrower than it sounds:** if your
calibration records and future records are exchangeable (same
distribution, no shift), then marginally `P(true label in prediction
set) >= 1 - alpha`, so `P(emit a wrong answer) <= alpha` over *all*
inputs. It is not a bound on the error rate among emitted answers only,
and distribution shift voids this unweighted guarantee. This tool ships a shift-warning check
for exactly that reason, instead of hiding it in fine print.

An emit/abstain gate for LLM answers and LLM-as-judge verdicts, built on
split conformal prediction. You bring a labelled calibration set
(confidence score + was it actually correct); the gate derives the
threshold from the data at your chosen `alpha`, instead of you picking
"0.8 feels safe". Below the bar, it abstains — route those to a human,
a bigger model, or a retry.

## Optional weighted calibration under covariate shift

Weighted calibration is marginal only and requires known target/source
covariate density ratios, target support covered by source, and unchanged
conditional label distribution (Y given X). Under these assumptions,
weighted split conformal gives marginal target-distribution coverage of
at least 1 - alpha, not a bound conditional on emission. Estimated
weights do not automatically inherit that finite-sample guarantee.
Arbitrary drift is not corrected by weighting.

Opt in with `calibrate --weighted`. Supply a finite nonnegative
`weight` in every calibration record (JSON/JSONL or CSV), with positive
total mass. Supply a finite strictly positive test weight on the same
scale in each decision or evaluation record, or via `decide --weight`
for a single record. The test weight contributes mass at infinity;
the gate abstains if no finite threshold reaches the target. The
weighted gate uses format `conformal-gate/3`; existing /1 and /2 gates
remain readable. No fixed tau or in-sample weighted metrics are reported.

```bash
conformal-gate calibrate weighted.jsonl --weighted --alpha 0.1 --out gate.json
conformal-gate decide --gate gate.json --score 0.9 --weight 2
```

## Demo (simulated judge, labelled)

```bash
git clone https://github.com/aniketatgithub/conformal-gate
cd conformal-gate
python -m conformal_gate.demo
```

```text
conformal-gate demo [simulated judge scores, no real model]
calibration n=400  alpha=0.1  qhat=0.746  tau=0.254
rule: emit only if the prediction set is exactly {correct}; abstain otherwise
  score=0.97 -> emit    set=['correct']
  score=0.72 -> abstain set=['correct', 'incorrect']
  score=0.41 -> abstain set=['incorrect', 'correct']
held-out simulated n=400: coverage=0.910 (target >= 0.90), emit_rate=0.720, selective_error=0.125, marginal_emitted_error=0.090 (bound: alpha=0.1)
shift check on a degraded simulated judge: warning=True (KS~0.209, mean 0.805 -> 0.750) -- recalibrate before trusting the gate
```

Note `selective_error=0.125 > alpha=0.1` while
`marginal_emitted_error=0.090 <= alpha`: that gap is the whole point of
the first paragraph. Anyone selling you an abstention threshold without
saying which error rate is bounded is selling you the wrong number.

For scripts, `python -m conformal_gate demo --json` returns one JSON object
with `simulated: true`, `alpha`, held-out `n`, `coverage`, `emit_rate`,
`selective_error`, and `marginal_emitted_error`. Without `--json`, the
CLI retains the human-readable demo above.

To vary the demo without changing any files:

```bash
python -m conformal_gate demo --alpha 0.05 --seed 3 --n 1000 --json
```

The defaults are `--alpha 0.1`, `--seed 7`, and `--n 400`. The demo
generates `n` records for each of calibration and held-out evaluation;
the latter uses the calibration seed plus one. Use an alpha strictly
between 0 and 1 and at least one record per split.

## Use it on your own scores

Calibration records are JSONL or CSV (`.csv` suffix), in either of
two modes:

```jsonl
{"score": 0.93, "correct": true}
{"score": 0.61, "correct": false}
```

```jsonl
{"probs": {"A": 0.7, "B": 0.3}, "label": "A"}
```

```csv
score,correct
0.93,true
0.61,false
```

CSV needs a header row: `score,correct` for score mode (`correct`
accepts true/false/1/0, case-insensitive; empty = unlabelled, for
`decide`/`check-shift` inputs), or a `label` column plus one
`p_<label>` column per label for probs mode. Extra columns (ids,
timestamps) are ignored; malformed rows fail with the line number
instead of being silently skipped. Every CLI command that takes
records accepts either format.

Score mode is for a judge/verifier that outputs P(answer is correct);
probs mode is for a classifier or pairwise judge with per-label
probabilities. Then:

```bash
pip install .   # not on PyPI yet; install from source
conformal-gate demo --json  # simulated metrics as one JSON object
conformal-gate calibrate calibration.jsonl --alpha 0.1 --out gate.json
conformal-gate decide --gate gate.json --score 0.97      # exit 0 = emit
conformal-gate decide --gate gate.json --score 0.62      # exit 2 = abstain
conformal-gate decide --gate gate.json --input live.jsonl  # batch: one JSON
# decision per line on stdout (pure JSONL for pipes), a one-line
# "decide: N records, E emit, A abstain" summary on stderr; exit 0 if all
# emit, 2 if any abstains, 1 on input error (nothing partial on stdout,
# no summary)
judge-export | conformal-gate decide --gate gate.json --input -  # stdin,
# JSONL/JSON/CSV sniffed; "-" works for every records input
conformal-gate evaluate --gate gate.json --input heldout.jsonl \
    --min-coverage 0.88 --min-per-label-coverage 0.8 \
    --max-selective-error 0.15       # CI gate, exit 2 on failures, including undefined selective error
conformal-gate check-shift --gate gate.json --input live.jsonl  # exit 2 on drift warning
conformal-gate sweep --calibration calibration.jsonl --input heldout.jsonl
```

Or as a library:

```python
from conformal_gate import calibrate

gate = calibrate([{"score": 0.93, "correct": True}, ...], alpha=0.1)
gate.decide_record({"score": 0.97})   # {'decision': 'emit', ...}
gate.evaluate(held_out_records)       # coverage, emit_rate, selective_error, ...
gate.check_shift(live_records)        # heuristic drift warning
gate.save("gate.json")
```

Choosing `alpha` is choosing how many answers you route away to bound
the marginal emitted-error rate. `sweep` prints that trade-off as a
risk/coverage curve over alpha (held-out records via `--input`; without
it the rows are in-sample and flagged as such). On the simulated
example pair in `examples/`:

```text
$ conformal-gate sweep --calibration examples/judge-calibration.jsonl --input examples/judge-heldout.jsonl
alpha  tau     coverage  emit   selective_err  marginal_err
0.01   0.069   0.990     0.115  0.087         0.010
0.05   0.144   0.980     0.380  0.053         0.020
0.1    0.239   0.940     0.655  0.092         0.060
0.2    0.370   0.855     0.920  0.158         0.145
```

Read it as: at alpha=0.1 this (simulated) judge emits 65.5% of answers
with 6.0% marginal emitted error on held-out data; tightening to 0.05
emits only 38%. The guarantee is per-alpha and marginal, as stated at
the top; `sweep_alphas(...)` is also importable as a library call.

`examples/` contains a small simulated calibration/held-out pair so the
commands above run before you have data of your own. It is simulated;
replace it with your labelled records — a few hundred is a good start,
and the gate warns when `n` is too small for your `alpha` (below that,
it always abstains rather than pretending).

### Per-label (Mondrian) calibration

Marginal coverage can hide a label that is systematically
under-covered: a rare, hard label can sit at 0% coverage while the
majority label carries the average past `1 - alpha`. `evaluate`
reports `per_label` coverage so you can see that, and
`--min-per-label-coverage` turns it into a CI gate (exit 2 naming
every under-covered label with its n). Probs mode can also
fix it with opt-in class-conditional (Mondrian) calibration — a
separate threshold per true label, so coverage holds per label:

```bash
conformal-gate calibrate calibration.jsonl --alpha 0.1 \
    --class-conditional --out gate.json
```

```python
gate = calibrate(records, alpha=0.1, class_conditional=True)
```

The trade-off is real: each label's threshold is only as stable as
that label's own calibration count, so you now want a few hundred
records *per label*, not in total. A label with too few records for
your `alpha` (or one that never appears as a true label) gets an
infinite threshold — it can never be ruled out, so decisions
involving it always abstain, and calibration warns by name.
Class-conditional gates save as format `conformal-gate/2`; older
`conformal-gate/1` gates still load.

## How it works

Least-ambiguous-classifier (LAC) split conformal prediction
(Sadinle, Lei & Wasserman, 2019): nonconformity is `1 - p(true label)`,
the threshold `qhat` is the finite-sample-corrected `1 - alpha`
quantile of calibration nonconformity, and the prediction set is every
label with `p(label) >= 1 - qhat`. Emit only on a singleton set (score
mode: only `{correct}`); abstain on empty, ambiguous, or
confidently-wrong sets, each with a stated reason.

What this is not:

- Not conformal risk control / FDR control over emitted answers
  (Angelopoulos et al.; SCOPE for pairwise judging). If you need the
  *selective* error rate bounded, that is the right tool and this
  README will not pretend otherwise. `evaluate` reports selective error
  empirically so you can see it.
- Not a calibration method: garbage scores in, honest abstentions out.
  If your judge's 0.9 means 50% correct, the gate will abstain a lot.
  That is it working.
- Not shift-proof: `check-shift` compares live top-probability
  distribution to calibration (approximate KS + mean shift, heuristic
  thresholds). No warning is not proof of exchangeability.

Related work this builds on, credited: conformal abstention for LLM
hallucination (Abbasi-Yadkori et al.,
[arXiv:2405.01563](https://arxiv.org/abs/2405.01563)), LAC prediction
sets (Sadinle et al., 2019), and the conformal-risk-control line
(Angelopoulos et al.). Independent implementation; not affiliated with
any of those authors.

## Tests

```bash
python -m unittest discover -s tests
```

65 deterministic tests, stdlib only: quantile rank math (including the
too-small-calibration infinite threshold), emit/abstain in both modes
with paired safe controls, hand-checked evaluation metrics, held-out
coverage tracking alpha on seeded simulated data, shift warning firing
and not firing, gate JSON round-trip (including pre-Mondrian
`conformal-gate/1` gates), Mondrian per-label calibration fixing a
deliberately under-covered label, alpha-sweep monotonicity and
in-sample flagging, CSV loading in both modes with line-numbered
malformed-row errors, batch decide + stdin piping, CLI exit codes,
demo smoke test.
CI runs Python 3.10-3.13 plus the demo.

## Related

- [shardeval](https://github.com/aniketatgithub/shardeval) — does your
  eval survive being sharded across turns?
- [camelguard](https://github.com/aniketatgithub/camelguard) —
  plan-then-execute runtime so untrusted data cannot change tool calls.
- [compactionguard](https://github.com/aniketatgithub/compactionguard)
  — never lose a constraint to context compaction.
- [oncall-skills](https://github.com/aniketatgithub/oncall-skills) —
  deterministic change-safety checks for production changes.

MIT licensed.
