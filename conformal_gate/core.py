"""Split-conformal abstention gate.

Method: least-ambiguous-classifier (LAC) split conformal prediction
(Sadinle, Lei & Wasserman, 2019). Nonconformity of a calibration record
is ``1 - p(true label)``. The gate threshold is the finite-sample
corrected ``1 - alpha`` quantile of those scores; at decision time the
prediction set is every label with ``p(label) >= 1 - qhat``. The gate
emits only when that set is a singleton (in score mode: only when it is
exactly ``{correct}``) and abstains otherwise.

Guarantee, stated exactly: if calibration and future records are
exchangeable (same distribution, no shift), then marginally
``P(true label in prediction set) >= 1 - alpha``, and therefore
``P(emit a wrong answer) <= alpha`` over all inputs. It is NOT a bound
on the error rate among emitted answers only, and distribution shift
voids it. ``check_shift`` exists to warn about the second part; it is a
heuristic, not a guarantee.

Opt-in Mondrian (class-conditional) calibration
(``calibrate(..., class_conditional=True)``, probs mode only) computes
a separate quantile per true label, so the coverage statement holds
conditional on each label instead of only on average across labels --
a rare, hard label can no longer hide under a majority label's easy
coverage. The price is statistical: each label's threshold is only as
stable as that label's own calibration count, so rare labels get
coarse (or, when too few, infinite / always-abstain) thresholds.
"""

from __future__ import annotations

import csv
import io
import json
import math
import os
import sys
from dataclasses import dataclass, field

SCORE_LABELS = ("correct", "incorrect")


def _validate_prob(value, what="probability"):
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError(f"{what} must be a number, got {value!r}")
    if math.isnan(value) or not 0.0 <= value <= 1.0:
        raise ValueError(f"{what} must be in [0, 1], got {value!r}")
    return float(value)


def normalize_record(record, *, require_label=True):
    """Return (mode, probs dict, true label or None) for one record.

    Score mode:  {"score": p_answer_is_correct, "correct": bool}
    Probs mode:  {"probs": {"A": 0.7, "B": 0.3}, "label": "A"}
    Unlabelled records (for decide / shift checks) may omit the label.
    """
    if not isinstance(record, dict):
        raise ValueError(f"record must be an object, got {record!r}")
    if "score" in record:
        score = _validate_prob(record["score"], "score")
        probs = {"correct": score, "incorrect": 1.0 - score}
        label = None
        if "correct" in record:
            if not isinstance(record["correct"], bool):
                raise ValueError(f"'correct' must be true/false, got {record['correct']!r}")
            label = "correct" if record["correct"] else "incorrect"
        elif require_label:
            raise ValueError("labelled score record needs 'correct': true/false")
        return "score", probs, label
    if "probs" in record:
        raw = record["probs"]
        if not isinstance(raw, dict) or not raw:
            raise ValueError("'probs' must be a non-empty object of label -> probability")
        probs = {}
        for k, v in raw.items():
            if isinstance(v, bool) or not isinstance(v, (int, float)) or math.isnan(v) or v < 0:
                raise ValueError(f"probs[{k!r}] must be a non-negative number, got {v!r}")
            probs[str(k)] = float(v)
        total = sum(probs.values())
        if total <= 0:
            raise ValueError("'probs' must not sum to zero")
        # Tolerate unnormalised scores by normalising; the conformal
        # argument only needs the same transform at calibration and
        # decision time, which this function guarantees.
        probs = {k: v / total for k, v in probs.items()}
        label = record.get("label")
        if label is not None:
            label = str(label)
            if label not in probs:
                raise ValueError(f"label {label!r} not present in probs {sorted(probs)}")
        elif require_label:
            raise ValueError("labelled probs record needs 'label'")
        return "probs", probs, label
    raise ValueError("record needs either 'score' or 'probs'")


def conformal_quantile(nonconformity, alpha):
    """Finite-sample corrected quantile; math.inf if n is too small."""
    if not 0.0 < alpha < 1.0:
        raise ValueError(f"alpha must be in (0, 1), got {alpha!r}")
    scores = sorted(nonconformity)
    n = len(scores)
    if n == 0:
        raise ValueError("calibration set is empty")
    rank = math.ceil((n + 1) * (1.0 - alpha))  # 1-based rank
    if rank > n:
        return math.inf
    return scores[rank - 1]


def weighted_conformal_quantile(nonconformity, weights, alpha, test_weight):
    """Weighted split-conformal quantile with test mass at positive infinity.

    Weights are known target/source covariate density ratios on a common
    scale. The test ratio must be positive. This primitive does not itself
    establish that the supplied ratios or covariate-shift assumptions hold.
    """
    if not 0.0 < alpha < 1.0:
        raise ValueError(f"alpha must be in (0, 1), got {alpha!r}")
    scores = list(nonconformity)
    weights = list(weights)
    if not scores or len(scores) != len(weights):
        raise ValueError("scores and weights must be nonempty and have equal length")

    def finite_number(value):
        return (not isinstance(value, bool)
                and isinstance(value, (int, float))
                and math.isfinite(value))

    if any(not finite_number(s) or not 0 <= s <= 1 for s in scores):
        raise ValueError("nonconformity scores must be finite and in [0, 1]")
    if any(not finite_number(w) or w < 0 for w in weights):
        raise ValueError("calibration weights must be finite and nonnegative")
    if not finite_number(test_weight) or test_weight <= 0:
        raise ValueError("test weight must be finite and positive")
    if not any(weights):
        raise ValueError("total calibration weight must be positive")

    # Match the existing finite-sample rank exactly in the uniform case,
    # including its floating-point rounding at integer rank boundaries.
    if all(w == test_weight for w in weights):
        return conformal_quantile(scores, alpha)

    # Use exact rational arithmetic on the supplied numeric values: avoid
    # overflow of finite weights and avoid rounding a near-boundary CDF
    # upward, which could select a threshold smaller than the required one.
    from fractions import Fraction

    pairs = sorted((s, Fraction(w)) for s, w in zip(scores, weights) if w > 0)
    total = sum(w for _, w in pairs) + Fraction(test_weight)
    target = (1 - Fraction(alpha)) * total
    cumulative = Fraction(0)
    for score, weight in pairs:
        cumulative += weight
        if cumulative >= target:
            return score
    return math.inf


def _quantiles(values, points=101):
    ordered = sorted(values)
    out = []
    for i in range(points):
        pos = (len(ordered) - 1) * i / (points - 1)
        lo, hi = math.floor(pos), math.ceil(pos)
        out.append(ordered[lo] if lo == hi else ordered[lo] + (ordered[hi] - ordered[lo]) * (pos - lo))
    return out


@dataclass
class Gate:
    alpha: float
    n_calibration: int
    qhat: float  # may be math.inf when calibration is too small for alpha
    mode: str  # "score" or "probs"
    labels: list
    calibration_top_prob_mean: float
    calibration_top_prob_quantiles: list  # 101 points, 0%..100%
    calibration_stats: dict = field(default_factory=dict)
    warnings: list = field(default_factory=list)
    class_conditional: bool = False
    per_label_qhat: dict = field(default_factory=dict)  # label -> qhat (may be inf)
    per_label_n: dict = field(default_factory=dict)  # label -> calibration count

    weighted_scores: list | None = None
    calibration_weights: list | None = None

    @property
    def weighted(self):
        return self.weighted_scores is not None

    def threshold(self, test_weight=None):
        if self.weighted:
            return weighted_conformal_quantile(
                self.weighted_scores, self.calibration_weights, self.alpha, test_weight
            )
        if test_weight is not None:
            raise ValueError("test weight requires a weighted gate")
        return self.qhat

    @property
    def tau(self):
        """Minimum probability for a label to enter the prediction set.

        Marginal threshold; under class-conditional calibration each
        label has its own (see ``per_label_tau``) and this is reported
        only as the pooled reference value.
        """
        return 1.0 - self.qhat  # -inf when qhat is inf: everything enters

    def per_label_tau(self):
        """Per-label entry thresholds (None where qhat is infinite)."""
        return {
            label: None if math.isinf(qhat) else round(1.0 - qhat, 6)
            for label, qhat in sorted(self.per_label_qhat.items())
        }

    def prediction_set(self, probs, test_weight=None):
        ordered = sorted(probs.items(), key=lambda kv: -kv[1])
        if not self.class_conditional:
            qhat = self.threshold(test_weight)
            return [label for label, p in ordered if 1.0 - p <= qhat] if self.weighted else [label for label, p in ordered if p >= self.tau]
        if test_weight is not None:
            raise ValueError("test weight requires a weighted gate")
        # A label with no (or too few) calibration records has an
        # infinite qhat: it can never be ruled out, so it always enters
        # the set and forces an abstention. That is the honest answer
        # for a label the calibration set cannot speak about.
        return [
            label
            for label, p in ordered
            if p >= 1.0 - self.per_label_qhat.get(label, math.inf)
        ]

    def decide_record(self, record):
        mode, probs, _ = normalize_record(record, require_label=False)
        if mode != self.mode:
            raise ValueError(f"gate was calibrated in {self.mode!r} mode, record is {mode!r} mode")
        test_weight = record.get("weight") if self.weighted else None
        qhat = self.threshold(test_weight)
        pset = self.prediction_set(probs, test_weight)
        top_label, top_prob = max(probs.items(), key=lambda kv: kv[1])
        if self.mode == "score":
            emit = pset == ["correct"]
            emitted = "correct" if emit else None
        else:
            emit = len(pset) == 1
            emitted = pset[0] if emit else None
        if self.weighted and math.isinf(qhat):
            emit, emitted = False, None
            reason = "test weight leaves no finite conformal threshold"
        elif emit:
            reason = f"prediction set is a singleton at alpha={self.alpha}"
        elif not pset:
            reason = "prediction set is empty: no label clears the conformal threshold"
        elif self.mode == "score" and pset == ["incorrect"]:
            reason = "prediction set is {incorrect}: the answer is confidently wrong"
        else:
            reason = f"prediction set has {len(pset)} labels: not confident enough to emit one"
        result = {
            "decision": "emit" if emit else "abstain",
            "emitted_label": emitted,
            "prediction_set": pset,
            "top_label": top_label,
            "top_prob": round(top_prob, 6),
            "tau": None if math.isinf(qhat) else round(1.0 - qhat, 6),
            "alpha": self.alpha,
            "reason": reason,
        }
        if self.weighted:
            result["weighted"] = True
        if self.class_conditional:
            result["class_conditional"] = True
            result["per_label_tau"] = self.per_label_tau()
        return result

    def evaluate(self, records):
        """Empirical metrics on labelled records (not the guarantee)."""
        records = list(records)
        if not records:
            raise ValueError("evaluation set is empty")
        covered = emitted = emitted_wrong = set_size_total = 0
        per_label = {}
        for record in records:
            mode, probs, label = normalize_record(record)
            if mode != self.mode:
                raise ValueError(f"gate was calibrated in {self.mode!r} mode, record is {mode!r} mode")
            decision = self.decide_record(record)
            pset = decision["prediction_set"]
            set_size_total += len(pset)
            covered += label in pset
            bucket = per_label.setdefault(
                label, {"n": 0, "covered": 0, "emitted": 0, "emitted_wrong": 0}
            )
            bucket["n"] += 1
            bucket["covered"] += label in pset
            if decision["decision"] == "emit":
                emitted += 1
                emitted_wrong += decision["emitted_label"] != label
                bucket["emitted"] += 1
                bucket["emitted_wrong"] += decision["emitted_label"] != label
        n = len(records)
        return {
            "n": n,
            "alpha": self.alpha,
            "coverage": round(covered / n, 6),
            "emit_rate": round(emitted / n, 6),
            "abstain_rate": round(1.0 - emitted / n, 6),
            "selective_error": round(emitted_wrong / emitted, 6) if emitted else None,
            "marginal_emitted_error": round(emitted_wrong / n, 6),
            "mean_prediction_set_size": round(set_size_total / n, 6),
            # Marginal coverage can hide a systematically under-covered
            # label; this is where that shows up, Mondrian gate or not.
            "per_label": {
                label: {
                    "n": bucket["n"],
                    "coverage": round(bucket["covered"] / bucket["n"], 6),
                    "emit_rate": round(bucket["emitted"] / bucket["n"], 6),
                    "selective_error": (
                        round(bucket["emitted_wrong"] / bucket["emitted"], 6)
                        if bucket["emitted"]
                        else None
                    ),
                }
                for label, bucket in sorted(per_label.items())
            },
        }

    def check_shift(self, records, ks_threshold=0.2, mean_shift_threshold=0.15):
        """Heuristic warning that live scores no longer look like calibration.

        Compares the distribution of top-label probabilities against the
        calibration quantiles (approximate two-sample KS statistic).
        A warning means the conformal guarantee should not be trusted
        until recalibration; no warning is not proof of no shift.
        """
        top_probs = []
        for record in records:
            mode, probs, _ = normalize_record(record, require_label=False)
            if mode != self.mode:
                raise ValueError(f"gate was calibrated in {self.mode!r} mode, record is {mode!r} mode")
            top_probs.append(max(probs.values()))
        if not top_probs:
            raise ValueError("shift-check set is empty")
        live = sorted(top_probs)
        cal = self.calibration_top_prob_quantiles
        ks = 0.0
        for i, value in enumerate(live):
            live_cdf = (i + 1) / len(live)
            cal_cdf = sum(1 for q in cal if q <= value) / len(cal)
            ks = max(ks, abs(live_cdf - cal_cdf))
        live_mean = sum(live) / len(live)
        mean_shift = abs(live_mean - self.calibration_top_prob_mean)
        warning = ks > ks_threshold or mean_shift > mean_shift_threshold
        return {
            "n": len(live),
            "ks_statistic_approx": round(ks, 6),
            "ks_threshold": ks_threshold,
            "calibration_top_prob_mean": round(self.calibration_top_prob_mean, 6),
            "live_top_prob_mean": round(live_mean, 6),
            "mean_shift": round(mean_shift, 6),
            "mean_shift_threshold": mean_shift_threshold,
            "warning": warning,
            "message": (
                "live scores differ from calibration: recalibrate before trusting the guarantee"
                if warning
                else "no shift detected by this heuristic (not proof of exchangeability)"
            ),
        }

    def to_dict(self):
        # Class-conditional gates bump the format to /2 (per-label
        # thresholds are load-bearing, so an older reader must refuse
        # rather than silently apply the pooled tau). Marginal gates
        # stay /1; this reader accepts both.
        result = {
            "format": "conformal-gate/2" if self.class_conditional else "conformal-gate/1",
            "alpha": self.alpha,
            "n_calibration": self.n_calibration,
            "qhat": None if math.isinf(self.qhat) else self.qhat,
            "tau": None if math.isinf(self.qhat) else self.tau,
            "mode": self.mode,
            "labels": self.labels,
            "calibration_top_prob_mean": self.calibration_top_prob_mean,
            "calibration_top_prob_quantiles": self.calibration_top_prob_quantiles,
            "calibration_stats": self.calibration_stats,
            "warnings": self.warnings,
            "class_conditional": self.class_conditional,
            "per_label_qhat": {
                label: None if math.isinf(qhat) else qhat
                for label, qhat in sorted(self.per_label_qhat.items())
            },
            "per_label_n": dict(sorted(self.per_label_n.items())),
        }
        if self.weighted:
            result.update(format="conformal-gate/3", qhat=None, tau=None,
                          weighted_scores=self.weighted_scores,
                          calibration_weights=self.calibration_weights)
        return result

    @classmethod
    def from_dict(cls, data):
        if data.get("format") not in ("conformal-gate/1", "conformal-gate/2", "conformal-gate/3"):
            raise ValueError(f"unknown gate format: {data.get('format')!r}")
        weighted = data["format"] == "conformal-gate/3"
        scores = data.get("weighted_scores") if weighted else None
        weights = data.get("calibration_weights") if weighted else None
        if weighted:
            if data.get("class_conditional") or not isinstance(scores, list) or not isinstance(weights, list):
                raise ValueError("invalid weighted gate format")
            if len(scores) != data["n_calibration"]:
                raise ValueError("weighted gate calibration count mismatch")
            weighted_conformal_quantile(scores, weights, data["alpha"], 1)
        return cls(
            weighted_scores=scores, calibration_weights=weights,
            alpha=data["alpha"],
            n_calibration=data["n_calibration"],
            qhat=math.inf if data["qhat"] is None else data["qhat"],
            mode=data["mode"],
            labels=data["labels"],
            calibration_top_prob_mean=data["calibration_top_prob_mean"],
            calibration_top_prob_quantiles=data["calibration_top_prob_quantiles"],
            calibration_stats=data.get("calibration_stats", {}),
            warnings=data.get("warnings", []),
            class_conditional=bool(data.get("class_conditional", False)),
            per_label_qhat={
                label: math.inf if qhat is None else qhat
                for label, qhat in data.get("per_label_qhat", {}).items()
            },
            per_label_n=dict(data.get("per_label_n", {})),
        )

    def save(self, path):
        with open(path, "w", encoding="utf-8") as fh:
            json.dump(self.to_dict(), fh, indent=2, sort_keys=True)
            fh.write("\n")

    @classmethod
    def load(cls, path):
        with open(path, encoding="utf-8") as fh:
            return cls.from_dict(json.load(fh))


def calibrate(records, alpha=0.1, class_conditional=False, *, weighted=False):
    """Build a Gate from labelled calibration records.

    With ``class_conditional=True`` (probs mode only) each label gets
    its own Mondrian quantile from the records whose true label it is,
    so coverage holds per label rather than only marginally. Labels
    that never appear as a true label, or appear too rarely for
    ``alpha``, get an infinite threshold: they can never be ruled out
    and every decision involving them abstains.
    """
    records = list(records)
    if not records:
        raise ValueError("calibration set is empty")
    modes, labels, nonconformity, top_probs = set(), set(), [], []
    per_label_scores = {}
    for record in records:
        mode, probs, label = normalize_record(record)
        modes.add(mode)
        labels.update(probs)
        score = 1.0 - probs[label]
        nonconformity.append(score)
        per_label_scores.setdefault(label, []).append(score)
        top_probs.append(max(probs.values()))
    if len(modes) != 1:
        raise ValueError("calibration records mix 'score' and 'probs' modes; pick one")
    mode = modes.pop()
    if class_conditional and mode != "probs":
        raise ValueError(
            "class_conditional calibration needs probs-mode records "
            "({'probs': {...}, 'label': ...}); score mode has no per-label split"
        )
    weights = None
    if weighted:
        if class_conditional:
            raise ValueError("weighted calibration is marginal only")
        if any("weight" not in record for record in records):
            raise ValueError("weighted calibration requires a weight on every record")
        weights = [record["weight"] for record in records]
        weighted_conformal_quantile(nonconformity, weights, alpha, 1)
    qhat = conformal_quantile(nonconformity, alpha)
    warnings = []
    min_n_for_alpha = math.ceil(1.0 / alpha) - 1
    if weighted:
        warnings.append("weighted threshold depends on the test-point likelihood ratio")
    elif math.isinf(qhat):
        warnings.append(
            f"n={len(records)} is too small for alpha={alpha} (need at least "
            f"{min_n_for_alpha} for a finite threshold): gate will always abstain"
        )
    elif len(records) < 100:
        warnings.append(
            f"n={len(records)} calibration records: threshold is valid but coarse; "
            "a few hundred records give a much stabler emit rate"
        )
    per_label_qhat, per_label_n = {}, {}
    if class_conditional:
        for label in sorted(labels):
            scores = per_label_scores.get(label, [])
            per_label_n[label] = len(scores)
            per_label_qhat[label] = (
                conformal_quantile(scores, alpha) if scores else math.inf
            )
            if math.isinf(per_label_qhat[label]):
                warnings.append(
                    f"label {label!r}: n={len(scores)} is too small for alpha={alpha} "
                    f"(need at least {min_n_for_alpha}): it can never be ruled out, "
                    "so decisions involving it always abstain"
                )
            elif len(scores) < 100:
                warnings.append(
                    f"label {label!r}: n={len(scores)} calibration records: its "
                    "per-label threshold is valid but coarse; class-conditional "
                    "calibration needs a few hundred records per label for a "
                    "stable emit rate"
                )
    gate = Gate(
        alpha=alpha,
        n_calibration=len(records),
        qhat=qhat,
        mode=mode,
        labels=sorted(labels),
        calibration_top_prob_mean=sum(top_probs) / len(top_probs),
        calibration_top_prob_quantiles=_quantiles(top_probs),
        warnings=warnings,
        class_conditional=class_conditional,
        per_label_qhat=per_label_qhat,
        per_label_n=per_label_n,
        weighted_scores=nonconformity if weighted else None,
        calibration_weights=weights,
    )
    # In-sample stats, labelled as such wherever they are shown.
    # Calibration may contain zero weights, which are invalid test ratios.
    # Do not report misleading in-sample weighted evaluation.
    if not weighted:
        gate.calibration_stats = gate.evaluate(records)
    return gate


DEFAULT_SWEEP_ALPHAS = (0.01, 0.02, 0.05, 0.1, 0.15, 0.2, 0.3)


def sweep_alphas(
    calibration_records, evaluation_records=None, alphas=DEFAULT_SWEEP_ALPHAS, class_conditional=False
):
    """Risk/coverage curve over alpha, for choosing alpha before shipping.

    Calibrates one gate per alpha on ``calibration_records`` and evaluates
    each on ``evaluation_records`` (held-out records are strongly
    preferred; when omitted the calibration records are reused and every
    row is flagged ``in_sample``, which overstates coverage). The
    conformal guarantee is per-alpha and marginal, exactly as stated at
    the top of this module; the empirical columns show what each alpha
    would have cost in abstentions and bought in emitted-error terms on
    the evaluation set. Prediction sets shrink (nested) as alpha grows,
    so empirical coverage is non-increasing along the sweep.
    """
    calibration_records = list(calibration_records)
    in_sample = evaluation_records is None
    evaluation_records = calibration_records if in_sample else list(evaluation_records)
    if not evaluation_records:
        raise ValueError("evaluation set is empty")
    alphas = sorted({float(a) for a in alphas})
    if not alphas:
        raise ValueError("alphas must be non-empty")
    rows = []
    for alpha in alphas:
        gate = calibrate(calibration_records, alpha=alpha, class_conditional=class_conditional)
        stats = gate.evaluate(evaluation_records)
        rows.append(
            {
                "alpha": alpha,
                "tau": None if math.isinf(gate.qhat) else round(gate.tau, 6),
                "always_abstains": math.isinf(gate.qhat),
                "coverage": stats["coverage"],
                "emit_rate": stats["emit_rate"],
                "abstain_rate": stats["abstain_rate"],
                "selective_error": stats["selective_error"],
                "marginal_emitted_error": stats["marginal_emitted_error"],
                "mean_prediction_set_size": stats["mean_prediction_set_size"],
                "in_sample": in_sample,
                "class_conditional": class_conditional,
                "per_label_coverage": {
                    label: bucket["coverage"] for label, bucket in stats["per_label"].items()
                },
            }
        )
    return rows


_CSV_TRUE = {"true", "1"}
_CSV_FALSE = {"false", "0"}


def _csv_number(value, what, line):
    try:
        number = float(value)
    except (TypeError, ValueError):
        raise ValueError(f"line {line}: {what} must be a number, got {value!r}") from None
    if math.isnan(number) or math.isinf(number):
        raise ValueError(f"line {line}: {what} must be finite, got {value!r}")
    return number


def _load_csv_records(fh):
    reader = csv.DictReader(fh)
    if reader.fieldnames is None:
        return []
    headers = [(name or "").strip() for name in reader.fieldnames]
    if not any(headers):
        raise ValueError("line 1: CSV header row is empty")
    if len(set(headers)) != len(headers):
        raise ValueError(f"line 1: duplicate CSV columns in {headers}")
    prob_columns = [(h, h[2:].strip()) for h in headers if h.startswith("p_")]
    if "score" in headers and prob_columns:
        raise ValueError("line 1: CSV mixes 'score' mode with 'p_<label>' columns; pick one")
    if "score" not in headers and not prob_columns:
        raise ValueError(
            "line 1: CSV needs either 'score' (+ 'correct') columns or "
            "'label' + one 'p_<label>' column per label"
        )
    if prob_columns and any(not label for _, label in prob_columns):
        raise ValueError("line 1: 'p_' column with an empty label")
    if len({label for _, label in prob_columns}) != len(prob_columns):
        raise ValueError("line 1: duplicate 'p_<label>' labels after trimming whitespace")
    # DictReader keys rows by the raw header names; re-key by trimmed ones.
    raw_to_trimmed = dict(zip(reader.fieldnames, headers))
    records = []
    for raw_row in reader:
        line = reader.line_num
        if raw_row.get(None):
            raise ValueError(f"line {line}: row has more fields than the header")
        row = {raw_to_trimmed[k]: (v.strip() if isinstance(v, str) else v) for k, v in raw_row.items()}
        if any(v is None for v in row.values()):
            raise ValueError(f"line {line}: row has fewer fields than the header")
        if "score" in headers:
            score = _csv_number(row.get("score"), "score", line)
            if not 0.0 <= score <= 1.0:
                raise ValueError(f"line {line}: score must be in [0, 1], got {row.get('score')!r}")
            record = {"score": score}
            correct = (row.get("correct") or "").lower()
            if correct in _CSV_TRUE:
                record["correct"] = True
            elif correct in _CSV_FALSE:
                record["correct"] = False
            elif correct:
                raise ValueError(
                    f"line {line}: 'correct' must be true/false/1/0, got {row.get('correct')!r}"
                )
            # Empty/absent 'correct' = unlabelled record (decide/check-shift).
        else:
            probs = {}
            for column, label in prob_columns:
                value = _csv_number(row.get(column), column, line)
                if value < 0:
                    raise ValueError(f"line {line}: {column} must be non-negative, got {row.get(column)!r}")
                probs[label] = value
            if sum(probs.values()) <= 0:
                raise ValueError(f"line {line}: 'p_<label>' values must not sum to zero")
            record = {"probs": probs}
            label = row.get("label") or ""
            if label:
                if label not in probs:
                    raise ValueError(f"line {line}: label {label!r} has no 'p_{label}' column")
                record["label"] = label
        if row.get("weight"):
            record["weight"] = _csv_number(row["weight"], "weight", line)
        records.append(record)
    return records


def _looks_like_csv(text):
    first = text.lstrip("\ufeff").splitlines()[0].strip() if text.strip() else ""
    if not first or first[0] in "{[":
        return False
    fields = [f.strip().lower() for f in first.split(",")]
    return any(f in {"score", "label"} or f.startswith("p_") for f in fields)


def _parse_records_text(text):
    text = text.strip()
    if not text:
        return []
    if _looks_like_csv(text):
        return _load_csv_records(io.StringIO(text))
    if text.startswith("["):
        data = json.loads(text)
        if not isinstance(data, list):
            raise ValueError("JSON input must be an array of record objects")
        return data
    return [json.loads(line) for line in text.splitlines() if line.strip()]


def load_records(path):
    """Load records from JSONL, a JSON array, or CSV (``.csv`` suffix).

    ``path == "-"`` reads stdin instead, sniffing JSONL / JSON array /
    CSV from the content, so records can be piped from a judge export:
    ``judge-export | conformal-gate decide --gate gate.json --input -``.

    CSV needs a header row. Score mode: ``score,correct`` columns
    (``correct`` accepts true/false/1/0, case-insensitive; empty means
    unlabelled). Probs mode: a ``label`` column plus one ``p_<label>``
    column per label (empty label means unlabelled). Extra columns
    (ids, timestamps) are ignored. Malformed rows raise with the line
    number; they are never silently skipped.
    """
    if str(path) == "-":
        return _parse_records_text(sys.stdin.read())
    if os.path.splitext(str(path))[1].lower() == ".csv":
        with open(path, encoding="utf-8-sig", newline="") as fh:
            return _load_csv_records(fh)
    with open(path, encoding="utf-8") as fh:
        return _parse_records_text(fh.read())
