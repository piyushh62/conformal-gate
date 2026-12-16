"""Seeded independent calibration/test trials under known covariate shift."""
import json
import math
import random

from conformal_gate import conformal_quantile, weighted_conformal_quantile


def simulate(seed=7, trials=3000, n=100, alpha=0.1):
    rng = random.Random(seed)
    # X is binary: P(X=1)=0.1 in source and 0.8 in target.
    # Conditional score distribution is identical given X.
    ratios = (0.2 / 0.9, 0.8 / 0.1)
    counts = {"weighted": 0, "unweighted": 0}
    for _ in range(trials):
        xs = [int(rng.random() < 0.1) for _ in range(n)]
        scores = [(x + rng.random()) / 2 for x in xs]
        x = int(rng.random() < 0.8)
        score = (x + rng.random()) / 2
        counts["weighted"] += score <= weighted_conformal_quantile(
            scores, [ratios[z] for z in xs], alpha, ratios[x])
        counts["unweighted"] += score <= conformal_quantile(scores, alpha)
    return {
        "simulated": True, "seed": seed, "trials": trials, "n": n, "alpha": alpha,
        **{name: {"coverage": count / trials,
                  "monte_carlo_se": math.sqrt((count / trials) * (1 - count / trials) / trials)}
           for name, count in counts.items()},
    }


if __name__ == "__main__":
    print(json.dumps(simulate(), indent=2))
