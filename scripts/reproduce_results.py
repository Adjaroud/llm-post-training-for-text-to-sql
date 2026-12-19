"""Reproduce the sealed primary analysis from anonymous database totals."""
import hashlib
import json
import math
import random
import sys
from pathlib import Path
from statistics import mean

ROOT = Path(__file__).resolve().parents[1]
GROUP_COUNT = 20
CASE_COUNT = 1034
DRAWS = 10_000
SEED = 42
ABS_TOL = 1e-12


def decode(raw):
    def unique(pairs):
        fields = dict(pairs)
        if len(fields) != len(pairs):
            raise ValueError("Duplicate JSON key")
        return fields

    def nonfinite(_):
        raise ValueError("Non-finite JSON value")

    return json.loads(raw, object_pairs_hook=unique, parse_constant=nonfinite)


def percentile(sorted_values, q):
    position = (len(sorted_values) - 1) * q
    left = int(position)
    right = min(left + 1, len(sorted_values) - 1)
    return sorted_values[left] + (sorted_values[right] - sorted_values[left]) * (position - left)


def analyze(groups):
    if not isinstance(groups, list) or len(groups) != GROUP_COUNT:
        raise ValueError("Exactly 20 ordered groups are required")
    keys = {"group", "n", "m0_correct", "m1_correct", "gains", "losses"}
    counts = dict(both_correct=0, gains=0, losses=0, both_incorrect=0)
    n_total, before, after = 0, 0, 0
    clusters = []
    for i, g in enumerate(groups, 1):
        if not isinstance(g, dict) or set(g) != keys or g["group"] != f"group_{i:02}":
            raise ValueError("Unexpected group schema or order")
        if any(type(g[k]) is not int or g[k] < 0 for k in keys - {"group"}):
            raise ValueError("Group counts must be nonnegative integers")
        n, a, b, gain, loss = (g[k] for k in ("n", "m0_correct", "m1_correct", "gains", "losses"))
        both = a - loss
        neither = n - both - gain - loss
        if n == 0 or both < 0 or neither < 0 or both != b - gain:
            raise ValueError("Inconsistent paired cells or group denominator")
        counts["both_correct"] += both
        counts["both_incorrect"] += neither
        counts["gains"] += gain
        counts["losses"] += loss
        n_total += n
        before += a
        after += b
        clusters.append((b - a, n))
    if n_total != CASE_COUNT:
        raise ValueError("The fixed population must contain 1034 cases")
    rng = random.Random(SEED)
    micro_samples, macro_samples = [], []
    for _ in range(DRAWS):
        drawn = [clusters[int(rng.random() * GROUP_COUNT)] for _ in clusters]
        micro_samples.append(sum(d for d, _ in drawn) / sum(n for _, n in drawn))
        macro_samples.append(mean(d / n for d, n in drawn))
    intervals = {}
    for label, series in (("micro", micro_samples), ("macro", macro_samples)):
        series.sort()
        intervals[label] = {"lower": percentile(series, 0.025), "upper": percentile(series, 0.975)}
    delta = (after - before) / n_total
    low, high = intervals["micro"]["lower"], intervals["micro"]["upper"]
    label = "positive" if delta > 0 and low > 0 else (
        "regression" if delta < 0 and high < 0 else "inconclusive"
    )
    return {
        "n": n_total,
        "models": {
            "M0": {"correct": before, "micro": before / n_total,
                   "macro": mean(g["m0_correct"] / g["n"] for g in groups)},
            "M1": {"correct": after, "micro": after / n_total,
                   "macro": mean(g["m1_correct"] / g["n"] for g in groups)},
        },
        "H1": {
            "micro_delta": delta,
            "macro_delta": mean(d / n for d, n in clusters),
            "pair_counts": counts,
            "interval": {**intervals, "draws": DRAWS, "seed": SEED, "clusters": GROUP_COUNT},
            "interpretation": label,
            "group_directions": {"increase": sum(d > 0 for d, _ in clusters),
                                 "decrease": sum(d < 0 for d, _ in clusters),
                                 "tie": sum(d == 0 for d, _ in clusters)},
        },
    }


def check(actual, expected, path="primary"):
    if isinstance(actual, dict):
        if not isinstance(expected, dict) or actual.keys() != expected.keys():
            raise ValueError(f"Result schema mismatch at {path}")
        for key in actual:
            check(actual[key], expected[key], f"{path}.{key}")
    elif isinstance(actual, float):
        if type(expected) not in (int, float) or not math.isclose(actual, expected, rel_tol=0, abs_tol=ABS_TOL):
            raise ValueError(f"Statistic mismatch at {path}")
    elif type(actual) is not type(expected) or actual != expected:
        raise ValueError(f"Value mismatch at {path}")


def verify_artifacts(summary_bytes, group_bytes):
    summary = decode(summary_bytes)
    if (not isinstance(summary, dict) or summary.get("schema_version") != 1
            or summary.get("score") != "sqlite-ex-v1"
            or summary.get("paired_groups_sha256") != hashlib.sha256(group_bytes).hexdigest()):
        raise ValueError("Summary scope or paired group fingerprint mismatch")
    groups = decode(group_bytes)
    actual = analyze(groups)
    check(actual, summary["primary"])
    return actual


def main():
    if len(sys.argv) != 1:
        print("Usage: python scripts/reproduce_results.py", file=sys.stderr)
        return 2
    try:
        result = verify_artifacts((ROOT / "results/summary.json").read_bytes(),
                                  (ROOT / "results/paired-groups.json").read_bytes())
    except (OSError, ValueError, KeyError) as error:
        print(f"Verification failed: {error}", file=sys.stderr)
        return 1
    for key, m in result["models"].items():
        print(f"{key}  {m['correct']}/{result['n']}  micro {m['micro']:.2%}  macro {m['macro']:.2%}")
    h = result["H1"]
    for kind in ("micro", "macro"):
        ci = h["interval"][kind]
        print(f"H1 {kind}  {100*h[kind+'_delta']:+.2f} pp  "
              f"(95% database-bootstrap CI {100*ci['lower']:+.2f} to {100*ci['upper']:+.2f})")
    pair, groups = h["pair_counts"], h["group_directions"]
    print(f"Paired cells: {pair['both_correct']} both correct, {pair['gains']} gains, "
          f"{pair['losses']} losses, {pair['both_incorrect']} both incorrect")
    print(f"Database directions: {groups['increase']} increase, {groups['decrease']} decrease, {groups['tie']} tie")
    print(f"Verified on CPU ({h['interpretation']}). No inference or evaluation was run.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
