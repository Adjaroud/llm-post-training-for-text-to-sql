"""Reproducible metrics and crash-safe append/resume for the M0 journal."""
import json
import os
import random
from collections import Counter, defaultdict
from statistics import mean

from sqlforge.sprint02_data import canon

STATUSES = (
    "correct", "mismatch", "format_error", "multiple_statements", "denied", "syntax_error",
    "unknown_column", "unknown_table", "timeout", "row_limit", "result_memory_limit",
    "sqlite_limit", "sql_length_limit", "invalid_compound_order", "sqlite_error",
    "context_too_long", "output_limit",
)


class RunJournal:
    def __init__(self, path, config_hash, examples):
        self.path = path
        self.config_hash = config_hash
        self.examples = examples
        self.rows = []

    def __enter__(self):
        self.stream = self.path.open("a+b")
        try:
            self.stream.seek(0)
            if os.name == "nt":
                import msvcrt
                msvcrt.locking(self.stream.fileno(), msvcrt.LK_NBLCK, 1)
            else:
                import fcntl
                fcntl.flock(self.stream, fcntl.LOCK_EX | fcntl.LOCK_NB)
            self.load()
        except BaseException:
            self.stream.close()
            raise
        return self

    def __exit__(self, *_):
        self.stream.close()

    def load(self):
        self.stream.seek(0)
        position = 0
        self.rows.clear()
        for line in self.stream:
            if not line.endswith(b"\n"):
                archive = self.path.with_name(f"{self.path.name}.interrupted-{position}")
                if not archive.exists():
                    with archive.open("xb") as file:
                        file.write(line)
                elif archive.read_bytes() != line:
                    raise ValueError("Inconsistent interrupted journal tail")
                self.stream.truncate(position)
                self.stream.flush()
                os.fsync(self.stream.fileno())
                break
            row = json.loads(line)
            self.verify(row)
            self.rows.append(row)
            position += len(line)

    def verify(self, row):
        i = len(self.rows)
        if (
            i >= len(self.examples) or row.get("config_sha256") != self.config_hash
            or row.get("id") != self.examples[i].id or row.get("db_id") != self.examples[i].db_id
            or row.get("status") not in STATUSES or row.get("correct") is not (row["status"] == "correct")
        ):
            raise ValueError("Unexpected M0 row, config digest, or iteration order")

    def append(self, row):
        self.verify(row)
        self.stream.write(canon(row) + b"\n")
        self.stream.flush()
        os.fsync(self.stream.fileno())
        self.rows.append(row)


def quantile(values, q):
    values = sorted(values)
    if not values:
        return None
    position = (len(values) - 1) * q
    index = int(position)
    return values[index] + (values[min(index + 1, len(values) - 1)] - values[index]) * (position - index)


def distribution(values):
    values = list(values)
    if not values:
        return {"n": 0}
    return {"n": len(values), "min": min(values), "median": quantile(values, 0.5),
            "p95": quantile(values, 0.95), "max": max(values), "mean": mean(values)}


def cluster_interval(database_counts, seed=42, draws=10000):
    clusters = list(database_counts)
    generator = random.Random(seed)
    results = []
    for _ in range(draws):
        sample = generator.choices(clusters, k=len(clusters))
        results.append(sum(correct for correct, _ in sample) / sum(n for _, n in sample))
    return {
        "clusters": len(clusters), "draws": draws, "seed": seed,
        "lower": quantile(results, 0.025), "upper": quantile(results, 0.975),
    }


def summarize(rows, examples, raw_count=1108):
    expected = Counter(example.db_id for example in examples)
    grouped = defaultdict(list)
    for row in rows:
        grouped[row["db_id"]].append(row)
    complete = len(rows) == len(examples)
    correct = sum(row["correct"] for row in rows)
    executable_count = sum(row["status"] in {"correct", "mismatch"} for row in rows)
    empty_pairs = [row for row in rows if row["both_empty"]]
    other_count = len(rows) - len(empty_pairs)
    generation = [row for row in rows if row["generation_seconds"] is not None]
    total_gen_seconds = sum(row["generation_seconds"] for row in generation)
    totals = [(sum(row["correct"] for row in grouped[db]), expected[db]) for db in sorted(expected)]
    return {
        "complete": complete, "attempted": len(rows), "expected_scorable": len(examples), "raw_count": raw_count,
        "excluded_references": raw_count - len(examples), "correct": correct,
        "micro_accuracy": correct / len(examples) if complete else None,
        "macro_accuracy": mean(n / k for n, k in totals) if complete else None,
        "raw_count_lower_bound": correct / raw_count if complete else None,
        "reference_coverage": len(examples) / raw_count,
        "cluster_bootstrap_micro_95": cluster_interval(totals) if complete else None,
        "format_parsed": sum(row["parsed"] for row in rows),
        "executable": executable_count,
        "status_counts": {status: sum(row["status"] == status for row in rows) for status in STATUSES},
        "empty_empty": len(empty_pairs), "empty_empty_correct": sum(row["correct"] for row in empty_pairs),
        "excluding_empty_empty": {"denominator": other_count, "correct": correct - sum(row["correct"] for row in empty_pairs)},
        "by_database": {
            db: {"correct": sum(row["correct"] for row in grouped[db]), "attempted": len(grouped[db]),
                 "expected": expected[db], "statuses": dict(Counter(row["status"] for row in grouped[db]))}
            for db in sorted(expected)
        },
        "input_tokens": distribution(row["input_tokens"] for row in rows),
        "output_tokens": distribution(row["output_tokens"] for row in generation),
        "generation_seconds": distribution(row["generation_seconds"] for row in generation),
        "end_to_end_seconds": distribution(row["end_to_end_seconds"] for row in rows),
        "total_generation_seconds": total_gen_seconds,
        "total_end_to_end_seconds": sum(row["end_to_end_seconds"] for row in rows),
        "throughput_tokens_per_second": sum(row["output_tokens"] for row in generation) / total_gen_seconds if generation else None,
        "gpu_peak_allocated_bytes": max((row["gpu_peak_allocated_bytes"] for row in generation), default=None),
        "gpu_peak_reserved_bytes": max((row["gpu_peak_reserved_bytes"] for row in generation), default=None),
        "gpu_free_min_sample_bytes": min((row["gpu_free_sample_bytes"] for row in generation), default=None),
    }
