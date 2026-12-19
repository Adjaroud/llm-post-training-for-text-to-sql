"""Audit Spider locally without exporting examples, SQL or database contents."""
import argparse
import hashlib
import json
import re
import sqlite3
import unicodedata
from collections import Counter, defaultdict
from itertools import combinations
from pathlib import Path

from sqlforge.audit_sqlite import inspect_database, logical_digest

VALIDATION_FRACTION = 0.15
PROXIMITY_MIN_JACCARD = 0.85
UNFILTERED_COUNT = re.compile(r'\s*select\s+count\s*\(\s*\*\s*\)\s+from\s+(?:"[^"]+"|\w+)\s*;?\s*', re.I)


def sha256(path):
    digest = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()

def load_records(path, *, training):
    rows = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(rows, list) or not rows:
        raise ValueError(f"{path.name}: expected non-empty list")
    for row in rows:
        if not isinstance(row, dict):
            raise ValueError("Invalid record")
        db = row.get("db_id")
        if not isinstance(db, str) or not re.fullmatch(r"[A-Za-z0-9_]+", db):
            raise ValueError("Invalid database identifier")
        if training:
            for field in ("question", "query"):
                if not isinstance(row.get(field), str) or not row[field].strip():
                    raise ValueError(f"Missing training field {field}")
    return rows

def split_ids(ids, seed=42, fraction=VALIDATION_FRACTION):
    ids = sorted(set(ids))
    if len(ids) < 2 or not 0 < fraction < 1:
        raise ValueError("Require at least two databases and fraction in (0,1)")
    ranked = sorted(ids, key=lambda x: (hashlib.sha256(f"{seed}:{x}".encode()).hexdigest(), x))
    n = max(1, min(len(ids)-1, round(len(ids)*fraction)))
    return sorted(ranked[n:]), sorted(ranked[:n])


def identical_groups(fingerprints, groups):
    by_hash = defaultdict(list)
    for db, digest in fingerprints.items():
        by_hash[digest].append(db)
    return [
        {"db_ids": sorted(ids), "groups": sorted({groups[db] for db in ids}), "sha256": digest}
        for digest, ids in sorted(by_hash.items()) if len(ids) > 1
    ]


def normalize_question(question):
    return tuple(re.findall(r"[^\W_]+", unicodedata.normalize("NFKC", question).casefold()))


def question_proximity(records_by_db, fit, validation):
    # Index fit token sets by length, ignoring candidates that cannot reach the threshold.
    by_size = defaultdict(list)
    for db in fit:
        for record in records_by_db[db]:
            tokens = normalize_question(record["question"])
            query = " ".join(record["query"].split())
            by_size[len(set(tokens))].append((tokens, set(tokens), db, query))
    pairs = Counter()
    context = Counter()
    pairs_of_databases = defaultdict(Counter)
    validation_with_match = 0
    for db in validation:
        for record in records_by_db[db]:
            tokens = normalize_question(record["question"])
            words = set(tokens)
            matched = False
            for size, rows in by_size.items():
                if max(size, len(words)) and min(size, len(words)) / max(size, len(words)) < PROXIMITY_MIN_JACCARD:
                    continue
                for other_tokens, other_words, fit_db, other_query in rows:
                    shared = len(words & other_words)
                    union = len(words) + size - shared
                    if not union or shared / union < PROXIMITY_MIN_JACCARD:
                        continue
                    label = "exact_normalized" if tokens == other_tokens else "other_high_jaccard"
                    matched = True
                    pairs[label] += 1
                    pairs_of_databases[fit_db, db][label] += 1
                    query = " ".join(record["query"].split())
                    if UNFILTERED_COUNT.fullmatch(query) and UNFILTERED_COUNT.fullmatch(other_query):
                        context["both_unfiltered_single_table_counts"] += 1
                    if query == other_query:
                        context["same_whitespace_normalized_reference_sql"] += 1
            validation_with_match += matched
    return {
        "threshold": PROXIMITY_MIN_JACCARD,
        "example_pairs": dict(pairs),
        "pair_context_counts": dict(context),
        "validation_examples_with_a_match": validation_with_match,
        "by_database_pair": [
            {"fit_db_id": fit_db, "validation_db_id": validation_db, **counts}
            for (fit_db, validation_db), counts in sorted(pairs_of_databases.items())
        ],
    }


def compare_logical_databases(schemas, db_paths, groups):
    by_schema = defaultdict(list)
    for db, schema in schemas.items():
        by_schema[tuple(map(frozenset, schema[:2]))].append(db)
    candidates = []
    fingerprints, unreadable = {}, {}
    for ids in by_schema.values():
        if len(ids) < 2:
            continue
        candidates.extend(sorted(pair) for pair in combinations(ids, 2))
        for db in ids:
            try:
                fingerprints[db] = logical_digest(db_paths[db], schemas[db])
            except (sqlite3.Error, UnicodeError, ValueError) as error:
                unreadable[db] = getattr(error, "sqlite_errorname", type(error).__name__)
    return {
        "scope": "fit_and_validation_with_equal_sqlite_table_and_column_sets",
        "same_schema_pairs": sorted(candidates),
        "read_errors": unreadable,
        "equal_logical_fingerprints": identical_groups(fingerprints, groups),
    }


def audit(root, seed=42):
    root = Path(root)
    paths = {name: root/name for name in ("train_spider.json", "dev.json", "tables.json")}
    train = load_records(paths["train_spider.json"], training=True)
    final = load_records(paths["dev.json"], training=False)
    counts = Counter(r["db_id"] for r in train)
    final_counts = Counter(r["db_id"] for r in final)
    if counts.keys() & final_counts.keys():
        raise ValueError("Official train/dev database overlap")
    schemas = load_records(paths["tables.json"], training=False)
    metadata = {row["db_id"]: row for row in schemas}
    if len(schemas) != len(metadata):
        raise ValueError("Duplicate schema IDs")
    all_ids = sorted(counts.keys() | final_counts.keys())
    if not set(all_ids) <= metadata.keys():
        raise ValueError("Missing schemas")
    database_hashes, db_paths = {}, {}
    for db in all_ids:
        path = root/"database"/db/f"{db}.sqlite"
        if not path.is_file() or path.stat().st_size == 0:
            raise ValueError(f"Missing or empty database: {db}")
        db_paths[db] = path
        database_hashes[db] = sha256(path)
    fit, val = split_ids(counts, seed)
    groups = {db: name for name, ids in (
        ("fit", fit), ("validation", val), ("final_holdout", final_counts)
    ) for db in ids}
    records_by_db = defaultdict(list)
    for row in train:
        records_by_db[row["db_id"]].append(row)
    actual_schemas, findings, reference_findings = {}, {}, {}
    reference_totals = {"fit": Counter(), "validation": Counter()}
    for db in sorted(counts):
        actual, problems, references = inspect_database(db_paths[db], metadata[db], records_by_db[db])
        if actual is not None:
            actual_schemas[db] = actual
        if problems:
            findings[db] = problems
        reference_totals[groups[db]].update(references)
        errors = {key: count for key, count in references.items() if key != "ok" and count}
        if errors:
            reference_findings[db] = errors
    duplicates = len(train) - len({(r["db_id"], " ".join(r["question"].split()).casefold(),
                                  " ".join(r["query"].split())) for r in train})
    return {
        "protocol": "spider-train-only-v0.1", "seed": seed,
        "internal_validation_fraction_by_db": VALIDATION_FRACTION,
        "source_sha256": {name: sha256(path) for name, path in paths.items()},
        "database_sha256": database_hashes,
        "database_directory_sqlite_count": sum(1 for path in (root/"database").glob("*/*.sqlite") if path.is_file()),
        "schema_id_count": len(metadata),
        "unassigned_schema_id_count": len(metadata.keys() - groups.keys()),
        "identical_database_files": {
            "pair_counts_by_group": {
                f"{left}:{right}": len(left_ids) * len(right_ids)
                for (left, left_ids), (right, right_ids) in combinations(
                    [("fit", fit), ("validation", val), ("final_holdout", final_counts)], 2
                )
            },
            "equal_sha256": identical_groups(database_hashes, groups),
        },
        "fit": {"db_ids": fit, "examples": sum(counts[d] for d in fit)},
        "validation": {"db_ids": val, "examples": sum(counts[d] for d in val)},
        "final_holdout": {"db_ids": sorted(final_counts), "examples": len(final)},
        "training_normalized_duplicate_count": duplicates,
        "sqlite_training_databases_with_readable_schema": len(actual_schemas),
        "sqlite_and_metadata_findings_by_training_db": findings,
        "training_reference_sql": {
            "counts_by_group": reference_totals,
            "errors_by_db": reference_findings,
        },
        "logical_duplicate_candidates": compare_logical_databases(actual_schemas, db_paths, groups),
        "fit_validation_question_proximity": question_proximity(records_by_db, fit, val),
        "train_others_used": False,
        "limitations": [
            "Official development data checked only for IDs, counts, existence and hashes.",
            "Reference execution checks readability, not semantic correctness.",
            "Database identity split does not establish absence of pretraining contamination.",
        ],
    }

def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    report = audit(args.root, args.seed)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("x", encoding="utf-8") as f:
        json.dump(report, f, indent=2, sort_keys=True)
        f.write("\n")
    print(f"Audit saved: fit={report['fit']['examples']}, val={report['validation']['examples']}, final={report['final_holdout']['examples']}")

if __name__ == "__main__":
    main()
