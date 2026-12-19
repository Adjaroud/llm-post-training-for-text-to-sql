# Public view v1 of sqlforge/sprint02_data.py. The private preflight entry point fails closed.
"""Use the reviewed S01 split with physical SQLite schemas and stable example IDs."""
import argparse
import hashlib
import json
import sqlite3
from collections import Counter, defaultdict
from contextlib import closing
from dataclasses import asdict, dataclass
from datetime import datetime
from pathlib import Path
from zipfile import ZipFile

from sqlforge.audit import load_records, sha256
from sqlforge.audit_sqlite import quote_identifier
from sqlforge.scorer import Limits, Sandbox, VERSION, scoped_path, sqlite_name

ROOT = Path("data/spider/spider_data")
OUTPUT = Path("outputs/sprint02")
SCHEMA_VERSION = "sqlite-physical-annotated-v1"
S01_ARCHIVE_SHA = "0fb18264e95fc3f3d4c0f693821dd3394d2ca4576b74fdc0cd5f7c6bb4e694c4"
S01_AUDIT_SHA = "569616c813d856a5147e214178669dfe7347dd93e107d6c1b0fc204ae195d9dc"
PARTITIONS = {"fit": (119, 5892), "validation": (21, 1108), "final_holdout": (20, 1034)}
SYSTEM_PROMPT = (
    "You translate English questions into SQLite SQL. Use only the database schema provided. "
    "Return exactly one SQLite SELECT query and no explanation, comments, or Markdown fences."
)
USER_TEMPLATE = "SQLite schema:\n{schema}\n\nQuestion: {question}\n\nSQL:"


@dataclass(frozen=True)
class Example:
    index: int
    db_id: str
    record_sha256: str
    group: str
    question: str
    gold: str

    @property
    def id(self):
        return f"{self.index}:{self.db_id}:{self.record_sha256}"

    def identity(self):
        return {"id": self.id, "index": self.index, "db_id": self.db_id, "record_sha256": self.record_sha256}


def load_json(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def write_json(path, value):
    with Path(path).open("x", encoding="utf-8", newline="\n") as file:
        json.dump(value, file, ensure_ascii=False, sort_keys=True, indent=2, allow_nan=False)
        file.write("\n")


def canon(value):
    return json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(",", ":"), allow_nan=False).encode("utf-8")


def record_id(index, record, group):
    digest = hashlib.sha256(canon(record)).hexdigest()
    return Example(index, record["db_id"], digest, group, record["question"], record["query"])


def messages(question, schema):
    return [
        {"role": "system", "content": SYSTEM_PROMPT},
        {"role": "user", "content": USER_TEMPLATE.format(schema=schema, question=question)},
    ]


def supervised_fields(example, schema):
    return {"messages": messages(example.question, schema), "completion": example.gold}


def partition_map(audit):
    membership = {}
    for group, (database_count, example_count) in PARTITIONS.items():
        ids = audit[group]["db_ids"]
        if len(set(ids)) != database_count or len(ids) != database_count or audit[group]["examples"] != example_count:
            raise ValueError(f"Unexpected S01 partition count ({group})")
        for db in ids:
            if db in membership:
                raise ValueError("S01 partitions overlap")
            membership[db] = group
    return membership


def load_verified(root=ROOT):
    root = root.resolve(strict=True)
    if sha256(Path("SQLForge_sprint01_review.zip")) != S01_ARCHIVE_SHA:
        raise ValueError("S01 archive digest mismatch")
    audit_path = Path("outputs/sprint01/audit.json")
    s01_report = Path("outputs/sprint01/RAPPORT_SPRINT01.md")
    with ZipFile("SQLForge_sprint01_review.zip") as archive:
        config = json.loads(archive.read("config/split_sprint01.json"))
        if hashlib.sha256(archive.read("RAPPORT_SPRINT01.md")).hexdigest() != sha256(s01_report):
            raise ValueError("S01 report digest mismatch")
    if not sha256(audit_path) == config["audit_manifest_sha256"] == S01_AUDIT_SHA:
        raise ValueError("S01 audit digest mismatch")
    audit = load_json(audit_path)
    membership = partition_map(audit)
    train_groups = {db: group for db, group in membership.items() if group != "final_holdout"}
    for name in ("train_spider.json", "tables.json"):
        if sha256(root / name) != audit["source_sha256"][name]:
            raise ValueError(f"Audited source mismatch ({name})")
    rows = load_records(root / "train_spider.json", training=True)
    examples = []
    for index, row in enumerate(rows):
        group = train_groups.get(row["db_id"])
        if group is None:
            raise ValueError("Train record outside fit/validation")
        examples.append(record_id(index, row, group))
    for group in ("fit", "validation"):
        actual = sum(example.group == group for example in examples)
        if actual != PARTITIONS[group][1]:
            raise ValueError(f"Unexpected training count ({group})")
    if {example.db_id for example in examples} != train_groups.keys():
        raise ValueError("Training IDs mismatch")
    hashes = {db: audit["database_sha256"][db] for db in train_groups}
    verify_databases(root / "database", hashes)
    metadata = {row["db_id"]: row for row in load_json(root / "tables.json") if row["db_id"] in train_groups}
    if metadata.keys() != train_groups.keys():
        raise ValueError("Missing annotated SQLite objects")
    return examples, metadata, hashes


def verify_databases(root, hashes):
    for db, expected in hashes.items():
        if sha256(scoped_path(root, db)) != expected:
            raise ValueError(f"Audited database mismatch ({db})")


def physical_schema(path, annotation):
    with closing(sqlite3.connect(path.as_uri() + "?mode=ro&immutable=1", uri=True)) as connection:
        connection.setconfig(sqlite3.SQLITE_DBCONFIG_TRUSTED_SCHEMA, False)
        connection.execute("PRAGMA query_only=ON")
        physical = {
            sqlite_name(name): (name, kind)
            for name, kind in connection.execute("SELECT name, type FROM main.sqlite_schema WHERE type IN ('table', 'view')")
        }
        selected = {}
        for annotated in annotation:
            name, kind = physical[sqlite_name(annotated)]
            columns = connection.execute(
                "SELECT name, type, pk FROM pragma_table_xinfo(?) WHERE hidden != 1 ORDER BY cid", (name,)
            ).fetchall()
            ordered_pk = [col for col, _, pk in sorted(columns, key=lambda row: row[2]) if pk]
            selected[sqlite_name(name)] = name, kind, columns, ordered_pk
        rendered = []
        stats = Counter()
        for name, kind, columns, ordered_pk in sorted(selected.values(), key=lambda row: sqlite_name(row[0])):
            body = [f"{quote_identifier(col)} {declared or '[no declared type]'}" for col, declared, _ in columns]
            if ordered_pk:
                body.append("PRIMARY KEY (" + ", ".join(map(quote_identifier, ordered_pk)) + ")")
                if len(ordered_pk) > 1:
                    stats["composite_primary_keys"] += 1
            groups = defaultdict(list)
            for key, seq, table, source, target in connection.execute(
                'SELECT id, seq, "table", "from", "to" FROM pragma_foreign_key_list(?) ORDER BY id, seq', (name,)
            ):
                groups[key].append((seq, table, source, target))
            edges = set()
            sources = {sqlite_name(col): col for col, *_ in columns}
            for components in groups.values():
                target_key = sqlite_name(components[0][1])
                if target_key not in selected:
                    stats["unresolved_foreign_keys"] += 1
                    continue
                target_table, _, target_columns, target_pk = selected[target_key]
                targets = {sqlite_name(col): col for col, *_ in target_columns}
                if all(target is None for seq, _, _, target in components) and len(components) == len(target_pk):
                    components = [(seq, table, source, target_pk[seq]) for seq, table, source, _ in components]
                if any(target is None or sqlite_name(target) not in targets or sqlite_name(source) not in sources
                       for _, _, source, target in components):
                    stats["unresolved_foreign_keys"] += 1
                    continue
                edge = (tuple(sources[sqlite_name(source)] for _, _, source, _ in components), target_table,
                        tuple(targets[sqlite_name(target)] for _, _, _, target in components))
                if edge in edges:
                    stats["duplicate_foreign_keys"] += 1
                edges.add(edge)
            for from_cols, target_table, to_cols in sorted(edges):
                stats["foreign_keys"] += 1
                if len(from_cols) > 1:
                    stats["composite_foreign_keys"] += 1
                source_list = ", ".join(map(quote_identifier, from_cols))
                target_list = ", ".join(map(quote_identifier, to_cols))
                body.append(f"FOREIGN KEY ({source_list}) REFERENCES {quote_identifier(target_table)} ({target_list})")
            stats["objects"] += 1
            stats["columns"] += len(columns)
            stats["annotated_internal_objects"] += name.lower().startswith("sqlite_")
            rendered.append(f"{kind.upper()} {quote_identifier(name)} (\n  " + ",\n  ".join(body) + "\n)")
    return "\n\n".join(rendered), dict(stats)


def schemas_for(database_root, metadata):
    schemas, by_database = {}, {}
    for db, row in metadata.items():
        schemas[db], by_database[db] = physical_schema(
            scoped_path(database_root, db), row["table_names_original"]
        )
    return schemas, by_database


def verify_references():
    raise RuntimeError("The private research preflight is unavailable in this candidate")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.parse_args()
    raise SystemExit(verify_references())
