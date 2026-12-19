"""Read-only checks on the Spider training databases and their gold references."""
import hashlib
import re
import sqlite3
import time
from collections import Counter
from contextlib import closing

REFERENCE_TIMEOUT_SECONDS = 5
REFERENCE_ROW_LIMIT = 100_000
REFERENCE_FUNCTIONS = frozenset("""
    abs avg cast ceil ceiling coalesce concat count date datetime floor glob group_concat
    ifnull iif instr julianday length like lower ltrim max min mod nullif printf replace round
    rtrim strftime substr substring sum time total trim typeof unixepoch upper
    row_number rank dense_rank lag lead first_value last_value
""".split())


def connect_readonly(path):
    connection = sqlite3.connect(path.resolve().as_uri() + "?mode=ro&immutable=1", uri=True)
    connection.setconfig(sqlite3.SQLITE_DBCONFIG_TRUSTED_SCHEMA, False)
    return connection


def expected_schema(record):
    """Validate metadata relationships before comparing against SQLite."""
    tables = [record[k] for k in ("table_names_original", "table_names")]
    columns = [record[k] for k in ("column_names_original", "column_names")]
    types = record["column_types"]
    if any(not isinstance(seq, list) for seq in (*tables, *columns, types)):
        raise ValueError("metadata arrays")
    if not tables[0] or len(tables[0]) != len(tables[1]):
        raise ValueError("table array lengths")
    if any(not isinstance(label, str) or not label.strip() for seq in tables for label in seq):
        raise ValueError("invalid table name")
    if len(columns[0]) != len(columns[1]) or len(columns[0]) != len(types):
        raise ValueError("column array lengths")

    def valid_columns(seq):
        return seq[:1] == [[-1, "*"]] and all(
            isinstance(item, list) and len(item) == 2 and type(item[0]) is int
            and 0 <= item[0] < len(tables[0]) and isinstance(item[1], str) and item[1].strip()
            for item in seq[1:]
        )

    if not all(valid_columns(seq) for seq in columns):
        raise ValueError("invalid column or table index")
    if [i for i, _ in columns[0]] != [i for i, _ in columns[1]]:
        raise ValueError("inconsistent table indices")
    if any(t not in ("text", "number", "time", "boolean", "others") for t in types):
        raise ValueError("invalid column type label")

    table_names = [name.casefold() for name in tables[0]]
    refs = [None] + [(table_names[i], name.casefold()) for i, name in columns[0][1:]]
    if len(set(table_names)) != len(table_names) or len(set(refs)) != len(refs):
        raise ValueError("duplicate table or column in metadata")

    def key_index(index):
        return type(index) is int and 0 < index < len(refs)

    pks, fks = record["primary_keys"], record["foreign_keys"]
    if not isinstance(pks, list) or not all(key_index(i) for i in pks):
        raise ValueError("invalid primary key index")
    if not isinstance(fks, list) or not all(
        isinstance(pair, list) and len(pair) == 2 and all(key_index(i) for i in pair)
        for pair in fks
    ):
        raise ValueError("invalid foreign key index")
    pk_set = {refs[i] for i in pks}
    fk_set = {(refs[src], refs[dst]) for src, dst in fks}
    duplicate_keys = {
        "duplicate_metadata_primary_keys": len(pks) - len(pk_set),
        "duplicate_metadata_foreign_keys": len(fks) - len(fk_set),
    }
    return (set(table_names), set(refs[1:]), pk_set, fk_set), {
        key: count for key, count in duplicate_keys.items() if count
    }


def sqlite_objects(connection, annotated_tables):
    return {
        name.casefold(): name
        for (name,) in connection.execute("SELECT name FROM sqlite_schema WHERE type IN ('table', 'view')")
        if not name.lower().startswith("sqlite_") or name.casefold() in annotated_tables
    }


def sqlite_schema(connection, annotated_tables):
    tables = sqlite_objects(connection, annotated_tables)
    columns, primary, foreign = set(), set(), set()
    ordered_pks = {}
    sqlite_foreign_rows = {}
    for key, name in tables.items():
        info = connection.execute('SELECT name, pk FROM pragma_table_info(?)', (name,)).fetchall()
        columns.update((key, col.casefold()) for col, _ in info)
        ordered_pks[key] = [col.casefold() for col, pk in sorted(info, key=lambda row: row[1]) if pk]
        primary.update((key, col) for col in ordered_pks[key])
        sqlite_foreign_rows[key] = connection.execute(
            'SELECT seq, "table", "from", "to" FROM pragma_foreign_key_list(?)', (name,)
        ).fetchall()
    unresolved = 0
    for key, rows in sqlite_foreign_rows.items():
        for seq, target, source_col, target_col in rows:
            target = target.casefold()
            target_pk = ordered_pks.get(target, [])
            if target_col is None and seq < len(target_pk):
                target_col = target_pk[seq]
            src = (key, source_col.casefold())
            dst = (target, target_col.casefold()) if target_col is not None else None
            if src not in columns or dst not in columns:
                unresolved += 1
            else:
                foreign.add((src, dst))
    return (set(tables), columns, primary, foreign), unresolved


def reference_authorizer(action, _arg1, arg2, database, _trigger):
    allowed = (
        action in (sqlite3.SQLITE_SELECT, sqlite3.SQLITE_RECURSIVE)
        # SQLite reports an empty column and no database for main-table COUNT(*) reads.
        or (action == sqlite3.SQLITE_READ and (database == "main" or (database is None and arg2 == "")))
        or (action == sqlite3.SQLITE_FUNCTION and arg2.casefold() in REFERENCE_FUNCTIONS)
    )
    return sqlite3.SQLITE_OK if allowed else sqlite3.SQLITE_DENY


def check_reference(connection, query):
    deadline = time.monotonic() + REFERENCE_TIMEOUT_SECONDS
    connection.set_progress_handler(lambda: time.monotonic() >= deadline, 2000)
    try:
        with closing(connection.execute(query)) as cursor:
            if cursor.description is None:
                return "no_result_columns"
            for index, _ in enumerate(cursor):
                if index >= REFERENCE_ROW_LIMIT:
                    return "row_limit"
        return "ok"
    except sqlite3.Error as error:
        message = str(error).casefold()
        for marker, category in (
            ("no such column", "unknown_column"), ("no such table", "unknown_table"),
            ("ambiguous column", "ambiguous_column"), ("syntax error", "syntax_error"),
            ("order by term", "invalid_order_by"),
            ("not authorized", "denied_operation_or_function"),
        ):
            if marker in message:
                return category
        return getattr(error, "sqlite_errorname", "sqlite_error")
    finally:
        connection.set_progress_handler(None, 0)


def inspect_database(path, metadata, records):
    findings = {}
    actual = None
    references = Counter()
    try:
        expected, metadata_findings = expected_schema(metadata)
        findings.update(metadata_findings)
    except (ValueError, KeyError) as error:
        findings["invalid_metadata"] = str(error)
        expected = None

    try:
        with closing(connect_readonly(path)) as connection:
            if connection.execute("PRAGMA quick_check(1)").fetchall() != [("ok",)]:
                findings["sqlite_quick_check_failed"] = True
            annotated_tables = expected[0] if expected is not None else set()
            actual, unresolved = sqlite_schema(connection, annotated_tables)
            annotated_internal = actual[0] & {table for table in annotated_tables if table.startswith("sqlite_")}
            if annotated_internal:
                findings["annotated_internal_sqlite_tables"] = len(annotated_internal)
            if unresolved:
                findings["unresolved_sqlite_foreign_key_columns"] = unresolved
            if expected is not None:
                for label, meta, physical in zip(
                    ("tables", "columns", "primary_key_columns", "foreign_key_edges"),
                    expected, actual,
                ):
                    if label == "foreign_key_edges":
                        reversed_edges = {edge for edge in meta - physical if edge[::-1] in physical - meta}
                        if reversed_edges:
                            findings["foreign_key_direction_reversed"] = len(reversed_edges)
                            meta = meta - reversed_edges
                            physical = physical - {edge[::-1] for edge in reversed_edges}
                    if meta - physical:
                        findings[f"{label}_only_in_metadata"] = len(meta - physical)
                    if physical - meta:
                        findings[f"{label}_only_in_sqlite"] = len(physical - meta)
                        if label == "primary_key_columns":
                            sizes = Counter(table for table, _ in physical)
                            composite = sum(sizes[table] > 1 for table, _ in physical - meta)
                            if composite:
                                findings["omitted_columns_in_composite_primary_keys"] = composite
            connection.text_factory = bytes
            connection.set_authorizer(reference_authorizer)
            references.update(check_reference(connection, row["query"]) for row in records)
    except (sqlite3.Error, UnicodeError) as error:
        findings["sqlite_read_error"] = getattr(error, "sqlite_errorname", type(error).__name__)
    references["not_checked"] = len(records) - references.total()
    return actual, findings, references


def logical_digest(path, schema):
    """Hash named rows independently of physical page layout and row order."""
    tables, columns, _, _ = schema
    digest = hashlib.sha256(repr([sorted(group) for group in schema]).encode())
    with closing(connect_readonly(path)) as connection:
        object_names = sqlite_objects(connection, tables)
        for table in sorted(tables):
            name = object_names[table]
            connection.text_factory = str
            column_names = {
                col.casefold(): col
                for (col,) in connection.execute("SELECT name FROM pragma_table_info(?)", (name,))
            }
            names = [column_names[col] for col in sorted(col for tab, col in columns if tab == table)]
            if not names:
                raise ValueError("Table without visible columns")
            quoted_columns = ",".join(quote_identifier(name) for name in names)
            query = f"SELECT {quoted_columns} FROM {quote_identifier(name)}"
            connection.text_factory = lambda value: ("text", value)
            hashes = sorted(hashlib.sha256(repr(row).encode()).digest() for row in connection.execute(query))
            digest.update(len(hashes).to_bytes(8, "big"))
            for row_hash in hashes:
                digest.update(row_hash)
    return digest.hexdigest()


def quote_identifier(value):
    return '"' + value.replace('"', '""') + '"'
