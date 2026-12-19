"""Versioned, dependency-free execution equality for scoped local SQLite files."""
import multiprocessing
import re
import sqlite3
import sys
import time
from collections import Counter
from contextlib import closing
from dataclasses import dataclass
from pathlib import Path

from sqlforge.audit_sqlite import REFERENCE_FUNCTIONS

VERSION = "sqlite-ex-v1"
DB_ID = re.compile(r"[A-Za-z0-9_]+")
FENCE = re.compile(r"```sql[ \t]*\r?\n(.*?)\r?\n[ \t]*```", re.I | re.S)
FENCE_LINE = re.compile(r"(?m)^[ \t]*```")
WORD = re.compile(r"[A-Za-z_\u0080-\U0010ffff][\w$\u0080-\U0010ffff]*")
FORBIDDEN_START = frozenset("""
    alter analyze attach begin commit create delete detach drop end explain insert pragma
    reindex release replace rollback savepoint update vacuum
""".split())
ASCII_FOLD = str.maketrans("ABCDEFGHIJKLMNOPQRSTUVWXYZ", "abcdefghijklmnopqrstuvwxyz")


def sqlite_name(name):
    return name.translate(ASCII_FOLD)


@dataclass(frozen=True)
class Limits:
    sql_bytes: int = 32768
    value_bytes: int = 1024**2
    result_bytes: int = 32 * 1024**2
    rows: int = 100_000
    columns: int = 128
    expression_depth: int = 100
    compound_selects: int = 32
    vm_instructions: int = 100_000
    sqlite_heap_bytes: int = 192 * 1024**2
    sqlite_seconds: float = 4.0
    wall_seconds: float = 5.0


@dataclass(frozen=True)
class Result:
    arity: int
    rows: list


class SqlFailure(ValueError):
    pass


class WorkerFailure(RuntimeError):
    pass


def scoped_path(root, db_id):
    if not isinstance(db_id, str) or not DB_ID.fullmatch(db_id):
        raise ValueError("Invalid database ID")
    folder = root / db_id
    path = folder / f"{db_id}.sqlite"
    if any(p.is_symlink() or p.is_junction() for p in (folder, path)):
        raise ValueError("Database path is a reparse point")
    if path.resolve(strict=True) != path or not path.is_file():
        raise ValueError("Invalid database path")
    if any(path.with_suffix(path.suffix + suffix).exists() for suffix in ("-wal", "-journal")):
        raise ValueError("SQLite sidecar prevents immutable opening")
    return path


def extract_sql(response, maximum_bytes):
    if not isinstance(response, str) or len(response) > maximum_bytes:
        raise SqlFailure("sql_length_limit" if isinstance(response, str) else "format_error")
    response = response.strip()
    if not response:
        raise SqlFailure("format_error")
    if FENCE_LINE.search(response):
        fenced = FENCE.fullmatch(response)
        if not fenced or FENCE_LINE.search(fenced[1]):
            raise SqlFailure("format_error")
        response = fenced[1].strip()
    return response


def sql_shape(sql, maximum_bytes):
    """Validate the statement envelope and detect ORDER BY at nesting depth zero."""
    if "\0" in sql:
        raise SqlFailure("format_error")
    try:
        if len(sql.encode("utf-8")) > maximum_bytes:
            raise SqlFailure("sql_length_limit")
    except UnicodeEncodeError:
        raise SqlFailure("format_error") from None
    i = depth = 0
    ended = False
    top = []
    while i < len(sql):
        char = sql[i]
        if char in " \t\r\n\v\f":
            i += 1
            continue
        if sql.startswith("--", i):
            newline = sql.find("\n", i + 2)
            i = len(sql) if newline == -1 else newline + 1
            continue
        if sql.startswith("/*", i):
            close = sql.find("*/", i + 2)
            if close == -1:
                raise SqlFailure("format_error")
            i = close + 2
            continue
        if ended:
            raise SqlFailure("multiple_statements")
        if char == ";":
            if depth:
                raise SqlFailure("syntax_error")
            ended = True
            i += 1
            continue
        if depth == 0:
            token = WORD.match(sql, i)
            top.append(token[0].lower() if token else None)
            if token:
                i = token.end()
                continue
        if char in "'\"`[":
            close = "]" if char == "[" else char
            while True:
                end = sql.find(close, i + 1)
                if end == -1:
                    raise SqlFailure("syntax_error")
                if char == "[" or not sql.startswith(close, end + 1):
                    i = end
                    break
                i = end + 1
        elif char == "(":
            depth += 1
        elif char == ")":
            depth -= 1
            if depth < 0:
                raise SqlFailure("syntax_error")
            if depth == 0:
                top.append(None)
        i += 1
    if depth:
        raise SqlFailure("syntax_error")
    if not top:
        raise SqlFailure("format_error")
    if top[0] in FORBIDDEN_START:
        raise SqlFailure("denied")
    if top[0] not in {"select", "with", "values"}:
        raise SqlFailure("format_error")
    return any(left == "order" and right == "by" for left, right in zip(top, top[1:]))


def result_equal(reference, prediction, *, ordered):
    if reference.arity != prediction.arity or len(reference.rows) != len(prediction.rows):
        return False
    if ordered:
        return reference.rows == prediction.rows
    return Counter(reference.rows) == Counter(prediction.rows)


def open_database(path, limits):
    database = sqlite3.connect(path.as_uri() + "?mode=ro&immutable=1", uri=True, timeout=0.1)
    try:
        database.setconfig(sqlite3.SQLITE_DBCONFIG_TRUSTED_SCHEMA, False)
        database.setconfig(sqlite3.SQLITE_DBCONFIG_DEFENSIVE, True)
        database.setconfig(sqlite3.SQLITE_DBCONFIG_ENABLE_LOAD_EXTENSION, False)
        database.execute("PRAGMA query_only=ON")
        database.execute("PRAGMA temp_store=MEMORY")
        database.execute("PRAGMA cache_size=-4096")
        for key, bound in (
            (sqlite3.SQLITE_LIMIT_LENGTH, limits.value_bytes),
            (sqlite3.SQLITE_LIMIT_SQL_LENGTH, limits.sql_bytes),
            (sqlite3.SQLITE_LIMIT_COLUMN, limits.columns),
            (sqlite3.SQLITE_LIMIT_EXPR_DEPTH, limits.expression_depth),
            (sqlite3.SQLITE_LIMIT_COMPOUND_SELECT, limits.compound_selects),
            (sqlite3.SQLITE_LIMIT_VDBE_OP, limits.vm_instructions),
            (sqlite3.SQLITE_LIMIT_FUNCTION_ARG, 64),
            (sqlite3.SQLITE_LIMIT_ATTACHED, 0),
            (sqlite3.SQLITE_LIMIT_LIKE_PATTERN_LENGTH, 4096),
            (sqlite3.SQLITE_LIMIT_VARIABLE_NUMBER, 0),
        ):
            database.setlimit(key, bound)
        tables = {
            sqlite_name(name) for schema, name, kind, *_ in database.execute("PRAGMA table_list")
            if schema == "main" and kind in {"table", "view"}
            and (not name.lower().startswith("sqlite_") or name.lower() == "sqlite_sequence")
        }
        # A tagged TEXT value stays distinct from a BLOB even for non-UTF-8 SQLite text.
        database.text_factory = lambda value: ("text", value)

        def authorizer(action, arg1, arg2, schema, _source):
            permitted = (
                action in (sqlite3.SQLITE_SELECT, sqlite3.SQLITE_RECURSIVE)
                or (action == sqlite3.SQLITE_READ and arg1 is not None and sqlite_name(arg1) in tables
                    and (schema == "main" or (schema is None and arg2 == "")))
                or (action == sqlite3.SQLITE_FUNCTION and arg2 is not None
                    and arg2.lower() in REFERENCE_FUNCTIONS)
            )
            return sqlite3.SQLITE_OK if permitted else sqlite3.SQLITE_DENY

        database.set_authorizer(authorizer)
        return database
    except BaseException:
        database.close()
        raise


def classify(error):
    name = getattr(error, "sqlite_errorname", "")
    message = str(error).lower()
    if name == "SQLITE_INTERRUPT":
        return "timeout"
    if name == "SQLITE_AUTH" or any(word in message for word in ("not authorized", "prohibited", "unsafe use")):
        return "denied"
    if "no such table" in message:
        return "unknown_table"
    if "no such column" in message or "ambiguous column" in message:
        return "unknown_column"
    if "order by" in message and "should come after" in message:
        return "invalid_compound_order"
    if name in {"SQLITE_TOOBIG", "SQLITE_NOMEM"} or any(
        word in message for word in ("too many", "tree is too large", "string or blob too big")
    ):
        return "sqlite_limit"
    if isinstance(error, sqlite3.ProgrammingError) and "one statement" in message:
        return "multiple_statements"
    if any(word in message for word in ("syntax error", "incomplete input", "unrecognized token")):
        return "syntax_error"
    if name.startswith(("SQLITE_IOERR", "SQLITE_CANTOPEN", "SQLITE_CORRUPT", "SQLITE_NOTADB")):
        raise WorkerFailure("SQLite infrastructure error")
    return "sqlite_error"


def execute(path, sql, limits):
    ordered = sql_shape(sql, limits.sql_bytes)
    with closing(open_database(path, limits)) as database:
        deadline = time.monotonic() + limits.sqlite_seconds
        database.set_progress_handler(lambda: time.monotonic() >= deadline, 1000)
        try:
            with closing(database.execute(sql)) as cursor:
                if cursor.description is None:
                    raise SqlFailure("denied")
                rows = []
                volume = sys.getsizeof(rows)
                for row in cursor:
                    if len(rows) >= limits.rows:
                        raise SqlFailure("row_limit")
                    volume += 16 + sys.getsizeof(row)
                    for value in row:
                        volume += sys.getsizeof(value)
                        if isinstance(value, tuple):
                            volume += sys.getsizeof(value[1])
                    if volume > limits.result_bytes:
                        raise SqlFailure("result_memory_limit")
                    rows.append(row)
                return Result(len(cursor.description), rows), ordered
        except MemoryError:
            raise SqlFailure("sqlite_limit") from None
        except sqlite3.Error as error:
            raise SqlFailure(classify(error)) from None


def worker(connection, root, allowed, limits):
    saved = None
    with connection:
        with closing(sqlite3.connect(":memory:")) as setup:
            if setup.execute(f"PRAGMA hard_heap_limit={limits.sqlite_heap_bytes}").fetchone()[0] <= 0:
                connection.send(("worker_error",))
                return
        connection.send(("ready",))
        while True:
            try:
                operation, db, sql = connection.recv()
            except EOFError:
                return
            try:
                if db not in allowed:
                    raise WorkerFailure("Database outside worker scope")
                if operation == "reference":
                    saved = None
                    result, ordered = execute(scoped_path(root, db), sql, limits)
                    saved = db, result, ordered
                    reply = ("ok",)
                elif operation == "prediction" and saved is not None and saved[0] == db:
                    _, gold, ordered = saved
                    saved = None
                    result, _ = execute(scoped_path(root, db), sql, limits)
                    correct = result_equal(gold, result, ordered=ordered)
                    reply = ("correct" if correct else "mismatch", not gold.rows and not result.rows)
                else:
                    raise WorkerFailure("Unexpected worker request")
            except SqlFailure as error:
                reply = (str(error),)
            except (OSError, sqlite3.Error, ValueError, WorkerFailure):
                reply = ("worker_error",)
            connection.send(reply)


class Sandbox:
    """One spawned, killable SQLite worker; only small status messages return to the parent."""

    def __init__(self, root, allowed, limits=Limits()):
        self.root = Path(root).resolve(strict=True)
        self.allowed = frozenset(allowed)
        self.limits = limits
        self.process = self.pipe = None

    def __enter__(self):
        return self

    def __exit__(self, *_):
        self.close()

    def start(self):
        ctx = multiprocessing.get_context("spawn")
        self.pipe, child = ctx.Pipe()
        self.process = ctx.Process(target=worker, args=(child, self.root, self.allowed, self.limits), daemon=True)
        try:
            self.process.start()
        finally:
            child.close()
        if self._receive(15.0) != ("ready",):
            self.close()
            raise WorkerFailure("SQLite worker startup failed")

    def close(self):
        if self.pipe is not None:
            self.pipe.close()
            self.pipe = None
        if self.process is not None:
            if self.process.pid is not None:
                self.process.join(0.1)
                if self.process.is_alive():
                    self.process.kill()
                    self.process.join(3.0)
            self.process.close()
            self.process = None

    def _receive(self, timeout):
        try:
            if self.pipe.poll(timeout):
                return self.pipe.recv()
        except (OSError, EOFError):
            self.close()
            raise WorkerFailure("SQLite worker disconnected") from None
        self.close()
        return ("timeout",)

    def request(self, operation, db, sql):
        if db not in self.allowed:
            raise ValueError("Database outside allowed scope")
        if self.process is None:
            self.start()
        try:
            self.pipe.send((operation, db, sql))
        except (OSError, EOFError):
            self.close()
            raise WorkerFailure("SQLite worker request failed") from None
        reply = self._receive(self.limits.wall_seconds)
        if reply == ("worker_error",):
            self.close()
            raise WorkerFailure("SQLite worker could not safely execute request")
        return reply

    def reference(self, db, sql):
        try:
            sql_shape(sql, self.limits.sql_bytes)
        except SqlFailure as error:
            return str(error)
        return self.request("reference", db, sql)[0]

    def score(self, db, gold, prediction):
        status = self.reference(db, gold)
        if status != "ok":
            raise WorkerFailure(f"Frozen gold no longer scorable ({status})")
        try:
            sql = extract_sql(prediction, self.limits.sql_bytes)
            sql_shape(sql, self.limits.sql_bytes)
        except SqlFailure as error:
            return str(error), False, False
        reply = self.request("prediction", db, sql)
        return reply[0], True, reply[1] if len(reply) > 1 else False
