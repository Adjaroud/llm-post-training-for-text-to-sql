"""Run the historical SQLite scorer on a fixed, invented database."""
import sqlite3
import sys
import tempfile
from contextlib import closing
from pathlib import Path

sys.dont_write_bytecode = True
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from sqlforge.scorer import Sandbox

DB = "invented_order_demo"
REFERENCE = "SELECT sku FROM demo_orders WHERE units > 1 ORDER BY sku"
EXAMPLES = {
    "equivalent read": ("SELECT sku FROM demo_orders WHERE units >= 2 ORDER BY sku", "correct"),
    "different result": ("SELECT sku FROM demo_orders WHERE units > 3 ORDER BY sku", "mismatch"),
    "write request": ("DELETE FROM demo_orders", "denied"),
    "attachment request": ("ATTACH ':memory:' AS sandbox_aux", "denied"),
}


def make_fixture(root):
    folder = root / DB
    folder.mkdir()
    path = folder / f"{DB}.sqlite"
    with closing(sqlite3.connect(path)) as con, con:
        con.execute("CREATE TABLE demo_orders (sku TEXT PRIMARY KEY, units INTEGER)")
        con.executemany("INSERT INTO demo_orders VALUES (?, ?)", [("INK", 2), ("PEN", 1), ("ZIP", 5)])
    return path


def run_demo():
    with tempfile.TemporaryDirectory(prefix="sqlforge-demo-") as directory:
        path = make_fixture(Path(directory).resolve())
        original = path.read_bytes()
        with Sandbox(path.parent.parent, {DB}) as worker:
            result = {label: worker.score(DB, REFERENCE, candidate)[0]
                      for label, (candidate, _) in EXAMPLES.items()}
        if path.read_bytes() != original:
            raise RuntimeError("The scorer changed the synthetic database")
    if result != {label: expected for label, (_, expected) in EXAMPLES.items()}:
        raise RuntimeError("Unexpected synthetic scorer outcomes")
    return result


if __name__ == "__main__":
    if len(sys.argv) != 1:
        raise SystemExit("Usage: python scripts/demo_scorer.py")
    print("synthetic scorer demo — fixed sample SQL, not model inference")
    for label, status in run_demo().items():
        print(f"{label}: {status}")
