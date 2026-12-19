"""Append durable step evidence and reopen it under the same byte lock for hashing."""
import hashlib
import json
import os

from sqlforge.sprint02_data import canon


class StepJournal:
    def __init__(self, path, config_hash):
        self.path = path
        self.config_hash = config_hash
        self.rows = []

    def __enter__(self):
        self.rows.clear()
        self.stream = self.path.open("a+b")
        try:
            self.stream.seek(0)
            if os.name == "nt":
                import msvcrt
                msvcrt.locking(self.stream.fileno(), msvcrt.LK_NBLCK, 1)
            else:
                import fcntl
                fcntl.flock(self.stream, fcntl.LOCK_EX | fcntl.LOCK_NB)
            pos = 0
            for frame in self.stream:
                if not frame.endswith(b"\n"):
                    tail = self.path.with_name(f"{self.path.name}.interrupted-{pos}")
                    if not tail.exists():
                        with tail.open("xb") as file:
                            file.write(frame)
                    elif tail.read_bytes() != frame:
                        raise ValueError("Inconsistent incomplete step evidence")
                    self.stream.truncate(pos)
                    self.stream.flush()
                    os.fsync(self.stream.fileno())
                    break
                row = json.loads(frame)
                self.verify(row)
                self.rows.append(row)
                pos += len(frame)
        except BaseException:
            self.stream.close()
            raise
        return self

    def __exit__(self, *_):
        self.stream.close()

    def verify(self, row):
        if row.get("step") != len(self.rows)+1 or row.get("config_sha256") != self.config_hash:
            raise ValueError("Step order or config hash differs from journal")

    def append(self, value):
        row = {**value, "step": len(self.rows)+1, "config_sha256": self.config_hash}
        self.verify(row)
        self.stream.write(canon(row)+b"\n")
        self.stream.flush()
        os.fsync(self.stream.fileno())
        self.rows.append(row)

    def digest(self):
        self.stream.seek(0)
        return hashlib.file_digest(self.stream, "sha256").hexdigest()
