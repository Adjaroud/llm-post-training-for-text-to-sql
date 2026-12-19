"""Commit local LoRA-only training state and restore verified window boundaries."""
import hashlib
import json
import os
import random
import re
import uuid

from sqlforge.audit import sha256
from sqlforge.sprint02_data import canon, load_json, write_json
from sqlforge.sprint03b_data import digest

MEMBERS = {"adapter.safetensors", "optimizer-and-rng.pt", "cursor.json"}


def window_id(rows):
    return digest([row["id"] for row in rows])


class EpochJournal:
    def __init__(self, path, config_hash, batches):
        self.path = path
        self.config_hash = config_hash
        self.batches = batches
        self.rows = []
        self.offset = [0]
        self.running_hash = hashlib.sha256()

    def __enter__(self):
        self.file = self.path.open("a+b")
        try:
            self.file.seek(0)
            if os.name == "nt":
                import msvcrt
                msvcrt.locking(self.file.fileno(), msvcrt.LK_NBLCK, 1)
            else:
                import fcntl
                fcntl.flock(self.file, fcntl.LOCK_EX | fcntl.LOCK_NB)
            self.read()
        except BaseException:
            self.file.close()
            raise
        return self

    def __exit__(self, *_):
        self.file.close()

    def verify(self, row, idx):
        if idx >= len(self.batches):
            raise ValueError("Too many journal rows")
        batch = self.batches[idx]
        start = sum(len(b) for b in self.batches[:idx])
        if (row.get("step") != idx+1 or row.get("config_sha256") != self.config_hash
                or row.get("window_ids_sha256") != window_id(batch)
                or row.get("cursor_start") != start or row.get("cursor_end") != start+len(batch)
                or row.get("examples") != len(batch)):
            raise ValueError("Journal ID, cursor or config mismatch")

    def read(self):
        self.file.seek(0)
        self.rows.clear()
        self.offset = [0]
        self.running_hash = hashlib.sha256()
        for line in self.file:
            if not line.endswith(b"\n"):
                self.archive_suffix(len(self.rows))
                break
            row = json.loads(line)
            self.verify(row, len(self.rows))
            self.rows.append(row)
            self.offset.append(self.offset[-1]+len(line))
            self.running_hash.update(line)

    def append(self, metrics):
        idx = len(self.rows)
        start = sum(len(b) for b in self.batches[:idx])
        window = self.batches[idx]
        row = {**metrics, "step": idx+1, "config_sha256": self.config_hash,
               "window_ids_sha256": window_id(window), "cursor_start": start, "cursor_end": start+len(window)}
        self.verify(row, idx)
        line = canon(row)+b"\n"
        self.file.seek(0, os.SEEK_END)
        self.file.write(line)
        self.file.flush()
        os.fsync(self.file.fileno())
        self.running_hash.update(line)
        self.rows.append(row)
        self.offset.append(self.offset[-1]+len(line))
        return row

    def prefix_sha(self, steps):
        if not 0 <= steps <= len(self.rows):
            raise ValueError("Journal prefix out of range")
        if steps == len(self.rows):
            return self.running_hash.hexdigest()
        self.file.seek(0)
        return hashlib.sha256(self.file.read(self.offset[steps])).hexdigest()

    def archive_suffix(self, steps):
        self.file.seek(self.offset[steps])
        raw = self.file.read()
        if not raw:
            return None
        fingerprint = hashlib.sha256(raw).hexdigest()
        path = self.path.with_name(f"{self.path.name}.replayed-{steps:06d}-{fingerprint}.local")
        if path.exists():
            if path.read_bytes() != raw:
                raise ValueError("Preserved suffix bytes differ")
        else:
            with path.open("xb") as file:
                file.write(raw)
                file.flush()
                os.fsync(file.fileno())
        self.file.truncate(self.offset[steps])
        self.file.flush()
        os.fsync(self.file.fileno())
        self.file.seek(0)
        self.running_hash = hashlib.sha256(self.file.read())
        self.rows = self.rows[:steps]
        self.offset = self.offset[:steps+1]
        return {"sha256": fingerprint, "bytes": len(raw), "committed_steps": steps}


def capture_rng():
    import numpy as np
    import torch
    method, keys, position, has_float, cached = np.random.get_state()
    return {"python": random.getstate(), "numpy": (method, keys.tolist(), position, has_float, cached),
            "torch_cpu": torch.random.get_rng_state(),
            "torch_cuda": torch.cuda.get_rng_state_all() if torch.cuda.is_initialized() else []}


def restore_rng(state):
    import numpy as np
    import torch
    method, keys, position, has_float, cached = state["numpy"]
    random.setstate(state["python"])
    np.random.set_state((method, np.asarray(keys, dtype="uint32"), position, has_float, cached))
    torch.random.set_rng_state(state["torch_cpu"])
    if state["torch_cuda"]:
        torch.cuda.set_rng_state_all(state["torch_cuda"])


def cursor_at(batches, steps):
    if not 0 <= steps <= len(batches):
        raise ValueError("Checkpoint step outside curriculum")
    return {
        "steps": steps, "examples_seen": sum(len(b) for b in batches[:steps]),
        "next_id": batches[steps][0]["id"] if steps < len(batches) else None,
    }


def sync_file(path):
    with path.open("r+b") as file:
        os.fsync(file.fileno())


def save_checkpoint(checkpoints, pilot, journal, compute_seconds):
    import torch
    from safetensors.torch import save_file
    step = len(journal.rows)
    if step <= 0:
        raise ValueError("No complete checkpointable step")
    checkpoints.mkdir(parents=True, exist_ok=True)
    path = checkpoints/f"step-{step:06d}"
    if path.exists():
        raise FileExistsError("Checkpoint already committed")
    tmp = checkpoints/f".step-{step:06d}-{uuid.uuid4().hex}.incomplete"
    tmp.mkdir()
    state = {"optimizer": pilot.optimizer.state_dict(), "scaler": pilot.scaler.state_dict(), "rng": capture_rng()}
    save_file({name: parameter.detach().to("cpu", copy=True).contiguous() for name, parameter in pilot.adapter},
              tmp/"adapter.safetensors")
    torch.save(state, tmp/"optimizer-and-rng.pt")
    metadata = {**cursor_at(journal.batches, step), "config_sha256": journal.config_hash,
                "journal_prefix_sha256": journal.prefix_sha(step), "compute_seconds": compute_seconds}
    write_json(tmp/"cursor.json", metadata)
    files = {name: {"sha256": sha256(tmp/name), "bytes": (tmp/name).stat().st_size} for name in sorted(MEMBERS)}
    write_json(tmp/"manifest.json", files)
    for member in (*MEMBERS, "manifest.json"):
        sync_file(tmp/member)
    tmp.rename(path)
    return {**metadata, "files": files, "manifest_sha256": sha256(path/"manifest.json")}


def validate_checkpoint(path, journal):
    match = re.fullmatch(r"step-(\d{6})", path.name)
    if not match or path.is_symlink() or path.is_junction():
        raise ValueError("Invalid checkpoint directory")
    if {member.name for member in path.iterdir()} != MEMBERS | {"manifest.json"}:
        raise ValueError("Unexpected checkpoint members")
    files = load_json(path/"manifest.json")
    if files.keys() != MEMBERS:
        raise ValueError("Checkpoint manifest file list mismatch")
    for name, evidence in files.items():
        member = path/name
        if (not member.is_file() or member.is_symlink() or member.stat().st_size != evidence["bytes"]
                or sha256(member) != evidence["sha256"]):
            raise ValueError("Checkpoint member digest mismatch")
    config = load_json(path/"cursor.json")
    step = int(match[1])
    cursor = cursor_at(journal.batches, step)
    if any(config[key] != value for key, value in cursor.items()) or config["config_sha256"] != journal.config_hash:
        raise ValueError("Frozen checkpoint config, cursor or next ID changed")
    if journal.prefix_sha(step) != config["journal_prefix_sha256"]:
        raise ValueError("Checkpoint journal prefix changed")
    return config


def restore_checkpoint(path, pilot, journal):
    import torch
    from safetensors.torch import load_file
    config = validate_checkpoint(path, journal)
    tensors = load_file(path/"adapter.safetensors", device="cpu")
    if tensors.keys() != dict(pilot.adapter).keys():
        raise ValueError("Unexpected checkpoint adapter tensor list")
    with torch.no_grad():
        for name, parameter in pilot.adapter:
            source = tensors[name]
            if source.shape != parameter.shape or source.dtype != parameter.dtype:
                raise ValueError("Adapter tensor does not match expected shape or dtype")
            parameter.copy_(source)
    state = torch.load(path/"optimizer-and-rng.pt", map_location="cpu", weights_only=True)
    pilot.optimizer.load_state_dict(state["optimizer"])
    pilot.scaler.load_state_dict(state["scaler"])
    restore_rng(state["rng"])
    return config


def latest_checkpoint(root):
    if not root.exists():
        return None
    found = sorted(p for p in root.iterdir() if re.fullmatch(r"step-\d{6}", p.name) and p.is_dir())
    return found[-1] if found else None
