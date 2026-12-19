# Public view v1 of sqlforge/sprint03b_data.py. The private preflight entry point fails closed.
"""Recheck immutable inputs and measure fit-only length candidates for S03B."""
import argparse
import hashlib
import json
import os
import shutil
import subprocess
import sys
import time
from collections import Counter
from pathlib import Path
from zipfile import ZipFile

from sqlforge.audit import sha256
from sqlforge.sprint02_data import canon, load_json, write_json
from sqlforge.sprint02_m0 import stamp
from sqlforge.sprint02_results import distribution
from sqlforge.sprint03a import memory_go
from sqlforge.sprint03a_data import encode, fit_dataset, inspect_fit, tokenizer_from_m0, verify_prior_archives
from sqlforge.sprint03a_engine import LoRAPilot, stream_digest

OUT = Path("outputs/sprint03b")
A = Path("outputs/sprint03a")
S02 = Path("outputs/sprint02")
SEED = 42
CAPS = (3200, 3072, 2048, 1536)
ACCUM = 8
MIB = 1024**2
GIB = 1024**3
TEMP_LIMIT_C = 87
TRAIN_BUDGET = 90*60
EVAL_BUDGET = 45*60
A_CONFIG = "e0d80552a9d2d32cbaa4d6f096b9dbf2071a1dd55185659d17bf193cf27da389"
A_ZIP = "b6998fa44604f7b4dbecc8b011e29b603459d5eb0edf36b9a6127c23a0605ad4"
INITIAL_ADAPTER = "46f5a82e2a95c8b5720e1dae79d7952bb538d535f1f058d0b0590e6d373a3d6d"
BASE_TENSORS = "7bce9c1c782b7b3c1faa4775b3542dce9f7927dfd1e9cb91ffd6c4bd76232075"


def digest(value):
    return hashlib.sha256(canon(value)).hexdigest()


def verify_prior():
    proof = verify_prior_archives()
    path = Path("SQLForge_sprint03a_review.zip")
    if sha256(path) != A_ZIP:
        raise ValueError("S03A ZIP changed")
    with ZipFile(path) as archive:
        for name in archive.namelist():
            earlier = archive.read(name)
            if (Path("to_send/sprint03a")/name).read_bytes() != earlier:
                raise ValueError("S03A staged delivery changed")
            if name.startswith(("outputs/", "tests/", "sqlforge/")) and Path(name).read_bytes() != earlier:
                raise ValueError("S03A original artifact changed")
        for name, local in (("RAPPORT_SPRINT03A.md", "RAPPORT_SPRINT03A.md"),
                            ("docs/EXECUTION_SPRINT03A.md", "EXECUTION_SPRINT03A.md")):
            if archive.read(name) != (A/local).read_bytes():
                raise ValueError("S03A documentation changed")
    if sha256(A/"pilot-config.json") != A_CONFIG:
        raise ValueError("S03A protocol digest changed")
    cfg = load_json(A/"pilot-config.json")
    for name, expected in cfg["source_sha256"].items():
        if sha256(Path(name)) != expected:
            raise ValueError("S03A frozen source changed")
    for name, expected in cfg["proof_sha256"].items():
        if sha256(A/name) != expected:
            raise ValueError("S03A frozen proof changed")
    a = load_json(A/"pilot-results.json")
    for name, expected in a["adapter_files"].items():
        if sha256(A/"local-adapter"/name) != expected["sha256"]:
            raise ValueError("S03A local adapter changed")
    return {**proof, "s03a_zip_sha256": A_ZIP, "s03a_config_sha256": A_CONFIG, "s03a_local_adapter_verified": True}


def packages_match():
    import importlib.metadata
    expected = {p["name"].lower().replace("_", "-"): p["version"]
                for p in json.loads((A/"packages-after.json").read_text(encoding="utf-8-sig"))}
    actual = {p.metadata["Name"].lower().replace("_", "-"): p.version for p in importlib.metadata.distributions()}
    if sys.version.split()[0] != "3.14.7" or expected != actual:
        raise ValueError("S03B requires the unchanged S03A Python and package environment")
    return actual


def thermal_limit():
    command = ["nvidia-smi", "--query-gpu=temperature.gpu", "--format=csv,noheader,nounits"]
    reply = subprocess.run(command, capture_output=True, check=True, text=True, timeout=8)
    temperature = int(reply.stdout.splitlines()[0].strip())
    return temperature


def check_resources(required_free=GIB):
    free = shutil.disk_usage(OUT).free
    temperature = thermal_limit()
    if free < required_free or temperature >= TEMP_LIMIT_C:
        raise RuntimeError(f"Resource guard: free_bytes={free}, gpu_celsius={temperature}")
    return {"disk_free_bytes": free, "gpu_celsius": temperature}


def validate_budget():
    allowances = {"eight_planned_checkpoints": 8*20*MIB, "interrupt_checkpoints": 8*20*MIB,
                  "resume_test_and_pending_write": 64*MIB, "logs_and_evaluation": 128*MIB, "adapter": 16*MIB}
    required = GIB + sum(allowances.values())
    start = check_resources(required)
    return {**start, "required_bytes": required, "free_floor_bytes": GIB, "allowances_bytes": allowances,
            "model_copy_bytes": 0, "max_gpu_temperature_celsius": TEMP_LIMIT_C}


def ordered_curriculum(lengths, cap):
    rows = (row for row in lengths.values() if row["total"] <= cap)
    return sorted(rows, key=lambda row: (hashlib.sha256(f"{SEED}:epoch1:{row['id']}".encode()).digest(), row["id"]))


def windows(rows, accumulation=ACCUM):
    return [rows[start:start+accumulation] for start in range(0, len(rows), accumulation)]


def coverage(lengths, cap):
    all_counts = Counter(row["db_id"] for row in lengths.values())
    included = Counter(row["db_id"] for row in lengths.values() if row["total"] <= cap)
    return {
        "included": included.total(), "excluded": len(lengths)-included.total(),
        "databases_included": len(included), "database_total": len(all_counts),
        "absent_databases": sorted(all_counts.keys()-included.keys()),
        "by_database": {db: {"included": included[db], "excluded": all_counts[db]-included[db]} for db in sorted(all_counts)},
    }


def prepare():
    raise RuntimeError("The private research preflight is unavailable in this candidate")


def stress_cases(ordered):
    if len(ordered) < 8:
        raise ValueError("Need eight eligible long fit cases")
    longest = sorted(ordered, key=lambda row: (-row["total"], -row["supervised"], row["id"]))
    max_labels = min(ordered, key=lambda row: (-row["supervised"], -row["total"], row["id"]))
    cases = [("longest", longest[:1])]
    if max_labels["id"] != longest[0]["id"]:
        cases.append(("max_assistant_labels", [max_labels]))
    cases.append(("long_accumulation", longest[:8]))
    return cases


def verify_initial(pilot):
    base = stream_digest(pilot.frozen)
    adapter = stream_digest(pilot.adapter)
    if base != BASE_TENSORS or adapter != INITIAL_ADAPTER:
        raise ValueError("Unexpected fresh M0 or zero-update adapter")
    return base, adapter


def deterministic_training():
    if os.environ.get("CUBLAS_WORKSPACE_CONFIG") != ":4096:8":
        raise ValueError("Set CUBLAS_WORKSPACE_CONFIG=:4096:8 before starting the training process")
    import torch
    torch.use_deterministic_algorithms(True)


def probe(cap):
    import torch
    deterministic_training()
    resources = check_resources()
    rows, schemas, _ = fit_dataset()
    by_id = {row.id: row for row in rows}
    lengths = load_json(OUT/"fit-length-index.local.json")
    selected = stress_cases(ordered_curriculum(lengths, cap))
    path = OUT/f"probe-{cap}-deterministic.json"
    result = {"timestamp": stamp(), "cap": cap, "group": "fit", "status": "go", "cases": [], "preflight": resources,
              "torch_deterministic_algorithms": True, "cublas_workspace_config": ":4096:8"}
    start = time.perf_counter()
    mode = "load"
    try:
        pilot = LoRAPilot()
        pilot.wrap()
        verify_initial(pilot)
        pilot.setup_training()
        for mode, examples in selected:
            actual = [by_id[item["id"]] for item in examples]
            encoded = [encode(pilot.driver.tokenizer, row, schemas[row.db_id]) for row in actual]
            before = stream_digest(pilot.adapter)
            measured = pilot.step(encoded, cap, time.time()+300)
            changed = stream_digest(pilot.adapter) != before
            result["cases"].append({"name": mode, "ids_and_lengths": examples, "metrics": measured, "update_effective": changed})
            if not changed or not memory_go(measured):
                result["status"] = "threshold_failed"
                break
        result["base_unchanged"] = stream_digest(pilot.frozen) == BASE_TENSORS
        if not result["base_unchanged"]:
            raise ValueError("Probe mutated the base model")
    except torch.cuda.OutOfMemoryError:
        result.update(status="oom", failed_phase=mode, peak_reserved_bytes=torch.cuda.max_memory_reserved(),
                      peak_allocated_bytes=torch.cuda.max_memory_allocated())
    except (FloatingPointError, RuntimeError) as error:
        result.update(status="technical_failure", failed_phase=mode, error_type=type(error).__name__)
        write_json(path, result)
        raise
    result["wall_seconds"] = time.perf_counter()-start
    write_json(path, result)
    print(json.dumps(result, sort_keys=True), flush=True)
    return 0 if result["status"] == "go" else 3


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("phase", choices=("prepare", "probe"))
    parser.add_argument("cap", nargs="?", type=int, choices=CAPS)
    args = parser.parse_args()
    if args.phase == "probe":
        if args.cap is None:
            parser.error("Choose a cap")
        return probe(args.cap)
    return prepare()


if __name__ == "__main__":
    raise SystemExit(main())
