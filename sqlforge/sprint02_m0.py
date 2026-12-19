"""Fit-only technical pilot and resumable Qwen M0 validation benchmark."""
import argparse
import hashlib
import importlib.metadata
import json
import os
import platform
import shutil
import sqlite3
import time
from dataclasses import asdict
from datetime import datetime
from pathlib import Path

from sqlforge.audit import sha256
from sqlforge.scorer import Limits, Sandbox, VERSION
from sqlforge.sprint02_data import (
    OUTPUT, ROOT, SCHEMA_VERSION, SYSTEM_PROMPT, USER_TEMPLATE, canon, load_json,
    load_verified, messages, schemas_for, verify_databases, write_json,
)
from sqlforge.sprint02_results import RunJournal, distribution, summarize

REPOSITORY = "Qwen/Qwen2.5-Coder-0.5B-Instruct"
REVISION = "ea3f2471cf1b1f0db85067f1ef93848e38e88c25"
DEVICE = "cuda:0"
SEED = 42
MAX_INPUT = 4096
MAX_OUTPUT = 160
GIB = 1024**3
IMPLEMENTATION = (
    "sqlforge/scorer.py", "sqlforge/sprint02_data.py", "sqlforge/sprint02_m0.py",
    "sqlforge/sprint02_results.py", "sqlforge/audit_sqlite.py",
)


def stamp():
    return datetime.now().astimezone().isoformat()


def digest(value):
    return hashlib.sha256(canon(value)).hexdigest()


def cache_dir():
    return OUTPUT / "cache" / "hf" / "hub" / "qwen-m0" / REVISION


def verify_model():
    data = load_json(OUTPUT / "model-files.json")
    if data["repository"] != REPOSITORY or data["revision"] != REVISION:
        raise ValueError("Unexpected M0 bundle")
    for name, metadata in data["files"].items():
        if Path(name).name != name or Path(name).suffix in {".bin", ".py", ".pt"}:
            raise ValueError("Unexpected checkpoint file")
        path = cache_dir() / name
        if path.stat().st_size != metadata["bytes"] or sha256(path) != metadata["sha256"]:
            raise ValueError("Checkpoint file mismatch")
    if {p.name for p in cache_dir().iterdir()} != data["files"].keys() or "model.safetensors" not in data["files"]:
        raise ValueError("Unexpected files in M0 directory")
    return data


def dataset():
    examples, metadata, hashes = load_verified()
    verification = load_json(OUTPUT / "data-verification.json")
    exclusions = load_json(OUTPUT / "exclusions.json")
    if (not verification["matches_expected_exclusions"] or verification["limits"] != asdict(Limits())
            or verification["schema_version"] != SCHEMA_VERSION or verification["scorer_version"] != VERSION
            or verification["sqlite_version"] != sqlite3.sqlite_version):
        raise ValueError("Wrong SQLite verification or limits")
    excluded = {entry["id"]: entry for entry in exclusions["entries"]}
    if len(excluded) != 3 or verification["exceptions"] != exclusions["entries"]:
        raise ValueError("Exclusions no longer match reference verification")
    root = ROOT.resolve(strict=True) / "database"
    schemas, _ = schemas_for(root, metadata)
    selected = {
        group: [example for example in examples if example.group == group and example.id not in excluded]
        for group in ("fit", "validation")
    }
    if {group: len(items) for group, items in selected.items()} != {"fit": 5890, "validation": 1107}:
        raise ValueError("Unexpected count following frozen exclusions")
    return root, examples, selected, schemas, hashes


class CudaModel:
    def __init__(self):
        os.environ["HF_HOME"] = str((OUTPUT / "cache/hf").resolve())
        os.environ["HF_HUB_CACHE"] = str((OUTPUT / "cache/hf/hub").resolve())
        os.environ["HF_HUB_OFFLINE"] = "1"
        os.environ["HF_HUB_DISABLE_TELEMETRY"] = "1"
        os.environ["HF_HUB_DISABLE_IMPLICIT_TOKEN"] = "1"
        os.environ["TOKENIZERS_PARALLELISM"] = "false"
        import torch
        from transformers import AutoModelForCausalLM, AutoTokenizer, GenerationConfig

        if torch.__version__ != "2.15.0+cu132" or not torch.cuda.is_available():
            raise RuntimeError("The reviewed CUDA build is unavailable")
        torch.set_num_threads(2)
        torch.cuda.set_device(DEVICE)
        torch.manual_seed(SEED)
        torch.cuda.manual_seed_all(SEED)
        self.torch = torch
        self.free_before_load = torch.cuda.mem_get_info()[0]
        self.tokenizer = AutoTokenizer.from_pretrained(
            cache_dir(), trust_remote_code=False, local_files_only=True, use_fast=True
        )
        self.stop_ids = GenerationConfig.from_pretrained(cache_dir(), local_files_only=True).eos_token_id
        self.generation_config = GenerationConfig(
            do_sample=False, num_beams=1, use_cache=True, cache_implementation="dynamic",
            max_new_tokens=MAX_OUTPUT, eos_token_id=self.stop_ids, pad_token_id=self.tokenizer.pad_token_id,
            disable_compile=True, return_dict_in_generate=False,
        )
        self.model = AutoModelForCausalLM.from_pretrained(
            cache_dir(), trust_remote_code=False, use_safetensors=True, local_files_only=True,
            dtype=torch.float16, attn_implementation="sdpa",
        ).to(DEVICE).eval()
        if any(parameter.device.type != "cuda" or parameter.dtype != torch.float16 for parameter in self.model.parameters()):
            raise RuntimeError("Unexpected M0 device or dtype")
        torch.cuda.synchronize()
        self.free_after_load = torch.cuda.mem_get_info()[0]

    def encode(self, example, schema):
        parts = messages(example.question, schema)
        if any(token in part["content"] for part in parts for token in self.tokenizer.all_special_tokens):
            raise ValueError("A prompt contains a reserved chat token")
        return self.tokenizer.apply_chat_template(
            parts, tokenize=True, add_generation_prompt=True, return_dict=True,
            return_tensors="pt", truncation=False,
        )

    def generate(self, encoded):
        torch = self.torch
        size = encoded["input_ids"].shape[-1]
        inputs = {key: value.to(DEVICE) for key, value in encoded.items()}
        torch.cuda.synchronize()
        torch.cuda.reset_peak_memory_stats()
        start = time.perf_counter()
        with torch.inference_mode():
            sequence = self.model.generate(**inputs, generation_config=self.generation_config)
        torch.cuda.synchronize()
        generation_seconds = time.perf_counter() - start
        output = sequence[0, size:].tolist()
        eos = self.stop_ids if isinstance(self.stop_ids, list) else [self.stop_ids]
        exhausted = len(output) >= MAX_OUTPUT and output[-1] not in eos
        text = self.tokenizer.decode(output, skip_special_tokens=True, clean_up_tokenization_spaces=False)
        return text, exhausted, {
            "input_tokens": size, "output_tokens": len(output), "generation_seconds": generation_seconds,
            "gpu_peak_allocated_bytes": torch.cuda.max_memory_allocated(),
            "gpu_peak_reserved_bytes": torch.cuda.max_memory_reserved(),
            "gpu_free_sample_bytes": torch.cuda.mem_get_info()[0],
        }

    def specification(self):
        return {
            "model": REPOSITORY, "revision": REVISION, "checkpoint": "safetensors",
            "dtype": "float16", "device": DEVICE, "attention": "sdpa", "seed": SEED,
            "max_input_tokens": MAX_INPUT, "max_output_tokens": MAX_OUTPUT, "batch_size": 1,
            "do_sample": False, "num_beams": 1, "cache": "dynamic", "compile": False,
            "eos_ids": self.stop_ids, "pad_id": self.tokenizer.pad_token_id,
            "template_sha256": hashlib.sha256(self.tokenizer.chat_template.encode("utf-8")).hexdigest(),
            "system_prompt": SYSTEM_PROMPT, "user_template": USER_TEMPLATE, "few_shot_examples": 0,
            "truncation": False, "schema_reduction": False, "model_loaded_offline": True,
            "python": platform.python_version(), "sqlite": sqlite3.sqlite_version,
            "cuda_build": self.torch.version.cuda, "gpu": self.torch.cuda.get_device_name(),
            "packages": {entry.metadata["Name"]: entry.version for entry in importlib.metadata.distributions()},
        }


def pilot():
    if (OUTPUT / "m0-config.json").exists():
        raise ValueError("M0 is already frozen")
    start = time.perf_counter()
    artifacts = verify_model()
    _, raw, examples, schemas, _ = dataset()
    model = CudaModel()
    write_json(OUTPUT / "pilot-config.json", {
        "written_at": stamp(), "exclusions_sha256": sha256(OUTPUT / "exclusions.json"),
        "model_files_sha256": digest(artifacts), "configuration": model.specification(),
        "group": "fit", "purpose": "technical only; do not score any generated text",
    })
    lengths = {}
    eligible = {group: {example.id for example in items} for group, items in examples.items()}
    for example in raw:
        lengths[example.id] = model.encode(example, schemas[example.db_id])["input_ids"].shape[-1]
    distributions = {}
    for group in ("fit", "validation"):
        raw_lengths = [lengths[e.id] for e in raw if e.group == group]
        selected = [lengths[e.id] for e in examples[group] if e.id in eligible[group]]
        distributions[group] = {
            "raw": distribution(raw_lengths), "eligible": distribution(selected),
            "eligible_over_cap": sum(n > MAX_INPUT for n in selected),
        }
    write_json(OUTPUT / "lengths.json", {"analysis_at": stamp(), "max_input": MAX_INPUT, "groups": distributions})
    ranked = sorted((e for e in examples["fit"] if lengths[e.id] <= MAX_INPUT),
                    key=lambda e: (lengths[e.id], e.index))
    if len(ranked) < 8:
        raise RuntimeError("Too few fit inputs inside the pilot limit")
    warmup = ranked[0]
    model.generate(model.encode(warmup, schemas[warmup.db_id]))
    measures = []
    for fraction in (0.0, 0.1, 0.25, 0.5, 0.75, 0.9, 0.97, 1.0):
        example = ranked[round(fraction * (len(ranked) - 1))]
        one_start = time.perf_counter()
        _, exhausted, metrics = model.generate(model.encode(example, schemas[example.db_id]))
        measures.append({**example.identity(), **metrics, "cap_without_eos": exhausted,
                         "end_to_end_without_scoring_seconds": time.perf_counter() - one_start})
    seconds = sum(row["end_to_end_without_scoring_seconds"] for row in measures)
    technical = {
        "finished_at": stamp(), "elapsed_seconds": time.perf_counter() - start, "warmup": warmup.identity(),
        "free_before_model_bytes": model.free_before_load, "free_after_model_bytes": model.free_after_load,
        "measured": measures, "validation_rows_projected": len(examples["validation"]),
        "estimated_validation_generation_only_seconds": seconds / len(measures) * len(examples["validation"]),
    }
    write_json(OUTPUT / "pilot.json", technical)
    print(json.dumps({"distributions": distributions, "technical": technical}, sort_keys=True), flush=True)


def freeze():
    cfg = load_json(OUTPUT / "pilot-config.json")
    technical = load_json(OUTPUT / "pilot.json")
    if technical["validation_rows_projected"] != 1107 or cfg["exclusions_sha256"] != sha256(OUTPUT / "exclusions.json"):
        raise ValueError("Pilot or exclusions missing")
    if shutil.disk_usage(OUTPUT).free < GIB + 64 * 1024**2:
        raise RuntimeError("Insufficient disk to safely start the baseline")
    frozen = {
        "frozen_at": stamp(), "protocol": "m0-validation-v1", "configuration": cfg["configuration"],
        "schema_version": SCHEMA_VERSION, "scorer": VERSION, "sqlite_limits": asdict(Limits()),
        "configuration_files_sha256": {name: sha256(OUTPUT / name) for name in (
            "data-verification.json", "exclusions.json", "pilot-config.json", "pilot.json", "lengths.json",
            "model-files.json", "wheels.lock.txt", "storage-budget.json",
        )},
        "code_sha256": {name: sha256(Path(name)) for name in IMPLEMENTATION},
        "iteration": "order of zero-based index in train_spider.json, filtered by frozen validation and exclusions",
        "metric": "result tuple/multiset equality, ordered only for top-level gold ORDER BY",
        "coverage": {"raw": 1108, "scorable": 1107, "fit_scorable": 5890, "holdout_raw_unused": 1034},
        "bootstrap": {"seed": 42, "draws": 10000, "unit": "database", "statistic": "micro accuracy"},
    }
    write_json(OUTPUT / "m0-config.json", frozen)
    print(f"frozen_at={frozen['frozen_at']} config_sha256={sha256(OUTPUT / 'm0-config.json')}", flush=True)


def score_example(example, model, schema, sandbox):
    start = time.perf_counter()
    encoded = model.encode(example, schema)
    tokens = encoded["input_ids"].shape[-1]
    metrics = {
        "input_tokens": tokens, "output_tokens": 0, "generation_seconds": None,
        "gpu_peak_allocated_bytes": None, "gpu_peak_reserved_bytes": None, "gpu_free_sample_bytes": None,
    }
    parsed = both_empty = False
    if tokens > MAX_INPUT:
        status = "context_too_long"
    else:
        response, exhausted, metrics = model.generate(encoded)
        if exhausted:
            status = "output_limit"
        else:
            status, parsed, both_empty = sandbox.score(example.db_id, example.gold, response)
    return {
        **example.identity(), **metrics, "status": status, "parsed": parsed, "both_empty": both_empty,
        "correct": status == "correct", "end_to_end_seconds": time.perf_counter() - start,
    }


def baseline():
    config_path = OUTPUT / "m0-config.json"
    frozen = load_json(config_path)
    for name, expected in frozen["configuration_files_sha256"].items():
        if sha256(OUTPUT / name) != expected:
            raise ValueError("Frozen experiment inputs changed")
    for name, expected in frozen["code_sha256"].items():
        if sha256(Path(name)) != expected:
            raise ValueError("Frozen experiment code changed")
    config_hash = sha256(config_path)
    verify_model()
    root, _, examples, schemas, hashes = dataset()
    validation = examples["validation"]
    start = time.perf_counter()
    with RunJournal(OUTPUT / "m0-results.jsonl", config_hash, validation) as journal:
        if len(journal.rows) < len(validation):
            if shutil.disk_usage(OUTPUT).free < GIB + 64 * 1024**2:
                raise RuntimeError("Insufficient disk to continue M0")
            model = CudaModel()
            if model.specification() != frozen["configuration"]:
                raise ValueError("Runtime differs from the frozen baseline configuration")
            warm_id = load_json(OUTPUT / "pilot.json")["warmup"]["id"]
            warmup = next(e for e in examples["fit"] if e.id == warm_id)
            model.generate(model.encode(warmup, schemas[warmup.db_id]))
            print(f"baseline_start={stamp()} completed_on_open={len(journal.rows)} config_sha256={config_hash}", flush=True)
            try:
                with Sandbox(root, {e.db_id for e in validation}) as sandbox:
                    for example in validation[len(journal.rows):]:
                        row = score_example(example, model, schemas[example.db_id], sandbox)
                        journal.append({**row, "config_sha256": config_hash})
                        done = len(journal.rows)
                        if done == 1 or done % 25 == 0 or done == len(validation):
                            print(f"progress={done}/{len(validation)} elapsed_seconds={time.perf_counter()-start:.1f}", flush=True)
                        if done % 50 == 0 and shutil.disk_usage(OUTPUT).free < GIB:
                            raise RuntimeError("Disk margin fell below one GiB")
            finally:
                if len(journal.rows) < len(validation):
                    print(f"interrupted_at={stamp()} completed_rows={len(journal.rows)}", flush=True)
        verify_databases(root, hashes)
        result = summarize(journal.rows, validation)
        result.update({
            "written_at": stamp(), "last_invocation_seconds": time.perf_counter() - start,
            "config_sha256": config_hash, "result_journal_sha256": sha256(OUTPUT / "m0-results.jsonl"),
            "database_hashes_unchanged": True, "disk_free_bytes": shutil.disk_usage(OUTPUT).free,
        })
        summary = OUTPUT / "m0-summary.json"
        if not summary.exists():
            write_json(summary, result)
        elif load_json(summary)["result_journal_sha256"] != result["result_journal_sha256"]:
            raise ValueError("Existing M0 summary belongs to a different journal")
        print(f"baseline_end={stamp()} complete={result['complete']} rows={result['attempted']}", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("phase", choices=("pilot", "freeze", "baseline"))
    args = parser.parse_args()
    {"pilot": pilot, "freeze": freeze, "baseline": baseline}[args.phase]()
