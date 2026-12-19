"""Verify parity/resume, then train exactly one frozen S03B LoRA epoch."""
import argparse
import gc
import hashlib
import json
import math
import random
import time
from pathlib import Path

from sqlforge.audit import sha256
from sqlforge.sprint02_data import ROOT, load_json, verify_databases, write_json
from sqlforge.sprint02_m0 import CudaModel, DEVICE, stamp
from sqlforge.sprint03a import memory_go, prompt_proof
from sqlforge.sprint03a_data import encode, fit_dataset
from sqlforge.sprint03a_engine import FREE_FLOOR, LORA, OPTIMIZER, RESERVED_CAP, LoRAPilot, stream_digest
from sqlforge.sprint03b_checkpoint import (
    EpochJournal, latest_checkpoint, restore_checkpoint, save_checkpoint, validate_checkpoint,
)
from sqlforge.sprint03b_data import (
    ACCUM, BASE_TENSORS, CAPS, GIB, MIB, OUT, SEED, TEMP_LIMIT_C, TRAIN_BUDGET, check_resources,
    deterministic_training, digest, ordered_curriculum, packages_match, verify_initial, verify_prior, windows,
)

CHECKPOINT_EVERY = 100
CACHE_RELEASE_AT = int(2.75*GIB)
STUDY = OUT/"epoch"
CHECKPOINTS = STUDY/"checkpoints"
TRAIN_CODE = (
    "sqlforge/sprint03b_data.py", "sqlforge/sprint03b_checkpoint.py", "sqlforge/sprint03b_train.py",
    "sqlforge/sprint03a_engine.py", "sqlforge/sprint03a_data.py", "sqlforge/sprint02_m0.py", "sqlforge/scorer.py",
)


def choose_cap():
    for cap in CAPS:
        path = OUT/f"probe-{cap}-deterministic.json"
        if not path.is_file():
            raise ValueError(f"Unverified higher-priority cap {cap}")
        probe = load_json(path)
        if probe["status"] == "go":
            return cap
        if probe["status"] not in {"oom", "threshold_failed"}:
            raise ValueError("A technical failure needs review before choosing a cap")
    raise ValueError("No compatible cap")


def selection(items, count):
    ordered = sorted(items, key=lambda r: (r["total"], digest([SEED,r["id"]])))
    if len(ordered) < count:
        raise ValueError("Too few items for a stratified diagnostic")
    result, seen = [], set()
    for i in range(count):
        part = ordered[i*len(ordered)//count:(i+1)*len(ordered)//count]
        item = min((r for r in part if r["db_id"] not in seen), key=lambda r: digest([SEED,r["id"]]), default=None)
        if item is None:
            item = part[len(part)//2]
        result.append(item)
        seen.add(item["db_id"])
    return result


def load_fit():
    actual, schemas, fingerprints = fit_dataset()
    return {row.id: row for row in actual}, schemas, fingerprints


def prepare_inputs(pilot, lookup, schemas, rows):
    result = []
    for r in rows:
        example = lookup[r["id"]]
        item = encode(pilot.driver.tokenizer, example, schemas[example.db_id])
        if (len(item.ids), item.prompt_tokens, item.supervised_tokens) != (r["total"], r["prompt"], r["supervised"]):
            raise ValueError("Frozen example length or masking differs")
        result.append(item)
    return result


def release(cuda):
    gc.collect()
    cuda.synchronize()
    cuda.empty_cache()


def fresh():
    import numpy as np
    deterministic_training()
    random.seed(SEED)
    np.random.seed(SEED)
    pilot = LoRAPilot()
    info = pilot.wrap()
    initial = verify_initial(pilot)
    pilot.setup_training()
    return pilot, info, initial


def snapshot(driver, row, schema):
    torch = driver.torch
    gpu = {k:v.to(DEVICE) for k,v in driver.encode(row, schema).items()}
    with torch.inference_mode():
        return driver.model(**gpu, logits_to_keep=1, use_cache=False).logits.detach().cpu()


def kernel_flags(model):
    return sum(bool(getattr(child, "use_kernels", False)) for child in model.modules())


def parity(lookup, schemas, items):
    import torch
    ranked = sorted(items, key=lambda r: (r["total"], r["id"]))
    probes = [ranked[0], ranked[len(ranked)//2], ranked[9*len(ranked)//10], ranked[-1]]
    base = CudaModel()
    flags = kernel_flags(base.model)
    m0 = []
    for identity in probes:
        row = lookup[identity["id"]]
        logits = snapshot(base, row, schemas[row.db_id])
        greedy = base.generate(base.encode(row, schemas[row.db_id]))[:2]
        m0.append((logits, greedy))
    del base
    release(torch.cuda)
    pilot = LoRAPilot()
    pilot.wrap()
    verify_initial(pilot)
    checks = []
    for identity, (reference, expected) in zip(probes, m0, strict=True):
        row = lookup[identity["id"]]
        actual = pilot.snapshot_prompt(row, schemas[row.db_id])
        equal = torch.equal(reference, actual)
        greedy_equal = expected == pilot.greedy(row, schemas[row.db_id])
        if not equal or not greedy_equal:
            raise ValueError("S02 inference and fresh S03B zero adapter are not exactly equivalent")
        checks.append({"id": row.id, "input_tokens": identity["prompt"], "total": identity["total"],
                       "logits_max_abs_diff": (reference.float()-actual.float()).abs().max().item(),
                       "greedy_equal": greedy_equal})
    result = {"m0_default_kernel_modules": flags, "s03b_native_kernel_modules": kernel_flags(pilot.base),
              "scope": "fit", "checks": checks, "tolerance": "exact FP16 last logits and decoded greedy equality"}
    del pilot
    release(torch.cuda)
    return result


def state_digests(pilot):
    step = pilot.optimizer.state_dict()
    moments = ((f"{idx}.{key}", value) for idx,state in sorted(step["state"].items()) for key,value in sorted(state.items()))
    return {
        "adapter_sha256": stream_digest(pilot.adapter),
        "optimizer_sha256": stream_digest(moments), "scaler": pilot.scaler.state_dict(),
    }


def diagnostic_update(pilot, journal, lookup, schemas, cap):
    items = prepare_inputs(pilot, lookup, schemas, journal.batches[len(journal.rows)])
    result = pilot.step(items, cap, time.time()+300)
    if not memory_go(result):
        raise ValueError("Resume control failed VRAM gate")
    return journal.append(result)


def resume_control(lookup, schemas, curriculum, cap):
    import numpy as np
    import torch
    root = OUT/"resume-control"
    root.mkdir(exist_ok=False)
    chosen = windows(selection(curriculum, 16))
    identifier = digest({"cases": chosen, "cap": cap, "seed": SEED, "purpose": "checkpoint resume control"})
    journal_path = root/"test-steps.jsonl"
    pilot, _, _ = fresh()
    with EpochJournal(journal_path, identifier, chosen) as journal:
        first = diagnostic_update(pilot, journal, lookup, schemas, cap)
        saved = save_checkpoint(root/"checkpoints", pilot, journal, first["elapsed_seconds"])
        expected_rng = (random.random(), float(np.random.random()), float(torch.rand(()).item()))
        expected = diagnostic_update(pilot, journal, lookup, schemas, cap)
        before = state_digests(pilot)
        row = lookup[chosen[0][0]["id"]]
        pilot.eval_for_generation()
        logits_before = pilot.snapshot_prompt(row, schemas[row.db_id])
    del pilot
    release(torch.cuda)
    resumed, _, _ = fresh()
    with EpochJournal(journal_path, identifier, chosen) as journal:
        restore_checkpoint(root/"checkpoints"/"step-000001", resumed, journal)
        suffix = journal.archive_suffix(1)
        actual_rng = (random.random(), float(np.random.random()), float(torch.rand(()).item()))
        replay = diagnostic_update(resumed, journal, lookup, schemas, cap)
        after = state_digests(resumed)
        resumed.eval_for_generation()
        logits_after = resumed.snapshot_prompt(row, schemas[row.db_id])
        sha = journal.prefix_sha(2)
    diff = abs(expected["assistant_ce"]-replay["assistant_ce"])
    if before != after or expected_rng != actual_rng or diff != 0 or not torch.equal(logits_before, logits_after):
        write_json(root/"failure.json", {"state_equal": before == after, "rng_probes_equal": expected_rng == actual_rng,
                  "ce_abs_diff": diff, "logits_max_abs_diff": (logits_before.float()-logits_after.float()).abs().max().item(),
                  "grad_norm_abs_diff": abs(expected["grad_norm_unscaled"]-replay["grad_norm_unscaled"])})
        raise ValueError("The exact training resume control failed")
    return {"scope": "fit", "cases": chosen, "checkpoint": saved, "archived_suffix": suffix,
            "loss_before_replay": expected["assistant_ce"], "loss_after_replay": replay["assistant_ce"],
            "loss_abs_diff": diff, "rng_probes_equal": True, "optimizer_scaler_adapter_equal": True,
            "logits_equal": True, "tolerance": "exact", "journal_after_sha256": sha}


def freeze():
    check_resources(GIB+32*MIB)
    cap = choose_cap()
    lengths = load_json(OUT/"fit-length-index.local.json")
    curriculum = ordered_curriculum(lengths, cap)
    batches = windows(curriculum)
    lookup, schemas, _ = load_fit()
    print(f"diagnostic_start={stamp()} cap={cap} fit={len(curriculum)}", flush=True)
    evidence = {"at": stamp(), "parity": parity(lookup, schemas, curriculum),
                "resume": resume_control(lookup, schemas, curriculum, cap)}
    write_json(OUT/"diagnostics.json", evidence)
    print(f"parity_cases={len(evidence['parity']['checks'])} exact_resume=True", flush=True)
    write_json(OUT/"curriculum.json", {"records": curriculum, "id_sha256": digest([r["id"] for r in curriculum])})
    config = {
        "frozen_at": stamp(), "seed": SEED, "phase": "one_fit_epoch", "cap": cap, "microbatch": 1, "accumulation": ACCUM,
        "fit_examples": len(curriculum), "fit_databases": len({r["db_id"] for r in curriculum}),
        "expected_optimizer_steps": len(batches), "last_window_size": len(batches[-1]), "epochs": 1,
        "curriculum_rule": "all fit-eligible at or below cap, sorted by SHA256(42:epoch1:+id), no truncation or packing",
        "ordered_ids_sha256": digest([r["id"] for r in curriculum]),
        "fit_ce_sample": selection(curriculum, 64),
        "predeclared_reload_sample": [curriculum[0], max(curriculum, key=lambda r: r["total"])],
        "expected_base_tensor_sha256": BASE_TENSORS, "expected_initial_adapter_sha256": verify_initial_hash(),
        "trainable_parameters": 1081344, "frozen_parameters": 494032768,
        "lora": LORA, "optimizer": OPTIMIZER, "base_dtype": "float16", "adapter_dtype": "float32",
        "checkpointing": "non-reentrant", "loss": "frozen S03A selective shifted CE in FP32, total assistant tokens per window",
        "autocast": "float16", "hub_kernels": False, "attention": "sdpa", "offload": False, "use_cache": False,
        "torch_deterministic_algorithms": True, "cublas_workspace_config": ":4096:8",
        "resource_limits": {"training_seconds": TRAIN_BUDGET, "reserved_bytes": RESERVED_CAP,
                            "min_gpu_free_bytes": FREE_FLOOR, "disk_free_bytes": GIB, "gpu_celsius_stop_at": TEMP_LIMIT_C,
                            "release_unused_cuda_cache_above_bytes": CACHE_RELEASE_AT},
        "checkpoints": {"every_steps": CHECKPOINT_EVERY, "final": True, "on_clean_budget_pause": True,
                        "resume": "atomically committed verified adapter, optimizer, scaler, RNG and exact cursor"},
        "future_evaluation": {"ids": 1107, "order": "S02 original order", "prompt": "S02 frozen",
                              "scorer": "sqlite-ex-v1", "greedy": True, "max_input": 4096, "max_output": 160},
        "packages": packages_match(),
        "code_sha256": {name: sha256(Path(name)) for name in TRAIN_CODE},
        "evidence_sha256": {name: sha256(OUT/name) for name in (
            "preflight.json", "fit-coverage.json", "curriculum.json", f"probe-{cap}-deterministic.json", "diagnostics.json",
        )},
    }
    write_json(OUT/"training-config.json", config)
    print(f"frozen_at={config['frozen_at']} steps={len(batches)} last_window={len(batches[-1])} "
          f"cap={cap} config_sha256={sha256(OUT/'training-config.json')}", flush=True)


def verify_initial_hash():
    from sqlforge.sprint03b_data import INITIAL_ADAPTER
    return INITIAL_ADAPTER


def locked():
    cfg = load_json(OUT/"training-config.json")
    for name, expected in cfg["code_sha256"].items():
        if sha256(Path(name)) != expected:
            raise ValueError("Frozen training code changed")
    for name, expected in cfg["evidence_sha256"].items():
        if sha256(OUT/name) != expected:
            raise ValueError("Frozen training evidence changed")
    if cfg["packages"] != packages_match():
        raise ValueError("Frozen environment changed")
    curriculum = load_json(OUT/"curriculum.json")
    ordered = curriculum["records"]
    calculated = digest([r["id"] for r in ordered])
    if (len(ordered) != cfg["fit_examples"] or len({r["id"] for r in ordered}) != len(ordered)
            or calculated != curriculum["id_sha256"] or calculated != cfg["ordered_ids_sha256"]
            or any(r["total"] > cfg["cap"] for r in ordered)):
        raise ValueError("Frozen curriculum changed")
    return cfg, sha256(OUT/"training-config.json"), windows(ordered)


def checkpoint_index(journal):
    records = []
    if CHECKPOINTS.is_dir():
        for path in sorted(CHECKPOINTS.glob("step-*")):
            meta = validate_checkpoint(path, journal)
            records.append({**meta, "members": load_json(path/"manifest.json"),
                            "manifest_sha256": sha256(path/"manifest.json"), "name": path.name})
    return records


def start_attempt():
    root = STUDY/"runtime"
    root.mkdir(exist_ok=True)
    previous = sorted(root.glob("*.start.json"))
    spent = 0.0
    for path in previous:
        start = load_json(path)
        stop = path.with_name(path.name.replace(".start.", ".stop."))
        seconds = load_json(stop)["elapsed_seconds"] if stop.exists() else max(0.0, time.time()-start["unix"])
        spent += seconds
    if spent >= TRAIN_BUDGET:
        raise TimeoutError("Cumulative training budget exhausted, including conservatively charged interrupted time")
    attempt = root/f"{len(previous)+1:03d}"
    now = time.time()
    write_json(attempt.with_suffix(".start.json"), {"started_at": stamp(), "unix": now, "budget_used_before": spent})
    return attempt, now, TRAIN_BUDGET-spent


def train():
    import torch
    cfg, fingerprint, batches = locked()
    check_resources(GIB+32*MIB)
    lookup, schemas, db_hashes = load_fit()
    if any(r["id"] not in lookup for batch in batches for r in batch):
        raise ValueError("Curriculum contains non-fit IDs")
    STUDY.mkdir(exist_ok=True)
    if (OUT/"training-results.json").exists():
        raise FileExistsError("Epoch is already finalized")
    pilot, info, (base, adapter) = fresh()
    sample = prepare_inputs(pilot, lookup, schemas, cfg["fit_ce_sample"])
    cap = cfg["cap"]
    before_path = STUDY/"fit-before.json"
    if before_path.exists():
        before = load_json(before_path)
    else:
        before = pilot.measure_loss(sample, cap)
        write_json(before_path, before)

    with EpochJournal(OUT/"training-steps.jsonl", fingerprint, batches) as journal:
        last = latest_checkpoint(CHECKPOINTS)
        if last:
            restored = restore_checkpoint(last, pilot, journal)
            suffix = journal.archive_suffix(restored["steps"])
            print(f"restored_step={restored['steps']} suffix_preserved={bool(suffix)}", flush=True)
        elif journal.rows:
            print(f"no_checkpoint_replaying_from_zero={bool(journal.archive_suffix(0))}", flush=True)
        if len(journal.rows) < len(batches):
            attempt, started, remaining = start_attempt()
            deadline = started+remaining
            print(f"training_started={stamp()} config_sha256={fingerprint} remaining_budget_seconds={remaining:.1f}", flush=True)
            try:
                for idx in range(len(journal.rows), len(batches)):
                    if time.time() >= deadline:
                        raise TimeoutError("Training budget reached at a window boundary")
                    resource = check_resources(GIB+32*MIB) if idx % 25 == 0 else None
                    if torch.cuda.memory_reserved() > CACHE_RELEASE_AT:
                        torch.cuda.empty_cache()
                    batch = batches[idx]
                    inputs = prepare_inputs(pilot, lookup, schemas, batch)
                    result = pilot.step(inputs, cap, deadline)
                    if not memory_go(result):
                        raise RuntimeError("Update failed the predeclared VRAM or scaler gate")
                    row = journal.append({**result, "at": stamp(), "input_tokens": sum(len(x.ids) for x in inputs),
                                          "resources_sample": resource})
                    done = row["step"]
                    if done % CHECKPOINT_EVERY == 0 or done == len(batches):
                        check_resources(GIB+32*MIB)
                        saved = save_checkpoint(CHECKPOINTS, pilot, journal, sum(r["elapsed_seconds"] for r in journal.rows))
                        print(f"checkpoint_step={done} sha256={saved['manifest_sha256']}", flush=True)
                    if done == 1 or done % 25 == 0 or done == len(batches):
                        print(f"progress={done}/{len(batches)} examples={row['cursor_end']} elapsed_seconds={time.time()-started:.1f} "
                              f"reserved_mib={result['peak_reserved_bytes']/MIB:.0f}", flush=True)
            except BaseException as error:
                print(f"stopped={type(error).__name__} at={stamp()} last_committed_step={len(journal.rows)} "
                      f"peak_reserved={torch.cuda.max_memory_reserved()} peak_allocated={torch.cuda.max_memory_allocated()}", flush=True)
                raise
            finally:
                write_json(attempt.with_suffix(".stop.json"), {"stopped_at": stamp(), "elapsed_seconds": time.time()-started,
                                                              "durable_step_rows": len(journal.rows)})
        if len(journal.rows) != len(batches):
            raise ValueError("Epoch is incomplete")
        if not (CHECKPOINTS/f"step-{len(batches):06d}").is_dir():
            raise ValueError("Complete training requires a committed final checkpoint")
        rows = list(journal.rows)
        fingerprint_journal = journal.prefix_sha(len(rows))
        commits = checkpoint_index(journal)
    if fingerprint_journal != sha256(OUT/"training-steps.jsonl"):
        raise ValueError("Training journal bytes changed after closing the lock")
    after = pilot.measure_loss(sample, cap)
    digest_base = stream_digest(pilot.frozen)
    digest_adapter = stream_digest(pilot.adapter)
    if digest_base != base or digest_adapter == adapter or any(p.grad is not None for _,p in pilot.frozen):
        raise ValueError("Base freeze or training update verification failed")
    pilot.eval_for_generation()
    fit_inference = [prompt_proof(pilot, lookup[r["id"]], schemas[r["db_id"]]) for r in cfg["predeclared_reload_sample"]]
    target = OUT/"m1-adapter.local"
    pilot.save_adapter(target)
    verify_databases(ROOT.resolve()/"database", db_hashes)
    verify_prior()
    write_json(OUT/"checkpoints.json", commits)
    total_labels = sum(r["assistant_tokens"] for r in rows)
    data = {
        "complete": True, "at": stamp(), "config_sha256": fingerprint, "checkpoint_manifest_sha256": commits[-1]["manifest_sha256"],
        "examples": sum(r["examples"] for r in rows), "steps": len(rows), "skipped": sum(r["skipped"] for r in rows),
        "input_tokens": sum(r["input_tokens"] for r in rows), "assistant_tokens": total_labels,
        "assistant_ce_weighted": sum(r["assistant_ce"]*r["assistant_tokens"] for r in rows)/total_labels,
        "fit_before": before, "fit_after": after, "fit_inference": fit_inference,
        "step_seconds": sum(r["elapsed_seconds"] for r in rows),
        "peak_allocated_bytes": max(r["peak_allocated_bytes"] for r in rows),
        "peak_reserved_bytes": max(r["peak_reserved_bytes"] for r in rows),
        "min_sampled_gpu_free_bytes": min(r["min_sampled_gpu_free_bytes"] for r in rows),
        "max_sampled_rss_bytes": max(r["max_sampled_rss_bytes"] for r in rows),
        "base_sha256_before": base, "base_sha256_after": digest_base, "base_gradients_absent": True,
        "initial_adapter_sha256": adapter, "final_adapter_tensor_sha256": digest_adapter,
        "adapter_files": {name: {"sha256": sha256(target/name), "bytes": (target/name).stat().st_size}
                          for name in ("adapter_model.safetensors", "adapter_config.json")},
        "parameters": info, "journal_sha256": fingerprint_journal,
    }
    write_json(OUT/"training-results.json", data)
    print(json.dumps({k:v for k,v in data.items() if k not in {"parameters","fit_inference"}}, sort_keys=True), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("phase", choices=("freeze", "train"))
    args = parser.parse_args()
    {"freeze": freeze, "train": train}[args.phase]()
