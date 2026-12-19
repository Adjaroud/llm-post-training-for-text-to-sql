"""Bounded S03A LoRA pilot. No validation benchmark or full training entry point."""
import argparse
import hashlib
import json
import shutil
import time
from pathlib import Path

from sqlforge.audit import sha256
from sqlforge.sprint02_data import ROOT, canon, load_json, verify_databases, write_json
from sqlforge.sprint02_m0 import stamp
from sqlforge.sprint03a_data import (
    CAPS, OUT, SEED, batch, encode, fit_dataset, fit_distributions, inspect_fit,
    near_cap, order_key, select, tokenizer_from_m0, verify_prior_archives,
)
from sqlforge.sprint03a_engine import FREE_FLOOR, LORA, OPTIMIZER, RESERVED_CAP, LoRAPilot, stream_digest
from sqlforge.sprint03a_journal import StepJournal

GIB = 1024**3
MIB = 1024**2
MAX_SECONDS = 45*60
ACCUM = 8
OVERFIT_STEPS = 10
PILOT_EXAMPLES = 128


def prepare():
    frozen = verify_prior_archives()
    before = {x["name"].lower(): x["version"] for x in json.loads((OUT/"packages-before.json").read_text(encoding="utf-8-sig"))}
    after = {x["name"].lower(): x["version"] for x in json.loads((OUT/"packages-after.json").read_text(encoding="utf-8-sig"))}
    added = after.keys() - before.keys()
    if any(after.get(name) != version for name, version in before.items()) or added != {"peft", "accelerate", "psutil"}:
        raise ValueError("M0 dependency drift")
    rows, schemas, _ = fit_dataset()
    lengths = inspect_fit(tokenizer_from_m0(), rows, schemas)
    stats = fit_distributions(lengths)
    write_json(OUT/"fit-length-index.local.json", lengths)
    write_json(OUT/"fit-distributions.json", stats)
    ordered = sorted(rows, key=lambda row: (lengths[row.id]["total"], order_key(row)))
    short = ordered[0]
    zero_second = next(row for row in ordered if row.db_id != short.db_id)
    longest = ordered[-1]
    plan = {
        "written_at": stamp(), "seed": SEED, "group": "fit", "short": lengths[short.id],
        "zero_update_checks": [row.identity() for row in (short, zero_second)],
        "near_cap": {cap: lengths[near_cap(lengths, cap)] for cap in CAPS},
        "long_rejection": lengths[longest.id],
        "checkpointing": "non-reentrant", "use_cache_training": False, "base_dtype": "float16",
        "adapter_dtype": "float32", "autocast_dtype": "float16",
        "lora": LORA, "optimizer": OPTIMIZER, "microbatch": 1,
        "max_reserved_bytes": RESERVED_CAP, "min_sampled_free_bytes": FREE_FLOOR,
    }
    if lengths[longest.id]["total"] <= max(CAPS):
        raise ValueError("Missing out-of-cap fit test case")
    write_json(OUT/"probe-config.json", plan)
    write_json(OUT/"preflight-proof.json", {
        **frozen, "unchanged_m0_packages": len(before), "added": {name: after[name] for name in sorted(added)},
        "fit_examples": len(rows), "validation_eligible_verified_but_not_encoded": 1107, "holdout_examples_read": 0,
    })
    print(json.dumps({"group": "fit", "exact_prefix_checks": len(rows), "by_cap": stats["by_cap"],
                      "overall": stats["overall"], "short_total": plan["short"]["total"],
                      "near_caps": {cap: item["total"] for cap, item in plan["near_cap"].items()}}, sort_keys=True))


def input_for(lookup, tokenizer, schemas, identity):
    row = lookup[identity["id"]]
    return row, encode(tokenizer, row, schemas[row.db_id])


def memory_go(metrics):
    return (not metrics["skipped"] and metrics["peak_reserved_bytes"] <= RESERVED_CAP
            and metrics["min_sampled_gpu_free_bytes"] >= FREE_FLOOR)


def probe(mode):
    import torch
    plan = load_json(OUT/"probe-config.json")
    raw, schemas, _ = fit_dataset()
    lookup = {row.id: row for row in raw}
    tokenizer = tokenizer_from_m0()
    cap = 1024 if mode == "short" else int(mode)
    out = OUT/f"probe-{mode}.json"
    if out.exists():
        raise ValueError("Probe output already exists")
    chosen = plan["short"] if mode == "short" else plan["near_cap"][mode]
    row, item = input_for(lookup, tokenizer, schemas, chosen)
    _, long = input_for(lookup, tokenizer, schemas, plan["long_rejection"])
    try:
        batch([long], cap)
    except ValueError as exc:
        if "cap" not in str(exc):
            raise
    else:
        raise ValueError("Long input should have been rejected whole")
    start = time.perf_counter()
    before = {}
    stage = "load"
    try:
        pilot = LoRAPilot()
        stage = "zero_equivalence"
        if mode == "short":
            selected = []
            for identity in plan["zero_update_checks"]:
                example = lookup[identity["id"]]
                selected.append((example, schemas[example.db_id]))
            before = pilot.compare_zero(selected)
        else:
            before = {"parameters": pilot.wrap()}
        stage = "setup"
        pilot.setup_training()
        if mode == "short":
            before["native_dense_loss_check"] = pilot.check_native_loss(item, cap)
        early = stream_digest(pilot.adapter)
        base = stream_digest(pilot.frozen) if mode == "short" else None
        stage = "optimizer_step"
        step = pilot.step([item], cap, time.time()+MAX_SECONDS)
        stage = "verification"
        changed = stream_digest(pilot.adapter) != early
        frozen_unchanged = stream_digest(pilot.frozen) == base if mode == "short" else None
        if not changed or frozen_unchanged is False or step["lora_factor_grad_norms_unscaled"]["B"] <= 0:
            raise ValueError("LoRA adapter update or base freeze check failed")
        proof = {
            "status": "go" if memory_go(step) else "threshold_failed", "group": row.group, "example": chosen,
            "cap": cap, "out_of_cap_rejected_without_trim": True, "before": before, "step": step,
            "adapter_changed": changed, "base_digest_before": base, "base_unchanged": frozen_unchanged,
            "elapsed_with_load_seconds": time.perf_counter()-start, "timestamp": stamp(),
        }
    except torch.cuda.OutOfMemoryError:
        proof = {"status": "oom", "at": stage, "example": chosen, "cap": cap, "group": "fit",
                 "peak_allocated_bytes": torch.cuda.max_memory_allocated() if torch.cuda.is_initialized() else None,
                 "peak_reserved_bytes": torch.cuda.max_memory_reserved() if torch.cuda.is_initialized() else None,
                 "elapsed_with_load_seconds": time.perf_counter()-start, "timestamp": stamp()}
    write_json(out, proof)
    print(json.dumps(proof, sort_keys=True))
    return 0 if proof["status"] == "go" else 3


def freeze():
    available = []
    initial = load_json(OUT/"probe-short.json")
    if initial["status"] != "go":
        raise RuntimeError("Short CUDA step has not passed")
    for cap in CAPS:
        path = OUT/f"probe-{cap}.json"
        if path.is_file() and load_json(path)["status"] == "go":
            available.append(cap)
    if not available:
        raise RuntimeError("No compatible near-cap CUDA step")
    cap = max(available)
    rows, _, _ = fit_dataset()
    lengths = load_json(OUT/"fit-length-index.local.json")
    overfit, selected = select(rows, lengths, cap)
    stats = load_json(OUT/"fit-distributions.json")["by_cap"][str(cap)]
    config = {
        "timestamp": stamp(), "seed": SEED, "group": "fit", "cap": cap, "coverage": stats,
        "lora": LORA, "optimizer": OPTIMIZER, "microbatch": 1, "accumulation": ACCUM,
        "overfit_steps": OVERFIT_STEPS, "pilot_steps": PILOT_EXAMPLES//ACCUM,
        "training_deadline_seconds": MAX_SECONDS, "selective_logits": "Qwen logits_to_keep tensor of shifted label positions",
        "reduction": "sum float32 assistant CE / total assistant labels in optimizer window",
        "base_dtype": "float16", "adapter_dtype": "float32", "checkpointing": "non-reentrant",
        "hub_kernels": False, "attention": "sdpa", "offload": False,
        "inference_unchanged": {"max_input_tokens": 4096, "max_output_tokens": 160, "greedy": True},
        "source_sha256": {name: sha256(Path(name)) for name in (
            "sqlforge/sprint03a_data.py", "sqlforge/sprint03a_engine.py", "sqlforge/sprint03a.py",
            "sqlforge/sprint03a_journal.py",
        )},
        "proof_sha256": {name: sha256(OUT/name) for name in (
            "preflight-proof.json", "fit-distributions.json", "probe-config.json", "probe-short.json", f"probe-{cap}.json",
        )},
        "overfit": [lengths[row.id] for row in overfit], "pilot": [lengths[row.id] for row in selected],
        "fit_only": True, "pilot_distinct_databases": len({row.db_id for row in selected}),
        "selection_policy": "Overfit fit-length octiles with different databases where possible. Pilot includes the "
                            "longest sequence and longest assistant target, then spreads examples by database and length.",
    }
    write_json(OUT/"pilot-config.json", config)
    print(f"frozen_at={config['timestamp']} cap={cap} pilot_databases={config['pilot_distinct_databases']} "
          f"pilot_config_sha256={sha256(OUT/'pilot-config.json')}")


def locked_configuration():
    path = OUT/"pilot-config.json"
    config = load_json(path)
    if any(sha256(Path(name)) != digest for name, digest in config["source_sha256"].items()):
        raise ValueError("Pilot code differs from the frozen configuration")
    if any(sha256(OUT/name) != digest for name, digest in config["proof_sha256"].items()):
        raise ValueError("Pilot proof hashes changed")
    if config["group"] != "fit" or config["accumulation"] != ACCUM or len(config["pilot"]) != PILOT_EXAMPLES:
        raise ValueError("Unexpected frozen pilot scope")
    return config, sha256(path)


def prompt_proof(pilot, row, schema):
    logits = pilot.snapshot_prompt(row, schema)
    text, exhausted = pilot.greedy(row, schema)
    return {
        **row.identity(),
        "logits_sha256": hashlib.sha256(memoryview(logits.numpy()).cast("B")).hexdigest(),
        "greedy_sha256": hashlib.sha256(text.encode("utf-8")).hexdigest(),
        "cap_without_eos": exhausted,
    }


def reload_adapter(config, config_hash, lookup, schemas):
    from peft import PeftModel
    before = load_json(OUT/"pilot-results.json")
    path = OUT/"local-adapter"
    for name, evidence in before["adapter_files"].items():
        if sha256(path/name) != evidence["sha256"]:
            raise ValueError("Saved adapter bytes changed")
    fresh = LoRAPilot()
    fresh.model = PeftModel.from_pretrained(fresh.base, path, is_trainable=False,
                                            local_files_only=True, autocast_adapter_dtype=True)
    fresh.driver.model = fresh.model
    fresh.model.eval()
    fresh.adapter = fresh.parameters(adapter=True)
    fresh.frozen = fresh.parameters(adapter=False)
    if any(p.requires_grad for _, p in fresh.model.named_parameters()):
        raise ValueError("Reloaded inference model has trainable parameters")
    if (stream_digest(fresh.frozen) != before["base_sha256_after"]
            or stream_digest(fresh.adapter) != before["adapter_sha256_after"]):
        raise ValueError("Reloaded tensors differ from saved tensors")
    cases = []
    for record in before["fit_inference"]:
        example = lookup[record["id"]]
        cases.append(prompt_proof(fresh, example, schemas[example.db_id]))
    if cases != before["fit_inference"]:
        raise ValueError("Reloaded fit logits or greedy output differ from original adapter")
    verify_prior_archives()
    result = {
        "timestamp": stamp(), "config_sha256": config_hash, "adapter_tensors_equal": True, "base_tensors_equal": True,
        "fit_examples": len(cases), "exact_logits_and_greedy_equal": True, "parameters": fresh.parameter_info(),
        "safetensors_training_adapter_sha256": before["adapter_files"]["adapter_model.safetensors"]["sha256"],
        "zero_trainable_parameters_in_inference": True, "model_files_unchanged": True,
    }
    write_json(OUT/"reload.json", result)
    print(json.dumps({key: value for key, value in result.items() if key != "parameters"}, sort_keys=True))


def train_phase(phase):
    import torch
    config, config_hash = locked_configuration()
    dataset, schemas, database_hashes = fit_dataset()
    lookup = {row.id: row for row in dataset}
    if phase == "reload":
        return reload_adapter(config, config_hash, lookup, schemas)
    if shutil.disk_usage(OUT).free < GIB+48*MIB:
        raise RuntimeError("Storage below pilot margin")
    clock = OUT/"training-clock.json"
    if phase == "overfit":
        write_json(clock, {"started_at": stamp(), "deadline_unix": time.time()+MAX_SECONDS,
                           "config_sha256": config_hash})
    else:
        overfit_evidence = load_json(OUT/"overfit-results.json")
        if overfit_evidence["status"] != "complete" or overfit_evidence["config_sha256"] != config_hash:
            raise ValueError("Overfit phase did not complete successfully")
    deadline = load_json(clock)["deadline_unix"]
    cap = config["cap"]
    phase_start = time.perf_counter()
    pilot = LoRAPilot()
    details = pilot.wrap()
    base_before = stream_digest(pilot.frozen)
    early = stream_digest(pilot.adapter)
    initial = load_json(OUT/"probe-short.json")
    if base_before != initial["base_digest_before"]:
        raise ValueError("Train phase did not start from original M0 tensors")
    if phase == "pilot" and (early != overfit_evidence["adapter_sha256_before"] or early == overfit_evidence["adapter_sha256_after"]):
        raise ValueError("Independent pilot adapter was not freshly initialized")
    subset = config[phase]
    tokenizer = pilot.driver.tokenizer
    inputs = [input_for(lookup, tokenizer, schemas, identity)[1] for identity in subset]
    pilot.setup_training()
    measure = inputs if phase == "overfit" else [inputs[i] for i in range(0, len(inputs), len(inputs)//8)]
    ce_before = pilot.measure_loss(measure, cap)
    windows = [inputs]*OVERFIT_STEPS if phase == "overfit" else [inputs[i:i+ACCUM] for i in range(0,len(inputs),ACCUM)]
    with StepJournal(OUT/f"{phase}-steps.jsonl", config_hash) as journal:
        if journal.rows:
            raise ValueError("Refusing to overwrite an existing training run without optimizer state")
        try:
            for step in windows:
                result = pilot.step(step, cap, deadline)
                journal.append({"at": stamp(), **result, "passed_memory_gate": memory_go(result),
                                "input_tokens": sum(len(item.ids) for item in step)})
                print(f"{phase} step={len(journal.rows)}/{len(windows)} ce={result['assistant_ce']:.6f} "
                      f"reserved_mib={result['peak_reserved_bytes']/MIB:.1f}", flush=True)
                if not memory_go(result):
                    raise RuntimeError("Step failed VRAM margin or gradient scale")
        except (torch.cuda.OutOfMemoryError, TimeoutError, FloatingPointError, RuntimeError) as error:
            write_json(OUT/f"{phase}-failure.json", {
                "config_sha256": config_hash, "type": type(error).__name__, "phase": phase,
                "steps_logged": len(journal.rows), "timestamp": stamp(), "journal_sha256": journal.digest(),
                "peak_allocated_bytes": torch.cuda.max_memory_allocated(), "peak_reserved_bytes": torch.cuda.max_memory_reserved(),
            })
            raise
        records, journal_hash = journal.rows, journal.digest()
    ce_after = pilot.measure_loss(measure, cap)
    base_after = stream_digest(pilot.frozen)
    adapter_after = stream_digest(pilot.adapter)
    if base_before != base_after or adapter_after == early or any(p.grad is not None for _, p in pilot.frozen):
        raise ValueError("Frozen weights or LoRA update verification failed")
    verify_databases(ROOT.resolve()/"database", database_hashes)
    result = {
        "timestamp": stamp(), "status": "complete", "group": "fit", "config_sha256": config_hash,
        "steps": len(records), "skipped": sum(row["skipped"] for row in records),
        "examples_seen": sum(row["examples"] for row in records), "unique_examples": len(inputs),
        "input_tokens": sum(row["input_tokens"] for row in records), "assistant_tokens": sum(row["assistant_tokens"] for row in records),
        "step_seconds": sum(row["elapsed_seconds"] for row in records), "wall_seconds": time.perf_counter()-phase_start,
        "peak_allocated_bytes": max(row["peak_allocated_bytes"] for row in records),
        "peak_reserved_bytes": max(row["peak_reserved_bytes"] for row in records),
        "min_sampled_gpu_free_bytes": min(row["min_sampled_gpu_free_bytes"] for row in records),
        "max_sampled_rss_bytes": max(row["max_sampled_rss_bytes"] for row in records),
        "before": ce_before, "after": ce_after, "base_sha256_before": base_before, "base_sha256_after": base_after,
        "adapter_sha256_before": early, "adapter_sha256_after": adapter_after, "journal_sha256": journal_hash,
        "base_gradients_absent": True, "parameter_counts": details,
    }
    if phase == "pilot":
        pilot.eval_for_generation()
        chosen = config["pilot"][:2]
        fit_inference = [prompt_proof(pilot, lookup[record["id"]], schemas[record["db_id"]]) for record in chosen]
        target = OUT/"local-adapter"
        pilot.save_adapter(target)
        result["fit_inference"] = fit_inference
        result["adapter_files"] = {name: {"sha256": sha256(target/name), "bytes": (target/name).stat().st_size}
                                   for name in ("adapter_model.safetensors", "adapter_config.json")}
        result["combined_elapsed_seconds"] = MAX_SECONDS - (deadline-time.time())
        if result["combined_elapsed_seconds"] > MAX_SECONDS:
            raise TimeoutError("Combined technical training budget exceeded")
    write_json(OUT/f"{phase}-results.json", result)
    print(json.dumps({k:v for k,v in result.items() if k not in {"parameter_counts", "fit_inference"}}, sort_keys=True))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("phase", choices=("prepare", "probe", "freeze", "overfit", "pilot", "reload"))
    parser.add_argument("case", nargs="?", choices=("short", "768", "1024", "1536"))
    args = parser.parse_args()
    if args.phase == "probe":
        if not args.case:
            parser.error("Choose a probe case")
        return probe(args.case)
    if args.phase == "prepare":
        return prepare()
    if args.phase == "freeze":
        return freeze()
    return train_phase(args.phase)


if __name__ == "__main__":
    raise SystemExit(main())
