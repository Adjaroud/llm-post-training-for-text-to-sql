"""M1 inference with frozen M0 prompting/scoring and a paired database bootstrap."""
import argparse
import hashlib
import json
import random
import time
from collections import Counter
from pathlib import Path
from statistics import mean

from sqlforge.audit import sha256
from sqlforge.scorer import Sandbox
from sqlforge.sprint02_data import load_json, verify_databases, write_json
from sqlforge.sprint02_m0 import CudaModel, dataset, score_example, stamp
from sqlforge.sprint02_results import RunJournal, quantile, summarize
from sqlforge.sprint03a_engine import stream_digest
from sqlforge.sprint03b_data import BASE_TENSORS, EVAL_BUDGET, GIB, MIB, OUT, S02, check_resources, digest, verify_prior
from sqlforge.sprint03b_train import kernel_flags, locked, snapshot

N = 1107
EVAL_CODE = ("sqlforge/sprint03b_eval.py", "sqlforge/sprint02_m0.py", "sqlforge/sprint02_data.py",
             "sqlforge/sprint02_results.py", "sqlforge/scorer.py")


def verify_training():
    cfg, fingerprint, _ = locked()
    result = load_json(OUT/"training-results.json")
    verified = load_json(OUT/"epoch-integrity.json")
    if (not result["complete"] or result["config_sha256"] != fingerprint or result["examples"] != cfg["fit_examples"]
            or result["steps"] != cfg["expected_optimizer_steps"] or result["base_sha256_after"] != BASE_TENSORS
            or result["skipped"] or sha256(OUT/"training-steps.jsonl") != result["journal_sha256"]
            or verified["training_journal_sha256"] != result["journal_sha256"] or not verified["complete"]):
        raise ValueError("M1 requires a complete verified epoch")
    root = OUT/"m1-adapter.local"
    for name, metadata in result["adapter_files"].items():
        if (root/name).stat().st_size != metadata["bytes"] or sha256(root/name) != metadata["sha256"]:
            raise ValueError("M1 adapter file mismatch")
    return cfg, result


def m0_rows(validation):
    rows = [json.loads(line) for line in (S02/"m0-results.jsonl").read_text(encoding="utf-8").splitlines()]
    if len(rows) != N or len(validation) != N:
        raise ValueError("Frozen M0 denominator changed")
    config = sha256(S02/"m0-config.json")
    for data, example in zip(rows, validation, strict=True):
        if (any(data[key] != value for key,value in example.identity().items())
                or data["config_sha256"] != config or data["correct"] is not (data["status"] == "correct")):
            raise ValueError("Frozen M0 IDs, statuses or configuration changed")
    return rows


def load_driver(expected):
    from peft import PeftModel
    driver = CudaModel()
    baseline = load_json(S02/"m0-config.json")["configuration"]
    actual = driver.specification()
    old_deps, current_deps = baseline.pop("packages"), actual.pop("packages")
    additions = {name:version for name,version in current_deps.items() if name not in old_deps}
    if (baseline != actual or any(current_deps.get(name) != version for name,version in old_deps.items())
            or {name.lower() for name in additions} != {"peft", "psutil", "accelerate"}):
        raise ValueError("M1 inference configuration differs from M0")
    raw_flags = kernel_flags(driver.model)
    if driver.model.is_gradient_checkpointing:
        raise ValueError("Inference base has activation checkpointing enabled")
    driver.model = PeftModel.from_pretrained(
        driver.model, OUT/"m1-adapter.local", is_trainable=False, local_files_only=True, autocast_adapter_dtype=True,
    ).eval()
    adapter, base = [], []
    for name, parameter in driver.model.named_parameters():
        is_adapter = ".lora_A." in name or ".lora_B." in name
        expected_dtype = driver.torch.float32 if is_adapter else driver.torch.float16
        if parameter.requires_grad or parameter.dtype != expected_dtype or parameter.device.type != "cuda":
            raise ValueError("Unexpected M1 inference dtype, device or trainability")
        (adapter if is_adapter else base).append((name,parameter))
    if stream_digest(base) != BASE_TENSORS or stream_digest(adapter) != expected["final_adapter_tensor_sha256"]:
        raise ValueError("Reloaded M1 tensors differ from saved evidence")
    metadata = {
        "base_dtype": "float16", "adapter_dtype": "float32", "activation_checkpointing": False,
        "m0_inference_defaults": actual, "added_packages": additions, "raw_default_kernel_modules": raw_flags,
        "adapted_default_kernel_modules": kernel_flags(driver.model), "base_and_adapter_tensor_digests_verified": True,
    }
    return driver, metadata


def check_reload(driver, recorded, examples, schemas):
    by_id = {row.id: row for row in examples}
    measured = []
    for expected in recorded:
        row = by_id[expected["id"]]
        data = snapshot(driver, row, schemas[row.db_id])
        text, exhausted, _ = driver.generate(driver.encode(row, schemas[row.db_id]))
        current = {
            **row.identity(), "logits_sha256": hashlib.sha256(memoryview(data.numpy()).cast("B")).hexdigest(),
            "greedy_sha256": hashlib.sha256(text.encode("utf-8")).hexdigest(), "cap_without_eos": exhausted,
        }
        measured.append(current)
    if measured != recorded:
        raise ValueError("Fresh M1 with unchanged M0 backend did not reproduce fit logits and greedy output")
    return measured


def gold_mask(validation, sandbox):
    # Executable, always-empty SELECT. The scorer's both_empty flag measures gold emptiness
    # independently of arity and of either model's response.
    result = {}
    for row in validation:
        status, parsed, both_empty = sandbox.score(row.db_id, row.gold, "SELECT NULL WHERE 0")
        if not parsed or status not in {"correct", "mismatch"}:
            raise ValueError("Independent gold diagnostic could not complete using frozen rules")
        result[row.id] = not both_empty
    return result


def freeze_eval():
    start = time.perf_counter()
    original = verify_prior()
    cfg, train = verify_training()
    root, _, examples, schemas, _ = dataset()
    val = examples["validation"]
    m0_rows(val)
    with Sandbox(root, {row.db_id for row in val}) as sandbox:
        mask = gold_mask(val, sandbox)
    write_json(OUT/"validation-ids.json", {"records": [e.identity() for e in val], "ordered_ids_sha256": digest([e.id for e in val])})
    write_json(OUT/"gold-nonempty.json", {"algorithm": "frozen sqlite-ex-v1 against fixed empty SELECT; both_empty flag only",
                                         "by_id": mask, "total_nonempty": sum(mask.values()), "total": len(mask)})
    driver, runtime = load_driver(train)
    verified = check_reload(driver, train["fit_inference"], examples["fit"], schemas)
    write_json(OUT/"reload.json", {"at": stamp(), "group": "fit", "checks": verified, "runtime": runtime,
                                  "final_adapter": train["adapter_files"], "wall_seconds": time.perf_counter()-start})
    eval_config = {
        "frozen_at": stamp(), "phase": "m1-validation-v1", "evaluation_budget_seconds_per_invocation": EVAL_BUDGET,
        "s02_m0_config_sha256": original["m0_config_sha256"], "s02_m0_journal_sha256": original["m0_journal_sha256"],
        "model_revision": original["model_revision"], "model_weights_sha256": original["model_weights_sha256"],
        "training_config_sha256": train["config_sha256"], "training_cap": cfg["cap"], "adapter": train["adapter_files"],
        "expected_validation": N, "expected_raw_validation": 1108, "validation_ids_sha256": digest([e.id for e in val]),
        "fit_warmup_id": load_json(S02/"pilot.json")["warmup"]["id"], "runtime": runtime,
        "s02_prompt_scorer_decoding": "unchanged", "bootstrap": {"seed": 42, "draws": 10000, "unit": "database"},
        "files_sha256": {name: sha256(OUT/name) for name in ("validation-ids.json", "gold-nonempty.json", "reload.json",
                                                           "training-results.json", "checkpoints.json", "epoch-integrity.json")},
        "code_sha256": {name: sha256(Path(name)) for name in EVAL_CODE},
    }
    write_json(OUT/"eval-config.json", eval_config)
    print(f"eval_frozen_at={eval_config['frozen_at']} fit_reload_equal={len(verified)} nonempty_gold={sum(mask.values())} "
          f"eval_config_sha256={sha256(OUT/'eval-config.json')}", flush=True)


def evaluation_inputs():
    config = load_json(OUT/"eval-config.json")
    for name, expected in config["files_sha256"].items():
        if sha256(OUT/name) != expected:
            raise ValueError("Frozen M1 evaluation file changed")
    for name, expected in config["code_sha256"].items():
        if sha256(Path(name)) != expected:
            raise ValueError("Frozen M1 evaluation code changed")
    original = verify_prior()
    if original["m0_journal_sha256"] != config["s02_m0_journal_sha256"]:
        raise ValueError("M0 journal no longer matches evaluation")
    _, training = verify_training()
    if training["config_sha256"] != config["training_config_sha256"] or training["adapter_files"] != config["adapter"]:
        raise ValueError("Final M1 no longer matches frozen evaluation")
    root, _, examples, schemas, fingerprints = dataset()
    validation = examples["validation"]
    baseline = m0_rows(validation)
    ids = load_json(OUT/"validation-ids.json")
    if ids["records"] != [row.identity() for row in validation] or ids["ordered_ids_sha256"] != config["validation_ids_sha256"]:
        raise ValueError("Frozen validation IDs changed")
    return config, training, root, examples, schemas, fingerprints, baseline


def evaluate():
    start = time.perf_counter()
    config, train, root, examples, schemas, fingerprints, _ = evaluation_inputs()
    fingerprint = sha256(OUT/"eval-config.json")
    validation = examples["validation"]
    output = OUT/"m1-results.jsonl"
    with RunJournal(output, fingerprint, validation) as journal:
        if len(journal.rows) < N:
            check_resources(GIB+32*MIB)
            driver, runtime = load_driver(train)
            if runtime != config["runtime"]:
                raise ValueError("M1 inference runtime changed")
            warmup = next(e for e in examples["fit"] if e.id == config["fit_warmup_id"])
            driver.generate(driver.encode(warmup, schemas[warmup.db_id]))
            print(f"eval_started={stamp()} rows_on_open={len(journal.rows)} config_sha256={fingerprint}", flush=True)
            with Sandbox(root, {r.db_id for r in validation}) as sandbox:
                for row in validation[len(journal.rows):]:
                    if time.perf_counter()-start >= EVAL_BUDGET:
                        print(f"eval_budget_pause={stamp()} rows={len(journal.rows)}", flush=True)
                        return 3
                    result = score_example(row, driver, schemas[row.db_id], sandbox)
                    journal.append({**result, "config_sha256": fingerprint})
                    done = len(journal.rows)
                    if done == 1 or done % 25 == 0 or done == N:
                        print(f"eval_progress={done}/{N} elapsed_seconds={time.perf_counter()-start:.1f}", flush=True)
                    if done % 50 == 0:
                        check_resources()
        vals = list(journal.rows)
        journal.stream.seek(0)
        result_hash = hashlib.file_digest(journal.stream, "sha256").hexdigest()
    if sha256(output) != result_hash:
        raise ValueError("M1 scoring journal changed after the lock was released")
    verify_databases(root, fingerprints)
    summary = summarize(vals, validation)
    if not summary["complete"]:
        raise ValueError("Expected complete M1 evaluation")
    summary.update(written_at=stamp(), config_sha256=fingerprint, result_journal_sha256=result_hash,
                   last_invocation_seconds=time.perf_counter()-start, database_hashes_unchanged=True)
    target = OUT/"m1-summary.json"
    if not target.exists():
        write_json(target, summary)
    elif load_json(target)["result_journal_sha256"] != result_hash:
        raise ValueError("M1 summary differs from committed journal")
    print(f"eval_end={stamp()} complete=True rows={N}", flush=True)
    return 0


def paired_intervals(databases, seed=42, draws=10000):
    clusters = [(d["m1_correct"]-d["m0_correct"], d["n"]) for d in databases.values()]
    rng = random.Random(seed)
    micro, macro = [], []
    for _ in range(draws):
        sampled = rng.choices(clusters, k=len(clusters))
        micro.append(sum(diff for diff, _ in sampled)/sum(n for _, n in sampled))
        macro.append(mean(diff/n for diff,n in sampled))
    return {"draws": draws, "seed": seed, "clusters": len(clusters),
            "micro": {"lower": quantile(micro, 0.025), "upper": quantile(micro, 0.975)},
            "macro": {"lower": quantile(macro, 0.025), "upper": quantile(macro, 0.975)}}


def compare(baseline, adapted, mask):
    if not baseline or len(baseline) != len(adapted) or len({r["id"] for r in baseline}) != len(baseline):
        raise ValueError("Paired rows must be nonempty and uniquely aligned")
    four = Counter({key: 0 for key in ("both_correct", "m0_only", "m1_only", "neither")})
    databases, transitions = {}, {}
    nonempty = Counter({"n": 0, "m0_correct": 0, "m1_correct": 0})
    for a,b in zip(baseline, adapted, strict=True):
        if (a["id"],a["db_id"]) != (b["id"],b["db_id"]):
            raise ValueError("Paired ID or DB mismatch")
        if a["correct"]:
            event = "both_correct" if b["correct"] else "m0_only"
        else:
            event = "m1_only" if b["correct"] else "neither"
        four[event] += 1
        db = databases.setdefault(a["db_id"], Counter({"n":0,"m0_correct":0,"m1_correct":0,"gains":0,"losses":0}))
        db.update({"n":1, "m0_correct":a["correct"], "m1_correct":b["correct"],
                   "gains":event=="m1_only", "losses":event=="m0_only"})
        transitions.setdefault(a["status"], Counter())[b["status"]] += 1
        if mask[a["id"]]:
            nonempty.update({"n":1, "m0_correct":a["correct"], "m1_correct":b["correct"]})
    databases = dict(sorted(databases.items()))
    differences = [item["m1_correct"]-item["m0_correct"] for item in databases.values()]
    return {
        "n": len(baseline), "pair_counts": four, "by_database": databases, "status_transitions": transitions,
        "delta_correct": four["m1_only"]-four["m0_only"], "delta_micro": (four["m1_only"]-four["m0_only"])/len(baseline),
        "delta_macro": mean((item["m1_correct"]-item["m0_correct"])/item["n"] for item in databases.values()),
        "improved_databases": sum(n>0 for n in differences), "degraded_databases": sum(n<0 for n in differences),
        "equal_databases": sum(n==0 for n in differences), "paired_db_bootstrap_95": paired_intervals(databases),
        "common_gold_nonempty_diagnostic": nonempty,
    }


def comparison():
    _, _, _, examples, _, _, baseline = evaluation_inputs()
    config_hash = sha256(OUT/"eval-config.json")
    journal_path = OUT/"m1-results.jsonl"
    with RunJournal(journal_path, config_hash, examples["validation"]) as journal:
        rows = list(journal.rows)
    summary = load_json(OUT/"m1-summary.json")
    if len(rows) != N or not summary["complete"] or summary["result_journal_sha256"] != sha256(journal_path):
        raise ValueError("No complete M1 journal evidence")
    m0 = load_json(S02/"m0-summary.json")
    m1_recomputed = summarize(rows, examples["validation"])
    m0_recomputed = summarize(baseline, examples["validation"])
    for published, recomputed in ((m0,m0_recomputed), (summary,m1_recomputed)):
        if any(published[key] != value for key,value in recomputed.items()):
            raise ValueError("Published summary disagrees with its benchmark journal")
    mask = load_json(OUT/"gold-nonempty.json")["by_id"]
    if mask.keys() != {r["id"] for r in baseline} or any(not isinstance(v,bool) for v in mask.values()):
        raise ValueError("Gold mask differs from paired IDs")
    report = compare(baseline, rows, mask)
    report.update(m0=m0, m1=summary, at=stamp(), eval_config_sha256=config_hash)
    write_json(OUT/"comparison.json", report)
    print(json.dumps({key: report[key] for key in (
        "n", "pair_counts", "delta_micro", "delta_macro", "paired_db_bootstrap_95", "common_gold_nonempty_diagnostic",
    )}, sort_keys=True))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("phase", choices=("freeze", "evaluate", "compare"))
    args = parser.parse_args()
    raise SystemExit({"freeze": freeze_eval, "evaluate": evaluate, "compare": comparison}[args.phase]())
