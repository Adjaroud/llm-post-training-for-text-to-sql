"""Fit-only supervision using the exact reviewed M0 chat serialization."""
import hashlib
from collections import Counter, defaultdict
from dataclasses import dataclass
from pathlib import Path
from zipfile import ZipFile

from sqlforge.audit import sha256
from sqlforge.sprint02_data import ROOT, load_json, load_verified, messages, schemas_for
from sqlforge.sprint02_m0 import cache_dir, verify_model
from sqlforge.sprint02_results import distribution

OUT = Path("outputs/sprint03a")
S02 = Path("outputs/sprint02")
SEED = 42
PAD = 151643
EOS = 151645
IGNORE = -100
CAPS = (768, 1024, 1536)
PRIOR = {
    "01": "0fb18264e95fc3f3d4c0f693821dd3394d2ca4576b74fdc0cd5f7c6bb4e694c4",
    "02": "6893b5734a6d9efb38e3a0f2726b51dab8ad6a697acd7e7f35f0e73ec18e75da",
}
BASELINE_CONFIG = "4a30131bae07bc2d6993d62dc14f5d6fc4324c84ec66e6abcd46f806b179ff52"
BASELINE_JOURNAL = "d63e513e398d01b54973d75bd72bb638a82546eeb16812f8d2e510063b2a7414"


@dataclass(frozen=True)
class Encoded:
    ids: tuple
    labels: tuple
    prompt_tokens: int
    sql_tokens: int
    suffix_tokens: int

    @property
    def supervised_tokens(self):
        return self.sql_tokens + 1


def verify_prior_archives():
    for sprint, expected in PRIOR.items():
        path = Path(f"SQLForge_sprint{sprint}_review.zip")
        if sha256(path) != expected:
            raise ValueError(f"Sprint {sprint} ZIP changed")
        with ZipFile(path) as archive:
            for name in archive.namelist():
                earlier = archive.read(name)
                if (Path(f"to_send/sprint{sprint}") / name).read_bytes() != earlier:
                    raise ValueError(f"Sprint {sprint} delivery changed")
                if name.startswith(("outputs/", "sqlforge/", "tests/")) and Path(name).read_bytes() != earlier:
                    raise ValueError(f"Sprint {sprint} original artifact changed")
    config = load_json(S02 / "m0-config.json")
    if sha256(S02 / "m0-config.json") != BASELINE_CONFIG or sha256(S02 / "m0-results.jsonl") != BASELINE_JOURNAL:
        raise ValueError("Frozen M0 config or journal changed")
    for name, digest in config["configuration_files_sha256"].items():
        if sha256(S02 / name) != digest:
            raise ValueError("Frozen M0 evidence changed")
    for name, digest in config["code_sha256"].items():
        if sha256(Path(name)) != digest:
            raise ValueError("Frozen M0 code changed")
    identity = verify_model()
    if identity["revision"] != "ea3f2471cf1b1f0db85067f1ef93848e38e88c25":
        raise ValueError("Unexpected M0 revision")
    hash_weights = identity["files"]["model.safetensors"]["sha256"]
    if hash_weights != "f9523886352217ded3aeeef552b381af79d568c6d49a4b9e423288cea56b0a44":
        raise ValueError("Unexpected M0 weights")
    return {"archives": PRIOR, "m0_config_sha256": BASELINE_CONFIG, "m0_journal_sha256": BASELINE_JOURNAL,
            "model_revision": identity["revision"], "model_weights_sha256": hash_weights,
            "exclusions_sha256": sha256(S02 / "exclusions.json")}


def eligible_fit(examples, exclusions):
    remaining = [row for row in examples if row.group == "fit" and row.id not in exclusions]
    return remaining


def fit_dataset():
    rows, metadata, fingerprints = load_verified()
    exclusions = load_json(S02 / "exclusions.json")
    exclude = {item["id"] for item in exclusions["entries"]}
    if Counter(item["group"] for item in exclusions["entries"]) != {"fit": 2, "validation": 1} or len(exclude) != 3:
        raise ValueError("Frozen exclusions inconsistent")
    examples = eligible_fit(rows, exclude)
    if len(examples) != 5890 or sum(row.group == "validation" and row.id not in exclude for row in rows) != 1107:
        raise ValueError("Reviewed denominators changed")
    if not exclude <= {row.id for row in rows}:
        raise ValueError("Frozen exclusions no longer match record IDs")
    dbs = {example.db_id for example in examples}
    fit_metadata = {db: metadata[db] for db in dbs}
    root = ROOT.resolve(strict=True) / "database"
    schemas, _ = schemas_for(root, fit_metadata)
    return examples, schemas, {db: fingerprints[db] for db in dbs}


def tokenizer_from_m0():
    import os
    os.environ["HF_HOME"] = str((OUT / "cache/hf").resolve())
    os.environ["HF_HUB_OFFLINE"] = "1"
    os.environ["HF_HUB_DISABLE_TELEMETRY"] = "1"
    os.environ["HF_HUB_DISABLE_IMPLICIT_TOKEN"] = "1"
    os.environ["TOKENIZERS_PARALLELISM"] = "false"
    from transformers import AutoTokenizer
    tokenizer = AutoTokenizer.from_pretrained(cache_dir(), local_files_only=True, trust_remote_code=False, use_fast=True)
    expected = load_json(S02 / "m0-config.json")["configuration"]["template_sha256"]
    if hashlib.sha256(tokenizer.chat_template.encode()).hexdigest() != expected:
        raise ValueError("Tokenizer template differs from M0")
    if tokenizer.pad_token_id != PAD or tokenizer.eos_token_id != EOS or tokenizer.convert_tokens_to_ids("<|im_end|>") != EOS:
        raise ValueError("Unexpected chat EOS/padding")
    return tokenizer


def ids_for(tokenizer, chat, generate):
    return tuple(tokenizer.apply_chat_template(
        chat, tokenize=True, add_generation_prompt=generate, return_dict=False, truncation=False,
    ))


def encode(tokenizer, example, schema):
    if example.group != "fit":
        raise ValueError("Supervision is restricted to fit")
    chat = messages(example.question, schema)
    gold = example.gold
    if not gold.strip():
        raise ValueError("Empty completion")
    reserved = tokenizer.all_special_tokens
    if any(token and token in text for token in reserved for text in [*map(lambda m: m["content"], chat), gold]):
        raise ValueError("Reserved chat control token in content")
    prompt = ids_for(tokenizer, chat, True)
    full = ids_for(tokenizer, [*chat, {"role": "assistant", "content": gold}], False)
    if not prompt or full[:len(prompt)] != prompt:
        raise ValueError("M0 prompt is not an exact prefix of the native assistant rendering")
    tail = full[len(prompt):]
    if tail.count(EOS) != 1 or tail.index(EOS) == 0:
        raise ValueError("No unique assistant EOS after nonempty SQL")
    e = tail.index(EOS)
    suffix = tail[e+1:]
    newline = tuple(tokenizer.encode("\n", add_special_tokens=False))
    if suffix not in ((), newline) or PAD in tail[:e+1]:
        raise ValueError("Unexpected assistant suffix")
    labels = (IGNORE,) * len(prompt) + tail[:e+1] + (IGNORE,) * len(suffix)
    return Encoded(full, labels, len(prompt), e, len(suffix))


def batch(rows, cap):
    maximum = max(len(row.ids) for row in rows)
    if maximum > cap:
        raise ValueError("Sequence exceeds curriculum cap; no truncation")
    values, labels, attention = [], [], []
    for row in rows:
        n = len(row.ids)
        pad = maximum - n
        values.append([*row.ids, *([PAD] * pad)])
        labels.append([*row.labels, *([IGNORE] * pad)])
        attention.append([1] * n + [0] * pad)
    return {"input_ids": values, "labels": labels, "attention_mask": attention}


def shifted_positions(labels):
    return [(i-1, token) for i, token in enumerate(labels) if i and token != IGNORE]


def order_key(example):
    return hashlib.sha256(f"{SEED}:{example.id}".encode()).digest()


def near_cap(lengths, cap):
    return max((k for k, item in lengths.items() if item["total"] <= cap),
               key=lambda k: (lengths[k]["total"], lengths[k]["supervised"], -lengths[k]["index"]))


def inspect_fit(tokenizer, examples, schemas):
    measurements = {}
    for row in examples:
        item = encode(tokenizer, row, schemas[row.db_id])
        measurements[row.id] = {
            **row.identity(), "prompt": item.prompt_tokens, "sql": item.sql_tokens, "total": len(item.ids),
            "supervised": item.supervised_tokens, "suffix": item.suffix_tokens,
        }
    return measurements


def fit_distributions(measurements):
    by_db = defaultdict(list)
    vals = list(measurements.values())
    for row in vals:
        by_db[row["db_id"]].append(row)

    def stats(rows):
        return {
            **{name: distribution(r[name] for r in rows) for name in ("prompt", "sql", "total")},
            "include_at_cap": {cap: sum(r["total"] <= cap for r in rows) for cap in CAPS},
        }

    return {
        "group": "fit", "examples": len(vals), "exact_prompt_prefix_checks": len(vals),
        "assistant_suffix_counts": dict(Counter(r["suffix"] for r in vals)),
        "overall": stats(vals), "by_database": {db: stats(rows) for db, rows in sorted(by_db.items())},
        "by_cap": {cap: {
            "included": sum(r["total"] <= cap for r in vals),
            "excluded_from_curriculum": sum(r["total"] > cap for r in vals),
            "fraction": sum(r["total"] <= cap for r in vals) / len(vals),
        } for cap in CAPS},
    }


def select(examples, lengths, cap):
    allowed = [row for row in examples if row.group == "fit" and lengths[row.id]["total"] <= cap]
    if len(allowed) < 136:
        raise ValueError("Too few fit examples at chosen cap")
    ranked = sorted(allowed, key=lambda row: (lengths[row.id]["total"], order_key(row)))
    near = near_cap(lengths, cap)
    most_labels = max(ranked, key=lambda row: (lengths[row.id]["supervised"], -row.index)).id
    stress_cases = {near, most_labels}
    overfit = []
    for bin_index in range(8):
        a = len(ranked) * bin_index // 8
        b = len(ranked) * (bin_index + 1) // 8
        used = {row.db_id for row in overfit}
        available = [row for row in ranked[a:b] if row.id not in stress_cases]
        options = [row for row in available if row.db_id not in used]
        overfit.append(min(options or available, key=order_key))
    groups = defaultdict(list)
    for row in ranked:
        if row not in overfit:
            groups[row.db_id].append(row)
    picked = [row for row in ranked if row.id in stress_cases]
    stress_databases = {row.db_id for row in picked}
    for sequence, candidates in enumerate(groups.values()):
        if candidates[0].db_id in stress_databases:
            continue
        position = round((sequence % 8) * (len(candidates) - 1) / 7)
        picked.append(candidates[position])
    remainder = sorted((row for row in allowed if row not in overfit and row not in picked), key=order_key)
    picked = sorted((picked + remainder)[:128], key=order_key)
    if len({r.id for r in [*overfit, *picked]}) != 136:
        raise ValueError("Technical sets are not disjoint")
    return overfit, picked
