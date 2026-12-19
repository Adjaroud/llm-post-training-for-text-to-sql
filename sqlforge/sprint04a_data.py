"""Fit-only source projection, preserved-state checks and preference-pool protocol."""
import hashlib
import json
import re
import runpy
from collections import Counter, defaultdict
from pathlib import Path
from zipfile import ZipFile

from sqlforge.audit import sha256
from sqlforge.scorer import Sandbox
from sqlforge.sprint02_data import ROOT, load_json, partition_map, record_id, schemas_for, verify_databases, write_json
from sqlforge.sprint02_m0 import stamp
from sqlforge.sprint03a_data import encode, inspect_fit, tokenizer_from_m0
from sqlforge.sprint03b_data import GIB, MIB, check_resources, digest, packages_match, verify_prior

OUT = Path("outputs/sprint04a")
PREV = Path("outputs/sprint03b")
S02 = Path("outputs/sprint02")
SEED = 42
CAP = 3200
TARGET_LIMIT = 160
GREEDY_LIMIT = 1536
SAMPLE_LIMIT = 384
GEN_SECONDS = 3600
REF_SECONDS = 1500
PILOT_SECONDS = 1200
ARCHIVE = "b624f9e9020cb5789159afc328fe34f7e86d7c7d63997ef23a3fc5a2f161c51f"
M1_WEIGHTS = "6e4421a950c32b746c7d4515871cf887c1dfa65ee0282139003cc25872d91e67"
M1_TENSORS = "33f6fc429bdeba30021e7136a47bffbfc9168bff08416e6510dcb0db721928e2"
M1_TRAIN = "8f51c5ee768ed0f9c49b2029b116c8d0b82b31de72c1b321f266e5dcd124b855"
M1_EVAL = "0e01103f31839beefcd6fb95759cd36753f06ea9aadeb7663545363ad85a1547"
M1_JOURNAL = "c8e33bc3793ea38068f8568b5c0af4c7dd462941bd3aa816b6971f632c05f7db"

SQL_UNITS = re.compile(r"""--[^\n]*|/\*.*?\*/|'(?:''|[^'])*'|"(?:""|[^"])*"|`(?:``|[^`])*`|\[[^\]]*\]|[A-Za-z_][A-Za-z_0-9$]*|\S""", re.S)
VOLATILE = {"random", "randomblob", "current_timestamp", "current_time", "current_date",
            "changes", "total_changes", "last_insert_rowid"}


def words(sql):
    return [token.lower() for token in SQL_UNITS.findall(sql)
            if not token.startswith(("--", "/*")) and re.fullmatch(r"[a-zA-Z_][\w$]*", token)]


def ambiguity(sql, *, gold):
    tokens = words(sql)
    if VOLATILE.intersection(tokens) or (
        {"date", "time", "datetime", "julianday", "strftime", "unixepoch"}.intersection(tokens)
        and (re.search(r"(?i)'now'|\blocaltime\b", sql)
             or re.search(r"(?i)\b(?:date|time|datetime|julianday|unixepoch)\s*\(\s*\)", sql))
    ):
        return "volatile_sql"
    ordered = any(a == "order" and b == "by" for a,b in zip(tokens,tokens[1:]))
    if "limit" in tokens:
        return "limit_tie_risk" if ordered else "limit_without_order"
    if gold and ordered:
        return "explicit_order_tie_risk"
    return None


def match_file(path, expected):
    if sha256(path) != expected:
        raise ValueError(f"Unexpected digest for {path.name}")


def audit_membership():
    audit = load_json(Path("outputs/sprint01/audit.json"))
    return audit, partition_map(audit)


def verified_fit():
    """Use S03A identities and schema functions with DB-first projection of the common train container."""
    audit, membership = audit_membership()
    root = ROOT.resolve(strict=True)
    for name in ("train_spider.json", "tables.json"):
        match_file(root/name, audit["source_sha256"][name])
    frozen = load_json(S02/"exclusions.json")["entries"]
    if Counter(row["group"] for row in frozen) != {"fit":2, "validation":1}:
        raise ValueError("Frozen exclusions no longer match their groups")
    omitted = {entry["id"]: entry for entry in frozen if entry["group"] == "fit"}
    lookup = {}
    seen_excluded = set()
    for index,row in enumerate(load_json(root/"train_spider.json")):
        # The source puts fit and internal validation in one JSON container. Only
        # db_id is consulted until this gate has ruled in the fit record.
        if membership.get(row["db_id"]) != "fit":
            continue
        example = record_id(index,row,"fit")
        if example.id in omitted:
            if any(example.identity()[key] != omitted[example.id][key] for key in example.identity()):
                raise ValueError("Unexpected fit exclusion identity")
            seen_excluded.add(example.id)
            continue
        lookup[example.id] = example
    expected = load_json(PREV/"curriculum.json")["records"]
    if len(lookup) != 5890 or seen_excluded != omitted.keys() or {r["id"] for r in expected} != lookup.keys():
        raise ValueError("Fit projection differs from the frozen curriculum")
    if any(any(r[key] != value for key,value in lookup[r["id"]].identity().items()) for r in expected):
        raise ValueError("Fit record identity changed")
    dbs = {db for db,group in membership.items() if group == "fit"}
    metadata = {row["db_id"]:row for row in load_json(root/"tables.json") if row["db_id"] in dbs}
    fingerprints = {db:audit["database_sha256"][db] for db in dbs}
    if set(metadata) != dbs or len(dbs) != 119:
        raise ValueError("Fit DB count changed")
    database_root = root/"database"
    verify_databases(database_root,fingerprints)
    schemas,_ = schemas_for(database_root, metadata)
    return lookup, schemas, database_root, fingerprints


def validate_scope(ids, lookup, sealed_ids, sealed_dbs):
    actual = [lookup[row["id"]] for row in ids]
    if any(row.group != "fit" or row.id in sealed_ids or row.db_id in sealed_dbs for row in actual):
        raise ValueError("Non-fit identity in preference scope")
    if len({row.id for row in actual}) != len(ids):
        raise ValueError("Duplicate prompt identity")
    if any(item["db_id"] != row.db_id for item,row in zip(ids,actual,strict=True)):
        raise ValueError("Prompt DB identity mismatch")


def historical_validation():
    records = load_json(PREV/"validation-ids.json")["records"]
    identity = [(row["id"],row["db_id"],row["record_sha256"],row["index"]) for row in records]
    if len(identity) != 1107 or len({row[0] for row in identity}) != 1107 or len({row[1] for row in identity}) != 21:
        raise ValueError("Frozen validation identity changed")
    for journal, config in ((S02/"m0-results.jsonl", sha256(S02/"m0-config.json")), (PREV/"m1-results.jsonl", M1_EVAL)):
        rows = [json.loads(line) for line in journal.read_text(encoding="utf-8").splitlines()]
        found = [(row["id"],row["db_id"],row["record_sha256"],row["index"]) for row in rows]
        if found != identity or any(row["config_sha256"] != config for row in rows):
            raise ValueError("Frozen validation journal rows differ from metadata")
    _, membership = audit_membership()
    if {r[1] for r in identity} != {db for db,group in membership.items() if group == "validation"}:
        raise ValueError("Frozen validation DB metadata differs")
    return {r[0] for r in identity}, {db for db,group in membership.items() if group != "fit"}


def verify_history(*, replay=False):
    prior = verify_prior()
    path = Path("SQLForge_sprint03b_review.zip")
    match_file(path, ARCHIVE)
    with ZipFile(path) as archive:
        files = archive.namelist()
        manifest = dict((name,checksum) for checksum,name in (
            line.split("  ",1) for line in archive.read("MANIFEST.sha256").decode().splitlines()
        ))
        if len(files) != 64 or set(files) != manifest.keys() | {"MANIFEST.sha256"} or archive.testzip() is not None:
            raise ValueError("S03B manifest disagrees with archive")
        for name in files:
            data = archive.read(name)
            if manifest.get(name, hashlib.sha256(data).hexdigest()) != hashlib.sha256(data).hexdigest():
                raise ValueError("S03B archive member differs from manifest")
            if (Path("to_send/sprint03b")/name).read_bytes() != data:
                raise ValueError("S03B staged archive has changed")
            if name.startswith(("outputs/", "tests/", "sqlforge/")) and Path(name).read_bytes() != data:
                raise ValueError("An original S03B artifact has changed")
    for name, expected in (("training-config.json",M1_TRAIN), ("eval-config.json",M1_EVAL), ("m1-results.jsonl",M1_JOURNAL),
                           ("m1-adapter.local/adapter_model.safetensors",M1_WEIGHTS)):
        match_file(PREV/name,expected)
    for name, evidence in load_json(PREV/"training-results.json")["adapter_files"].items():
        match_file(PREV/"m1-adapter.local"/name,evidence["sha256"])
    for cfg in ("eval-config.json","training-config.json"):
        frozen = load_json(PREV/cfg)
        for name, expected in frozen["code_sha256"].items():
            match_file(Path(name),expected)
        for name, expected in frozen.get("files_sha256",frozen.get("evidence_sha256",{})).items():
            match_file(PREV/name,expected)
    steps = (PREV/"training-steps.jsonl").read_bytes().splitlines(keepends=True)
    checkpoints = load_json(PREV/"checkpoints.json")
    if len(checkpoints) != 8 or len(steps) != 737:
        raise ValueError("Earlier checkpoint evidence incomplete")
    for point in checkpoints:
        root = PREV/"epoch/checkpoints"/point["name"]
        match_file(root/"manifest.json",point["manifest_sha256"])
        for name,evidence in point["members"].items():
            match_file(root/name,evidence["sha256"])
        if hashlib.sha256(b"".join(steps[:point["steps"]])).hexdigest() != point["journal_prefix_sha256"]:
            raise ValueError("Earlier checkpoint cursor and journal disagree")
    sealed, _ = historical_validation()
    if replay:
        callback = runpy.run_path(str(PREV/"verify_epoch.py"))["verify"]
        touched = []
        def verify_only(path, payload):
            if load_json(path) != payload:
                raise ValueError("Replayed S03B callback differs from frozen evidence")
            touched.append(path.name)
        callback.__globals__["write_json"] = verify_only
        callback()
        if sorted(touched) != ["epoch-integrity.json","loss-rolling25.json"]:
            raise ValueError("Prior verify callback did not finish")
    return {**prior, "s03b_zip_sha256":ARCHIVE, "m1_adapter_sha256":M1_WEIGHTS, "m1_tensor_sha256":M1_TENSORS,
            "m1_train_sha256":M1_TRAIN, "m1_eval_sha256":M1_EVAL, "m1_journal_sha256":M1_JOURNAL,
            "prior_checkpoint_count":len(checkpoints), "validation_ids_verified_from_metadata_only":len(sealed)}


def quota(sizes, target, *, mandatory):
    minimum = int(mandatory)
    if target < minimum*len(sizes) or target>sum(sizes.values()) or any(v<minimum for v in sizes.values()):
        raise ValueError("Impossible stratified quota")
    remainder = target-minimum*len(sizes)
    total = sum(v-minimum for v in sizes.values())
    allocations = {k:minimum for k in sizes}
    if not remainder:
        return allocations
    residual = {}
    for name,size in sizes.items():
        floor,resid = divmod(remainder*(size-minimum),total)
        allocations[name] += floor
        residual[name] = resid
    order = sorted(sizes,key=lambda k:(-residual[k],seed_key(k)))
    for name in order[:target-sum(allocations.values())]:
        allocations[name] += 1
    return allocations


def seed_key(value):
    return hashlib.sha256(f"{SEED}:{value}".encode()).hexdigest()


def length_class(row):
    prompt = "short" if row["prompt"] <= 384 else "medium" if row["prompt"] <= 768 else "long"
    answer = "short" if row["sql"] <= 24 else "medium" if row["sql"] <= 64 else "long"
    return f"{prompt}:{answer}"


def choose_pool(eligible):
    by_db = defaultdict(list)
    for item in eligible:
        by_db[item["db_id"]].append(item)
    quotas = quota({db:len(rows) for db,rows in by_db.items()}, min(GREEDY_LIMIT,len(eligible)), mandatory=True)
    selected, tables = [], {}
    for db,rows in sorted(by_db.items()):
        classes = defaultdict(list)
        for row in rows:
            classes[length_class(row)].append(row)
        per_class = quota({key:len(group) for key,group in classes.items()},quotas[db],mandatory=False)
        for label,group in classes.items():
            selected.extend(sorted(group,key=lambda row:seed_key(row["id"]))[:per_class[label]])
        tables[db] = {"eligible":len(rows),"selected":quotas[db],"by_length":per_class}
    return sorted(selected,key=lambda row:seed_key(row["id"])), tables


def prepare():
    prior = verify_history(replay=True)
    packages = packages_match()
    budget = check_resources(GIB+512*MIB)
    lookup,schemas,root,hashes = verified_fit()
    measured = inspect_fit(tokenizer_from_m0(), list(lookup.values()), schemas)
    if measured != load_json(PREV/"fit-length-index.local.json"):
        raise ValueError("Exact fit lengths differ from S03B")
    previous_exclusion_ids, previous_dbs = historical_validation()
    eligible, reasons, waterfall, db_counts = [], Counter(), Counter(), defaultdict(Counter)
    n_empty = 0
    with Sandbox(root, hashes) as sandbox:
        for row in lookup.values():
            item = measured[row.id]
            state, parsed, empty = sandbox.score(row.db_id,row.gold,"SELECT NULL WHERE 0")
            if not parsed or state not in {"correct","mismatch"}:
                raise ValueError("An eligible frozen gold is no longer executable")
            n_empty += empty
            labels = []
            if empty:
                labels.append("gold_empty")
            if item["total"]>CAP:
                labels.append("total_cap")
            if item["supervised"]>TARGET_LIMIT:
                labels.append("assistant_cap")
            if flag := ambiguity(row.gold,gold=True):
                labels.append(flag)
            reasons.update(labels)
            prefix = labels[0] if labels else "eligible_for_pool"
            waterfall[prefix] += 1
            db_counts[row.db_id][prefix] += 1
            if not labels:
                eligible.append(item)
    selected, quotas = choose_pool(eligible)
    validate_scope(selected,lookup,previous_exclusion_ids,previous_dbs)
    verify_databases(root,hashes)
    write_json(OUT/"pool.json", {"created_at":stamp(),"seed":SEED,"group":"fit","records":selected,
                                "ordered_ids_sha256":digest([r["id"] for r in selected]),
                                "quotas":quotas})
    write_json(OUT/"preflight.json",{**prior,"packages":packages,"time_budgets_s": {
        "generation_invocation":GEN_SECONDS,"reference":REF_SECONDS,"pilot":PILOT_SECONDS},
        "storage": {**budget,"plan_new_files_bytes":512*MIB,"minimum_free_bytes":GIB,"new_model_bytes":0},
        "fit_examples":len(lookup),"fit_databases":len(hashes),"previous_callback_replayed":True})
    write_json(OUT/"pool-filters.json",{"fit":len(lookup),"verified_executable_gold":len(lookup),
              "prefix_checks":len(measured),"gold_nonempty":len(lookup)-n_empty,"overlapping_reasons":reasons,
              "exclusive_waterfall":waterfall,"by_database":db_counts,"pool_count":len(selected),
              "pool_dbs":len(quotas),"unchanged_fit_db_hashes":True})
    print(json.dumps({"fit":len(lookup),"pool":len(selected),"databases":len(quotas),
                      "exclusive_waterfall":waterfall,"overlapping_reasons":reasons},sort_keys=True),flush=True)


if __name__ == "__main__":
    prepare()
