"""Unchanged reward and mutation-coverage checks extracted from the historical pipeline."""
import re
from sqlforge.scorer import Limits, SqlFailure, WorkerFailure, sql_shape

SQL_UNITS = re.compile(r"""--[^\n]*|/\*.*?\*/|'(?:''|[^'])*'|"(?:""|[^"])*"|`(?:``|[^`])*`|\[[^\]]*\]|[A-Za-z_][A-Za-z_0-9$]*|\S""", re.S)

EOS_IDS = frozenset((151645,151643))

CAP = 160

ALLOWED_START = re.compile(r"\s*(?:SELECT|WITH)\b",re.I)

def reward_ids(tokens, tokenizer, sandbox, db, reference):
    """Return a reward and category. Backend failures propagate to the caller."""
    ids = tuple(tokens)
    if not ids or len(ids)>CAP:
        raise ValueError("Malformed rollout supplied to reward")
    ended = ids[-1] in EOS_IDS
    content = ids[:-1] if ended else ids
    special = set(tokenizer.all_special_ids) | EOS_IDS
    if not ended and len(ids)<CAP:
        raise ValueError("Sample ended before EOS or cutoff")
    if special.intersection(content):
        return 0,"interior_control"
    if not ended:
        return 0,"output_limit"
    sql = tokenizer.decode(content,skip_special_tokens=False,clean_up_tokenization_spaces=False)
    if not ALLOWED_START.match(sql):
        return 0,"format_error"
    if any(token.startswith(("--","/*")) for token in SQL_UNITS.findall(sql)):
        return 0,"comments_disallowed"
    try:
        sql_shape(sql,Limits().sql_bytes)
    except SqlFailure as error:
        return 0,str(error)
    status,parsed,both_empty = sandbox.score(db,reference,sql)
    if status=="sqlite_error":
        raise WorkerFailure("Unclassified SQLite failure in reward")
    if status=="correct" and not parsed:
        raise WorkerFailure("Correct reward without parsed SQLite response")
    if both_empty:
        return 0,"empty_reference_guard"
    return int(status=="correct"),status

def coverage(matrix):
    if any(c["observed_sha256"] is None for m in matrix for c in m["instances"].values()):
        return "nonexecuting_mutant"
    if any(not m["killed_by"] for m in matrix):
        return "surviving_mutant"
    if not any(set(m["killed_by"])-{"original"} for m in matrix):
        return "no_shadow_kill"
    return None
