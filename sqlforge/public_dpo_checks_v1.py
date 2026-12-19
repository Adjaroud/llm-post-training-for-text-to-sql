"""Unchanged preference-review and cached-reference functions from the historical pipeline."""
import math
import re
from collections import Counter
from sqlforge.sprint03b_data import digest

LEX = re.compile(r"""--[^\n]*|/\*.*?\*/|'(?:''|[^'])*'|"(?:""|[^"])*"|`(?:``|[^`])*`|\[[^\]]*\]|[a-zA-Z_]\w*|\d+(?:\.\d+)?|<=|>=|<>|!=|\S""", re.S)

ALGEBRA = {
    "select":"project","from":"source","where":"restrict","join":"link","on":"match",
    "order":"sort","group":"partition","by":"key","having":"restrict_groups","distinct":"unique",
    "intersect":"common","union":"either_set","except":"subtract_set","count":"cardinality",
    "left":"keep_left","right":"keep_right","asc":"increasing","desc":"decreasing","as":"alias",
    "avg":"mean","sum":"total","max":"highest","min":"lowest","not":"negate",
    "=":"equals","!=":"differs","<>":"differs",">":"above",">=":"at_least","<":"below","<=":"at_most",
}

def result_shape(result):
    return {"arity":result.arity,"rows":len(result.rows),"unique_rows":len(set(result.rows)),
            "nulls":[sum(row[i] is None for row in result.rows) for i in range(result.arity)]}

def comparison(good,bad):
    equal_shape = good.arity==bad.arity
    same = sum((Counter(good.rows)&Counter(bad.rows)).values()) if equal_shape else None
    columns = [
        [j for j in range(bad.arity) if left==Counter(row[j] for row in bad.rows)]
        for left in (Counter(row[i] for row in good.rows) for i in range(good.arity))
    ]
    return {"gold_result":result_shape(good),"negative_result":result_shape(bad),
            "overlap_rows_multiset":same,"equal_column_bags":columns}

def semantic_view(question, gold, rejected):
    """Transform input into clause roles, role words and shared value symbols before tool display."""
    literal = lambda token: token[0] in {"'",'"'} or bool(re.fullmatch(r"\d+(?:\.\d+)?",token))
    values = {}
    for sql in (gold,rejected):
        for token in LEX.findall(sql):
            if literal(token):
                normal = token.strip("'\"").casefold().replace("''","'").replace('""','"')
                values.setdefault(normal,f"v{len(values)+1}")
    request = question.casefold()
    for normal,masked in sorted(values.items(), key=lambda item:-len(item[0])):
        if not normal or not normal.strip("%_"):
            continue
        pattern = rf"(?<!\w){re.escape(normal.strip('%'))}(?!\w)"
        request = re.sub(pattern,f"⟦{masked}⟧",request)
    # Mask other numeric values and turn the remaining intent into separated role words.
    request = re.sub(r"(?<![\w⟦])\d+(?:\.\d+)?(?![\w⟧])","⟦request_number⟧",request)
    request = re.sub(r"(['\"])([^'\"]+)\1","⟦request_literal⟧",request)
    request_words = re.findall(r"⟦[\w]+⟧|[\w]+|[^\w\s]",request)
    ignored = {"please","the","a","an","?","."}
    request_words = [part for part in request_words if part not in ignored]

    def role(sql):
        pieces = []
        for t in LEX.findall(sql):
            if t.startswith(("--","/*")):
                continue
            if literal(t):
                normal = t.strip("'\"").casefold().replace("''","'").replace('""','"')
                label = values[normal]
                if normal.startswith("%") or normal.endswith("%"):
                    label = ("contains_" if normal.startswith("%") else "prefix_")+label
                pieces.append(f"⟦{label}⟧")
            elif t.casefold() in ALGEBRA:
                pieces.append(ALGEBRA[t.casefold()].upper())
            elif re.match(r"[a-zA-Z_\"`\[]",t):
                name = t.strip('`"[]').replace("_","-")
                name = re.sub(r"(?<=[a-z])(?=[A-Z])","-",name).lower()
                pieces.append(f"[{name}]")
            else:
                pieces.append(t)
        return " · ".join(pieces)

    return {"intent_markers":" · ".join(request_words),"gold_roles":role(gold),"negative_roles":role(rejected)}

def full_token_hash(good,bad):
    return digest([good.ids,good.labels,bad.ids,bad.labels])

def validate_reference(score,record,good,bad):
    exact = {"pair_id":record["pair_id"],"id":record["id"],"db_id":record["db_id"],
             "paired_ids_and_labels_sha256":full_token_hash(good,bad),"chosen_labels":good.supervised_tokens,
             "rejected_labels":bad.supervised_tokens,"chosen_total":len(good.ids),"rejected_total":len(bad.ids)}
    if any(score.get(key)!=value for key,value in exact.items()):
        raise ValueError("Reference pair ID, order, masked tokens or lengths changed")
    a,b = score["ref_chosen"],score["ref_rejected"]
    if not all(math.isfinite(v) and v<=0 for v in (a,b)) or score["ref_margin"]!=a-b:
        raise ValueError("Invalid cached reference log probability")
