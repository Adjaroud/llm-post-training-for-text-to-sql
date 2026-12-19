"""Model-independent final denominators, descriptive metrics and paired contrasts."""
from collections import Counter, defaultdict
from statistics import mean

from sqlforge.sprint02_results import distribution, summarize
from sqlforge.sprint03b_eval import paired_intervals

BANDS = ("<=512","513-1024","1025-2048","2049-4096",">4096")


def band(n):
    return BANDS[sum(n>edge for edge in (512,1024,2048,4096))]


def model_metrics(rows,examples,raw,*,parameters,training_cost):
    if len(rows)!=len(examples) or not rows or len({r["id"] for r in rows})!=len(rows):
        raise ValueError("No final metric is allowed for an incomplete or duplicated journal")
    for r,e in zip(rows,examples,strict=True):
        if (any(r.get(k)!=v for k,v in e.identity().items()) or r.get("warmup",False)
                or r["correct"] is not (r["status"]=="correct")):
            raise ValueError("Rows do not align with the sealed denominator, or include a warm-up")
    m = summarize(rows,examples,raw_count=raw)
    if not m["complete"] or not 1<=len(rows)<=raw:
        raise ValueError("Unregistered denominator")
    n = len(rows)
    m.update({"format_parsed_rate":m["format_parsed"]/n,"executable_rate":m["executable"]/n,
              "cap_rate":m["status_counts"]["output_limit"]/n,"status_rates":{k:x/n for k,x in m["status_counts"].items()},
              "fixed_n_both_empty_as_error":{"n":n,"correct":m["correct"]-m["empty_empty_correct"],
                                             "ex":(m["correct"]-m["empty_empty_correct"])/n},
              "parameters":parameters,"historical_training_cost":training_cost})
    for v in m["by_database"].values():
        v["ex"] = v["correct"]/v["expected"]
    generated = [r for r in rows if r["generation_seconds"] is not None]
    m["generated"] = len(generated)
    m["eos"] = sum(r["eos_terminated"] for r in generated)
    m["tokens_per_second_distribution"] = distribution(r["output_tokens"]/r["generation_seconds"] for r in generated)
    m["temperature_max_celsius"] = max((r["resources"]["gpu_celsius"] for r in rows if r.get("resources")),default=None)
    m["rss_peak_sample_bytes"] = max((r["resources"]["rss_bytes"] for r in rows if r.get("resources")),default=None)
    strata = {label:{"n":0,"correct":0,"statuses":Counter()} for label in BANDS}
    for r in rows:
        entry = strata[band(r["input_tokens"])]
        entry["n"] += 1
        entry["correct"] += r["correct"]
        entry["statuses"][r["status"]] += 1
    for v in strata.values():
        v["ex"] = v["correct"]/v["n"] if v["n"] else None
    m["by_prompt_tokens"] = strata
    return m


def contrast(before,after,*,draws=10000,seed=42):
    if not before or len(before)!=len(after) or len({r["id"] for r in before})!=len(before):
        raise ValueError("Comparison requires exact common identities")
    entries = defaultdict(lambda:{"n":0,"m0_correct":0,"m1_correct":0,"gains":0,"losses":0})
    cells = Counter({"both_correct":0,"gains":0,"losses":0,"both_incorrect":0})
    for a,b in zip(before,after,strict=True):
        if any(a[k]!=b[k] for k in ("id","db_id","record_sha256","index","input_tokens")):
            raise ValueError("Pair or model-independent input stratum differs")
        x,y = a["correct"],b["correct"]
        key = {(True,True):"both_correct",(False,True):"gains",(True,False):"losses",(False,False):"both_incorrect"}[x,y]
        cells[key] += 1
        d = entries[a["db_id"]]
        d["n"] += 1
        d["m0_correct"] += x
        d["m1_correct"] += y
        d["gains"] += key=="gains"
        d["losses"] += key=="losses"
    ordered = dict(sorted(entries.items()))
    ci = paired_intervals(ordered,seed=seed,draws=draws)
    n = len(before)
    delta = (cells["gains"]-cells["losses"])/n
    macro = mean((d["m1_correct"]-d["m0_correct"])/d["n"] for d in ordered.values())
    relevance = ("positive" if delta>0 and ci["micro"]["lower"]>0 else
                 "regression" if delta<0 and ci["micro"]["upper"]<0 else "inconclusive")
    return {"n":n,"pair_counts":cells,"before_correct":cells["both_correct"]+cells["losses"],
            "after_correct":cells["both_correct"]+cells["gains"],"micro_delta":delta,"macro_delta":macro,
            "micro_delta_pp":100*delta,"macro_delta_pp":100*macro,"interval":ci,"interpretation":relevance,
            "by_database":{k:{"n":d["n"],"before_correct":d["m0_correct"],"after_correct":d["m1_correct"],
                              "gains":d["gains"],"losses":d["losses"],"delta_pp":100*(d["gains"]-d["losses"])/d["n"]}
                           for k,d in ordered.items()}}


def stress_metrics(rows):
    if len(rows)!=24 or len({x["id"] for x in rows})!=24:
        raise ValueError("Stress panel requires all 12 original/rephrasing pairs")
    pairs = list(zip(rows[::2],rows[1::2],strict=True))
    if any(a["db_id"]!=b["db_id"] or b["index"]!=a["index"]+1 or a["index"]%2 for a,b in pairs):
        raise ValueError("Stress pair order changed")
    return {"pairs":12,"original_correct":sum(a["correct"] for a,_ in pairs),
            "rephrasing_correct":sum(b["correct"] for _,b in pairs),
            "both_correct":sum(a["correct"] and b["correct"] for a,b in pairs),
            "correctness_stability":sum(a["correct"]==b["correct"] for a,b in pairs),
            "status_stability":sum(a["status"]==b["status"] for a,b in pairs),
            "original_statuses":Counter(a["status"] for a,_ in pairs),
            "rephrasing_statuses":Counter(b["status"] for _,b in pairs)}
