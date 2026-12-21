"""Replay public tau-bench agent traces against three versions of the world.

1. full world: the original tau-bench database (what the agent actually saw)
2. user slice: only the task's user, all of that user's orders or reservations, and the
   products or flights those records point to
3. gold slice: only the records named in the task's gold (reference) actions, the
   fixture a person would write by hand to make the reference path pass

Each recorded tool call is re-run in order with its recorded arguments. A call
"diverges" when the replayed output differs from the output the agent actually saw.
After the first divergence the rest of the trace is no longer a valid test, because
the agent would have been reacting to different data.

Also scores the full-world replay with tau-bench's reward rule (final database hash
vs the gold hash, plus required outputs) and checks it against the recorded reward,
and measures pass/fail flips across repeated trials of the same task.

Run: python3 replay.py  (after sh fetch_data.sh). Writes results/*.json and *.csv.
"""
import ast
import pickle
import re
import copy
import csv
import importlib
import importlib.util
import inspect
import json
import os
import statistics
import sys
from collections import Counter, defaultdict
from hashlib import sha256

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "vendor"))

from tau_bench.envs.tool import Tool  # noqa: E402

FILES = {
    ("gpt-4o", "retail"): "gpt-4o-retail.json",
    ("sonnet-3.5-new", "retail"): "sonnet-35-new-retail.json",
    ("gpt-4o", "airline"): "gpt-4o-airline.json",
    ("sonnet-3.5-new", "airline"): "sonnet-35-new-airline.json",
}
TERMINATE = {"transfer_to_human_agents"}


# ---------- tau-bench pieces (same logic as tau_bench/envs/base.py) ----------
def to_hashable(item):
    if isinstance(item, dict):
        return tuple((k, to_hashable(v)) for k, v in sorted(item.items()))
    if isinstance(item, list):
        return tuple(to_hashable(e) for e in item)
    if isinstance(item, set):
        return tuple(sorted(to_hashable(e) for e in item))
    return item


def data_hash(data):
    return sha256(str(to_hashable(data)).encode("utf-8")).hexdigest()


def load_tools(domain, version="trace_time"):
    """Load every tool class from worlds/<version>/<domain>/tools by file path."""
    tdir = os.path.join(HERE, "worlds", version, domain, "tools")
    tools = {}
    for fn in sorted(os.listdir(tdir)):
        if not fn.endswith(".py") or fn == "__init__.py":
            continue
        spec = importlib.util.spec_from_file_location(f"tools_{version}_{domain}_{fn[:-3]}", os.path.join(tdir, fn))
        mod = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(mod)
        for obj in vars(mod).values():
            if inspect.isclass(obj) and issubclass(obj, Tool) and obj is not Tool:
                tools[obj.get_info()["function"]["name"]] = obj
    return tools


def fresh(blob):
    return pickle.loads(blob)


def load_world(domain, version="trace_time"):
    d = os.path.join(HERE, "worlds", version, domain, "data")
    names = ["orders", "products", "users"] if domain == "retail" else ["flights", "reservations", "users"]
    out = {}
    for n in names:
        with open(os.path.join(d, n + ".json")) as f:
            out[n] = json.load(f)
    return out


def call(tools, data, name, kwargs):
    if name not in tools:
        return f"Unknown action {name}"
    try:
        return tools[name].invoke(data=data, **kwargs)
    except Exception as e:  # same as tau-bench Env.step
        return f"Error: {e}"


# ---------- trace parsing ----------
def parse_trace(rec):
    """Return (steps, info). steps = list of ('tool', name, kwargs, recorded_output) or ('respond', text).

    Tool results are paired with the tool message that comes right after the call.
    Call ids are not unique in these files (every Sonnet call has id "0"), so pairing by id is wrong.
    """
    msgs = rec["traj"]
    steps = []
    for i, m in enumerate(msgs):
        if m["role"] != "assistant":
            continue
        tcs = m.get("tool_calls") or []
        if tcs and tcs[0].get("function") is not None:
            tc = tcs[0]  # tau-bench's agent keeps only the first tool call
            nxt = msgs[i + 1] if i + 1 < len(msgs) else None
            if nxt is None or nxt["role"] != "tool":
                continue
            args = tc["function"]["arguments"]
            args = json.loads(args) if isinstance(args, str) else args
            steps.append(("tool", tc["function"]["name"], args, nxt["content"]))
        else:
            steps.append(("respond", m.get("content") or ""))
    info = rec["info"] if isinstance(rec["info"], dict) else ast.literal_eval(rec["info"])
    return steps, info


# ---------- fixtures ----------
def strings_in(obj):
    if isinstance(obj, str):
        yield obj
    elif isinstance(obj, dict):
        for v in obj.values():
            yield from strings_in(v)
    elif isinstance(obj, list):
        for v in obj:
            yield from strings_in(v)


def close_over(world, domain, keep):
    """Add the products/flights that kept orders/reservations point to."""
    if domain == "retail":
        for oid in keep["orders"]:
            for it in world["orders"][oid]["items"]:
                keep["products"].add(it["product_id"])
    else:
        for rid in keep["reservations"]:
            for fl in world["reservations"][rid]["flights"]:
                if fl["flight_number"] in world["flights"]:
                    keep["flights"].add(fl["flight_number"])
    return keep


def gold_keep(world, domain, task):
    keep = {k: set() for k in world}
    keep["users"].add(task["user_id"])
    item_to_product = {}
    if domain == "retail":
        for pid, p in world["products"].items():
            for iid in p["variants"]:
                item_to_product[iid] = pid
    for a in task["actions"]:
        for s in strings_in(a["kwargs"]):
            for table in world:
                if s in world[table]:
                    keep[table].add(s)
            if s in item_to_product:
                keep["products"].add(item_to_product[s])
    return close_over(world, domain, keep)


def user_keep(world, domain, task):
    keep = gold_keep(world, domain, task)
    u = world["users"].get(task["user_id"], {})
    table = "orders" if domain == "retail" else "reservations"
    for rid in u.get(table, []):
        if rid in world[table]:
            keep[table].add(rid)
    return close_over(world, domain, keep)


def slice_world(world, keep):
    return {t: {k: copy.deepcopy(v) for k, v in world[t].items() if k in keep[t]} for t in world}


# ---------- replay ----------
_INVOKE = re.compile(r"\b\w+\.invoke\(\)")


def same(got, recorded):
    """Exact match, except that Python 3.10+ writes 'Cls.invoke()' where older Pythons write 'invoke()' in TypeErrors."""
    return got == recorded or _INVOKE.sub("invoke()", got) == _INVOKE.sub("invoke()", recorded)


def replay(steps, tools, data):
    """Re-run every tool step on data. Returns list of (name, matched) per tool step."""
    out = []
    for s in steps:
        if s[0] != "tool":
            continue
        _, name, kwargs, recorded = s
        got = call(tools, data, name, kwargs)
        out.append((name, same(got, recorded)))
    return out


def gold_hash(world, tools, task):
    d = copy.deepcopy(world)
    for a in task["actions"]:
        if a["name"] not in TERMINATE:
            call(tools, d, a["name"], a["kwargs"])
    return data_hash(d)


def reward_from_replay(blob, tools, steps, task, gt_hash):
    """Score a replayed trace two ways.

    old rule (tau-bench before commit 718ffa1, Nov 10, 2024): tasks with required outputs are scored
    on the outputs only, other tasks on the final database hash.
    new rule (current tau-bench): the database hash must match for every task, and outputs must also appear.
    """
    d = fresh(blob)
    responds = []
    for s in steps:
        if s[0] == "tool":
            call(tools, d, s[1], s[2])
        else:
            responds.append(s[1])
    db_ok = data_hash(d) == gt_hash
    outputs = task.get("outputs", [])
    out_ok = all(any(o.lower() in r.lower().replace(",", "") for r in responds) for o in outputs)
    old = (1.0 if out_ok else 0.0) if outputs else (1.0 if db_ok else 0.0)
    new = 1.0 if (db_ok and out_ok) else 0.0
    return old, new


def pct(a, b):
    return round(100.0 * a / b, 1) if b else None


def main():
    os.makedirs(os.path.join(HERE, "results"), exist_ok=True)
    summary = {"runs": []}
    per_trace_rows = []
    tool_div = defaultdict(Counter)
    WORLDS = ("trace_time_full", "current_full", "user_slice", "gold_slice")
    pool = Counter()
    for (model, domain), fname in FILES.items():
        with open(os.path.join(HERE, "data", fname)) as f:
            recs = json.load(f)
        world = load_world(domain, "trace_time")
        blob = pickle.dumps(world)
        tools = load_tools(domain, "trace_time")
        cur_blob = pickle.dumps(load_world(domain, "current"))
        cur_tools = load_tools(domain, "current")
        gt_cache = {}
        c = Counter()
        first_div = defaultdict(list)
        outcomes = defaultdict(list)
        for rec in recs:
            steps, info = parse_trace(rec)
            task = info["task"]
            tid = str(rec["task_id"])
            recorded_reward = float(rec["reward"])
            outcomes[tid].append(recorded_reward)
            if tid not in gt_cache:
                gt_cache[tid] = gold_hash(world, tools, task)
            rec_gt = ((info.get("reward_info") or {}).get("info") or {}).get("gt_data_hash")
            if rec_gt is not None:
                c["gt_hash_known"] += 1
                c["gt_hash_agree"] += int(rec_gt == gt_cache[tid])
            r, r_new = reward_from_replay(blob, tools, steps, task, gt_cache[tid])
            c["reward_agree"] += int(r == recorded_reward)
            c["pass_old"] += int(r == 1.0)
            c["pass_new"] += int(r_new == 1.0)
            c["pass_old_fail_new"] += int(r == 1.0 and r_new == 0.0)
            # gold fixture sufficiency: do the gold actions give the same outputs on the gold slice?
            gk = gold_keep(world, domain, task)
            g_full, g_slice = fresh(blob), slice_world(world, gk)
            c["gold_fixture_ok"] += int(all(
                call(tools, g_full, x["name"], x["kwargs"]) == call(tools, g_slice, x["name"], x["kwargs"])
                for x in task["actions"]
            ))
            row = {"model": model, "domain": domain, "task_id": tid, "trial": rec["trial"],
                   "recorded_reward": recorded_reward, "replayed_reward": r, "current_grader_reward": r_new,
                   "tool_calls": sum(1 for s_ in steps if s_[0] == "tool")}
            for wname, w, tl in (("trace_time_full", fresh(blob), tools),
                                 ("current_full", fresh(cur_blob), cur_tools),
                                 ("user_slice", slice_world(world, user_keep(world, domain, task)), tools),
                                 ("gold_slice", slice_world(world, gk), tools)):
                res = replay(steps, tl, w)
                c[wname + "_calls"] += len(res)
                c[wname + "_match"] += sum(m for _, m in res)
                idx = next((i for i, (_, m) in enumerate(res) if not m), None)
                if idx is not None:
                    c[wname + "_div"] += 1
                    first_div[wname].append(idx + 1)
                    if wname == "gold_slice":
                        tool_div[domain][res[idx][0]] += 1
                row[f"{wname}_first_divergence"] = "" if idx is None else idx + 1
            per_trace_rows.append(row)
        n = len(recs)
        tasks = len(outcomes)
        mixed = sum(1 for v in outcomes.values() if 0 < sum(v) < len(v))
        all_pass = sum(1 for v in outcomes.values() if sum(v) == len(v))
        run = {
            "model": model, "domain": domain, "traces": n, "tasks": tasks,
            "trials_per_task": dict(Counter(len(v) for v in outcomes.values())),
            "pass_rate_pct": pct(sum(sum(v) for v in outcomes.values()), n),
            "tasks_all_trials_pass_pct": pct(all_pass, tasks),
            "tasks_mixed_outcome": mixed,
            "tasks_mixed_outcome_pct": pct(mixed, tasks),
            "gold_hash_reproduced": f"{c['gt_hash_agree']}/{c['gt_hash_known']}",
            "reward_reproduced": c["reward_agree"],
            "reward_reproduced_pct": pct(c["reward_agree"], n),
            "gold_fixture_sufficient_pct": pct(c["gold_fixture_ok"], n),
            "pass_rate_old_grader_pct": pct(c["pass_old"], n),
            "pass_rate_current_grader_pct": pct(c["pass_new"], n),
            "passes_that_fail_current_grader": c["pass_old_fail_new"],
            "passes_that_fail_current_grader_pct": pct(c["pass_old_fail_new"], c["pass_old"]),
            "worlds": {},
        }
        for wname in WORLDS:
            run["worlds"][wname] = {
                "tool_calls": c[wname + "_calls"],
                "calls_matching_pct": pct(c[wname + "_match"], c[wname + "_calls"]),
                "traces_with_divergence": c[wname + "_div"],
                "traces_with_divergence_pct": pct(c[wname + "_div"], n),
                "median_first_divergence_call": statistics.median(first_div[wname]) if first_div[wname] else None,
            }
            pool[wname + "_div"] += c[wname + "_div"]
            pool[wname + "_calls"] += c[wname + "_calls"]
            pool[wname + "_match"] += c[wname + "_match"]
        pool["traces"] += n
        pool["tasks"] += tasks
        pool["mixed"] += mixed
        pool["reward_agree"] += c["reward_agree"]
        pool["pass_old"] += c["pass_old"]
        pool["pass_old_fail_new"] += c["pass_old_fail_new"]
        summary["runs"].append(run)
        print(json.dumps(run))
    pooled = {"traces": pool["traces"], "task_model_pairs": pool["tasks"],
              "reward_reproduced_pct": pct(pool["reward_agree"], pool["traces"]),
              "tasks_mixed_outcome_pct": pct(pool["mixed"], pool["tasks"]),
              "passes_that_fail_current_grader_pct": pct(pool["pass_old_fail_new"], pool["pass_old"])}
    for w in WORLDS:
        pooled[f"{w}_traces_with_divergence_pct"] = pct(pool[w + "_div"], pool["traces"])
        pooled[f"{w}_calls_matching_pct"] = pct(pool[w + "_match"], pool[w + "_calls"])
    summary["pooled"] = pooled
    summary["gold_slice_first_divergence_tool"] = {d: dict(x.most_common()) for d, x in tool_div.items()}
    with open(os.path.join(HERE, "results", "summary.json"), "w") as f:
        json.dump(summary, f, indent=1)
    with open(os.path.join(HERE, "results", "per_trace.csv"), "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(per_trace_rows[0].keys()))
        w.writeheader()
        w.writerows(per_trace_rows)
    print(json.dumps(pooled))
    print(json.dumps(summary["gold_slice_first_divergence_tool"]))

if __name__ == "__main__":
    main()
