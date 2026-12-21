"""Fails if the README's numbers drift from results/summary.json (the file replay.py writes)."""
import json
import os
import re

HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def load():
    with open(os.path.join(HERE, "results", "summary.json")) as f:
        summary = json.load(f)
    with open(os.path.join(HERE, "README.md")) as f:
        readme = f.read()
    return summary, readme


def walk(obj, path=""):
    if isinstance(obj, dict):
        for k, v in obj.items():
            yield from walk(v, f"{path}.{k}" if path else k)
    elif isinstance(obj, list):
        for i, v in enumerate(obj):
            yield from walk(v, f"{path}[{i}]")
    else:
        yield path, obj


def lookup(summary, path):
    """Paths look like pooled.x or runs[model=gpt-4o,domain=retail].worlds.gold_slice.x"""
    cur = summary
    for part in re.findall(r"[^.\[\]]+(?:\[[^\]]*\])?", path):
        m = re.match(r"(\w+)\[(.*)\]$", part)
        if m:
            cur = cur[m.group(1)]
            conds = dict(kv.split("=") for kv in m.group(2).split(","))
            cur = next(r for r in cur if all(str(r[k]) == v for k, v in conds.items()))
        else:
            cur = cur[part]
    return cur


def test_headline_table_matches_results():
    summary, readme = load()
    rows = re.findall(r"^\| `([^`]+)` \| ([^|]+) \|", readme, flags=re.M)
    assert len(rows) >= 8, "headline table missing"
    for path, shown in rows:
        val = lookup(summary, path)
        shown = shown.strip()
        if isinstance(val, float):
            assert shown == f"{val}%", (path, shown, val)
        else:
            assert shown.replace(",", "") == str(val), (path, shown, val)


def test_every_percent_in_readme_comes_from_results():
    summary, readme = load()
    values = {f"{v}%" for _, v in walk(summary) if isinstance(v, float)}
    found = re.findall(r"(?<![\w.])(\d+\.\d)%", readme)
    assert found, "no percentages in README"
    missing = sorted({p + "%" for p in found} - values)
    assert not missing, f"README percentages not in results/summary.json: {missing}"


def test_trace_counts_in_readme_match():
    summary, readme = load()
    assert f"{summary['pooled']['traces']:,}" in readme
