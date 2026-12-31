"""Score saved metrics against the criteria fixed in configs/targets.json.

A claim whose metrics are absent or undefined (for example because no network passed
inclusion) is "not testable": neither a pass nor a failure.
"""
import csv
import math
import re


NAME = r"(?<![\w.])[a-zA-Z_]\w*"      # identifiers, not the "e" in 1e-6


def _holds(expr, metrics):
    """Evaluate one of our own criterion strings, using only names present in metrics."""
    env = {}
    for n in set(re.findall(NAME, expr)) - {"and", "abs"}:
        if n not in metrics or metrics[n] is None:
            return False
        env[n] = metrics[n]
        if isinstance(env[n], float) and math.isnan(env[n]):
            return False
    return bool(eval(expr, {"__builtins__": {}, "abs": abs}, env))


def score(targets, metrics_by_exp):
    rows = []
    for cid, t in targets.items():
        if cid.startswith("_") or t["experiment"] not in metrics_by_exp:
            continue
        mt = metrics_by_exp[t["experiment"]]
        names = [n for n in dict.fromkeys(re.findall(NAME, t["reproduced"])) if n not in ("and", "abs")]
        ours = "; ".join(f"{n} = {mt[n]:.3g}" if isinstance(mt.get(n), (int, float)) else f"{n} = missing" for n in names)
        missing = [n for n in names if mt.get(n) is None or (isinstance(mt[n], float) and math.isnan(mt[n]))]
        status = "not testable" if missing else "reproduced" if _holds(t["reproduced"], mt) else "partial" if _holds(t["partial"], mt) else "not reproduced"
        rows.append({"id": cid, "claim": t["claim"], "source": t["source"], "paper": t["paper_value"], "criterion": t["reproduced"], "ours": ours, "status": status})
    return rows


def write_csv(path, rows):
    with open(path, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
