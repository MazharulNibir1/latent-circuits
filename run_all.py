#!/usr/bin/env python
"""Regenerate every result and figure. Finished parts are skipped and interrupted parts resume.

    python run_all.py                    full run  -> results/, figures/
    python run_all.py --smoke            quick check -> smoke/ (numbers are NOT results)
    python run_all.py --only ring        one or more of: ring lowrank linear latent
    python run_all.py --only latent --variant code     one noise variant, safe to run beside the other
    python run_all.py --merge            combine saved variants, draw figures, score the claims (no GPU)
    python run_all.py --fresh            ignore and overwrite saved results and checkpoints
    python run_all.py --dry-run          check arguments and list what would run
"""
import argparse
import os
import resource
import shutil
import sys
import time

os.environ["OMP_NUM_THREADS"] = THREADS = "2"      # shared server; the work is on the GPU
ROOT = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(ROOT, "src"))

import numpy as np
import torch

from unify import claims, common, exp_latent, exp_linear, exp_lowrank, exp_ring, plotting
from unify.checkpoint import config_key

EXPS = {"ring": exp_ring.run, "lowrank": exp_lowrank.run, "linear": exp_linear.run, "latent": exp_latent.run}
VARIANTS = ["code", "paper"]


def load_config(name, smoke):
    cfg = common.load_json(os.path.join(ROOT, "configs", f"{name}.json"))
    over = cfg.pop("smoke", {})
    if smoke:
        for k, v in over.items():
            cfg[k] = {**cfg[k], **v} if isinstance(v, dict) else v
    return cfg


def save_arrays(path, arr):
    tmp = path + ".tmp.npz"
    np.savez_compressed(tmp, **{k: v.detach().cpu().numpy() if isinstance(v, torch.Tensor) else np.asarray(v) for k, v in arr.items()})
    os.replace(tmp, path)


def compute(name, tag, cfg, dev, res, smoke, fresh):
    """Run one experiment (or one latent variant) unless its saved result matches the config."""
    jp, key = os.path.join(res, f"{tag}.json"), config_key(cfg)
    if os.path.exists(jp) and not fresh and common.load_json(jp).get("config_key") == key:
        print(f"== {tag}: already done, skipped", flush=True)
        return
    if fresh and name == "latent":
        for v in cfg["variants"]:
            shutil.rmtree(os.path.join(res, "checkpoints", v), ignore_errors=True)
    t = time.time()
    print(f"== {tag} on {dev}", flush=True)
    kw = {"out_dir": res, "log": lambda s: print(time.strftime("%H:%M:%S"), s, flush=True)} if name == "latent" else {}
    m, arr = EXPS[name](cfg, dev, **kw)
    m.update(smoke=smoke, seconds=time.time() - t, config=cfg, config_key=key, torch=torch.__version__, device=str(dev),
             peak_ram_gb=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1e6,
             peak_gpu_reserved_gb=torch.cuda.max_memory_reserved() / 1e9 if dev.type == "cuda" else 0)
    save_arrays(os.path.join(res, f"{tag}.npz"), arr)
    common.save_json(jp, m)                      # written last: its presence marks the part as done
    print(f"   {m['seconds']:.1f} s, peak RAM {m['peak_ram_gb']:.1f} GB, peak GPU {m['peak_gpu_reserved_gb']:.1f} GB", flush=True)


def merge(res, figs, smoke, variants):
    """Combine latent variants, draw every figure, score the claims."""
    cfg, found, arrays = load_config("latent", smoke), {}, {}
    for v in variants:
        jp = os.path.join(res, f"latent_{v}.json")
        if os.path.exists(jp):
            found[v] = common.load_json(jp)["variants"][v]
            with np.load(os.path.join(res, f"latent_{v}.npz")) as z:
                arrays.update({k: z[k] for k in z.files})
        else:
            print(f"WARNING: latent variant '{v}' has no saved result")
    if found:
        common.save_json(os.path.join(res, "latent.json"), {**exp_latent.combine(found, cfg["primary_variant"]), "smoke": smoke})
        save_arrays(os.path.join(res, "latent.npz"), arrays)
    have = {}
    for n in EXPS:
        jp = os.path.join(res, f"{n}.json")
        if os.path.exists(jp):
            have[n] = common.load_json(jp)
            with np.load(os.path.join(res, f"{n}.npz")) as z:
                plotting.draw(n, {k: z[k] for k in z.files}, have[n], figs)
    if not have:
        raise SystemExit("nothing to merge: no saved results")
    rows = claims.score(common.load_json(os.path.join(ROOT, "configs", "targets.json")), have)
    claims.write_csv(os.path.join(res, "claims.csv"), rows)
    targets = common.load_json(os.path.join(ROOT, "configs", "targets.json"))
    for v in found:                              # the headline table uses the primary variant; the others get their own
        if v != cfg["primary_variant"]:
            sec = claims.score(targets, {"latent": found[v]})
            claims.write_csv(os.path.join(res, f"claims_{v}_noise.csv"), sec)
            print(f"[{v} noise variant, {found[v]['n_included']} usable networks] " + ", ".join(f"{r['id']} {r['status']}" for r in sec))
    if smoke:
        print("SMOKE RUN: undertrained and tiny. These statuses are not results.")
    for r in rows:
        print(f"{r['id']:4s} {r['status']:15s} {r['ours']}")


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--smoke", action="store_true")
    ap.add_argument("--only", nargs="+", choices=list(EXPS), default=list(EXPS))
    ap.add_argument("--variant", choices=VARIANTS, help="run one latent variant and leave merging to --merge")
    ap.add_argument("--merge", "--figures", action="store_true")
    ap.add_argument("--fresh", action="store_true")
    ap.add_argument("--dry-run", action="store_true")
    ap.add_argument("--device", default="cuda")
    a = ap.parse_args(argv)
    torch.set_num_threads(int(THREADS))
    base = os.path.join(ROOT, "smoke") if a.smoke else ROOT
    res, figs = os.path.join(base, "results"), os.path.join(base, "figures")
    want = load_config("latent", a.smoke)["variants"]
    parts = []
    if not a.merge:
        for n in a.only:
            cfg = load_config(n, a.smoke)
            if n == "latent":
                parts += [(n, f"latent_{v}", {**cfg, "variants": [v]}) for v in ([a.variant] if a.variant else want)]
            else:
                parts.append((n, n, cfg))
    if a.dry_run:
        print("would run:", [t for _, t, _ in parts], "| merge:", not a.variant, "| into", res)
        return
    os.makedirs(res, exist_ok=True)
    for n, tag, cfg in parts:
        compute(n, tag, cfg, common.device(a.device), res, a.smoke, a.fresh)
    if not a.variant:
        merge(res, figs, a.smoke, want)


if __name__ == "__main__":
    main()
