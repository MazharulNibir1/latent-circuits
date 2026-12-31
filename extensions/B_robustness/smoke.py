"""GPU smoke and timing check (a few minutes). Writes smoke_timing.json; the other jobs run only if this passes."""
import os
import subprocess
import sys
import tempfile
import time

import torch

import study  # first: it adds the reproduction's src/ to the path
import fitter
from unify import common

dev, cfg = torch.device("cuda"), study.fit_cfg()[0]
out = {}
for name, R, F, K, M, kind in (("M25_2000fits", 66, 30, 360, 25, "orth"), ("M25_2000fits_relax", 66, 30, 360, 25, "relax"),
                               ("M50_2000fits", 66, 30, 360, 50, "orth"), ("M200_600fits", 10, 60, 1800, 200, "orth")):
    g = common.generator(0, dev)
    u, y, z = (torch.rand(R, K, 75, m, generator=g, device=dev) for m in (6, M, 2))
    torch.cuda.reset_peak_memory_stats()
    ts = []
    for steps in (5, 45):                                            # the difference removes start-up cost
        t = time.time()
        fitter.fit(u, y, z, F, cfg, steps, 0, kind, lam=1e-3, log=lambda s: None)
        torch.cuda.synchronize()
        ts.append(time.time() - t)
    ms = (ts[1] - ts[0]) / 40 * 1000
    out[name] = {"ms_per_step": ms, "minutes_7500_steps": ms * 7500 / 6e4, "peak_gb": torch.cuda.max_memory_allocated() / 1e9}
    study.log(name, {k: round(v, 2) for k, v in out[name].items()})
    del u, y, z
common.save_json(os.path.join(study.HERE, "smoke_timing.json"), out)
sys.exit(subprocess.call([sys.executable, "-m", "pytest", "-q", "--tb=short", "test_ext.py"], cwd=study.HERE))
