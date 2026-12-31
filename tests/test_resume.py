"""CPU-only: interrupted training continues to exactly the same result, and queued commands are valid."""
import glob
import json
import os
import subprocess

import pytest
import torch

from unify import latent, rnn
from unify.checkpoint import Store

CPU = torch.device("cpu")
QUEUE = "./queue/jobs"


class Killed(Exception):
    pass


def _kill_at(epoch):
    def log(s):
        if f"epoch {epoch}:" in s:
            raise Killed
    return log


FIT = dict(n=8, alpha=.2, sigma_rec=.15, batch_size=36, lr=.02, weight_decay=.001, l_y=1., noise_rule="code", epochs=52)


def test_fit_resumes_exactly(tmp_path):
    g = lambda: torch.Generator().manual_seed(0)
    u, y, z = (torch.rand(1, 36, 12, d, generator=torch.Generator().manual_seed(d)) for d in (6, 20, 2))
    quiet = lambda s: None
    full = latent.fit(u, y, z, 2, FIT, g(), log=quiet)
    with pytest.raises(Killed):
        latent.fit(u, y, z, 2, FIT, g(), log=_kill_at(50), store=Store(tmp_path, "k"))
    said = []
    again = latent.fit(u, y, z, 2, FIT, g(), log=said.append, store=Store(tmp_path, "k"))
    assert any("resumed after 50" in s for s in said)
    assert all(torch.equal(full[k], again[k]) for k in full)
    assert Store(tmp_path, "other config").load("fit", CPU) is None


def test_rnn_training_resumes_exactly(tmp_path):
    cfg = dict(n_nets=1, N=10, alpha=.2, sigma_rec=.15, sigma_in=.01, train_repeats=1, epochs=52, batch_size=72, lr=.01,
               weight_decay=.001, lambda_r=.05, lambda_orth=1., noise_rule="code")
    P, _, c = rnn.train(cfg, 0, CPU, lambda s: None)
    with pytest.raises(Killed):
        rnn.train(cfg, 0, CPU, _kill_at(50), Store(tmp_path, "k"))
    P2, _, c2 = rnn.train(cfg, 0, CPU, lambda s: None, Store(tmp_path, "k"))
    assert torch.equal(c, c2) and all(torch.equal(P[k], P2[k]) for k in P)


@pytest.mark.parametrize("path", sorted(glob.glob(os.path.join(QUEUE, "R1*.json"))))
def test_queued_command_parses(path):
    job = json.load(open(path))
    assert "flock" not in job["cmd"] and job["mem_gb"] >= 0
    if "run_all.py" not in job["cmd"]:
        pytest.skip("not a run_all.py job")
    r = subprocess.run(["bash", "-c", job["cmd"] + " --dry-run"], cwd=job["cwd"], capture_output=True, text=True,   # as the runner does
                       env={**os.environ, "CUDA_VISIBLE_DEVICES": ""})
    assert r.returncode == 0 and "would run" in r.stdout, r.stderr[-500:]
