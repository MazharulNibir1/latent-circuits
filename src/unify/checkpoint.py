"""Save and restore long computations so that an interrupted run continues exactly."""
import hashlib
import json
import os

import torch


def config_key(cfg):
    return hashlib.sha256(json.dumps(cfg, sort_keys=True).encode()).hexdigest()[:16]


class Store:
    """Checkpoints in one folder, valid only for one configuration (`key`)."""

    def __init__(self, folder, key, every=25):
        self.folder, self.key, self.every = folder, key, every
        os.makedirs(folder, exist_ok=True)

    def path(self, name):
        return os.path.join(self.folder, f"{name}.pt")

    def load(self, name, dev):
        if not os.path.exists(self.path(name)):
            return None
        s = torch.load(self.path(name), map_location=dev, weights_only=True)
        return s if s["key"] == self.key else None

    def save(self, name, **state):
        tmp = self.path(name) + ".tmp"          # write then rename: a kill cannot leave half a file
        torch.save({"key": self.key, **state}, tmp)
        os.replace(tmp, self.path(name))


def restore_loop(store, name, P, opt, gen):
    """Load parameters, optimiser and random state into a training loop. Returns (first epoch, saved extras)."""
    s = store.load(name, next(iter(P.values())).device) if store else None
    if s is None:
        return 0, None
    with torch.no_grad():
        for k, v in P.items():
            v.copy_(s["params"][k])
    opt.load_state_dict(s["opt"])
    gen.set_state(s["rng"].cpu())
    return s["epoch"], s.get("extra")


def save_loop(store, name, epoch, last, P, opt, gen, extra=None):
    if store and (epoch % store.every == 0 or epoch == last):
        store.save(name, epoch=epoch, params={k: v.detach() for k, v in P.items()}, opt=opt.state_dict(), rng=gen.get_state(), extra=extra)
