"""Task-training pilots. Seeds 9000+, never used for final networks. Uses task score only.
python pilot.py NAME N NETS EPOCHS 'lr,cosine,clip,spread;...' (spread 0 = the reproduction's 1/sqrt(N))"""
import os, sys, time
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, os.path.dirname(HERE))
import study, torch, trainer
from unify import common
name, N, n, ep, sets = sys.argv[1], *map(int, sys.argv[2:5]), [tuple(map(float, s.split(","))) for s in sys.argv[5].split(";")]
torch.set_num_threads(2); dev = torch.device("cuda"); t = time.time()
_, c = study.fit_cfg()
rc = {**c["rnn"], "N": N, "n_nets": n, "epochs": ep, "noise_rule": c["primary_variant"]}
col = lambda j: torch.tensor([s[j] for s in sets]).repeat_interleave(n)
P, _, h = trainer.train(rc, 9000, dev, study.log, col(0), col(1), col(2), [s[3] for s in sets], max(1, ep // 50), len(sets))
E_, R, A, I = [x[0] for x in h], *(torch.stack([x[j] for x in h]).reshape(len(h), len(sets), n) for j in (1, 2, 3))
ok = (R >= .8) & (A >= .9)
torch.save({"settings": sets, "epochs": E_, "r2": R, "acc": A, "incong": I, "N": N}, os.path.join(HERE, name + ".pt"))
for i, s in enumerate(sets):
    print(f"RESULT N={N} lr={s[0]} cos={int(s[1])} clip={s[2]} spread={s[3]}: end {int(ok[-1, i].sum())}/{n}, ever {int(ok[:, i].any(0).sum())}/{n}, "
          f"end r2 {' '.join('%.2f' % v for v in R[-1, i].sort().values)}; incongruent acc median {I[-1, i].median():.2f}; "
          f"first pass epoch {[E_[int(ok[:, i, j].float().argmax())] for j in range(n) if ok[:, i, j].any()]}", flush=True)
print(f"RESULT time {time.time() - t:.0f}s peak {torch.cuda.max_memory_allocated() / 1e9:.1f} GB")
