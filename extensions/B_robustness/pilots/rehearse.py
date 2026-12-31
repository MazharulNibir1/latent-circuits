"""Full-length rehearsal of study.train_nets on fresh seeds; saves here, never to results/."""
import os, sys
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, os.path.dirname(HERE))
import resource, study, torch
torch.set_num_threads(2)
study.RES = os.path.join(HERE, "rehearsal"); study.P["net_seed"] = 9100
study.train_nets(torch.device("cuda"))
t = study.load("nets")["tried"][-1]; ok = (t["task_r2"] >= .8) & (t["accuracy"] >= .9)
print("RESULT passed", t["passed"], "of", len(ok), "r2 of passing min/median", round(t["task_r2"][ok].min().item(), 3), round(t["task_r2"][ok].median().item(), 3),
      "accuracy min", round(t["accuracy"][ok].min().item(), 3), "failed r2", [round(v, 2) for v in t["task_r2"][~ok].tolist()],
      "active min", t["active"].min().item(), "peak GPU", round(torch.cuda.max_memory_allocated() / 1e9, 1), "RAM", round(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1e6, 1))
