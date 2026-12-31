"""Write queue/jobs/LB_*.json. Core stages first; extended ones have low priority so they only fill spare slots."""
import json
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
Q = os.path.join(HERE, "..", "..", "..", "queue", "jobs")
PY = os.path.abspath(os.path.join(HERE, "..", "..", ".venv", "bin", "python"))
CORE = ["LB_2_ref", "LB_3_clean", "LB_3_real", "LB_4_jack", "LB_6_e2fit", "LB_7_e2jack"]
JOBS = {  # id: (command, priority, after)
    "LB_0_smoke": ("smoke.py", 3, []),
    "LB_1_nets": ("study.py nets", 3, ["LB_0_smoke"]),
    "LB_2_ref": ("study.py e1_ref", 3, ["LB_1_nets"]),
    "LB_3_clean": ("study.py e1_clean", 3, ["LB_1_nets"]),
    "LB_3_real": ("study.py e1_real && {py} study.py e1_shuffle", 3, ["LB_1_nets"]),
    "LB_4_jack": ("study.py e1_jack", 3, ["LB_1_nets"]),
    "LB_5_tune": ("study.py e2_tune", 4, ["LB_1_nets"]),
    "LB_6_e2fit": ("study.py e2_fit", 4, ["LB_5_tune"]),
    "LB_7_e2jack": ("study.py e2_jack", 4, ["LB_5_tune"]),
    "LB_8_analyse": ("analyse.py", 4, CORE),
    "LB_x1_sizes": ("study.py x_sizes", 7, CORE),
    "LB_x2_starts": ("study.py x_starts", 7, CORE),
    "LB_x3_noise": ("study.py x_noise", 8, CORE),
    "LB_x4_e2": ("study.py x_e2", 8, CORE),
}
mem = float(sys.argv[1]) if len(sys.argv) > 1 else 14
for i, (cmd, pr, after) in JOBS.items():
    f = os.path.join(Q, i + ".json")
    with open(f + ".tmp", "w") as h:
        json.dump({"cmd": PY + " " + cmd.format(py=PY), "cwd": HERE, "mem_gb": 1 if "analyse" in cmd else mem, "ram_gb": 3,
                   "priority": pr, "after": after}, h, indent=1)
    os.replace(f + ".tmp", f)
