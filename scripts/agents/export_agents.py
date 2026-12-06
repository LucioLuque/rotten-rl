"""
scripts/agents/export_agents.py  —  Copies the agent of each number of players to data/agents/.

Since 26/11 (docs/single_model/) there is one network per number of players: the specialists with
match formats. This copies seed 0 of each, at its last policy, to data/agents/<n>p/ (config.json and
checkpoints/policy_ep<N>.pt), which is what scripts/play.py loads by default for that number of
players, and the critic of its last training state (value.npz, for the explanations: rotten_rl/explain/
critic.py). Run it where the runs are (the server, runs/lab/...) and commit data/agents/.

    python scripts/agents/export_agents.py --runs runs/lab/labo-s004-14/runs
"""

import argparse
import glob
import os
import re
import shutil
import sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", ".."))
from rotten_rl.explain.critic import save_value, value_from_train_state  # noqa: E402

# Since 30/11 the networks of 256 (docs/efficiency/): they tie with the ones of 512 (m20 ... m72) or
# are slightly better, and cost ~4 times less per evaluation.
AGENTS = {2: "w20_jaxppo2p_formats_h256_24M", 3: "w30_jaxppo3p_formats_h256_24M",
          4: "w40_jaxppo4p_formats_h256_24M", 5: "w50_jaxppo5p_formats_h256_24M",
          6: "w60_jaxppo6p_formats_h256_24M", 7: "w72_jaxppo7p_formats_h256_24M"}
OUT = os.path.join(os.path.dirname(__file__), "..", "..", "data", "agents")


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--runs", default="runs/lab/labo-s004-14/runs")
    a = p.parse_args()
    for n, name in AGENTS.items():
        runs = sorted(glob.glob(os.path.join(a.runs, f"{name}_s0_*")))
        if not runs:
            print(f"{n}p: no esta {name}")
            continue
        run = runs[0]
        policies = glob.glob(os.path.join(run, "checkpoints", "policy_ep*.pt"))
        last = max(policies, key=lambda f: int(re.search(r"policy_ep(\d+)", f).group(1)))
        dest = os.path.join(OUT, f"{n}p")
        shutil.rmtree(dest, ignore_errors=True)
        os.makedirs(os.path.join(dest, "checkpoints"))
        shutil.copy(os.path.join(run, "config.json"), dest)
        shutil.copy(last, os.path.join(dest, "checkpoints"))
        state = os.path.join(run, "state", "ckpt.pkl")
        if os.path.isfile(state):
            save_value(value_from_train_state(state), os.path.join(dest, "value.npz"))
        with open(os.path.join(dest, "SOURCE"), "w") as f:
            f.write(f"{os.path.basename(run)}/{os.path.basename(last)}\n")
        print(f"{n}p: {os.path.basename(run)} {os.path.basename(last)}")


if __name__ == "__main__":
    main()
