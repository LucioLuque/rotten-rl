"""
scripts/search_train/distill.py  —  The network learns PIMC's decisions (training with the search;
docs/search_train/README.md).

From the decisions of scripts/search_train/generate.py, the network (starting from the one that played)
is trained to choose PIMC's action: cross-entropy over the legal actions. Decisions where PIMC kept the
network's action anchor the rest of the policy; those where it changed it are what is new
(--changed_weight weighs them more). The matches of the last --val share are held out: how often the
network now picks PIMC's action where PIMC changed it, and how often it keeps its own elsewhere.

The result is a run folder like the training's (config.json and checkpoints/policy_ep<N>.pt), so the
tournaments take it as is.

    python scripts/search_train/distill.py --run ~/scratch/runs/w30_... \
        --data ~/scratch/search_train/data_3p_a.npz --out ~/scratch/runs/d30_pilot
"""

from __future__ import annotations

import argparse
import json
import os
import shutil
import sys
import time

import jax
import jax.numpy as jnp
import numpy as np
import optax
import torch

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", ".."))
from rotten_rl.jax_engine.ppo import ILLEGAL, from_torch_state_dict, mlp, to_torch_state_dict  # noqa: E402
from rotten_rl.tournament_report import policy_file  # noqa: E402


def main():
    p = argparse.ArgumentParser(description=__doc__.split("\n\n")[1])
    p.add_argument("--run", required=True, help="the network that played (its run or data/agents/<n>p)")
    p.add_argument("--data", required=True, help="one or more .npz of generate.py, comma-separated")
    p.add_argument("--out", required=True, help="run folder to write")
    p.add_argument("--epochs", type=int, default=4)
    p.add_argument("--batch", type=int, default=2048)
    p.add_argument("--lr", type=float, default=1e-4)
    p.add_argument("--changed_weight", type=float, default=1.0,
                   help="weight of the decisions where PIMC changed the network's action")
    p.add_argument("--min_z", type=float, default=0.0,
                   help="only PIMC's changes whose gain is at least this many standard errors count "
                        "as changes; the others keep the network's action as the target")
    p.add_argument("--val", type=float, default=0.1, help="share of matches held out")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--runs_dir", default=None, help="ignored (run_queue passes it)")
    p.add_argument("--run_name", default=None, help="ignored (run_queue passes it)")
    p.add_argument("--stop_at", default=None, help="ignored (run_queue passes it)")
    a = p.parse_args()
    path, run_dir, name = policy_file(os.path.expanduser(a.run))
    params = from_torch_state_dict(torch.load(path, map_location="cpu"))
    files = [np.load(os.path.expanduser(f)) for f in a.data.split(",")]
    offset, parts = 0, []
    for z in files:                            # matches numbered apart in each file
        parts.append(dict(obs=z["obs"], legal=z["legal"], net=z["net"], pimc=z["pimc"],
                          gain=z["gain"], se=z["se"], match=z["match"] + offset))
        offset += int(z["match"].max()) + 1
    d = {k: np.concatenate([q[k] for q in parts]) for k in parts[0]}
    size = params[0][0].shape[0]
    obs = d["obs"][:, :size]
    if a.min_z > 0:                            # PIMC's doubtful changes: keep the network's action
        sure = d["gain"] >= a.min_z * np.maximum(d["se"], 1e-9)
        d["pimc"] = np.where((d["net"] != d["pimc"]) & ~sure, d["net"], d["pimc"])
    changed = d["net"] != d["pimc"]
    val = d["match"] >= int((1 - a.val) * offset)
    weight = np.where(changed, a.changed_weight, 1.0).astype(np.float32)
    tr = np.flatnonzero(~val)
    print(f"{len(obs)} decisiones ({100 * changed.mean():.1f} % cambiadas por PIMC); "
          f"{len(tr)} para entrenar, {val.sum()} para validar", flush=True)

    def logits(p_, x, legal):
        return jnp.where(legal, mlp(p_, x), ILLEGAL)

    def loss_fn(p_, x, legal, y, w):
        lp = jax.nn.log_softmax(logits(p_, x, legal))
        nll = -jnp.take_along_axis(lp, y[:, None], axis=1)[:, 0]
        return (w * nll).sum() / w.sum()

    opt = optax.adam(a.lr)
    state = opt.init(params)

    @jax.jit
    def update(p_, st, x, legal, y, w):
        loss, g = jax.value_and_grad(loss_fn)(p_, x, legal, y, w)
        upd, st = opt.update(g, st, p_)
        return optax.apply_updates(p_, upd), st, loss

    pick = jax.jit(lambda p_, x, legal: jnp.argmax(logits(p_, x, legal), axis=1))

    def evaluate(p_):
        idx = np.flatnonzero(val)
        out = []
        for i in range(0, len(idx), 8192):
            j = idx[i:i + 8192]
            out.append(np.asarray(pick(p_, jnp.asarray(obs[j], jnp.float32), jnp.asarray(d["legal"][j]))))
        choice = np.concatenate(out)
        ch = changed[idx]
        return (float((choice[ch] == d["pimc"][idx][ch]).mean()) if ch.any() else float("nan"),
                float((choice[~ch] == d["net"][idx][~ch]).mean()))

    rng = np.random.RandomState(a.seed)
    log = []
    hit, keep = evaluate(params)
    print(f"antes: elige lo de PIMC donde PIMC cambió {100 * hit:.1f} %; mantiene lo suyo en el resto "
          f"{100 * keep:.1f} %", flush=True)
    log.append(dict(epoch=0, pimc_where_changed=hit, own_elsewhere=keep))
    t0 = time.perf_counter()
    for epoch in range(1, a.epochs + 1):
        order = rng.permutation(tr)
        losses = []
        for i in range(0, len(order), a.batch):
            j = order[i:i + a.batch]
            params, state, loss = update(params, state, jnp.asarray(obs[j], jnp.float32),
                                         jnp.asarray(d["legal"][j]), jnp.asarray(d["pimc"][j]),
                                         jnp.asarray(weight[j]))
            losses.append(float(loss))
        hit, keep = evaluate(params)
        log.append(dict(epoch=epoch, loss=float(np.mean(losses)), pimc_where_changed=hit,
                        own_elsewhere=keep))
        print(f"época {epoch}: pérdida {np.mean(losses):.4f}; en validación elige lo de PIMC donde "
              f"PIMC cambió {100 * hit:.1f} %, mantiene lo suyo en el resto {100 * keep:.1f} % "
              f"({time.perf_counter() - t0:.0f} s)", flush=True)

    out = os.path.expanduser(a.out)
    os.makedirs(os.path.join(out, "checkpoints"), exist_ok=True)
    shutil.copy(os.path.join(run_dir, "config.json"), out)
    with open(os.path.join(out, "config.json")) as f:
        config = json.load(f)
    config.update(distilled_from=name, distill_data=a.data, distill_lr=a.lr, distill_epochs=a.epochs,
                  distill_changed_weight=a.changed_weight, distill_min_z=a.min_z)
    with open(os.path.join(out, "config.json"), "w") as f:
        json.dump(config, f, indent=2)
    torch.save(to_torch_state_dict(params), os.path.join(out, "checkpoints", "policy_ep1.pt"))
    with open(os.path.join(out, "distill_log.json"), "w") as f:
        json.dump(log, f, indent=1)
    print(f"guardada en {out}")


if __name__ == "__main__":
    main()
