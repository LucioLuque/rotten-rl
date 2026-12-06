"""
rotten_rl/explain/critic.py  —  The network's critic (value network), for the explanations (level 1).

PPO trains a value network next to the policy; it estimates the round reward still to come (points
over the others' mean / 24, the round being the episode). The policy checkpoints (policy_ep*.pt) do
not keep it, but the training state does (<run>/state/ckpt.pkl, the whole TrainState), and
scripts/agents/export_agents.py copies it to data/agents/<n>p/value.npz. Reading the training state
needs no JAX (the JAX and optax classes in the pickle are replaced by stubs), so it runs anywhere.
"""

from __future__ import annotations

import os
import pickle

import numpy as np


def _stub(name):
    class Stub:
        def __new__(cls, *args, **kwargs):
            obj = object.__new__(cls)
            obj.args, obj.state = args, None
            return obj

        def __setstate__(self, state):
            self.state = state

    Stub.__name__ = name
    return Stub


class _Unpickler(pickle.Unpickler):
    def find_class(self, module, name):
        if module.split(".")[0] in ("rotten_rl", "optax", "jax", "jaxlib", "chex"):
            return _stub(f"{module}.{name}")
        return super().find_class(module, name)


def value_from_train_state(path):
    """[(W, b)] of the value network in a training state (<run>/state/ckpt.pkl)."""
    with open(path, "rb") as f:
        ts = _Unpickler(f).load()
    value = ts.args[1]                     # TrainState(policy, value, aux, step, key, ...)
    return [(np.asarray(w, np.float32), np.asarray(b, np.float32)) for w, b in value]


def save_value(value, path):
    np.savez(path, **{f"w{i}": w for i, (w, _) in enumerate(value)},
             **{f"b{i}": b for i, (_, b) in enumerate(value)})


def load_value(run):
    """The value network of a run or an exported agent, or None: <run>/value.npz (export_agents),
    else <run>/state/ckpt.pkl."""
    run = os.path.expanduser(run)
    path = os.path.join(run, "value.npz")
    if os.path.isfile(path):
        z = np.load(path)
        return [(z[f"w{i}"], z[f"b{i}"]) for i in range(len(z.files) // 2)]
    path = os.path.join(run, "state", "ckpt.pkl")
    if os.path.isfile(path):
        return value_from_train_state(path)
    return None
