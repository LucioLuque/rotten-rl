"""
rotten_rl/explain/live.py  —  Explanations during a pyspiel match (scripts/play.py --explain).

`Explainer` takes pyspiel histories (rebuilt as JAX matches, search/agent.jax_match) and returns the
explanation of a decision (core.explain) or the critical moments of a list of decisions: the ones
where the chosen option lost the most against the best one, according to the simulation.
"""

from __future__ import annotations

import jax
import numpy as np

from rotten_rl.search.agent import has_gpu, jax_match, recipe

from .core import explain


def load_agent_files(agent_dir):
    """(obs_mean, bid_rules) written by scripts/explain/probes.py --agent_dir, or None for each."""
    import json
    import os
    obs_mean = rules = None
    path = os.path.join(agent_dir, "obs_mean.npz")
    if os.path.isfile(path):
        z = np.load(path)
        obs_mean = {k: z[k] for k in ("bid", "card")}
    path = os.path.join(agent_dir, "bid_rules.json")
    if os.path.isfile(path):
        with open(path) as f:
            rules = json.load(f)
    return obs_mean, rules


class Explainer:
    def __init__(self, params, game, num_deals=None, seed=0, value_params=None, obs_mean=None):
        """`value_params`: the network's critic (critic.load_value), to show what it expects;
        `obs_mean`: {"bid": ..., "card": ...} the mean observations (load_agent_files), to show what
        weighed in each decision."""
        self.params, self.game, self.value_params = params, game, value_params
        self.obs_mean = obs_mean
        # 4096 deals make the reasons steadier (docs/explain/README.md); on a CPU, 1024 (~1 s).
        self.num_deals = num_deals or (4096 if has_gpu() else 1024)
        self.temperature = recipe(game.num_players())[2]
        self.key = jax.random.PRNGKey(seed)

    def _key(self):
        self.key, k = jax.random.split(self.key)
        return k

    def explain(self, history, choice=None, num_deals=None, particles=None):
        """The explanation of the decision after `history` (a pyspiel history), of `choice` (by
        default, the network's). `particles`: those PIMC simulated for that decision
        (search/agent.PimcAgent.last_particles), simulated too."""
        state = jax_match(self.game, history)
        return explain(self.params, state, self._key(), num_deals or self.num_deals,
                       self.temperature, particles=particles, choice=choice,
                       value_params=self.value_params, obs_mean=self.obs_mean)

    def warm_up(self, rng):
        """Compiles on a throwaway decision (the first explanation otherwise takes long)."""
        state = self.game.new_initial_state()
        while state.is_chance_node():
            outcomes = [c for c, _ in state.chance_outcomes()]
            state.apply_action(outcomes[rng.randint(len(outcomes))])
        self.explain(state.history())

    def moments(self, decisions, top=4, num_deals=256):
        """The critical moments among `decisions` [(history, action)]: [(loss, round, explanation)]
        with the largest loss (the best option's value minus the chosen one's, when it exceeds 2
        standard errors), at most `top`, in match order."""
        out = []
        for history, action in decisions:
            state = jax_match(self.game, history)
            if int(np.asarray(state.hands[int(state.current)]).sum()) == 0:
                continue
            e = explain(self.params, state, self._key(), num_deals, self.temperature, choice=action)
            loss = -e["gain"]
            if len(e["options"]) > 1 and loss > 2.0 * e["se"] and loss > 0.5:
                out.append((loss, int(state.round_ptr) + 1, e))
        out = sorted(out, key=lambda x: -x[0])[:top]
        return sorted(out, key=lambda x: x[1])
