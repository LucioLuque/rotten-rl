"""
scripts/setup/play_check.py  —  Checks that play.py's PIMC and explanations run on this computer, without a
window: for 3 and 7 players, loads the agent, compiles, plays a few decisions with PIMC (the recipe
for this computer, rotten_rl/search/agent.recipe) and explains one. Prints how long each takes.
scripts/setup/play_setup.sh runs it.
"""

import os
import random
import sys
import time

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", ".."))
import numpy as np  # noqa: E402
import pyspiel  # noqa: E402

import rotten_rl.openspiel_game  # noqa: E402,F401  registers "podrida"
from rotten_rl.explain.critic import load_value  # noqa: E402
from rotten_rl.explain.live import Explainer, load_agent_files  # noqa: E402
from rotten_rl.explain.text import describe  # noqa: E402
from rotten_rl.search.agent import PimcAgent, has_gpu, load_params  # noqa: E402

AGENTS = os.path.join(os.path.dirname(__file__), "..", "..", "data", "agents")


def main():
    print(f"GPU: {'sí' if has_gpu() else 'no (CPU)'}")
    for n in (3, 7):
        agent_dir = os.path.join(AGENTS, f"{n}p")
        game = pyspiel.load_game("podrida", {"players": n})
        params = load_params(agent_dir)
        t = time.time()
        agent = PimcAgent(params, game, seats=list(range(1, n)))
        agent.warm_up(np.random.RandomState(0))
        agent.set_seats(range(1, n))
        compile_s = time.time() - t
        rng = random.Random(0)
        state = game.new_initial_state()
        times, decided, decision = [], 0, None
        while not state.is_terminal() and decided < 6:
            if state.is_chance_node():
                state.apply_action(rng.choice([c for c, _ in state.chance_outcomes()]))
                continue
            legal = state.legal_actions()
            if len(legal) > 1:
                decision = list(state.history())         # the last decision with options, to explain
            if state.current_player() != 0 and len(legal) > 1:
                t = time.time()
                a = agent(state, legal)
                times.append(time.time() - t)
                decided += 1
            else:
                a = rng.choice(legal)
            state.apply_action(a)
        obs_mean, _ = load_agent_files(agent_dir)
        ex = Explainer(params, game, value_params=load_value(agent_dir), obs_mean=obs_mean)
        t = time.time()
        e = ex.explain(decision)
        explain_s = time.time() - t
        print(f"{n} jugadores: compila en {compile_s:.0f} s; PIMC ({agent.samples} repartos"
              f"{f' + {agent.num_particles} partículas' if agent.num_particles else ''}) "
              f"{np.median(times):.1f} s por jugada; una explicación {explain_s:.1f} s (la primera compila)")
        print("   " + "\n   ".join(describe(e)[:3]))


if __name__ == "__main__":
    main()
