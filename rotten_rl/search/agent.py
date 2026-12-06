"""
rotten_rl/search/agent.py  —  A PIMC player for the pyspiel "podrida" game (scripts/play.py).

PIMC runs on the JAX engine, so at each decision the pyspiel match is rebuilt as a JAX match: the
deal of every round started so far comes from the chance actions of the pyspiel history (the cards
dealt, in order, then the rest), the format from the pyspiel state, and the moves are replayed. The
rounds not dealt yet get any order: PIMC only simulates the current round.

With particles (`num_particles` > 0), each seat that PIMC plays follows the round with its own
particle filter (particles.py), updated with every move.

Recipes (docs/search/README.md, 5-6/12/2026): with 2 to 4 players, 4096 fresh deals, no smoothing;
with 5 to 7, 512 deals + 512 particles and temperature 4. Always z = 0.5, weights from all that was
played this round, deals that respect it ("constrained"). Without a GPU, 4 players use 1024 deals
(1 s per move on 4 cores of the lab's i7 instead of 4.8 s, and the same as 2048 in quality).
"""

from __future__ import annotations

import os

import jax
import jax.numpy as jnp
import numpy as np

from rotten_rl.jax_engine import game as jg

from . import particles as pf
from . import pimc


def has_gpu():
    return any(d.platform == "gpu" for d in jax.devices())


def recipe(num_players, gpu=True):
    """(samples, particles, temperature) of the final recipe for this number of players; without a
    GPU, 4 players use 1024 deals so a move stays near 1 s."""
    if num_players <= 4:
        return (4096 if gpu or num_players < 4 else 1024), 0, 1.0
    return 512, 512, 4.0


def load_params(run):
    """JAX params of a run or an exported agent (data/agents/<n>p), from its torch policy."""
    import torch

    from rotten_rl.jax_engine.ppo import from_torch_state_dict
    from rotten_rl.tournament_report import policy_file

    path, _, _ = policy_file(os.path.expanduser(run))
    return from_torch_state_dict(torch.load(path, map_location="cpu"))


def split_history(game, history):
    """(orders, moves) of a pyspiel history: the card order of each round dealt so far (dealt cards,
    then the rest) and the players' actions, in order."""
    state = game.new_initial_state()
    orders, dealt, moves = [], [], []
    for a in history:
        if state.is_chance_node():
            dealt.append(a)
            state.apply_action(a)
            if not state.is_chance_node():
                orders.append(dealt + [c for c in range(52) if c not in dealt])
                dealt = []
        else:
            moves.append(a)
            state.apply_action(a)
    return orders, moves


def format_arrays(game):
    """(round_h int[MAX_ROUNDS], no_trump bool[MAX_ROUNDS], no_repeat) of a pyspiel podrida game."""
    st = game.new_initial_state()
    round_h = np.zeros(jg.MAX_ROUNDS, np.int32)
    round_h[:len(st._ladder)] = st._ladder
    no_trump = np.zeros(jg.MAX_ROUNDS, bool)
    no_trump[:len(st._no_trump)] = st._no_trump
    return round_h, no_trump, bool(getattr(st, "_no_repeat_bid", False))


_step = jax.jit(jg.step)


def jax_match(game, history):
    """The JAX match at the end of a pyspiel `history` (the rounds not dealt yet get any order)."""
    orders, moves = split_history(game, history)
    round_h, no_trump, no_repeat = format_arrays(game)
    padded = orders + [orders[-1]] * (jg.MAX_ROUNDS - len(orders))
    state = jg.new_game(np.array(padded), game.num_players(), no_repeat, round_h, no_trump)
    for a in moves:
        state, _ = _step(state, jnp.int32(a))
    return state


class PimcAgent:
    """`agent(state, legal) -> action` for a pyspiel state, like the agents of tournament.make_agent."""

    def __init__(self, params, game, samples=None, num_particles=None, temperature=None, z=0.5,
                 seed=0, seats=()):
        """`seats`: the seats this agent will play, so their particle filters start at each deal
        (a seat not listed gets its filter at its first decision, with the moves before it only
        reflected through the deals' weights)."""
        n = game.num_players()
        s, p, t = recipe(n, has_gpu())
        self.samples = s if samples is None else samples
        self.num_particles = p if num_particles is None else num_particles
        self.temperature = t if temperature is None else temperature
        self.params, self.game, self.n = params, game, n
        self.round_h, self.no_trump, self.no_repeat = format_arrays(game)
        self.key = jax.random.PRNGKey(seed)
        self._step = jax.jit(jg.step)
        self._decide = jax.jit(
            lambda st, k, pt: pimc.decide(params, st, k, self.samples, infer="history", z=z,
                                          temperature=self.temperature, sampler="constrained",
                                          particles=pt)[0])
        self._track = jax.jit(
            lambda pt, st, a, nw, seat, k: pf.track(params, pt, st, a, nw, seat, k,
                                                    self.temperature))
        self._init = jax.jit(lambda k, st, seat: pf.init(k, st, seat, self.num_particles))
        self.seats = list(seats) if self.num_particles else []
        self._reset()

    def set_seats(self, seats):
        """The seats this agent plays from the next match on (scripts/play.py rotates the seats)."""
        self.seats = list(seats) if self.num_particles else []
        self._reset()

    def warm_up(self, rng, decisions=3):
        """Compiles everything on a throwaway match (the first decision otherwise takes long)."""
        state = self.game.new_initial_state()
        seats, self.seats = self.seats, list(range(self.n)) if self.num_particles else []
        self._reset()
        while decisions > 0 and not state.is_terminal():
            if state.is_chance_node():
                outcomes = [c for c, _ in state.chance_outcomes()]
                state.apply_action(outcomes[rng.randint(len(outcomes))])
                continue
            state.apply_action(self(state, state.legal_actions()))
            decisions -= 1
        self.set_seats(seats)

    def _reset(self):
        self.orders = []          # orders of the rounds dealt so far
        self.moves = 0            # moves already applied to self.state
        self.state = None
        self.filters = {s: None for s in self.seats}   # seat -> Particles, for the seats PIMC plays

    def _next_key(self):
        self.key, k = jax.random.split(self.key)
        return k

    def _apply(self, action):
        new, _ = self._step(self.state, jnp.int32(action))
        for seat, parts in self.filters.items():
            self.filters[seat] = self._track(parts, self.state, jnp.int32(action), new,
                                             jnp.int32(seat), self._next_key())
        self.state = new

    def _sync(self, pstate):
        """self.state = the JAX match at pstate (rebuilt when a new round was dealt)."""
        orders, moves = split_history(self.game, pstate.history())
        if self.state is None or orders[:len(self.orders)] != self.orders or len(moves) < self.moves:
            self._reset()                                         # a new match
        if orders != self.orders:                                 # a round was dealt: rebuild
            # Earlier rounds are replayed as they are; the filters start at this round's deal and
            # observe its moves.
            padded = orders + [orders[-1]] * (jg.MAX_ROUNDS - len(orders))
            self.state = jg.new_game(np.array(padded), self.n, self.no_repeat, self.round_h,
                                     self.no_trump)
            seats = list(self.filters)
            self.filters = {}
            i = 0
            while i < len(moves) and int(self.state.round_ptr) < len(orders) - 1:
                self.state, _ = self._step(self.state, jnp.int32(moves[i]))
                i += 1
            for seat in seats:
                self.filters[seat] = self._init(self._next_key(), self.state, jnp.int32(seat))
            self.orders, self.moves = orders, i
        for a in moves[self.moves:]:
            self._apply(a)
        self.moves = len(moves)

    def __call__(self, pstate, legal):
        if len(legal) == 1:
            self._sync(pstate)
            self.last_particles = None
            return int(legal[0])
        self._sync(pstate)
        seat = int(self.state.current)
        assert seat == pstate.current_player()
        parts = None
        if self.num_particles:
            if seat not in self.filters:                          # first decision of this seat
                self.filters[seat] = self._init(self._next_key(), self.state, jnp.int32(seat))
            parts = self.filters[seat]
        action = int(self._decide(self.state, self._next_key(), parts))
        assert action in legal, (action, legal)
        self.last_particles = parts            # what this decision simulated (explain/live.py uses it)
        return action
