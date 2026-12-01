"""
rotten_rl/search/pimc.py  —  PIMC (Perfect Information Monte Carlo) on the JAX engine.

At a decision of player p, PIMC does not know the other hands. It draws `num_samples` deals of the
cards p cannot see that agree with what p knows (its own hand, the cards already played, the trump
card, how many cards each player still holds and the suits each one is known to lack), and for each
deal and each legal action plays the rest of the ROUND with a policy network in every seat (all
players see the sampled deal through their own observation, as in a real match). The value of an
action is p's mean round reward over the samples; PIMC plays the best one.

Used as a stronger rival than the heuristic and to analyse the agent's decisions (how much it loses
against the best action PIMC finds). Known limits of PIMC: it ignores what the bids say about the
hands (no inference beyond the known voids), and inside each sampled deal the rollout policy plays
as if that deal were the real one ("strategy fusion").

Only legal actions are rolled out: at most MAX_LEGAL = 8 per decision (bids 0..7, or the cards of a
hand of at most 7).

Stage G (30/11, docs/search/): networks of any observation (808, or with history, format and extra
features: `_obs` builds what each network was trained with); `history_log_likelihood` weights each
sampled deal by how likely it makes everything the others did this round (bids and cards, replayed
in order with the network); `decide` plays the network's action unless PIMC finds a better one with a
margin (picked with half the samples, checked with the other half, paired on the same deals).
"""

from __future__ import annotations

import jax
import jax.numpy as jnp

from rotten_rl.jax_engine import game as jg
from rotten_rl.jax_engine.ppo import ILLEGAL, mlp

MAX_LEGAL = 8
SAMPLE_TRIES = 32          # random deals tried per sample to respect the known voids


def _unseen(state, player):
    """bool[52]: cards `player` cannot see (in other hands): not in its hand, not played this
    round, not the trump card."""
    return (~state.hands[player] & (state.played_by < 0)
            & (jnp.arange(52) != state.trump_card))


def known_voids(state):
    """bool[n, 4]: suits each player is known to lack this round: the suit led when it did not
    follow (state.voids) and, in a round with trump, trump too when it neither followed nor trumped
    (trumping is compulsory when void, so it had none). Read from the round's history (the trick of
    each card and who led it)."""
    n = state.hands.shape[0]
    played = state.played_by >= 0
    trump = jg.trump_suit(state)
    k = jnp.arange(jg.MAX_HAND)
    lead_mask = ((state.played_trick[None, :] == k[:, None])
                 & (state.played_by[None, :] == state.leaders[:, None]) & played[None, :])
    lead_suit = jnp.where(lead_mask.any(axis=1), jg.SUIT_OF[jnp.argmax(lead_mask, axis=1)], -1)
    led = lead_suit[jnp.maximum(state.played_trick, 0)]                 # [52] suit led in its trick
    no_trump_card = (played & (led >= 0) & (jg.SUIT_OF != led) & (jg.SUIT_OF != trump)
                     & (trump < jg.NO_TRUMP))
    owner = jnp.where(no_trump_card, state.played_by, n)                 # n = nobody
    lacks_trump = jnp.zeros((n + 1,), bool).at[owner].set(True)[:n]
    return state.voids | (lacks_trump[:, None] & (jnp.arange(4)[None, :] == trump))


def sample_hands_constrained(key, state, player, tries=8):
    """A deal of the unseen cards to the other players that respects everything `player` knows:
    each one gets exactly as many cards as it holds, only unseen cards, and none of a suit it is
    known to lack (known_voids: suits not followed, and trump when it did not trump). The most
    constrained players are dealt first; each takes its cards uniformly among the ones it can hold
    that are still free. A dead end (a later player without enough cards left) is retried up to
    `tries` times. Returns (hands, valid)."""
    n = state.hands.shape[0]
    unseen = _unseen(state, player)
    counts = jnp.where(jnp.arange(n) == player, 0, state.hands.sum(axis=1))
    can = unseen[None, :] & ~known_voids(state)[:, jg.SUIT_OF]           # [n, 52]
    order = jnp.argsort(can.sum(axis=1) - jnp.where(counts > 0, 0, 10 ** 6))  # dealt first

    def one(k):
        u = jax.random.uniform(k, (52,))

        def deal(carry, q):
            taken, hands = carry
            free = can[q] & ~taken
            rank = jnp.argsort(jnp.argsort(jnp.where(free, u, 2.0)))     # 0 = first free card
            mine = free & (rank < counts[q])
            return (taken | mine, hands.at[q].set(mine)), None

        (_, hands), _ = jax.lax.scan(deal, (jnp.zeros((52,), bool), jnp.zeros((n, 52), bool)),
                                     order)
        ok = (hands.sum(axis=1) == counts).all()
        return hands, ok

    hands_all, ok_all = jax.vmap(one)(jax.random.split(key, tries))
    first = jnp.argmax(ok_all)
    hands = hands_all[first].at[player].set(state.hands[player])
    return hands, ok_all.any()


def sample_hands(key, state, player):
    """A deal of the unseen cards to the other players: bool[n, 52], `player`'s hand unchanged.
    Each other player gets as many cards as it holds now; deals that give a player a suit it is
    known to lack are rejected (up to SAMPLE_TRIES; if none is valid, the last one is used).
    Returns (hands, valid)."""
    n = state.hands.shape[0]
    unseen = _unseen(state, player)
    counts = jnp.where(jnp.arange(n) == player, 0, state.hands.sum(axis=1))      # int[n]
    ends = jnp.cumsum(counts)
    starts = ends - counts

    def one(k):
        # Random order of the unseen cards first (the seen ones are pushed to the end).
        r = jax.random.uniform(k, (52,)) + jnp.where(unseen, 0.0, 2.0)
        order = jnp.argsort(r)                                   # unseen cards in random order
        pos = jnp.zeros((52,), jnp.int32).at[order].set(jnp.arange(52))  # card -> slot
        slot_of = (pos[:, None] >= starts[None, :]) & (pos[:, None] < ends[None, :])  # [52, n]
        dealt = unseen & slot_of.any(axis=1)
        q_of = jnp.argmax(slot_of, axis=1)                       # the q with starts[q] <= pos < ends[q]
        hands = (q_of[None, :] == jnp.arange(n)[:, None]) & dealt[None, :]
        lacks = state.voids[:, jg.SUIT_OF]                       # bool[n, 52]: q lacks that card's suit
        ok = ~(hands & lacks).any()
        return hands, ok

    hands_all, ok_all = jax.vmap(one)(jax.random.split(key, SAMPLE_TRIES))
    first = jnp.argmax(ok_all)                                   # first valid try (0 if none)
    others = hands_all[first]
    hands = others.at[player].set(state.hands[player])
    return hands, ok_all.any()


def _obs(params, state, player):
    """The observation `params` was trained with: its first values of the full one (808, + bid
    history, + format, + extra features)."""
    size = params[0][0].shape[0]
    longer = size > jg.OBS_SIZE
    obs = jg.observation(state, player, longer, longer, size > jg.obs_size(True, True))
    return obs[:size]


def _logits(params, state, player, dt=None):
    return jnp.where(jg.legal_mask(state), mlp(params, _obs(params, state, player)[None, :], dt)[0],
                     ILLEGAL)


def greedy_action(params, state):
    return jnp.argmax(_logits(params, state, state.current)).astype(jnp.int32)


def _policy_action(params, state, key, sample, dt=None):
    logits = _logits(params, state, state.current, dt)
    return jnp.where(sample, jax.random.categorical(key, logits), jnp.argmax(logits)).astype(jnp.int32)


def rollout_round(params, state, key, sample=False, reward_scheme="relative"):
    """Plays from `state` to the end of its round with `params` in every seat. Returns the round
    rewards float[n] (zeros if the state is already terminal)."""
    return rollout_round_full(params, state, key, sample, reward_scheme)[0]


def rollout_round_full(params, state, key, sample=False, reward_scheme="relative"):
    """rollout_round, also returning the state after the round (its scores include the round)."""
    n = state.hands.shape[0]
    start = state.round_ptr
    steps = n * (1 + 7)                                          # bids + plays of the largest round

    def body(carry, k):
        s, total, done = carry
        a = _policy_action(params, s, k, sample)
        s2, r = jg.step(s, a, reward_scheme)
        live = ~done
        s = jax.tree_util.tree_map(lambda x, y: jnp.where(live, y, x), s, s2)
        total = total + jnp.where(live, r, 0.0)
        done = done | (s.round_ptr != start) | jg.is_terminal(s)
        return (s, total, done), None

    init = (state, jnp.zeros((n,), jnp.float32), jg.is_terminal(state))
    (end, total, _), _ = jax.lax.scan(body, init, jax.random.split(key, steps))
    return total, end


def bid_log_likelihood(params, state, hands, player):
    """log P(the other players' bids this round | their hands are `hands`), under `params` (the
    network's bidding policy): the round is rebuilt at its start with `hands` plus the cards each one
    already played, and the bids made so far are replayed in order. Used to weight the sampled deals
    (deals that do not fit the bids count little)."""
    n = state.hands.shape[0]
    s0 = _round_start(state, hands)

    def body(carry, _):
        s, logp = carry
        q = s.current
        made = state.bids[q] >= 0
        a = jg.BID_OFFSET + jnp.maximum(state.bids[q], 0)
        lp = jax.nn.log_softmax(_logits(params, s, q))[a]
        logp = logp + jnp.where(made & (q != player), lp, 0.0)
        s2, _ = jg.step(s, a)
        s = jax.tree_util.tree_map(lambda x, y: jnp.where(made, y, x), s, s2)
        return (s, logp), None

    (_, logp), _ = jax.lax.scan(body, (s0, jnp.float32(0.0)), None, length=n)
    return logp


def _round_start(state, hands):
    """The current round rebuilt at its first bid, with `hands` plus the cards each one played."""
    n = state.hands.shape[0]
    start_hands = hands | (state.played_by[None, :] == jnp.arange(n)[:, None])
    return state._replace(
        hands=start_hands, bids=jnp.full((n,), -1, jnp.int32), phase=jnp.int32(jg.BIDDING),
        current=((state.dealer + 1) % n).astype(jnp.int32), tricks_won=jnp.zeros((n,), jnp.int32),
        lead_suit=jnp.int32(-1), trick=jnp.full((n,), -1, jnp.int32), trick_len=jnp.int32(0),
        tricks_done=jnp.int32(0), played_by=jnp.full((52,), -1, jnp.int32),
        voids=jnp.zeros((n, 4), bool), played_trick=jnp.full((52,), -1, jnp.int32),
        leaders=jnp.full((jg.MAX_HAND,), -1, jnp.int32))


def history_log_likelihood(params, state, hands, player, temperature=1.0):
    """log P(everything the other players did this round | their hands are `hands`), under the
    network's policy (softmax of its logits / `temperature`): the round is rebuilt at its start and
    every bid and card played so far is replayed in order (the order of the cards comes from the
    trick of each one and who led each trick). An action the sampled hands make illegal (a suit the
    player must have followed, a trump it had to play) gives ~-inf: that deal gets no weight."""
    n = state.hands.shape[0]
    taken = (state.bids >= 0).sum() + (state.played_by >= 0).sum()

    def body(carry, i):
        s, logp = carry
        q = s.current
        live = i < taken
        card = jnp.argmax((state.played_by == q) & (state.played_trick == s.tricks_done))
        a = jnp.where(s.phase == jg.BIDDING, jg.BID_OFFSET + jnp.maximum(state.bids[q], 0),
                      card).astype(jnp.int32)
        lp = jax.nn.log_softmax(_logits(params, s, q) / temperature)[a]
        logp = logp + jnp.where(live & (q != player), lp, 0.0)
        s2, _ = jg.step(s, a)
        s = jax.tree_util.tree_map(lambda x, y: jnp.where(live, y, x), s, s2)
        return (s, logp), None

    (_, logp), _ = jax.lax.scan(body, (_round_start(state, hands), jnp.float32(0.0)),
                                jnp.arange(n * (1 + jg.MAX_HAND)))
    return logp


def legal_actions(state):
    """(actions int[MAX_LEGAL], valid bool[MAX_LEGAL]): the legal actions of the current player,
    padded."""
    mask = jg.legal_mask(state)
    idx = jnp.nonzero(mask, size=MAX_LEGAL, fill_value=0)[0].astype(jnp.int32)
    valid = jnp.arange(MAX_LEGAL) < mask.sum()
    return idx, valid


def sample_values(params, state, key, num_samples=32, sample_rollouts=False,
                  reward_scheme="relative", infer="none", temperature=1.0, sampler="rejection"):
    """Per sampled deal, the value of each legal action of the current player (its round reward
    after the action, the rest of the round played by the network) and the deal's log weight.
    `infer`: "none" (all deals weigh the same), "bids" (`bid_log_likelihood`) or "history"
    (`history_log_likelihood`). `sampler`: "rejection" (sample_hands: only the suits not followed,
    an invalid deal if 32 tries fail) or "constrained" (sample_hands_constrained). Returns (actions int[8], valid bool[8], values float[S, 8],
    logw float[S], ok bool[S]). All actions are rolled out on the same deals (paired)."""
    p = state.current
    actions, valid = legal_actions(state)
    k_deal, k_roll = jax.random.split(key)

    def per_sample(kd, kr):
        if sampler == "constrained":
            hands, ok = sample_hands_constrained(kd, state, p)
        else:
            hands, ok = sample_hands(kd, state, p)
        s = state._replace(hands=hands)

        def per_action(a, k):
            s1, r = jg.step(s, a, reward_scheme)
            # The action may close the round itself (last card): then r already holds it.
            closed = s1.round_ptr != s.round_ptr
            rest = rollout_round(params, s1, k, sample_rollouts, reward_scheme)
            return jnp.where(closed, r, rest)[p]

        if infer == "history":
            logw = history_log_likelihood(params, state, hands, p, temperature)
        elif infer == "bids":
            logw = bid_log_likelihood(params, state, hands, p)
        else:
            logw = jnp.float32(0.0)
        return jax.vmap(per_action)(actions, jax.random.split(kr, MAX_LEGAL)), ok, logw

    vals, oks, logw = jax.vmap(per_sample)(jax.random.split(k_deal, num_samples),
                                           jax.random.split(k_roll, num_samples))
    return actions, valid, vals, logw, oks


def action_values(params, state, key, num_samples=32, sample_rollouts=False,
                  reward_scheme="relative", infer_bids=False, infer=None, temperature=1.0,
                  sampler="rejection"):
    """PIMC values of the current player's legal actions.
    Returns (actions int[8], values float[8] (-inf where not valid), valid bool[8], sampled_ok):
    values = mean round reward of the current player over `num_samples` sampled deals, weighted as
    `infer` says (see sample_values; `infer_bids` is the old name of infer="bids")."""
    infer = infer or ("bids" if infer_bids else "none")
    actions, valid, vals, logw, oks = sample_values(params, state, key, num_samples,
                                                    sample_rollouts, reward_scheme, infer,
                                                    temperature, sampler)
    w = jax.nn.softmax(logw)                                     # uniform with infer="none"
    values = jnp.where(valid, (w[:, None] * vals).sum(axis=0), -jnp.inf)
    return actions, values, valid, oks.mean()


def decide(params, state, key, num_samples=128, infer="history", z=2.0, margin=0.0,
           sample_rollouts=False, temperature=1.0, sampler="rejection"):
    """The network's action, unless PIMC finds a better one: half of the samples pick PIMC's best
    action; on the other half (paired: the same deals for both actions) the gain of that action
    over the network's must exceed `z` standard errors plus `margin` (in round reward, points / 24).
    Returns (action, info dict: gain, se, changed, ess = effective number of deals of the check,
    impossible = share of the check's deals that contradict what was played, weight ~0)."""
    a0 = greedy_action(params, state)
    k1, k2 = jax.random.split(key)
    half = max(num_samples // 2, 1)
    actions, valid, v1, lw1, _ = sample_values(params, state, k1, half, sample_rollouts,
                                               infer=infer, temperature=temperature,
                                               sampler=sampler)
    _, _, v2, lw2, _ = sample_values(params, state, k2, half, sample_rollouts, infer=infer,
                                     temperature=temperature, sampler=sampler)
    w1, w2 = jax.nn.softmax(lw1), jax.nn.softmax(lw2)
    best = jnp.argmax(jnp.where(valid, w1 @ v1, -jnp.inf))
    net = jnp.argmax((actions == a0) & valid)
    d = v2[:, best] - v2[:, net]
    gain = w2 @ d
    ess = 1.0 / (w2 ** 2).sum()
    se = jnp.sqrt((w2 @ (d - gain) ** 2) / jnp.maximum(ess - 1.0, 1.0))
    change = (best != net) & (gain > z * se + margin)
    action = jnp.where(change, actions[best], a0).astype(jnp.int32)
    return action, dict(gain=gain, se=se, changed=change, ess=ess,
                        impossible=(lw2 < -1e3).mean())


def pimc_action(params, state, key, num_samples=32, sample_rollouts=False, infer_bids=False,
                infer=None, temperature=1.0, sampler="rejection"):
    """The action PIMC plays: the legal one with the highest value."""
    actions, values, _, _ = action_values(params, state, key, num_samples, sample_rollouts,
                                          infer_bids=infer_bids, infer=infer,
                                          temperature=temperature, sampler=sampler)
    return actions[jnp.argmax(values)]
