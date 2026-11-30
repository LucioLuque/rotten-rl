"""
rotten_rl/jax_engine/game.py  —  A whole match of La Podrida in JAX (stage 2).

The same game as `rotten_rl/openspiel_game.py` (pyspiel "podrida"): the 13-round ladder
1..7..1, the dealer rotating each round, bidding with the last-bidder restriction, tricks with the
follow-suit and must-trump rules, scoring (10 + 2*tricks if you make your bid, else tricks), the
per-round reward ("raw" or "relative", divided by 24) and the 808-value information state of each
player. Fixed shapes and no Python control flow per move: `jax.jit` + `jax.vmap` run thousands of
matches at once.

Actions are the pyspiel ones: 0..51 play that card (suit * 13 + rank), 52 + b bid b.

Deals: `new_game(orders)` takes, for each round, an order of the 52 cards. As in the pyspiel
wrapper, the first h go to player 0, the next h to player 1, ..., and the next one is the trump card.
`random_game(key, n)` draws them. Giving the orders makes a match reproducible and lets the tests
replay a pyspiel match exactly.

Rule variant (stage D of docs/plan.md, docs/rule_variants/): `no_repeat_bid`, nobody may bid the
same amount 3 rounds in a row, unless no other bid is legal (the last-bidder restriction wins). It is
a field of the state (set by `new_game`), so `legal_mask` and `step` follow it; the observation adds
each player's bids of the two previous rounds only with `observation(..., bid_history=True)`
(OBS_SIZE + HISTORY_SIZE values), so networks of the plain game keep their 808 inputs.

Match formats (docs/rule_variants/, rotten_rl/jax_engine/formats.py): the state carries the hand size
of each round (`round_h`, 0 past the last one) and which rounds are played without trump
(`no_trump`): no card is turned, follow the suit led if you can, else play anything, and the highest
card of the suit led wins. `new_game` defaults to the 13-round ladder with trump in every round (the
game of pyspiel); `format_game` draws the format. The observation adds the format (the rounds left:
hand size and trump of each, and whether the no-repeat rule is on) only with
`observation(..., format_info=True)`.

Extra features (docs/observation/, 30/11): with `observation(..., extra=True)` (only after the
history and the format), EXTRA_SIZE more values: how strong each card of my hand is (higher cards of
its suit still unseen, and whether it is the highest one left), round totals (bids against cards,
tricks still needed against tricks left) and the order of the round (the trick of each card played,
who led each trick).

Not here: `infer_trump_void` (off by default; it did not help) and the hidden hands of the central
critic.
"""

from __future__ import annotations

from typing import NamedTuple

import jax
import jax.numpy as jnp

MAX_PLAYERS = 7
NUM_ACTIONS = 60                                   # 52 cards + bids 0..7
BID_OFFSET = 52
LADDER = jnp.array([1, 2, 3, 4, 5, 6, 7, 6, 5, 4, 3, 2, 1], jnp.int32)
NUM_ROUNDS = 13
SCORE_CEILING = 228.0                              # sum of 10 + 2h over the ladder
ROUND_SCORE_NORM = 24.0
OBS_SIZE = 808
HISTORY_SIZE = MAX_PLAYERS * 2 * 9                # per relative seat, last and second-last bid
MAX_ROUNDS = 16                                    # rounds of the longest format (formats.py)
FORMAT_SIZE = MAX_ROUNDS * 9 + 1                   # rounds left (one-hot h 0..7 + no trump), the rule
MAX_HAND = 7
# extra: higher unseen /12 and "highest left" per card of my hand (52 + 52), 3 round totals, trick
# of each card played this round (52 x one-hot 7), relative leader of each trick (7 x one-hot 7)
EXTRA_SIZE = 52 + 52 + 3 + 52 * MAX_HAND + MAX_HAND * MAX_PLAYERS
NO_TRUMP = 4                                       # trump "suit" of a round without trump

SUIT_OF = jnp.arange(52) // 13
RANK_OF = jnp.arange(52) % 13
SUIT_MASKS = jnp.stack([SUIT_OF == s for s in range(4)])          # bool[4, 52]

BIDDING, PLAYING, TERMINAL = 0, 1, 2


class GameState(NamedTuple):
    orders: jnp.ndarray       # int[MAX_ROUNDS, 52]  card order of each round's deal
    round_ptr: jnp.ndarray    # int          round in the ladder (13 when the match is over)
    phase: jnp.ndarray        # int          BIDDING, PLAYING or TERMINAL
    dealer: jnp.ndarray       # int
    current: jnp.ndarray      # int          player to move
    hands: jnp.ndarray        # bool[n, 52]
    trump_card: jnp.ndarray   # int
    bids: jnp.ndarray         # int[n]       -1 = not bid yet
    tricks_won: jnp.ndarray   # int[n]
    scores: jnp.ndarray       # int[n]       accumulated over the match
    lead_suit: jnp.ndarray    # int          -1 = nobody played in this trick yet
    trick: jnp.ndarray        # int[n]       card each player put in the current trick, -1 if not
    trick_len: jnp.ndarray    # int
    tricks_done: jnp.ndarray  # int
    played_by: jnp.ndarray    # int[52]      who played each card this round, -1 if nobody
    voids: jnp.ndarray        # bool[n, 4]   known not to hold that suit (did not follow it)
    prev_bids: jnp.ndarray    # int[n, 2]    bid in the previous and the second previous round, -1 if none
    no_repeat_bid: jnp.ndarray  # bool       the variant: no bidding the same 3 rounds in a row
    round_h: jnp.ndarray      # int[MAX_ROUNDS]   hand size of each round, 0 past the last
    no_trump: jnp.ndarray     # bool[MAX_ROUNDS]  rounds played without trump
    played_trick: jnp.ndarray  # int[52]     trick (0..h-1) in which each card was played this round, -1
    leaders: jnp.ndarray      # int[MAX_HAND]  who led each trick of this round, -1 if not started


def _round_start(orders, round_h, round_ptr, dealer, n):
    """Hands, trump card and first player of round `round_ptr` (dealer already rotated)."""
    i = jnp.minimum(round_ptr, MAX_ROUNDS - 1)
    h = jnp.maximum(round_h[i], 1)
    order = orders[i]
    pos = jnp.arange(52)
    owner = jnp.where(pos < n * h, pos // h, -1)             # position in the order -> player
    owner_of_card = jnp.full((52,), -1, jnp.int32).at[order].set(owner)
    hands = owner_of_card[None, :] == jnp.arange(n)[:, None]
    trump_card = order[n * h]
    return hands, trump_card, (dealer + 1) % n


def obs_size(bid_history=False, format_info=False, extra=False):
    return (OBS_SIZE + (HISTORY_SIZE if bid_history else 0) + (FORMAT_SIZE if format_info else 0)
            + (EXTRA_SIZE if extra else 0))


CLASSIC_H = jnp.concatenate([LADDER, jnp.zeros(MAX_ROUNDS - NUM_ROUNDS, jnp.int32)])


def new_game(orders, num_players, no_repeat_bid=False, round_h=None, no_trump=None):
    """A match at its first decision (player after the dealer bids). `orders` int[R, 52], one
    order per round (R >= the rounds of the format; with fewer than MAX_ROUNDS, the last is repeated
    for the unused ones). Default format: the 13-round ladder, trump in every round."""
    n = num_players
    orders = jnp.asarray(orders, jnp.int32)
    if orders.shape[0] < MAX_ROUNDS:
        orders = jnp.concatenate([orders, jnp.repeat(orders[-1:], MAX_ROUNDS - orders.shape[0], 0)])
    round_h = CLASSIC_H if round_h is None else jnp.asarray(round_h, jnp.int32)
    no_trump = (jnp.zeros(MAX_ROUNDS, bool) if no_trump is None else jnp.asarray(no_trump, bool))
    hands, trump_card, first = _round_start(orders, round_h, 0, 0, n)
    return GameState(
        orders=orders, round_ptr=jnp.int32(0), phase=jnp.int32(BIDDING), dealer=jnp.int32(0),
        current=jnp.int32(first), hands=hands, trump_card=trump_card.astype(jnp.int32),
        bids=jnp.full((n,), -1, jnp.int32), tricks_won=jnp.zeros((n,), jnp.int32),
        scores=jnp.zeros((n,), jnp.int32), lead_suit=jnp.int32(-1),
        trick=jnp.full((n,), -1, jnp.int32), trick_len=jnp.int32(0), tricks_done=jnp.int32(0),
        played_by=jnp.full((52,), -1, jnp.int32), voids=jnp.zeros((n, 4), bool),
        prev_bids=jnp.full((n, 2), -1, jnp.int32), no_repeat_bid=jnp.asarray(no_repeat_bid, bool),
        round_h=round_h, no_trump=no_trump, played_trick=jnp.full((52,), -1, jnp.int32),
        leaders=jnp.full((MAX_HAND,), -1, jnp.int32))


def random_game(key, num_players, no_repeat_bid=False):
    """The 13-round ladder with trump (the same deals as before formats existed)."""
    orders = jax.vmap(lambda k: jax.random.permutation(k, 52))(jax.random.split(key, NUM_ROUNDS))
    return new_game(orders, num_players, no_repeat_bid)


def format_game(key, num_players):
    """A match with its format drawn by formats.sample_format (ladder, rounds without trump and the
    no-repeat rule)."""
    from . import formats
    k_fmt, k_deal = jax.random.split(key)
    h, nt, no_repeat = formats.sample_format(k_fmt)
    orders = jax.vmap(lambda k: jax.random.permutation(k, 52))(jax.random.split(k_deal, MAX_ROUNDS))
    return new_game(orders, num_players, no_repeat, h, nt)


def num_rounds(state):
    return (state.round_h > 0).sum()


def hand_size(state):
    return jnp.maximum(state.round_h[jnp.minimum(state.round_ptr, MAX_ROUNDS - 1)], 1)


def trump_suit(state):
    """Suit of trump in the current round, NO_TRUMP (4) in a round without trump."""
    nt = state.no_trump[jnp.minimum(state.round_ptr, MAX_ROUNDS - 1)]
    return jnp.where(nt, NO_TRUMP, SUIT_OF[state.trump_card]).astype(jnp.int32)


def is_terminal(state):
    return state.phase == TERMINAL


def legal_mask(state):
    """bool[60]: legal actions of the current player (all False at the end)."""
    n = state.hands.shape[0]
    h = hand_size(state)
    # Bidding: 0..h, and the last bidder may not make the bids add up to h.
    bids_made = (state.bids >= 0).sum()
    forbidden = h - jnp.where(state.bids >= 0, state.bids, 0).sum()
    b = jnp.arange(8)
    bid_ok = (b <= h) & ~((bids_made == n - 1) & (b == forbidden))
    # Variant: not the same bid as in the two previous rounds, unless nothing else is left.
    prev = state.prev_bids[state.current]
    repeated = state.no_repeat_bid & (prev[0] >= 0) & (prev[0] == prev[1])
    no_repeat = bid_ok & ~(repeated & (b == prev[0]))
    bid_ok = jnp.where(no_repeat.any(), no_repeat, bid_ok)
    # Playing: follow suit; if void, trump if you can; else anything.
    hand = state.hands[state.current]
    follow = hand & SUIT_MASKS[jnp.maximum(state.lead_suit, 0)]
    trumps = hand & (SUIT_OF == trump_suit(state))
    void_choice = jnp.where(trumps.any(), trumps, hand)
    card_ok = jnp.where(state.lead_suit < 0, hand,
                        jnp.where(follow.any(), follow, void_choice))
    bidding = state.phase == BIDDING
    playing = state.phase == PLAYING
    return jnp.concatenate([card_ok & playing, bid_ok & bidding])


def _winner(trick, lead_suit, trump_suit):
    """Who is winning a (possibly unfinished) trick: highest trump, else highest of the lead suit."""
    c = jnp.maximum(trick, 0)
    power = jnp.where(SUIT_OF[c] == trump_suit, 200 + RANK_OF[c],
                      jnp.where(SUIT_OF[c] == lead_suit, 100 + RANK_OF[c], 0))
    return jnp.argmax(jnp.where(trick >= 0, power, -1)).astype(jnp.int32)


def _round_rewards(points, n, scheme):
    points = points.astype(jnp.float32)
    if scheme == "relative":
        others = (points.sum() - points) / (n - 1)
        return (points - others) / ROUND_SCORE_NORM
    return points / ROUND_SCORE_NORM


def final_rewards(scores, rank_weight=0.25):
    """float[n]: the end-of-match bonus of each player (before scaling by lambda), zero-sum.
    Winning share (1 to the top score, split on ties) minus 1/n, plus `rank_weight` times the place
    in [-0.5, 0.5] (best = +0.5, worst = -0.5, ties averaged)."""
    n = scores.shape[0]
    s = scores.astype(jnp.float32)
    top = s == s.max()
    win = top / top.sum() - 1.0 / n
    above = (s[None, :] > s[:, None]).sum(axis=1)           # players strictly ahead
    tied = (s[None, :] == s[:, None]).sum(axis=1) - 1       # others with the same score
    rank = above + tied / 2.0                               # 0 = first, n - 1 = last
    place = 0.5 - rank / (n - 1)
    return win + rank_weight * place


def step(state, action, reward_scheme="relative"):
    """Applies `action` for the current player. Returns (state, rewards float[n]): the rewards are
    nonzero only on the move that closes a round. A no-op at the end of the match."""
    n = state.hands.shape[0]
    p = state.current
    h = hand_size(state)
    zeros = jnp.zeros((n,), jnp.float32)

    # --- bid ---
    bids = state.bids.at[p].set(action - BID_OFFSET)
    all_bid = (bids >= 0).sum() == n
    after_bid = state._replace(
        bids=bids,
        phase=jnp.where(all_bid, PLAYING, BIDDING).astype(jnp.int32),
        current=jnp.where(all_bid, (state.dealer + 1) % n, (p + 1) % n).astype(jnp.int32))

    # --- play a card ---
    card = jnp.clip(action, 0, 51)
    suit = SUIT_OF[card]
    leading = state.lead_suit < 0
    lead_suit = jnp.where(leading, suit, state.lead_suit)
    voids = state.voids.at[p, jnp.maximum(state.lead_suit, 0)].set(
        state.voids[p, jnp.maximum(state.lead_suit, 0)] | (~leading & (suit != state.lead_suit)))
    trick = state.trick.at[p].set(card)
    trick_len = state.trick_len + 1
    full = trick_len == n
    winner = _winner(trick, lead_suit, trump_suit(state))
    tricks_won = state.tricks_won.at[winner].add(full.astype(jnp.int32))
    tricks_done = state.tricks_done + full.astype(jnp.int32)
    after_play = state._replace(
        hands=state.hands.at[p, card].set(False),
        lead_suit=jnp.where(full, -1, lead_suit).astype(jnp.int32),
        voids=voids,
        trick=jnp.where(full, -1, trick),
        trick_len=jnp.where(full, 0, trick_len).astype(jnp.int32),
        tricks_done=tricks_done,
        tricks_won=tricks_won,
        played_by=state.played_by.at[card].set(p),
        played_trick=state.played_trick.at[card].set(state.tricks_done),
        leaders=jnp.where(leading, state.leaders.at[state.tricks_done].set(p), state.leaders),
        current=jnp.where(full, winner, (p + 1) % n).astype(jnp.int32))

    # --- the round closes: score, reward, next round (or the end) ---
    round_over = full & (tricks_done == h)
    made = tricks_won == state.bids
    points = jnp.where(made, 10 + 2 * tricks_won, tricks_won)
    rewards = _round_rewards(points, n, reward_scheme)
    next_ptr = state.round_ptr + 1
    next_dealer = (state.dealer + 1) % n
    hands, trump_card, first = _round_start(state.orders, state.round_h, next_ptr, next_dealer, n)
    over = next_ptr >= num_rounds(state)
    next_round = after_play._replace(
        round_ptr=next_ptr, dealer=next_dealer,
        phase=jnp.where(over, TERMINAL, BIDDING).astype(jnp.int32),
        current=jnp.where(over, 0, first).astype(jnp.int32),
        hands=hands, trump_card=trump_card.astype(jnp.int32),
        bids=jnp.full((n,), -1, jnp.int32), tricks_won=jnp.zeros((n,), jnp.int32),
        scores=state.scores + points, lead_suit=jnp.int32(-1),
        trick=jnp.full((n,), -1, jnp.int32), trick_len=jnp.int32(0), tricks_done=jnp.int32(0),
        played_by=jnp.full((52,), -1, jnp.int32), voids=jnp.zeros((n, 4), bool),
        prev_bids=jnp.stack([state.bids, state.prev_bids[:, 0]], axis=1),
        played_trick=jnp.full((52,), -1, jnp.int32), leaders=jnp.full((MAX_HAND,), -1, jnp.int32))

    def pick(cond, a, b):
        return jax.tree_util.tree_map(lambda x, y: jnp.where(cond, x, y), a, b)

    played = pick(round_over, next_round, after_play)
    new = pick(state.phase == BIDDING, after_bid, played)
    new = pick(is_terminal(state), state, new)
    rewards = jnp.where((state.phase == PLAYING) & round_over, rewards, zeros)
    return new, rewards


def observation(state, player, bid_history=False, format_info=False, extra=False):
    """float32[808]: the information state of `player`, the same as
    `rotten_rl.openspiel_game.info_state_tensor` (zeros at the end of the match). With
    `bid_history`, followed by HISTORY_SIZE values: for each relative seat, one-hots (none, 0..7) of
    its bid in the previous round and in the one before (for the no_repeat_bid variant). With
    `format_info`, then FORMAT_SIZE values: for the current round and the ones after it (up to
    MAX_ROUNDS, by distance), a one-hot of the hand size (0 = no round) and 1 if without trump; and 1
    if the no-repeat rule is on. With `extra` (after both), then EXTRA_SIZE values: for each card in
    my hand, the higher cards of its suit not seen yet (not played, not mine, not the turned trump)
    / 12, and 1 if none (the highest left); the bids made / h, the tricks still needed by those who
    bid (sum of max(bid - won, 0)) / h and the tricks left / h; for each card played this round, a
    one-hot of its trick (0..6); for each trick, a one-hot of who led it (relative; none if not
    started). In the 808, round_index is clipped to the 13 slots (a longer format
    is told by format_info) and a round without trump has the "no trump" slot of trump on.)"""
    n = state.hands.shape[0]
    h = hand_size(state)
    hf = h.astype(jnp.float32)
    rel_order = (player + jnp.arange(n)) % n          # relative position r -> absolute player
    pad = MAX_PLAYERS - n

    def per_rel(x):                                    # [n, ...] by absolute -> [7, ...] by relative
        x = x[rel_order]
        return jnp.concatenate([x, jnp.zeros((pad,) + x.shape[1:], x.dtype)])

    def one_hot(i, k, on=True):
        return jnp.where(on, jax.nn.one_hot(i, k, dtype=jnp.float32), 0.0)

    def rel(j):
        return (j - player) % n

    trick_on = state.trick_len > 0
    trump = trump_suit(state)
    has_trump = trump < NO_TRUMP
    bids_made = (state.bids >= 0).sum()
    played = state.played_by >= 0
    played_per_suit = (SUIT_MASKS & played[None, :]).sum(axis=1)
    my_hand = state.hands[player]

    loc = jnp.where(played, 3 + rel(state.played_by), 0)
    loc = loc.at[state.trump_card].set(jnp.where(has_trump, 2, loc[state.trump_card]))
    loc = jnp.where(my_hand, 1, loc)

    seen = played_per_suit + (SUIT_MASKS & my_hand[None, :]).sum(axis=1)
    seen = seen.at[jnp.minimum(trump, 3)].add(has_trump.astype(seen.dtype))

    winner = _winner(state.trick, jnp.maximum(state.lead_suit, 0), trump)
    bid_slot = state.bids + 1                           # -1 (not bid) -> 0, b -> b + 1
    trick_flags = jnp.zeros((52,), jnp.float32).at[jnp.maximum(state.trick, 0)].max(
        (state.trick >= 0).astype(jnp.float32))

    pieces = [
        one_hot(h - 1, 7),                                                   # hand_size
        one_hot(jnp.minimum(state.round_ptr, NUM_ROUNDS - 1), 13),           # round_index
        per_rel(state.hands.sum(axis=1).astype(jnp.float32) / hf),           # cards_remaining
        one_hot(state.phase, 2),                                             # phase
        one_hot(trump, 5),                                                   # trump
        one_hot(jnp.where(state.lead_suit < 0, 4, state.lead_suit), 5),      # lead_suit
        (jnp.arange(MAX_PLAYERS) < n).astype(jnp.float32),                   # active_players
        one_hot(rel(state.dealer), 7),                                       # dealer_relative
        jnp.where((state.phase == BIDDING) & (state.current == player) & (bids_made == n - 1),
                  1.0, 0.0)[None],                                           # is_last_bidder
        per_rel(jax.nn.one_hot(bid_slot, 9, dtype=jnp.float32)).reshape(-1),  # bids
        per_rel(state.tricks_won.astype(jnp.float32) / hf),                  # tricks_won
        per_rel(state.voids.astype(jnp.float32)).reshape(-1),                # void_suits
        per_rel(state.scores.astype(jnp.float32) / SCORE_CEILING),           # scores
        per_rel((jnp.maximum(state.bids, 0) - state.tricks_won).astype(jnp.float32) / hf),
        jax.nn.one_hot(loc, 10, dtype=jnp.float32).reshape(-1),              # card_info
        trick_flags,                                                         # trick_cards
        one_hot(rel(winner), 7, trick_on),                                   # winning_relative
        played_per_suit.astype(jnp.float32) / 13.0,                          # suits_played
        jax.nn.one_hot(jnp.minimum(seen, 12), 13, dtype=jnp.float32).reshape(-1),  # seen_per_suit
        one_hot(jnp.clip(n - 1 - state.trick_len, 0, 6), 7, state.phase == PLAYING),  # players_left
    ]
    if bid_history:
        pieces.append(per_rel(jax.nn.one_hot(state.prev_bids + 1, 9, dtype=jnp.float32)).reshape(-1))
    if format_info:
        ahead = jnp.minimum(state.round_ptr + jnp.arange(MAX_ROUNDS), MAX_ROUNDS - 1)
        on = state.round_ptr + jnp.arange(MAX_ROUNDS) < MAX_ROUNDS
        h_ahead = jnp.where(on, state.round_h[ahead], 0)
        nt_ahead = (on & state.no_trump[ahead] & (h_ahead > 0)).astype(jnp.float32)
        pieces.append(jnp.concatenate([jax.nn.one_hot(h_ahead, 8, dtype=jnp.float32),
                                       nt_ahead[:, None]], 1).reshape(-1))
        pieces.append(state.no_repeat_bid.astype(jnp.float32)[None])
    if extra:
        known = played | my_hand
        known = known.at[state.trump_card].set(known[state.trump_card] | has_trump)
        higher = ((SUIT_OF[None, :] == SUIT_OF[:, None]) & (RANK_OF[None, :] > RANK_OF[:, None])
                  & ~known[None, :]).sum(axis=1)                             # [52] by card
        pieces += [jnp.where(my_hand, higher / 12.0, 0.0),
                   (my_hand & (higher == 0)).astype(jnp.float32)]
        bid = state.bids >= 0
        need = jnp.where(bid, jnp.maximum(state.bids - state.tricks_won, 0), 0).sum()
        pieces.append(jnp.stack([jnp.where(bid, state.bids, 0).sum() / hf, need / hf,
                                 (h - state.tricks_done) / hf]).astype(jnp.float32))
        pieces.append(jax.nn.one_hot(state.played_trick, MAX_HAND, dtype=jnp.float32).reshape(-1))
        lead_rel = jnp.where(state.leaders >= 0, rel(state.leaders), -1)
        pieces.append(jax.nn.one_hot(lead_rel, MAX_PLAYERS, dtype=jnp.float32).reshape(-1))
    obs = jnp.concatenate(pieces)
    return jnp.where(is_terminal(state), 0.0, obs)
