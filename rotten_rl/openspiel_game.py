"""
rotten_rl/openspiel_game.py

Wrapper de OpenSpiel (pyspiel) para el motor `rotten_rl.engine.PodridaGame`.

Idea general
------------
- Un *episodio* de OpenSpiel = una PARTIDA COMPLETA (la escalera 1..h..1).
  El motor `PodridaGame` sabe jugar UNA ronda; acá le agregamos la
  orquestación de partida (escalera, rotación de dealer, acumulación de
  puntaje, fin de partida) dentro del `State`.
- El reparto se modela con NODOS DE AZAR EXPLÍCITOS (EXPLICIT_STOCHASTIC):
  se reparte UNA carta por transición de azar, igual que `oh_hell`. El RNG
  lo maneja OpenSpiel, no el motor.
- Es un juego de información imperfecta: cada jugador ve su mano + lo público.
  El tensor de info-state (808) se arma en el Observer, desde la perspectiva
  del jugador, y NUNCA filtra las manos rivales.

Estado de este archivo
----------------------
Es un ESQUELETO FUNCIONAL y COMPLETO: carga, pasa `random_sim_test`, genera
playthroughs y produce el tensor de 808. Todos los bloques de observación de
la spec V1 están implementados. Los lugares pensados para que ajustes a gusto
están marcados con `# AJUSTE:`.

Uso
---
    import pyspiel
    import rotten_rl.openspiel_game                # registra el juego
    game = pyspiel.load_game("podrida", {"players": 4})
    state = game.new_initial_state()
    # ... loop estándar de OpenSpiel (ver __main__ abajo)
"""

from __future__ import annotations

from typing import List, Optional

import numpy as np
import pyspiel

from .engine import (
    RANKS,
    SUITS,
    BID_OFFSET,
    CARD_ACTIONS,
    MAX_HAND_SIZE,
    Card,
    PodridaGame,
    build_round_ladder,
)


# ----------------------------------------------------------------------
# Metadatos del juego
# ----------------------------------------------------------------------

_MAX_PLAYERS = 7
_NUM_DISTINCT_ACTIONS = CARD_ACTIONS + MAX_HAND_SIZE + 1   # 52 cartas + cantos 0..7 = 60
_ROUND_SCORE_NORM = 24.0                                   # 10 + 2*7, tu normalizador de reward

_GAME_TYPE = pyspiel.GameType(
    short_name="podrida",
    long_name="La Podrida (Oh Hell, variante con obligacion de fallar)",
    dynamics=pyspiel.GameType.Dynamics.SEQUENTIAL,
    chance_mode=pyspiel.GameType.ChanceMode.EXPLICIT_STOCHASTIC,
    information=pyspiel.GameType.Information.IMPERFECT_INFORMATION,
    # Es general-sum de verdad (con reward "raw"). El surrogate "relative" lo
    # vuelve suma-cero, pero dejamos GENERAL_SUM porque es el superconjunto
    # seguro y PSRO en OpenSpiel lo maneja con meta-solvers (alpha-rank/prd).
    utility=pyspiel.GameType.Utility.GENERAL_SUM,
    # Damos reward por ronda (no solo al final): modelo REWARDS.
    reward_model=pyspiel.GameType.RewardModel.REWARDS,
    max_num_players=_MAX_PLAYERS,
    min_num_players=2,
    provides_information_state_string=True,
    provides_information_state_tensor=True,
    provides_observation_string=True,
    provides_observation_tensor=True,
    parameter_specification={
        "players": 4,
        "must_trump_when_void": True,
        "reward_scheme": "raw",     # "raw" -> score/24 ; "relative" -> (score - mean_opp)/24
        "max_hand": MAX_HAND_SIZE,
        "infer_trump_void": False,  # marcar sin triunfo a quien no siguio y tampoco fallo
        # Formato de partida (docs/rule_variants/): la escalera, con * en las rondas sin triunfo
        # ("1,2,3,4,5,6,7,7*,6,5,4,3,2,1"); vacio = la escalera de build_round_ladder, con triunfo.
        "format": "",
        "no_repeat_bid": False,     # nadie canta lo mismo 3 rondas seguidas
    },
)


# ----------------------------------------------------------------------
# Layout del tensor de info-state (spec V1 = 808)
# ----------------------------------------------------------------------
# (nombre, tamanio). El orden define la posicion en el tensor plano.
_INFO_PIECES = [
    ("hand_size", _MAX_PLAYERS),                 # one-hot de h (1..7)
    ("round_index", 13),                         # one-hot de la posicion en la escalera
    ("cards_remaining", _MAX_PLAYERS),           # cartas en mano de c/jugador, /h
    ("phase", 2),                                # one-hot bidding/playing
    ("trump", 5),                                # 4 palos + sin-triunfo
    ("lead_suit", 5),                            # 4 palos + nadie-jugo-aun
    ("active_players", _MAX_PLAYERS),            # mascara de posiciones reales
    ("dealer_relative", _MAX_PLAYERS),           # one-hot posicion relativa del dealer
    ("is_last_bidder", 1),                       # binario
    ("bids", _MAX_PLAYERS * 9),                  # por jugador: one-hot NOT_BID,0..7
    ("tricks_won", _MAX_PLAYERS),                # bazas ganadas /h
    ("void_suits", _MAX_PLAYERS * 4),            # por jugador y palo: 1 si sabemos que es void
    ("scores", _MAX_PLAYERS),                    # score acumulado /max teorico
    ("bid_minus_tricks", _MAX_PLAYERS),          # (bid - tricks)/h con signo
    ("card_info", 52 * 10),                      # por carta: one-hot de ubicacion
    ("trick_cards", 52),                         # flag: la carta esta en la baza en curso
    ("winning_relative", _MAX_PLAYERS),          # one-hot: quien va ganando la baza
    ("suits_played", 4),                         # cartas jugadas por palo /13
    ("seen_per_suit", 4 * 13),                   # one-hot: cuantas vistas por palo (0..12)
    ("players_left", _MAX_PLAYERS),              # one-hot: cuantos faltan tras este agente
]
_INFO_SIZE = sum(size for _, size in _INFO_PIECES)   # == 808
# Extended observation of the networks trained with the variants (the JAX one,
# rotten_rl/jax_engine/game.py observation(..., bid_history=True, format_info=True)): after the 808,
# each relative seat's bids of the previous two rounds (one-hot none,0..7), then the format (for the
# current round and the next ones, up to 16: one-hot hand size 0..7 + 1 if without trump) and the
# no-repeat flag.
FORMAT_MAX_ROUNDS = 16
_HISTORY_SIZE = _MAX_PLAYERS * 2 * 9
_FORMAT_SIZE = FORMAT_MAX_ROUNDS * 9 + 1
EXT_INFO_SIZE = _INFO_SIZE + _HISTORY_SIZE + _FORMAT_SIZE
# Then the extra features (--obs_extra; rotten_rl/jax_engine/game.py EXTRA_SIZE, docs/observation/):
# per card of my hand, higher cards of its suit unseen / 12 and "highest left" (52 + 52); bids made
# / h, tricks still needed / h, tricks left / h; trick of each card played this round (52 x 7);
# relative leader of each trick (7 x 7).
_EXTRA_SIZE = 52 + 52 + 3 + 52 * 7 + 7 * _MAX_PLAYERS
FULL_INFO_SIZE = EXT_INFO_SIZE + _EXTRA_SIZE
assert _INFO_SIZE == 808, f"El layout suma {_INFO_SIZE}, deberia ser 808"


# Donde empieza cada pieza en el tensor plano.
_OFF = {}
_idx = 0
for _name, _size in _INFO_PIECES:
    _OFF[_name] = _idx
    _idx += _size
del _idx, _name, _size

_SUIT_ID = {s: i for i, s in enumerate(SUITS)}
_SUIT_BASE = {s: i * len(RANKS) for i, s in enumerate(SUITS)}
_RANK_ID = {r: i for i, r in enumerate(RANKS)}
# _REL[n][pl][j]: posicion de j relativa a pl (0 = uno mismo) en una mesa de n.
_REL = [None] + [[tuple((j - pl) % n for j in range(n)) for pl in range(n)]
                 for n in range(1, _MAX_PLAYERS + 1)]
_CARD_INFO_BASE = [_OFF["card_info"] + cid * 10 for cid in range(52)]


def _card_id(card: Card) -> int:
    return _SUIT_BASE[card.suit] + _RANK_ID[card.rank]


# ----------------------------------------------------------------------
# Game
# ----------------------------------------------------------------------

class PodridaGame_OS(pyspiel.Game):
    """Version pyspiel de La Podrida. El GameInfo se arma por instancia
    porque depende de num_players (la escalera y las cotas de utilidad)."""

    def __init__(self, params=None):
        params = params or {}
        self._num_players = int(params.get("players", 4))
        self._must_trump = bool(params.get("must_trump_when_void", True))
        self._reward_scheme = str(params.get("reward_scheme", "raw"))
        self._max_hand = int(params.get("max_hand", MAX_HAND_SIZE))
        self._infer_trump_void = bool(params.get("infer_trump_void", False))
        self._no_repeat_bid = bool(params.get("no_repeat_bid", False))
        fmt = str(params.get("format", "")).strip()
        self._format = fmt
        if fmt:
            rounds = [x.strip() for x in fmt.split(",") if x.strip()]
            self._ladder = [int(x.rstrip("*")) for x in rounds]
            self._no_trump = [x.endswith("*") for x in rounds]
            if len(self._ladder) > FORMAT_MAX_ROUNDS or not all(
                    1 <= h <= self._max_hand and self._num_players * h + 1 <= 52 for h in self._ladder):
                raise ValueError(f"formato invalido: {fmt}")
        else:
            self._ladder = build_round_ladder(self._num_players, self._max_hand)
            self._no_trump = [False] * len(self._ladder)

        # Cotas de utilidad (return de toda la partida) para reward "raw":
        #   por ronda, reward in [0, (10+2h)/24]; el minimo realista es 0.
        max_util = sum((10 + 2 * h) / _ROUND_SCORE_NORM for h in self._ladder)
        # Longitud maxima = nodos de DECISION (no de azar): n cantos + n*h jugadas por ronda.
        max_len = sum(self._num_players + self._num_players * h for h in self._ladder)

        game_info = pyspiel.GameInfo(
            num_distinct_actions=_NUM_DISTINCT_ACTIONS,
            max_chance_outcomes=52,
            num_players=self._num_players,
            min_utility=0.0,
            max_utility=float(max_util),
            utility_sum=None,          # general-sum
            max_game_length=int(max_len),
        )
        super().__init__(_GAME_TYPE, game_info, params)

    def new_initial_state(self):
        return PodridaState_OS(self)

    def make_py_observer(self, iig_obs_type=None, params=None):
        return PodridaObserver_OS(
            iig_obs_type or pyspiel.IIGObservationType(perfect_recall=True),
            params,
        )

    # accesores usados por State/Observer
    @property
    def ladder(self) -> List[int]:
        return self._ladder

    @property
    def n_players(self) -> int:
        return self._num_players


# ----------------------------------------------------------------------
# State
# ----------------------------------------------------------------------

class PodridaState_OS(pyspiel.State):
    """Estado de una PARTIDA completa. Internamente delega las reglas de la
    ronda al motor `PodridaGame` y agrega: reparto por azar, escalera y reward."""

    def __init__(self, game: PodridaGame_OS):
        super().__init__(game)
        self._n = game.n_players
        self._ladder = game.ladder
        self._reward_scheme = game._reward_scheme
        self._max_hand = game._max_hand
        self._infer_trump_void = game._infer_trump_void

        # Motor de una ronda. El seed no se usa para repartir (lo hace el azar
        # de OpenSpiel); queda por compatibilidad del constructor.
        self._engine = PodridaGame(
            num_players=self._n,
            seed=0,
            must_trump_when_void=game._must_trump,
            max_cards_per_player=self._max_hand,
        )
        self._engine.dealer_index = 0

        self._round_ptr = 0
        self._macro = "dealing"            # "dealing" | "engine" | "terminal"
        self._returns = [0.0] * self._n
        self._last_rewards = [0.0] * self._n
        # bid/bazas del jugador en la ULTIMA ronda cerrada (para metricas de canto)
        self._last_closed_bid = [0] * self._n
        self._last_closed_tricks = [0] * self._n

        # cota teorica de puntaje de toda la partida (para normalizar 'scores'); con un formato,
        # la de la escalera clasica (228), como el motor JAX
        self._score_ceiling = (228.0 if game._format else
                               float(sum(10 + 2 * h for h in self._ladder)) or 1.0)
        self._no_trump = game._no_trump
        self._no_repeat_bid = game._no_repeat_bid
        self._prev_bids = [[-1, -1] for _ in range(self._n)]   # canto de la ronda anterior y de la otra

        # Historial de la ronda que usa el observer, al dia jugada a jugada (asi
        # no recorre todas las bazas en cada decision): quien jugo cada carta,
        # (jugador, palo) que no siguio, quienes se deduce que no tienen triunfo y
        # cuantas se jugaron por palo.
        self._played_by = {}
        self._voids = set()
        self._trump_voids = set()
        self._played_per_suit = [0] * 4
        self._trick_winner = None           # (jugador, carta) que va ganando la baza en curso
        self._played_trick = {}             # card_id -> trick (0..h-1) in which it was played
        self._leaders = []                  # who led each trick of this round

        self._begin_dealing(self._ladder[self._round_ptr])

    # ---------------- reparto por azar ----------------

    def _begin_dealing(self, hand_size: int) -> None:
        self._macro = "dealing"
        self._deal_h = hand_size
        self._undealt = list(range(52))
        # Slots a llenar: h cartas por jugador (0..n-1) y al final el triunfo (-1).
        slots: List[int] = []
        for p in range(self._n):
            slots.extend([p] * hand_size)
        if not self._no_trump[self._round_ptr]:
            slots.append(-1)                # -1 marca la carta de triunfo (no hay sin triunfo)
        self._deal_slots = slots
        self._deal_i = 0
        self._dealt_hands: List[List[Card]] = [[] for _ in range(self._n)]
        self._pending_trump: Optional[Card] = None

    def _finish_dealing(self) -> None:
        """Instala el reparto explicito en el motor (equivale a start_round pero
        sin barajar: las cartas ya las eligio el azar de OpenSpiel)."""
        eng = self._engine
        h = self._deal_h
        for p in eng.players:
            p.reset_for_round()
        eng.cards_per_player = h
        eng.played_cards = []
        eng.current_trick = []
        eng.completed_tricks = []
        eng.trick_number = 0
        eng.discard_pile = []
        eng.deck = []
        for p in range(self._n):
            hand = list(self._dealt_hands[p])
            hand.sort(key=lambda c: (SUITS.index(c.suit), RANKS.index(c.rank)))
            eng.players[p].hand = hand
        eng.trump_card = self._pending_trump
        eng.trump_suit = None if self._pending_trump is None else self._pending_trump.suit
        if self._pending_trump is not None:
            eng.discard_pile.append(self._pending_trump)
        eng.banned_bids = ({j: b0 for j, (b0, b1) in enumerate(self._prev_bids) if b0 >= 0 and b0 == b1}
                           if self._no_repeat_bid else {})
        eng.first_player_index = (eng.dealer_index + 1) % self._n
        eng.current_player_index = eng.first_player_index
        eng.phase = "bidding"
        self._macro = "engine"
        self._played_by = {}
        self._voids = set()
        self._trump_voids = set()
        self._played_per_suit = [0] * 4
        self._trick_winner = None
        self._played_trick = {}
        self._leaders = []

    # ---------------- API pyspiel ----------------

    def current_player(self):
        if self._macro == "terminal":
            return pyspiel.PlayerId.TERMINAL
        if self._macro == "dealing":
            return pyspiel.PlayerId.CHANCE
        return self._engine.current_player_index

    def _legal_actions(self, player):
        # Solo se invoca en nodos de jugador.
        return sorted(self._engine.legal_action_ids(player))

    def chance_outcomes(self):
        assert self.is_chance_node()
        k = len(self._undealt)
        p = 1.0 / k
        return [(c, p) for c in sorted(self._undealt)]

    def _apply_action(self, action):
        if self._macro == "dealing":
            self._apply_deal(action)
            return
        self._apply_move(action)

    def _apply_deal(self, card_id: int) -> None:
        self._undealt.remove(card_id)
        slot = self._deal_slots[self._deal_i]
        card = Card(RANKS[card_id % len(RANKS)], SUITS[card_id // len(RANKS)])
        if slot == -1:
            self._pending_trump = card
        else:
            self._dealt_hands[slot].append(card)
        self._deal_i += 1
        if self._deal_i == len(self._deal_slots):
            self._finish_dealing()

    def _apply_move(self, action: int) -> None:
        eng = self._engine
        idx = eng.current_player_index
        playing = eng.phase == "playing"
        trick = eng.current_trick
        lead = trick[0][1].suit if trick else None
        eng.apply_action(action, idx)
        if playing:                         # la accion es el id de la carta
            self._played_by[action] = idx
            if lead is None:
                self._leaders.append(idx)
            self._played_trick[action] = len(self._leaders) - 1
            suit = action // len(RANKS)
            self._played_per_suit[suit] += 1
            if lead is not None and SUITS[suit] != lead:
                self._voids.add((idx, _SUIT_ID[lead]))
                # Fallar es obligatorio: si tampoco jugo triunfo, no tiene.
                if (eng.must_trump_when_void and eng.trump_suit is not None
                        and SUITS[suit] != eng.trump_suit):
                    self._trump_voids.add((idx, _SUIT_ID[eng.trump_suit]))
            self._update_trick_winner(idx, action, lead)

        if eng.phase == "done":
            self._last_closed_bid = [p.bid or 0 for p in eng.players]
            self._prev_bids = [[p.bid if p.bid is not None else -1, pb[0]]
                               for p, pb in zip(eng.players, self._prev_bids)]
            self._last_closed_tricks = [p.tricks_won for p in eng.players]
            self._score_round_reward()
            # el motor ya rota el dealer al cerrar la ronda (dentro de play_card)
            self._round_ptr += 1
            if self._round_ptr >= len(self._ladder):
                self._macro = "terminal"
            else:
                self._begin_dealing(self._ladder[self._round_ptr])
        else:
            self._last_rewards = [0.0] * self._n

    def _update_trick_winner(self, player: int, card_id: int, lead) -> None:
        """Quien va ganando la baza en curso, lo mismo que eng.resolve_trick:
        gana el triunfo mas alto o, si no hay, la mas alta del palo de salida."""
        if lead is None or not self._engine.current_trick:   # abre baza, o la cerro
            self._trick_winner = (player, card_id) if lead is None else None
            return
        best = self._trick_winner[1]
        suit, best_suit = card_id // len(RANKS), best // len(RANKS)
        trump = self._engine.trump_suit
        # Dentro de un palo, el id crece con el valor (RANKS va de menor a mayor).
        if suit == best_suit:
            beats = card_id > best
        else:
            beats = trump is not None and SUITS[suit] == trump
        if beats:
            self._trick_winner = (player, card_id)

    def _score_round_reward(self) -> None:
        eng = self._engine
        raw = [p.last_round_score for p in eng.players]
        if self._reward_scheme == "relative":
            # surrogate suma-cero: cada uno contra la media del resto
            n = self._n
            total = sum(raw)
            rewards = [
                (raw[i] - (total - raw[i]) / (n - 1)) / _ROUND_SCORE_NORM
                if n > 1 else raw[i] / _ROUND_SCORE_NORM
                for i in range(n)
            ]
        else:  # "raw"
            rewards = [s / _ROUND_SCORE_NORM for s in raw]
        self._last_rewards = rewards
        for i in range(self._n):
            self._returns[i] += rewards[i]

    def _action_to_string(self, player, action):
        if player == pyspiel.PlayerId.CHANCE:
            c = Card(RANKS[action % len(RANKS)], SUITS[action // len(RANKS)])
            return f"Deal:{c.rank}{c.suit[0]}"
        if action >= BID_OFFSET:
            return f"Bid:{action - BID_OFFSET}"
        c = Card(RANKS[action % len(RANKS)], SUITS[action // len(RANKS)])
        return f"Play:{c.rank}{c.suit[0]}"

    def is_terminal(self):
        return self._macro == "terminal"

    def rewards(self):
        return list(self._last_rewards)

    def returns(self):
        return list(self._returns)

    def __str__(self):
        eng = self._engine
        if self._macro == "dealing":
            return (f"[Ronda {self._round_ptr + 1}/{len(self._ladder)} "
                    f"repartiendo {self._deal_i}/{len(self._deal_slots)}]")
        if self._macro == "terminal":
            return f"[FIN] returns={['%.2f' % r for r in self._returns]}"
        bids = [p.bid for p in eng.players]
        tricks = [p.tricks_won for p in eng.players]
        return (f"[R{self._round_ptr + 1} {eng.phase}] triunfo={eng.trump_suit} "
                f"turno=P{eng.current_player_index} bids={bids} bazas={tricks} "
                f"baza={[(i, f'{c.rank}{c.suit[0]}') for i, c in eng.current_trick]}")


# ----------------------------------------------------------------------
# Observer (produce el tensor de info-state de 808)
# ----------------------------------------------------------------------

class PodridaObserver_OS:
    """Arma el tensor de 808 desde la perspectiva de un jugador.
    Usa el mismo tensor para info-state y observation (para NFSP alcanza el
    info-state; separar la observation Markoviana queda como refinamiento)."""

    def __init__(self, iig_obs_type, params):
        if params:
            raise ValueError(f"Parametros de observacion no soportados: {params}")
        self.tensor = np.zeros(_INFO_SIZE, np.float32)
        self.dict = {}
        idx = 0
        for name, size in _INFO_PIECES:
            self.dict[name] = self.tensor[idx:idx + size]
            idx += size

    def set_from(self, state: PodridaState_OS, player: int, infer_trump_void=None):
        """Arma el tensor. Junta en listas las posiciones que valen 1 (`ones`) y
        las que llevan una fraccion (`idx`, `val`) y las escribe en el tensor en
        dos operaciones de numpy: escribir elemento por elemento era la mayor
        parte del costo. `infer_trump_void` pisa lo que diga el juego (un torneo
        junta redes entrenadas con y sin esa deduccion)."""
        t = self.tensor
        t.fill(0.0)
        # El info-state solo esta bien definido en fase de juego del motor.
        if state._macro != "engine":
            return

        eng = state._engine
        n = state._n
        h = eng.cards_per_player or 1
        rel = _REL[n][player]
        players = eng.players
        trick = eng.current_trick
        ones = []
        idx = []
        val = []

        # 1) hand_size (one-hot de h)
        if 1 <= h <= _MAX_PLAYERS:
            ones.append(_OFF["hand_size"] + h - 1)

        # 2) round_index (one-hot en la escalera)
        if 0 <= state._round_ptr:            # con mas de 13 rondas, el ultimo lugar (lo dice el formato)
            ones.append(_OFF["round_index"] + min(state._round_ptr, 12))

        # 4) phase, 5) trump (4 palos + sin triunfo), 6) lead_suit (palo de
        # salida de la baza en curso), 8) dealer_relative
        ones.append(_OFF["phase"] + (0 if eng.phase == "bidding" else 1))
        ones.append(_OFF["trump"] + (4 if eng.trump_suit is None else _SUIT_ID[eng.trump_suit]))
        ones.append(_OFF["lead_suit"] + (_SUIT_ID[trick[0][1].suit] if trick else 4))
        ones.append(_OFF["dealer_relative"] + rel[eng.dealer_index])

        # 7) active_players (mascara: posiciones relativas reales)
        ones.extend(range(_OFF["active_players"], _OFF["active_players"] + n))

        # 9) is_last_bidder (el agente es el ultimo en cantar esta ronda)
        if eng.phase == "bidding":
            bids_made = sum(p.bid is not None for p in players)
            if eng.current_player_index == player and bids_made == n - 1:
                ones.append(_OFF["is_last_bidder"])

        # Por jugador relativo: 3) cards_remaining (/h), 10) bids (one-hot
        # NOT_BID(0), 0..7 -> idx 1..8), 11) tricks_won (/h), 13) scores (/ techo
        # teorico de la partida), 14) bid_minus_tricks ((bid - tricks)/h con signo)
        ceiling = state._score_ceiling
        for j in range(n):
            r = rel[j]
            pj = players[j]
            b = pj.bid
            slot = 0 if b is None else (b + 1)
            if 0 <= slot < 9:
                ones.append(_OFF["bids"] + r * 9 + slot)
            idx += (_OFF["cards_remaining"] + r, _OFF["tricks_won"] + r,
                    _OFF["scores"] + r, _OFF["bid_minus_tricks"] + r)
            val += (len(pj.hand) / h, pj.tricks_won / h, pj.score / ceiling,
                    ((b or 0) - pj.tricks_won) / h)

        # 12) void_suits (si en una baza se salio con palo L y j no lo siguio, j
        #     es void en L). El historial de la ronda lo lleva el estado.
        if infer_trump_void is None:
            infer_trump_void = state._infer_trump_void
        voids = state._voids | state._trump_voids if infer_trump_void else state._voids
        ones += [_OFF["void_suits"] + rel[j] * 4 + s for j, s in voids]
        played_by = state._played_by    # card_id -> jugador que la jugo

        # 15) card_info (52 x 10): no vista / en mi mano / es triunfo / la jugo
        #     Pj(rel 0..6), en ese orden de prioridad inverso al de escritura
        loc = [0] * 52                       # 0: no la vi (incluye manos rivales)
        for cid, j in played_by.items():
            loc[cid] = 3 + rel[j]
        trump_card = eng.trump_card
        trump_id = -1 if trump_card is None else _card_id(trump_card)
        if trump_id >= 0:
            loc[trump_id] = 2
        my_hand_ids = [_SUIT_BASE[c.suit] + _RANK_ID[c.rank] for c in players[player].hand]
        for cid in my_hand_ids:
            loc[cid] = 1
        ones += map(int.__add__, _CARD_INFO_BASE, loc)

        # 16) trick_cards (flag: carta pertenece a la baza en curso) y
        # 17) winning_relative (quien va ganando la baza en curso)
        if trick:
            ones += [_OFF["trick_cards"] + _SUIT_BASE[c.suit] + _RANK_ID[c.rank] for _, c in trick]
            ones.append(_OFF["winning_relative"] + rel[state._trick_winner[0]])

        # 18) suits_played (jugadas por palo / 13) y 19) seen_per_suit
        played_per_suit = list(state._played_per_suit)
        idx += range(_OFF["suits_played"], _OFF["suits_played"] + 4)
        val += [k / 13.0 for k in played_per_suit]

        # seen = jugadas + en mi mano + triunfo (cartas cuya identidad conozco)
        seen_per_suit = played_per_suit
        for cid in my_hand_ids:
            seen_per_suit[cid // len(RANKS)] += 1
        if trump_id >= 0:
            seen_per_suit[trump_id // len(RANKS)] += 1
        for s in range(4):
            ones.append(_OFF["seen_per_suit"] + s * 13 + min(seen_per_suit[s], 12))

        # 20) players_left (cuantos faltan jugar en la baza despues de este agente)
        if eng.phase == "playing":
            left = n - 1 - len(trick)      # los que faltan tras el que mueve ahora
            ones.append(_OFF["players_left"] + max(0, min(left, _MAX_PLAYERS - 1)))

        t[ones] = 1.0
        t[idx] = val

    def string_from(self, state: PodridaState_OS, player: int) -> str:
        eng = state._engine
        if state._macro != "engine":
            return f"macro={state._macro} r={state._round_ptr}"
        hand = ",".join(f"{c.rank}{c.suit[0]}" for c in eng.players[player].hand)
        bids = [p.bid for p in eng.players]
        tricks = [p.tricks_won for p in eng.players]
        trick = [(i, f"{c.rank}{c.suit[0]}") for i, c in eng.current_trick]
        return (f"p{player}|r{state._round_ptr}|{eng.phase}|T{eng.trump_suit}|"
                f"hand[{hand}]|bids{bids}|won{tricks}|trick{trick}")


# ----------------------------------------------------------------------
# Acceso rapido al info-state
# ----------------------------------------------------------------------

_FAST_OBSERVER: Optional[PodridaObserver_OS] = None


def ext_info_state_tensor(state: PodridaState_OS, player: int, infer_trump_void=None) -> np.ndarray:
    """The extended observation (EXT_INFO_SIZE): the 808, the bid history and the format (see
    EXT_INFO_SIZE). Zeros outside the engine phase, like the 808."""
    t = np.zeros(EXT_INFO_SIZE, np.float32)
    if state._macro != "engine":
        return t
    t[:_INFO_SIZE] = info_state_tensor(state, player, infer_trump_void)
    n = state._n
    rel = _REL[n][player]
    for j in range(n):
        for k in range(2):
            t[_INFO_SIZE + (rel[j] * 2 + k) * 9 + state._prev_bids[j][k] + 1] = 1.0
    base = _INFO_SIZE + _HISTORY_SIZE
    ladder, nt = state._ladder, state._no_trump
    for k in range(FORMAT_MAX_ROUNDS):
        r = state._round_ptr + k
        h = ladder[r] if r < len(ladder) else 0
        t[base + k * 9 + h] = 1.0
        if h > 0 and nt[r]:
            t[base + k * 9 + 8] = 1.0
    t[base + FORMAT_MAX_ROUNDS * 9] = float(state._no_repeat_bid)
    return t


def full_info_state_tensor(state: PodridaState_OS, player: int, infer_trump_void=None) -> np.ndarray:
    """The extended observation plus the extra features (FULL_INFO_SIZE; see _EXTRA_SIZE)."""
    t = np.zeros(FULL_INFO_SIZE, np.float32)
    if state._macro != "engine":
        return t
    t[:EXT_INFO_SIZE] = ext_info_state_tensor(state, player, infer_trump_void)
    eng = state._engine
    players, n = eng.players, state._n
    rel = _REL[n][player]
    h = eng.cards_per_player
    base = EXT_INFO_SIZE
    mine = {_card_id(c) for c in players[player].hand}
    known = set(state._played_by) | mine
    if eng.trump_card is not None:
        known.add(_card_id(eng.trump_card))
    for cid in mine:
        suit0 = cid - cid % 13
        higher = sum(1 for x in range(cid + 1, suit0 + 13) if x not in known)
        t[base + cid] = higher / 12.0
        t[base + 52 + cid] = float(higher == 0)
    base += 104
    bids = [(p.bid, p.tricks_won) for p in players if p.bid is not None]
    t[base] = sum(b for b, _ in bids) / h
    t[base + 1] = sum(max(b - w, 0) for b, w in bids) / h
    t[base + 2] = (h - sum(p.tricks_won for p in players)) / h
    base += 3
    for cid, k in state._played_trick.items():
        t[base + cid * 7 + k] = 1.0
    base += 52 * 7
    for k, j in enumerate(state._leaders):
        t[base + k * _MAX_PLAYERS + rel[j]] = 1.0
    return t


def agent_tensor(state: PodridaState_OS, player: int, size: int, infer_trump_void=None) -> np.ndarray:
    """What a network with `size` inputs sees: the 808, or the first `size` values of the extended
    observation (934: + bid history, for --no_repeat_bid; 1079: + format, for --formats; 1599: + the
    extra features, for --obs_extra)."""
    if size == _INFO_SIZE:
        return info_state_tensor(state, player, infer_trump_void)
    if size > EXT_INFO_SIZE:
        return full_info_state_tensor(state, player, infer_trump_void)[:size]
    return ext_info_state_tensor(state, player, infer_trump_void)[:size]


def info_state_tensor(state: PodridaState_OS, player: int, infer_trump_void=None) -> np.ndarray:
    """Igual que `state.information_state_tensor(player)`, pero llamando directo
    al observer. Pedirlo por pyspiel cuesta mucho mas: copia el estado y arma
    el tensor dos veces por pedido. Devuelve una copia (float32, 808), asi que
    se puede guardar sin que la pise el siguiente pedido."""
    global _FAST_OBSERVER
    if _FAST_OBSERVER is None:
        _FAST_OBSERVER = PodridaObserver_OS(None, None)
    _FAST_OBSERVER.set_from(state, player, infer_trump_void)
    return _FAST_OBSERVER.tensor.copy()


HIDDEN_HANDS_SIZE = (_MAX_PLAYERS - 1) * 52


def hidden_hands_tensor(state: PodridaState_OS, player: int) -> np.ndarray:
    """Las manos de los demas, vistas desde `player`: por posicion relativa
    1..6, un flag por carta (52). Es informacion oculta: solo la usa el critico
    centralizado de PPO durante el entrenamiento, nunca la politica."""
    t = np.zeros(HIDDEN_HANDS_SIZE, dtype=np.float32)
    if state._macro != "engine":
        return t
    players, n = state._engine.players, state._n
    for r in range(1, n):
        base = (r - 1) * 52
        for c in players[(player + r) % n].hand:
            t[base + _card_id(c)] = 1.0
    return t


# ----------------------------------------------------------------------
# Registro
# ----------------------------------------------------------------------

pyspiel.register_game(_GAME_TYPE, PodridaGame_OS)


# ----------------------------------------------------------------------
# Smoke test manual
# ----------------------------------------------------------------------

if __name__ == "__main__":
    import numpy as np

    game = pyspiel.load_game("podrida", {"players": 4})
    print("num_players:", game.num_players())
    print("num_distinct_actions:", game.num_distinct_actions())
    print("max_chance_outcomes:", game.max_chance_outcomes())
    print("info_state_tensor_size:", game.information_state_tensor_size())
    print("max_game_length:", game.max_game_length())

    rng = np.random.RandomState(0)
    state = game.new_initial_state()
    while not state.is_terminal():
        if state.is_chance_node():
            outcomes, probs = zip(*state.chance_outcomes())
            state.apply_action(rng.choice(outcomes, p=probs))
        else:
            pl = state.current_player()
            _ = state.information_state_tensor(pl)   # fuerza el armado del tensor
            state.apply_action(rng.choice(state.legal_actions()))
    print("returns:", ["%.3f" % r for r in state.returns()])
