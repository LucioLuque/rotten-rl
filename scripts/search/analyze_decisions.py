"""
scripts/search/analyze_decisions.py  —  How good are the agent's decisions, measured with PIMC?

Plays `--matches` whole matches on the device (JAX, all at once) and, at every decision, asks PIMC
(rotten_rl/search/pimc.py) for the value of each legal action. Two modes:

  analyze  The agent plays itself (greedy, every seat). At each decision: the gap between PIMC's
           best action and the agent's action (in round points, PIMC's own estimate; the best
           action is picked with one set of samples and the gap measured with another, so the
           noise does not inflate it, and it can come out negative) and whether they agree. Report by phase (bid / play) and hand size. A large gap means PIMC thinks
           the agent left points on the table there (PIMC is noisy and has its own blind spots:
           read it as a lead, not a verdict).
  play     PIMC in one seat and the agent in the others, against the agent in that seat with the
           same deals and the same rivals (duplicate): does PIMC score more than the network? Every
           seat in turn. Answers whether PIMC is a stronger rival.

Example (lab, GPU):
    python scripts/search/analyze_decisions.py --run ~/scratch/runs/s20_<...>_s0_<ts> --players 2 \\
        --mode analyze --matches 256 --samples 32 --out ~/scratch/pimc_s20.md
"""

import argparse
import os
import sys
import time

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", ".."))

import jax  # noqa: E402
import jax.numpy as jnp  # noqa: E402
import numpy as np  # noqa: E402
import torch  # noqa: E402

from rotten_rl.jax_engine import game as jg  # noqa: E402
from rotten_rl.jax_engine.ppo import from_torch_state_dict, match_length  # noqa: E402
from rotten_rl.search import particles as pf  # noqa: E402
from rotten_rl.search import pimc  # noqa: E402
from rotten_rl.search.policy import greedy_action, logits, styled  # noqa: E402
from rotten_rl.search.rollout import action_outcome  # noqa: E402
from rotten_rl.tournament_report import policy_file  # noqa: E402

CHUNK_STATES = 2 ** 19                # rollout states per chunk of matches in play mode (memory)
POINTS = jg.ROUND_SCORE_NORM          # relative round reward * 24 = points over the rivals' mean


STYLE_GRID = (-6.0, -3.0, 0.0, 2.0, 4.0)     # the styles infer_style weighs (policy.Styled tilts)


def greedy(params, state):
    return greedy_action(params, state)


def new_match(key, n, formats):
    return jg.format_game(key, n) if formats else jg.random_game(key, n)


def analyze(params, n, matches, samples, key, formats=False):
    """Self-play of the agent; PIMC values at every decision. Returns numpy arrays [T, B]."""
    T = match_length(n, formats)

    def one_step(state, k):
        live = ~jg.is_terminal(state)
        a = greedy(params, state)
        # Two independent sets of samples: one picks PIMC's best action, the other measures the
        # gap. With a single set, the max over noisy estimates inflates the gap (winner's curse).
        k_pick, k_measure = jax.random.split(k)
        actions, pick, valid, ok = pimc.action_values(params, state, k_pick, samples)
        _, values, _, _ = pimc.action_values(params, state, k_measure, samples)
        slot = jnp.argmax((actions == a) & valid)
        best = jnp.argmax(pick)
        gap = (values[best] - values[slot]) * POINTS
        rec = dict(live=live, gap=gap, agree=actions[best] == a,
                   bidding=state.phase == jg.BIDDING, h=jg.hand_size(state), nlegal=valid.sum(),
                   sampled_ok=ok)
        state, _ = jg.step(state, a)
        return state, rec

    def match(k):
        k_deal, k_run = jax.random.split(k)
        s = new_match(k_deal, n, formats)
        _, rec = jax.lax.scan(one_step, s, jax.random.split(k_run, T))
        return rec

    rec = jax.jit(jax.vmap(match))(jax.random.split(key, matches))
    return {k: np.asarray(v) for k, v in rec.items()}


def play(params, n, matches, samples, key, phase="all", infer="none", z=None, margin=0.0,
         temperature=1.0, formats=False, sampler="rejection", num_particles=0,
         sample_rollouts=False, rival_tilt=0.0, oracle=False, infer_style=False,
         rival_tilts=None):
    """PIMC in seat `seat`, the agent elsewhere, against the agent everywhere, on the same deals.
    Returns (float[n, B]: (PIMC's match points over the rivals' mean) - (the agent's, same seat),
    float[n, B]: share of PIMC's decisions that differ from the network's, and float[2, n, B]: the
    seat's win (1 / number tied at the top) with PIMC and with the network alone).
    phase: "all" (PIMC bids and plays), "play" (the network bids, PIMC plays the cards) or "bid".
    infer: how the sampled deals are weighted (pimc.sample_values). z: None = plain PIMC (its best
    action); a number = pimc.decide (the network's action unless PIMC's gain passes z SEs + margin).
    num_particles > 0: the seat follows each round with a particle filter (particles.py) and PIMC
    simulates its particles next to the `samples` fresh deals.
    rival_tilt: every seat but the one measured plays with its bids shifted by this (policy.Styled;
    stage H): the real rivals, for PIMC and for the network alone. oracle: PIMC knows it (its
    likelihoods and rollouts use the rivals' style); otherwise it assumes they play like the network.
    infer_style: PIMC infers each rival's style during the match (STYLE_GRID, uniform prior): when a
    round closes every hand is known (all cards were played), so each bid of the round gives the exact
    likelihood of every style, P(bid | that hand, tilt), added to that rival's log posterior; PIMC
    plays with each rival's posterior mean tilt."""
    T = match_length(n, formats)

    def world(seat):
        """The params everyone really plays with: the rivals with their style, the seat without.
        With `rival_tilts` (n - 1 values), each rival has its own: the k-th seat after the measured one
        plays with rival_tilts[k - 1]."""
        if rival_tilts is not None:
            per_rel = jnp.asarray([0.0] + list(rival_tilts), jnp.float32)
            return styled(params, per_rel[(jnp.arange(n) - seat) % n])
        return styled(params, jnp.where(jnp.arange(n) == seat, 0.0, rival_tilt))

    def model(seat):
        return world(seat) if oracle else params

    def round_points(state, new, seat):
        """float[MAX_ROUNDS]: the seat's points of the round that `state` -> `new` closed (+1 so
        that a round with 0 points is told from no round; 0 elsewhere)."""
        closed = new.round_ptr != state.round_ptr
        pts = (new.scores[seat] - state.scores[seat] + 1).astype(jnp.float32)
        return jnp.where(closed & (jnp.arange(jg.MAX_ROUNDS) == state.round_ptr), pts, 0.0)

    def win(state, seat):
        top = state.scores == state.scores.max()
        return top[seat] / top.sum()

    use_particles = num_particles > 0

    def pimc_act(params, state, k, parts):
        """(action, effective number of deals of the check, share of impossible deals; NaN for
        plain PIMC). `params`: PIMC's model of the players."""
        if z is None:
            nan = jnp.float32(jnp.nan)
            return (pimc.pimc_action(params, state, k, samples, sample_rollouts, infer=infer,
                                     temperature=temperature, sampler=sampler, particles=parts),
                    nan, nan)
        a, info = pimc.decide(params, state, k, samples, infer=infer, z=z, margin=margin,
                              sample_rollouts=sample_rollouts, temperature=temperature,
                              sampler=sampler, particles=parts)
        return a, info["ess"], info["impossible"]

    def outcome(state, a, seat, k):
        """With the real hands: `a`, then the network to the end of the round. Returns the seat's
        (round points over the rivals' mean, whether it made its bid)."""
        r, end = action_outcome(world(seat), state, a, k)
        return r[seat] * POINTS, end.scores[seat] - state.scores[seat] >= 10

    grid = jnp.asarray(STYLE_GRID, jnp.float32)
    K = grid.shape[0]

    def model_now(seat, slp):
        """PIMC's model at this decision: the network, the oracle, or the inferred styles."""
        if not infer_style:
            return model(seat)
        mean = (jax.nn.softmax(slp, axis=1) * grid[None, :]).sum(axis=1)
        return styled(params, jnp.where(jnp.arange(n) == seat, 0.0, mean))

    def bid_loglik(state, b):
        """float[K]: log P(the current player's bid b | its real hand, each style)."""
        q = state.current
        return jax.vmap(lambda t: jax.nn.log_softmax(
            logits(styled(params, jnp.full((n,), t)), state, q))[b])(grid)

    def run_pimc(k_deal, k_run, seat):
        def one_step(carry, k):
            state, parts, slp, pend = carry
            m = model_now(seat, slp)
            a = greedy(world(seat), state)
            mine = {"all": True, "play": state.phase == jg.PLAYING,
                    "bid": state.phase == jg.BIDDING}[phase]
            use = (state.current == seat) & mine & ~jg.is_terminal(state)
            pa, ess, imp = pimc_act(m, state, k, parts)
            b = jnp.where(use, pa, a)
            ch = use & (b != a)
            # Each change, judged with the real hands (the rest of the round by the network).
            kk = jax.random.fold_in(k, 7)
            gp, mp = outcome(state, b, seat, kk)
            gn, mn = outcome(state, a, seat, kk)
            rec = dict(changed=ch, gain=jnp.where(ch, gp - gn, 0.0), made_p=ch & mp, made_n=ch & mn,
                       bidding=ch & (state.phase == jg.BIDDING),
                       wanted=ch & (state.phase == jg.PLAYING)
                       & (state.tricks_won[seat] < state.bids[seat]))
            new, r = jg.step(state, b)
            rec["round_points"] = round_points(state, new, seat)
            rec["bid_changed"] = (ch & (state.phase == jg.BIDDING)
                                  & (jnp.arange(jg.MAX_ROUNDS) == state.round_ptr))
            if use_particles:
                parts = pf.track(m, parts, state, b, new, seat, jax.random.fold_in(k, 11),
                                 temperature)
            if infer_style:
                rival_bid = ((state.phase == jg.BIDDING) & (state.current != seat)
                             & ~jg.is_terminal(state))
                pend = pend.at[state.current].add(jnp.where(rival_bid, bid_loglik(state, b), 0.0))
                closed = (new.round_ptr != state.round_ptr) | jg.is_terminal(new)
                slp = jnp.where(closed, slp + pend, slp)
                pend = jnp.where(closed, 0.0, pend)
            return (new, parts, slp, pend), (r[seat], use, ess, imp, rec)
        s = new_match(k_deal, n, formats)
        parts = (pf.init(jax.random.fold_in(k_run, seat), s, seat, num_particles)
                 if use_particles else None)
        zeros = jnp.zeros((n, K), jnp.float32)
        (end, _, slp, _), (r, used, ess, imp, rec) = jax.lax.scan(
            one_step, (s, parts, zeros, zeros), jax.random.split(k_run, T))
        nu = jnp.maximum(used.sum(), 1)
        mean = (jax.nn.softmax(slp, axis=1) * grid[None, :]).sum(axis=1)
        est = mean[(seat + jnp.arange(1, n)) % n]           # each rival's tilt at the end, by position
        stats = jnp.concatenate([jnp.stack([rec["changed"].sum() / nu,
                                            jnp.where(used, ess, 0.0).sum() / nu,
                                            jnp.where(used, imp, 0.0).sum() / nu]), est])
        return r.sum() * POINTS, stats, win(end, seat), rec

    def run_net(k_deal, seat):
        def one_step(state, _):
            new, r = jg.step(state, greedy(world(seat), state))
            return new, (r[seat], round_points(state, new, seat))
        s = new_match(k_deal, n, formats)
        end, (r, rp) = jax.lax.scan(one_step, s, None, length=T)
        return r.sum() * POINTS, win(end, seat), rp.sum(axis=0)

    def per_deal(k):
        k_deal, k_run = jax.random.split(k)
        seats = jnp.arange(n)
        with_p, changed, win_p, rec = jax.vmap(lambda s: run_pimc(k_deal, k_run, s))(seats)
        base, win_b, rp_net = jax.vmap(lambda s: run_net(k_deal, s))(seats)
        rec["round_points_net"] = rp_net
        rec["round_points"] = rec["round_points"].sum(axis=1)             # [n, R]
        rec["bid_changed"] = rec["bid_changed"].any(axis=1)               # [n, R]
        rec["round_h"] = jnp.broadcast_to(new_match(k_deal, n, formats).round_h, (n, jg.MAX_ROUNDS))
        return with_p - base, changed, jnp.stack([win_p, win_b]), rec

    # In chunks of matches, so the rollouts of a chunk fit in memory (the same deals whatever the
    # chunk size: each match keeps its key).
    keys = jax.random.split(key, matches)
    chunk = max(1, CHUNK_STATES // (n * (samples + num_particles) * pimc.MAX_LEGAL))
    f = jax.jit(jax.vmap(per_deal))
    parts = [f(keys[i:i + chunk]) for i in range(0, matches, chunk)]
    diff = np.concatenate([np.asarray(d) for d, _, _, _ in parts])
    changed = np.concatenate([np.asarray(c) for _, c, _, _ in parts])   # [B, n, 3]: changed, ess, imp
    wins = np.concatenate([np.asarray(w) for _, _, w, _ in parts])       # [B, 2, n]
    recs = {k: np.concatenate([np.asarray(r[k]) for _, _, _, r in parts]) for k in parts[0][3]}
    return diff.T, changed.transpose(2, 1, 0), wins.transpose(1, 2, 0), recs


def time_decision(params, n, samples, infer, z, temperature, sampler, key, formats,
                  num_particles=0):
    """Seconds per PIMC decision of seat 0, one decision at a time (as when playing a real match),
    along a match; with particles, also the time to update them after each move of the others."""
    seat = 0
    s = new_match(key, n, formats)
    step = jax.jit(jg.step)
    decide = jax.jit(lambda st, k, pt: pimc.decide(params, st, k, samples, infer=infer,
                                                   z=1.0 if z is None else z,
                                                   temperature=temperature, sampler=sampler,
                                                   particles=pt)[0])
    track = jax.jit(lambda pt, st, a, nw, k: pf.track(params, pt, st, a, nw, seat, k, temperature))
    parts = pf.init(key, s, seat, num_particles) if num_particles else None
    rng = np.random.RandomState(0)
    times = {}

    def timed(label, f, *args):
        f(*args)                                                    # compile / warm
        jax.block_until_ready(f(*args))
        t0 = time.perf_counter()
        for _ in range(3):
            out = f(*args)
        jax.block_until_ready(out)
        times.setdefault(label, []).append((time.perf_counter() - t0) / 3)

    for i in range(400):
        if bool(jg.is_terminal(s)):
            break
        legal = np.flatnonzero(np.asarray(jg.legal_mask(s)))
        if int(s.current) == seat and len(legal) > 1:
            timed("canto" if int(s.phase) == jg.BIDDING else "carta", decide, s, key, parts)
        a = int(rng.choice(legal))
        new, _ = step(s, a)
        if parts is not None:
            if int(s.current) != seat and i % 3 == 0:
                timed("actualizar partículas", track, parts, s, a, new, key)
            parts = track(parts, s, a, new, jax.random.fold_in(key, i))
        s = new
    rows = [[k, f"{len(v)}", f"{np.mean(v) * 1000:.0f} ms", f"{np.max(v) * 1000:.0f} ms"]
            for k, v in times.items()]
    return "\n".join([f"# Tiempo de una decisión de PIMC ({n} jugadores, {samples} repartos"
                      + (f" + {num_particles} partículas" if num_particles else "")
                      + f", {jax.devices()[0].platform})", "",
                      table(rows, ["", "medidas", "promedio", "máximo"]), ""])


def table(rows, header):
    out = ["| " + " | ".join(header) + " |", "|" + "---|" * len(header)]
    out += ["| " + " | ".join(r) + " |" for r in rows]
    return "\n".join(out)


def report_analyze(rec, name, n, matches, samples):
    live = rec["live"] & (rec["nlegal"] > 1)            # decisions with a choice
    gap, agree = rec["gap"][live], rec["agree"][live]
    bid, h = rec["bidding"][live], rec["h"][live]

    def row(label, m):
        g = gap[m]
        return [label, f"{m.sum():,}", f"{g.mean():.3f}", f"{(g > 0.5).mean():.1%}",
                f"{(g > 2).mean():.1%}", f"{agree[m].mean():.1%}"]

    rows = [row("todas", np.ones_like(gap, bool)), row("canto", bid), row("juego", ~bid)]
    rows += [row(f"mano de {k}", h == k) for k in range(1, 8)]
    return "\n".join([
        f"# PIMC sobre las decisiones de {name}", "",
        f"{n} jugadores, {matches} partidas de self-play (acción más probable), PIMC con "
        f"{samples} repartos por decisión (repartos que respetan los palos conocidos: "
        f"{rec['sampled_ok'][live].mean():.1%}). Solo decisiones con más de una opción.", "",
        "Diferencia = valor de la mejor jugada según PIMC menos el de la del agente, en puntos de "
        "la ronda sobre el promedio de los rivales. La mejor se elige con un grupo de repartos y la "
        "diferencia se mide con otro (si no, el ruido la infla); puede salir negativa.", "",
        table(rows, ["", "decisiones", "diferencia media", "> 0,5 pts", "> 2 pts",
                     "coincide con PIMC"]), ""])


def report_changes(recs):
    """Each decision PIMC changed, judged with the real hands: the seat's round points with PIMC's
    action minus with the network's (the rest of the round played by the network in both)."""
    ch = recs["changed"]
    if ch.sum() == 0:
        return "PIMC no cambió ninguna jugada."
    g, mp, mn = recs["gain"][ch], recs["made_p"][ch], recs["made_n"][ch]
    bid, wanted = recs["bidding"][ch], recs["wanted"][ch]

    def row(label, m):
        if m.sum() == 0:
            return [label, "0", "", "", "", "", "", ""]
        x = g[m]
        return [label, f"{m.sum():,}", f"{(x > 0.01).mean():.0%}", f"{(x < -0.01).mean():.0%}",
                f"{x.mean():+.2f} ± {x.std() / np.sqrt(x.size):.2f}",
                f"{(mp[m] & ~mn[m]).mean():.0%}", f"{(mn[m] & ~mp[m]).mean():.0%}",
                f"{(mp[m] & mn[m]).mean():.0%}"]

    rows = [row("todas", np.ones_like(g, bool)), row("canto", bid), row("carta", ~bid),
            row("carta, le faltaban bazas", ~bid & wanted),
            row("carta, ya no quería más", ~bid & ~wanted)]
    return "\n".join([
        "Cada jugada que PIMC cambió, juzgada con las cartas reales: la ronda se juega desde ahí con "
        "la jugada de PIMC y con la de la red (el resto, la red en los dos casos), y se comparan los "
        "puntos del asiento en la ronda (sobre el promedio de los rivales) y si cumplió el canto.", "",
        table(rows, ["", "cambios", "mejor", "peor", "puntos de la ronda (PIMC − red)",
                     "cumple solo con PIMC", "cumple solo con la red", "cumple con las dos"]), ""])


def report_rounds(recs):
    """Round by round, the same hands with PIMC in the seat for the whole round and with the
    network alone (the duplicate run): the seat's points in that round and whether it made its bid.
    The deal of each round does not depend on the earlier play, so the two runs see the same cards
    (only the scores, which the networks see, may differ)."""
    rp, rn, h = recs["round_points"] - 1, recs["round_points_net"] - 1, recs["round_h"]
    live = (recs["round_points"] > 0) & (recs["round_points_net"] > 0)
    split = []
    if "bid_changed" in recs:
        bc = recs["bid_changed"]
        split = [("mismo canto que la red", live & ~bc), ("canto cambiado por PIMC", live & bc)]
    rows = []
    for label, m in ([("todas", live)] + split
                     + [(f"mano de {k}", live & (h == k)) for k in range(1, 8)]):
        if m.sum() == 0:
            continue
        d, mp, mn = (rp - rn)[m], rp[m] >= 10, rn[m] >= 10
        rows.append([label, f"{m.sum():,}", f"{(d > 0).mean():.1%}", f"{(d < 0).mean():.1%}",
                     f"{d.mean():+.2f} ± {d.std() / np.sqrt(d.size):.2f}",
                     f"{mp.mean():.1%}", f"{mn.mean():.1%}",
                     f"{(mp & ~mn).mean():.1%}", f"{(mn & ~mp).mean():.1%}"])
    return "\n".join([
        "Ronda por ronda: las mismas cartas jugando toda la ronda con PIMC en el asiento y con la red "
        "sola (los puntos de la ronda del asiento, sin restar los de los rivales).", "",
        table(rows, ["", "rondas", "mejor con PIMC", "peor con PIMC", "puntos (PIMC − red)",
                     "cumple con PIMC", "cumple con la red", "solo con PIMC", "solo con la red"]),
        ""])


def report_play(diff, name, n, matches, samples, phase="all", infer="none", z=None, margin=0.0,
                changed=None, wins=None, recs=None, sampler="rejection", num_particles=0,
                sample_rollouts=False):
    rows = [[f"asiento {k + 1}", f"{diff[k].mean():+.2f} ± {diff[k].std() / np.sqrt(matches):.2f}"]
            for k in range(n)]
    allv = diff.ravel()
    rows.append(["todos", f"{allv.mean():+.2f} ± {allv.std() / np.sqrt(allv.size):.2f}"])
    return "\n".join([
        f"# PIMC jugando contra {name}"
        + {"all": "", "play": " (solo las cartas; canta la red)", "bid": " (solo el canto)"}[phase]
        + {"none": "", "bids": " — repartos pesados por los cantos",
           "history": " — repartos pesados por todo lo jugado en la ronda"}[infer]
        + ("" if z is None else f" — cambia la jugada de la red solo si gana por {z:g} errores"
           f" estándar + {margin * POINTS:g} puntos")
        + (" — repartos que respetan todo lo jugado" if sampler == "constrained" else "")
        + (f" — más {num_particles} partículas que siguen la ronda" if num_particles else "")
        + (" — simulaciones que sortean las jugadas" if sample_rollouts else ""), "",
        f"{n} jugadores, {matches} repartos por asiento, PIMC con {samples} repartos por decisión "
        "(sus simulaciones juegan con la red). Diferencia por partida de PIMC en un asiento contra "
        "la red en ese asiento, con los mismos repartos y los mismos rivales (la red).", "",
        table(rows, ["", "PIMC menos la red (puntos por partida)"]), "",
        "" if changed is None else
        f"Decisiones de PIMC distintas de las de la red: {changed[0].mean():.1%}."
        + ("" if np.isnan(changed[1]).any() else
           f" Repartos efectivos por control (de {max(samples // 2, 1) + num_particles // 2}):"
           f" {changed[1].mean():.1f};"
           f" imposibles por lo ya jugado: {changed[2].mean():.1%}."),
        "",
        "" if wins is None else
        f"Win rate del asiento: con PIMC {wins[0].mean():.3f}, con la red sola {wins[1].mean():.3f} "
        f"(empate 1/{n} = {1 / n:.3f}); diferencia {wins[0].mean() - wins[1].mean():+.3f} ± "
        f"{(wins[0] - wins[1]).std() / np.sqrt(wins[0].size):.3f}.", "",
        "" if recs is None else report_changes(recs),
        "" if recs is None or "round_points_net" not in recs else report_rounds(recs)])


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--run", required=True, help="<run> or <run>@<ep>")
    p.add_argument("--players", type=int, required=True)
    p.add_argument("--mode", choices=["analyze", "play", "time"], default="analyze",
                   help="time: how long one PIMC decision takes (one at a time, compiled)")
    p.add_argument("--phase", choices=["all", "play", "bid"], default="all",
                   help="play mode: where PIMC decides (the network does the rest)")
    p.add_argument("--infer_bids", action="store_true", help="old name of --infer bids")
    p.add_argument("--infer", choices=["none", "bids", "history"], default="none",
                   help="weight the sampled deals by how likely they make the others' bids, or "
                        "everything they did this round (bids and cards)")
    p.add_argument("--z", type=float, default=None,
                   help="play mode: keep the network's action unless PIMC's gain passes z standard "
                        "errors (pimc.decide); default: plain PIMC")
    p.add_argument("--margin", type=float, default=0.0, help="with --z: extra gain needed, points")
    p.add_argument("--temperature", type=float, default=1.0,
                   help="softmax temperature of the network when weighting the deals")
    p.add_argument("--sampler", choices=["rejection", "constrained"], default="rejection",
                   help="how the deals are invented: rejecting the ones that break a known void "
                        "(32 tries) or dealing only what each one can hold (suits not followed, "
                        "trump when it did not trump)")
    p.add_argument("--particles", type=int, default=0,
                   help="play/time mode: follow each round with a particle filter of this many "
                        "particles and simulate them next to the --samples fresh deals (0 = off)")
    p.add_argument("--rival_tilt", type=float, default=0.0,
                   help="play mode, stage H: the rivals bid with this style (policy.Styled: tilt x bid "
                        "added to their bid logits; +4 bids ~35 %% more, -6 ~30 %% less)")
    p.add_argument("--rival_tilts", type=lambda x: [float(v) for v in x.split(",")], default=None,
                   help="play mode: one style per rival (n - 1 values, comma-separated; the k-th seat "
                        "after the measured one gets the k-th), e.g. 4,-6")
    p.add_argument("--oracle", action="store_true",
                   help="play mode: PIMC knows the rivals' style (otherwise it assumes the network)")
    p.add_argument("--infer_style", action="store_true",
                   help="play mode: PIMC infers each rival's bid style during the match (STYLE_GRID)")
    p.add_argument("--sample_rollouts", action="store_true",
                   help="in PIMC's simulations every player samples from the network's softmax "
                        "instead of playing its most probable action")
    p.add_argument("--formats", action="store_true",
                   help="each match draws its format (as the networks trained with --formats)")
    p.add_argument("--matches", type=int, default=256)
    p.add_argument("--samples", type=int, default=32)
    p.add_argument("--seed", type=int, default=2026)
    p.add_argument("--out", default=None)
    p.add_argument("--runs_dir", default=None, help="ignored (run_queue passes it)")
    p.add_argument("--run_name", default=None, help="ignored (run_queue passes it)")
    p.add_argument("--stop_at", default=None, help="ignored (run_queue passes it)")
    a = p.parse_args()
    path, _, name = policy_file(os.path.expanduser(a.run))
    params = from_torch_state_dict(torch.load(path, map_location="cpu"))
    key = jax.random.PRNGKey(a.seed)
    t0 = time.perf_counter()
    infer = "bids" if a.infer_bids else a.infer
    if a.mode == "time":
        text = time_decision(params, a.players, a.samples, infer, a.z, a.temperature, a.sampler,
                             key, a.formats, a.particles)
    elif a.mode == "analyze":
        text = report_analyze(analyze(params, a.players, a.matches, a.samples, key, a.formats),
                              name, a.players, a.matches, a.samples)
    else:
        diff, changed, wins, recs = play(params, a.players, a.matches, a.samples, key, a.phase,
                                         infer, a.z, a.margin / POINTS, a.temperature, a.formats,
                                         a.sampler, a.particles, a.sample_rollouts, a.rival_tilt,
                                         a.oracle, a.infer_style, a.rival_tilts)
        text = report_play(diff, name, a.players, a.matches, a.samples, a.phase, infer, a.z,
                           a.margin / POINTS, changed, wins, recs, a.sampler, a.particles,
                           a.sample_rollouts)
        if a.rival_tilts is not None:
            text = text.replace("\n", " — rivales con estilos " + ", ".join(f"{t:+g}" for t in a.rival_tilts)
                                + " en el canto" + (" (PIMC los conoce)" if a.oracle else
                                                    " (PIMC los infiere)" if a.infer_style else
                                                    " (PIMC no los sabe)") + "\n", 1)
        elif a.rival_tilt:
            text = text.replace("\n", f" — rivales con estilo {a.rival_tilt:+g} en el canto"
                                + (" (PIMC lo conoce)" if a.oracle else " (PIMC lo infiere)" if a.infer_style
                   else " (PIMC no lo sabe)") + "\n", 1)
    if a.mode == "play" and a.infer_style:
            real = a.rival_tilts or [a.rival_tilt] * (a.players - 1)
            text += "\nEstilo estimado de cada rival al final de cada partida (tilt medio de la posterior):\n"
            for k in range(a.players - 1):
                est = changed[3 + k].ravel()
                text += f"- el {k + 1}.º después del asiento: {est.mean():+.2f} ± {est.std():.2f} (real: {real[k]:+g})\n"
    text += f"\n({time.perf_counter() - t0:.0f} s)\n"
    print(text)
    if a.out:
        with open(os.path.expanduser(a.out), "w") as f:
            f.write(text)


if __name__ == "__main__":
    main()
