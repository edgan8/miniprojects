"""Run batches of simulated Find-a-Friend games and summarise attacker points.

Examples:
  python simulate.py                       # default experiment grid, 5000 games each
  python simulate.py --games 20000 --players 4 5 --trump-rank 2 random
  python simulate.py --strategy greedy --keep 150 --out results

Writes:
  <out>/summary.json        per-condition statistics + compact per-game rows
  <out>/games_<label>.json  full logs of the first --keep games per condition
"""
from __future__ import annotations

import argparse
import json
import math
import os
import random
import statistics
import time
from multiprocessing import Pool

from shengji.engine import Config, play_game
from shengji.strategy import STRATEGIES


def _run_chunk(args):
    cfg_kw, strategy, seeds, keep_seeds = args
    cfg = Config(**cfg_kw)
    rows, full = [], []
    for seed in seeds:
        strs = [STRATEGIES[strategy](random.Random(seed * 1009 + i)) for i in range(cfg.players)]
        g = play_game(cfg, strs, seed, record=seed in keep_seeds)
        rows.append({
            "seed": seed,
            "att": g["attacker_points"],
            "att_tricks": g["attacker_trick_points"],
            "kitty_bonus": g["kitty_bonus"],
            "kitty_pts": g["kitty_points"],
            "winner": g["winner"],
            "levels": g["levels"],
            "trump": g["trump"]["label"],
            "rank": g["trump"]["rank"],
            "nt": g["trump"]["suit"] is None,
            "bid_count": g["bid"]["count"],
            "bid_len": g["bid"]["length"],
            "reveal": g["friend_reveal_trick"],
        })
        if seed in keep_seeds:
            full.append(g)
    return rows, full


def summarize(rows, step):
    pts = [r["att"] for r in rows]
    n = len(pts)
    pts_sorted = sorted(pts)
    q = lambda p: pts_sorted[min(n - 1, int(p * n))]
    surv = {}
    for t in range(0, 205, 5):
        surv[t] = sum(1 for x in pts if x >= t) / n
    fair = min(surv, key=lambda t: abs(surv[t] - 0.5))
    hist = {}
    for x in pts:
        hist[x] = hist.get(x, 0) + 1
    levels = {}
    for r in rows:
        k = f"{r['winner']}+{r['levels']}"
        levels[k] = levels.get(k, 0) + 1
    mean = statistics.fmean(pts)
    sd = statistics.pstdev(pts)
    return {
        "n": n,
        "mean": round(mean, 2),
        "sd": round(sd, 2),
        "se_mean": round(sd / math.sqrt(n), 2),
        "quantiles": {str(p): q(p) for p in (0.05, 0.1, 0.25, 0.5, 0.75, 0.9, 0.95)},
        "p_attackers_win_default": round(surv[2 * step], 4),
        "default_threshold": 2 * step,
        "fair_threshold": fair,
        "survival": surv,
        "hist": dict(sorted(hist.items())),
        "levels": levels,
        "mean_trick_points": round(statistics.fmean(r["att_tricks"] for r in rows), 2),
        "mean_kitty_bonus": round(statistics.fmean(r["kitty_bonus"] for r in rows), 2),
        "p_kitty_bonus": round(sum(r["kitty_bonus"] > 0 for r in rows) / n, 4),
        "p_nt": round(sum(r["nt"] for r in rows) / n, 4),
        "p_pair_bid": round(sum(r["bid_count"] >= 2 for r in rows) / n, 4),
        "mean_reveal_trick": round(statistics.fmean(r["reveal"] for r in rows if r["reveal"] is not None), 2),
    }


def run_condition(players, decks, trump_rank, strategy, games, keep, workers, kitty_mult, bidding):
    cfg_kw = dict(players=players, decks=decks, trump_rank=trump_rank, kitty_multiplier=kitty_mult, bidding=bidding)
    cfg = Config(**cfg_kw)
    _, _, step = cfg.resolved()
    seeds = list(range(games))
    keep_seeds = set(range(keep))
    chunk = max(50, games // (workers * 4))
    jobs = [(cfg_kw, strategy, seeds[i:i + chunk], keep_seeds) for i in range(0, games, chunk)]
    rows, full = [], []
    with Pool(workers) as pool:
        for r, f in pool.imap(_run_chunk, jobs):
            rows += r
            full += f
    label = (f"{players}p_{decks}d_rank{trump_rank}_{strategy}_bid-{bidding}"
             + ("" if kitty_mult == "times2len" else f"_{kitty_mult}"))
    return label, cfg_kw, step, rows, full


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--games", type=int, default=5000)
    ap.add_argument("--players", type=int, nargs="+", default=[4, 5])
    ap.add_argument("--decks", type=int, nargs="+", default=[2])
    ap.add_argument("--trump-rank", nargs="+", default=["2"])
    ap.add_argument("--strategy", nargs="+", default=["greedy"])
    ap.add_argument("--kitty-mult", nargs="+", default=["times2len"])
    ap.add_argument("--bidding", nargs="+", default=["longest"], choices=["longest", "rankcount"])
    ap.add_argument("--keep", type=int, default=100, help="full game logs kept per condition")
    ap.add_argument("--workers", type=int, default=os.cpu_count() or 2)
    ap.add_argument("--out", default="results")
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)

    summary = {"generated": time.strftime("%Y-%m-%d %H:%M:%S"), "conditions": []}
    print(f"{'condition':46s} {'n':>6s} {'mean':>6s} {'sd':>5s} {'med':>4s} {'P(att>=80)':>10s} {'fair T':>6s} {'kitty+':>6s}")
    for strategy in a.strategy:
        for decks in a.decks:
            for players in a.players:
                for tr in a.trump_rank:
                    for km, bidding in [(k, b) for k in a.kitty_mult for b in a.bidding]:
                        tr_v = tr if tr == "random" else int(tr)
                        t0 = time.time()
                        label, cfg_kw, step, rows, full = run_condition(
                            players, decks, tr_v, strategy, a.games, a.keep, a.workers, km, bidding)
                        s = summarize(rows, step)
                        cond = {"label": label, "config": cfg_kw, "strategy": strategy, "step": step,
                                "stats": s, "rows": rows, "games_file": f"games_{label}.json"}
                        summary["conditions"].append(cond)
                        with open(os.path.join(a.out, cond["games_file"]), "w") as f:
                            json.dump(full, f)
                        print(f"{label:46s} {s['n']:6d} {s['mean']:6.1f} {s['sd']:5.1f} {s['quantiles']['0.5']:4d} "
                              f"{s['p_attackers_win_default']:10.3f} {s['fair_threshold']:6d} {s['mean_kitty_bonus']:6.1f}"
                              f"   ({time.time() - t0:.1f}s)")
    with open(os.path.join(a.out, "summary.json"), "w") as f:
        json.dump(summary, f)
    print(f"wrote {a.out}/summary.json")


if __name__ == "__main__":
    main()
