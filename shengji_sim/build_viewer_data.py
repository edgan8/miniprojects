"""Turn simulate.py output into compact data files for viewer/index.html.

  python build_viewer_data.py --results results --games-per-condition 60
"""
import argparse
import json
import os
import statistics

from shengji.strategy import rule_code


def breakdown(rows, key):
    """key(row) -> (sort_value, label). Groups are listed in sort_value order."""
    groups = {}
    for r in rows:
        groups.setdefault(key(r), []).append(r["att"])
    return {lab: {"n": len(v), "mean": round(statistics.fmean(v), 1),
                  "p80": round(sum(x >= 80 for x in v) / len(v), 3)} for (_, lab), v in sorted(groups.items())}


def suit_len_bucket(r):
    n = r["bid_len"]
    if n <= 7:
        return (7, "trump suit ≤ 7 cards (incl. rank cards of that suit)")
    if n >= 11:
        return (11, "trump suit ≥ 11 cards")
    return (n, f"trump suit {n} cards")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--results", default="results")
    ap.add_argument("--out", default="viewer/data")
    ap.add_argument("--games-per-condition", type=int, default=60)
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    s = json.load(open(os.path.join(a.results, "summary.json")))
    lite = {"generated": s["generated"], "conditions": []}
    for c in s["conditions"]:
        rows = c["rows"]
        c2 = {k: v for k, v in c.items() if k != "rows"}
        c2["breakdown"] = {
            "bid": breakdown(rows, suit_len_bucket),
            "kitty_bonus": breakdown(rows, lambda r: (0, "kitty bonus") if r["kitty_bonus"] > 0 else (1, "no bonus")),
        }
        games = json.load(open(os.path.join(a.results, c["games_file"])))[: a.games_per_condition]
        # one example per rule from the stored games, preferring a trick with points at stake
        ex = {}
        for gi, g in enumerate(games):
            for ti, t in enumerate(g["tricks"]):
                for pl in t["plays"]:
                    code = rule_code(pl.get("why"))
                    if code and (code not in ex or (ex[code]["points"] == 0 and t["points"] > 0)):
                        ex[code] = {"game": gi, "trick": ti, "player": pl["player"], "points": t["points"],
                                    "why": pl["why"]}
        c2["rule_examples"] = ex
        c2["games_file"] = f"games_{c['label']}.json"
        c2["games_kept"] = len(games)
        with open(os.path.join(a.out, c2["games_file"]), "w") as f:
            json.dump(games, f, separators=(",", ":"))
        lite["conditions"].append(c2)
    with open(os.path.join(a.out, "summary.json"), "w") as f:
        json.dump(lite, f, separators=(",", ":"))
    print("wrote", a.out)


if __name__ == "__main__":
    main()
