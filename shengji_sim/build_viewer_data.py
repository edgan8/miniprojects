"""Turn simulate.py output into compact data files for viewer/index.html.

  python build_viewer_data.py --results results --games-per-condition 60
"""
import argparse
import json
import os
import statistics


def breakdown(rows, key):
    groups = {}
    for r in rows:
        groups.setdefault(str(key(r)), []).append(r["att"])
    return {k: {"n": len(v), "mean": round(statistics.fmean(v), 1),
                "p80": round(sum(x >= 80 for x in v) / len(v), 3)} for k, v in sorted(groups.items())}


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
            "bid": breakdown(rows, lambda r: "no-trump" if r["nt"] else ("pair bid" if r["bid_count"] >= 2 else "single bid")),
            "kitty_bonus": breakdown(rows, lambda r: "kitty bonus" if r["kitty_bonus"] > 0 else "no bonus"),
        }
        games = json.load(open(os.path.join(a.results, c["games_file"])))[: a.games_per_condition]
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
