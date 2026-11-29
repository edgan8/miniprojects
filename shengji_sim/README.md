# Find a Friend (找朋友 / Tractor) simulator

Monte-Carlo simulator for Find-a-Friend Shengji, following the rules at
<https://robertying.com/shengji/rules.html>. It plays many rounds with simple
automated players. The point is to see how attacker points are distributed, so
we can judge what a fair winning threshold is for a given player and deck count.

```
shengji/cards.py     cards, trump ordering, pairs/tractors
shengji/engine.py    deal → bid → kitty → friend call → tricks → scoring
shengji/strategy.py  GreedyStrategy (+ VoidKittyStrategy, RandomStrategy)
simulate.py          batch runner → results/summary.json + full game logs
build_viewer_data.py trims results into viewer/data/
viewer/index.html    review app: distributions + trick-by-trick replay
tests/               rule unit tests + whole-game invariants
```

## Running

```bash
cd shengji_sim
python simulate.py --games 20000 --players 4 5 --decks 2 --trump-rank 2 \
       --strategy greedy greedy-voidkitty random --keep 60
python build_viewer_data.py            # writes viewer/data/
cd viewer && python -m http.server     # open http://localhost:8000
python -m pytest tests
```

`simulate.py` options: `--players`, `--decks`, `--trump-rank` (a number or `random`; default 2),
`--strategy`, `--kitty-mult` (`times2len` or `pow2`), `--games`, `--keep` (number
of full logs kept), `--workers`. With pure Python one game takes about 4 ms per core.

## Rules implemented

- n decks of 54 cards. The kitty is the smallest size ≥ 5 that lets the rest split evenly.
  That gives 8 cards for 4 or 5 players with 2 decks, so hands are 25 or 20 cards.
- Trump order: big joker > small joker > trump-rank card of the trump suit >
  other trump-rank cards (equal to each other) > the rest of the trump suit. Natural suits skip the trump rank,
  so with rank 4 the 3 and 5 are adjacent for tractors. No-trump bids use joker pairs.
- Find a Friend: the declarer calls `players//2 - 1` friends, which is 1 friend for 4 or 5 players.
  A call is "the k-th played copy of card X". The friend joins at the trick where that copy is played.
  Points count for the final teams.
- Leads are singles, pairs or tractors. To follow, you must play your led-suit cards first, a pair if you have one,
  and a same-length tractor if you have one. Without a tractor you play as many pairs as possible.
- A trick is won by the highest play of the same format. A trump play beats a non-trump play. On ties the earlier play wins.
- Kitty: if the attackers win the last trick, they get the kitty's points × 2 × the size of the largest component of the last lead
  (1→×2, pair→×4, 2-pair tractor→×8). `--kitty-mult pow2` switches this to 2^size.
- Outcome table, with step = 20 × decks (40 for 2 decks):

  | Attacker points | Result |
  |---|---|
  | 0 | defenders +3 |
  | below 40 | defenders +2 |
  | below 80 | defenders +1 |
  | 80 or more | attackers win, then +1 level for every 40 more |

**Simplifications:** there are no throws (甩牌). Bidding happens after the deal: each player names their best bid,
more cards wins, and a joker pair beats a rank pair. The full follow-hierarchy for long tractors is approximated
by the "max pairs" rule above.

## Strategy (`GreedyStrategy`)

The only state a player keeps is which cards have been played, which suits each player has shown out of,
and which teams are known.

- **Bid:** take the best rank-card or joker-pair bid if it would give about 28% or more of the hand as trump.
- **Kitty:** bury the weakest non-trump cards, preferring short suits and avoiding points and pairs.
  Aces are never buried and Kings rarely are.
  `greedy-voidkitty` instead buries whole short suits, points included (Aces are still kept).
- **Friend call:** the first copy of the highest non-trump card (A, then K, …) that the declarer holds no copy of.
  Among suits of that rank, prefer one the declarer still holds cards in, so it can lead into it.
- **Friend holder:** plays or leads the called card at the first chance it gets, to reveal itself.
  It only does this while its copy would still be the one that counts, including copies played earlier in the same trick.
  Holding one copy of a 2-copy card does *not* make a player act as the friend.
  Only a guaranteed friend (e.g. holding both copies of "first A♥") plays for the declarer before the reveal.
- **Lead:**
  - The declarer first leads its lowest card of the called suit, so the friend can win the trick and reveal itself.
  - Lead the top unbeatable tractor, then pair, then single.
  - Skip suits that an opponent could trump because they have shown out of them.
  - Lead into a suit a known partner is void in.
  - The defending side pulls trumps when it is long in trump.
  - Otherwise lead a low card from the shortest suit.
- **Follow:**
  - If a partner is winning and is safe, add points.
  - If an opponent is winning, beat them as cheaply as possible when the trick has points or the win is safe.
    A low trump counts as safe when nobody left to play can trump over it.
  - Otherwise play the lowest-value legal cards.
  - Before the friend is revealed, unknown players are treated as opponents.
