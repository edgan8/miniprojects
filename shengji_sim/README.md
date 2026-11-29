# Find a Friend (找朋友 / Tractor) simulator

Monte-Carlo simulator for Find-a-Friend Shengji, following the rules at
<https://robertying.com/shengji/rules.html>. It plays many rounds with simple
automated players. The point is to see how attacker points are distributed, so
we can judge what a fair winning threshold is for a given player and deck count.

```
shengji/cards.py     cards, trump ordering, pairs/tractors
shengji/engine.py    deal → bid → kitty → friend call → tricks → scoring
shengji/strategy.py  GreedyStrategy (+ RandomStrategy baseline)
simulate.py          batch runner → results/summary.json + full game logs
build_viewer_data.py trims results into viewer/data/
viewer/index.html    review app: distributions + trick-by-trick replay
tests/               rule unit tests + whole-game invariants
```

## Running

```bash
cd shengji_sim
python simulate.py --games 20000 --players 4 5 --decks 2 --trump-rank 2 \
       --strategy greedy random --bidding longest rankcount --keep 60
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

**Player memory** (`engine.Memory`) is deliberately small:
- the set of played cards (copies of each card played), without who played them or when
- the suits each player has shown out of
- public team information: the declarer, the friend call, and revealed friends
- the declarer also knows the kitty it buried

Within a trick, players also see the cards played so far in that trick.
Unseen cards are 2 × decks minus played cards, minus my hand, and for the declarer minus the kitty.
For everyone else, the unseen cards include the 8 kitty cards, which is why the "could an opponent trump this?"
estimate spreads unseen suit cards over the other hands *and* the kitty. Every play in a game log records the rule that produced it (`why`), and the replay shows it.

**Safe** means no opponent still to play can beat the play. Either it's the top card, pair or tractor still unseen
and no opponent left is likely to trump it, or only partners are left to play.
An opponent is likely to trump if they have shown out of the suit, or if the unseen cards of that suit
(including the kitty) work out to fewer per hand than the lead needs.

- **Bid** (sealed: players never see each other's bids, only the resulting declarer and trump suit).
  The default, `--bidding longest`: each player bids their longest suit among the suits where they hold a trump-rank card,
  as (suit length, number of rank cards of that suit). The longest suit wins, then more rank cards, then earlier draw order.
  No-trump never occurs. This stands in for "longer suits bid more and win more"; the length acts as a crude
  "points I expect to win" bid.
  The old rule, `--bidding rankcount`: the most identical rank cards wins, and a joker pair (= no-trump) beats a rank pair.
  A player bids only if it would give about 28% or more of the hand as trump.
- **Kitty:** bury the weakest cards: non-trump before trump, non-point before point cards, lowest rank first.
- **Friend call:** the first copy of the highest non-trump card (A, then K, …) that the declarer holds no copy of.
  Among suits of that rank, prefer one the declarer still holds cards in.
- **Teams:** holding one copy of a 2-copy called card doesn't make you the friend.
  Only a guaranteed friend (e.g. holding both copies) plays for the declarer before the reveal,
  and unknown players are treated as opponents.

**Lead**, first rule that applies:
1. A friend holder leads the called card (only while its copy would still be the one that counts).
2. The declarer, while the friend is unrevealed, leads low in the called suit.
3. Lead from strength: a sure winner. A top tractor beats a top pair, which beats a top single.
   It must be in a suit opponents can't trump. Trump winners are led first only when the declarer's side is long
   in trump (≥ 1/3 of the hand), to pull trumps.
4. Lead low into a suit a partner has shown out of.
5. Otherwise lead the lowest non-trump, non-point card.

**Follow**, first rule that applies:
1. A friend holder plays the called card if it's legal.
2. If a partner is winning safely, add points: most points, cheapest cards.
3. If a safe win is available and the trick has points, or the win costs no trump, take it,
   capturing a point card with it where possible.
4. If an opponent is winning, only unsafe wins are available, and 10 or more points are already in the trick,
   contest with the cheapest point-free winner.
5. Otherwise give the fewest points, using the cheapest cards.
