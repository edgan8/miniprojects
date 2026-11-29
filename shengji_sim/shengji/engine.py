"""Game engine: dealing, bidding, kitty, friend calling, trick play and scoring.

Simplifications vs. the full robertying.com rules (documented in README):
  * no throws (multi-component leads); leads are a single, pair or tractor
  * bidding is resolved after the deal (best bid wins) instead of during it
  * following a tractor: must play a same-length tractor if possible, else as
    many pairs as possible, then suit cards, then anything
"""
from __future__ import annotations

import random
from collections import Counter
from dataclasses import dataclass, field, asdict

from .cards import (BJ, JOKERS, SJ, SUITS, TRUMP, cards_points, classify,
                    count_pairs, full_deck, get_trump, pairs_in, tractors_in, Trump)


@dataclass
class Config:
    players: int = 4
    decks: int = 2
    kitty_size: int | None = None      # None -> auto (8 for 4p/5p with 2 decks)
    trump_rank: int | str = 2          # int 2..14 or 'random'
    num_friends: int | None = None     # None -> players//2 - 1 (min 1)
    kitty_multiplier: str = "times2len"  # 'times2len' (2x largest component) or 'pow2'
    step: int | None = None            # level step for outcome table (20 per deck)
    bidding: str = "longest"           # 'longest': longest suit holding a trump-rank card wins
                                       # 'rankcount': most rank cards / joker pair (allows no-trump)

    def resolved(self):
        k = self.kitty_size
        if k is None:
            total = 54 * self.decks
            k = total % self.players
            while k < 5:
                k += self.players
        nf = self.num_friends if self.num_friends is not None else max(1, self.players // 2 - 1)
        step = self.step if self.step is not None else 20 * self.decks
        return k, nf, step


@dataclass
class Memory:
    """Everything a player remembers between tricks. Deliberately small:
    which cards have been played (not who played them or when), which suits
    each player has shown out of, and the public team information.
    The declarer additionally sees the kitty (passed separately in View)."""
    trump: Trump
    players: int
    decks: int
    declarer: int
    friend_calls: list            # [[card, ordinal]] announced by the declarer
    friends: list                 # revealed friend player ids (None until revealed)
    played: Counter = field(default_factory=Counter)   # card -> copies played so far
    voids: list = field(default_factory=list)          # per player: set of suits shown out of

    def defenders(self):
        d = {self.declarer}
        d.update(f for f in self.friends if f is not None)
        return d

    def all_revealed(self):
        return all(f is not None for f in self.friends)


@dataclass
class View:
    """What a single player sees when it must act."""
    me: int
    hand: Counter
    pub: Memory
    kitty: list | None            # only for the declarer
    trick: list                   # [(player, cards)] already played this trick
    order: list                   # play order for this trick (player ids)


# ------------------------------------------------------------------ rules

def beats(play, best, trump: Trump, lead_cls):
    """Does `play` beat current best play `best` (both lists) for this lead?"""
    c = classify(play, trump)
    if c is None or c[0] != lead_cls[0] or c[1] != lead_cls[1]:
        return False
    if c[2] != lead_cls[2] and c[2] != TRUMP:
        return False
    b = classify(best, trump)
    if c[2] == TRUMP and b[2] != TRUMP:
        return True
    return c[2] == b[2] and c[3] > b[3]


def legal_follow(hand: Counter, play: list, lead: list, trump: Trump) -> tuple[bool, str]:
    n = len(lead)
    if len(play) != n:
        return False, "wrong number of cards"
    pc = Counter(play)
    if any(pc[c] > hand[c] for c in pc):
        return False, "cards not in hand"
    lcls = classify(lead, trump)
    s = lcls[2]
    hs = Counter({c: v for c, v in hand.items() if v > 0 and trump.eff(c) == s})
    n_hs = sum(hs.values())
    in_suit = [c for c in play if trump.eff(c) == s]
    if n_hs <= n:
        if len(in_suit) != n_hs:
            return False, "must play all cards of led suit"
        return True, ""
    if len(in_suit) != n:
        return False, "must follow suit"
    kind, k = lcls[0], lcls[1]
    if kind == "pair":
        if pairs_in(hs, trump, s) and count_pairs(play) < 1:
            return False, "must play a pair"
    elif kind == "tractor":
        if tractors_in(hs, trump, s, k):
            pcls = classify(play, trump)
            if not pcls or pcls[0] != "tractor" or pcls[1] != k:
                return False, "must play a tractor"
        else:
            need = min(k, len(pairs_in(hs, trump, s)))
            if count_pairs(play) < need:
                return False, f"must play {need} pairs"
    return True, ""


def legal_lead(hand: Counter, play: list, trump: Trump) -> bool:
    pc = Counter(play)
    if any(pc[c] > hand[c] for c in pc):
        return False
    return classify(play, trump) is not None


def kitty_multiplier(lead_cls, mode):
    size = 1 if lead_cls[0] == "single" else 2 * lead_cls[1]
    if mode == "pow2":
        return 2 ** size
    return 2 * size


def outcome(att_points, step):
    """Return (winner, levels) using the standard table with given step."""
    if att_points <= 0:
        return "defenders", 3
    if att_points < step:
        return "defenders", 2
    if att_points < 2 * step:
        return "defenders", 1
    if att_points < 3 * step:
        return "attackers", 0
    return "attackers", min(3, (att_points - 2 * step) // step)


# ------------------------------------------------------------------ game

def bid_key(bid, rng_tiebreak):
    count, card = bid
    joker_rank = 2 if card == BJ else (1 if card == SJ else 0)
    return (count, joker_rank, rng_tiebreak)


def play_game(cfg: Config, strategies, seed: int, record=True):
    rng = random.Random(seed)
    P = cfg.players
    kitty_size, n_friends, step = cfg.resolved()
    trank = rng.randint(2, 14) if cfg.trump_rank == "random" else int(cfg.trump_rank)
    hand_size = (54 * cfg.decks - kitty_size) // P
    assert hand_size * P + kitty_size == 54 * cfg.decks, "deck doesn't split evenly"

    # ---- deal + bid (redeal if nobody can bid)
    for _attempt in range(50):
        deck = full_deck(cfg.decks)
        rng.shuffle(deck)
        start = rng.randrange(P)  # first player to draw
        hands = [Counter() for _ in range(P)]
        for i, c in enumerate(deck[:hand_size * P]):
            hands[(start + i) % P][c] += 1
        kitty = deck[hand_size * P:]
        bids = []
        if cfg.bidding == "longest":
            # bid = (suit length, # trump-rank cards of that suit, card); needs >=1 rank card
            for p in range(P):
                b = strategies[p].choose_long_bid(hands[p], trank)
                if b is not None:
                    bids.append((p, b))
            if bids:
                break
            continue
        for p in range(P):
            b = strategies[p].choose_bid(hands[p], trank, hand_size)
            if b is not None:
                bids.append((p, b))
        if not bids:  # nobody willing: force best legal bid
            for p in range(P):
                b = strategies[p].choose_bid(hands[p], trank, hand_size, force=True)
                if b is not None:
                    bids.append((p, b))
        if bids:
            break
    else:
        raise RuntimeError("could not find a bid")
    if cfg.bidding == "longest":
        # longest suit, then more rank cards, then earlier in draw order
        declarer, (blen, bcount, bcard) = max(bids, key=lambda pb: (pb[1][0], pb[1][1], -((pb[0] - start) % P)))
        bid_log = [{"player": p, "length": b[0], "count": b[1], "card": b[2]} for p, b in bids]
    else:
        ties = {p: rng.random() for p, _ in bids}
        declarer, (bcount, bcard) = max(bids, key=lambda pb: bid_key(pb[1], ties[pb[0]]))
        blen = None
        bid_log = [{"player": p, "count": b[0], "card": b[1]} for p, b in bids]
    tsuit = None if bcard in JOKERS else bcard[0]
    trump = get_trump(trank, tsuit)

    log = {
        "seed": seed,
        "config": {"players": P, "decks": cfg.decks, "kitty_size": kitty_size,
                   "num_friends": n_friends, "step": step, "kitty_multiplier": cfg.kitty_multiplier,
                   "bidding": cfg.bidding},
        "strategies": [s.name for s in strategies],
        "trump": trump.to_json(),
        "bids": bid_log,
        "declarer": declarer,
        "bid": {"count": bcount, "card": bcard, "length": blen},
        "initial_hands": [sorted(h.elements(), key=lambda c: (trump.eff(c), trump.order(c))) for h in hands],
        "kitty_original": list(kitty),
    }

    # ---- kitty exchange
    for c in kitty:
        hands[declarer][c] += 1
    discards = strategies[declarer].discard(hands[declarer], trump, kitty_size)
    dc = Counter(discards)
    assert len(discards) == kitty_size and all(dc[c] <= hands[declarer][c] for c in dc), "bad discard"
    hands[declarer] -= dc
    kitty = list(discards)
    log["kitty_final"] = kitty

    # ---- friend call
    calls = strategies[declarer].call_friend(hands[declarer], kitty, trump, n_friends, P)
    for card, ordinal in calls:
        assert card not in JOKERS and int(card[1:]) != trank, "cannot call trump-rank/joker"
    log["friend_calls"] = [{"card": c, "ordinal": o} for c, o in calls]

    pub = Memory(trump=trump, players=P, decks=cfg.decks, declarer=declarer,
                 friend_calls=[list(c) for c in calls], friends=[None] * len(calls),
                 voids=[set() for _ in range(P)])
    friend_seen = [0] * len(calls)  # engine bookkeeping, not shown to players

    won_points = [0] * P
    tricks_log = []
    leader = declarer
    last_lead_cls = None
    last_winner = None
    t = 0
    while sum(hands[leader].values()) > 0:
        t += 1
        order = [(leader + i) % P for i in range(P)]
        trick = []
        reasons = []
        lead_cls = None
        best_i = 0
        for idx, p in enumerate(order):
            view = View(me=p, hand=hands[p], pub=pub, kitty=kitty if p == declarer else None,
                        trick=trick, order=order)
            if idx == 0:
                play = strategies[p].lead(view)
                if not legal_lead(hands[p], play, trump):
                    raise RuntimeError(f"illegal lead by {p} ({strategies[p].name}): {play}")
                lead_cls = classify(play, trump)
            else:
                play = strategies[p].follow(view)
                ok, why = legal_follow(hands[p], play, trick[0][1], trump)
                if not ok:
                    raise RuntimeError(f"illegal follow by {p}: {play} vs {trick[0][1]} hand={dict(hands[p])}: {why}")
                if beats(play, trick[best_i][1], trump, lead_cls):
                    best_i = idx
                # voids
                if sum(1 for c in play if trump.eff(c) == lead_cls[2]) < len(play):
                    pub.voids[p].add(lead_cls[2])
            hands[p] -= Counter(play)
            trick.append((p, list(play)))
            reasons.append(getattr(strategies[p], "reason", None))
        winner = trick[best_i][0]
        pts = sum(cards_points(cs) for _, cs in trick)
        won_points[winner] += pts
        # update played + friend reveals
        revealed = []
        for p, cs in trick:
            pub.played.update(cs)
            for ci, (card, ordinal) in enumerate(pub.friend_calls):
                for c in cs:
                    if c == card and pub.friends[ci] is None:
                        friend_seen[ci] += 1
                        if friend_seen[ci] == ordinal:
                            pub.friends[ci] = p
                            revealed.append(p)
        if record:
            tricks_log.append({"leader": leader, "plays": [{"player": p, "cards": cs, "why": why}
                                                           for (p, cs), why in zip(trick, reasons)],
                               "winner": winner, "points": pts, "lead_kind": lead_cls[0],
                               "revealed": revealed})
        leader = winner
        last_lead_cls = lead_cls
        last_winner = winner

    defenders = pub.defenders()
    attackers = [p for p in range(P) if p not in defenders]
    kitty_pts = cards_points(kitty)
    mult = kitty_multiplier(last_lead_cls, cfg.kitty_multiplier)
    kitty_bonus = kitty_pts * mult if last_winner not in defenders else 0
    trick_att = sum(won_points[p] for p in attackers)
    att = trick_att + kitty_bonus
    win, levels = outcome(att, step)
    log.update({
        "tricks": tricks_log,
        "friends": pub.friends,
        "defenders": sorted(defenders),
        "attackers": attackers,
        "won_points": won_points,
        "kitty_points": kitty_pts,
        "kitty_multiplier": mult,
        "kitty_bonus": kitty_bonus,
        "attacker_trick_points": trick_att,
        "attacker_points": att,
        "winner": win,
        "levels": levels,
        "friend_reveal_trick": next((i for i, tr in enumerate(tricks_log) if tr["revealed"]), None),
        "self_friend": declarer in pub.friends,
    })
    return log
