"""Cards, trump ordering and combination helpers for Shengji / Find a Friend.

Card ids are short strings:
  'S14' = Ace of spades, 'H10' = ten of hearts, 'D2' = two of diamonds ...
  'SJ'  = small joker, 'BJ' = big joker.
Multiple decks simply contain multiple copies of the same id.
"""
from __future__ import annotations

from collections import Counter
from functools import lru_cache

SUITS = "SHDC"
RANKS = list(range(2, 15))  # 11=J, 12=Q, 13=K, 14=A
SJ, BJ = "SJ", "BJ"
JOKERS = (SJ, BJ)
TRUMP = "T"  # effective-suit key for trumps

ALL_CARDS = [f"{s}{r}" for s in SUITS for r in RANKS] + [SJ, BJ]

_INFO = {}
for _c in ALL_CARDS:
    if _c in JOKERS:
        _INFO[_c] = (None, None, 0)
    else:
        _r = int(_c[1:])
        _INFO[_c] = (_c[0], _r, 5 if _r == 5 else (10 if _r in (10, 13) else 0))


def suit_of(c: str):
    return _INFO[c][0]


def rank_of(c: str):
    return _INFO[c][1]


def points(c: str) -> int:
    return _INFO[c][2]


def cards_points(cards) -> int:
    return sum(_INFO[c][2] for c in cards)


def full_deck(decks: int) -> list[str]:
    return ALL_CARDS * decks


RANK_NAMES = {11: "J", 12: "Q", 13: "K", 14: "A"}
SUIT_SYM = {"S": "♠", "H": "♥", "D": "♦", "C": "♣"}


def pretty(c: str) -> str:
    if c == SJ:
        return "sj"
    if c == BJ:
        return "BJ"
    s, r, _ = _INFO[c]
    return f"{RANK_NAMES.get(r, str(r))}{SUIT_SYM[s]}"


class Trump:
    """Trump context: trump rank plus optional trump suit (None = no-trump).

    eff(c)   -> effective suit ('S','H','D','C' or 'T')
    order(c) -> integer strength inside its effective suit. Adjacent orders are
                adjacent for tractor purposes. Off-suit trump-rank cards all share
                one order (they are equal and never form tractors with each other).
    """

    def __init__(self, rank: int, suit: str | None):
        self.rank = rank
        self.suit = suit
        nat = [r for r in RANKS if r != rank]
        base = len(nat) if suit else 0
        self._eff = {}
        self._ord = {}
        for c in ALL_CARDS:
            s, r, _ = _INFO[c]
            if c in JOKERS or r == rank or s == suit:
                e = TRUMP
            else:
                e = s
            if c == SJ:
                o = base + (2 if suit else 1)
            elif c == BJ:
                o = base + (3 if suit else 2)
            elif r == rank:
                o = base + 1 if s == suit else base
            else:
                o = nat.index(r)
            self._eff[c] = e
            self._ord[c] = o
        self.suit_cards = {}
        for c in ALL_CARDS:
            self.suit_cards.setdefault(self._eff[c], []).append(c)
        for k in self.suit_cards:
            self.suit_cards[k].sort(key=lambda c: self._ord[c])

    def eff(self, c):
        return self._eff[c]

    def order(self, c):
        return self._ord[c]

    def label(self):
        return f"{RANK_NAMES.get(self.rank, self.rank)}{SUIT_SYM[self.suit] if self.suit else ' NT'}"

    def to_json(self):
        return {"rank": self.rank, "suit": self.suit, "label": self.label()}


@lru_cache(maxsize=None)
def get_trump(rank: int, suit):
    return Trump(rank, suit)


# ---------------------------------------------------------------- combos

def pairs_in(cnt: Counter, trump: Trump, s: str) -> list[str]:
    """Card ids (one per pair) held at least twice in effective suit s, low->high."""
    ps = [c for c, n in cnt.items() if n >= 2 and trump.eff(c) == s]
    ps.sort(key=trump.order)
    return ps


def tractors_in(cnt: Counter, trump: Trump, s: str, k: int) -> list[list[str]]:
    """All length-k tractors (as list of pair card ids, low->high) in suit s."""
    if k < 2:
        return []
    levels: dict[int, list[str]] = {}
    for c in pairs_in(cnt, trump, s):
        levels.setdefault(trump.order(c), []).append(c)
    orders = sorted(levels)
    out = []
    i = 0
    while i < len(orders):
        j = i
        while j + 1 < len(orders) and orders[j + 1] == orders[j] + 1:
            j += 1
        run = orders[i:j + 1]
        for a in range(0, len(run) - k + 1):
            out.append([levels[o][0] for o in run[a:a + k]])
        i = j + 1
    return out


def longest_tractors(cnt: Counter, trump: Trump, s: str) -> list[list[str]]:
    """Maximal tractors (length>=2) in suit s."""
    levels: dict[int, list[str]] = {}
    for c in pairs_in(cnt, trump, s):
        levels.setdefault(trump.order(c), []).append(c)
    orders = sorted(levels)
    out = []
    i = 0
    while i < len(orders):
        j = i
        while j + 1 < len(orders) and orders[j + 1] == orders[j] + 1:
            j += 1
        if j > i:
            out.append([levels[o][0] for o in orders[i:j + 1]])
        i = j + 1
    return out


def classify(cards: list[str], trump: Trump):
    """Classify a play as a single format.

    Returns (kind, k, suit, top_order) with kind in {'single','pair','tractor'}
    or None if the cards don't form one of these formats.
    """
    if not cards:
        return None
    suits = {trump.eff(c) for c in cards}
    if len(suits) != 1:
        return None
    s = suits.pop()
    n = len(cards)
    if n == 1:
        return ("single", 1, s, trump.order(cards[0]))
    cnt = Counter(cards)
    if any(v != 2 for v in cnt.values()):
        return None
    if n == 2:
        return ("pair", 1, s, trump.order(cards[0]))
    ords = sorted(trump.order(c) for c in cnt)
    if all(ords[i + 1] == ords[i] + 1 for i in range(len(ords) - 1)):
        return ("tractor", n // 2, s, ords[-1])
    return None


def count_pairs(cards) -> int:
    return sum(v // 2 for v in Counter(cards).values())
