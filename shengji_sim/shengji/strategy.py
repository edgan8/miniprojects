"""Automated player strategies.

GreedyStrategy: a simple but reasonable heuristic player.
  state used: cards played so far (public), suits each player has shown out
  of, and who is known to be on which team.
RandomStrategy: plays a uniformly random legal-ish choice (baseline).
"""
from __future__ import annotations

import random
from collections import Counter

from .cards import (JOKERS, SJ, BJ, SUITS, TRUMP, cards_points, classify, count_pairs,
                    pairs_in, points, tractors_in, longest_tractors, Trump)
from .engine import View, beats, legal_follow


# ------------------------------------------------------------ helpers

def expand(cnt: Counter, cards_filter=None):
    out = []
    for c, n in cnt.items():
        if n > 0 and (cards_filter is None or cards_filter(c)):
            out.extend([c] * n)
    return out


def take(cards: list, k: int, key):
    return sorted(cards, key=key)[:k]


def follow_candidates(hand: Counter, lead: list, trump: Trump):
    """A small set of legal follow plays covering the interesting choices:
    every distinct winning-shaped option plus 'cheapest' and 'most points' fills."""
    n = len(lead)
    lcls = classify(lead, trump)
    kind, k, s = lcls[0], lcls[1], lcls[2]
    hs = expand(hand, lambda c: trump.eff(c) == s)
    others = expand(hand, lambda c: trump.eff(c) != s)
    paired = {c for c, v in hand.items() if v >= 2}

    def low_key(c):
        return (points(c) > 0, trump.eff(c) == TRUMP, c in paired, trump.order(c))

    def pts_key(c):
        return (-points(c), trump.eff(c) == TRUMP, trump.order(c))

    cands = []
    if len(hs) <= n:
        need = n - len(hs)
        if need == 0:
            return [hs]
        cands.append(hs + take(others, need, low_key))
        cands.append(hs + take(others, need, pts_key))
        if not hs and s != TRUMP:  # void: ruffing options
            tc = Counter({c: v for c, v in hand.items() if v > 0 and trump.eff(c) == TRUMP})
            if kind == "single":
                cands += [[c] for c in tc]
            elif kind == "pair":
                cands += [[c, c] for c in pairs_in(tc, trump, TRUMP)]
            else:
                for tr in tractors_in(tc, trump, TRUMP, k):
                    cands.append([c for c in tr for _ in (0, 1)])
    else:
        hc = Counter(hs)
        if kind == "single":
            cands = [[c] for c in hc]
        elif kind == "pair":
            ps = pairs_in(hc, trump, s)
            if ps:
                cands = [[c, c] for c in ps]
            else:
                cands = [take(hs, 2, low_key), take(hs, 2, pts_key)]
        else:
            trs = tractors_in(hc, trump, s, k)
            if trs:
                cands = [[c for c in tr for _ in (0, 1)] for tr in trs]
            else:
                ps = pairs_in(hc, trump, s)
                m = min(k, len(ps))
                for pkey in (low_key, pts_key):
                    chosen = sorted(ps, key=pkey)[:m]
                    rest = Counter(hs)
                    for c in chosen:
                        rest[c] -= 2
                    fill = take(expand(rest), n - 2 * m, pkey)
                    cands.append([c for c in chosen for _ in (0, 1)] + fill)
    # dedupe
    seen, out = set(), []
    for c in cands:
        key = tuple(sorted(c))
        if key not in seen:
            seen.add(key)
            out.append(c)
    return out


class Knowledge:
    """Derived per-decision knowledge for a player."""

    def __init__(self, view: View):
        self.v = view
        pub = view.pub
        self.trump = pub.trump
        unseen = Counter()
        total = pub.decks
        for s_cards in self.trump.suit_cards.values():
            for c in s_cards:
                n = total - pub.played[c] - view.hand[c]
                if view.kitty is not None:
                    n -= view.kitty.count(c)
                if n > 0:
                    unseen[c] = n
        self.unseen = unseen
        self.team, self.enemies = self._teams()

    def _teams(self):
        v, pub = self.v, self.v.pub
        P = pub.players
        if pub.all_revealed():
            d = pub.defenders()
            team = d if v.me in d else set(range(P)) - d
        else:
            team = {v.me}
            known = {f for f in pub.friends if f is not None}
            if v.me == pub.declarer or v.me in known:
                team = {pub.declarer} | known
            elif self.is_sure_friend():
                team = {v.me, pub.declarer} | known
        return team, set(range(P)) - team

    def seen_now(self, ci):
        """Copies of called card ci played so far, including earlier in this trick."""
        card = self.v.pub.friend_calls[ci][0]
        return self.v.pub.friend_seen[ci] + sum(cs.count(card) for _, cs in self.v.trick)

    def is_sure_friend(self):
        """True only if the called copy must be ours (e.g. we hold both copies of
        'first A-hearts'). Merely holding one copy is not enough to know."""
        v, pub = self.v, self.v.pub
        for ci, (card, ordinal) in enumerate(pub.friend_calls):
            if pub.friends[ci] is not None:
                continue
            mine = v.hand[card]
            seen = self.seen_now(ci)
            need = ordinal - seen
            others = pub.decks - seen - mine
            if need >= 1 and mine >= need and others < need:
                return True
        return False

    def friend_card_to_play(self):
        v, pub = self.v, self.v.pub
        if v.me == pub.declarer:
            return None
        for ci, (card, ordinal) in enumerate(pub.friend_calls):
            if pub.friends[ci] is None and v.hand[card] > 0 and self.seen_now(ci) + 1 == ordinal:
                return card
        return None

    def is_top(self, cls):
        """No unseen card/pair can beat this format in its own suit."""
        kind, k, s, top = cls
        for c in self.trump.suit_cards[s]:
            if self.trump.order(c) > top:
                need = 1 if kind == "single" else 2
                if self.unseen[c] >= need:
                    return False
        return True

    def ruff_risk(self, s, players):
        """Could any of `players` (enemies) trump suit s?"""
        if s == TRUMP:
            return False
        voids = self.v.pub.voids
        for p in players:
            if s in voids[p] and TRUMP not in voids[p]:
                return True
        # suit nearly exhausted -> likely someone is void
        remaining = sum(self.unseen[c] for c in self.trump.suit_cards[s])
        return remaining < len(players)


# ------------------------------------------------------------ strategies

class GreedyStrategy:
    name = "greedy"

    def __init__(self, rng: random.Random | None = None, bid_threshold=0.28,
                 dump_points_to_partner=True):
        self.rng = rng or random.Random()
        self.bid_threshold = bid_threshold
        self.dump_points_to_partner = dump_points_to_partner

    # ---- bidding
    def choose_bid(self, hand: Counter, trank: int, hand_size: int, force=False):
        opts = []
        for s in SUITS:
            c = f"{s}{trank}"
            if hand[c] > 0:
                ntr = sum(v for x, v in hand.items()
                          if x in JOKERS or int(x[1:]) == trank or x[0] == s)
                opts.append((hand[c], ntr, c))
        for j in JOKERS:
            if hand[j] >= 2:
                ntr = sum(v for x, v in hand.items() if x in JOKERS or int(x[1:]) == trank)
                # no-trump is only attractive with a strong rank/joker holding
                opts.append((hand[j], ntr * 2.5, j))
        if not opts:
            return None
        cnt, ntr, card = max(opts)
        if not force and ntr < self.bid_threshold * hand_size:
            return None
        return (cnt, card)

    # ---- kitty
    def discard(self, hand: Counter, trump: Trump, k: int):
        cards = expand(hand)
        suit_len = Counter(trump.eff(c) for c in cards)
        def key(c):
            s = trump.eff(c)
            short_bonus = -15 if s != TRUMP and suit_len[s] <= 4 else 0
            r = int(c[1:]) if c not in JOKERS else 0
            high = 300 if r == 14 else (60 if r == 13 else 0)  # never bury aces, avoid kings
            return ((s == TRUMP) * 200 + (points(c) > 0) * 40 + (hand[c] >= 2) * 30 + high
                    + trump.order(c) * 2 + short_bonus + suit_len[s])
        return sorted(cards, key=key)[:k]

    # ---- friend
    def call_friend(self, hand: Counter, kitty: list, trump: Trump, n_friends: int, players: int):
        kc = Counter(kitty)
        calls = []
        for r in range(14, 1, -1):
            if r == trump.rank:
                continue
            opts = [f"{s}{r}" for s in SUITS if s != trump.suit
                    and hand[f"{s}{r}"] == 0 and kc[f"{s}{r}"] == 0]
            self.rng.shuffle(opts)
            # prefer a suit we still hold cards in, so we can lead toward the friend
            held = lambda c: sum(v for x, v in hand.items() if v > 0 and trump.eff(x) == c[0])
            opts.sort(key=lambda c: held(c) == 0)
            for c in opts:
                calls.append((c, 1))
                if len(calls) == n_friends:
                    return calls
        # fallback: second copy of a card we hold one of
        for r in range(14, 1, -1):
            for s in SUITS:
                c = f"{s}{r}"
                if r != trump.rank and s != trump.suit and hand[c] == 1 and kc[c] == 0:
                    calls.append((c, 2))
                    if len(calls) == n_friends:
                        return calls
        return calls

    # ---- leading
    def lead(self, view: View):
        kn = Knowledge(view)
        trump = kn.trump
        hand = view.hand
        fc = kn.friend_card_to_play()
        if fc:
            return [fc]
        suits = {trump.eff(c) for c, v in hand.items() if v > 0}
        best = None  # (score, play)
        enemies = kn.enemies
        teammates = kn.team - {view.me}
        n_trump = sum(v for c, v in hand.items() if trump.eff(c) == TRUMP)
        total = sum(hand.values())
        defending = view.me in kn.team and view.pub.declarer in kn.team
        # declarer: lead toward the called card first so the friend can reveal
        if view.me == view.pub.declarer:
            for ci, (card, ordinal) in enumerate(view.pub.friend_calls):
                if view.pub.friends[ci] is None:
                    fs = [c for c, v in hand.items() if v > 0 and trump.eff(c) == card[0]]
                    if fs:
                        return [min(fs, key=lambda c: (points(c) > 0, trump.order(c)))]

        def consider(score, play):
            nonlocal best
            if best is None or score > best[0]:
                best = (score, play)

        for s in suits:
            sc = Counter({c: v for c, v in hand.items() if v > 0 and trump.eff(c) == s})
            risky = kn.ruff_risk(s, enemies)
            trump_pen = -25 if s == TRUMP else 0
            if s == TRUMP and defending and n_trump * 3 >= total:
                trump_pen = 5  # pull trumps when long in trump
            for tr in longest_tractors(sc, trump, s):
                play = [c for c in tr for _ in (0, 1)]
                cls = classify(play, trump)
                if kn.is_top(cls) and not risky:
                    consider(100 + 10 * len(tr) + cards_points(play) + trump_pen, play)
            for c in pairs_in(sc, trump, s):
                cls = ("pair", 1, s, trump.order(c))
                if kn.is_top(cls) and not risky:
                    consider(80 + 2 * points(c) + trump_pen, [c, c])
            for c in sc:
                cls = ("single", 1, s, trump.order(c))
                if kn.is_top(cls) and not risky:
                    consider(60 + points(c) + trump_pen, [c])
            # lead into a partner's void so they can ruff
            if s != TRUMP and teammates:
                if any(s in view.pub.voids[t] and TRUMP not in view.pub.voids[t] for t in teammates) \
                        and not risky:
                    low = min(sc.elements(), key=lambda c: (points(c) > 0, trump.order(c)))
                    consider(50, [low])
        if best:
            return best[1]
        # fallback: low card from shortest non-trump suit, avoiding points & pairs
        cards = expand(hand)
        suit_len = Counter(trump.eff(c) for c in cards)
        def key(c):
            s = trump.eff(c)
            return (s == TRUMP, points(c) > 0, hand[c] >= 2, suit_len[s], trump.order(c))
        return [min(cards, key=key)]

    # ---- following
    def follow(self, view: View):
        kn = Knowledge(view)
        trump = kn.trump
        lead = view.trick[0][1]
        lcls = classify(lead, trump)
        cands = follow_candidates(view.hand, lead, trump)
        if len(cands) == 1:
            return cands[0]

        # current best
        best_i = 0
        for i in range(1, len(view.trick)):
            if beats(view.trick[i][1], view.trick[best_i][1], trump, lcls):
                best_i = i
        winner, win_play = view.trick[best_i]
        trick_pts = sum(cards_points(cs) for _, cs in view.trick)
        pos = len(view.trick)
        remaining = view.order[pos + 1:]
        rem_enemies = [p for p in remaining if p in kn.enemies]

        fc = kn.friend_card_to_play()
        if fc:
            for c in cands:
                if fc in c:
                    return c

        def cost(play):
            return sum(30 * (trump.eff(c) == TRUMP) + trump.order(c) for c in play)

        def secure(play):
            if not rem_enemies:
                return True
            cls = classify(play, trump)
            if cls is None:
                return False
            if cls[2] == TRUMP and lcls[2] != TRUMP:
                # a ruff is safe if nobody left can over-ruff, or it's the top trump
                return (not kn.ruff_risk(lcls[2], rem_enemies)) or kn.is_top(cls)
            if not kn.is_top(cls):
                return False
            if cls[2] != TRUMP and kn.ruff_risk(lcls[2], rem_enemies):
                return False
            return True

        if winner in kn.team:
            if secure(win_play) and self.dump_points_to_partner:
                return max(cands, key=lambda p: (cards_points(p), -cost(p)))
            # partner may be overtaken: can I make it safe?
            safe_wins = [p for p in cands if beats(p, win_play, trump, lcls) and secure(p)]
            if safe_wins and trick_pts > 0:
                return min(safe_wins, key=cost)
            return min(cands, key=lambda p: (cards_points(p), cost(p)))

        wins = [p for p in cands if beats(p, win_play, trump, lcls)]
        if wins:
            # prefer secure wins, then cheapest
            sec = [p for p in wins if secure(p)]
            pick = min(sec or wins, key=lambda p: (cost(p) - 3 * cards_points(p)))
            total = trick_pts + cards_points(pick)
            if sec and (total > 0 or cost(pick) < 30 * len(pick)):
                return pick
            if not sec and total >= 10:
                return pick
        return min(cands, key=lambda p: (cards_points(p), cost(p)))


class RandomStrategy(GreedyStrategy):
    """Baseline: random legal plays (keeps greedy bidding/kitty/friend logic)."""
    name = "random"

    def lead(self, view: View):
        trump = view.pub.trump
        cards = expand(view.hand)
        c = self.rng.choice(cards)
        if view.hand[c] >= 2 and self.rng.random() < 0.5:
            return [c, c]
        return [c]

    def follow(self, view: View):
        return self.rng.choice(follow_candidates(view.hand, view.trick[0][1], view.pub.trump))


class VoidKittyStrategy(GreedyStrategy):
    """Greedy play, but the declarer buries whole short suits (points included)
    to create voids, like a more aggressive human player."""
    name = "greedy-voidkitty"

    def discard(self, hand: Counter, trump: Trump, k: int):
        cards = expand(hand)
        suit_len = Counter(trump.eff(c) for c in cards)
        def key(c):
            s = trump.eff(c)
            r = int(c[1:]) if c not in JOKERS else 0
            return ((s == TRUMP) * 1000 + suit_len[s] * 20 + (hand[c] >= 2) * 15
                    + (r == 14) * 500 + (r == 13) * 40 + trump.order(c))
        return sorted(cards, key=key)[:k]


STRATEGIES = {"greedy": GreedyStrategy, "greedy-voidkitty": VoidKittyStrategy, "random": RandomStrategy}
