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
        return self.v.pub.played[card] + sum(cs.count(card) for _, cs in self.v.trick)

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

    def ruff_risk(self, s, players, n=1):
        """Could any of `players` (opponents) trump a lead of n cards in suit s?
        True if one has shown out of s, or if the unseen cards of s, spread
        evenly over the unseen cards (other hands + kitty), give each player
        fewer than n of them."""
        if s == TRUMP or not players:
            return False
        voids = self.v.pub.voids
        for p in players:
            if s in voids[p] and TRUMP not in voids[p]:
                return True
        unseen_s = sum(self.unseen[c] for c in self.trump.suit_cards[s])
        total = sum(self.unseen.values())
        per_hand = sum(self.v.hand.values())
        return total == 0 or unseen_s * per_hand / total < n


# ------------------------------------------------------------ strategies

class GreedyStrategy:
    name = "greedy"

    def __init__(self, rng: random.Random | None = None, dump_points_to_partner=True):
        self.rng = rng or random.Random()
        self.dump_points_to_partner = dump_points_to_partner

    # ---- bidding
    def choose_bid(self, hand: Counter, trank: int):
        """Bid the longest suit in which we hold a trump-rank card.
        Returns (suit length, # rank cards of that suit, rank card) or None."""
        opts = []
        for s in SUITS:
            c = f"{s}{trank}"
            if hand[c] > 0:
                length = sum(v for x, v in hand.items() if x not in JOKERS and x[0] == s)
                opts.append((length, hand[c], c))
        return max(opts) if opts else None

    # ---- kitty
    def discard(self, hand: Counter, trump: Trump, k: int):
        """Bury the weakest cards: non-trump before trump, non-point before point
        cards, then lowest rank first."""
        cards = expand(hand)
        return sorted(cards, key=lambda c: (trump.eff(c) == TRUMP, points(c) > 0, trump.order(c)))[:k]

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
    #
    # Rules, first match wins:
    #   1. friend holder (before reveal): lead the called card
    #   2. declarer (before reveal): lead low in the called suit, toward the friend
    #   3. lead from strength: a sure winner (top tractor > top pair > top single)
    #      in a non-trump suit no opponent is likely to trump, or a trump winner
    #      when the declarer's side is long in trump (pulling trumps)
    #   4. lead low into a suit a partner is void in, so they can trump it
    #   5. a sure trump winner (nothing above applies)
    #   6. otherwise lose cheaply: lowest non-trump, non-point card
    def lead(self, view: View):
        play, why = self._lead(view)
        self.reason = why
        return play

    def _lead(self, view: View):
        kn = Knowledge(view)
        trump = kn.trump
        hand = view.hand
        pub = view.pub
        fc = kn.friend_card_to_play()
        if fc:
            return [fc], "reveal: lead the called card"
        if view.me == pub.declarer:
            for ci, (card, ordinal) in enumerate(pub.friend_calls):
                if pub.friends[ci] is None:
                    fs = [c for c, v in hand.items() if v > 0 and trump.eff(c) == card[0]]
                    if fs:
                        return [min(fs, key=lambda c: (points(c) > 0, trump.order(c)))], \
                            "lead low toward the called card"

        suits = sorted({trump.eff(c) for c, v in hand.items() if v > 0})  # sorted: deterministic tie-breaks
        enemies = kn.enemies
        teammates = kn.team - {view.me}
        n_trump = sum(v for c, v in hand.items() if trump.eff(c) == TRUMP)
        total = sum(hand.values())
        pulling = pub.declarer in kn.team and n_trump * 3 >= total

        # score = (tier, strength): tier 3 = sure winner (non-trump, or trump while pulling trumps),
        # tier 2 = lead into a partner's void, tier 1 = sure trump winner when nothing else applies
        best = None  # (score, play, why)
        def consider(score, play, why):
            nonlocal best
            if best is None or score > best[0]:
                best = (score, play, why)

        for s in suits:
            sc = Counter({c: v for c, v in hand.items() if v > 0 and trump.eff(c) == s})
            risk = lambda n: s != TRUMP and kn.ruff_risk(s, enemies, n)
            if s != TRUMP:
                tier, tag = 3, "lead a sure winner"
            elif pulling:
                tier, tag = 3, "pull trumps with a sure winner"
            else:
                tier, tag = 1, "lead a sure trump winner (nothing else applies)"
            # strength within a tier: tractor > pair > single, then points; pulling trumps wins ties
            bonus = 5 if s == TRUMP and pulling else 0
            for tr in longest_tractors(sc, trump, s):
                play = [c for c in tr for _ in (0, 1)]
                if kn.is_top(classify(play, trump)) and not risk(len(play)):
                    consider((tier, 300 + 10 * len(tr) + bonus), play, tag + " (tractor)")
            for c in pairs_in(sc, trump, s):
                if kn.is_top(("pair", 1, s, trump.order(c))) and not risk(2):
                    consider((tier, 200 + points(c) + bonus), [c, c], tag + " (pair)")
            for c in sc:
                if kn.is_top(("single", 1, s, trump.order(c))) and not risk(1):
                    consider((tier, 100 + points(c) + bonus), [c], tag)
            if s != TRUMP and not risk(1) and any(s in pub.voids[t] and TRUMP not in pub.voids[t] for t in teammates):
                low = min(sc.elements(), key=lambda c: (points(c) > 0, trump.order(c)))
                consider((2, 0), [low], "lead low into a partner's void")
        if best:
            return best[1], best[2]
        cards = expand(hand)
        low = min(cards, key=lambda c: (trump.eff(c) == TRUMP, points(c) > 0, hand[c] >= 2, trump.order(c)))
        return [low], "no sure winner: lead low"

    # ---- following
    #
    # "safe" = no opponent still to play can beat it (it's the top remaining
    # card/pair/tractor and nobody left has shown out of the suit, or only
    # partners are left to play).
    # Rules, first match wins:
    #   1. friend holder (before reveal): play the called card if legal
    #   2. partner winning safely: add points (most points, cheapest cards)
    #   3. a safe win is available and (trick has points, or it costs no trump):
    #      take it, capturing points with it where possible
    #   4. an unsafe win is available and >=10 points are already on the table:
    #      contest with the cheapest point-free winner
    #   5. otherwise play low: fewest points, cheapest cards
    def follow(self, view: View):
        play, why = self._follow(view)
        self.reason = why
        return play

    def _follow(self, view: View):
        kn = Knowledge(view)
        trump = kn.trump
        lead = view.trick[0][1]
        lcls = classify(lead, trump)
        cands = follow_candidates(view.hand, lead, trump)
        if len(cands) == 1:
            return cands[0], "forced"

        best_i = 0
        for i in range(1, len(view.trick)):
            if beats(view.trick[i][1], view.trick[best_i][1], trump, lcls):
                best_i = i
        winner, win_play = view.trick[best_i]
        trick_pts = sum(cards_points(cs) for _, cs in view.trick)
        remaining = view.order[len(view.trick) + 1:]
        rem_enemies = [p for p in remaining if p in kn.enemies]

        fc = kn.friend_card_to_play()
        if fc:
            for c in cands:
                if fc in c:
                    return c, "reveal: play the called card"

        def cost(play):
            return sum(30 * (trump.eff(c) == TRUMP) + trump.order(c) for c in play)

        def safe(play):
            if not rem_enemies:
                return True
            cls = classify(play, trump)
            if cls is None:
                return False
            if cls[2] == TRUMP and lcls[2] != TRUMP:
                # a ruff is safe if nobody left can over-ruff, or it's the top trump
                return (not kn.ruff_risk(lcls[2], rem_enemies, len(lead))) or kn.is_top(cls)
            return kn.is_top(cls) and not kn.ruff_risk(lcls[2], rem_enemies, len(lead))

        def low():
            return min(cands, key=lambda p: (cards_points(p), cost(p)))

        only_partners = "only partners left to play" if not rem_enemies else "no opponent left can beat it"
        if winner in kn.team and winner != view.me:
            if safe(win_play) and self.dump_points_to_partner:
                pick = max(cands, key=lambda p: (cards_points(p), -cost(p)))
                return pick, f"partner P{winner} wins safely: add points"
        wins = [p for p in cands if beats(p, win_play, trump, lcls)]
        safe_wins = [p for p in wins if safe(p)]
        if safe_wins:
            pick = min(safe_wins, key=lambda p: cost(p) - 3 * cards_points(p))
            uses_trump = any(trump.eff(c) == TRUMP for c in pick) and lcls[2] != TRUMP
            if trick_pts + cards_points(pick) > 0 or not uses_trump:
                if winner in kn.team and trick_pts == 0 and cards_points(pick) == 0:
                    pass  # partner is winning a pointless trick: don't waste a card
                else:
                    return pick, f"safe win ({only_partners})"
        if winner not in kn.team and wins and trick_pts >= 10:
            pick = min(wins, key=lambda p: (cards_points(p), cost(p)))
            return pick, f"contest {trick_pts} pts with a cheap winner (not safe)"
        if winner in kn.team:
            return low(), f"partner P{winner} winning but not safe: give fewest points"
        return low(), "can't win safely: give fewest points"


class RandomStrategy(GreedyStrategy):
    """Baseline: random legal plays (keeps greedy bidding/kitty/friend logic)."""
    name = "random"

    reason = "random play"

    def lead(self, view: View):
        cards = expand(view.hand)
        c = self.rng.choice(cards)
        if view.hand[c] >= 2 and self.rng.random() < 0.5:
            return [c, c]
        return [c]

    def follow(self, view: View):
        return self.rng.choice(follow_candidates(view.hand, view.trick[0][1], view.pub.trump))


STRATEGIES = {"greedy": GreedyStrategy, "random": RandomStrategy}


# Stable rule codes for the reason strings above (used for audit statistics).
# Order matters: first matching prefix wins.
RULE_PREFIXES = [
    ("lead.reveal", "reveal: lead the called card"),
    ("lead.toward_friend", "lead low toward the called card"),
    ("lead.sure_winner", "lead a sure winner"),
    ("lead.trump_winner", "lead a sure trump winner"),
    ("lead.pull_trumps", "pull trumps with a sure winner"),
    ("lead.partner_void", "lead low into a partner's void"),
    ("lead.low", "no sure winner: lead low"),
    ("follow.forced", "forced"),
    ("follow.reveal", "reveal: play the called card"),
    ("follow.feed_partner", "partner P"),          # "... wins safely: add points" (checked below)
    ("follow.safe_win", "safe win"),
    ("follow.contest", "contest "),
    ("follow.low", "can't win safely"),
]


def rule_code(why: str | None):
    if not why:
        return None
    if why.startswith("partner P"):
        return "follow.feed_partner" if "add points" in why else "follow.partner_unsafe_low"
    for code, prefix in RULE_PREFIXES:
        if why.startswith(prefix):
            return code
    return None
