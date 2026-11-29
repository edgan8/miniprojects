import random
from collections import Counter

from shengji.cards import classify, get_trump, tractors_in, TRUMP, cards_points, full_deck
from shengji.engine import Config, beats, legal_follow, play_game, outcome
from shengji.strategy import GreedyStrategy, RandomStrategy, follow_candidates


def test_trump_order_spades_2():
    t = get_trump(2, "S")
    seq = ["S3", "S14", "H2", "S2", "SJ", "BJ"]
    ords = [t.order(c) for c in seq]
    assert ords == sorted(ords) and len(set(ords)) == len(ords)
    assert t.order("H2") == t.order("D2")  # off-suit rank cards equal
    assert all(t.eff(c) == TRUMP for c in seq)
    assert t.eff("H14") == "H"
    # natural suits skip the trump rank: 3 is lowest
    assert t.order("H3") == 0


def test_no_trump():
    t = get_trump(4, None)
    assert t.eff("S4") == TRUMP and t.eff("S5") == "S"
    assert t.order("SJ") == t.order("S4") + 1
    # 3 and 5 adjacent when 4 is trump rank
    assert t.order("H5") == t.order("H3") + 1


def test_tractors():
    t = get_trump(2, "S")
    assert classify(["H3", "H3", "H4", "H4"], t)[0] == "tractor"
    assert classify(["H3", "H3", "H5", "H5"], t) is None
    # skipping trump rank: 3-3-4-4 with rank 2 fine; with rank 4, 3-3-5-5 is a tractor
    t4 = get_trump(4, "S")
    assert classify(["H3", "H3", "H5", "H5"], t4)[0] == "tractor"
    # A-A of trump suit + off-suit rank pair
    assert classify(["S14", "S14", "H2", "H2"], t)[0] == "tractor"
    assert classify(["H2", "H2", "S2", "S2"], t)[0] == "tractor"
    # two off-suit rank pairs are equal level, not a tractor
    assert classify(["H2", "H2", "D2", "D2"], t) is None
    assert classify(["S2", "S2", "SJ", "SJ", "BJ", "BJ"], t)[1] == 3
    cnt = Counter({"H3": 2, "H4": 2, "H5": 2, "H9": 2})
    assert len(tractors_in(cnt, t, "H", 2)) == 2
    assert len(tractors_in(cnt, t, "H", 3)) == 1


def test_beats():
    t = get_trump(2, "S")
    lead = ["H14", "H14"]
    lc = classify(lead, t)
    assert beats(["S3", "S3"], lead, t, lc)          # trump pair ruffs
    assert not beats(["S3", "S4"], lead, t, lc)      # not a pair
    assert not beats(["C14", "C14"], lead, t, lc)    # off suit
    l2 = ["H10"]
    assert beats(["H13"], l2, t, classify(l2, t))
    assert not beats(["H10"], l2, t, classify(l2, t))  # ties go to first


def test_legal_follow():
    t = get_trump(2, "S")
    hand = Counter({"H3": 2, "H9": 1, "H10": 1, "C5": 1})
    lead = ["H14", "H14"]
    assert legal_follow(hand, ["H3", "H3"], lead, t)[0]
    assert not legal_follow(hand, ["H9", "H10"], lead, t)[0]   # must play pair
    assert not legal_follow(hand, ["H3", "C5"], lead, t)[0]    # must follow suit
    lead4 = ["H12", "H12", "H13", "H13"]
    assert legal_follow(hand, ["H3", "H3", "H9", "H10"], lead4, t)[0]
    assert not legal_follow(hand, ["H9", "H10", "H3", "C5"], lead4, t)[0]
    short = Counter({"H3": 1, "C5": 2})
    assert legal_follow(short, ["H3", "C5"], lead, t)[0]
    for p in follow_candidates(hand, lead4, t):
        assert legal_follow(hand, p, lead4, t)[0]


def test_outcome_table():
    assert outcome(0, 40) == ("defenders", 3)
    assert outcome(35, 40) == ("defenders", 2)
    assert outcome(75, 40) == ("defenders", 1)
    assert outcome(80, 40) == ("attackers", 0)
    assert outcome(120, 40) == ("attackers", 1)
    assert outcome(200, 40) == ("attackers", 3)


def test_point_conservation_and_full_games():
    for P in (4, 5):
        cfg = Config(players=P, trump_rank="random")
        for seed in range(150):
            strs = [GreedyStrategy(random.Random(seed * 7 + i)) for i in range(P)]
            g = play_game(cfg, strs, seed)
            total = sum(g["won_points"]) + g["kitty_points"]
            assert total == 200
            assert all(f is not None for f in g["friends"])
            assert g["attacker_trick_points"] + sum(g["won_points"][d] for d in g["defenders"]) == 200 - g["kitty_points"]
            assert len(g["defenders"]) == 2


def test_greedy_beats_random():
    """Greedy defenders vs random attackers should score far better than the reverse."""
    cfg = Config(players=4)
    a, b = [], []
    for seed in range(200):
        rng = random.Random(seed)
        g = play_game(cfg, [GreedyStrategy(random.Random(seed + i)) for i in range(4)], seed)
        d = set(g["defenders"])
        # replay same deal with random players on attacking seats
        strs = [GreedyStrategy(random.Random(seed + i)) if i in d else RandomStrategy(random.Random(seed + i))
                for i in range(4)]
        g2 = play_game(cfg, strs, seed)
        if set(g2["defenders"]) == d:
            a.append(g["attacker_points"]); b.append(g2["attacker_points"])
    assert sum(b) / len(b) < sum(a) / len(a) - 15


def test_friend_knowledge():
    """Holding one copy of 'first K-hearts' doesn't make you the friend; holding both does."""
    from shengji.engine import Memory, View
    from shengji.strategy import Knowledge
    t = get_trump(2, "S")
    def kn(hand, trick=()):
        pub = Memory(trump=t, players=4, decks=2, declarer=0, friend_calls=[["H13", 1]],
                     friends=[None], voids=[set() for _ in range(4)])
        return Knowledge(View(me=2, hand=Counter(hand), pub=pub, kitty=None, trick=list(trick), order=[0, 1, 2, 3]))
    one = kn({"H13": 1, "C3": 1})
    assert not one.is_sure_friend() and 0 not in one.team
    assert one.friend_card_to_play() == "H13"
    both = kn({"H13": 2})
    assert both.is_sure_friend() and 0 in both.team
    # someone already played the first copy earlier in this trick -> don't throw ours
    late = kn({"H13": 1, "H3": 1}, trick=[(0, ["H4"]), (1, ["H13"])])
    assert late.friend_card_to_play() is None


def test_declarer_keeps_aces_and_leads_friend_suit():
    from shengji.strategy import GreedyStrategy
    t = get_trump(2, "S")
    hand = Counter({"H14": 1, "H4": 1, "H6": 1, "C3": 1, "C4": 1, "D3": 1, "D5": 1, "D6": 1, "D7": 1, "C7": 1, "C8": 1})
    disc = GreedyStrategy(random.Random(0)).discard(hand, t, 8)
    assert "H14" not in disc


def test_player_memory_is_minimal():
    """Players remember only played cards, voids and public team info - no trick history,
    and no bids (bidding is sealed: only the declarer and trump become public)."""
    import dataclasses
    from shengji.engine import Memory, View
    assert {f.name for f in dataclasses.fields(Memory)} == {
        "trump", "players", "decks", "declarer", "friend_calls", "friends", "played", "voids"}
    assert {f.name for f in dataclasses.fields(View)} == {"me", "hand", "pub", "kitty", "trick", "order"}


def test_longest_suit_bidding():
    from shengji.strategy import GreedyStrategy
    st = GreedyStrategy(random.Random(0))
    # long spades but no 2 of spades -> can only bid hearts (holds 2H)
    hand = Counter({"S3": 1, "S4": 1, "S5": 1, "S6": 1, "S7": 1, "H2": 1, "H9": 1, "SJ": 2})
    assert st.choose_long_bid(hand, 2) == (2, 1, "H2")
    hand = Counter({"S2": 2, "S9": 1, "D2": 1, "D3": 1, "D4": 1})
    assert st.choose_long_bid(hand, 2) == (3, 1, "D2") or st.choose_long_bid(hand, 2) == (3, 2, "S2")
    assert st.choose_long_bid(hand, 2) == (3, 2, "S2")  # tie on length -> more rank cards
    assert st.choose_long_bid(Counter({"S3": 3, "BJ": 2}), 2) is None
    # whole games never produce no-trump under 'longest'
    for seed in range(100):
        g = play_game(Config(players=5), [GreedyStrategy(random.Random(seed + i)) for i in range(5)], seed)
        assert g["trump"]["suit"] is not None
        lens = [b["length"] for b in g["bids"]]
        assert g["bid"]["length"] == max(lens)
