import math
import os
import random
import sys
import time
from collections import Counter
from typing import Iterable

from poker.action import Action
from poker.card import Card, Rank, Suit
from poker.game_state import GameState
from poker.player import Blind, Player

# ---------------------------------------------------------------------- Chen formula

# Rank order low -> high, taken from the enum definition order (TWO ... ACE)
_RANK_INDEX = {rank: i for i, rank in enumerate(Rank)}

_HIGH_CARD_POINTS = {
    Rank.ACE: 10.0,
    Rank.KING: 8.0,
    Rank.QUEEN: 7.0,
    Rank.JACK: 6.0,
    Rank.TEN: 5.0,
    Rank.NINE: 4.5,
    Rank.EIGHT: 4.0,
    Rank.SEVEN: 3.5,
    Rank.SIX: 3.0,
    Rank.FIVE: 2.5,
    Rank.FOUR: 2.0,
    Rank.THREE: 1.5,
    Rank.TWO: 1.0,
}

# Points removed for the gap between the two cards (0 gap = connected)
_GAP_PENALTY = {0: 0, 1: 1, 2: 2, 3: 4}
_BIG_GAP_PENALTY = 5


def chen_score(hole_cards: Iterable[Card]) -> int:
    """Bill Chen's preflop hand score, rounded up to a whole number.

    AA is 20, KK is 16, AKs is 12, 72o is -1.
    """
    cards = list(hole_cards)
    if len(cards) != 2:
        raise ValueError(f"Expected exactly 2 hole cards, but got {len(cards)}")

    high, low = sorted(cards, key=lambda c: _RANK_INDEX[c.rank], reverse=True)
    score = _HIGH_CARD_POINTS[high.rank]

    # Pairs: double the card's points, with a minimum of 5
    if high.rank is low.rank:
        return math.ceil(max(score * 2, 5.0))

    if high.suit is low.suit:
        score += 2

    gap = _RANK_INDEX[high.rank] - _RANK_INDEX[low.rank] - 1
    score -= _GAP_PENALTY.get(gap, _BIG_GAP_PENALTY)

    # Straight bonus: connected or one-gap hands where both cards are below a queen
    if gap <= 1 and _RANK_INDEX[high.rank] < _RANK_INDEX[Rank.QUEEN]:
        score += 1

    # Every score is a multiple of 0.5, so ceil is "round half up"
    return math.ceil(score)


# ------------------------------------------------------- Hand evaluation and equity

_RANK_VALUE = {rank: i + 2 for i, rank in enumerate(Rank)}  # TWO = 2 ... ACE = 14
_FULL_DECK = [Card(rank, suit) for rank in Rank for suit in Suit]


def _straight_high(values: Iterable[int]) -> int | None:
    """Highest card of the best straight in these rank values, or None."""
    present = set(values)
    if 14 in present:
        present.add(1)  # The ace can play low (A-2-3-4-5)

    for high in range(14, 4, -1):
        if all(v in present for v in range(high - 4, high + 1)):
            return high

    return None


def evaluate_hand(cards: Iterable[Card]) -> tuple:
    """Scores the best 5-card hand in 5 to 7 cards. Higher tuples beat lower ones.

    The first number is the category: 0 high card, 1 pair, 2 two pair, 3 trips,
    4 straight, 5 flush, 6 full house, 7 quads, 8 straight flush.
    """
    cards = list(cards)
    values = [_RANK_VALUE[c.rank] for c in cards]

    by_suit: dict[Suit, list[int]] = {}
    for card in cards:
        by_suit.setdefault(card.suit, []).append(_RANK_VALUE[card.rank])
    flush = next((sorted(v, reverse=True) for v in by_suit.values() if len(v) >= 5), None)

    if flush:
        high = _straight_high(flush)
        if high:
            return (8, high)

    counts = Counter(values)
    groups = sorted(counts.items(), key=lambda item: (item[1], item[0]), reverse=True)
    top_value, top_count = groups[0]
    second_count = groups[1][1] if len(groups) > 1 else 0

    if top_count == 4:
        kicker = max(v for v in values if v != top_value)
        return (7, top_value, kicker)

    if top_count == 3 and second_count >= 2:
        return (6, top_value, groups[1][0])

    if flush:
        return (5, *flush[:5])

    high = _straight_high(values)
    if high:
        return (4, high)

    if top_count == 3:
        kickers = sorted((v for v in values if v != top_value), reverse=True)[:2]
        return (3, top_value, *kickers)

    if top_count == 2 and second_count == 2:
        pairs = sorted((v for v, n in counts.items() if n == 2), reverse=True)[:2]
        kicker = max(v for v in values if v not in pairs)
        return (2, *pairs, kicker)

    if top_count == 2:
        kickers = sorted((v for v in values if v != top_value), reverse=True)[:3]
        return (1, top_value, *kickers)

    return (0, *sorted(values, reverse=True)[:5])


def count_outs(hole_cards: Iterable[Card], community_cards: Iterable[Card]) -> int:
    """Rough number of cards that complete a flush or straight draw (flop and turn only).

    Only draws that use at least one of our hole cards count. Returns 0 if we
    already hold a straight or better.
    """
    hole = list(hole_cards)
    board = list(community_cards)
    if len(board) not in (3, 4):
        return 0

    cards = hole + board
    if evaluate_hand(cards)[0] >= 4:
        return 0

    values = [_RANK_VALUE[c.rank] for c in cards]
    board_values = [_RANK_VALUE[c.rank] for c in board]

    outs = 0

    for suit, n in Counter(c.suit for c in cards).items():
        if n == 4 and any(c.suit is suit for c in hole):
            outs += 9

    present = set(values)
    for v in range(2, 15):
        if v in present:
            continue
        if _straight_high(values + [v]) is not None and _straight_high(board_values + [v]) is None:
            outs += 4

    return min(outs, 15)


def _bias_opponents(drawn: list, deck: list, missing: int, min_chens: list[float], rng) -> None:
    """Re-deals the hole cards of opponents who must hold a stronger-than-random hand.

    Rejection sampling: tries a handful of fresh pairs and keeps the first one that
    clears the opponent's minimum Chen score. If none does, the original deal stays.
    """
    used = set(drawn)

    for i, min_chen in enumerate(min_chens):
        if min_chen <= 0:
            continue

        start = missing + 2 * i
        current = drawn[start:start + 2]
        if hand_score(current) >= min_chen:
            continue

        for _ in range(20):
            pair = rng.sample(deck, 2)
            if pair[0] in used or pair[1] in used:
                continue
            if hand_score(pair) >= min_chen:
                used.difference_update(current)
                used.update(pair)
                drawn[start:start + 2] = pair
                break


# Wall-clock budget: every decision has to come in well under the 1 second limit, even on a slow machine
_DEADLINE = [float("inf")]
_MIN_SAMPLES = 40


def estimate_equity(
    hole_cards: Iterable[Card],
    community_cards: Iterable[Card],
    n_opponents: int,
    samples: int = 1000,
    rng=None,
    opponent_min_chen: list[float] | None = None,
) -> float:
    """Monte Carlo estimate of our chance of winning the pot (ties count as a share).

    Deals the rest of the board and hands to every opponent, `samples` times.
    `opponent_min_chen` (one entry per opponent, 0 = any hand) restricts that
    opponent to hands scoring at least that on the Chen scale.
    """
    rng = rng if rng is not None else random

    hole = list(hole_cards)
    board = list(community_cards)
    known = set(hole) | set(board)
    deck = [card for card in _FULL_DECK if card not in known]

    missing = 5 - len(board)
    n_opponents = max(1, min(n_opponents, (len(deck) - missing) // 2))

    min_chens = list(opponent_min_chen or [])[:n_opponents]
    min_chens += [0.0] * (n_opponents - len(min_chens))
    ranged = any(m > 0 for m in min_chens)

    wins = 0.0
    done = 0
    for _ in range(samples):
        if done >= _MIN_SAMPLES and done % 20 == 0 and time.perf_counter() > _DEADLINE[0]:
            break
        done += 1
        drawn = rng.sample(deck, missing + 2 * n_opponents)
        if ranged:
            _bias_opponents(drawn, deck, missing, min_chens, rng)

        full_board = board + drawn[:missing]
        mine = evaluate_hand(hole + full_board)

        best = None
        ties = 0
        for i in range(n_opponents):
            start = missing + 2 * i
            theirs = evaluate_hand(drawn[start:start + 2] + full_board)
            if best is None or theirs > best:
                best, ties = theirs, 1
            elif theirs == best:
                ties += 1

        if mine > best:
            wins += 1
        elif mine == best:
            wins += 1 / (ties + 1)

    return wins / max(1, done)


def _build_chen_table() -> list[int]:
    deck = _FULL_DECK
    scores = []
    for i in range(len(deck)):
        for j in range(i + 1, len(deck)):
            scores.append(chen_score((deck[i], deck[j])))
    scores.sort(reverse=True)
    return scores


_CHEN_TABLE = _build_chen_table()


# --------------------------------------------------------------- Hand strength scale
#
# The Chen formula is a rough rule of thumb: it has only ~30 distinct scores for 169 hand types, so very different hands tie.
# Instead every starting hand is ranked by how often it actually wins against a random hand (heads-up, all the way to the
# river, ties split; 80,000 simulated deals each). The ranking is then put on a scale in the same units the bot's thresholds
# were tuned in (AA = 20 ... 72o = -1), so "the top 12% of hands" means exactly the best 12% of the 1326 combinations.

_EQUITY_VS_RANDOM = {
    "AA": 0.853, "KK": 0.824, "QQ": 0.797, "JJ": 0.776, "TT": 0.749,
    "99": 0.719, "88": 0.690, "AKs": 0.671, "77": 0.662, "AQs": 0.661,
    "AKo": 0.653, "AJs": 0.652, "ATs": 0.647, "AQo": 0.646, "AJo": 0.637,
    "KQs": 0.632, "66": 0.631, "ATo": 0.629, "A9s": 0.626, "KJs": 0.626,
    "A8s": 0.620, "KTs": 0.618, "KQo": 0.615, "A9o": 0.609, "KJo": 0.608,
    "A7s": 0.607, "55": 0.606, "QJs": 0.602, "A8o": 0.601, "A6s": 0.600,
    "K9s": 0.600, "KTo": 0.600, "A5s": 0.599, "QTs": 0.594, "A4s": 0.589,
    "A7o": 0.587, "K8s": 0.584, "QJo": 0.582, "A3s": 0.582, "K9o": 0.578,
    "A6o": 0.577, "Q9s": 0.577, "A5o": 0.576, "JTs": 0.576, "K7s": 0.575,
    "QTo": 0.574, "A2s": 0.574, "A4o": 0.569, "44": 0.569, "K6s": 0.568,
    "Q8s": 0.562, "K8o": 0.562, "A3o": 0.558, "Q9o": 0.557, "JTo": 0.556,
    "K5s": 0.556, "J9s": 0.555, "K7o": 0.551, "A2o": 0.550, "K4s": 0.548,
    "Q7s": 0.543, "T9s": 0.542, "K6o": 0.540, "K3s": 0.540, "Q8o": 0.540,
    "J8s": 0.538, "33": 0.538, "Q6s": 0.535, "K2s": 0.534, "K5o": 0.533,
    "J9o": 0.532, "Q5s": 0.530, "J7s": 0.524, "Q7o": 0.522, "T8s": 0.522,
    "K4o": 0.520, "Q4s": 0.519, "J8o": 0.517, "T9o": 0.514, "K3o": 0.513,
    "Q6o": 0.512, "Q3s": 0.509, "K2o": 0.509, "T7s": 0.508, "98s": 0.507,
    "J6s": 0.506, "22": 0.504, "Q5o": 0.500, "Q2s": 0.499, "J5s": 0.499,
    "J7o": 0.498, "T8o": 0.497, "Q4o": 0.491, "97s": 0.491, "J4s": 0.489,
    "T6s": 0.487, "J3s": 0.482, "Q3o": 0.482, "98o": 0.481, "87s": 0.478,
    "T7o": 0.478, "J6o": 0.477, "Q2o": 0.475, "96s": 0.474, "J2s": 0.473,
    "J5o": 0.472, "T5s": 0.471, "T4s": 0.469, "97o": 0.465, "T6o": 0.462,
    "J4o": 0.460, "86s": 0.459, "95s": 0.456, "76s": 0.456, "T3s": 0.456,
    "J3o": 0.454, "87o": 0.452, "T2s": 0.447, "96o": 0.445, "85s": 0.443,
    "T5o": 0.441, "J2o": 0.440, "94s": 0.440, "75s": 0.437, "T4o": 0.436,
    "65s": 0.433, "86o": 0.432, "93s": 0.431, "95o": 0.428, "84s": 0.427,
    "T3o": 0.427, "92s": 0.426, "76o": 0.425, "74s": 0.419, "64s": 0.416,
    "54s": 0.415, "T2o": 0.413, "85o": 0.412, "83s": 0.411, "94o": 0.408,
    "82s": 0.404, "75o": 0.404, "93o": 0.400, "73s": 0.400, "65o": 0.399,
    "53s": 0.399, "84o": 0.394, "63s": 0.393, "92o": 0.392, "43s": 0.387,
    "54o": 0.385, "74o": 0.383, "72s": 0.381, "52s": 0.379, "83o": 0.377,
    "64o": 0.377, "62s": 0.377, "82o": 0.368, "42s": 0.366, "73o": 0.365,
    "63o": 0.362, "32s": 0.361, "53o": 0.361, "43o": 0.351, "72o": 0.349,
    "52o": 0.346, "62o": 0.340, "42o": 0.333, "32o": 0.325,
}

_RANK_CHAR = {
    Rank.ACE: "A", Rank.KING: "K", Rank.QUEEN: "Q", Rank.JACK: "J", Rank.TEN: "T", Rank.NINE: "9", Rank.EIGHT: "8",
    Rank.SEVEN: "7", Rank.SIX: "6", Rank.FIVE: "5", Rank.FOUR: "4", Rank.THREE: "3", Rank.TWO: "2",
}


def _combos(key: str) -> int:
    return 6 if len(key) == 2 else (4 if key[2] == "s" else 12)


def _scale_at(position: float) -> float:
    """The scale value `position` hands down the 1326-combo ranking (0 = the best hand), blending neighbouring steps."""
    top = len(_CHEN_TABLE) - 1
    position = max(0.0, min(float(top), position))
    low = int(position)
    high = min(top, low + 1)
    return _CHEN_TABLE[low] + (_CHEN_TABLE[high] - _CHEN_TABLE[low]) * (position - low)


def _build_hand_scores() -> dict[str, float]:
    scores = {}
    seen = 0
    for key, _ in sorted(_EQUITY_VS_RANDOM.items(), key=lambda item: -item[1]):
        width = _combos(key)
        scores[key] = _scale_at(seen + (width - 1) / 2)  # The middle of this hand's block of combinations
        seen += width
    return scores


_HAND_SCORES = _build_hand_scores()


def hand_score(hole_cards: Iterable[Card]) -> float:
    """How strong a starting hand is, on the Chen-sized scale but ranked by real win rate (AA = 20 ... 32o about -1)."""
    first, second = hole_cards
    if _RANK_INDEX[first.rank] < _RANK_INDEX[second.rank]:
        first, second = second, first
    key = _RANK_CHAR[first.rank] + _RANK_CHAR[second.rank]
    if first.rank is not second.rank:
        key += "s" if first.suit is second.suit else "o"
    return _HAND_SCORES[key]


def strength_for_top_share(share: float) -> float:
    """The score a hand needs to be in the best `share` of all starting hands."""
    share = max(0.0, min(1.0, share))
    if share >= 0.999:
        return 0.0
    return _scale_at(share * len(_CHEN_TABLE) - 0.5)


# --------------------------------------------------------------- Opponent tracking

# What kind of player someone looks like, judged from the few hands we've seen of them (re-judged every decision)
UNKNOWN = "unknown"
SHOVER = "shover"              # Shoves nearly every hand: any two cards, never folds to a bet
TIGHT_SHOVER = "tight_shover"  # Shoves only a narrow range, otherwise folds
MANIAC = "maniac"              # Raises or bets constantly, but not always all in
STATION = "station"            # Calls a lot and rarely raises
FOLDER = "folder"              # Hardly plays, folds to pressure
NIT = "nit"                    # Plays few hands: a bet from them means something
LIMPER = "limper"              # Calls the blind a lot and rarely raises
MIN_RAISER = "min_raiser"      # Raises a lot, but small: any two cards, folds to pressure

KIND_NAMES = {
    UNKNOWN: "not enough data yet",
    SHOVER: "all-in merchant (shoves nearly every hand)",
    TIGHT_SHOVER: "push/fold bot (shoves a narrow range, or anything when short)",
    MANIAC: "maniac (bets and raises constantly)",
    STATION: "calling station (calls too much, rarely raises)",
    FOLDER: "folder (barely plays, gives up to pressure)",
    NIT: "nit (tight: a bet means a real hand)",
    LIMPER: "limper (calls blinds, rarely raises)",
    MIN_RAISER: "min-raiser (raises small with any two cards, folds to pressure)",
}

# How likely each type is to fold to one of our bets, before we have seen them answer any
FOLD_PRIOR_BY_TYPE = {
    UNKNOWN: 0.40, SHOVER: 0.10, TIGHT_SHOVER: 0.75, MANIAC: 0.25, STATION: 0.20, FOLDER: 0.80, NIT: 0.60,
    LIMPER: 0.50, MIN_RAISER: 0.65,
}
# Shift to the weakest hand (Chen) we assume they hold when they bet postflop
RANGE_SHIFT_BY_TYPE = {
    UNKNOWN: 0.0, SHOVER: -4.0, TIGHT_SHOVER: 1.0, MANIAC: -3.0, STATION: 0.0, FOLDER: 3.0, NIT: 2.5,
    LIMPER: 0.0, MIN_RAISER: -2.0,
}
# Extra equity we want (negative = less) before calling their postflop bet
CALL_SHIFT_BY_TYPE = {
    UNKNOWN: 0.0, SHOVER: -0.05, TIGHT_SHOVER: 0.03, MANIAC: -0.04, STATION: 0.02, FOLDER: 0.04, NIT: 0.04,
    LIMPER: 0.0, MIN_RAISER: -0.02,
}
# How we play against each type (printed in the reports)
PLAN_BY_TYPE = {
    UNKNOWN: "play normally until they show their hand",
    SHOVER: "never bluff them; call their all-ins with any hand that beats a random hand by enough to pay the pot odds",
    TIGHT_SHOVER: "steal their blinds and bet into them (they fold when not shoving); call their shoves by equity against their narrow range",
    MANIAC: "never bluff them; call and re-raise lighter, since their bets say little",
    STATION: "never bluff them; value-bet thinner, they pay off with second best",
    FOLDER: "bluff and steal constantly; believe any bet they make",
    NIT: "steal their blinds; fold marginal hands to their bets, they have it",
    LIMPER: "raise to isolate them, bet when they check; they rarely fight back",
    MIN_RAISER: "call their small raises with playable hands and re-raise to win the pot; they fold to pressure",
}

def _smooth(successes: float, trials: float, prior: float, weight: float) -> float:
    return (successes + prior * weight) / (trials + weight)


class _HandNotes:
    """What we've inferred about one player during the current hand."""

    __slots__ = ("vpip", "pfr", "aggr_streets", "call_streets", "shove", "limp", "raise_bb", "bet_fracs")

    def __init__(self):
        self.vpip = False
        self.pfr = False
        self.aggr_streets: set[int] = set()
        self.call_streets: set[int] = set()
        self.shove = False
        self.limp = False
        self.raise_bb = 0.0                  # Size of their raise before the flop, in big blinds
        self.bet_fracs: dict[int, float] = {}  # Street -> size of their bet as a share of the pot


class OpponentTracker:
    """Tracks how each player behaves, keyed on their (tournament-long) id.

    Everything is inferred from the game states we get to see, so the stats are
    approximate, and they are all smoothed towards a prior so a player we've
    barely seen doesn't look extreme after a single hand.

    - aggression: average fraction of their chips committed per hand
    - vpip: how often they voluntarily put chips in preflop
    - pfr: how often they raise preflop
    - aggression_freq: share of their postflop actions that are bets/raises
    - fold_to_bet: how often they fold to our bets and raises
    - bully_level: how often we fold a decent hand to their bets
    """

    PRIOR_FRACTION = 0.12  # What we assume about a player we know nothing about
    PRIOR_WEIGHT = 3       # How many "virtual hands" the prior is worth

    PRIOR_VPIP = 0.35
    PRIOR_VPIP_WEIGHT = 5
    PRIOR_PFR = 0.12
    PRIOR_PFR_WEIGHT = 5
    PRIOR_SHOVE = 0.12
    PRIOR_SHOVE_WEIGHT = 6
    PRIOR_AGGR_FREQ = 0.35
    PRIOR_AGGR_WEIGHT = 4
    FOLD_PRIOR = 0.40
    FOLD_PRIOR_WEIGHT = 4

    SHORT_STACK_BB = 10        # At or below this many big blinds a stack is "short"
    STATION_MIN_HANDS = 6
    STATION_MIN_VPIP = 0.50
    STATION_MAX_AGGR_FREQ = 0.30

    BULLY_PRIOR_RATE = 0.30    # Assumed rate of folding decent hands to a stranger's bets
    BULLY_PRIOR_WEIGHT = 3
    BULLY_FLOOR = 0.35         # Fold rate at or below this is normal
    BULLY_CEILING = 0.75       # Fold rate at or above this means we're fully bullied

    def __init__(self):
        self._fraction_totals: dict[int, float] = {}
        self._hands: dict[int, int] = {}
        # id -> [chips at the start of this hand, lowest stack seen this hand]
        self._current: dict[int, list[int]] = {}
        self._notes: dict[int, _HandNotes] = {}

        self._vpip_hands: dict[int, int] = {}
        self._pfr_hands: dict[int, int] = {}
        self._shove_hands: dict[int, int] = {}
        self._aggr_events: dict[int, int] = {}
        self._call_events: dict[int, int] = {}

        self._pressure_faced: dict[int, int] = {}
        self._pressure_folds: dict[int, int] = {}

        self._bets_faced: dict[int, int] = {}
        self._bets_folded: dict[int, int] = {}

        # Finer detail: how they react before the flop and after it, how they size bets, how they shove when short or deep
        self._limp_hands: dict[int, int] = {}
        self._raise_size_sum: dict[int, float] = {}
        self._raise_size_n: dict[int, int] = {}
        self._bet_frac_sum: dict[int, float] = {}
        self._bet_frac_n: dict[int, int] = {}
        self._short_hands: dict[int, int] = {}
        self._short_shoves: dict[int, int] = {}
        self._deep_hands: dict[int, int] = {}
        self._deep_shoves: dict[int, int] = {}
        self._street_aggr: dict[int, dict[int, int]] = {}
        # id -> [faced, folded, raised back] for our bets, before the flop (0) and after it (1)
        self._reaction: dict[int, list[list[int]]] = {}
        self._hand_bb = 0

    def observe(self, players: list[Player], board_size: int = 0, big_blind: int = 0, actions: bool = True, pot: int = 0) -> None:
        """Call on every game state of the current hand."""
        if big_blind > 0:
            self._hand_bb = big_blind
        table_max = max((p.chips_bet for p in players), default=0)
        leaders = sum(1 for p in players if p.chips_bet == table_max)

        for player in players:
            if player.id is None:
                continue

            entry = self._current.get(player.id)
            if entry is None:
                # Stack plus chips already bet reconstructs what they sat down with
                self._current[player.id] = [player.chips_in_stack + player.chips_bet, player.chips_in_stack]
            else:
                entry[1] = min(entry[1], player.chips_in_stack)

            if not actions:
                continue

            notes = self._notes.setdefault(player.id, _HandNotes())
            bet = player.chips_bet
            if bet <= 0:
                continue

            sole_leader = bet == table_max and leaders == 1

            if board_size == 0:
                if big_blind <= 0:
                    continue
                start = self._current[player.id][0]
                if start > 0 and bet > big_blind and (player.chips_in_stack == 0 or bet >= 0.6 * start):
                    notes.shove = True
                if bet > big_blind:
                    notes.vpip = True
                    if sole_leader:
                        notes.pfr = True
                    if sole_leader:
                        notes.raise_bb = bet / big_blind
                elif bet == big_blind and player.blind is not Blind.BIG:
                    notes.vpip = True  # Limped in (the big blind checking doesn't count)
                    notes.limp = True
            elif sole_leader:
                notes.aggr_streets.add(board_size)
                if pot > bet:
                    notes.bet_fracs[board_size] = bet / (pot - bet)
            else:
                notes.call_streets.add(board_size)

    def end_hand(self) -> None:
        """Folds the hand that just finished into every player's stats."""
        for player_id, (start, lowest) in self._current.items():
            if start <= 0:
                continue

            fraction = min(1.0, max(0.0, (start - lowest) / start))
            self._fraction_totals[player_id] = self._fraction_totals.get(player_id, 0.0) + fraction
            self._hands[player_id] = self._hands.get(player_id, 0) + 1

            notes = self._notes.get(player_id)
            if notes is not None:
                self._vpip_hands[player_id] = self._vpip_hands.get(player_id, 0) + int(notes.vpip)
                self._pfr_hands[player_id] = self._pfr_hands.get(player_id, 0) + int(notes.pfr)
                self._shove_hands[player_id] = self._shove_hands.get(player_id, 0) + int(notes.shove)
                self._aggr_events[player_id] = self._aggr_events.get(player_id, 0) + len(notes.aggr_streets)
                self._call_events[player_id] = self._call_events.get(player_id, 0) + len(notes.call_streets)
                self._limp_hands[player_id] = self._limp_hands.get(player_id, 0) + int(notes.limp)
                if notes.raise_bb > 0 and not notes.shove:  # Shoves say nothing about how big they open
                    self._raise_size_sum[player_id] = self._raise_size_sum.get(player_id, 0.0) + notes.raise_bb
                    self._raise_size_n[player_id] = self._raise_size_n.get(player_id, 0) + 1
                for frac in notes.bet_fracs.values():
                    self._bet_frac_sum[player_id] = self._bet_frac_sum.get(player_id, 0.0) + min(frac, 3.0)
                    self._bet_frac_n[player_id] = self._bet_frac_n.get(player_id, 0) + 1
                for street in notes.aggr_streets:
                    by_street = self._street_aggr.setdefault(player_id, {})
                    by_street[street] = by_street.get(street, 0) + 1

            # Did they shove with a short stack (where everyone shoves) or a deep one (where it means something)?
            if self._hand_bb > 0:
                shoved = int(notes is not None and notes.shove)
                if start <= self.SHORT_STACK_BB * self._hand_bb:
                    self._short_hands[player_id] = self._short_hands.get(player_id, 0) + 1
                    self._short_shoves[player_id] = self._short_shoves.get(player_id, 0) + shoved
                else:
                    self._deep_hands[player_id] = self._deep_hands.get(player_id, 0) + 1
                    self._deep_shoves[player_id] = self._deep_shoves.get(player_id, 0) + shoved

        self._current.clear()
        self._notes.clear()

    # ------------------------------------------------------------------ stats

    def aggression(self, player_id: int | None) -> float:
        """Smoothed average fraction of their chips this player commits per hand."""
        if player_id is None:
            return self.PRIOR_FRACTION

        total = self._fraction_totals.get(player_id, 0.0)
        hands = self._hands.get(player_id, 0)
        return (total + self.PRIOR_FRACTION * self.PRIOR_WEIGHT) / (hands + self.PRIOR_WEIGHT)

    def hands_seen(self, player_id: int | None) -> int:
        return self._hands.get(player_id, 0) if player_id is not None else 0

    def vpip(self, player_id: int | None) -> float:
        if player_id is None:
            return self.PRIOR_VPIP
        return _smooth(
            self._vpip_hands.get(player_id, 0), self._hands.get(player_id, 0), self.PRIOR_VPIP, self.PRIOR_VPIP_WEIGHT
        )

    def pfr(self, player_id: int | None) -> float:
        if player_id is None:
            return self.PRIOR_PFR
        return _smooth(
            self._pfr_hands.get(player_id, 0), self._hands.get(player_id, 0), self.PRIOR_PFR, self.PRIOR_PFR_WEIGHT
        )

    def shove_rate(self, player_id: int | None) -> float:
        """How often this player puts (nearly) all their chips in before the flop."""
        if player_id is None:
            return self.PRIOR_SHOVE
        return _smooth(
            self._shove_hands.get(player_id, 0), self._hands.get(player_id, 0), self.PRIOR_SHOVE, self.PRIOR_SHOVE_WEIGHT
        )

    def aggression_freq(self, player_id: int | None) -> float:
        """Share of this player's postflop bets/calls that were bets or raises."""
        if player_id is None:
            return self.PRIOR_AGGR_FREQ
        aggr = self._aggr_events.get(player_id, 0)
        calls = self._call_events.get(player_id, 0)
        return _smooth(aggr, aggr + calls, self.PRIOR_AGGR_FREQ, self.PRIOR_AGGR_WEIGHT)

    def stats(self, player_id: int | None) -> dict:
        """Every raw rate we track for a player (None where we have no data), for classifying and for the reports."""
        pid = player_id
        hands = self.hands_seen(pid)

        def rate(count: int, total: int, minimum: int = 1):
            return count / total if total >= minimum else None

        aggr = self._aggr_events.get(pid, 0)
        post = aggr + self._call_events.get(pid, 0)
        pre_group, post_group = self._reaction.get(pid, [[0, 0, 0], [0, 0, 0]])
        by_street = self._street_aggr.get(pid, {})
        raise_n = self._raise_size_n.get(pid, 0)
        frac_n = self._bet_frac_n.get(pid, 0)
        return {
            "hands": hands,
            "vpip": rate(self._vpip_hands.get(pid, 0), hands),
            "pfr": rate(self._pfr_hands.get(pid, 0), hands),
            "limp": rate(self._limp_hands.get(pid, 0), hands),
            "shove": rate(self._shove_hands.get(pid, 0), hands),
            "shove_short": rate(self._short_shoves.get(pid, 0), self._short_hands.get(pid, 0)),
            "shove_deep": rate(self._deep_shoves.get(pid, 0), self._deep_hands.get(pid, 0)),
            "short_hands": self._short_hands.get(pid, 0),
            "deep_hands": self._deep_hands.get(pid, 0),
            "raise_bb": self._raise_size_sum.get(pid, 0.0) / raise_n if raise_n else None,
            "raise_n": raise_n,
            "post_actions": post,
            "post_aggr": rate(aggr, post),
            "bet_frac": self._bet_frac_sum.get(pid, 0.0) / frac_n if frac_n else None,
            "flop_bets": by_street.get(3, 0),
            "turn_bets": by_street.get(4, 0),
            "river_bets": by_street.get(5, 0),
            "fold_pre": rate(pre_group[1], pre_group[0]),
            "fold_post": rate(post_group[1], post_group[0]),
            "fight_pre": rate(pre_group[2], pre_group[0]),
            "fight_post": rate(post_group[2], post_group[0]),
            "faced_pre": pre_group[0],
            "faced_post": post_group[0],
            "bully": self._pressure_faced.get(pid, 0),
        }

    def classify(self, player_id: int | None) -> str:
        """Best guess at what kind of player this is. Uses raw counts, so a couple of hands already say something."""
        return self.profile(player_id)["kind"]

    def profile(self, player_id: int | None) -> dict:
        """What we think of a player: the type, how sure we are, the stats behind it and the traits we read off them."""
        st = self.stats(player_id)
        hands = st["hands"]
        vpip, pfr, shove = st["vpip"] or 0.0, st["pfr"] or 0.0, st["shove"] or 0.0
        limp = st["limp"] or 0.0
        aggr_freq = st["post_aggr"]
        post = st["post_actions"]
        raise_bb = st["raise_bb"]
        deep_shove, short_shove = st["shove_deep"], st["shove_short"]
        fold_all = None
        if player_id is not None and self._bets_faced.get(player_id, 0) >= 3:
            fold_all = self._bets_folded.get(player_id, 0) / self._bets_faced[player_id]

        kind = UNKNOWN
        if player_id is not None and hands >= 2:
            if (hands >= 2 and shove >= 0.99) or (hands >= 3 and shove >= 0.5):
                kind = SHOVER
            elif hands >= 3 and (shove >= 0.08 or (short_shove is not None and short_shove >= 0.6 and st["short_hands"] >= 2)):
                kind = TIGHT_SHOVER
            elif pfr >= 0.35 and raise_bb is not None and raise_bb <= 2.6 and st["raise_n"] >= 2:
                kind = MIN_RAISER
            elif pfr >= 0.5 or (post >= 4 and aggr_freq is not None and aggr_freq >= 0.75 and vpip >= 0.5):
                kind = MANIAC
            elif hands >= 4 and limp >= 0.35 and pfr < 0.15:
                kind = LIMPER
            elif self.is_station(player_id):
                kind = STATION
            elif hands >= 4 and ((vpip <= 0.15 and pfr <= 0.10) or (fold_all is not None and fold_all >= 0.75)):
                kind = FOLDER
            elif hands >= 5 and vpip <= 0.30:
                kind = NIT

        # Confidence: how many hands behind it, and how decisive the evidence is for the type we picked
        sample = min(1.0, hands / 12.0)
        decisive = {
            UNKNOWN: 0.0,
            SHOVER: min(1.0, shove),
            TIGHT_SHOVER: 0.7,
            MIN_RAISER: min(1.0, pfr + 0.2),
            MANIAC: min(1.0, max(pfr, aggr_freq or 0.0)),
            LIMPER: min(1.0, limp + 0.3),
            STATION: 0.8,
            FOLDER: 0.8,
            NIT: 0.7,
        }[kind]
        confidence = 0.0 if kind == UNKNOWN else round(max(0.1, min(0.97, 0.15 + 0.85 * sample * decisive)), 2)
        return {"kind": kind, "confidence": confidence, "stats": st}

    def report(self, player_id: int | None, label: str = "") -> str:
        """Everything we assume about a player, in plain words."""
        info = self.profile(player_id)
        st, kind = info["stats"], info["kind"]
        pct = lambda value: "no data" if value is None else f"{value:.0%}"

        def band(value, low, high, names):
            if value is None:
                return "unknown"
            return names[0] if value < low else (names[2] if value > high else names[1])

        lines = [
            f"Opponent {label or player_id}: {KIND_NAMES[kind]}"
            + (f", confidence {info['confidence']:.0%}" if kind != UNKNOWN else "")
            + f" (read from {st['hands']} hands)"
        ]

        pre = (
            f"  Before the flop: plays {pct(st['vpip'])} of hands ({band(st['vpip'], 0.25, 0.5, ['tight', 'normal', 'loose'])}), "
            f"raises {pct(st['pfr'])} ({band(st['pfr'], 0.1, 0.3, ['passive', 'standard', 'aggressive'])}), limps {pct(st['limp'])}"
        )
        if st["raise_bb"] is not None:
            size = band(st["raise_bb"], 2.6, 5.0, ["small", "medium", "big"])
            pre += f", raises to about {st['raise_bb']:.1f} big blinds ({size})"
        lines.append(pre)

        lines.append(
            f"  Shoving: {pct(st['shove'])} of hands overall; short-stacked {pct(st['shove_short'])} "
            f"(over {st['short_hands']} hands), deep {pct(st['shove_deep'])} (over {st['deep_hands']} hands)"
        )

        post = f"  After the flop: {st['post_actions']} actions seen"
        if st["post_aggr"] is not None:
            post += f", {pct(st['post_aggr'])} of them bets/raises ({band(st['post_aggr'], 0.3, 0.6, ['passive', 'balanced', 'aggressive'])})"
        if st["bet_frac"] is not None:
            post += f", bets about {st['bet_frac']:.0%} of the pot ({band(st['bet_frac'], 0.4, 0.9, ['small', 'medium', 'large'])})"
        post += f"; bets by street: flop {st['flop_bets']}, turn {st['turn_bets']}, river {st['river_bets']}"
        lines.append(post)

        lines.append(
            f"  When we bet: folds to our raises {pct(st['fold_pre'])} before the flop (seen {st['faced_pre']}), "
            f"{pct(st['fold_post'])} after (seen {st['faced_post']}); fights back {pct(st['fight_pre'])} / {pct(st['fight_post'])}"
        )

        # What we assume they hold when they put chips in
        if kind == SHOVER:
            holding = "any two cards"
        else:
            deep_share = self.shove_share(player_id, short=False)
            short_share = self.shove_share(player_id, short=True)
            holding = (
                f"a shove from a deep stack is the top {deep_share:.0%} of hands (score {strength_for_top_share(deep_share):.0f}+), "
                f"from a short stack the top {short_share:.0%} (score {strength_for_top_share(short_share):.0f}+)"
            )
            postflop_shift = RANGE_SHIFT_BY_TYPE[kind]
            if postflop_shift:
                holding += f"; their postflop bets are {'stronger' if postflop_shift > 0 else 'weaker'} than average ({postflop_shift:+.1f} Chen)"
        lines.append(f"  Assumed holdings: {holding}")

        fold_pre = self.fold_prob(player_id, True, FOLD_PRIOR_BY_TYPE[kind])
        fold_post = self.fold_prob(player_id, False, FOLD_PRIOR_BY_TYPE[kind])
        lines.append(f"  Bluffability: expect a fold {fold_pre:.0%} of the time before the flop, {fold_post:.0%} after; bullies us {self.bully_level(player_id):.0%}")
        lines.append(f"  Our plan: {PLAN_BY_TYPE[kind]}")
        return "\n".join(lines)

    def is_station(self, player_id: int | None) -> bool:
        """Plays lots of hands and rarely raises: never bluff them, value bet them thinly."""
        return (
            self.hands_seen(player_id) >= self.STATION_MIN_HANDS
            and self.vpip(player_id) >= self.STATION_MIN_VPIP
            and self.aggression_freq(player_id) <= self.STATION_MAX_AGGR_FREQ
        )

    def record_fold_to_bet(self, player_id: int | None, folded: bool, preflop: bool = False, raised_back: bool = False) -> None:
        """Call once per player each time we bet or raised and saw how they answered."""
        if player_id is None:
            return

        self._bets_faced[player_id] = self._bets_faced.get(player_id, 0) + 1
        if folded:
            self._bets_folded[player_id] = self._bets_folded.get(player_id, 0) + 1

        group = self._reaction.setdefault(player_id, [[0, 0, 0], [0, 0, 0]])[0 if preflop else 1]
        group[0] += 1
        group[1] += int(folded)
        group[2] += int(raised_back)

    def fold_prob(self, player_id: int | None, preflop: bool, prior: float | None = None) -> float:
        """Chance they fold to a bet of ours before the flop / after it, leaning on their overall record until we have more."""
        base = self.fold_to_bet(player_id, prior)
        group = self._reaction.get(player_id, [[0, 0, 0], [0, 0, 0]])[0 if preflop else 1] if player_id is not None else [0, 0, 0]
        return _smooth(group[1], group[0], base, self.FOLD_PRIOR_WEIGHT)

    def shove_share(self, player_id: int | None, short: bool) -> float:
        """How often they shove when short (default: half the time) or deep (default: their overall shove rate)."""
        if player_id is None:
            return 0.55 if short else self.PRIOR_SHOVE
        if short:
            return _smooth(self._short_shoves.get(player_id, 0), self._short_hands.get(player_id, 0), 0.55, 3)
        return _smooth(self._deep_shoves.get(player_id, 0), self._deep_hands.get(player_id, 0), self.shove_rate(player_id), 4)

    def fold_to_bet(self, player_id: int | None, prior: float | None = None) -> float:
        prior = self.FOLD_PRIOR if prior is None else prior
        if player_id is None:
            return prior
        return _smooth(
            self._bets_folded.get(player_id, 0),
            self._bets_faced.get(player_id, 0),
            prior,
            self.FOLD_PRIOR_WEIGHT,
        )

    def record_pressure(self, player_id: int | None, folded_decent_hand: bool) -> None:
        """Call each time this player's bet or raise was put in front of us."""
        if player_id is None:
            return

        self._pressure_faced[player_id] = self._pressure_faced.get(player_id, 0) + 1
        if folded_decent_hand:
            self._pressure_folds[player_id] = self._pressure_folds.get(player_id, 0) + 1

    def bully_level(self, player_id: int | None) -> float:
        """0 = we stand up to this player, 1 = they push us off hands all the time."""
        if player_id is None:
            return 0.0

        faced = self._pressure_faced.get(player_id, 0)
        folds = self._pressure_folds.get(player_id, 0)
        rate = (folds + self.BULLY_PRIOR_RATE * self.BULLY_PRIOR_WEIGHT) / (faced + self.BULLY_PRIOR_WEIGHT)

        span = self.BULLY_CEILING - self.BULLY_FLOOR
        return max(0.0, min(1.0, (rate - self.BULLY_FLOOR) / span))


# ------------------------------------------------------------------------------ Bot

class PokerBot:
    # Premium hands: a Chen score above this commits us all the way (AA = 20, KK = 16)
    PREMIUM_SCORE = 13.9
    # Against the most aggressive opponents the bar drops by this much (QQ = 14 then qualifies)
    MAX_PREMIUM_DROP = 4.311
    # Over a raise, premiums re-raise to ~3x, unless that would commit this share of our stack
    PREMIUM_SHOVE_FRACTION = 0.295

    # Aggression (average fraction of stack committed per hand) mapped onto 0..1
    AGGRESSION_FLOOR = 0.12
    AGGRESSION_CEILING = 0.40

    # Short stacks: at or below this many big blinds we shove or fold preflop
    PUSH_FOLD_BB = 10.903
    PUSH_MIN_CHEN_AT_3BB = 4.831     # Chen score needed to shove with ~3 big blinds...
    PUSH_MIN_CHEN_PER_BB = 0.614     # ...rising by this much per extra big blind
    PUSH_MIN_CHEN_CAP = 9.228
    PUSH_POSITION_WEIGHT = 3.0     # Best vs worst position swing, in Chen points
    PUSH_HEADS_UP_BONUS = 1.0      # Shove this much looser heads-up
    PUSH_CALL_CHEN = 6.625             # Chen needed to just call a small bet when short

    # Stack awareness. "M" is our chips divided by what one orbit of blinds and antes costs (in big blinds)
    URGENCY_START_M = 22.0         # Below this we start loosening up...
    URGENCY_FULL_M = 9.0           # ...and are fully desperate here
    URGENCY_SCORE_BONUS = 2.5      # Extra Chen points for opening/calling at full urgency
    URGENCY_STEAL_BONUS = 0.5      # Steals this much more often at full urgency
    URGENCY_VALUE_DISCOUNT = 0.05  # Bets with this much less equity at full urgency
    URGENCY_BLUFF_FREQ = 0.5       # Chance of betting a decent hand that missed, at full urgency
    BIG_STACK_STEAL_BONUS = 0.15   # Steals more when we cover everyone
    PUSH_DESPERATE_M = 3.5         # At or below this, shove any two cards when first in
    SHORT_COMMIT_M = 12.0          # At or below this, putting in half our chips already counts as committed
    SHORT_COMMIT_THRESHOLD = 0.5
    SHORT_COMMITTED_SHOVE_EQUITY = 0.48

    # 1. Early busts: while stacks are deep, a lost big pot ends our tournament, so ask for more before risking it
    DEEP_CAUTION_START_M = 25.0    # Caution starts growing above this M...
    DEEP_CAUTION_FULL_M = 50.0     # ...and is full here
    DEEP_CALLOFF_EXTRA = 0.06      # Extra equity margin to call off a big preflop bet at full caution
    DEEP_CALL_EXTRA = 0.04         # Extra equity margin to call a postflop bet at full caution
    DEEP_RAISE_EXTRA = 0.03        # Extra equity to raise postflop at full caution
    DEEP_BLUFF_STACK_SHARE = 0.25  # While deep a bluff may only cost this share of our chips

    # 3. Push/fold chart: share of hands to shove first in, heads-up, by M (linear between points)
    USE_PUSH_CHART = True
    PUSH_CHART = ((2.0, 1.00), (3.0, 0.97), (4.0, 0.85), (5.0, 0.72), (6.0, 0.62), (8.0, 0.48), (10.0, 0.40), (12.0, 0.32), (16.0, 0.22))
    PUSH_MULTIWAY_PENALTY = 0.10   # Each extra opponent still to act trims the shove range by this share
    PUSH_LEADER_FACTOR = 0.80      # ICM: a chip leader has more to lose from a coin flip
    LEADER_CALL_EXTRA = 0.03       # ...and wants more equity to call off

    # 4. Exploiting players who give up: bet whenever checked to, isolate their limps
    EXPLOIT_MIN_FOLD = 0.62        # All opponents must fold at least this often to a postflop bet
    EXPLOIT_BET_FREQ = 0.85
    EXPLOIT_BET_FRACTION = 0.50
    ISOLATE_SIZE_BB = 4.0

    # Calling big preflop bets by equity against the bettor's shoving range
    CALLOFF_MIN_STACK_SHARE = 0.15
    CALLOFF_MARGIN = 0.09
    SHORT_SHOVE_SHARE = 0.55       # Assumed share of hands a short stack (<= PUSH_FOLD_BB) shoves

    # Non-premium preflop play
    RAISE_MIN_SCORE = 9.182       # Adjusted score needed to raise
    THREE_BET_MIN_SCORE = 12.516  # Adjusted score needed to raise over someone else's raise
    CALL_BASE_SCORE = 4.548       # Adjusted score at which we'd pay nothing; each point above = 1 big blind
    AGGRESSION_LOOSENING = 2.094  # Extra score points granted against a maximally aggressive bettor
    POSITION_WEIGHT = 1.763       # Best vs worst position swing, in Chen points (+/- half of this)

    # Steals and bluffs (all scaled by how often the opponents we face fold to bets)
    STEAL_BASE_FREQ = 0.9
    STEAL_MIN_CHEN = -5
    STEAL_MIN_POSITION = 0.2
    STEAL_SIZE_BB = 2.5
    CBET_BASE_FREQ = 0.594
    CBET_FRACTION = 0.50
    SEMI_BLUFF_BASE_FREQ = 0.411
    SEMI_BLUFF_MIN_OUTS = 8
    SEMI_BLUFF_FRACTION = 0.60
    SEMI_BLUFF_RAISE_FREQ = 0.30   # Raising a bet with a big combo draw
    COMBO_DRAW_OUTS = 12
    BLUFF_MAX_FREQ = 0.80
    BLUFF_MAX_STACK_SHARE = 0.50   # A bluff may not cost more than this share of our remaining chips

    # Post flop play
    # How many knocked-out opponents to print a report for per run (env CLAUDE_REPORTS: 0 = none, -1 = no limit)
    REPORT_LIMIT = [40]
    TIME_BUDGET = 0.35             # Seconds of equity sampling allowed per decision
    EQUITY_SAMPLES = 150           # Monte Carlo deals per decision
    EXTRA_SAMPLES = 450            # Added when the first estimate lands close to a decision threshold
    EQUITY_UNCERTAIN_BAND = 0.06
    COMMIT_THRESHOLD = 0.822        # Once we've put in more than this share of our chips, we stop folding lightly
    COMMITTED_SHOVE_EQUITY = 0.584  # ...and shove only if we have at least this much equity
    VALUE_BET_EQUITY = 0.546        # Equity needed to bet when we could check
    RAISE_EQUITY = 0.7            # Equity needed to raise a bet
    CALL_MARGIN = 0.044             # Equity we want on top of the pot odds before calling
    MIN_BET_FRACTION = 0.343        # Bet size as a fraction of the pot at 50% equity...
    MAX_BET_FRACTION = 1.083        # ...rising to this at 100% equity
    MAX_BET_FRACTION_BULLIED = 1.25
    BET_SIZE_NOISE = 0.12          # Bet sizes are randomised by +/- this much
    POSITION_EQUITY_WEIGHT = 0.059  # Best vs worst position swing in equity
    IMPLIED_ODDS_BONUS = 0.10      # Cheaper effective price for draws when stacks are deep
    IMPLIED_ODDS_STACK_POTS = 3.0  # "Deep" = both stacks exceed this many pots
    STATION_VALUE_DISCOUNT = 0.03  # Value bet thinner against calling stations

    # Opponent hand ranges when they bet: they need at least this Chen score
    RANGE_BASE = 2.872
    RANGE_SIZE_WEIGHT = 5.949     # Bigger bets mean stronger ranges
    RANGE_LOOSE_WEIGHT = 6.0    # Loose players (high VPIP) have weaker ranges
    RANGE_PASSIVE_WEIGHT = 4.0  # Passive players betting means strength
    RANGE_TIGHT_WEIGHT = 5.0    # Rare preflop raisers betting means strength
    RANGE_MAX = 10.0

    # How much a fully "bullied" bot loosens up
    FIGHT_BACK_BET_DISCOUNT = 0.12    # Bets (and bluffs) with this much less equity
    FIGHT_BACK_RAISE_DISCOUNT = 0.10  # Raises with this much less equity
    FIGHT_BACK_CALL_DISCOUNT = 0.08   # Calls with this much less equity than the pot odds ask for
    FIGHT_BACK_SIZE_BONUS = 0.15      # Bets this much more of the pot

    # What counts as a hand worth defending (folding it to a bet counts towards being bullied)
    DECENT_HAND_CHEN = 4
    DECENT_HAND_EQUITY = 0.30

    def __init__(self, seed: int | None = None):
        self.tracker = OpponentTracker()
        self._rng = random.Random(seed)

        self._hole_cards = None
        self._board_size = 0
        self._pot = 0

        self._bb = 1
        self._start_chips = 0     # Our chips at the start of this hand
        self._lowest_stack = 0    # Our lowest stack this hand
        self._decent_hand = False

        self._last_raise = False          # Did the action we just chose raise?
        self._was_aggressor = False       # Did we raise preflop this hand?
        self._pending_targets: list[int] = []  # Opponents who still had to answer our last raise
        self._total_at_bet = 0
        self._pot_at_bet = 0
        self._street_at_bet = 0

        self._hand_seen: dict[int, int] = {}   # Opponent id -> their stack when we last saw them this hand
        self._reported: set[int] = set()

    # ------------------------------------------------------------------ public

    def decide(self, state: GameState) -> Action:
        self._bb = self._big_blind(state)
        _DEADLINE[0] = time.perf_counter() + self.TIME_BUDGET
        self._track(state)
        self._decent_hand = False
        self._last_raise = False

        if state.community_cards:
            action = self._post_flop(state)
        else:
            action = self._pre_flop(state)

        self._note_pressure(state, action)
        self._note_our_raise(state)
        return action

    act = decide

    def __call__(self, state: GameState) -> Action:
        return self.decide(state)

    def on_hand_end(self) -> None:
        """Optional hook: call when a hand finishes if your backend tells you.

        If you never call it, new hands are detected automatically.
        """
        self.tracker.end_hand()
        self._hole_cards = None
        self._board_size = 0
        self._pot = 0
        self._was_aggressor = False

    # ------------------------------------------------------------ hand tracking

    def _track(self, state: GameState) -> None:
        me = state.my_player
        hole = frozenset(me.hole_cards)
        total_now = me.chips_in_stack + me.chips_bet

        new_hand = self._hole_cards is not None and (
            hole != self._hole_cards
            or len(state.community_cards) < self._board_size
            or state.chips_in_pot < self._pot
        )
        if new_hand:
            self.tracker.end_hand()

        if new_hand or (self._hole_cards is None and self._pending_targets):
            self._resolve_targets_after_hand(total_now)
            self._was_aggressor = False
        else:
            self._resolve_targets_in_hand(state)

        if new_hand or self._hole_cards is None:
            self._start_chips = total_now
            self._lowest_stack = me.chips_in_stack
        else:
            self._lowest_stack = min(self._lowest_stack, me.chips_in_stack)

        if new_hand:
            self._report_knockouts(state)
        for player in state.players:
            if player.id is not None and player is not me:
                self._hand_seen[player.id] = player.chips_in_stack
        self.tracker.observe(state.players, len(state.community_cards), self._big_blind(state), pot=state.chips_in_pot)
        self.tracker.observe([me], actions=False)

        self._hole_cards = hole
        self._board_size = len(state.community_cards)
        self._pot = state.chips_in_pot

    def _report_knockouts(self, state: GameState) -> None:
        """A new hand has started. Anyone who was all in last hand and is no longer at the table has gone out: print what we thought of them."""
        present = {p.id for p in state.players}
        for player_id, last_stack in list(self._hand_seen.items()):
            if player_id in present:
                continue
            del self._hand_seen[player_id]
            if last_stack > 0 or player_id in self._reported:
                continue  # Not all in when we last saw them, so they most likely just moved table
            self._reported.add(player_id)
            if self.REPORT_LIMIT[0] == 0:
                continue
            if self.REPORT_LIMIT[0] > 0:
                self.REPORT_LIMIT[0] -= 1
                if self.REPORT_LIMIT[0] == 0:
                    pass
                    #print("[claude] opponent report limit reached; set CLAUDE_REPORTS=-1 for no limit", flush=True)
            #print(f"[claude] out: {self.tracker.report(player_id)}", flush=True)

    def _resolve_targets_in_hand(self, state: GameState) -> None:
        """Our last raise has been answered: note who folded to it."""
        if not self._pending_targets:
            return

        present = {p.id: p for p in state.players if p.id is not None}
        for player_id in self._pending_targets:
            player = present.get(player_id)
            if player is not None:
                raised_back = not player.has_folded and player.chips_bet > state.my_player.chips_bet
                self.tracker.record_fold_to_bet(player_id, player.has_folded, self._street_at_bet == 0, raised_back)

        self._pending_targets = []

    def _resolve_targets_after_hand(self, total_now: int) -> None:
        """Our last raise ended the hand. Winning no more than the pot we saw means they folded."""
        if not self._pending_targets:
            return

        gain = total_now - self._total_at_bet
        folded = 0 < gain <= self._pot_at_bet
        for player_id in self._pending_targets:
            self.tracker.record_fold_to_bet(player_id, folded, self._street_at_bet == 0)

        self._pending_targets = []

    def _note_our_raise(self, state: GameState) -> None:
        """If we just raised, remember who has to answer it."""
        if not self._last_raise:
            return

        me = state.my_player
        self._pending_targets = [p.id for p in self._opponents(state) if p.id is not None]
        self._total_at_bet = me.chips_in_stack + me.chips_bet
        self._pot_at_bet = state.chips_in_pot
        self._street_at_bet = len(state.community_cards)

        if not state.community_cards:
            self._was_aggressor = True

    def _committed_fraction(self) -> float:
        """The share of our chips at the start of this hand that we've put in so far."""
        if self._start_chips <= 0:
            return 0.0

        return (self._start_chips - self._lowest_stack) / self._start_chips

    def _note_pressure(self, state: GameState, action: Action) -> None:
        """Remembers every bet we faced, and whether we folded a decent hand to it."""
        to_call = self._to_call(state)
        minimum = 0 if state.community_cards else self._big_blind(state)  # Preflop, the blind alone isn't pressure
        if to_call <= minimum:
            return

        opponents = self._opponents(state)
        if not opponents:
            return

        folded = action.kind is Action.Kind.FOLD and self._decent_hand
        self.tracker.record_pressure(self._bettor(opponents).id, folded)

    # ------------------------------------------------------------------ preflop

    def _pre_flop(self, state: GameState) -> Action:
        me = state.my_player
        bb = self._big_blind(state)
        to_call = self._to_call(state)
        stack = me.chips_in_stack
        opponents = self._opponents(state)
        n_opponents = max(1, len(opponents))
        level = max(self._aggression_level(opponents, to_call), self._bully_level(opponents, to_call))
        chen = hand_score(me.hole_cards)
        position = self._position_factor(state)
        self._decent_hand = chen >= self.DECENT_HAND_CHEN

        # Everyone else has folded: nothing to play against
        if not opponents:
            return Action.check() if to_call == 0 else Action.call()

        m = self._m_eff(state)
        urgency = self._urgency(m)

        # Short stack: shove or fold
        if m <= self.PUSH_FOLD_BB:
            return self._push_fold(state, chen, position, opponents, to_call, bb, m)

        # Premium hands: build the pot, and if anyone raises, re-raise (all-in if it's getting big)
        premium_threshold = self.PREMIUM_SCORE - self.MAX_PREMIUM_DROP * level
        if chen > premium_threshold:
            if to_call > bb:
                if 3 * to_call >= self.PREMIUM_SHOVE_FRACTION * stack:
                    return self._all_in(state, to_call)
                return self._raise(state, 2 * to_call, to_call)

            return self._raise(state, bb * (3 + n_opponents), to_call)

        # A big bet in front of us: call off by equity against the bettor's shoving range
        if opponents and to_call > bb and to_call >= self.CALLOFF_MIN_STACK_SHARE * stack:
            pot = max(state.chips_in_pot, 1)
            required = to_call / (pot + to_call)
            ranges = self._preflop_ranges(state, opponents, to_call, bb)
            margin = self.CALLOFF_MARGIN + self.DEEP_CALLOFF_EXTRA * self._deep_caution(m)
            equity = self._equity(me.hole_cards, [], len(opponents), ranges, [required + margin])
            if equity >= required + margin:
                return self._all_in(state, to_call) if to_call >= stack else Action.call()
            return Action.fold()

        # Everything else: Chen score adjusted for position, table size and opponent aggression
        position_bonus = (position - 0.5) * self.POSITION_WEIGHT
        crowd_adjustment = max(-2.0, min(1.0, (3 - n_opponents) * 0.5))
        score = chen + position_bonus + crowd_adjustment + self.AGGRESSION_LOOSENING * level
        score += self.URGENCY_SCORE_BONUS * urgency  # Blinds are eating our stack: play more hands

        max_call = bb * max(0.0, score - self.CALL_BASE_SCORE)
        facing_raise = to_call > bb

        wants_to_raise = (
            score >= self.RAISE_MIN_SCORE
            and to_call <= max_call
            and (not facing_raise or score >= self.THREE_BET_MIN_SCORE)
        )
        if wants_to_raise:
            # More players in the hand means a bigger bet, and stronger hands bet a little more
            size = bb * (2 + 0.5 * (n_opponents - 1)) + bb * 0.25 * (score - self.RAISE_MIN_SCORE)
            return self._raise(state, size, to_call)

        # Steal: nobody has entered the pot, we're in late position, so raise with a wider range
        if self._can_steal(opponents, to_call, bb, position, chen):
            boost = 1 + self.URGENCY_STEAL_BONUS * urgency + (self.BIG_STACK_STEAL_BONUS if self._covers_all(state, opponents) else 0.0)
            frequency = min(self.BLUFF_MAX_FREQ, self.STEAL_BASE_FREQ * boost * self._fold_equity_ratio(opponents, preflop=True))
            if self._rng.random() < frequency:
                limped = any(p.chips_bet >= bb and p.blind is not Blind.BIG for p in opponents)
                return self._raise(state, bb * (self.ISOLATE_SIZE_BB if limped else self.STEAL_SIZE_BB), to_call)

        if to_call == 0:
            return Action.check()

        if to_call <= max_call:
            return Action.call()

        return Action.fold()

    def _can_steal(self, opponents: list[Player], to_call: int, bb: int, position: float, chen: int) -> bool:
        if to_call > bb or position < self.STEAL_MIN_POSITION or chen < self.STEAL_MIN_CHEN:
            return False

        if self._any_station(opponents):
            return False

        # Anyone who has limped (the big blind doesn't count) means it isn't an open pot, unless the limpers give up easily
        limpers = [p for p in opponents if p.chips_bet >= bb and p.blind is not Blind.BIG]
        return all(self.tracker.classify(p.id) in (LIMPER, FOLDER, NIT, TIGHT_SHOVER, MIN_RAISER) for p in limpers)

    def _push_fold(self, state: GameState, chen: int, position: float, opponents: list[Player], to_call: int, bb: int, m: float) -> Action:
        me = state.my_player
        stack = me.chips_in_stack
        pot = max(state.chips_in_pot, 1)

        if to_call > bb:
            # Someone raised or shoved: call off only if we have the equity against their range
            bettor = self._bettor(opponents)
            size_ratio = min(1.0, to_call / (bb * 10))
            ranges = self._preflop_ranges(state, opponents, to_call, bb)
            required = to_call / (pot + to_call)
            margin = self.CALL_MARGIN + (self.LEADER_CALL_EXTRA if self._covers_all(state, opponents) else 0.0)
            equity = self._equity(me.hole_cards, [], len(opponents), ranges, [required + margin])

            if equity >= required + margin:
                return self._all_in(state, to_call)

            return Action.fold()

        # First in (or only blinds/limps to deal with): shove with a strong enough hand
        shove_min = self.PUSH_MIN_CHEN_AT_3BB + self.PUSH_MIN_CHEN_PER_BB * max(0.0, m - 3.0)
        shove_min = min(shove_min, self.PUSH_MIN_CHEN_CAP)
        shove_min -= (position - 0.5) * self.PUSH_POSITION_WEIGHT
        if len(opponents) <= 1:
            shove_min -= self.PUSH_HEADS_UP_BONUS
        if self.USE_PUSH_CHART:
            share = self._push_share(m, len(opponents))
            share *= 1 + (position - 0.5) * 0.4
            if self._covers_all(state, opponents):
                share *= self.PUSH_LEADER_FACTOR
            # They fold a lot (or never): shove wider against folders, tighter against callers
            share *= max(0.7, min(1.3, self._fold_equity_ratio(opponents, preflop=True) ** 0.5))
            shove_min = strength_for_top_share(min(1.0, share))
        if m <= self.PUSH_DESPERATE_M:
            shove_min = -99.0  # One more orbit of blinds and we're gone: any two cards

        if chen >= shove_min:
            return self._all_in(state, to_call)

        if to_call == 0:
            return Action.check()

        if chen >= self.PUSH_CALL_CHEN:
            return Action.call()

        return Action.fold()

    # ----------------------------------------------------------------- postflop

    def _post_flop(self, state: GameState) -> Action:
        me = state.my_player
        stack = me.chips_in_stack
        to_call = self._to_call(state)
        opponents = self._opponents(state)

        if not opponents:
            return Action.check() if to_call == 0 else Action.call()

        board = list(state.community_cards)
        hole = list(me.hole_cards)
        pot = max(state.chips_in_pot, 1)
        position = self._position_factor(state)

        aggression = self._aggression_level(opponents, to_call)
        fight_back = max(self._bully_level(opponents, to_call), 0.5 * aggression)
        station = self._any_station(opponents)
        fold_ratio = self._fold_equity_ratio(opponents)

        bet_ratio = min(1.0, to_call / max(1, pot - to_call)) if to_call > 0 else 0.0
        required = to_call / (pot + to_call) if to_call > 0 else 0.0

        raise_threshold = self.RAISE_EQUITY - self.FIGHT_BACK_RAISE_DISCOUNT * fight_back
        value_threshold = self.VALUE_BET_EQUITY - self.FIGHT_BACK_BET_DISCOUNT * fight_back
        if station:
            value_threshold -= self.STATION_VALUE_DISCOUNT
        call_threshold = required + self.CALL_MARGIN - self.FIGHT_BACK_CALL_DISCOUNT * fight_back

        m = self._m_eff(state)
        urgency = self._urgency(m)
        caution = self._deep_caution(m)
        value_threshold -= self.URGENCY_VALUE_DISCOUNT * urgency
        call_threshold += self.DEEP_CALL_EXTRA * caution
        raise_threshold += self.DEEP_RAISE_EXTRA * caution
        if to_call > 0:
            call_threshold += CALL_SHIFT_BY_TYPE[self.tracker.classify(self._bettor(opponents).id)]

        # Equity against the range their bet implies (any hand if nobody has bet)
        ranges = self._opponent_ranges(opponents, to_call, bet_ratio)
        thresholds = [raise_threshold, value_threshold] + ([call_threshold] if to_call > 0 else [])
        equity = self._equity(hole, board, len(opponents), ranges, thresholds)
        equity += (position - 0.5) * self.POSITION_EQUITY_WEIGHT  # Acting last is worth a little
        self._decent_hand = equity >= self.DECENT_HAND_EQUITY

        # Pot committed: no more folding on a whim, but only shove with a hand that deserves it
        committed_shove = self.SHORT_COMMITTED_SHOVE_EQUITY if m <= self.SHORT_COMMIT_M else self.COMMITTED_SHOVE_EQUITY
        if self._committed_fraction() > self._commit_threshold(m):
            if equity >= committed_shove:
                return self._all_in(state, to_call)
            if to_call == 0:
                return Action.check()
            return Action.call() if equity >= required else Action.fold()

        outs = count_outs(hole, board)

        if to_call > 0:
            pot_after_call = pot + to_call

            if equity >= raise_threshold:
                fraction = self._bet_fraction(equity, fight_back)
                return self._sized_raise(state, fraction, to_call, pot_after_call)

            # Big combination draws sometimes raise as a semi-bluff
            if outs >= self.COMBO_DRAW_OUTS and not station:
                frequency = min(self.BLUFF_MAX_FREQ, self.SEMI_BLUFF_RAISE_FREQ * fold_ratio)
                if self._rng.random() < frequency:
                    return self._sized_raise(state, self.SEMI_BLUFF_FRACTION, to_call, pot_after_call, bluff=True)

            # Draws are worth a bit more when both stacks are deep (we win more when we hit)
            needed = call_threshold
            opp_stack = max(p.chips_in_stack for p in opponents)
            deep = min(stack, opp_stack) > self.IMPLIED_ODDS_STACK_POTS * pot_after_call
            if outs >= self.SEMI_BLUFF_MIN_OUTS and deep:
                needed = required * (1 - self.IMPLIED_ODDS_BONUS) + self.CALL_MARGIN - self.FIGHT_BACK_CALL_DISCOUNT * fight_back

            if equity >= needed:
                return Action.call()

            return Action.fold()

        # Checked to us: value bet strong hands
        if equity >= value_threshold:
            return self._sized_raise(state, self._bet_fraction(equity, fight_back), to_call, pot)

        # Everyone left gives up to bets: just bet, whatever we hold
        if not station and len(opponents) <= 2 and self._all_fold_prone(opponents):
            if self._rng.random() < self.EXPLOIT_BET_FREQ:
                return self._sized_raise(state, self.EXPLOIT_BET_FRACTION, to_call, pot, bluff=True)

        if not station:
            # Continuation bet after raising preflop, mostly against few opponents
            if self._board_size == 3 and self._was_aggressor and len(opponents) <= 2:
                if self._rng.random() < min(self.BLUFF_MAX_FREQ, self.CBET_BASE_FREQ * (1 + 0.5 * urgency) * fold_ratio):
                    return self._sized_raise(state, self.CBET_FRACTION, to_call, pot, bluff=True)

            # Short on chips: a hand with some life bets to win the pot now rather than checking it away
            if urgency > 0 and equity >= self.DECENT_HAND_EQUITY and len(opponents) <= 2:
                if self._rng.random() < min(self.BLUFF_MAX_FREQ, self.URGENCY_BLUFF_FREQ * urgency * fold_ratio):
                    return self._sized_raise(state, self.CBET_FRACTION, to_call, pot, bluff=True)

            # Semi-bluff with a good draw
            if outs >= self.SEMI_BLUFF_MIN_OUTS:
                if self._rng.random() < min(self.BLUFF_MAX_FREQ, self.SEMI_BLUFF_BASE_FREQ * (1 + 0.5 * urgency) * fold_ratio):
                    return self._sized_raise(state, self.SEMI_BLUFF_FRACTION, to_call, pot, bluff=True)

        return Action.check()

    def _bet_fraction(self, equity: float, fight_back: float) -> float:
        """How much of the pot to bet: bigger for stronger hands, bigger again when bullied."""
        strength = max(0.0, min(1.0, (equity - 0.5) / 0.5))
        fraction = self.MIN_BET_FRACTION + (self.MAX_BET_FRACTION - self.MIN_BET_FRACTION) * strength
        fraction += self.FIGHT_BACK_SIZE_BONUS * fight_back
        return min(fraction, self.MAX_BET_FRACTION_BULLIED)

    def _sized_raise(self, state: GameState, fraction: float, to_call: int, pot: int, bluff: bool = False) -> Action:
        """Raises `fraction` of the pot (randomised a little). Bluffs never risk much of our stack."""
        stack = state.my_player.chips_in_stack
        remaining = stack - to_call
        if remaining <= 0:
            return Action.check() if to_call == 0 else Action.call()

        noise = 1 + self._rng.uniform(-self.BET_SIZE_NOISE, self.BET_SIZE_NOISE)
        amount = int(pot * fraction * noise)
        amount = max(amount, state.min_raise, self._big_blind(state))

        share_cap = self.BLUFF_MAX_STACK_SHARE
        if self._deep_caution(self._m_eff(state)) > 0:
            share_cap = min(share_cap, self.DEEP_BLUFF_STACK_SHARE)
        if bluff and amount > share_cap * remaining:
            return Action.check() if to_call == 0 else Action.call()

        # Raising (almost) everything we have is just an all-in
        if amount >= remaining or remaining - amount < self._big_blind(state):
            return self._all_in(state, to_call)

        # A bet that takes us past the commitment line is an all-in, because we'd be shoving next street anyway
        if self._start_chips > 0:
            committed = (self._start_chips - (remaining - amount)) / self._start_chips
            if committed > self._commit_threshold(self._m_eff(state)):
                return self._all_in(state, to_call)

        return self._raise_action(amount)

    # ------------------------------------------------------------------ helpers

    def _equity(self, hole, board, n_opponents: int, ranges: list[float], thresholds: list[float]) -> float:
        """Monte Carlo equity, with extra samples when the result is close to a decision threshold."""
        equity = estimate_equity(hole, board, n_opponents, self.EQUITY_SAMPLES, self._rng, ranges)

        if any(abs(equity - t) < self.EQUITY_UNCERTAIN_BAND for t in thresholds):
            extra = estimate_equity(hole, board, n_opponents, self.EXTRA_SAMPLES, self._rng, ranges)
            total = self.EQUITY_SAMPLES + self.EXTRA_SAMPLES
            equity = (equity * self.EQUITY_SAMPLES + extra * self.EXTRA_SAMPLES) / total

        return equity

    def _range_min_chen(self, player_id: int | None, size_ratio: float) -> float:
        """The weakest Chen score we assume a player holds when they bet this much."""
        t = self.tracker
        value = (
            self.RANGE_BASE
            + self.RANGE_SIZE_WEIGHT * size_ratio
            - self.RANGE_LOOSE_WEIGHT * (t.vpip(player_id) - t.PRIOR_VPIP)
            + self.RANGE_PASSIVE_WEIGHT * (t.PRIOR_AGGR_FREQ - t.aggression_freq(player_id))
            + self.RANGE_TIGHT_WEIGHT * (t.PRIOR_PFR - t.pfr(player_id))
        )
        value += RANGE_SHIFT_BY_TYPE[t.classify(player_id)]
        return max(0.0, min(self.RANGE_MAX, value))

    def _opponent_ranges(self, opponents: list[Player], to_call: int, size_ratio: float) -> list[float]:
        """Minimum Chen score per opponent: the bettor holds a stronger hand than random, the rest could hold anything."""
        if to_call <= 0:
            return [0.0] * len(opponents)

        bettor = self._bettor(opponents)
        minimum = self._range_min_chen(bettor.id, size_ratio)
        return [minimum if p is bettor else 0.0 for p in opponents]

    def _preflop_ranges(self, state: GameState, opponents: list[Player], to_call: int, bb: int) -> list[float]:
        """Minimum Chen per opponent facing a big preflop bet, using how often the bettor shoves."""
        bettor = self._bettor(opponents)
        t = self.tracker
        kind = t.classify(bettor.id)
        short = bettor.chips_in_stack + bettor.chips_bet <= self.PUSH_FOLD_BB * bb
        share = t.shove_share(bettor.id, short)
        if kind == SHOVER:
            share = 1.0                    # Any two cards
        elif kind == MANIAC:
            share = max(share, 0.5)
        elif kind in (NIT, FOLDER) and not short:
            share = min(share, 0.10)       # Only goes in with the goods
        if short:
            share = max(share, self.SHORT_SHOVE_SHARE if kind in (UNKNOWN, TIGHT_SHOVER, SHOVER) else 0.0)
        minimum = strength_for_top_share(share)
        return [minimum if p is bettor else 0.0 for p in opponents]

    def _fold_equity_ratio(self, opponents: list[Player], preflop: bool = False) -> float:
        """How likely they all fold to a bet, relative to what we'd assume for strangers (1 = average)."""
        ratio = 1.0
        for player in opponents:
            kind = self.tracker.classify(player.id)
            prior = FOLD_PRIOR_BY_TYPE[kind]
            if kind == TIGHT_SHOVER and player.chips_in_stack + player.chips_bet <= self.PUSH_FOLD_BB * self._bb:
                prior = 0.30               # Short, these shove any hand
            ratio *= self.tracker.fold_prob(player.id, preflop, prior) / self.tracker.FOLD_PRIOR

        return max(0.0, min(2.0, ratio))

    def _any_station(self, opponents: list[Player]) -> bool:
        """Anyone who won't fold to a bluff: calling stations, maniacs and any-two-card shovers."""
        return any(self.tracker.classify(p.id) in (STATION, SHOVER, MANIAC) for p in opponents)

    def _m_eff(self, state: GameState) -> float:
        """Our chips in 'big blinds' where antes count: how many orbits-worth of cost we can pay, scaled to big blinds."""
        me = state.my_player
        bb = self._big_blind(state)
        small = state.small_blind or bb // 2
        cost = small + bb + state.ante * len(state.players)
        return (me.chips_in_stack + me.chips_bet) / max(1.0, cost) * 1.5

    def _deep_caution(self, m: float) -> float:
        """0 when stacks are short or medium, up to 1 when we are very deep (a big mistake would end the tournament early)."""
        span = self.DEEP_CAUTION_FULL_M - self.DEEP_CAUTION_START_M
        return max(0.0, min(1.0, (m - self.DEEP_CAUTION_START_M) / span))

    def _push_share(self, m: float, n_opponents: int) -> float:
        """Share of hands to shove first in, from the chart, trimmed for the players still to act."""
        chart = self.PUSH_CHART
        if m <= chart[0][0]:
            share = chart[0][1]
        elif m >= chart[-1][0]:
            share = chart[-1][1] * max(0.0, 1 - (m - chart[-1][0]) / 8.0)
        else:
            share = chart[-1][1]
            for (m0, s0), (m1, s1) in zip(chart, chart[1:]):
                if m0 <= m <= m1:
                    share = s0 + (s1 - s0) * (m - m0) / (m1 - m0)
                    break
        return share * max(0.3, 1 - self.PUSH_MULTIWAY_PENALTY * max(0, n_opponents - 1))

    def _all_fold_prone(self, opponents: list[Player], preflop: bool = False) -> bool:
        """Every opponent still in folds to bets often enough that we can just bet."""
        if not opponents:
            return False
        for player in opponents:
            kind = self.tracker.classify(player.id)
            if kind in (STATION, SHOVER, MANIAC):
                return False
            if self.tracker.fold_prob(player.id, preflop, FOLD_PRIOR_BY_TYPE[kind]) < self.EXPLOIT_MIN_FOLD:
                return False
        return True

    def _urgency(self, m: float) -> float:
        """0 with a comfortable stack, up to 1 when the blinds are about to finish us."""
        span = self.URGENCY_START_M - self.URGENCY_FULL_M
        return max(0.0, min(1.0, (self.URGENCY_START_M - m) / span))

    def _commit_threshold(self, m: float) -> float:
        """Share of our chips in the pot at which we stop folding. Short stacks are committed after half."""
        return self.SHORT_COMMIT_THRESHOLD if m <= self.SHORT_COMMIT_M else self.COMMIT_THRESHOLD

    @staticmethod
    def _covers_all(state: GameState, opponents: list[Player]) -> bool:
        me = state.my_player
        mine = me.chips_in_stack + me.chips_bet
        return all(mine >= 1.5 * (p.chips_in_stack + p.chips_bet) for p in opponents)

    @staticmethod
    def _is_me(player: Player, me: Player) -> bool:
        return player is me or (me.id is not None and player.id == me.id)

    def _opponents(self, state: GameState) -> list[Player]:
        me = state.my_player
        return [p for p in state.players if not self._is_me(p, me) and not p.has_folded]

    @staticmethod
    def _bettor(opponents: list[Player]) -> Player:
        """Whoever has put in the most is the one we're facing."""
        return max(opponents, key=lambda p: p.chips_bet)

    @staticmethod
    def _big_blind(state: GameState) -> int:
        return state.big_blind or state.min_raise or 1

    @staticmethod
    def _to_call(state: GameState) -> int:
        me = state.my_player
        highest_bet = max([me.chips_bet] + [p.chips_bet for p in state.players])
        return max(0, min(highest_bet - me.chips_bet, me.chips_in_stack))

    def _aggression_level(self, opponents: list[Player], to_call: int) -> float:
        """0 for a passive/unknown table, up to 1 for a very aggressive one."""
        if not opponents:
            return 0.0

        if to_call > 0:
            aggression = self.tracker.aggression(self._bettor(opponents).id)
        else:
            aggression = max(self.tracker.aggression(p.id) for p in opponents)

        span = self.AGGRESSION_CEILING - self.AGGRESSION_FLOOR
        return max(0.0, min(1.0, (aggression - self.AGGRESSION_FLOOR) / span))

    def _bully_level(self, opponents: list[Player], to_call: int) -> float:
        """0 if we stand up to the table, up to 1 if the player we face keeps pushing us off hands."""
        if not opponents:
            return 0.0

        if to_call > 0:
            return self.tracker.bully_level(self._bettor(opponents).id)

        return max(self.tracker.bully_level(p.id) for p in opponents)

    def _position_factor(self, state: GameState) -> float:
        """0 = worst position (early seats / blinds), 1 = best (the button).

        Assumes state.players is in seating order. If the order can't be used,
        falls back to the blind markers, and then to a neutral 0.5.
        """
        me = state.my_player
        table = list(state.players)

        my_index = next((i for i, p in enumerate(table) if self._is_me(p, me)), None)
        small_blind_index = next((i for i, p in enumerate(table) if p.blind is Blind.SMALL), None)

        if my_index is None or small_blind_index is None or len(table) < 2:
            if me.blind is Blind.SMALL:
                return 0.2
            if me.blind is Blind.BIG:
                return 0.3
            return 0.5

        n = len(table)
        offset = (my_index - small_blind_index) % n  # 0 = small blind, 1 = big blind, n-1 = button

        if n == 2:
            return 0.8 if offset == 0 else 0.3

        if offset == 0:
            return 0.2
        if offset == 1:
            return 0.3

        late_seats = n - 2
        if late_seats == 1:
            return 1.0

        return 0.35 + 0.65 * (offset - 2) / (late_seats - 1)

    # ------------------------------------------------------------------ actions

    def _raise_action(self, amount: int) -> Action:
        """Every raise goes through here so we know when we've raised."""
        self._last_raise = True
        return Action.raise_by(amount)

    def _raise(self, state: GameState, amount: float, to_call: int) -> Action:
        """Raise by at least double the big blind; if that's (nearly) all we have, go all in."""
        stack = state.my_player.chips_in_stack
        remaining = stack - to_call
        if remaining <= 0:
            return Action.check() if to_call == 0 else Action.call()

        bb = self._big_blind(state)
        amount = max(int(amount), 2 * bb, state.min_raise)
        if amount >= remaining or remaining - amount < bb:
            return self._all_in(state, to_call)

        return self._raise_action(amount)

    def _all_in(self, state: GameState, to_call: int) -> Action:
        amount = state.my_player.chips_in_stack - to_call
        if amount > 0:
            return self._raise_action(amount)

        return Action.check() if to_call == 0 else Action.call()


# Create one persistent bot instance
_bot = PokerBot()


try:
    PokerBot.REPORT_LIMIT[0] = int(os.environ.get("CLAUDE_REPORTS", PokerBot.REPORT_LIMIT[0]))
except ValueError:
    pass


for _item in os.environ.get("CLAUDE_PARAMS", "").split(","):
    if "=" in _item:  # Used by tune.py to try settings without editing this file
        _name, _value = _item.split("=", 1)
        for _cls in (PokerBot, OpponentTracker):
            if hasattr(_cls, _name):
                setattr(_cls, _name, type(getattr(_cls, _name))(float(_value)) if not isinstance(getattr(_cls, _name), (tuple, list, bool)) else (_value == "1"))


def myAI(state: GameState) -> Action:
    try:
        return _bot.decide(state)
    except Exception:
        # Never lose a hand to a bug: check if it's free, otherwise fold
        me = state.my_player
        highest = max([me.chips_bet] + [p.chips_bet for p in state.players])
        return Action.check() if highest <= me.chips_bet else Action.fold()