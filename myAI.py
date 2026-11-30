import math
import json
import os
import random
import sys
import time
import traceback
from bisect import bisect_left
from itertools import combinations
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


_SUIT_INDEX = {suit: i for i, suit in enumerate(Suit)}
_CARD_CODE = {card: _RANK_VALUE[card.rank] * 4 + _SUIT_INDEX[card.suit] for card in _FULL_DECK}  # rank value * 4 + suit
_ALL_CODES = [_CARD_CODE[card] for card in _FULL_DECK]


def _build_straight_table() -> list[int]:
    """For every set of ranks (bit r = rank r, bit 1 = an ace playing low) the top card of the best straight, or 0."""
    table = [0] * (1 << 15)
    for mask in range(1 << 15):
        for high in range(14, 4, -1):
            need = 31 << (high - 4)
            if mask & need == need:
                table[mask] = high
                break
    return table


_STRAIGHT_TOP = _build_straight_table()
_DESC: dict[int, tuple] = {}


def _desc(mask: int) -> tuple:
    """The ranks in a rank bitmask, highest first (cached)."""
    ranks = _DESC.get(mask)
    if ranks is None:
        ranks = tuple(r for r in range(14, 1, -1) if (mask >> r) & 1)
        _DESC[mask] = ranks
    return ranks


def _eval_codes(codes) -> tuple:
    """evaluate_hand on integer card codes (rank value * 4 + suit): same scores, several times faster."""
    counts = [0] * 15
    suit_count = [0, 0, 0, 0]
    suit_mask = [0, 0, 0, 0]
    mask = 0
    for code in codes:
        rank = code >> 2
        suit = code & 3
        counts[rank] += 1
        suit_count[suit] += 1
        suit_mask[suit] |= 1 << rank
        mask |= 1 << rank

    flush = 0
    for suit in range(4):
        if suit_count[suit] >= 5:
            flush = suit_mask[suit]
            break
    if flush:
        top = _STRAIGHT_TOP[flush | (((flush >> 14) & 1) << 1)]
        if top:
            return (8, top)

    quad = 0
    trips = []
    pairs = []
    for rank in range(14, 1, -1):
        n = counts[rank]
        if n == 4:
            quad = rank
        elif n == 3:
            trips.append(rank)
        elif n == 2:
            pairs.append(rank)

    if quad:
        return (7, quad, next(r for r in _desc(mask) if r != quad))
    if trips and (len(trips) > 1 or pairs):
        return (6, trips[0], trips[1] if len(trips) > 1 else pairs[0])
    if flush:
        return (5, *_desc(flush)[:5])
    top = _STRAIGHT_TOP[mask | (((mask >> 14) & 1) << 1)]
    if top:
        return (4, top)
    if trips:
        t = trips[0]
        return (3, t, *[r for r in _desc(mask) if r != t][:2])
    if len(pairs) >= 2:
        p1, p2 = pairs[0], pairs[1]
        return (2, p1, p2, next(r for r in _desc(mask) if r != p1 and r != p2))
    if pairs:
        p = pairs[0]
        return (1, p, *[r for r in _desc(mask) if r != p][:3])
    return (0, *_desc(mask)[:5])


def evaluate_hand(cards: Iterable[Card]) -> tuple:
    """Scores the best 5-card hand in 5 to 7 cards. Higher tuples beat lower ones.

    The first number is the category: 0 high card, 1 pair, 2 two pair, 3 trips,
    4 straight, 5 flush, 6 full house, 7 quads, 8 straight flush.
    """
    return _eval_codes([_CARD_CODE[c] for c in cards])


def count_outs(hole_cards: Iterable[Card], community_cards: Iterable[Card]) -> int:
    """Count unique unseen cards that give us a straight/flush (or better).

    Unlike the old 9+4 heuristic, this enumerates the remaining deck so a card
    that completes both a straight and a flush is counted once. Board-only
    straights/flushes are not counted as our private draw.
    """
    hole = list(hole_cards)
    board = list(community_cards)
    if len(board) not in (3, 4) or len(hole) != 2:
        return 0

    known = {_CARD_CODE[c] for c in hole + board}
    current = _eval_codes([_CARD_CODE[c] for c in hole + board])
    if current[0] >= 4:
        return 0

    outs = 0
    board_codes = [_CARD_CODE[c] for c in board]
    for code in _ALL_CODES:
        if code in known:
            continue
        after = _eval_codes([_CARD_CODE[c] for c in hole + board] + [code])
        if after[0] < 4:
            continue
        # On the turn, also ensure the made straight/flush is not simply the
        # five-card community board that every remaining player shares.
        board_after = _eval_codes(board_codes + [code]) if len(board) == 4 else None
        if board_after is not None and after <= board_after:
            continue
        outs += 1
    return outs


# Wall-clock budget: every decision has to come in well under the 1 second limit, even on a slow machine
_DEADLINE = [float("inf")]
_MIN_SAMPLES = 40
_PAIR_SCORES: list = []


def _pair_scores() -> list:
    """Every two-card hand as (starting-hand score, code, code), built once on first use."""
    if not _PAIR_SCORES:
        for i in range(len(_FULL_DECK)):
            for j in range(i + 1, len(_FULL_DECK)):
                _PAIR_SCORES.append((hand_score((_FULL_DECK[i], _FULL_DECK[j])), _ALL_CODES[i], _ALL_CODES[j]))
    return _PAIR_SCORES


def _sample_joint_range_hands(
    candidates: dict[int, list[tuple[int, int]]],
    deck: list[int] | set[int],
    rng,
    rejection_attempts: int = 32,
    *, prefiltered: bool = False,
) -> dict[int, tuple[int, int]] | None:
    """Sample mutually compatible opponent hands from all supplied ranges.

    Independent range draws are accepted only when every dealt card is unique.
    Rejection sampling therefore preserves each opponent's range distribution
    conditional on the real-card, no-collision constraint. A randomized
    backtracking fallback handles rare cases where rejection is inefficient.

    Returns None only when no disjoint assignment exists (for example, four
    players all restricted to the six AA combinations). Callers can then relax
    the least-supported range explicitly rather than silently randomizing a
    player because a greedy earlier choice happened to consume their combos.
    """
    if not candidates:
        return {}

    available = deck if prefiltered else set(deck)
    options = candidates if prefiltered else {
        player_index: [
            pair for pair in player_options
            if len(pair) == 2 and pair[0] != pair[1]
            and pair[0] in available and pair[1] in available
        ]
        for player_index, player_options in candidates.items()
    }
    if any(not player_options for player_options in options.values()):
        return None

    player_indices = list(options)

    # Exact rejection sampler: each joint proposal is drawn from the product
    # of the individual ranges; conditioning on no card collisions is the
    # correct joint distribution for cards dealt without replacement.
    for _ in range(max(1, rejection_attempts)):
        selected: dict[int, tuple[int, int]] = {}
        used: set[int] = set()
        valid = True
        for player_index in player_indices:
            player_options = options[player_index]
            pair = player_options[rng.randrange(len(player_options))]
            if pair[0] in used or pair[1] in used:
                valid = False
                break
            selected[player_index] = pair
            used.update(pair)
        if valid:
            return selected

    # Rare high-collision fallback. Search the smallest ranges first and
    # randomize candidate order so we do not repeatedly privilege one hand.
    order = sorted(player_indices, key=lambda index: len(options[index]))
    used: set[int] = set()
    selected: dict[int, tuple[int, int]] = {}
    search_nodes = [0]
    node_limit = 25000

    def assign(depth: int) -> bool:
        if depth >= len(order):
            return True
        search_nodes[0] += 1
        if search_nodes[0] > node_limit:
            return False

        player_index = order[depth]
        feasible = [
            pair for pair in options[player_index]
            if pair[0] not in used and pair[1] not in used
        ]
        rng.shuffle(feasible)
        for pair in feasible:
            selected[player_index] = pair
            used.update(pair)
            if assign(depth + 1):
                return True
            used.remove(pair[0])
            used.remove(pair[1])
            selected.pop(player_index, None)
        return False

    return selected if assign(0) else None


def _expand_joint_range_options(
    options: list[tuple[int, int]],
    deck: list[int] | set[int],
) -> list[tuple[int, int]]:
    """Widen a constrained range by the next weaker combinations.

    Used only when several individually valid opponent ranges have no possible
    joint deal. This is safer than silently replacing one opponent with any two.
    """
    if not options:
        return options
    existing = set(options)
    scored = _pair_scores()
    weakest_score = min(
        (score for score, a, b in scored if (a, b) in existing),
        default=float('-inf'),
    )
    available = set(deck)
    extra = [
        (a, b) for score, a, b in sorted(scored, reverse=True)
        if score < weakest_score and a in available and b in available
        and (a, b) not in existing
    ]
    if not extra:
        return options
    batch = max(8, min(64, len(options) // 3 or 8))
    return options + extra[:batch]


def estimate_equity(
    hole_cards: Iterable[Card],
    community_cards: Iterable[Card],
    n_opponents: int,
    samples: int = 1000,
    rng=None,
    opponent_min_chen: list[float] | None = None,
    opponent_range_modes: list[str] | None = None,
    return_samples: bool = False,
    pot_layers: list[tuple[float, tuple[int, ...]]] | None = None,
    board_range: tuple[int, list] | None = None,
):
    """Monte Carlo showdown share against action-conditioned opponent ranges.

    `opponent_range_modes` can contain:
      * "basic_strong": exact top-three-tier range of the supplied baseline bot;
      * "basic_weak": the complement of that range;
      * "random" / "any_two": unrestricted cards.

    Cards are dealt without replacement. Range candidates are re-filtered against
    blockers each trial, so a collision never silently turns a tight range into
    a random hand. The wall-clock deadline limits work on slower tournament hosts.
    """
    rng = rng if rng is not None else random
    hole = [_CARD_CODE[c] for c in hole_cards]
    board = [_CARD_CODE[c] for c in community_cards]
    known = set(hole) | set(board)
    if len(known) != len(hole) + len(board):
        raise ValueError("Duplicate known cards")
    deck = [code for code in _ALL_CODES if code not in known]

    missing = 5 - len(board)
    n_opponents = max(0, min(n_opponents, (len(deck) - missing) // 2))
    if n_opponents == 0:
        result = 1.0
        return (result, 0) if return_samples else result

    min_chens = list(opponent_min_chen or [])[:n_opponents]
    min_chens += [0.0] * (n_opponents - len(min_chens))
    modes = list(opponent_range_modes or [])[:n_opponents]
    modes += [""] * (n_opponents - len(modes))

    scored = None
    candidates: dict[int, list[tuple[int, int]]] = {}
    for i, (minimum, mode) in enumerate(zip(min_chens, modes)):
        if board_range is not None and i == board_range[0]:
            candidates[i] = board_range[1]
            continue
        if mode == "basic_strong":
            base = _BASIC_PAIR_CODES
            options = list(base)
        elif mode == "basic_weak":
            options = list(_NONBASIC_PAIR_CODES)
        elif minimum > 0 and mode not in ("random", "any_two"):
            if scored is None:
                scored = _pair_scores()
            options = [(a, b) for score, a, b in scored if score >= minimum]
        else:
            continue

        # Block known hole/board cards before sampling. Opponent-vs-opponent
        # blockers are checked afresh for every trial below.
        options = [(a, b) for a, b in options if a not in known and b not in known]
        if options:
            candidates[i] = options

    # A layer is (pot_amount, eligible_opponent_indices). Hero is implicitly
    # eligible in every supplied layer. The denominator is only the money hero
    # can actually win; unmatchable side-pot layers are deliberately omitted.
    valid_layers = []
    if pot_layers:
        for amount, eligible in pot_layers:
            indices = tuple(i for i in eligible if isinstance(i, int) and 0 <= i < n_opponents)
            amount = max(0.0, float(amount))
            if amount > 0 and indices:
                valid_layers.append((amount, indices))
    layer_total = sum(amount for amount, _ in valid_layers)

    active_candidates = dict(candidates)
    wins = 0.0
    done = 0
    for _ in range(max(1, samples)):
        if done >= _MIN_SAMPLES and done % 20 == 0 and time.perf_counter() > _DEADLINE[0]:
            break
        done += 1

        remaining = set(deck)
        hands: list[tuple[int, int] | None] = [None] * n_opponents

        # Assign every range-constrained opponent jointly. The old greedy deal
        # could consume the only combinations available to a later opponent;
        # it then silently dealt that player a random hand, widening their range
        # and inflating our multiway equity.
        joint_hands = _sample_joint_range_hands(active_candidates, remaining, rng, prefiltered=True)
        while joint_hands is None and active_candidates:
            # The supplied opponent ranges are mutually impossible for this
            # blocker configuration. Widen the narrowest range by the next
            # weaker starting-hand combinations first. Only remove a constraint
            # if that range has no weaker combinations left to add.
            least_supported = min(
                active_candidates, key=lambda index: len(active_candidates[index])
            )
            current_options = active_candidates[least_supported]
            expanded = _expand_joint_range_options(current_options, remaining)
            if len(expanded) > len(current_options):
                active_candidates[least_supported] = expanded
            else:
                active_candidates.pop(least_supported)
            joint_hands = _sample_joint_range_hands(active_candidates, remaining, rng, prefiltered=True)
        if joint_hands:
            for i, hand in joint_hands.items():
                hands[i] = hand
                remaining.remove(hand[0])
                remaining.remove(hand[1])

        open_seats = [i for i, hand in enumerate(hands) if hand is None]
        draw_count = missing + 2 * len(open_seats)
        drawn = rng.sample(list(remaining), draw_count)
        full_board = board + drawn[:missing]
        for k, i in enumerate(open_seats):
            j = missing + 2 * k
            hands[i] = (drawn[j], drawn[j + 1])

        mine = _eval_codes(hole + full_board)
        opponent_values = []
        for hand in hands:
            assert hand is not None
            opponent_values.append(_eval_codes([hand[0], hand[1]] + full_board))

        if layer_total > 0:
            # Multiway side pots do not require beating every opponent to win
            # something. Evaluate each layer against only the players eligible
            # for that layer, then express expected payout as a share of the
            # total pot hero can contest.
            payout_share = 0.0
            for amount, eligible in valid_layers:
                best = max(opponent_values[i] for i in eligible)
                ties = sum(1 for i in eligible if opponent_values[i] == best)
                if mine > best:
                    payout_share += amount
                elif mine == best:
                    payout_share += amount / (ties + 1)
            wins += payout_share / layer_total
        else:
            best_opponent = max(opponent_values) if opponent_values else None
            if best_opponent is None or mine > best_opponent:
                wins += 1.0
            elif mine == best_opponent:
                ties = sum(1 for value in opponent_values if value == best_opponent)
                wins += 1.0 / (ties + 1)

    result = wins / max(1, done)
    return (result, done) if return_samples else result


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


# Exact first-three-tier continue/shove range of the benchmark bot supplied
# with the project (98 of the 1,326 possible starting-card combinations).
_BASIC_TIERS = (
    {"AA", "KK", "QQ", "JJ", "AKs"},
    {"AQs", "TT", "AK", "AJs", "KQs", "99"},
    {"ATs", "AQ", "KJs", "88", "KTs", "QJs"},
)
_BASIC_HANDS = set().union(*_BASIC_TIERS)

def _code_hand_label(a: int, b: int) -> str:
    ra, rb = a >> 2, b >> 2
    high, low = max(ra, rb), min(ra, rb)
    label = _RANK_LETTER_BY_VALUE[high] + _RANK_LETTER_BY_VALUE[low]
    if high != low:
        label += "s" if (a & 3) == (b & 3) else ""
    return label

_RANK_LETTER_BY_VALUE = {i + 2: ch for i, ch in enumerate("23456789TJQKA")}
_BASIC_PAIR_CODES = []
_NONBASIC_PAIR_CODES = []
for _i, _a in enumerate(_ALL_CODES):
    for _b in _ALL_CODES[_i + 1:]:
        (_BASIC_PAIR_CODES if _code_hand_label(_a, _b) in _BASIC_HANDS else _NONBASIC_PAIR_CODES).append((_a, _b))
assert len(_BASIC_PAIR_CODES) == 98, f"benchmark range should contain 98 combos, got {len(_BASIC_PAIR_CODES)}"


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


# Heads-up equity against pocket pairs and against the benchmark premium
# range, respectively. Average 3,072 simulated boards per hand-class matchup,
# weighted by legal opponent combinations after blocking hero's hole cards.
_PUSH_POLICY_EQUITY = {
    "22": (0.1881, 0.3694),
    "32s": (0.1834, 0.2871),
    "32o": (0.1444, 0.2497),
    "42s": (0.2024, 0.2845),
    "42o": (0.1622, 0.2521),
    "52s": (0.2190, 0.2943),
    "52o": (0.1795, 0.2550),
    "62s": (0.2202, 0.2818),
    "62o": (0.1799, 0.2417),
    "72s": (0.2209, 0.2688),
    "72o": (0.1834, 0.2314),
    "82s": (0.2384, 0.2696),
    "82o": (0.1978, 0.2353),
    "92s": (0.2479, 0.2759),
    "92o": (0.2099, 0.2365),
    "T2s": (0.2682, 0.2776),
    "T2o": (0.2290, 0.2390),
    "J2s": (0.2800, 0.2846),
    "J2o": (0.2406, 0.2540),
    "Q2s": (0.2922, 0.2906),
    "Q2o": (0.2519, 0.2521),
    "K2s": (0.3013, 0.3130),
    "K2o": (0.2615, 0.2736),
    "A2s": (0.3255, 0.3564),
    "A2o": (0.2872, 0.3186),
    "33": (0.2437, 0.3698),
    "43s": (0.2281, 0.3070),
    "43o": (0.1890, 0.2659),
    "53s": (0.2448, 0.3048),
    "53o": (0.2044, 0.2671),
    "63s": (0.2437, 0.2932),
    "63o": (0.2032, 0.2577),
    "73s": (0.2433, 0.2764),
    "73o": (0.2084, 0.2457),
    "83s": (0.2497, 0.2725),
    "83o": (0.2100, 0.2309),
    "93s": (0.2652, 0.2808),
    "93o": (0.2304, 0.2456),
    "T3s": (0.2834, 0.2844),
    "T3o": (0.2441, 0.2434),
    "J3s": (0.2906, 0.2926),
    "J3o": (0.2524, 0.2543),
    "Q3s": (0.3060, 0.2940),
    "Q3o": (0.2683, 0.2543),
    "K3s": (0.3129, 0.3149),
    "K3o": (0.2771, 0.2788),
    "A3s": (0.3354, 0.3570),
    "A3o": (0.3032, 0.3187),
    "44": (0.2955, 0.3759),
    "54s": (0.2675, 0.3162),
    "54o": (0.2341, 0.2869),
    "64s": (0.2673, 0.3072),
    "64o": (0.2310, 0.2734),
    "74s": (0.2734, 0.2947),
    "74o": (0.2330, 0.2574),
    "84s": (0.2761, 0.2845),
    "84o": (0.2380, 0.2475),
    "94s": (0.2783, 0.2772),
    "94o": (0.2419, 0.2475),
    "T4s": (0.2957, 0.2879),
    "T4o": (0.2596, 0.2449),
    "J4s": (0.3035, 0.2964),
    "J4o": (0.2706, 0.2572),
    "Q4s": (0.3195, 0.2980),
    "Q4o": (0.2853, 0.2587),
    "K4s": (0.3294, 0.3182),
    "K4o": (0.2959, 0.2816),
    "A4s": (0.3515, 0.3626),
    "A4o": (0.3165, 0.3247),
    "55": (0.3503, 0.3821),
    "65s": (0.2927, 0.3169),
    "65o": (0.2553, 0.2864),
    "75s": (0.3012, 0.3082),
    "75o": (0.2639, 0.2695),
    "85s": (0.2979, 0.3005),
    "85o": (0.2617, 0.2606),
    "95s": (0.3018, 0.2949),
    "95o": (0.2673, 0.2568),
    "T5s": (0.3071, 0.2879),
    "T5o": (0.2744, 0.2505),
    "J5s": (0.3187, 0.2966),
    "J5o": (0.2866, 0.2596),
    "Q5s": (0.3289, 0.2962),
    "Q5o": (0.2967, 0.2601),
    "K5s": (0.3465, 0.3255),
    "K5o": (0.3107, 0.2837),
    "A5s": (0.3685, 0.3672),
    "A5o": (0.3336, 0.3292),
    "66": (0.3990, 0.3816),
    "76s": (0.3196, 0.3132),
    "76o": (0.2839, 0.2826),
    "86s": (0.3211, 0.3122),
    "86o": (0.2915, 0.2749),
    "96s": (0.3252, 0.3057),
    "96o": (0.2894, 0.2688),
    "T6s": (0.3269, 0.2966),
    "T6o": (0.2962, 0.2613),
    "J6s": (0.3298, 0.2955),
    "J6o": (0.2965, 0.2572),
    "Q6s": (0.3469, 0.3019),
    "Q6o": (0.3099, 0.2608),
    "K6s": (0.3561, 0.3203),
    "K6o": (0.3232, 0.2849),
    "A6s": (0.3662, 0.3515),
    "A6o": (0.3338, 0.3165),
    "77": (0.4489, 0.3837),
    "87s": (0.3365, 0.3095),
    "87o": (0.3116, 0.2820),
    "97s": (0.3491, 0.3158),
    "97o": (0.3124, 0.2773),
    "T7s": (0.3511, 0.3077),
    "T7o": (0.3137, 0.2699),
    "J7s": (0.3482, 0.3060),
    "J7o": (0.3177, 0.2639),
    "Q7s": (0.3544, 0.2981),
    "Q7o": (0.3172, 0.2633),
    "K7s": (0.3640, 0.3243),
    "K7o": (0.3368, 0.2882),
    "A7s": (0.3855, 0.3539),
    "A7o": (0.3488, 0.3176),
    "88": (0.5046, 0.4005),
    "98s": (0.3673, 0.3188),
    "98o": (0.3325, 0.2901),
    "T8s": (0.3680, 0.3140),
    "T8o": (0.3372, 0.2768),
    "J8s": (0.3736, 0.3145),
    "J8o": (0.3415, 0.2760),
    "Q8s": (0.3758, 0.3053),
    "Q8o": (0.3446, 0.2679),
    "K8s": (0.3755, 0.3214),
    "K8o": (0.3495, 0.2870),
    "A8s": (0.3931, 0.3605),
    "A8o": (0.3599, 0.3160),
    "99": (0.5520, 0.4396),
    "T9s": (0.3974, 0.3349),
    "T9o": (0.3660, 0.3006),
    "J9s": (0.3934, 0.3346),
    "J9o": (0.3628, 0.2975),
    "Q9s": (0.3948, 0.3205),
    "Q9o": (0.3602, 0.2833),
    "K9s": (0.4003, 0.3341),
    "K9o": (0.3708, 0.3027),
    "A9s": (0.4008, 0.3639),
    "A9o": (0.3683, 0.3265),
    "TT": (0.6033, 0.4929),
    "JTs": (0.4186, 0.3454),
    "JTo": (0.3859, 0.3065),
    "QTs": (0.4196, 0.3361),
    "QTo": (0.3905, 0.3016),
    "KTs": (0.4202, 0.3595),
    "KTo": (0.3891, 0.3250),
    "ATs": (0.4266, 0.3959),
    "ATo": (0.3942, 0.3564),
    "JJ": (0.6510, 0.5520),
    "QJs": (0.4339, 0.3548),
    "QJo": (0.4015, 0.3208),
    "KJs": (0.4331, 0.3868),
    "KJo": (0.4015, 0.3505),
    "AJs": (0.4352, 0.4169),
    "AJo": (0.4056, 0.3883),
    "QQ": (0.7012, 0.6246),
    "KQs": (0.4450, 0.4008),
    "KQo": (0.4051, 0.3636),
    "AQs": (0.4429, 0.4702),
    "AQo": (0.4167, 0.4394),
    "KK": (0.7534, 0.7190),
    "AKs": (0.4590, 0.5561),
    "AKo": (0.4237, 0.5304),
    "AA": (0.8092, 0.8366),
}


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
        # Include even the weakest starting hand when the requested range is
        # effectively 100%; zero is not the bottom of this score scale.
        return _CHEN_TABLE[-1]
    return _scale_at(share * len(_CHEN_TABLE) - 0.5)


# ---------------------------------------------------------- Precomputed Nash ranges

class _NashPushFoldTables:
    """Cached, reduced chip-EV push/fold equilibrium approximation.

    The table is indexed by effective stack, active players, action-order
    position, and which active seats posted the blinds. Every live player can
    respond to a new shove: players who limped before the shove get another
    decision, so response order wraps around the table from the shover.

    This is still a compact approximation, not a full multi-player CFR solver.
    It uses hand-vs-random preflop equity as a fast hand-class proxy and an
    independent-caller model. Runtime calls are checked with card-aware Monte
    Carlo equity and the actual side-pot structure.
    """

    MIN_STACK_BIN = 1       # 0.5 BB
    MAX_STACK_BIN = 22      # 11 BB
    STACK_STEP = 0.5
    MAX_PLAYERS = 8
    ITERATIONS = 8
    RANGE_TILT = 1.10
    OVERCALL_PENALTY = 0.012

    def __init__(self):
        hand_classes = [
            (float(equity), _combos(key), key)
            for key, equity in _EQUITY_VS_RANDOM.items()
        ]
        self._hands = sorted(hand_classes, key=lambda item: item[0], reverse=True)
        self._total_combos = sum(item[1] for item in self._hands)
        self._cum_combos = []
        self._cum_equity = []
        count = 0
        equity_sum = 0.0
        for equity, combos, _key in self._hands:
            count += combos
            equity_sum += equity * combos
            self._cum_combos.append(count)
            self._cum_equity.append(equity_sum)
        self._table: dict[tuple, tuple[float, tuple[float, ...]]] = {}

    def _average_top_equity(self, share: float) -> float:
        share = max(0.0001, min(1.0, float(share)))
        target = share * self._total_combos
        index = bisect_left(self._cum_combos, target)
        if index >= len(self._hands):
            return self._cum_equity[-1] / self._total_combos
        previous_count = self._cum_combos[index - 1] if index else 0
        previous_sum = self._cum_equity[index - 1] if index else 0.0
        take = target - previous_count
        return (previous_sum + take * self._hands[index][0]) / target

    def _share_above_equity(self, threshold: float) -> float:
        if threshold <= self._hands[-1][0]:
            return 1.0
        if threshold > self._hands[0][0]:
            return 0.0
        combos = 0
        for equity, width, _key in self._hands:
            if equity < threshold:
                break
            combos += width
        return combos / self._total_combos

    def _call_share(self, shove_share: float, pot_odds: float, players_after: int) -> float:
        opponent_strength = self._average_top_equity(shove_share)
        required = pot_odds + self.OVERCALL_PENALTY * max(0, players_after)
        required += self.RANGE_TILT * (opponent_strength - 0.5)
        return max(0.001, min(0.95, self._share_above_equity(required)))

    @classmethod
    def _normalise_blinds(cls, blind_profile) -> tuple[float, ...]:
        profile = tuple(round(max(0.0, float(value)) * 2) / 2 for value in blind_profile)
        if not 2 <= len(profile) <= cls.MAX_PLAYERS:
            raise ValueError("Nash table requires 2-8 active players")
        return profile

    def _solve(self, stack_bb: float, blind_profile: tuple[float, ...], shover_position: int):
        players = len(blind_profile)
        shover_position = max(0, min(players - 1, int(shover_position)))

        def posted_blind(position: int) -> float:
            return blind_profile[position]

        # Previously posted blinds are already in the pot. The shover's own
        # blind is sunk, so it is not counted as money won relative to folding.
        pot_dead_money = sum(blind_profile)
        shover_posted = posted_blind(shover_position)
        profit_dead_money = max(0.0, pot_dead_money - shover_posted)
        shover_remaining = max(0.05, stack_bb - shover_posted)

        # The response order starts immediately left of the shover and wraps
        # around, allowing earlier limpers to call after facing the re-shove.
        caller_order = [
            (shover_position + offset) % players
            for offset in range(1, players)
        ]
        caller_costs = {
            p: max(0.05, stack_bb - posted_blind(p))
            for p in caller_order
        }
        caller_pot_odds = {
            p: caller_costs[p] / max(
                0.05, pot_dead_money + shover_remaining + caller_costs[p]
            )
            for p in caller_order
        }
        caller_after = {
            p: players - offset - 2
            for offset, p in enumerate(caller_order)
        }

        shove_share = 0.25
        call_shares = [0.0] * players
        for _ in range(self.ITERATIONS):
            for caller_position in caller_order:
                call_shares[caller_position] = self._call_share(
                    shove_share,
                    caller_pot_odds[caller_position],
                    caller_after[caller_position],
                )

            # Caller-count distribution and conditional expected contributions.
            # This retains player-specific blind costs without enumerating all
            # 2^N caller subsets for every one of the 1,326 starting combos.
            caller_probs = [call_shares[p] for p in caller_order]
            distribution = [1.0]
            for probability in caller_probs:
                next_distribution = [0.0] * (len(distribution) + 1)
                for count, mass in enumerate(distribution):
                    next_distribution[count] += mass * (1.0 - probability)
                    next_distribution[count + 1] += mass * probability
                distribution = next_distribution

            contribution_moment = [0.0] * len(distribution)
            range_share_moment = [0.0] * len(distribution)
            for i, caller_position in enumerate(caller_order):
                probability = caller_probs[i]
                without_i = [1.0]
                for j, other_probability in enumerate(caller_probs):
                    if i == j:
                        continue
                    next_without = [0.0] * (len(without_i) + 1)
                    for count, mass in enumerate(without_i):
                        next_without[count] += mass * (1.0 - other_probability)
                        next_without[count + 1] += mass * other_probability
                    without_i = next_without
                for caller_count in range(1, len(distribution)):
                    mass = probability * without_i[caller_count - 1]
                    contribution_moment[caller_count] += mass * caller_costs[caller_position]
                    range_share_moment[caller_count] += mass * call_shares[caller_position]

            conditional_contribution = [0.0] * len(distribution)
            conditional_range_share = [0.0] * len(distribution)
            for caller_count in range(1, len(distribution)):
                mass = distribution[caller_count]
                if mass > 1e-12:
                    conditional_contribution[caller_count] = contribution_moment[caller_count] / mass
                    conditional_range_share[caller_count] = (
                        range_share_moment[caller_count] / (mass * caller_count)
                    )

            # These quantities depend on the caller count, not on the shover's hand.
            range_shifts = [
                self.RANGE_TILT * (self._average_top_equity(share) - 0.5)
                for share in conditional_range_share
            ]
            new_shove_combos = 0
            for hand_equity, width, _key in self._hands:
                ev = distribution[0] * profit_dead_money
                for caller_count in range(1, len(distribution)):
                    mass = distribution[caller_count]
                    if mass <= 1e-12:
                        continue
                    range_shift = range_shifts[caller_count]
                    equity_when_called = max(0.01, min(0.99, hand_equity - range_shift))
                    multiway_equity = equity_when_called ** (1.0 + 0.70 * (caller_count - 1))
                    opponent_money = profit_dead_money + conditional_contribution[caller_count]
                    outcome_ev = (
                        multiway_equity * opponent_money
                        - (1.0 - multiway_equity) * shover_remaining
                    )
                    ev += mass * outcome_ev
                if ev > 0.0:
                    new_shove_combos += width

            new_shove_share = new_shove_combos / self._total_combos
            shove_share = 0.35 * shove_share + 0.65 * new_shove_share

        for caller_position in caller_order:
            call_shares[caller_position] = self._call_share(
                shove_share,
                caller_pot_odds[caller_position],
                caller_after[caller_position],
            )
        return max(0.0, min(1.0, shove_share)), tuple(call_shares)

    def _key(self, stack_bb: float, blind_profile, shover_position: int):
        profile = self._normalise_blinds(blind_profile)
        stack_bin = int(round(max(0.5, min(11.0, float(stack_bb)) / self.STACK_STEP)))
        stack_bin = max(self.MIN_STACK_BIN, min(self.MAX_STACK_BIN, stack_bin))
        position = max(0, min(len(profile) - 1, int(shover_position)))
        return stack_bin, profile, position

    def _get(self, stack_bb: float, blind_profile, shover_position: int):
        key = self._key(stack_bb, blind_profile, shover_position)
        cached = self._table.get(key)
        if cached is None:
            stack_bin, profile, position = key
            cached = self._solve(stack_bin * self.STACK_STEP, profile, position)
            self._table[key] = cached
        return cached

    def push_share(self, stack_bb: float, blind_profile, shover_position: int) -> float:
        return self._get(stack_bb, blind_profile, shover_position)[0]

    def call_share(
        self, stack_bb: float, blind_profile, shover_position: int, caller_position: int,
    ) -> float:
        shares = self._get(stack_bb, blind_profile, shover_position)[1]
        caller_position = max(0, min(len(shares) - 1, int(caller_position)))
        return shares[caller_position]


# Cache each stack, seat and blind configuration on first use.
_NASH_PUSH_FOLD = _NashPushFoldTables()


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

    __slots__ = (
        "vpip", "pfr", "aggr_streets", "call_streets", "continued_streets",
        "shove", "limp", "raise_bb", "bet_fracs", "start_stack",
        "preflop_raised", "preflop_called", "postflop_raised", "postflop_called",
    )

    def __init__(self):
        self.vpip = False
        self.pfr = False
        self.aggr_streets: set[int] = set()
        self.call_streets: set[int] = set()
        # Streets on which the player stayed in after facing one of our raises.
        # This is more precise than inferring calls from stack deltas.
        self.continued_streets: set[int] = set()
        self.shove = False
        self.limp = False
        self.raise_bb = 0.0                  # Size of their raise before the flop, in big blinds
        self.bet_fracs: dict[int, float] = {}  # Street -> size of their bet as a share of the pot
        self.start_stack = 0
        self.preflop_raised = False
        self.preflop_called = False
        self.postflop_raised: set[int] = set()
        self.postflop_called: set[int] = set()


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

    # Showdown learning. The cards players turn over are the one thing we can never infer from betting.
    SD_MIN_SAMPLES = 3          # shown hands needed before a player's hand floor is used
    SD_MAX_SAMPLES = 40         # keep only their most recent showdowns
    SD_FLOOR_QUANTILE = 0.25    # the "weakest typical" hand: a low quantile, not the single worst
    SD_BLUFF_PRIOR = 0.15       # share of late-street bettors we assume show nothing, before we know them
    SD_BLUFF_PRIOR_WEIGHT = 4

    USE_SHOWDOWN_INFO = True   # master switch for everything that reads shown hands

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

    @staticmethod
    def _price_key(pid, street, reopened, cost, final_pot):
        odds = cost / max(1, final_pot)
        return pid, street, reopened, sum(odds >= edge for edge in (0.20, 0.30, 0.40))

    def continue_rate(self, pid, street, reopened, cost, final_pot, prior):
        key = self._price_key(pid, street, reopened, cost, final_pot)
        seen, continued = self._price_counts.get(key, (0, 0))
        return (8 * prior + continued) / (8 + seen)

    def __init__(self):
        self._price_counts = {}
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
        # Showdown evidence (only from finished-hand records): id -> role -> recent shown hand scores,
        # and id -> [times they bet/raised the turn or river and showed, times their hole cards added nothing]
        self._sd_scores: dict[int, dict[str, list[float]]] = {}
        self._sd_bluff: dict[int, list[int]] = {}
        self._hand_bb = 0
        self._last_observed_bets: dict[int, int] = {}
        self._last_observed_board_size: int | None = None
        self._last_observed_table_max = 0

    def observe(self, players: list[Player], board_size: int = 0, big_blind: int = 0, actions: bool = True, pot: int = 0) -> None:
        """Call on every game state of the current hand."""
        if big_blind > 0:
            self._hand_bb = big_blind
        # Keep folded contributions in the level comparison: they remain in
        # the pot and can identify the original raiser after folding to a re-raise.
        table_max = max((p.chips_bet for p in players), default=0)
        leaders = sum(1 for p in players if p.chips_bet == table_max)
        if actions:
            self._observe_action_changes(players, board_size, big_blind, table_max)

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
            if notes.start_stack <= 0:
                notes.start_stack = self._current[player.id][0]
            bet = player.chips_bet
            if bet <= 0:
                continue

            sole_leader = (not player.has_folded) and bet == table_max and leaders == 1

            if board_size == 0:
                if big_blind <= 0:
                    continue
                start = self._current[player.id][0]
                # A large raise is not automatically an all-in. The old 60%-of-stack
                # threshold mislabeled many large but non-all-in opens as shoves,
                # producing far too-tight ranges when facing them later.
                near_all_in = player.chips_in_stack <= max(1, int(0.01 * start)) if start > 0 else player.chips_in_stack <= 0
                if bet > 0 and near_all_in and (notes.preflop_raised or notes.pfr or sole_leader):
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
            self._commit(player_id, start, lowest, self._notes.get(player_id), self._hand_bb)
        self.discard_hand()

    def discard_hand(self) -> None:
        """Forget the inferred notes of the current hand without counting them."""
        self._current.clear()
        self._notes.clear()
        self._last_observed_bets.clear()
        self._last_observed_board_size = None
        self._last_observed_table_max = 0

    def _commit(self, player_id: int, start: int, lowest: int, notes, hand_bb: int) -> None:
        fraction = min(1.0, max(0.0, (start - lowest) / start))
        self._fraction_totals[player_id] = self._fraction_totals.get(player_id, 0.0) + fraction
        self._hands[player_id] = self._hands.get(player_id, 0) + 1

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
        if hand_bb > 0:
            shoved = int(notes is not None and notes.shove)
            if start <= self.SHORT_STACK_BB * hand_bb:
                self._short_hands[player_id] = self._short_hands.get(player_id, 0) + 1
                self._short_shoves[player_id] = self._short_shoves.get(player_id, 0) + shoved
            else:
                self._deep_hands[player_id] = self._deep_hands.get(player_id, 0) + 1
                self._deep_shoves[player_id] = self._deep_shoves.get(player_id, 0) + shoved

    def _ingest_showdown(self, record, notes: dict) -> None:
        """Learn from the hole cards shown at the end of a hand.

        Two things are kept per player: how strong the hands were that they showed after raising or
        calling before the flop, and how often a turn/river bettor turned over a hand that added
        nothing to the board (a bluff, or a hand that missed).
        """
        shown = getattr(record, "shown", None) or {}
        board = list(getattr(record, "board", []) or [])
        for pid, cards in shown.items():
            hole = list(cards)
            n = notes.get(pid)
            if pid is None or n is None or len(hole) != 2:
                continue
            if n.shove:
                role = "shover"
            elif n.pfr:
                role = "raiser"
            elif n.vpip:
                role = "caller"
            else:
                role = None  # the big blind who just checked says nothing about what they play
            if role is not None:
                bucket = self._sd_scores.setdefault(pid, {}).setdefault(role, [])
                bucket.append(float(hand_score(hole)))
                del bucket[:-self.SD_MAX_SAMPLES]
            if len(board) >= 5 and (n.aggr_streets & {4, 5}):
                full = evaluate_hand(hole + board)
                alone = evaluate_hand(board)
                air = full[0] == alone[0] and full[0] <= 1  # their cards made no pair or better
                tally = self._sd_bluff.setdefault(pid, [0, 0])
                tally[0] += 1
                tally[1] += int(air)

    def showdown_floor(self, player_id: int | None, role: str) -> tuple[float | None, int]:
        """The weakest typical hand (a low quantile of the hands shown) after this preflop role, and how many we saw."""
        values = sorted(self._sd_scores.get(player_id, {}).get(role, ())) if player_id is not None else []
        n = len(values)
        if n < self.SD_MIN_SAMPLES:
            return None, n
        return values[int(self.SD_FLOOR_QUANTILE * (n - 1))], n

    def showdown_bluff(self, player_id: int | None) -> tuple[float, int, float | None]:
        """(smoothed share of late-street bets that showed nothing, how many we saw, the raw share or None)."""
        bettor, air = self._sd_bluff.get(player_id, (0, 0)) if player_id is not None else (0, 0)
        smoothed = (air + self.SD_BLUFF_PRIOR * self.SD_BLUFF_PRIOR_WEIGHT) / (bettor + self.SD_BLUFF_PRIOR_WEIGHT)
        return smoothed, bettor, (air / bettor if bettor else None)

    def ingest_record(self, record) -> bool:
        """Count one finished hand EXACTLY, from the engine's HandRecord.

        The inferred path only sees a hand at our own turns, so it misses every
        action after we fold and every hand we never act in. A record has all of
        it, so VPIP, PFR, shoves, sizing and street aggression become exact and
        come from every hand at the table.
        """
        bb = int(getattr(record, "big_blind", 0) or 0)
        players = list(getattr(record, "players", []) or [])
        if bb <= 0 or len(players) < 2:
            return False
        small = int(getattr(record, "small_blind", 0) or 0)
        ante = int(getattr(record, "ante", 0) or 0)
        won = getattr(record, "won", {}) or {}

        start = {}
        notes = {}
        bets = {}
        pot = 0
        for pl in players:
            if pl.id is None:
                continue
            start[pl.id] = pl.chips_in_stack + pl.chips_bet - int(won.get(pl.id, 0) or 0)
            notes[pl.id] = _HandNotes()
            posted = small if pl.blind is Blind.SMALL else bb if pl.blind is Blind.BIG else 0
            posted = max(0, min(posted, start[pl.id] - ante))
            bets[pl.id] = posted
            pot += posted + min(ante, start[pl.id])
        blinds = {pl.id: pl.blind for pl in players if pl.id is not None}

        remaining = {pid: max(0, chips - ante - bets[pid]) for pid, chips in start.items()}
        live = set(start)
        aggressors = set()
        street = 0
        table_max = max(bets.values(), default=0)
        for act in getattr(record, "actions", []) or []:
            if act.id not in notes:
                continue
            if act.street != street:
                aggressors.clear()
                street = act.street
                bets = {pid: 0 for pid in bets}
                table_max = 0
            n = notes[act.id]
            board_size = 0 if street == 0 else street + 2
            kind = act.kind.value if hasattr(act.kind, "value") else str(act.kind)
            cost = min(remaining[act.id], table_max - bets[act.id])
            if len(live) == 2 and aggressors and cost > 0 and kind in ("call", "raise", "fold"):
                excess = max(0, table_max - bets[act.id] - cost)
                key = self._price_key(act.id, street, act.id in aggressors, cost, pot + cost - excess)
                counts = self._price_counts.setdefault(key, [0, 0])
                counts[0] += 1
                counts[1] += kind != "fold"
            if kind == "fold":
                live.discard(act.id)
            elif kind == "raise":
                aggressors.add(act.id)
            put = 0
            if kind in ("call", "raise"):
                put = max(0, act.chips_bet - bets.get(act.id, 0))
            if kind == "call" and put > 0:
                if board_size == 0:
                    n.vpip = True
                    n.preflop_called = True
                    if table_max <= bb and blinds.get(act.id) is not Blind.BIG:
                        n.limp = True
                else:
                    n.call_streets.add(board_size)
                    n.postflop_called.add(board_size)
            elif kind == "raise":
                if board_size == 0:
                    n.vpip = True
                    n.pfr = True
                    n.preflop_raised = True
                    n.raise_bb = act.chips_bet / bb
                    if getattr(act, "all_in", False):
                        n.shove = True
                else:
                    n.aggr_streets.add(board_size)
                    n.postflop_raised.add(board_size)
                    pot_after = pot + put
                    if pot_after > act.chips_bet:
                        n.bet_fracs[board_size] = act.chips_bet / (pot_after - act.chips_bet)
            if put:
                remaining[act.id] -= put
                bets[act.id] = act.chips_bet
                pot += put
                table_max = max(table_max, act.chips_bet)

        try:
            self._ingest_showdown(record, notes)
        except Exception:
            pass  # showdown learning must never break the exact tracking

        for pid, st in start.items():
            if st <= 0:
                continue
            # chips_bet on the record is everything they put in (ante included, uncalled returned)
            put_in = next((pl.chips_bet for pl in players if pl.id == pid), 0)
            self._commit(pid, st, max(0, st - put_in), notes[pid], bb)
        return True

    def _observe_action_changes(
        self, players: list[Player], board_size: int, big_blind: int, table_max: int,
    ) -> None:
        """Infer raises and calls from successive game-state snapshots.

        The first snapshot on a street is a baseline. A later unique new high
        contribution is treated as aggression; other increases are calls.
        Ambiguous batches are handled conservatively.
        """
        current = {p.id: p.chips_bet for p in players if p.id is not None}
        if self._last_observed_board_size != board_size or not self._last_observed_bets:
            self._last_observed_bets = current
            self._last_observed_board_size = board_size
            self._last_observed_table_max = table_max
            return

        previous_max = self._last_observed_table_max
        changed = []
        for player in players:
            if player.id is None:
                continue
            previous = self._last_observed_bets.get(player.id, player.chips_bet)
            if player.chips_bet > previous:
                changed.append(player)

        aggressor_id = None
        if len(changed) == 1:
            only = changed[0]
            if only.chips_bet > previous_max:
                aggressor_id = only.id
        elif len(changed) > 1:
            new_leaders = [
                p for p in changed
                if p.chips_bet == table_max and p.chips_bet > previous_max
            ]
            if len(new_leaders) == 1:
                aggressor_id = new_leaders[0].id

        for player in changed:
            player_id = player.id
            notes = self._notes.setdefault(player_id, _HandNotes())
            is_aggression = player_id == aggressor_id
            if board_size == 0:
                if is_aggression:
                    notes.preflop_raised = True
                    notes.pfr = True
                    notes.vpip = True
                else:
                    notes.preflop_called = True
                    notes.vpip = True
                    if big_blind > 0 and player.chips_bet == big_blind and player.blind is not Blind.BIG:
                        notes.limp = True
            else:
                if is_aggression:
                    notes.postflop_raised.add(board_size)
                    notes.aggr_streets.add(board_size)
                else:
                    notes.postflop_called.add(board_size)
                    notes.call_streets.add(board_size)

        self._last_observed_bets = current
        self._last_observed_table_max = max(previous_max, table_max)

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

    def preflop_role(self, player_id: int | None) -> str | None:
        """What this player did before the flop in the hand being played: raiser, limper, caller, shover or None."""
        notes = self._notes.get(player_id) if player_id is not None else None
        if notes is None:
            return None
        if notes.shove and (notes.preflop_raised or notes.pfr):
            return "shover"
        if notes.preflop_raised or notes.pfr:
            return "raiser"
        if notes.limp:
            return "limper"
        if notes.preflop_called or notes.vpip:
            return "caller"
        return None

    def postflop_role(self, player_id: int | None, board_size: int) -> str | None:
        """Observed role on a street: aggressor, caller, or unknown.

        The role is inferred from successive snapshots. It is deliberately
        conservative when several actions happened between our decisions.
        """
        notes = self._notes.get(player_id) if player_id is not None else None
        if notes is None:
            return None
        if board_size in notes.aggr_streets:
            return "aggressor"
        if board_size in notes.call_streets:
            return "caller"
        return None

    def aggressive_streets(self, player_id: int | None) -> tuple[int, ...]:
        notes = self._notes.get(player_id) if player_id is not None else None
        return tuple(sorted(notes.aggr_streets)) if notes is not None else ()

    def record_continued_vs_our_bet(self, player_id: int | None, board_size: int) -> None:
        """Record that this player did not fold after facing one of our bets."""
        if player_id is None or board_size not in (0, 3, 4, 5):
            return
        self._notes.setdefault(player_id, _HandNotes()).continued_streets.add(board_size)

    def continued_vs_our_bet(self, player_id: int | None) -> tuple[int, ...]:
        notes = self._notes.get(player_id) if player_id is not None else None
        return tuple(sorted(notes.continued_streets)) if notes is not None else ()

    def bet_fraction(self, player_id: int | None, board_size: int) -> float | None:
        notes = self._notes.get(player_id) if player_id is not None else None
        return notes.bet_fracs.get(board_size) if notes is not None else None

    def starting_stack(self, player_id: int | None) -> int:
        """Estimated stack at the first snapshot of this hand."""
        notes = self._notes.get(player_id) if player_id is not None else None
        if notes is not None and notes.start_stack > 0:
            return notes.start_stack
        current = self._current.get(player_id) if player_id is not None else None
        return current[0] if current else 0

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
            elif (pfr >= 0.5 or (post >= 4 and aggr_freq is not None and aggr_freq >= 0.75 and vpip >= 0.5)
                  or self._proven_bluffer(player_id)):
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
        sd_bluff, sd_n, _ = self.showdown_bluff(player_id)
        floors = []
        for role in ("raiser", "caller"):
            floor, n_seen = self.showdown_floor(player_id, role)
            if floor is not None:
                floors.append(f"{role}s showed down as weak as score {floor:.0f} (from {n_seen})")
        if sd_n or floors:
            lines.append(f"  Showdowns: {sd_bluff:.0%} of their turn/river bets showed nothing (from {sd_n})"
                         + ("; " + ", ".join(floors) if floors else ""))
        lines.append(f"  Our plan: {PLAN_BY_TYPE[kind]}")
        return "\n".join(lines)

    SD_BLUFFER_MIN_SHOWDOWNS = 4   # showdowns as a late-street bettor before we believe it
    SD_BLUFFER_MIN_RATE = 0.50     # and at least this share of them showed nothing

    def _proven_bluffer(self, player_id: int | None) -> bool:
        if not self.USE_SHOWDOWN_INFO:
            return False
        _, bettor, raw = self.showdown_bluff(player_id)
        return raw is not None and bettor >= self.SD_BLUFFER_MIN_SHOWDOWNS and raw >= self.SD_BLUFFER_MIN_RATE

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

def _state_players(state: GameState) -> list[Player]:
    """Unique table players, always including our own player exactly once."""
    me = state.my_player
    raw = list(getattr(state, "players", []) or [])
    result: list[Player] = []
    seen_ids = set()
    seen_objects = set()
    for player in raw + [me]:
        if id(player) in seen_objects:
            continue
        pid = getattr(player, "id", None)
        if pid is not None:
            if pid in seen_ids:
                # Prefer the explicit my_player object for the hero's seat.
                if player is me:
                    result = [p for p in result if getattr(p, "id", None) != pid]
                    result.append(me)
                continue
            seen_ids.add(pid)
        seen_objects.add(id(player))
        result.append(player)
    return result


# The original engine-facing bot treats GameState.chips_in_pot as the total pot,
# including the live chips_bet contributions. Set this to False only if your
# engine instead reports the pot excluding current-street bets.
POT_INCLUDES_CURRENT_BETS = True


def _pot_total(state: GameState) -> int:
    """Return the complete pot using the convention used by Claude's source."""
    pot = max(0, int(getattr(state, "chips_in_pot", 0) or 0))
    if not POT_INCLUDES_CURRENT_BETS:
        pot += sum(max(0, int(getattr(p, "chips_bet", 0) or 0)) for p in _state_players(state))
    return max(1, pot)


def _contestable_pot_after_call(state: GameState, call_cost: int) -> int:
    """Pot hero can win after calling, excluding unmatched current-street overbets."""
    me = state.my_player
    call_cost = max(0, min(int(call_cost), max(0, int(me.chips_in_stack))))
    hero_final = max(0, int(me.chips_bet)) + call_cost

    if POT_INCLUDES_CURRENT_BETS:
        total = max(0, int(getattr(state, "chips_in_pot", 0) or 0)) + call_cost
        for player in _state_players(state):
            if player is me or (getattr(me, "id", None) is not None and getattr(player, "id", None) == me.id):
                continue
            contribution = max(0, int(getattr(player, "chips_bet", 0) or 0))
            total -= max(0, contribution - hero_final)
        return max(1, total)

    # Alternate convention: chips_in_pot excludes all current-street contributions.
    total = max(0, int(getattr(state, "chips_in_pot", 0) or 0)) + hero_final
    for player in _state_players(state):
        if player is me or (getattr(me, "id", None) is not None and getattr(player, "id", None) == me.id):
            continue
        contribution = max(0, int(getattr(player, "chips_bet", 0) or 0))
        total += min(contribution, hero_final)
    return max(1, total)


def _pot_odds(state: GameState, call_cost: int) -> float:
    """Break-even equity for calling, using only the amount of pot hero can contest."""
    cost = max(0, min(int(call_cost), max(0, int(state.my_player.chips_in_stack))))
    return 0.0 if cost == 0 else cost / _contestable_pot_after_call(state, cost)


class _PreflopReads:
    """Compare public preflop choices with common policies, keeping room for other styles.

    Each player's first priced decision contributes at most one observation per
    hand. Blinds posted without a decision carry no information.
    """
    # Prior mass: check/fold, call, defend BB, defend both blinds, tight push,
    # push on pairs, loose aggressor, and a general mixed strategy.
    PRIOR = (0.23, 0.08, 0.05, 0.05, 0.13, 0.06, 0.08, 0.32)

    def __init__(self):
        self.weights = {}
        self.seen = set()

    @staticmethod
    def policies(blind, depth, facing_raise):
        fold = (0.983, 0.012, 0.005)
        call = (0.012, 0.978, 0.010)
        shove = (0.035, 0.015, 0.95) if depth < 10 else (0.89, 0.015, 0.095)
        mixed = (0.64, 0.24, 0.12) if facing_raise else (0.47, 0.31, 0.22)
        return (fold, call, call if blind is Blind.BIG else fold,
                call if blind is not None else fold, shove,
                (0.928, 0.012, 0.060), (0.22, 0.18, 0.60), mixed)

    def record(self, player, action, depth, facing_raise):
        if player.id is None or player.id in self.seen:
            return
        self.seen.add(player.id)
        prior = self.weights.get(player.id, self.PRIOR)
        policies = self.policies(player.blind, depth, facing_raise)
        # Temper each update because a snapshot can conflate several actions.
        weights = [p * model[action] ** 0.65 for p, model in zip(prior, policies)]
        total = sum(weights)
        self.weights[player.id] = tuple(0.97 * w / total + 0.03 * p
                                        for w, p in zip(weights, self.PRIOR))

    def observe(self, state, opponents):
        bb = max(1, state.big_blind)
        high = max((p.chips_bet for p in state.players), default=0)
        for p in opponents:
            if p.id in self.seen:
                continue
            forced = bb if p.blind is Blind.BIG else state.small_blind if p.blind is Blind.SMALL else 0
            depth = (p.chips_in_stack + p.chips_bet) / bb
            if p.chips_bet > forced and p.chips_bet <= bb:
                self.record(p, 1, depth, False)
            elif p.chips_bet > bb and p.chips_bet == high:
                # With several players at the high bet, the aggressor is ambiguous.
                if sum(other.chips_bet == high for other in state.players) == 1:
                    self.record(p, 2, depth, True)
            elif p.has_folded and p.chips_bet <= forced:
                self.record(p, 0, depth, high > bb)

    def predict(self, player, bb):
        depth = (player.chips_in_stack + player.chips_bet) / max(1, bb)
        models = self.policies(player.blind, depth, True)
        weights = self.weights.get(player.id, self.PRIOR)
        fold = sum(p * model[0] for p, model in zip(weights, models))
        caller = sum(p for p, model in zip(weights, models) if model[1] >= 0.95)
        return fold, caller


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

    # Enter the precomputed Nash-style push/fold strategy at short effective stacks.
    # Blinds and stack depth are expressed in BB, so this works at 10/20 and 100/200.
    PUSH_FOLD_BB = 10.903

    # Stack awareness. "M" is our chips divided by what one orbit of blinds and antes costs (in big blinds)
    URGENCY_START_M = 22.0         # Below this we start loosening up...
    URGENCY_FULL_M = 9.0           # ...and are fully desperate here
    URGENCY_SCORE_BONUS = 2.5      # Extra Chen points for opening/calling at full urgency
    URGENCY_STEAL_BONUS = 0.5      # Steals this much more often at full urgency
    URGENCY_VALUE_DISCOUNT = 0.05  # Bets with this much less equity at full urgency
    URGENCY_BLUFF_FREQ = 0.5       # Chance of betting a decent hand that missed, at full urgency
    BIG_STACK_STEAL_BONUS = 0.15   # Steals more when we cover everyone
    SHORT_COMMIT_M = 12.0          # At or below this, putting in half our chips already counts as committed
    SHORT_COMMIT_THRESHOLD = 0.5
    SHORT_COMMITTED_SHOVE_EQUITY = 0.48

    # Winner-takes-all / peak-chip scoring has no conventional ICM bubble premium.
    # Keep deep-stack buffers at zero: a chip leader has no extra chip-EV penalty
    # for taking a profitable all-in. The small non-ICM bluff-size cap remains.
    DEEP_CAUTION_START_M = 25.0
    DEEP_CAUTION_FULL_M = 50.0
    DEEP_CALLOFF_EXTRA = 0.0
    DEEP_CALL_EXTRA = 0.0
    DEEP_RAISE_EXTRA = 0.0
    DEEP_BLUFF_STACK_SHARE = 0.25

    # Optional tuning multiplier applied to the precomputed equilibrium shove share.
    PUSH_SHARE_SCALE = 1.0

    # 4. Exploiting players who give up: bet whenever checked to, isolate their limps
    EXPLOIT_MIN_FOLD = 0.62        # All opponents must fold at least this often to a postflop bet
    EXPLOIT_BET_FREQ = 0.834
    EXPLOIT_BET_FRACTION = 0.50
    ISOLATE_SIZE_BB = 4.0

    # Calling big preflop bets by equity against the bettor's shoving range
    CALLOFF_MIN_STACK_SHARE = 0.15
    CALLOFF_MARGIN = 0.0
    SHORT_SHOVE_SHARE = 0.55       # Default short-stack shove range for unknown non-baseline opponents
    EXPLOIT_BASELINE_SHORT_ANY_TWO = True
    EXPLOIT_BASELINE_DEEP_TOP_THREE = True
    BASELINE_SHORT_ANY_TWO_M = 3.5
    BASELINE_DEEP_BB = 12.0  # Stay beyond the rival's 10.903 BB push/fold boundary
    BASELINE_FOLD_TO_FLOP_BET = 0.91

    # Strategy fingerprint of the stronger uploaded opponent. This is used only
    # to estimate that opponent's range when they shove; our own decisions use
    # the independent cached chip-EV table above.
    BENCHMARK_PUSH_FOLD_BB = 10.903
    BENCHMARK_PUSH_CHART = (
        (2.0, 1.00), (3.0, 0.97), (4.0, 0.85), (5.0, 0.72),
        (6.0, 0.62), (8.0, 0.48), (10.0, 0.40), (12.0, 0.32), (16.0, 0.22),
    )
    BENCHMARK_PUSH_MULTIWAY_PENALTY = 0.10
    BENCHMARK_PUSH_POSITION_WEIGHT = 0.40
    BENCHMARK_PUSH_LEADER_FACTOR = 0.80
    BENCHMARK_PUSH_SHARE_SCALE = 1.006

    # Non-premium preflop play
    RAISE_MIN_SCORE = 9.182       # Adjusted score needed to raise
    THREE_BET_MIN_SCORE = 12.516  # Adjusted score needed to raise over someone else's raise
    CALL_BASE_SCORE = 4.548       # Adjusted score at which we'd pay nothing; each point above = 1 big blind
    AGGRESSION_LOOSENING = 2.094  # Extra score points granted against a maximally aggressive bettor
    POSITION_WEIGHT = 1.763       # Best vs worst position swing, in Chen points (+/- half of this)

    # Preflop actions carried into postflop ranges: a raiser holds their top PFR share of hands, a caller their top VPIP share
    PF_RANGE_WEIGHT = 1.001          # 0 switches this off, 1 uses the full restriction
    PF_RAISER_SCALE = 1.039
    PF_CALLER_SCALE = 0.993

    # Raiser-aware preflop play and 4-bets
    RAISER_PFR_WEIGHT = 6.49        # Score bonus per point of PFR above a stranger's when facing their raise
    RAISER_SIZE_PENALTY = 0.357     # Score penalty per big blind a raise is above 3x
    FOUR_BET_MIN_SCORE = 10.833      # Hand score (with position) needed to re-raise a 3-bet after we opened
    FOUR_BET_FREQ = 0.601
    FOUR_BET_MAX_STACK_SHARE = 0.30

    # Steals and bluffs (all scaled by how often the opponents we face fold to bets)
    STEAL_BASE_FREQ = 0.934
    STEAL_MIN_CHEN = -5
    STEAL_MIN_POSITION = 0.2
    STEAL_SIZE_BB = 2.5
    CBET_BASE_FREQ = 0.594
    CBET_FRACTION = 0.50
    SEMI_BLUFF_BASE_FREQ = 0.41
    SEMI_BLUFF_MIN_OUTS = 8
    SEMI_BLUFF_FRACTION = 0.60
    SEMI_BLUFF_RAISE_FREQ = 0.30   # Raising a bet with a big combo draw
    COMBO_DRAW_OUTS = 12
    BLUFF_MAX_FREQ = 0.80
    BLUFF_MAX_STACK_SHARE = 0.50   # A bluff may not cost more than this share of our remaining chips

    # Post flop play
    # How many knocked-out opponents to print a report for per run (env CLAUDE_REPORTS: 0 = none, -1 = no limit)
    REPORT_LIMIT = [40]
    TIME_BUDGET = 0.34             # Seconds of equity sampling allowed per decision
    EQUITY_SAMPLES = 300           # Monte Carlo deals per decision
    EXTRA_SAMPLES = 900            # Added when the first estimate lands close to a decision threshold
    EQUITY_UNCERTAIN_BAND = 0.06
    COMMIT_THRESHOLD = 0.828        # Once we've put in more than this share of our chips, we stop folding lightly
    COMMITTED_SHOVE_EQUITY = 0.584  # ...and shove only if we have at least this much equity
    VALUE_BET_EQUITY = 0.541        # Equity needed to bet when we could check
    RAISE_EQUITY = 0.703            # Equity needed to raise a bet
    CALL_MARGIN = 0.044             # Equity we want on top of the pot odds before calling
    MIN_BET_FRACTION = 0.328        # Bet size as a fraction of the pot at 50% equity...
    MAX_BET_FRACTION = 1.15        # ...rising to this at 100% equity
    MAX_BET_FRACTION_BULLIED = 1.25
    BET_SIZE_NOISE = 0.12          # Bet sizes are randomised by +/- this much
    POSITION_EQUITY_WEIGHT = 0.059  # Best vs worst position swing in equity
    IMPLIED_ODDS_BONUS = 0.10      # Cheaper effective price for draws when stacks are deep
    IMPLIED_ODDS_STACK_POTS = 3.0  # "Deep" = both stacks exceed this many pots
    STATION_VALUE_DISCOUNT = 0.03  # Value bet thinner against calling stations
    STATION_VALUE_SIZE_BONUS = 0.18  # Extract more when a genuine calling station is in the pot
    WET_BOARD_VALUE_SIZE_BONUS = 0.24  # Charge draws more on coordinated boards

    # Lightweight local-best-response (LBR) bet selection. This compares a few
    # practical sizes using each opponent's observed fold tendency, without
    # running an expensive full game-tree solve at decision time.
    USE_HAND_RECORDS = True   # learn opponents exactly from the engine's finished-hand records
    USE_SHOWDOWN_INFO = True  # use the hole cards shown at showdown (needs USE_HAND_RECORDS)
    SD_FLOOR_BLEND_MAX = 0.5  # most weight the shown hands may take against the stat-based preflop range
    SD_FLOOR_PRIOR_N = 6      # shown hands needed for half of that weight
    SD_SELECTION_BIAS = 1.0   # only strong hands tend to get shown, so lower the observed floor by this
    SD_BLUFF_WEIGHT = 6.0     # Chen points of range shift per unit of bluff rate above the prior
    SD_MAX_RANGE_SHIFT = 2.5  # largest change showdowns may make to a postflop betting range
    USE_LBR_BET_SELECTION = True
    LBR_BET_FRACTIONS = (0.33, 0.50, 0.75)
    LBR_SIZE_FOLD_SLOPE = 0.085
    LBR_CALL_RANGE_PENALTY = {
        UNKNOWN: 0.065, SHOVER: 0.035, TIGHT_SHOVER: 0.090, MANIAC: 0.040,
        STATION: 0.020, FOLDER: 0.105, NIT: 0.115, LIMPER: 0.055, MIN_RAISER: 0.060,
    }
    LBR_MIN_EV_EDGE = 0.012  # Require an estimated gain over checking of at least 1.2% of pot
    LBR_MIX_GAP = 0.025      # Mix among sizes whose EV is within 2.5% of the pot from best
    LBR_MIX_TEMPERATURE = 0.015  # Softmax temperature for close EV candidates
    LBR_MAX_STACK_FRACTION = 0.40  # Avoid committing a deep stack with a one-street approximation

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

        # Calls of substantial bets observed directly, grouped by whether the
        # opponent was in a blind. Some players defend only those seats.
        self._reads = _PreflopReads()
        self._street_boards = {}
        self._large_responses: dict[tuple, list[int]] = {}
        self._raise_to = 0
        self._large_targets: dict = {}
        self._priced_raise = None

        self._seen_records: dict = {}
        self._hand_seen: dict[int, int] = {}   # Opponent id -> their stack when we last saw them this hand
        self._reported: set[int] = set()

        # Lightweight tournament audit. Results are finalised when the next
        # hand is observed, so they do not require any engine API changes.
        self._audit_current: dict | None = None
        self._audit_history: list[dict] = []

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

        self._record_audit_decision(state, action)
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

    def _ingest_records(self, state: GameState) -> bool:
        """Feed any newly delivered finished hands to the tracker. True if one was counted."""
        counted = False
        for record in getattr(state, "previous_hands", None) or []:
            try:
                ids = tuple(p.id for p in record.players)
                key = (record.number, ids, len(record.actions), len(record.board))
                if key in self._seen_records:
                    continue
                self._seen_records[key] = None
                if len(self._seen_records) > 512:
                    self._seen_records.pop(next(iter(self._seen_records)))
                if self.tracker.ingest_record(record):
                    counted = True
            except Exception:
                continue
        return counted

    def _track(self, state: GameState) -> None:
        me = state.my_player
        hole = frozenset(me.hole_cards)
        total_now = me.chips_in_stack + me.chips_bet

        exact = self._ingest_records(state) if self.USE_HAND_RECORDS else False
        new_hand = self._hole_cards is not None and (
            hole != self._hole_cards
            or len(state.community_cards) < self._board_size
            or state.chips_in_pot < self._pot
            or exact  # a finished hand was just delivered, so the previous hand is over
        )
        if self._priced_raise is not None and not exact:
            key, target_id, fold_total, win_total, lose_total = self._priced_raise
            continued = None
            if new_hand:
                # Accept only an unambiguous payout after a closing bet. Ties,
                # table moves with skipped hands, and chip cuts may be ambiguous.
                end = total_now + max(0, int(getattr(state, "ante", 0) or 0))
                if end == fold_total:
                    continued = False
                elif end in (win_total, lose_total):
                    continued = True
            else:
                target = next((p for p in state.players if p.id == target_id), None)
                if target is not None and not target.has_folded:
                    continued = len(state.community_cards) > self._board_size or target.chips_bet >= self._raise_to
                    if not continued:
                        continued = None
            if continued is not None:
                counts = self.tracker._price_counts.setdefault(key, [0, 0])
                counts[0] += 1
                counts[1] += continued
        self._priced_raise = None
        if new_hand:
            self._finish_audit_hand(total_now + max(0, int(getattr(state, "ante", 0) or 0)))
            if exact:
                self.tracker.discard_hand()  # the exact record already counted it
            else:
                self.tracker.end_hand()

        if new_hand or (self._hole_cards is None and self._pending_targets):
            self._resolve_targets_after_hand(total_now)
            self._was_aggressor = False
        else:
            self._resolve_targets_in_hand(state)

        if new_hand or self._hole_cards is None:
            self._start_chips = total_now
            self._lowest_stack = me.chips_in_stack
            self._start_audit_hand(state, total_now)
        else:
            self._lowest_stack = min(self._lowest_stack, me.chips_in_stack)

        if new_hand:
            self._report_knockouts(state)
        table_players = _state_players(state)
        for player in table_players:
            if player.id is not None and not self._is_me(player, me):
                self._hand_seen[player.id] = player.chips_in_stack
        self.tracker.observe(table_players, len(state.community_cards), self._big_blind(state), pot=_pot_total(state))

        if new_hand or self._hole_cards is None:
            self._reads.seen.clear()
            self._street_boards.clear()
        if not state.community_cards:
            self._reads.observe(state, [p for p in table_players if not self._is_me(p, me)])

        if len(state.community_cards) in (3, 4):
            self._street_boards[len(state.community_cards)] = tuple(_CARD_CODE[c] for c in state.community_cards)
        self._hole_cards = hole
        self._board_size = len(state.community_cards)
        self._pot = state.chips_in_pot

    def _start_audit_hand(self, state: GameState, total_now: int) -> None:
        """Start a compact record so later tournament losses can be attributed."""
        me = state.my_player
        try:
            codes = [_CARD_CODE[c] for c in me.hole_cards]
            label = _code_hand_label(codes[0], codes[1]) if len(codes) == 2 else "??"
            score = round(hand_score(me.hole_cards), 2) if len(codes) == 2 else None
        except Exception:
            label, score = "??", None

        bb = max(1, self._big_blind(state))
        if score is None:
            strength_bucket = "unknown"
        elif score >= 13.5:
            strength_bucket = "premium"
        elif score >= 10.0:
            strength_bucket = "strong"
        elif score >= 6.0:
            strength_bucket = "playable"
        else:
            strength_bucket = "speculative"
        stack_bb = total_now / bb
        stack_bucket = "short" if stack_bb <= 10 else ("medium" if stack_bb <= 25 else "deep")
        opponent_kinds = sorted({self.tracker.classify(p.id) for p in self._opponents(state)})
        self._audit_current = {
            "start_total": int(total_now + max(0, int(getattr(state, "ante", 0) or 0))),
            "start_stack": int(total_now),
            "start_stack_bb": round(stack_bb, 2),
            "stack_bucket": stack_bucket,
            "hole": label,
            "preflop_score": score,
            "hand_bucket": strength_bucket,
            "opponent_kinds": opponent_kinds,
            "decisions": 0,
            "action_counts": {"fold": 0, "check": 0, "call": 0, "raise": 0},
            "street_counts": {"preflop": 0, "flop": 0, "turn": 0, "river": 0},
            "max_street": 0,
            "max_pot": 0,
            "max_to_call": 0,
            "chips_called": 0,
            "chips_raised": 0,
            "called_large_bet": False,
            "called_preflop_raise": False,
            "called_postflop_bet": False,
            "went_all_in": False,
            "opponents_seen": len(self._opponents(state)),
            "big_blind": bb,
        }

    def _record_audit_decision(self, state: GameState, action: Action) -> None:
        record = self._audit_current
        if record is None:
            self._start_audit_hand(state, state.my_player.chips_in_stack + state.my_player.chips_bet)
            record = self._audit_current
        if record is None:
            return

        street_n = len(state.community_cards)
        street = "preflop" if street_n == 0 else ("flop" if street_n == 3 else ("turn" if street_n == 4 else "river"))
        # The production engine uses string enum values, while the supplied
        # harness uses integer enum values. Normalize both without assuming
        # that Enum.value is a string.
        raw_kind = getattr(action, "kind", None)
        raw_value = getattr(raw_kind, "value", None)
        if isinstance(raw_value, str):
            kind = raw_value.lower()
        elif getattr(raw_kind, "name", None):
            kind = str(raw_kind.name).lower()
        elif isinstance(raw_kind, str):
            kind = raw_kind.lower()
        else:
            kind = str(raw_kind).lower()
        if kind not in record["action_counts"]:
            kind = "check"
        to_call = self._to_call(state)
        record["decisions"] += 1
        record["action_counts"][kind] += 1
        record["street_counts"][street] += 1
        record["max_street"] = max(record["max_street"], street_n)
        record["max_pot"] = max(record["max_pot"], _pot_total(state))
        record["max_to_call"] = max(record["max_to_call"], to_call)
        if kind == "call":
            record["chips_called"] += to_call
            if to_call >= 0.15 * max(1, record["start_stack"]):
                record["called_large_bet"] = True
            if street_n == 0 and to_call > record["big_blind"]:
                record["called_preflop_raise"] = True
            elif street_n > 0 and to_call > 0:
                record["called_postflop_bet"] = True
            if to_call >= state.my_player.chips_in_stack:
                record["went_all_in"] = True
        elif kind == "raise":
            amount = max(0, int(getattr(action, "amount", 0) or 0))
            record["chips_raised"] += amount
            if amount >= max(0, state.my_player.chips_in_stack - to_call):
                record["went_all_in"] = True

    def _finish_audit_hand(self, end_total: int) -> None:
        record = self._audit_current
        if record is None:
            return
        completed = dict(record)
        completed["net_chips"] = int(end_total - record["start_total"])
        completed["net_bb"] = round(completed["net_chips"] / max(1, record["big_blind"]), 3)
        completed["result"] = "win" if completed["net_chips"] > 0 else ("loss" if completed["net_chips"] < 0 else "break_even")
        self._audit_history.append(completed)
        if len(self._audit_history) > 1000:
            del self._audit_history[:len(self._audit_history) - 1000]
        self._audit_current = None
        self._export_diagnostics_if_enabled()

    def _export_diagnostics_if_enabled(self) -> None:
        """Optionally keep an up-to-date JSON report outside the bot process."""
        path = os.environ.get("POKER_DIAGNOSTICS_PATH", "").strip()
        if not path:
            return
        temporary = path + ".tmp"
        try:
            with open(temporary, "w", encoding="utf-8") as output:
                json.dump(self.diagnostics(), output, indent=2)
            os.replace(temporary, path)
        except (OSError, TypeError, ValueError):
            # Diagnostics must never break a poker decision because of a file
            # permission, path, or serialization issue. The in-memory report
            # remains available through get_diagnostics().
            try:
                if os.path.exists(temporary):
                    os.remove(temporary)
            except OSError:
                pass

    def diagnostics(self) -> dict:
        """Summarise observed hand outcomes and where large losses correlate."""
        hands = self._audit_history
        if not hands:
            return {"completed_hands": 0, "message": "No completed hand results observed yet; results are recorded when the next hand begins."}

        def stats(group: list[dict]) -> dict:
            if not group:
                return {"hands": 0, "net_chips": 0, "average_net_chips": 0.0, "win_rate": 0.0}
            net = sum(h["net_chips"] for h in group)
            return {
                "hands": len(group),
                "net_chips": net,
                "average_net_chips": round(net / len(group), 2),
                "win_rate": round(sum(h["net_chips"] > 0 for h in group) / len(group), 3),
                "loss_rate": round(sum(h["net_chips"] < 0 for h in group) / len(group), 3),
            }

        groups = {
            "preflop_only": [h for h in hands if h["max_street"] == 0],
            "flop_reached": [h for h in hands if h["max_street"] >= 3],
            "turn_reached": [h for h in hands if h["max_street"] >= 4],
            "river_reached": [h for h in hands if h["max_street"] >= 5],
            "hands_with_calls": [h for h in hands if h["action_counts"]["call"]],
            "hands_with_raises": [h for h in hands if h["action_counts"]["raise"]],
            "hands_went_all_in": [h for h in hands if h["went_all_in"]],
            "called_large_bet": [h for h in hands if h["called_large_bet"]],
            "called_preflop_raise": [h for h in hands if h["called_preflop_raise"]],
            "called_postflop_bet": [h for h in hands if h["called_postflop_bet"]],
        }
        for bucket in ("premium", "strong", "playable", "speculative", "unknown"):
            groups[f"starting_hand_{bucket}"] = [h for h in hands if h["hand_bucket"] == bucket]
        for bucket in ("short", "medium", "deep"):
            groups[f"stack_{bucket}"] = [h for h in hands if h["stack_bucket"] == bucket]

        # Candidate leaks are only surfaced when a group has enough hands to
        # avoid overreacting to one unlucky all-in. These are correlations, not
        # proof that the associated action caused the loss.
        leak_candidates = []
        for name, group in groups.items():
            if len(group) >= 5:
                summary = stats(group)
                if summary["average_net_chips"] < 0:
                    leak_candidates.append({"situation": name, **summary})
        leak_candidates.sort(key=lambda item: item["average_net_chips"])

        opponent_groups: dict[str, list[dict]] = {}
        for hand in hands:
            for kind in hand.get("opponent_kinds", []):
                opponent_groups.setdefault(kind, []).append(hand)
        opponent_performance = {kind: stats(group) for kind, group in opponent_groups.items() if len(group) >= 5}

        return {
            "completed_hands": len(hands),
            "total_net_chips": sum(h["net_chips"] for h in hands),
            "average_net_chips": round(sum(h["net_chips"] for h in hands) / len(hands), 2),
            "win_rate": round(sum(h["net_chips"] > 0 for h in hands) / len(hands), 3),
            "net_bb_per_100": round(100 * sum(h["net_bb"] for h in hands) / len(hands), 2),
            "by_situation": {name: stats(group) for name, group in groups.items()},
            "candidate_leaks": leak_candidates,
            "by_opponent_type": opponent_performance,
            "worst_hands": sorted(hands, key=lambda h: h["net_chips"])[:10],
            "recent_hands": hands[-20:],
        }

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
                if self._street_at_bet == 0 and len(state.community_cards) > 0:
                    self._reads.record(player, 0 if player.has_folded else 1,
                                       self.tracker.starting_stack(player_id) / max(1, self._bb), True)
                context = self._large_targets.get(player_id)
                changed_street = len(state.community_cards) > self._street_at_bet
                if context is not None and (changed_street or player.chips_bet >= self._raise_to):
                    counts = self._large_responses.setdefault(context, [0, 0])
                    counts[0] += 1
                    if (not player.has_folded and not (not changed_street and player.chips_bet > self._raise_to)):
                        counts[1] += 1
                raised_back = not player.has_folded and player.chips_bet > state.my_player.chips_bet
                self.tracker.record_fold_to_bet(player_id, player.has_folded, self._street_at_bet == 0, raised_back)
                if not player.has_folded:
                    # We now know they continued against this exact bet. Store
                    # the street so later bluffs are less optimistic about fold
                    # equity, even when chips_bet has reset at the next street.
                    self.tracker.record_continued_vs_our_bet(player_id, self._street_at_bet)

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
        targets = [p for p in self._opponents(state) if p.id is not None and p.chips_in_stack > 0]
        self._pending_targets = [p.id for p in targets]
        self._raise_to = me.chips_bet + self._to_call(state) + self._last_raise_amount
        if len(targets) == 1 and len(self._opponents(state)) == 1:
            target = targets[0]
            price = max(0, min(target.chips_in_stack, self._raise_to - target.chips_bet))
            payment = min(me.chips_in_stack, target.chips_bet + price - me.chips_bet)
            street = len(state.community_cards)
            reopened = street == 0 and target.chips_bet > self._bb
            if price > 0 and ((street == 5 and self._to_call(state) == 0) or
                              (reopened and (payment == me.chips_in_stack or price == target.chips_in_stack))):
                pot = _pot_total(state)
                key = self.tracker._price_key(target.id, 3 if street == 5 else 0,
                                              reopened, price, pot + payment + price)
                fold_total = me.chips_in_stack + pot
                self._priced_raise = (key, target.id, fold_total, fold_total + price,
                                      me.chips_in_stack - payment)
        self._large_targets = {
            p.id: (p.id, p.blind) for p in targets if state.community_cards
            and min(self._raise_to - p.chips_bet, p.chips_in_stack)
                >= max(self._bb, 0.60 * _pot_total(state))
        }
        self._total_at_bet = me.chips_in_stack + me.chips_bet
        self._pot_at_bet = _pot_total(state)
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
        opponents = self._opponents(state)
        if not opponents:
            return
        if state.community_cards:
            if to_call <= 0:
                return
        else:
            # A preflop contribution above one big blind is a raise, even if
            # the big blind only has one more blind to call.
            if max((p.chips_bet for p in opponents), default=0) <= self._big_blind(state):
                return

        folded = action.kind is Action.Kind.FOLD and self._decent_hand
        bettor = self._bettor(opponents, board_size=len(state.community_cards), preflop=not bool(state.community_cards))
        self.tracker.record_pressure(bettor.id, folded)

    # ------------------------------------------------------------------ preflop

    def _pre_flop(self, state: GameState) -> Action:
        me = state.my_player
        bb = self._big_blind(state)
        to_call = self._to_call(state)
        stack = me.chips_in_stack
        opponents = self._opponents(state)
        n_opponents = max(1, len(opponents))
        facing_raise = any(p.chips_bet > bb for p in opponents)
        level = max(self._aggression_level(opponents, to_call), self._bully_level(opponents, to_call))
        chen = hand_score(me.hole_cards)
        position = self._position_factor(state, preflop=True)
        self._decent_hand = chen >= self.DECENT_HAND_CHEN

        # Everyone else has folded: nothing to play against
        if not opponents:
            return Action.check()
        if to_call == 0 and not any(p.chips_in_stack > 0 for p in opponents):
            return Action.check()

        m = self._m_eff(state)
        urgency = self._urgency(m)

        # An all-in cannot be re-raised. More importantly, premium starting hands
        # must still be priced against the shover's range: QQ is not an automatic
        # call against a deep-stack push/fold bot whose shove range is only 7.4%.
        highest_opponent = self._bettor(opponents, preflop=True)
        another_player_can_respond = any(
            p is not highest_opponent and p.chips_in_stack > 0 for p in opponents
        )
        facing_all_in = (
            to_call > 0
            and (highest_opponent.chips_in_stack <= 0 or to_call == stack)
            and highest_opponent.chips_bet > me.chips_bet
            and not another_player_can_respond
        )
        if facing_all_in:
            ranges, range_modes = self._preflop_ranges(state, opponents, to_call, bb)
            required, pot_layers = self._call_price(state, opponents, to_call)
            margin = 0.0  # No multi-place ICM premium in a winner-takes-all chip-EV proxy
            equity = self._equity(me.hole_cards, [], len(opponents), ranges,
                                  [required + margin], range_modes, pot_layers)
            if len(opponents) == 1 and highest_opponent.chips_in_stack == 0:
                # Both push/fold policies look tight when deep. Their shoves
                # diverge sharply at short stacks. Blend only the probability
                # assigned to those policies, leaving room for other styles.
                villain = highest_opponent
                models = self._reads.weights.get(villain.id)
                if models is not None and self.tracker.hands_seen(villain.id) >= 4:
                    a, b = me.hole_cards
                    key = _code_hand_label(_CARD_CODE[a], _CARD_CODE[b])
                    if a.rank != b.rank and a.suit != b.suit:
                        key += "o"
                    pair_equity, premium_equity = _PUSH_POLICY_EQUITY[key]
                    short = (villain.chips_in_stack + villain.chips_bet) < 10 * bb
                    chart_equity = _EQUITY_VS_RANDOM[key] if short else premium_equity
                    equity += models[4] * (chart_equity - equity) + models[5] * (pair_equity - equity)
            return Action.call() if equity >= required + margin else Action.fold()

        # Short stack: use effective stack in big blinds, not M. M is useful for
        # orbit urgency, but Nash push/fold tables are parameterised by effective
        # BB depth (hero stack capped by the largest live opponent stack).
        hero_total = max(0, me.chips_in_stack + me.chips_bet)
        largest_live_stack = max(
            (p.chips_in_stack + p.chips_bet for p in opponents),
            default=hero_total,
        )
        effective_stack_bb = min(hero_total, largest_live_stack) / max(1, bb) * self._ante_scale(state)
        if not facing_raise and len(opponents) == 1 and me.blind is Blind.SMALL:
            defender = opponents[0]
            weights = self._reads.weights.get(defender.id)
            if (defender.blind is Blind.BIG and weights is not None
                    and weights[4] + weights[5] > 0.55 and effective_stack_bb >= 10
                    and 0 < to_call <= bb and chen < strength_for_top_share(0.12)):
                return Action.call()

        if not facing_raise and all(p.chips_in_stack > 0 for p in opponents):
            predicted = [self._reads.predict(p, bb) for p in opponents]
            all_fold = math.prod(prob[0] for prob in predicted)
            min_raise = max(bb, state.min_raise)
            risk = min(stack, to_call + min_raise)
            if all_fold * _pot_total(state) > 1.18 * (1 - all_fold) * risk:
                return self._raise_action(min_raise) if stack > to_call else Action.call()
            # Grow pots against a demonstrably price-insensitive caller while
            # still charging other seats that may wake up with a real hand.
            sticky = max(prob[1] for prob in predicted)
            if sticky > 0.74 and chen >= strength_for_top_share(0.075):
                return self._raise(state, max(7 * bb, 2 * _pot_total(state)), to_call)

        if effective_stack_bb <= self.PUSH_FOLD_BB:
            return self._push_fold(state, chen, opponents, to_call, bb)

        # Premium hands: build the pot, and if anyone raises, re-raise (all-in if it's getting big)
        premium_threshold = self.PREMIUM_SCORE - self.MAX_PREMIUM_DROP * level
        if chen > premium_threshold:
            if facing_raise and to_call > 0:
                if 3 * to_call >= self.PREMIUM_SHOVE_FRACTION * stack:
                    return self._all_in(state, to_call)
                return self._raise(state, 2 * to_call, to_call)

            return self._raise(state, bb * (3 + n_opponents), to_call)

        # We opened and got 3-bet: re-raise with a strong (not premium) hand instead of just calling or folding
        if self._was_aggressor and facing_raise and to_call > 0 and to_call <= self.FOUR_BET_MAX_STACK_SHARE * stack:
            if chen + (position - 0.5) * self.POSITION_WEIGHT >= self.FOUR_BET_MIN_SCORE and self._rng.random() < self.FOUR_BET_FREQ:
                return self._raise(state, 2.2 * to_call, to_call)

        # A big bet in front of us: call off by equity against the bettor's shoving range
        if opponents and facing_raise and to_call > 0 and to_call >= self.CALLOFF_MIN_STACK_SHARE * stack:
            ranges, range_modes = self._preflop_ranges(state, opponents, to_call, bb)
            required, pot_layers = self._call_price(state, opponents, to_call)
            margin = 0.0  # No multi-place ICM premium in a winner-takes-all chip-EV proxy
            equity = self._equity(me.hole_cards, [], len(opponents), ranges,
                                  [required + margin], range_modes, pot_layers)
            if equity >= required + margin:
                return self._all_in(state, to_call) if to_call >= stack else Action.call()
            return Action.fold()

        # For ordinary preflop raises, require actual simulated equity against
        # each opponent's action-conditioned range before taking a passive call.
        # Chen score remains useful for deciding whether to open/3-bet, but it is
        # too coarse to price marginal calls accurately.
        preflop_call_is_profitable = True
        if facing_raise and to_call > 0:
            ranges, range_modes = self._preflop_ranges(state, opponents, to_call, bb)
            required, pot_layers = self._call_price(state, opponents, to_call)
            bettor_kind = self.tracker.classify(highest_opponent.id)
            # Avoid a generic survival premium in a winner-takes-all event;
            # retain only the small opponent-type adjustment. If placements are
            # based on historical peak stacks, exact prize equity needs the
            # tournament-wide peak leaderboard, which this GameState omits.
            call_margin = max(-0.02, 0.5 * CALL_SHIFT_BY_TYPE[bettor_kind])
            preflop_equity = self._equity(
                me.hole_cards, [], len(opponents), ranges,
                [required + call_margin], range_modes, pot_layers,
            )
            preflop_call_is_profitable = preflop_equity >= required + call_margin

        # Everything else: Chen score adjusted for position, table size and opponent aggression
        position_bonus = (position - 0.5) * self.POSITION_WEIGHT
        crowd_adjustment = max(-2.0, min(1.0, (3 - n_opponents) * 0.5))
        score = chen + position_bonus + crowd_adjustment + self.AGGRESSION_LOOSENING * level
        score += self.URGENCY_SCORE_BONUS * urgency  # Blinds are eating our stack: play more hands
        if facing_raise:
            # Who raised and how big matters: a frequent raiser's range is wide, a big raise is a strong one
            opener = self._bettor(opponents, preflop=True)
            score += self.RAISER_PFR_WEIGHT * (self.tracker.pfr(opener.id) - self.tracker.PRIOR_PFR)
            score -= self.RAISER_SIZE_PENALTY * max(0.0, to_call / bb - 3.0)

        max_call = bb * max(0.0, score - self.CALL_BASE_SCORE)
        wants_to_raise = (
            score >= self.RAISE_MIN_SCORE
            and to_call <= max_call
            and (not facing_raise or score >= self.THREE_BET_MIN_SCORE)
        )
        if wants_to_raise and preflop_call_is_profitable:
            # More players in the hand means a bigger bet, and stronger hands bet a little more
            size = bb * (2 + 0.5 * (n_opponents - 1)) + bb * 0.25 * (score - self.RAISE_MIN_SCORE)
            if not facing_raise:
                limpers = sum(p.chips_bet >= bb and p.blind is not Blind.BIG for p in opponents)
                fixed_caller = max(self._reads.predict(p, bb)[1] for p in opponents)
                if fixed_caller < 0.55:
                    increment = max(state.min_raise, round(bb * (1.05 + 0.85 * limpers)))
                    return self._raise_action(min(stack - to_call, increment))
            return self._raise(state, size, to_call)

        # Steal: nobody has entered the pot, we're in late position, so raise with a wider range
        if self._can_steal(opponents, to_call, bb, position, chen, facing_raise=facing_raise):
            boost = 1 + self.URGENCY_STEAL_BONUS * urgency + (self.BIG_STACK_STEAL_BONUS if self._covers_all(state, opponents) else 0.0)
            frequency = min(self.BLUFF_MAX_FREQ, self.STEAL_BASE_FREQ * boost * self._fold_equity_ratio(opponents, preflop=True))
            if self._rng.random() < frequency:
                limped = any(p.chips_bet >= bb and p.blind is not Blind.BIG for p in opponents)
                if not limped:
                    return self._raise_action(max(bb, state.min_raise))
                return self._raise(state, bb * self.ISOLATE_SIZE_BB, to_call)

        if to_call == 0:
            return Action.check()

        if to_call <= max_call and preflop_call_is_profitable:
            return Action.call()

        if not facing_raise and to_call <= bb and effective_stack_bb >= 12:
            first, second = me.hole_cards
            gap = abs(_RANK_INDEX[first.rank] - _RANK_INDEX[second.rank])
            suited = first.suit == second.suit
            connected = gap == 0 or (suited and (gap <= 4 or Rank.ACE in (first.rank, second.rank)))
            price = to_call / max(1, _pot_total(state) + to_call)
            # The blind buys access to several streets against opponents who
            # play passively. Allow more speculative hands as implied odds grow.
            pressure = sum(self.tracker.pfr(p.id) for p in opponents if p.chips_in_stack > 0)
            if ((effective_stack_bb >= 35 and pressure <= 1.10 and
                    (len(opponents) <= 3 or suited or gap <= 3 or position >= 0.55))
                    or (connected and price <= 0.35)
                    or (price <= 0.25 and (position >= 0.55 or len(opponents) <= 2))):
                return Action.call()

        return Action.fold()

    def _can_steal(
        self, opponents: list[Player], to_call: int, bb: int,
        position: float, chen: int, facing_raise: bool = False,
    ) -> bool:
        if facing_raise or to_call > bb or position < self.STEAL_MIN_POSITION or chen < self.STEAL_MIN_CHEN:
            return False

        if self._any_station(opponents):
            return False

        # Anyone who has limped (the big blind doesn't count) means it isn't an open pot, unless the limpers give up easily
        limpers = [p for p in opponents if p.chips_bet >= bb and p.blind is not Blind.BIG]
        return all(self.tracker.classify(p.id) in (LIMPER, FOLDER, NIT, TIGHT_SHOVER, MIN_RAISER) for p in limpers)

    def _push_fold(
        self, state: GameState, chen: float, opponents: list[Player], to_call: int, bb: int,
    ) -> Action:
        """Short-stack preflop decisions from precomputed Nash-style ranges.

        Shoves use effective stack (BB), live player count, and the shover's
        action-order position. Calls are evaluated by actual equity against
        action-conditioned opponent ranges and the exact contestable pot. With
        winner-takes-all payouts, chip-EV is used as a practical proxy and no
        multi-place ICM premium is added. Peak-chip scoring is not modelled
        exactly because the tournament-wide peak leaderboard is not in GameState.
        """
        me = state.my_player
        facing_raise = any(p.chips_bet > bb for p in opponents)
        hero_position = self._active_position_index(state, me)

        if facing_raise:
            ranges, range_modes = self._preflop_ranges(state, opponents, to_call, bb)
            required, pot_layers = self._call_price(state, opponents, to_call)
            equity = self._equity(
                me.hole_cards, [], len(opponents), ranges,
                [required], range_modes, pot_layers,
            )
            if len(opponents) == 1:
                villain = opponents[0]
                extra = min(me.chips_in_stack - to_call, villain.chips_in_stack)
                if extra <= 0:
                    return Action.call() if equity >= required else Action.fold()
                called_pot = to_call / required if required > 0 else _pot_total(state) + to_call
                final_pot = called_pot + 2 * extra
                continue_rate = self.tracker.continue_rate(
                    villain.id, 0, True, extra, final_pot, 0.85)
                # Flatting keeps chips behind. Discount marginal equity for future betting.
                realization = 1 - 0.12 * min(1, extra / called_pot) * (1 - equity)
                flat_ev = equity * realization * called_pot - to_call
                # Conservative bound: assign the folded part of the range its maximum
                # possible hero equity. Continuing hands can be stronger than the opener.
                continuing_share = max(0, equity - (1 - continue_rate))
                jam_ev = ((1 - continue_rate) * (called_pot - to_call)
                          + continuing_share * final_pot - continue_rate * (to_call + extra))
                if jam_ev > max(0, flat_ev):
                    return self._all_in(state, to_call)
                return Action.call() if flat_ev >= 0 else Action.fold()
            # The equity calculation already accounts for observed shove ranges,
            # blockers, multiway callers and side pots. Calling is profitable at
            # the exact chip-EV break-even point in a WTA tournament.
            return self._all_in(state, to_call) if equity >= required else Action.fold()

        # Effective stack is capped by the largest live opponent who can cover us.
        hero_total = max(0, me.chips_in_stack + me.chips_bet)
        largest_live_stack = max(
            (p.chips_in_stack + p.chips_bet for p in opponents),
            default=hero_total,
        )
        effective_stack_bb = min(hero_total, largest_live_stack) / max(1, bb) * self._ante_scale(state)
        effective_stack_bb = max(0.5, effective_stack_bb)

        blind_profile = self._active_blind_profile(state)
        shove_share = _NASH_PUSH_FOLD.push_share(
            effective_stack_bb, blind_profile, hero_position,
        )
        shove_share *= self.PUSH_SHARE_SCALE

        # Scale the equilibrium prior using the actual dead money (blinds, antes,
        # and limpers) and the observed opponents' willingness to fold.
        dead_chips = sum(
            max(0, int(getattr(p, "chips_bet", 0) or 0))
            for p in (getattr(state, "players", []) or [])
            if not self._is_me(p, me)
        )
        dead_chips += max(0, int(getattr(state, "ante", 0) or 0)) * len(getattr(state, "players", []) or [])
        dead_bb = dead_chips / max(1, bb)
        extra_dead = max(0.0, dead_bb - 1.5)
        shove_share *= min(1.25, 1.0 + 0.06 * extra_dead / max(1.0, effective_stack_bb / 4.0))
        shove_share *= max(
            0.70,
            min(1.30, self._fold_equity_ratio(opponents, preflop=True) ** 0.5),
        )
        shove_share = max(0.0, min(1.0, shove_share))
        shove_min = strength_for_top_share(shove_share)

        if chen >= shove_min:
            return self._all_in(state, to_call)

        if to_call == 0:
            return Action.check()

        # A limp/blind price is not an automatic Chen-score call. Check its
        # actual expected chip value against the ranges already inferred.
        ranges, range_modes = self._preflop_ranges(state, opponents, to_call, bb)
        required, pot_layers = self._call_price(state, opponents, to_call)
        equity = self._equity(
            me.hole_cards, [], len(opponents), ranges,
            [required], range_modes, pot_layers,
        )
        return Action.call() if equity >= required else Action.fold()

    # ----------------------------------------------------------------- postflop

    def _post_flop(self, state: GameState) -> Action:
        me = state.my_player
        stack = me.chips_in_stack
        to_call = self._to_call(state)
        opponents = self._opponents(state)

        if not opponents:
            return Action.check()

        board = list(state.community_cards)
        hole = list(me.hole_cards)
        current_layers = self._side_pot_layers(state, opponents, 0)
        pot = sum(amount for amount, _ in current_layers) if current_layers else _pot_total(state)
        position = self._position_factor(state)
        board_wetness, board_highness = self._board_texture(board)

        aggression = self._aggression_level(opponents, to_call)
        fight_back = max(self._bully_level(opponents, to_call), 0.5 * aggression)
        station = self._any_station(opponents)
        fold_ratio = self._fold_equity_ratio(opponents)
        # If an opponent called one of our earlier streets and remains in the
        # hand, lower our expectation that they will fold to another barrel.
        fold_ratio *= self._postflop_continuation_factor(opponents)

        call_layers = None
        if to_call > 0:
            required, call_layers = self._call_price(state, opponents, to_call)
            contestable_after_call = (
                sum(amount for amount, _ in call_layers)
                if call_layers else _contestable_pot_after_call(state, to_call)
            )
        else:
            required = 0.0
            contestable_after_call = pot
        # Estimate bet size relative to the pot before the opponent's incremental bet.
        pot_before_bet = max(1, contestable_after_call - 2 * to_call) if to_call > 0 else pot
        bet_ratio = min(1.0, to_call / pot_before_bet) if to_call > 0 else 0.0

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
            call_bettor = self._bettor(opponents, board_size=len(board), preflop=False)
            call_threshold += CALL_SHIFT_BY_TYPE[self.tracker.classify(call_bettor.id)]

        # Equity against the range their bet implies (any hand if nobody has bet)
        ranges = self._opponent_ranges(opponents, to_call, bet_ratio)
        range_modes = self._baseline_range_modes(state, opponents, postflop=True)
        thresholds = [raise_threshold, value_threshold] + ([call_threshold] if to_call > 0 else [])
        equity_layers = call_layers if to_call > 0 else current_layers
        board_range = None
        if to_call > 0 and bet_ratio >= 0.22 and len(board) in (3, 4):
            bettor = self._bettor(opponents, board_size=len(board), preflop=False)
            index = opponents.index(bettor)
            board_range = (index, self._betting_combinations(
                hole, board, bettor, range_modes[index], bet_ratio,
            ))
        if len(board) == 5 and len(opponents) == 1:
            equity = self._river_equity(hole, board, opponents[0], ranges[0],
                                        range_modes[0], to_call, bet_ratio)
        else:
            equity = self._equity(hole, board, len(opponents), ranges, thresholds,
                                  range_modes, equity_layers, board_range)
            if len(board) < 5 and any(p.chips_in_stack for p in opponents):
                equity += (position - 0.5) * self.POSITION_EQUITY_WEIGHT
        self._decent_hand = equity >= self.DECENT_HAND_EQUITY

        if len(board) == 5 and len(opponents) == 1 and to_call == 0:
            target = opponents[0]
            if target.chips_in_stack <= 0:
                return Action.check()
            return self._river_bet(state, target, equity, pot)

        # All remaining opponents are already all-in: no one can call a new
        # bet or raise. If free, take the showdown; otherwise price only the call.
        if not any(p.chips_in_stack > 0 for p in opponents):
            if to_call <= 0:
                return Action.check()
            final_threshold = required if len(board) == 5 else call_threshold
            return Action.call() if equity >= final_threshold else Action.fold()

        if not to_call and equity >= 0.73:
            # A limper calling on a later street is stronger evidence about this
            # hand than their average across all positions and previous hands.
            willing = [p for p in opponents if p.chips_in_stack > 0 and
                       self._willing_caller(p) >= 0.55]
            if willing:
                effective = min(stack, max(p.chips_in_stack for p in willing))
                streets_left = 6 - len(board)
                geometric = 0.5 * ((1 + 2 * effective / max(1, pot)) ** (1 / streets_left) - 1)
                cap = 8.0 if equity >= 0.88 else 2.5
                if len(opponents) == 1 and equity >= 0.84:
                    _, caller = self._reads.predict(willing[0], self._bb)
                    if caller >= 0.78:
                        return self._all_in(state, to_call)
                amount = min(stack, effective, max(state.min_raise, int(pot * min(cap, geometric))))
                if amount >= state.min_raise or amount == stack:
                    return self._raise_action(amount)

        # Pot committed: no more folding on a whim, but only shove with a hand that deserves it
        committed_shove = self.SHORT_COMMITTED_SHOVE_EQUITY if m <= self.SHORT_COMMIT_M else self.COMMITTED_SHOVE_EQUITY
        if self._committed_fraction() > self._commit_threshold(m):
            if equity >= committed_shove:
                return self._all_in(state, to_call)
            if to_call == 0:
                return Action.check()
            return Action.call() if equity >= required else Action.fold()

        outs = count_outs(hole, board)

        # When checked to, compare check against a small menu of bet sizes.
        # This local-best-response approximation can find profitable thin value
        # bets and bluffs without adding another Monte Carlo pass.
        if to_call == 0 and len(board) == 3 and equity < 0.65:
            # Risk only one blind to pick up a checked pot. A checked big blind
            # has not volunteered chips and may give it up with almost any hand.
            if all(p.chips_in_stack > 0 for p in opponents):
                fold = 1.0
                for target in opponents:
                    pre_fold, fixed_call = self._reads.predict(target, self._bb)
                    role = self.tracker.preflop_role(target.id)
                    prior = 0.72 * pre_fold if role is None else 0.38 * pre_fold
                    q = self.tracker.fold_prob(target.id, False, prior)
                    fold *= min(q, 1 - fixed_call)
                amount = min(stack, max(self._bb, state.min_raise))
                if fold * pot > 1.15 * (1 - fold) * amount:
                    return self._raise_action(amount)

        if to_call == 0:
            lbr_action = self._lbr_bet_action(
                state, opponents, equity, pot, range_modes=range_modes,
            )
            if lbr_action is not None:
                return lbr_action

        if to_call > 0:
            pot_after_call = contestable_after_call

            if equity >= raise_threshold:
                fraction = self._bet_fraction(equity, fight_back)
                return self._sized_raise(state, fraction, to_call, pot_after_call)

            # Big combination draws sometimes raise as a semi-bluff
            if (outs >= self.COMBO_DRAW_OUTS and equity >= required and not station
                    and all(p.chips_in_stack > 0 for p in opponents)):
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

        # Checked to us: value bet strong hands. Size up against callers and
        # coordinated boards, where denying draws has extra value; use smaller
        # bets on dry boards to keep dominated hands in.
        if equity >= value_threshold:
            station_weight = sum(
                self.tracker.classify(p.id) == STATION for p in opponents
            ) / max(1, len(opponents))
            fraction = self._bet_fraction(equity, fight_back)
            fraction += self.STATION_VALUE_SIZE_BONUS * station_weight
            fraction *= 0.90 + self.WET_BOARD_VALUE_SIZE_BONUS * board_wetness
            fraction = max(0.25, min(1.50, fraction))
            return self._sized_raise(state, fraction, to_call, pot)

        # Everyone left gives up to bets: just bet, whatever we hold
        if any(p.chips_in_stack <= 0 for p in opponents):
            return Action.check()

        if not station and len(opponents) <= 2 and self._all_fold_prone(opponents):
            if self._rng.random() < self.EXPLOIT_BET_FREQ:
                return self._sized_raise(state, self.EXPLOIT_BET_FRACTION, to_call, pot, bluff=True)

        if not station:
            # Continuation bet after raising preflop, mostly against few opponents
            if self._board_size == 3 and self._was_aggressor and len(opponents) <= 2:
                texture_factor = max(0.60, min(1.25, 1.0 + 0.18 * board_highness - 0.45 * board_wetness))
                cbet_frequency = self.CBET_BASE_FREQ * (1 + 0.5 * urgency) * fold_ratio * texture_factor
                if self._rng.random() < min(self.BLUFF_MAX_FREQ, cbet_frequency):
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

    @staticmethod
    def _board_texture(board: list[Card]) -> tuple[float, float]:
        """Return (wetness, high-card advantage) on a 0..1 scale.

        Wetness rises with flush draws and connected ranks. High-card
        advantage measures how much the board favours a preflop raiser's range.
        """
        if not board:
            return 0.0, 0.0
        ranks = [_RANK_VALUE[c.rank] for c in board]
        unique = set(ranks)
        suit_max = max(Counter(c.suit for c in board).values(), default=0)
        suit_wet = 0.0 if suit_max <= 1 else (0.22 if suit_max == 2 else (0.58 if suit_max == 3 else 0.80))

        # Largest concentration of distinct ranks inside any five-rank window.
        connected = max(
            (sum(1 for r in unique if low <= r <= low + 4) for low in range(2, 11)),
            default=0,
        )
        straight_wet = max(0.0, min(1.0, (connected - 2) / 3.0))
        paired = len(ranks) - len(unique)
        paired_adjustment = -0.10 * min(2, paired)
        wetness = max(0.0, min(1.0, 0.58 * suit_wet + 0.42 * straight_wet + paired_adjustment))

        high_cards = sum(1 for r in unique if r >= 12)  # Q/K/A
        highness = max(0.0, min(1.0, high_cards / 2.0))
        return wetness, highness

    def _bet_fraction(self, equity: float, fight_back: float) -> float:
        """How much of the pot to bet: bigger for stronger hands, bigger again when bullied."""
        strength = max(0.0, min(1.0, (equity - 0.5) / 0.5))
        fraction = self.MIN_BET_FRACTION + (self.MAX_BET_FRACTION - self.MIN_BET_FRACTION) * strength
        fraction += self.FIGHT_BACK_SIZE_BONUS * fight_back
        return min(fraction, self.MAX_BET_FRACTION_BULLIED)

    def _lbr_bet_action(
        self, state: GameState, opponents: list[Player], equity: float, pot: int,
        range_modes: list[str] | None = None,
    ) -> Action | None:
        """Choose a checked-to bet using a lightweight Local-Best-Response EV model.

        For a small set of pot fractions, estimate (a) the probability everyone
        folds from the opponent tracker and (b) the equity we retain when called.
        The latter is discounted because a caller's range is stronger than their
        range before facing the bet. This is deliberately a one-street heuristic,
        not a substitute for a solved postflop game tree.

        Side-pot/all-in cases are excluded: their response trees need separate
        action-conditioned pot-layer calculations.
        """
        if not self.USE_LBR_BET_SELECTION or not opponents or pot <= 0:
            return None
        me = state.my_player
        stack = max(0, int(me.chips_in_stack))
        if stack <= 0:
            return None

        modes = list(range_modes or [])
        modes += [""] * (len(opponents) - len(modes))
        min_bet = max(1, int(getattr(state, "min_raise", 0) or 0), self._big_blind(state))
        check_ev = float(equity) * pot  # Checking realises showdown equity without investing more.
        candidate_evs: list[tuple[float, int]] = []
        best_ev = check_ev
        considered = 0

        for fraction in self.LBR_BET_FRACTIONS:
            amount = max(min_bet, int(pot * fraction))
            if amount <= 0 or amount >= stack:
                continue
            if amount > self.LBR_MAX_STACK_FRACTION * stack:
                continue
            # If any opponent cannot cover the bet, an all-in response creates
            # a different side-pot tree; leave that spot to the normal logic.
            if any(max(0, int(p.chips_in_stack)) < amount for p in opponents):
                continue
            considered += 1

            fold_probs = []
            call_penalties = []
            call_weights = []
            for i, player in enumerate(opponents):
                kind = self.tracker.classify(player.id)
                prior = FOLD_PRIOR_BY_TYPE[kind]
                if (len(state.community_cards) == 3 and modes[i] == "basic_weak"):
                    prior = max(prior, self.BASELINE_FOLD_TO_FLOP_BET)
                base_fold = self.tracker.fold_prob(player.id, preflop=False, prior=prior)
                prior_continues = [
                    s for s in self.tracker.continued_vs_our_bet(player.id)
                    if s in (3, 4) and s < self._board_size
                ]
                if prior_continues:
                    continue_factor = self._postflop_continuation_factor([player])
                    base_fold *= continue_factor
                size_adjustment = self.LBR_SIZE_FOLD_SLOPE * math.log2(max(0.25, fraction) / 0.50)
                fold_prob = max(0.02, min(0.96, base_fold + size_adjustment))
                if kind == STATION:
                    fold_prob = min(fold_prob, 0.38)
                fold_probs.append(fold_prob)
                call_prob = 1.0 - fold_prob
                call_weights.append(call_prob)
                call_penalties.append(self.LBR_CALL_RANGE_PENALTY[kind] * call_prob)

            all_fold = math.prod(fold_probs)
            any_call = 1.0 - all_fold
            if any_call <= 1e-9:
                called_equity = equity
                callers_if_called = 0.0
            else:
                weighted_penalty = sum(call_penalties) / max(1e-9, sum(call_weights))
                called_equity = max(0.01, min(0.99, equity - weighted_penalty))
                callers_if_called = sum(call_weights) / any_call

            # If called, our bet and the expected matching contributions enter
            # the pot. The cost of our bet is paid once, irrespective of callers.
            called_pot = pot + amount * (1.0 + callers_if_called)
            ev = all_fold * pot + any_call * (called_equity * called_pot - amount)
            candidate_evs.append((ev, amount))
            best_ev = max(best_ev, ev)

        if not candidate_evs or best_ev - check_ev < self.LBR_MIN_EV_EDGE * pot:
            return None

        # Do not become perfectly predictable in bet sizing: use a softmax over
        # near-equivalent candidates, strongly favouring the highest estimated EV.
        near_best = [item for item in candidate_evs if item[0] >= best_ev - self.LBR_MIX_GAP * pot]
        temperature = max(1e-6, self.LBR_MIX_TEMPERATURE * pot)
        weights = [math.exp(max(-30.0, (ev - best_ev) / temperature)) for ev, _ in near_best]
        total_weight = sum(weights)
        pick = self._rng.random() * total_weight
        chosen_amount = near_best[-1][1]
        for (ev, amount), weight in zip(near_best, weights):
            pick -= weight
            if pick <= 0:
                chosen_amount = amount
                break
        return self._raise_action(int(chosen_amount))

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
        if not bluff and self._start_chips > 0:
            committed = (self._start_chips - (remaining - amount)) / self._start_chips
            if committed > self._commit_threshold(self._m_eff(state)):
                return self._all_in(state, to_call)

        return self._raise_action(amount)

    # ------------------------------------------------------------------ helpers

    def _side_pot_layers(
        self, state: GameState, opponents: list[Player], call_cost: int = 0,
    ) -> list[tuple[float, tuple[int, ...]]] | None:
        """Build the pots hero can win, using cumulative chips committed this hand.

        Player stacks let us estimate total contribution across streets:
        starting_stack - current_stack. Folded players still contribute to pot
        amounts, but are never eligible to win. Each returned layer is
        (amount, eligible opponent indices); hero is implicitly eligible.

        If contribution history is unavailable, return None and retain the
        conservative single-pot equity model instead of inventing side pots.
        """
        if not opponents or self._start_chips <= 0:
            return None

        table = _state_players(state)
        me = state.my_player
        hero_table_index = next((i for i, p in enumerate(table) if self._is_me(p, me)), None)
        if hero_table_index is None:
            return None

        opp_index: dict[tuple[str, int], int] = {}
        for i, player in enumerate(opponents):
            key = ("pid", int(player.id)) if player.id is not None else ("obj", id(player))
            opp_index[key] = i

        contributions: list[float] = []
        for player in table:
            bet = max(0, int(getattr(player, "chips_bet", 0) or 0))
            if self._is_me(player, me):
                start_stack = self._start_chips
            else:
                start_stack = self.tracker.starting_stack(player.id) if player.id is not None else 0

            if start_stack > 0:
                committed = max(float(bet), float(start_stack - max(0, int(player.chips_in_stack))))
            else:
                # With no stable id we only know this street's contribution;
                # on later streets that is not enough to safely infer side pots.
                if state.community_cards:
                    return None
                committed = float(bet)
            contributions.append(max(0.0, committed))

        current_pot = float(_pot_total(state))
        known = sum(contributions)
        if known > current_pot and known > 0:
            # Protect against an engine convention mismatch or an opponent first
            # observed after the hand started. The pot itself is authoritative.
            scale = current_pot / known
            contributions = [value * scale for value in contributions]

        contributions[hero_table_index] += max(0, min(int(call_cost), int(me.chips_in_stack)))
        target_pot = current_pot + max(0, min(int(call_cost), int(me.chips_in_stack)))
        extra_pot = max(0.0, target_pot - sum(contributions))

        active_indices: list[int] = []
        for player in table:
            if self._is_me(player, me) or player.has_folded:
                continue
            key = ("pid", int(player.id)) if player.id is not None else ("obj", id(player))
            if key in opp_index:
                active_indices.append(opp_index[key])

        layers: list[tuple[float, tuple[int, ...]]] = []
        levels = sorted({value for value in contributions if value > 0})
        previous = 0.0
        for level in levels:
            contributors = [i for i, value in enumerate(contributions) if value + 1e-9 >= level]
            amount = (level - previous) * len(contributors)
            hero_eligible = contributions[hero_table_index] + 1e-9 >= level
            eligible = []
            if hero_eligible:
                for player in table:
                    if self._is_me(player, me) or player.has_folded:
                        continue
                    key = ("pid", int(player.id)) if player.id is not None else ("obj", id(player))
                    idx = opp_index.get(key)
                    table_idx = next((j for j, candidate in enumerate(table) if candidate is player), None)
                    if idx is not None and table_idx is not None and contributions[table_idx] + 1e-9 >= level:
                        eligible.append(idx)
            # A layer with no live opponent is an uncalled return, not a pot
            # hero can win from someone else.
            if amount > 0 and eligible:
                layers.append((amount, tuple(sorted(set(eligible)))))
            previous = level

        # Antes, dead chips, or contributions from players first seen late in a
        # hand may not be attributable. Treat that residual as main-pot money
        # contested by every remaining player.
        if extra_pot > 0 and active_indices:
            layers.insert(0, (extra_pot, tuple(sorted(set(active_indices)))))

        # Merge layers with identical eligibility to reduce per-sample work.
        merged: dict[tuple[int, ...], float] = {}
        for amount, eligible in layers:
            merged[eligible] = merged.get(eligible, 0.0) + amount
        result = [(amount, eligible) for eligible, amount in merged.items() if amount > 0]
        return result or None

    def _call_price(
        self, state: GameState, opponents: list[Player], call_cost: int,
    ) -> tuple[float, list[tuple[float, tuple[int, ...]]] | None]:
        """Return break-even equity and the matching side-pot model for a call."""
        layers = self._side_pot_layers(state, opponents, call_cost)
        if layers:
            contestable = sum(amount for amount, _ in layers)
            if contestable > 0:
                return min(1.0, max(0.0, call_cost / contestable)), layers
        return _pot_odds(state, call_cost), None

    def _betting_combinations(self, hole, board, bettor, mode, size):
        """Weight a flop or turn bettor's legal hands by made strength and draws."""
        board = [_CARD_CODE[c] for c in board]
        known = set(board) | {_CARD_CODE[c] for c in hole}
        minimum = self._preflop_min(bettor)
        if mode == "basic_weak":
            pairs = _NONBASIC_PAIR_CODES
        elif mode == "basic_strong":
            pairs = _BASIC_PAIR_CODES
        else:
            pairs = [(a, b) for score, a, b in _pair_scores()
                     if mode in ("any_two", "random") or minimum <= 0 or score >= minimum]
        options = [(a, b) for a, b in pairs if a not in known and b not in known]
        if not options:
            options = list(combinations([c for c in _ALL_CODES if c not in known], 2))
        values = [_eval_codes(board + [a, b]) for a, b in options]
        cutoff = sorted(values, reverse=True)[int((0.42 - 0.18 * size) * (len(values) - 1))]
        kind = self.tracker.classify(bettor.id)
        weight = 2 if kind in (SHOVER, MANIAC, MIN_RAISER) else 5
        suits = [sum(c % 4 == suit for c in board) for suit in range(4)]
        ranks = 0
        for card in board:
            ranks |= 1 << (card >> 2)
        weighted = list(options)
        for pair, value in zip(options, values):
            a, b = pair
            if value >= cutoff:
                weighted.extend([pair] * weight)
                continue
            flush_draw = any(suits[suit] + (a % 4 == suit) + (b % 4 == suit) == 4
                             and suits[suit] < 4 for suit in {a % 4, b % 4})
            mask = ranks | (1 << (a >> 2)) | (1 << (b >> 2))
            mask |= ((mask >> 14) & 1) << 1
            open_ended = any(mask >> low & 15 == 15 and (mask ^ ranks) & (15 << low)
                             for low in range(2, 11))
            if flush_draw or open_ended:
                weighted.append(pair)
        return weighted

    def _willing_caller(self, opponent):
        """Estimate how much of the response is insensitive to hand strength."""
        t = self.tracker
        stats = t.stats(opponent.id)
        calls = t.continued_vs_our_bet(opponent.id)
        prior_calls = sum(street < self._board_size for street in calls)
        passive = (stats["pfr"] or 0) <= 0.18 and not t.aggressive_streets(opponent.id)
        _, caller = self._reads.predict(opponent, self._bb)
        if not passive:
            return 0.05
        observed, paid = self._large_responses.get((opponent.id, opponent.blind), (0, 0))
        sticky = (paid + 0.25) / (observed + 3)
        if prior_calls:
            sticky += 0.15 * min(prior_calls, 2)
            if t.preflop_role(opponent.id) in ("caller", "limper"):
                sticky += 0.15
        if t.is_station(opponent.id):
            sticky += 0.20
        return min(0.94, max(sticky, 0.92 * caller))

    def _river_bet(self, state, target, equity, pot):
        """Compare checking with legal bet sizes using actual showdown outcomes.

        A fraction of callers continues with any hand. Selective callers pay
        with the strongest hands in their range, including fractional ties.
        """
        effective = min(state.my_player.chips_in_stack, target.chips_in_stack)
        if effective <= 0:
            return Action.check()
        t = self.tracker
        sticky = self._willing_caller(target)
        prior = FOLD_PRIOR_BY_TYPE[t.classify(target.id)]
        base_call = 1 - t.fold_prob(target.id, False, prior)
        if t.continued_vs_our_bet(target.id):
            base_call = max(base_call, 0.5)
        minimum = min(effective, max(1, state.min_raise))
        sizes = {minimum}
        cap = 2.0 if sticky < 0.55 else 5.0
        for f in (0.33, 0.66, 1.0, cap):
            sizes.add(max(minimum, min(effective, round(pot * f))))
        # Against a caller who repeatedly pays large bets, include a stack-sized
        # value bet. A fold still wins the entire pot when holding the nuts.
        if sticky >= 0.55 or equity >= 0.97:
            sizes.add(effective)
        loss, tie = self._river_loss_tie
        best_gain, best = 0.012 * pot, 0
        for amount in sorted(sizes):
            fraction = amount / max(1, pot)
            # Even calling stations become more price-sensitive to large overbets.
            _, fixed_call = self._reads.predict(target, self._bb)
            loose = max(0.80 * fixed_call ** 2,
                        sticky / (1 + 0.18 * max(0, fraction - 1)))
            selective = min(0.96, max(0.02, base_call * (1.5 / (1 + fraction)) ** 0.85))
            prior = loose + (1 - loose) * selective
            call = self.tracker.continue_rate(target.id, 3, False, amount, pot + 2 * amount, prior)
            # Scale both caller components on a downward update. On an upward
            # update add selective calls first, preserving their showdown ordering.
            if call < prior:
                loose *= call / prior
            selective = min(1.0, max(0.0, (call - loose) / max(1e-9, 1 - loose)))
            # Unconditional showdown share from the selective calling slice.
            losses = min(loss, selective)
            ties = min(tie, selective - losses)
            share = loose * equity + (1 - loose) * (selective - losses - 0.5 * ties)
            gain = (1 - call + share - equity) * pot + (2 * share - call) * amount
            # Only risk a big bluff when observed folds actually support it.
            if equity < 0.48 and (amount > pot or not t.hands_seen(target.id)):
                continue
            if gain > best_gain:
                best_gain, best = gain, amount
        return self._raise_action(best) if best else Action.check()

    def _river_equity(self, hole, board, opponent, minimum, mode, to_call, bet_ratio):
        equity, loss, tie = self._river_outcomes(hole, board, opponent, minimum, mode, to_call, bet_ratio)
        if not to_call:
            self._river_loss_tie = (loss, tie)
        return equity

    def _river_outcomes(self, hole, board, opponent, minimum, mode, to_call, bet_ratio):
        """Enumerate every allowed hand. A river wager weights made hands and bluffs."""
        board_codes = [_CARD_CODE[c] for c in board]
        hero_codes = [_CARD_CODE[c] for c in hole]
        hero_value = _eval_codes(board_codes + hero_codes)
        known = set(board_codes + hero_codes)
        deck = [c for c in _ALL_CODES if c not in known]
        if mode == "basic_strong":
            pairs = _BASIC_PAIR_CODES
        elif mode == "basic_weak":
            pairs = _NONBASIC_PAIR_CODES
        elif minimum > 0 and mode not in ("random", "any_two"):
            pairs = ((a, b) for score, a, b in _pair_scores() if score >= minimum)
        else:
            pairs = combinations(deck, 2)
        pairs = [(a, b) for a, b in pairs if a not in known and b not in known]
        if not pairs:
            pairs = list(combinations(deck, 2))
        weights = [1.0] * len(pairs)
        t = self.tracker
        continued = t.continued_vs_our_bet(opponent.id)
        led = t.aggressive_streets(opponent.id)
        sticky = self._willing_caller(opponent)
        for street, earlier in self._street_boards.items():
            if street not in continued and street not in led:
                continue
            made = [_eval_codes((*earlier, a, b)) for a, b in pairs]
            ordered = sorted(made)
            # Calling/betting earlier favours pairs and draws on that board.
            # Use the cards then visible, so a missed draw still reaches the river.
            floor = 0.27 + 0.55 * sticky if street in continued else 0.24
            suits = [sum(c % 4 == i for c in earlier) for i in range(4)]
            board_mask = sum(1 << r for r in {c >> 2 for c in earlier})
            for i, (a, b) in enumerate(pairs):
                strength = bisect_left(ordered, made[i]) / len(ordered)
                fd = any(suits[k] < 4 and suits[k] + (a % 4 == k) + (b % 4 == k) == 4
                         for k in {a % 4, b % 4})
                ranks = board_mask | (1 << (a >> 2)) | (1 << (b >> 2))
                straight_draw = any(((ranks >> low) & 15) == 15 and
                                    ((ranks ^ board_mask) & (15 << low)) for low in range(2, 11))
                if fd or straight_draw:
                    strength = max(strength, 0.58)
                weights[i] *= floor + (1 - floor) * strength ** 1.5

        values = [_eval_codes(board_codes + [a, b]) for a, b in pairs]
        if to_call:
            cutoff = sorted(values, reverse=True)[int((0.50 - 0.28 * bet_ratio) * (len(values) - 1))]
            broad = 0.68 if t.classify(opponent.id) in (SHOVER, MANIAC, MIN_RAISER) else 0.32
            total = sum(weights)
            strong_mass = sum(w for w, v in zip(weights, values) if v >= cutoff)
            weights = [w * (broad + (1 - broad) * total / strong_mass * (v >= cutoff))
                       for w, v in zip(weights, values)]
        total = sum(weights)
        loss = sum(w for w, v in zip(weights, values) if v > hero_value) / total
        tie = sum(w for w, v in zip(weights, values) if v == hero_value) / total
        return 1.0 - loss - 0.5 * tie, loss, tie

    def _equity(
        self, hole, board, n_opponents: int, ranges: list[float], thresholds: list[float],
        range_modes: list[str] | None = None,
        pot_layers: list[tuple[float, tuple[int, ...]]] | None = None,
        board_range: tuple[int, list] | None = None,
    ) -> float:
        """Monte Carlo equity with adaptive extra samples near decision boundaries."""
        first, first_n = estimate_equity(
            hole, board, n_opponents, self.EQUITY_SAMPLES, self._rng, ranges,
            opponent_range_modes=range_modes, return_samples=True, pot_layers=pot_layers, board_range=board_range,
        )
        if first_n <= 0:
            return first
        if any(abs(first - threshold) < self.EQUITY_UNCERTAIN_BAND for threshold in thresholds):
            extra, extra_n = estimate_equity(
                hole, board, n_opponents, self.EXTRA_SAMPLES, self._rng, ranges,
                opponent_range_modes=range_modes, return_samples=True, pot_layers=pot_layers, board_range=board_range,
            )
            if extra_n > 0:
                return (first * first_n + extra * extra_n) / (first_n + extra_n)
        return first

    def _ante_scale(self, state: GameState) -> float:
        """Shrink effective stack (in BB) by the extra per-orbit cost of antes, like M does."""
        bb = max(1, self._big_blind(state))
        small = getattr(state, "small_blind", 0) or bb // 2
        ante = max(0, int(getattr(state, "ante", 0) or 0))
        n = len(getattr(state, "players", []) or [])
        cost_bb = (small + bb + ante * n) / bb
        return max(0.35, min(1.0, 1.5 / max(1.5, cost_bb)))

    def _benchmark_m(self, state: GameState, player: Player) -> float:
        """Reconstruct the uploaded opponent's M value from its source code."""
        bb = self._big_blind(state)
        small = getattr(state, "small_blind", 0) or bb // 2
        ante = max(0, int(getattr(state, "ante", 0) or 0))
        table_size = len(getattr(state, "players", []) or [])
        orbit_cost = max(1, small + bb + ante * table_size)
        return (max(0, player.chips_in_stack + player.chips_bet) / orbit_cost) * 1.5

    def _position_factor_for_player(self, state: GameState, target: Player) -> float:
        """Position scale used by the uploaded opponent, for any seat."""
        table = list(getattr(state, "players", []) or [])
        if len(table) < 2:
            return 0.5
        target_index = next((i for i, p in enumerate(table) if self._is_me(p, target)), None)
        small_index = next((i for i, p in enumerate(table) if p.blind is Blind.SMALL), None)
        if target_index is None or small_index is None:
            return 0.5
        n = len(table)
        offset = (target_index - small_index) % n
        if n == 2:
            return 0.2 if offset == 0 else 1.0
        action_index = (offset - 2) % n
        return 0.15 + 0.85 * action_index / (n - 1)

    def _uploaded_bot_shove_share(
        self, state: GameState, shover: Player,
    ) -> float:
        """Estimate the uploaded stronger bot's actual open-shove chart.

        Its code uses an M-indexed chart, trims for players still in the hand,
        position and covering the table, then adjusts for fold equity. Matching
        this observed policy is more accurate than treating every sub-10 BB
        shove as random or forcing a generic Nash prior onto a known opponent.
        """
        m = self._benchmark_m(state, shover)
        chart = self.BENCHMARK_PUSH_CHART
        if m <= chart[0][0]:
            share = chart[0][1]
        elif m >= chart[-1][0]:
            share = chart[-1][1] * max(0.0, 1.0 - (m - chart[-1][0]) / 8.0)
        else:
            share = chart[-1][1]
            for (m0, s0), (m1, s1) in zip(chart, chart[1:]):
                if m0 <= m <= m1:
                    share = s0 + (s1 - s0) * (m - m0) / (m1 - m0)
                    break

        active_others = [
            p for p in (getattr(state, "players", []) or [])
            if not self._is_me(p, shover) and not getattr(p, "has_folded", False)
        ]
        n_opponents = max(1, len(active_others))
        share *= max(
            0.30,
            1.0 - self.BENCHMARK_PUSH_MULTIWAY_PENALTY * max(0, n_opponents - 1),
        )
        share *= 1.0 + (self._position_factor_for_player(state, shover) - 0.5) * self.BENCHMARK_PUSH_POSITION_WEIGHT

        shover_total = max(0, shover.chips_in_stack + shover.chips_bet)
        if all(
            shover_total >= 1.5 * max(0, p.chips_in_stack + p.chips_bet)
            for p in active_others
        ):
            share *= self.BENCHMARK_PUSH_LEADER_FACTOR

        fold_ratio = self._fold_equity_ratio(active_others, preflop=True)
        share *= max(0.70, min(1.30, fold_ratio ** 0.5))
        share *= self.BENCHMARK_PUSH_SHARE_SCALE
        if m <= self.BASELINE_SHORT_ANY_TWO_M:
            return 1.0
        return max(0.01, min(1.0, share))

    def _looks_like_uploaded_benchmark(self, player_id: int | None) -> bool:
        """Require actual short-stack observations before applying its chart."""
        if player_id is None:
            return False
        profile = self.tracker.profile(player_id)
        stats = profile["stats"]
        return (
            profile["kind"] in (TIGHT_SHOVER, SHOVER)
            and stats.get("short_hands", 0) >= 2
            and self.tracker.hands_seen(player_id) >= 3
        )

    def _baseline_range_modes(self, state: GameState, opponents: list[Player], postflop: bool) -> list[str]:
        """Recognise the supplied shove/fold baseline's exact conditional ranges."""
        bb = self._big_blind(state)
        modes = [""] * len(opponents)
        for i, player in enumerate(opponents):
            pid = player.id
            role = self.tracker.preflop_role(pid)
            kind = self.tracker.classify(pid)
            stats = self.tracker.stats(pid)
            start = self.tracker.starting_stack(pid) or (player.chips_in_stack + player.chips_bet)
            start_bb = start / max(1, bb)
            has_nonallin_raises = stats.get("raise_n", 0) > 0

            if role == "shover":
                if self._benchmark_m(state, player) <= self.BASELINE_SHORT_ANY_TWO_M:
                    if self.EXPLOIT_BASELINE_SHORT_ANY_TWO and kind in (UNKNOWN, TIGHT_SHOVER, SHOVER):
                        modes[i] = "random"
                elif (start_bb >= self.BASELINE_DEEP_BB
                      and self.EXPLOIT_BASELINE_DEEP_TOP_THREE and not has_nonallin_raises
                      and kind in (TIGHT_SHOVER, NIT, FOLDER)
                      and self.tracker.hands_seen(pid) >= 3):
                    modes[i] = "basic_strong"
                continue

            if postflop and role is None and player.blind is Blind.BIG and start_bb > self.BASELINE_DEEP_BB:
                # In the supplied bot, a strong big blind shoves even when
                # unopened. Reaching the flop after checking therefore selects
                # the complement of its top-three starting-hand range.
                if (not has_nonallin_raises and kind in (TIGHT_SHOVER, NIT, FOLDER)
                        and self.tracker.hands_seen(pid) >= 3):
                    modes[i] = "basic_weak"
        return modes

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
        if self.USE_SHOWDOWN_INFO and self.USE_HAND_RECORDS:
            # Someone who has shown down air after betting is weaker than their bet size says, and vice versa
            rate, _, _ = t.showdown_bluff(player_id)
            shift = self.SD_BLUFF_WEIGHT * (rate - t.SD_BLUFF_PRIOR)
            value -= max(-self.SD_MAX_RANGE_SHIFT, min(self.SD_MAX_RANGE_SHIFT, shift))
        return max(0.0, min(self.RANGE_MAX, value))

    def _preflop_min(self, player: Player) -> float:
        """What their preflop action says about the weakest hand they would have played that way (0 = nothing)."""
        if self.PF_RANGE_WEIGHT <= 0:
            return 0.0
        t = self.tracker
        role = t.preflop_role(player.id)
        if role is None or role == "shover":
            return 0.0
        if t.classify(player.id) in (SHOVER, MANIAC, MIN_RAISER):
            return 0.0  # They raise or call with nearly anything, so it tells us little
        if role == "raiser":
            share = max(0.05, min(0.60, t.pfr(player.id) * self.PF_RAISER_SCALE))
        else:
            share = max(0.15, min(0.90, t.vpip(player.id) * self.PF_CALLER_SCALE))
        floor = max(0.0, strength_for_top_share(share))
        if self.USE_SHOWDOWN_INFO and self.USE_HAND_RECORDS:
            seen, n_seen = t.showdown_floor(player.id, "raiser" if role == "raiser" else "caller")
            if seen is not None:
                blend = min(self.SD_FLOOR_BLEND_MAX, n_seen / (n_seen + self.SD_FLOOR_PRIOR_N))
                floor = (1.0 - blend) * floor + blend * max(0.0, seen - self.SD_SELECTION_BIAS)
        return floor * self.PF_RANGE_WEIGHT

    def _opponent_ranges(self, opponents: list[Player], to_call: int, size_ratio: float) -> list[float]:
        """Action-conditioned ranges, retaining information from earlier streets."""
        ranges = [self._preflop_min(p) for p in opponents]
        board_size = self._board_size

        # A prior-street aggressor remains more likely to hold a meaningful
        # hand on later streets, even after the current bet has been checked to.
        for i, player in enumerate(opponents):
            streets = self.tracker.aggressive_streets(player.id)
            if streets:
                last_street = max(streets)
                previous_size = self.tracker.bet_fraction(player.id, last_street)
                inferred = self._range_min_chen(player.id, previous_size if previous_size is not None else 0.45)
                ranges[i] = max(ranges[i], 0.80 * inferred)

        if to_call > 0:
            aggressors = [
                i for i, player in enumerate(opponents)
                if self.tracker.postflop_role(player.id, board_size) == "aggressor"
            ]
            if not aggressors:
                max_bet = max((p.chips_bet for p in opponents), default=0)
                aggressors = [i for i, p in enumerate(opponents) if p.chips_bet == max_bet]
            for i in aggressors:
                player = opponents[i]
                bet_min = self._range_min_chen(player.id, size_ratio)
                ranges[i] = max(ranges[i], bet_min)
        return ranges

    @staticmethod
    def _preflop_action_rank(state: GameState, target: Player) -> int:
        """Return the target's preflop action-order rank (0 acts first)."""
        table = list(getattr(state, "players", []) or [])
        if not table:
            return 0
        target_index = next((i for i, p in enumerate(table) if p is target), None)
        if target_index is None and getattr(target, "id", None) is not None:
            target_index = next((i for i, p in enumerate(table) if p.id == target.id), None)
        if target_index is None:
            return 0
        small_blind_index = next((i for i, p in enumerate(table) if p.blind is Blind.SMALL), None)
        if small_blind_index is None or len(table) < 2:
            return target_index
        offset = (target_index - small_blind_index) % len(table)
        return (offset - 2) % len(table)

    def _active_preflop_players(self, state: GameState) -> list[Player]:
        """Live seats sorted in current preflop action order."""
        active = [
            p for p in (getattr(state, "players", []) or [])
            if not getattr(p, "has_folded", False)
        ]
        active.sort(key=lambda player: self._preflop_action_rank(state, player))
        return active

    def _active_blind_profile(self, state: GameState) -> tuple[float, ...]:
        """Blind amounts posted by each active seat in action order."""
        active = self._active_preflop_players(state)
        return tuple(
            0.5 if p.blind is Blind.SMALL else (1.0 if p.blind is Blind.BIG else 0.0)
            for p in active
        )

    def _active_position_index(self, state: GameState, target: Player) -> int:
        """Position among live players, in preflop action order."""
        active = self._active_preflop_players(state)
        if not active:
            return 0
        for index, player in enumerate(active):
            if self._is_me(player, target):
                return index
            if target.id is not None and player.id == target.id:
                return index
        fallback = self._position_factor(state, preflop=True)
        return int(round(fallback * max(0, len(active) - 1)))

    def _preflop_ranges(self, state: GameState, opponents: list[Player], to_call: int, bb: int) -> tuple[list[float], list[str]]:
        """Action-conditioned ranges, with Nash priors for short-stack shoves/calls."""
        ranges = [0.0] * len(opponents)
        modes = [""] * len(opponents)
        if not opponents:
            return ranges, modes

        t = self.tracker
        hero = state.my_player
        hero_start = self._start_chips or (hero.chips_in_stack + hero.chips_bet)
        shovers = [p for p in opponents if t.preflop_role(p.id) == "shover"]
        main_shover = max(shovers, key=lambda p: p.chips_bet) if shovers else None
        main_shover_position = (
            self._active_position_index(state, main_shover) if main_shover is not None else 0
        )

        for i, player in enumerate(opponents):
            pid = player.id
            role = t.preflop_role(pid)
            start = t.starting_stack(pid) or (player.chips_in_stack + player.chips_bet)
            start_bb = start / max(1, bb)
            kind = t.classify(pid)
            stats = t.stats(pid)
            has_nonallin_raises = stats.get("raise_n", 0) > 0

            if role == "shover":
                models = self._reads.weights.get(pid, self._reads.PRIOR)
                if start_bb < 10 and models[4] > 0.57:
                    modes[i] = "random"
                    continue
                if (self._benchmark_m(state, player) <= self.BASELINE_SHORT_ANY_TWO_M
                        and self.EXPLOIT_BASELINE_SHORT_ANY_TWO
                        and kind in (UNKNOWN, TIGHT_SHOVER, SHOVER)):
                    # The uploaded bot only shoves any two at M <= 3.5, not
                    # throughout its entire sub-10 BB push/fold region.
                    modes[i] = "random"
                    continue
                if (start_bb >= self.BASELINE_DEEP_BB
                        and self.EXPLOIT_BASELINE_DEEP_TOP_THREE
                        and not has_nonallin_raises
                        and kind in (TIGHT_SHOVER, NIT, FOLDER)
                        and t.hands_seen(pid) >= 3):
                    modes[i] = "basic_strong"
                    continue

                effective_bb = min(start, hero_start) / max(1, bb)
                hands_seen = t.hands_seen(pid)
                observed_share = t.shove_share(pid, short=(start_bb <= self.PUSH_FOLD_BB))
                if effective_bb <= self.PUSH_FOLD_BB:
                    this_shover_position = self._active_position_index(state, player)
                    blind_profile = self._active_blind_profile(state)
                    nash_share = _NASH_PUSH_FOLD.push_share(
                        effective_bb, blind_profile, this_shover_position,
                    )
                    if self._looks_like_uploaded_benchmark(pid):
                        # Chart fingerprint explains its intentionally wide
                        # 4-10 BB shoves. A little observed-rate blending guards
                        # against small samples and opponent drift.
                        chart_share = self._uploaded_bot_shove_share(state, player)
                        observed_weight = min(0.30, hands_seen / (hands_seen + 30.0))
                        share = (1.0 - observed_weight) * chart_share + observed_weight * observed_share
                    else:
                        observed_weight = min(0.80, hands_seen / (hands_seen + 8.0))
                        share = (1.0 - observed_weight) * nash_share + observed_weight * observed_share
                else:
                    # The short-stack table is not extrapolated to deep all-ins;
                    # rely on this opponent's deep-shove history / prior instead.
                    share = observed_share
                if kind == SHOVER and not self._looks_like_uploaded_benchmark(pid):
                    # A "shover" label is evidence of a wide range, not proof
                    # of any-two. Use the smoothed observed shove frequency.
                    share = max(share, observed_share)
                elif kind == MANIAC:
                    share = max(share, 0.50)
                elif kind in (NIT, FOLDER) and hands_seen >= 5:
                    share = min(share, 0.10 if start_bb > self.BASELINE_DEEP_BB else share)
                ranges[i] = strength_for_top_share(max(0.01, min(1.0, share)))
                continue

            # A player who continued after a short-stack shove should be modelled
            # with the precomputed Nash calling range, not their general VPIP.
            shover_start = (
                t.starting_stack(main_shover.id) or
                (main_shover.chips_in_stack + main_shover.chips_bet)
            ) if main_shover is not None else 0
            called_effective_bb = min(start, shover_start, hero_start) / max(1, bb) if main_shover is not None else float("inf")
            called_shove = (
                main_shover is not None
                and called_effective_bb <= self.PUSH_FOLD_BB
                and player.chips_bet >= min(main_shover.chips_bet, start)
                and role in ("caller", "limper", "raiser")
            )
            if called_shove:
                effective_bb = called_effective_bb
                caller_position = self._active_position_index(state, player)
                blind_profile = self._active_blind_profile(state)
                call_share = _NASH_PUSH_FOLD.call_share(
                    effective_bb, blind_profile, main_shover_position, caller_position,
                )
                # Adapt the equilibrium prior to clear, observed player styles.
                if kind in (STATION, SHOVER, MANIAC):
                    call_share = min(0.95, call_share * 1.25)
                elif kind in (NIT, FOLDER, TIGHT_SHOVER):
                    call_share *= 0.80
                ranges[i] = strength_for_top_share(max(0.01, min(0.95, call_share)))
                continue

            # Ordinary callers/limpers/raisers retain the existing opponent model.
            if role in ("raiser", "limper", "caller"):
                ranges[i] = self._preflop_min(player)
                if role == "raiser" and kind not in (SHOVER, MANIAC, MIN_RAISER):
                    raise_excess = max(0.0, player.chips_bet - bb)
                    size_ratio = min(1.0, raise_excess / max(1.0, 10.0 * bb))
                    size_range = 0.70 * self._range_min_chen(pid, size_ratio)
                    ranges[i] = max(ranges[i], size_range)

        return ranges, modes

    def _postflop_continuation_factor(self, opponents: list[Player]) -> float:
        """Discount bluff fold-equity after an opponent has already continued.

        A single previous call is strong evidence against firing another pure
        bluff. Two consecutive continues are stronger still. Stations and
        maniacs receive smaller adjustments because continuing is normal for
        those profiles. This only affects fold-equity estimates, not showdown
        equity or mandatory pot-odds calls.
        """
        factor = 1.0
        current_street = self._board_size
        for player in opponents:
            prior = [s for s in self.tracker.continued_vs_our_bet(player.id) if s in (3, 4) and s < current_street]
            if not prior:
                continue
            kind = self.tracker.classify(player.id)
            per_continue = {
                STATION: 0.10,
                SHOVER: 0.15,
                MANIAC: 0.15,
                TIGHT_SHOVER: 0.30,
                MIN_RAISER: 0.25,
                LIMPER: 0.25,
                UNKNOWN: 0.30,
                FOLDER: 0.38,
                NIT: 0.38,
            }.get(kind, 0.30)
            penalty = min(0.65, per_continue * len(prior))
            factor *= (1.0 - penalty)
        return max(0.10, min(1.0, factor))

    def _fold_equity_ratio(self, opponents: list[Player], preflop: bool = False) -> float:
        """How likely they all fold to a bet, relative to what we'd assume for strangers (1 = average)."""
        ratio = 1.0
        for player in opponents:
            kind = self.tracker.classify(player.id)
            prior = FOLD_PRIOR_BY_TYPE[kind]
            role = self.tracker.preflop_role(player.id)
            start = self.tracker.starting_stack(player.id) or (player.chips_in_stack + player.chips_bet)
            start_bb = start / max(1, self._bb)
            stats = self.tracker.stats(player.id)
            if player.chips_in_stack <= 0:
                prior = 0.0                # An all-in player cannot fold to this bet
            elif kind == TIGHT_SHOVER and (player.chips_in_stack + player.chips_bet) <= self.PUSH_FOLD_BB * self._bb:
                prior = 0.30               # Preserve Claude's short-stack push/fold adjustment
            elif preflop and role is None and start_bb > self.BASELINE_DEEP_BB:
                # An uninvested deep player that has not entered the pot is
                # highly likely to be following the benchmark's fold/check rule.
                if (not stats.get("raise_n", 0) and kind in (TIGHT_SHOVER, NIT, FOLDER)
                        and self.tracker.hands_seen(player.id) >= 3):
                    prior = 0.925
            elif (not preflop and role is None and player.blind is Blind.BIG
                  and start_bb > self.BASELINE_DEEP_BB and not stats.get("raise_n", 0)
                  and kind in (TIGHT_SHOVER, NIT, FOLDER)
                  and self.tracker.hands_seen(player.id) >= 3):
                prior = self.BASELINE_FOLD_TO_FLOP_BET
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


    def _all_fold_prone(self, opponents: list[Player], preflop: bool = False) -> bool:
        """Every opponent still in folds to bets often enough that we can just bet."""
        if not opponents:
            return False
        if not preflop and any(
            any(s in (3, 4) and s < self._board_size for s in self.tracker.continued_vs_our_bet(p.id))
            for p in opponents
        ):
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
        opponents: list[Player] = []
        seen = set()
        for player in list(getattr(state, "players", []) or []):
            if self._is_me(player, me) or player.has_folded:
                continue
            key = player.id if player.id is not None else id(player)
            if key in seen:
                continue
            seen.add(key)
            opponents.append(player)
        return opponents

    def _bettor(
        self, opponents: list[Player], board_size: int | None = None,
        preflop: bool | None = None,
    ) -> Player:
        """Infer the aggressor when snapshots reveal one; otherwise use max bet.

        This avoids assigning a tied call to whichever player happens to come
        first in state.players when the original raiser can be identified.
        """
        if preflop is None:
            preflop = (self._board_size == 0)
        if preflop:
            aggressors = [
                p for p in opponents
                if self.tracker.preflop_role(p.id) in ("raiser", "shover")
            ]
        else:
            street = self._board_size if board_size is None else board_size
            aggressors = [
                p for p in opponents
                if self.tracker.postflop_role(p.id, street) == "aggressor"
            ]
        candidates = aggressors or opponents
        return max(candidates, key=lambda p: p.chips_bet)

    @staticmethod
    def _big_blind(state: GameState) -> int:
        return state.big_blind or state.min_raise or 1

    @staticmethod
    def _to_call(state: GameState) -> int:
        """Amount required to match the highest *live* contribution.

        Folded players' chips remain in the pot, but a folded player's unmatched
        bet cannot force us to put in more chips. Using their stale chips_bet here
        can turn a cheap call into an apparent stack-off.
        """
        me = state.my_player
        live_bets = [me.chips_bet]
        for player in getattr(state, "players", []) or []:
            if player is me or (me.id is not None and getattr(player, "id", None) == me.id):
                continue
            if not getattr(player, "has_folded", False):
                live_bets.append(max(0, int(getattr(player, "chips_bet", 0) or 0)))
        highest_bet = max(live_bets, default=me.chips_bet)
        return max(0, min(highest_bet - me.chips_bet, me.chips_in_stack))

    def _aggression_level(self, opponents: list[Player], to_call: int) -> float:
        """0 for a passive/unknown table, up to 1 for a very aggressive one."""
        if not opponents:
            return 0.0

        if to_call > 0:
            aggression = self.tracker.aggression(self._bettor(opponents, preflop=(self._board_size == 0)).id)
        else:
            aggression = max(self.tracker.aggression(p.id) for p in opponents)

        span = self.AGGRESSION_CEILING - self.AGGRESSION_FLOOR
        return max(0.0, min(1.0, (aggression - self.AGGRESSION_FLOOR) / span))

    def _bully_level(self, opponents: list[Player], to_call: int) -> float:
        """0 if we stand up to the table, up to 1 if the player we face keeps pushing us off hands."""
        if not opponents:
            return 0.0

        if to_call > 0:
            return self.tracker.bully_level(self._bettor(opponents, preflop=(self._board_size == 0)).id)

        return max(self.tracker.bully_level(p.id) for p in opponents)

    def _position_factor(self, state: GameState, preflop: bool = False) -> float:
        """Approximate positional advantage for the current street.

        Assumes state.players is in seating order starting at the small blind.
        Heads-up, the small blind/button acts first preflop but last postflop;
        the big blind has the reverse order. In multiway pots the preflop
        action order is UTG through button, then small blind, then big blind.
        """
        me = state.my_player
        table = list(state.players)

        my_index = next((i for i, p in enumerate(table) if self._is_me(p, me)), None)
        small_blind_index = next((i for i, p in enumerate(table) if p.blind is Blind.SMALL), None)

        if my_index is None or small_blind_index is None or len(table) < 2:
            if me.blind is Blind.SMALL:
                return 0.2 if preflop else 0.8
            if me.blind is Blind.BIG:
                return 1.0 if preflop else 0.3
            return 0.5

        n = len(table)
        offset = (my_index - small_blind_index) % n  # 0 = small blind, 1 = big blind, n-1 = button

        if n == 2:
            if preflop:
                return 0.2 if offset == 0 else 1.0
            return 0.8 if offset == 0 else 0.3

        if preflop:
            # Action order: UTG (offset 2) ... button (offset n-1),
            # small blind (offset 0), big blind (offset 1).
            action_index = (offset - 2) % n
            return 0.15 + 0.85 * action_index / (n - 1)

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
        self._last_raise_amount = amount
        return Action.raise_by(amount)

    def _raise(self, state: GameState, amount: float, to_call: int) -> Action:
        """Raise by at least double the big blind; if that's (nearly) all we have, go all in."""
        stack = state.my_player.chips_in_stack
        remaining = stack - to_call
        if remaining <= 0:
            return Action.check() if to_call == 0 else Action.call()

        bb = self._big_blind(state)
        minimum = max(2 * bb, int(getattr(state, "min_raise", bb) or bb))
        amount = max(int(amount), minimum)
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


_ERRORS: list[str] = []  # the first few tracebacks, so a bug shows up as a message instead of silent passive play


def get_diagnostics() -> dict:
    """Return in-memory hand-result diagnostics from the running bot instance."""
    return _bot.diagnostics()


def myAI(state: GameState) -> Action:
    try:
        return _bot.decide(state)
    except Exception:
        if len(_ERRORS) < 5:
            _ERRORS.append(traceback.format_exc())
        # Never lose a hand to a bug: check if it's free, otherwise fold
        me = state.my_player
        highest = max([me.chips_bet] + [p.chips_bet for p in state.players])
        return Action.check() if highest <= me.chips_bet else Action.fold()

#hi