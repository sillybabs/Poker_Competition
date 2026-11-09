from poker.action import Action
from poker.game_state import GameState

import random
    # hole_ranks = [card.rank for card in state.my_player.hole_cards]
    # board_ranks = [card.rank for card in state.community_cards]


class util:
    def __init__(self,state: GameState) -> None:
        self.state = state
        self.hole_ranks = [card.rank for card in state.my_player.hole_cards]
        self.hole_suits = [card.suit for card in state.my_player.hole_cards]
        self.updateBoard()


    def updateBoard(self):
        self.board_ranks = [card.rank for card in self.state.community_cards]
        self.board_suits = [card.suit for card in self.state.community_cards]


    def checkDoubles(self):
        self.updateBoard()
        if self.state.community_cards == None:
            if self.hole_ranks[0] == self.hole_ranks[1]:
                print(f"Double !! {self.hole_ranks[0]}")
                return True,[],0

        else:
            cardRead = []
            count = 0
            cumul = self.board_ranks + self.hole_ranks
            flag = False
            for i,card in enumerate(cumul):
                for j,card2 in enumerate(cumul):
                    if card == card2 and i != j:
                        flag = True
                        if not(card in cardRead):
                            cardRead.append(card)
                            if i > len(self.board_ranks) - 1:
                                count +=1
                            if j > len(self.board_ranks) - 1:
                                count +=1

            if flag:
                #print(f"DOUBLE {cardRead}")
                return True,cardRead,count/len(cardRead)
        return False,[],0


    def checkTwoPair(self):
        if len(self.checkDoubles()[1]) >= 2:
            return True
        return False



    def checkTriples(self):
        self.updateBoard()
        if self.state.community_cards == None:
            pass

        else:
            cardRead = []
            cumul = self.board_ranks + self.hole_ranks
            flag = False
            for i,card in enumerate(cumul):
                for j,card2 in enumerate(cumul):
                    for k,card3 in enumerate(cumul):
                        if card == card2 and card3 == card2 and i != j and j!=k and k !=i:
                            flag = True
                            if not(card in cardRead):
                                cardRead.append(card)


            if flag:
                #print(f"TRIPLE {cardRead}")
                return True,cardRead

        return False,None


    def checkQuads(self):
        self.updateBoard()
        if self.state.community_cards == None:
            pass

        else:
            cardRead = []
            cumul = self.board_ranks + self.hole_ranks
            flag = False
            for i,card in enumerate(cumul):
                for j,card2 in enumerate(cumul):
                    for k,card3 in enumerate(cumul):
                        for l,card4 in enumerate(cumul):
                            if card == card2 and card3 == card2 and card4 == card3 and i != j and j!=k and k!=l and l !=i:
                                flag = True
                                if not(card in cardRead):
                                    cardRead.append(card)


            if flag:
                #print(f"Quad {cardRead}")
                return True,cardRead

        return False,None


    def checkStraight(self):
        self.updateBoard()
        if self.state.community_cards == None:
            pass

        else:
            flag = False
            cumul = self.board_ranks + self.hole_ranks
            cards = [card.value for card in cumul]
            dic = {
                'two':2,
                'three':3,
                'four':4,
                'five':5,
                'six':6,
                'seven':7,
                'eight':8,
                'nine':9,
                'ten':10,
                'jack':11,
                'queen':12,
                'king':13,
                'ace':14
            }

            cards = [dic[card] for card in cards]
            cards.sort()
            if len(cards) >= 5:
                run = 0
                for i in range(len(cards)-1):
                    if cards[i+1] - cards[i] == 1:
                        run +=1
                        if run == 4:
                            flag = True
                    else:
                        run = 0
            else:
                pass

            if flag:
                #print("straight" + str(cards))
                return True
        return False

    def fullHouse(self):
        flag1,type1,_ = self.checkDoubles()
        flag2,type2 = self.checkTriples()
        if flag1 and flag2:
            if type1 != None and type2 != None:
                for card in type1:
                    for card2 in type2:
                        if card2 != card:
                            #print("FULL HOUSE!!!")
                            return True
        return False


    def checkFlush(self):
        self.updateBoard()
        if self.state.community_cards == None:
            pass

        else:
            flag = False
            cumul = self.board_suits + self.hole_suits
            suits = [card.value for card in cumul]
            spades,hearts,diamonds,clubs = 0,0,0,0
            if len(suits) >= 5:
                for suit in suits:
                    if suit == "spade":
                        spades +=1
                    elif suit == "heart":
                        hearts +=1
                    elif suit == "club":
                        clubs +=1
                    elif suit == "diamond":
                        diamonds +=1
                if spades >=5 or diamonds >=5 or hearts >=5 or clubs >=5 :
                    flag = True
            if flag:
                #print(f"flush {cumul[0]}")
                return True
        return False

    def checkRoyal(self):
        if self.checkStraight() and self.checkFlush():
            #print("straight flush")
            return True
        return False

    def chen(self):
        card1 = [self.hole_ranks[0],self.hole_suits[0]]
        card2 = [self.hole_ranks[1],self.hole_suits[1]]
        numDict = {
            "two":1,
            "three":1.5,
            "four":2,
            "five":2.5,
            "six":3,
            "seven":3.5,
            "eight":4,
            "nine":4.5,
            "ten":5,
            "jack":6,
            "queen":7,
            "king":8,
            "ace":10}

        numDict2 = {
                "two":2,
                "three":3,
                "four":4,
                "five":5,
                "six":6,
                "seven":7,
                "eight":8,
                "nine":9,
                "ten":10,
                "jack":11,
                "queen":12,
                "king":13,
                "ace":14}

        val1 = numDict[card1[0].value]
        val2 = numDict[card2[0].value]
        rank1 = numDict2[card1[0].value]
        rank2 = numDict2[card2[0].value]
        valMax = max(val1,val2)

        if rank1 == rank2:
            # pocket pair: double the points, minimum 5, pair of fives gets +1
            chenVal = max(5, val1*2)
            if rank1 == 5:
                chenVal += 1
        else:
            chenVal = valMax
            if card1[1].value == card2[1].value:
                chenVal += 2

            gap = abs(rank1 - rank2)
            if gap == 2:
                chenVal -= 1
            elif gap == 3:
                chenVal -= 2
            elif gap == 4:
                chenVal -= 4
            elif gap >= 5:
                chenVal -= 5

            # connected or one-gap hands get +1 if the high card is below a queen
            if gap <= 2 and valMax < 7:
                chenVal += 1

        #print(f"chenVal: {chenVal}")
        return int(-(-chenVal // 1))   # round half points up



############### opponent tracking ###############
# Stats for every player, keyed by their id (the id is the same all tournament, even at another table).
# myAI is only called on our turn, so what each player did is INFERRED by comparing their chips_bet /
# has_folded with what we saw the last time we were called.
# Note: this relies on this module staying loaded between calls (module level variables).

PLAYER_STATS = {}   # id -> counts of what we've seen that player do
_hand = {"key": None, "ncomm": -1, "bets": {}, "max": 0, "folded": set()}


def _stats(pid):
    if pid not in PLAYER_STATS:
        PLAYER_STATS[pid] = {"hands": 0, "raises": 0, "calls": 0, "folds": 0, "faced": 0, "big": 0}
    return PLAYER_STATS[pid]


def _others(state):
    # every other player we can track by id (MyPlayer is the only one with hole_cards)
    return [p for p in state.players if not hasattr(p, "hole_cards") and p.id is not None]


def observe(state):
    me = state.my_player
    key = frozenset(me.hole_cards)
    ncomm = len(state.community_cards)
    others = _others(state)

    newHand = key != _hand["key"] or ncomm < _hand["ncomm"]
    if newHand:
        _hand["key"] = key
        _hand["bets"] = {}
        _hand["folded"] = set()
        _hand["max"] = state.big_blind
        for p in others:
            if p.chips_in_stack + p.chips_bet > 0:
                _stats(p.id)["hands"] += 1
            blind = getattr(p.blind, "value", None)      # blinds are already in, so they aren't actions
            if blind == "big":
                _hand["bets"][p.id] = state.big_blind
            elif blind == "small":
                _hand["bets"][p.id] = state.big_blind // 2
    elif ncomm != _hand["ncomm"] and max((p.chips_bet for p in others), default=0) < _hand["max"]:
        # new street and the bets were reset to 0
        _hand["bets"] = {}
        _hand["max"] = 0
    _hand["ncomm"] = ncomm

    # the bet each player was facing = biggest bet last time (or ours, so calling OUR raise isn't a "raise")
    running = max(_hand["max"], me.chips_bet)
    for p in sorted(others, key=lambda p: p.chips_bet):
        s = _stats(p.id)
        prev = _hand["bets"].get(p.id, 0)
        now = p.chips_bet
        if now < prev:
            prev = 0
        if p.has_folded:
            if p.id not in _hand["folded"]:
                _hand["folded"].add(p.id)
                if running > prev:          # folded while facing a bet
                    s["folds"] += 1
                    s["faced"] += 1
        elif now > prev:
            facing = running > prev
            if now > running:
                s["raises"] += 1
                if now >= 0.4 * (now + p.chips_in_stack):   # put 40%+ of their chips in = intimidating bet
                    s["big"] += 1
                running = now
            else:
                s["calls"] += 1
            if facing:
                s["faced"] += 1
        _hand["bets"][p.id] = now
    _hand["max"] = max([running] + [p.chips_bet for p in others])


def profile(pid):
    # (aggression, fold rate when facing a bet, number of bets/calls seen), pulled towards a normal player
    # at first so a couple of hands don't swing the read
    s = PLAYER_STATS.get(pid)
    if not s:
        return 0.3, 0.3, 0
    n = s["raises"] + s["calls"]
    agg = (s["raises"] + 1.5) / (n + 5)
    fold = (s["folds"] + 1.5) / (s["faced"] + 5)
    return agg, fold, n


def exploitFactor(agg, n):
    # 1.0 = normal player. Above 1 = bets a lot (so likely bluffing more, we can stay in with less)
    # Below 1 = passive/tight (a bet from them means something, so be more careful)
    weight = min(1.0, n / 10)      # trust the read more as we see more of them
    f = 1 + (agg - 0.3) * 1.5 * weight
    return max(0.7, min(1.4, f))


def readOpponents(state, to_call):
    # -> (factor for how much to trust their bets, number of opponents still in the hand)
    live = [p for p in _others(state) if not p.has_folded]
    if not live:
        return 1.0, 0
    if to_call > 0:
        target = [max(live, key=lambda p: p.chips_bet)]     # the player we're actually facing
    else:
        target = live                                       # nobody has bet: use the table's average
    fs = []
    for p in target:
        agg, _, n = profile(p.id)
        fs.append(exploitFactor(agg, n))
    return sum(fs) / len(fs), len(live)



def myAI(state: GameState) -> Action:
    try:
        observe(state)
    except Exception:
        pass    # tracking should never stop the bot from acting

    cards = [card.rank for card in state.community_cards] + [card.rank for card in state.my_player.hole_cards]
    helper = util(state)
    doubles,_,doubStr = helper.checkDoubles()
    twoPair = helper.checkTwoPair()
    triples,_ = helper.checkTriples()
    quads,_ = helper.checkQuads()
    flush = helper.checkFlush()
    straight = helper.checkStraight()
    royal = helper.checkRoyal()
    full = helper.fullHouse()
    chenVal = helper.chen()



    #print("community cards: ",state.community_cards)

    chipTotal = state.my_player.chips_in_stack  + state.my_player.chips_bet
    to_call = max(player.chips_bet for player in state.players) - state.my_player.chips_bet
    if state.my_player.chips_bet/chipTotal > 0.75:
            me = state.my_player
            to_call = max(player.chips_bet for player in state.players) - me.chips_bet
            left_after_calling = me.chips_in_stack - to_call
            can_be_called = any(player is not me and not player.has_folded and player.chips_in_stack > 0 for player in state.players)

            if left_after_calling <= 0 or not can_be_called:
                # A raise would only be a call, as calling takes everything we have, or nobody left has chips to call more
                return Action.check() if to_call == 0 else Action.call()

            return Action.raise_by(left_after_calling)  # Everything we have left after calling, which puts us all in


    try:
        oppFactor, oppCount = readOpponents(state, to_call)
    except Exception:
        oppFactor, oppCount = 1.0, 1

    ############### pre flop ###############

    if len(state.community_cards) == 0:

        biggest_bet = max(player.chips_bet for player in state.players)
        to_call = biggest_bet - state.my_player.chips_bet
        left_after_calling = state.my_player.chips_in_stack - to_call
        #print(chenVal)

        playerCount = 0
        for player in state.players:
            if player.chips_in_stack > 0:
                playerCount +=1
            else:
                pass

        # your original cutoff is 4. Against someone who bets a lot it goes down (they bluff more),
        # against a tight/passive player it goes up (their raise means a real hand)
        needed = max(2, min(7, 4 + (1 - oppFactor) * 10))

        if biggest_bet > state.my_player.chips_bet and chenVal > needed and playerCount == 2:
            #go all in if hand is good enough
            if left_after_calling <= 0:
                    return Action.call()
            return Action.raise_by(left_after_calling)
        elif biggest_bet > 100 and chenVal > 10  and playerCount == 2:
            if left_after_calling <= 0:
                    return Action.call()
            return Action.raise_by(left_after_calling)

        if biggest_bet > state.big_blind*2:
            return Action.check() if to_call == 0 else Action.fold()

        if left_after_calling <= 0:
            return Action.call()  # We can only just call, or not even that, so this puts us all in

        return Action.raise_by(min(state.min_raise, left_after_calling))



    ############### post flop ###############

    if len(state.community_cards) >= 3:
        #print(doubStr,state.my_player.chips_bet,chipTotal)
        if royal:
            limit = 0.8
        elif straight or flush:
            limit = 0.5
        elif full:
            limit = 0.5
        elif twoPair:
            limit = 0.3
        elif doubles and doubStr > 0.9:
            limit = 0.1
        else:
            if to_call > 0:
                return Action.fold()
            else:
                return Action.call()

        # environment: stay in longer against players who bet a lot, less against tight ones,
        # and be a bit more careful the more opponents are still in the hand
        crowd = max(0.8, 1 - 0.07 * max(0, oppCount - 1))
        limit = min(0.95, limit * oppFactor * crowd)

        if state.my_player.chips_bet/chipTotal > limit:
            return Action.fold()
        else:

            if int(limit * chipTotal)-state.my_player.chips_bet > 0:
                if int(chipTotal*0.1) > 0:
                    return Action.raise_by(int(limit * chipTotal)-state.my_player.chips_bet)
                else:
                    if to_call > 0:
                        return Action.fold()
                    else:
                        return Action.call()
            if to_call > 0:
                return Action.call()
            else:
                return Action.fold()


    ### notes: look at pot odds, and work out probabilities of a hand winning a given game, if 50% bet in already why fold?
    # if full:
    #     limit = 0.5
    #     print("full!!!!!!")
    #     return Action.raise_by(state.my_player.chips_in_stack//2)


    # if chenVal > 14:
    #     limit = 0.2
    #     if state.my_player.chips_bet < chipTotal //5:
    #         return Action.raise_by(max(1, min(state.chips_in_pot // 2,state.my_player.chips_in_stack//5)))

    # if chenVal < 7:
    #     if to_call == 0:
    #         Action.check()
    #     return Action.fold()

    # if chenVal > 6:
    #     if doubles:
    #         Action.raise_by(state.my_player.chips_in_stack//6)
    #     return Action.call() if to_call > 0 else Action.check()


    return defaultAI(state)


def defaultAI(state: GameState) -> Action: # This ai runs if myAI raises an exception, returns an invalid action or takes too long
    return Action.check() if state.my_player.chips_bet == max(player.chips_bet for player in state.players) else Action.fold()