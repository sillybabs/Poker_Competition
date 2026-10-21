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
        chenVal = 0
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
            ##work from here
        val1 = numDict[card1[0].value]
        val2 = numDict[card2[0].value]
        valMax = max(val2,val1)
        if val1 == val2:
            chenVal = val1 + val2
            if val1 == 5:
                chenVal +=1
            if chenVal < 5:
                chenVal = 5 

        elif val1 < val2:
            chenVal = val2
        else:
            chenVal = val1

        if card1[1].value == card2[1].value:
            chenVal +=2
        gap = abs(numDict2[card2[0].value] - numDict2[card1[0].value])
        if gap == 1 and valMax < 8:
            chenVal +=1
        if gap == 2:
            chenVal -= 2
        if gap == 3:
            chenVal -= 4
        if gap > 3:
            chenVal -= 5 
        #print(f"chenVal: {chenVal}")
        return chenVal




def myAI(state: GameState) -> Action:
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
    ############### pre flop ###############
    # low risk mode 
    if len(state.community_cards) == 0 and (state.big_blind < chipTotal//6):
        if chenVal > 15:
            return Action.call()
        elif chenVal > 7: 
            limit = 0.2
        else:
            if to_call > 2:
                return Action.fold()
            else:
                return Action.call()

        if state.my_player.chips_bet/chipTotal > limit:
            return Action.fold()
        else:
            return Action.call()

    # high risk mode
    elif len(state.community_cards) == 0 and (state.big_blind < chipTotal//6):
        if state.my_player.chips_bet <= state.big_blind*1.5:
            return Action.call()
        else:
            if chenVal > 15:
                return Action.call()
            elif chenVal > 6: 
                limit = 0.2
            else:
                if to_call > random.randint(0,2):
                    return Action.fold()
                else:
                    return Action.call()

            if state.my_player.chips_bet/chipTotal > limit:
                if to_call > 2:
                    return Action.fold()
                else:
                    return Action.call()
            else:
                if chenVal > 13:
                    return Action.raise_by(max(int(state.my_player.chips_in_stack * 0.1), int(state.chips_in_pot * 0.1)))
                else:
                    return Action.call()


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
            if to_call > random.randint(0,2):
                return Action.fold()
            else:
                return Action.call()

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
            if to_call > 2:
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
