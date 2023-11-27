'''
All the Euchre rule based agents: simulating verious levels of human strategy
'''

from collections import defaultdict

import numpy as np

from rlcard.utils.euchre_utils import LEFT, NON_TRUMP, ACTION_SPACE

def count_suits(hand, include_left=True):
    card_count = defaultdict(int)
    for card in hand:
        card_count[card[0]] += 1
        if include_left:
            if card[1] == 'J':
                card_count[LEFT[card[0]][0]] += 1
    return card_count


# This is a near-optimal Euchre agent. It always plays (high) trump where possible, then aces. 
# It will not choose to go alone at any point.
class OptimalAgent(object):
    def __init__(self):
        self.use_raw = False

    def step(self, state):
        legal_actions = state['raw_legal_actions']
        hand = state['hand']

        if len(legal_actions) == 1:
            return ACTION_SPACE[legal_actions[0]]

        if len(hand) == 6:
            suit_counts = count_suits(hand, include_left=False)
            worst_suit = min(suit_counts, key = suit_counts.get)
            cards = [card for card in hand if card[0] == worst_suit]
            worst_card = [NON_TRUMP.index(card[1]) for card in cards]
            discard = cards[np.argmin(worst_card)]
            return ACTION_SPACE[f'discard-{discard}']

        if not state['trump_called']:
            suit_counts = count_suits(hand)
            best_suit = max(suit_counts, key = suit_counts.get)  
            if state['flipped'] is not None:
                if suit_counts[state['flipped'][0]] >= 3:
                    return ACTION_SPACE['pick']
                return ACTION_SPACE['pass']
            else:
                if suit_counts[best_suit] >= 3 and best_suit != state['turned_down']:
                    return ACTION_SPACE[f"call-{best_suit}"]
                if 'pass' not in legal_actions:
                    return ACTION_SPACE[np.random.choice(legal_actions)]
                return ACTION_SPACE['pass']
        
        has_right = (state['trump'] + 'J') in legal_actions
        if has_right and len(state['center']) == 0:
            return ACTION_SPACE[state['trump'] + 'J']

        playable_trump = [card for card in legal_actions if card[0] == state['trump']]
        if len(playable_trump) > 0:
            worst_card = [NON_TRUMP.index(card[1]) for card in playable_trump]
            return ACTION_SPACE[playable_trump[np.argmin(worst_card)]]

        aces = [card for card in legal_actions if card[0] != state['trump'] and card[1] == 'A']
        if len(aces) > 0:
            return ACTION_SPACE[aces[0]]
        
        worst_card = [NON_TRUMP.index(card[1]) for card in legal_actions]
        if len(worst_card) > 0:
            return ACTION_SPACE[legal_actions[np.argmin(worst_card)]]
            
        return ACTION_SPACE[np.random.choice(legal_actions)]        

    def eval_step(self, state):
        return self.step(state), []
    

# This agent avoids playing trump where possible.
class TrumpSaverAgent(object):
    def __init__(self):
        self.use_raw = False

    def step(self, state):
        legal_actions = state['raw_legal_actions']
        hand = state['hand']

        if len(legal_actions) == 1:
            return ACTION_SPACE[legal_actions[0]]

        if len(hand) == 6:
            suit_counts = count_suits(hand, include_left=False)
            worst_suit = min(suit_counts, key = suit_counts.get)
            cards = [card for card in hand if card[0] == worst_suit]
            worst_card = [NON_TRUMP.index(card[1]) for card in cards]
            discard = cards[np.argmin(worst_card)]
            return ACTION_SPACE[f'discard-{discard}']

        if not state['trump_called']:
            suit_counts = count_suits(hand)
            best_suit = max(suit_counts, key = suit_counts.get)  
            if state['flipped'] is not None:
                if suit_counts[state['flipped'][0]] >= 3:
                    return ACTION_SPACE['pick']
                return ACTION_SPACE['pass']
            else:
                if suit_counts[best_suit] >= 3 and best_suit != state['turned_down']:
                    return ACTION_SPACE[f"call-{best_suit}"]
                if 'pass' not in legal_actions:
                    return ACTION_SPACE[np.random.choice(legal_actions)]
                return ACTION_SPACE['pass']

        aces = [card for card in legal_actions if card[0] != state['trump'] and card[1] == 'A']
        if len(aces) > 0:
            return ACTION_SPACE[aces[0]]
        
        worst_card = [NON_TRUMP.index(card[1]) for card in legal_actions]
        if len(worst_card) > 0:
            return ACTION_SPACE[legal_actions[np.argmin(worst_card)]]
            
        return ACTION_SPACE[np.random.choice(legal_actions)]        

    def eval_step(self, state):
        return self.step(state), []
    

# This agent always takes the pick action (have dealer pickup the flipped card) when possible, and plays optimally otherwise.
class AlwaysPickupAgent(object):
    def __init__(self):
        self.use_raw = False

    def step(self, state):
        legal_actions = state['raw_legal_actions']
        hand = state['hand']

        if len(legal_actions) == 1:
            return ACTION_SPACE[legal_actions[0]]

        if len(hand) == 6:
            suit_counts = count_suits(hand, include_left=False)
            worst_suit = min(suit_counts, key = suit_counts.get)
            cards = [card for card in hand if card[0] == worst_suit]
            worst_card = [NON_TRUMP.index(card[1]) for card in cards]
            discard = cards[np.argmin(worst_card)]
            return ACTION_SPACE[f'discard-{discard}']

        if not state['trump_called']:
            suit_counts = count_suits(hand)
            best_suit = max(suit_counts, key = suit_counts.get)  
            if state['flipped'] is not None:
                return ACTION_SPACE['pick']
            else:
                if suit_counts[best_suit] >= 3 and best_suit != state['turned_down']:
                    return ACTION_SPACE[f"call-{best_suit}"]
                if 'pass' not in legal_actions:
                    return ACTION_SPACE[np.random.choice(legal_actions)]
                return ACTION_SPACE['pass']
        
        has_right = (state['trump'] + 'J') in legal_actions
        if has_right and len(state['center']) == 0:
            return ACTION_SPACE[state['trump'] + 'J']

        playable_trump = [card for card in legal_actions if card[0] == state['trump']]
        if len(playable_trump) > 0:
            worst_card = [NON_TRUMP.index(card[1]) for card in playable_trump]
            return ACTION_SPACE[playable_trump[np.argmin(worst_card)]]

        aces = [card for card in legal_actions if card[0] != state['trump'] and card[1] == 'A']
        if len(aces) > 0:
            return ACTION_SPACE[aces[0]]
        
        worst_card = [NON_TRUMP.index(card[1]) for card in legal_actions]
        if len(worst_card) > 0:
            return ACTION_SPACE[legal_actions[np.argmin(worst_card)]]
            
        return ACTION_SPACE[np.random.choice(legal_actions)]        

    def eval_step(self, state):
        return self.step(state), []
    

# This agent will always pass when picking trump unless unavoidable (i.e. they are the dealer)
class NeverCallAgent(object):
    def __init__(self):
        self.use_raw = False

    def step(self, state):
        legal_actions = state['raw_legal_actions']
        hand = state['hand']

        if len(legal_actions) == 1:
            return ACTION_SPACE[legal_actions[0]]

        if len(hand) == 6:
            suit_counts = count_suits(hand, include_left=False)
            worst_suit = min(suit_counts, key = suit_counts.get)
            cards = [card for card in hand if card[0] == worst_suit]
            worst_card = [NON_TRUMP.index(card[1]) for card in cards]
            discard = cards[np.argmin(worst_card)]
            return ACTION_SPACE[f'discard-{discard}']

        if not state['trump_called']:
            if state['flipped'] is not None:
                return ACTION_SPACE['pass']
            else:
                if 'pass' not in legal_actions:
                    return ACTION_SPACE[np.random.choice(legal_actions)]
                return ACTION_SPACE['pass']
        
        has_right = (state['trump'] + 'J') in legal_actions
        if has_right and len(state['center']) == 0:
            return ACTION_SPACE[state['trump'] + 'J']

        playable_trump = [card for card in legal_actions if card[0] == state['trump']]
        if len(playable_trump) > 0:
            worst_card = [NON_TRUMP.index(card[1]) for card in playable_trump]
            return ACTION_SPACE[playable_trump[np.argmin(worst_card)]]

        aces = [card for card in legal_actions if card[0] != state['trump'] and card[1] == 'A']
        if len(aces) > 0:
            return ACTION_SPACE[aces[0]]
        
        worst_card = [NON_TRUMP.index(card[1]) for card in legal_actions]
        if len(worst_card) > 0:
            return ACTION_SPACE[legal_actions[np.argmin(worst_card)]]
            
        return ACTION_SPACE[np.random.choice(legal_actions)]        

    def eval_step(self, state):
        return self.step(state), []


# This agent will lead their worst card whenever given the opportunity.
class LeadWorstAgent(object):
    def __init__(self):
        self.use_raw = False

    def step(self, state):
        legal_actions = state['raw_legal_actions']
        hand = state['hand']

        if len(legal_actions) == 1:
            return ACTION_SPACE[legal_actions[0]]

        if len(hand) == 6:
            suit_counts = count_suits(hand, include_left=False)
            worst_suit = min(suit_counts, key = suit_counts.get)
            cards = [card for card in hand if card[0] == worst_suit]
            worst_card = [NON_TRUMP.index(card[1]) for card in cards]
            discard = cards[np.argmin(worst_card)]
            return ACTION_SPACE[f'discard-{discard}']

        if not state['trump_called']:
            suit_counts = count_suits(hand)
            best_suit = max(suit_counts, key = suit_counts.get)  
            if state['flipped'] is not None:
                if suit_counts[state['flipped'][0]] >= 3:
                    return ACTION_SPACE['pick']
                return ACTION_SPACE['pass']
            else:
                if suit_counts[best_suit] >= 3 and best_suit != state['turned_down']:
                    return ACTION_SPACE[f"call-{best_suit}"]
                if 'pass' not in legal_actions:
                    return ACTION_SPACE[np.random.choice(legal_actions)]
                return ACTION_SPACE['pass']
        
        # lead the worst card in hand
        worst_card = [NON_TRUMP.index(card[1]) for card in legal_actions]
        if len(state['center']) == 0:
            return ACTION_SPACE[legal_actions[np.argmin(worst_card)]]

        has_right = (state['trump'] + 'J') in legal_actions
        if has_right and len(state['center']) == 0:
            return ACTION_SPACE[state['trump'] + 'J']

        playable_trump = [card for card in legal_actions if card[0] == state['trump']]
        if len(playable_trump) > 0:
            worst_card = [NON_TRUMP.index(card[1]) for card in playable_trump]
            return ACTION_SPACE[playable_trump[np.argmin(worst_card)]]

        aces = [card for card in legal_actions if card[0] != state['trump'] and card[1] == 'A']
        if len(aces) > 0:
            return ACTION_SPACE[aces[0]]
        
        if len(worst_card) > 0:
            return ACTION_SPACE[legal_actions[np.argmin(worst_card)]]
            
        return ACTION_SPACE[np.random.choice(legal_actions)]        

    def eval_step(self, state):
        return self.step(state), []
