'''
### Changes for CISC 856 Project ###
- Changed the action space to inlcude going alone trump calls
'''

from rlcard.core import Card, Player

LEFT = {'D': 'HJ', 'H': 'DJ', 'C':'SJ', 'S':'CJ'}

ACTION_SPACE = {
    'pass': 0,
    'pick': 1,
    'pick-alone': 2,
    'call-H': 3,
    'call-D': 4,
    'call-S': 5,
    'call-C': 6,
    'call-H-alone': 7,
    'call-D-alone': 8,
    'call-S-alone': 9,
    'call-C-alone': 10,
    'HA': 11,
    'HK': 12,
    'HQ': 13,
    'HJ': 14,
    'HT': 15,
    'H9': 16,
    'DA': 17,
    'DK': 18,
    'DQ': 19,
    'DJ': 20,
    'DT': 21,
    'D9': 22,
    'SA': 23,
    'SK': 24,
    'SQ': 25,
    'SJ': 26,
    'ST': 27,
    'S9': 28,
    'CA': 29,
    'CK': 30,
    'CQ': 31,
    'CJ': 32,
    'CT': 33,
    'C9': 34,
    'discard-HA': 35,
    'discard-HK': 36,
    'discard-HQ': 37,
    'discard-HJ': 38,
    'discard-HT': 39,
    'discard-H9': 40,
    'discard-DA': 41,
    'discard-DK': 42,
    'discard-DQ': 43,
    'discard-DJ': 44,
    'discard-DT': 45,
    'discard-D9': 46,
    'discard-SA': 47,
    'discard-SK': 48,
    'discard-SQ': 49,
    'discard-SJ': 50,
    'discard-ST': 51,
    'discard-S9': 52,
    'discard-CA': 53,
    'discard-CK': 54,
    'discard-CQ': 55,
    'discard-CJ': 56,
    'discard-CT': 57,
    'discard-C9': 58
}

ACTION_LIST = list(ACTION_SPACE.keys())

NON_TRUMP = ['9', 'T', 'J', 'Q', 'K', 'A']

def init_euchre_deck():
    ''' Initialize a standard deck of 52 cards
    Returns:
        (list): A list of Card object
    '''
    suit_list = ['S', 'H', 'D', 'C']
    rank_list = ['A', '9', 'T', 'J', 'Q', 'K']
    res = [Card(suit, rank) for suit in suit_list for rank in rank_list]
    return res

def cards2list(cards):
    return [card.get_index() for card in cards]

def is_left(card, trump):
    return card.get_index() == LEFT[trump]

def is_right(card, trump):
    return card.get_index() == trump + 'J'