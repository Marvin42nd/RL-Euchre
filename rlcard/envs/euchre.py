'''
Changes made here to redefine how the state space is set up.
'''

from rlcard.envs import Env
from rlcard.games.euchre import Game
from rlcard.utils.euchre_utils import ACTION_SPACE, ACTION_LIST
import numpy as np

class EuchreEnv(Env):

    def __init__(self, config):
        self.game = Game()
        self.name = "euchre"

        self.actions = ACTION_LIST
        self.state_shape = [39] # [len(self.actions)]
        super().__init__(config)

    # Creates NN-compatible state array from env variables, get legal actions setup
    def _extract_state(self, state):
        # helper function to get the index of a card [1-24] or None [0]
        def get_card_index(s):
            suit = {"H":0, "D":1, "S":2, "C":3}
            if s is None:
                return [0] # no value
            if len(s) == 1:
                return [suit[s]] # just the suit, for trump or lead
            return [ACTION_SPACE[s]-10] # pull card index from actions

        # set legal actions based on environment
        state['legal_actions'] = self._get_legal_actions()
        state['raw_legal_actions'] = self.game.get_legal_actions()

        # obs: observation array to pass into network
        obs = []
        obs += get_card_index(state['trump']) # trump suit
        obs += get_card_index(state['flipped']) # proposed trump card
        obs += get_card_index(state['lead_suit']) # lead suit for trick

        # player who called trump
        if state['calling_player'] is not None:
            obs += [ [state['calling_player']] ]
        else:
            obs += [ np.array([-1]) ]
        # player who plays alone this hand (if any)
        if state['alone'] is not None:
            obs += [ [state['alone']] ]
        else:
            obs += [ np.array([-1]) ]

        obs += [get_card_index(c) for c in state['hand']] # cards in hand
        obs += [0 for _ in range(6-len(state['hand']))] # empty slots for hand
        obs += [get_card_index(c.get_index()) for c in state['center']] # cards in current trick
        obs += [0 for _ in range(4-len(state['center']))] # empty slots for trick
        obs += [ state['seen'] ] # cards played in tricks so far this hand
        state['obs'] = np.hstack(obs)
        
        return state

    def _decode_action(self, action_id):
        return ACTION_LIST[action_id]

    def _get_legal_actions(self):
        legal_actions = self.game.get_legal_actions()
        legal_ids = [ACTION_SPACE[action] for action in legal_actions]
        return legal_ids

    def get_payoffs(self):
        return self.game.get_payoffs()