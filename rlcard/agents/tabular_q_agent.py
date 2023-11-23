import numpy as np
import random
from rlcard.utils.utils import remove_illegal

class TabularQLearningAgent:
    def __init__(self, action_num, state_shape, learning_rate=0.1, discount_factor=0.99, epsilon=1.0, epsilon_end=0.1, epsilon_decay_steps=20000):
        self.action_num = action_num
        self.state_shape = state_shape
        self.learning_rate = learning_rate
        self.discount_factor = discount_factor
        self.epsilon = epsilon
        self.epsilon_end = epsilon_end
        self.epsilon_decay = epsilon_decay_steps
        self.q_table = None #np.zeros(state_shape + [action_num]) 
        self.init_table()

        self.use_raw = False  
        
        self.device = "cpu"

        # For epsilon decay
        self.epsilon_decay_factor = (epsilon - epsilon_end) / epsilon_decay_steps
        self.total_t = 0

    def init_table(self): ### failure, too many dimensions to handle tabularly ###
        
        dims = [5, # trump suit [-1,3]
                25, # flipped card [0,24]
                5, # lead suit [-1,3]
                5, # calling player [-1,3]
                5 # alone [-1,3]
        ]
        dims += [25 for _ in range(6)] # hand suits + vals
        dims += [25 for _ in range(4)] # center cards
        dims += [2 for _ in range(24)] # publicly seen cards (bools)
        dims += [self.action_num] # action space
        dims = np.hstack(dims)
        self.q_table = np.zeros(dims, dtype=float)

    def feed(self, ts):
        (state, action, reward, next_state, done) = tuple(ts)
        self.learn(state['obs'], action, reward, next_state['obs'], done)
        self.total_t += 1
        self.epsilon = max(self.epsilon_end, self.epsilon - self.epsilon_decay_factor)

    def step(self, state):
        if np.random.rand() < self.epsilon:
            temp = np.ones(self.action_num)
            temp = remove_illegal(temp, state['legal_actions'])
            return np.random.choice(np.arange(len(temp)), p=temp)
        temp = self.q_table[state['obs']]
        temp = remove_illegal(temp, state['legal_actions'])
        return np.argmax(temp) #np.argmax(self.q_table[state])
    
    # turns obs array into state indices for q-table
    def index_state(self, obs):
        # suits & players need to be incremented to get correct indices
        spdex = [0, 1, 3, 4, 5,  # one-off
                  6, 8, 10, 12, 14, 16, # hand suits
                  18, 20, 22, 24] # centre suits
        
        # ranks need to be adjusted by max(i-8, 0)
        rdex = [2, # flipped card
                7, 9, 11, 13, 15, 17, # hand
                19, 21, 23, 25] # centre
        
        obs[spdex] += 1
        obs[rdex] = max(obs[rdex]-8, 0)
        return obs

    def learn(self, state, action, reward, next_state, done):
        # ds = np.asarray(state, dtype=int) # discretized state as ints
        ds = self.index_state(state)
        # dns = np.asarray(next_state, dtype=int) # next state as ints
        dns = self.index_state(next_state)
        old_value = self.q_table[ds][action]
        next_max = np.max(self.q_table[dns])
        new_value = (1 - self.learning_rate) * old_value + self.learning_rate * (reward + self.discount_factor * next_max * (not done))
        self.q_table[ds][action] = new_value

    def eval_step(self, state):
        action_values = self.q_table[state['obs']]
        action_values = remove_illegal(action_values, state['legal_actions'])
        best_action = np.argmax(action_values)
        return best_action, action_values
    
    def save_model(self, path):
        return
    
    def load_model(self, path):
        return
    