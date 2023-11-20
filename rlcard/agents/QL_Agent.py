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
        self.q_table = np.zeros(state_shape + [action_num]) 

        self.use_raw = False  
        
        self.device = "cpu"

        # For epsilon decay
        self.epsilon_decay_factor = (epsilon - epsilon_end) / epsilon_decay_steps
        self.total_t = 0

    def feed(self, ts):
        (state, action, reward, next_state, done) = tuple(ts)
        self.learn(state, action, reward, next_state, done)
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

    def learn(self, state, action, reward, next_state, done):
        ds = np.asarray(state['obs'], dtype=int) # discretized state as ints
        dns = np.asarray(next_state['obs'], dtype=int) # next state as ints
        old_value = self.q_table[ds][action]
        next_max = np.max(self.q_table[dns])
        new_value = (1 - self.learning_rate) * old_value + self.learning_rate * (reward + self.discount_factor * next_max * (not done))
        self.q_table[ds][action] = new_value

    def eval_step(self, state):
        action_values = self.q_table[state['obs']]
        action_values = remove_illegal(action_values, state['legal_actions'])
        best_action = np.argmax(action_values)
        return best_action, action_values
    
    