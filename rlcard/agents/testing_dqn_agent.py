'''
Try a different dqn network
'''

import numpy as np
import torch
from torch import nn
import torch.nn.functional as F
import torch.optim as optim
from collections import deque
from rlcard.utils.utils import remove_illegal
from rlcard.agents.dqn_agent import Memory

class DQN(nn.Module):
    def __init__(self, state_size, action_size):
        super(DQN, self).__init__()
        self.input = nn.Linear(state_size, 200)
        self.middle = nn.Linear(200, 200)
        self.output = nn.Linear(200, action_size)

    def forward(self, x):
        x = F.relu(self.input(x))
        x = F.relu(self.middle(x))
        return F.softmax(self.output(x), dim=0)
    
class New_DQN_Agent:

    def __init__(self, env, name):
        self.epsilon = 0.3
        self.lr = 0.001
        self.gamma = 0.99
        self.state_space = env.state_shape[0]
        self.action_num = env.action_num
        self.policy = DQN(self.state_space, self.action_num)
        self.target = DQN(self.state_space, self.action_num)
        self.target.load_state_dict(self.policy.state_dict())
        self.loss_fn = nn.MSELoss()
        self.opt = optim.Adam(self.policy.parameters(), lr=self.lr, amsgrad=True)

        self.train_every = 100
        self.update_target_every = 1000
        self.batch_size = 1000
        self.memory = Memory(20000, self.batch_size)
        self.total_t = 0
        self.trainsteps = 0

        self.use_raw = False

    def step(self, state):
        A = self.predict(state['obs'])
        A = remove_illegal(A, state['legal_actions'])
        action = np.random.choice(np.arange(len(A)), p=A)
        return action

    def eval_step(self, state):
        q_values = self.predict(state['obs'])
        probs = remove_illegal(np.exp(q_values), state['legal_actions'])
        best_action = np.argmax(probs)
        return best_action, probs

    def predict(self, state):
        q_values = self.policy(torch.tensor(state, dtype=torch.float)).detach().numpy()
        return q_values
    
    def feed(self, ts):
        (state, action, reward, next_state, done) = tuple(ts)
        self.memory.save(state['obs'], action, reward, next_state['obs'], done)
        self.total_t += 1
        tmp = self.total_t - 20000
        if tmp>=0 and tmp%self.train_every == 0:
            self.train()

    def train(self):
        self.trainsteps += 1
        stateBatch, actionBatch, rewardBatch, nonFinalNextStates, done_batch = self.memory.sample()
        nonFinalMask = torch.tensor(tuple(map(lambda s: s is not None, nonFinalNextStates)), dtype=torch.bool)

        stateBatch = torch.tensor(stateBatch, dtype=torch.float)
        nonFinalNextStates = torch.tensor(nonFinalNextStates, dtype=torch.float)
        actionBatch = torch.tensor(actionBatch)
        rewardBatch = torch.tensor(rewardBatch, dtype=torch.float)

        # compute Q(st, a)
        stateActionVals = self.policy(stateBatch).gather(1, actionBatch)
        # compute V(s_(t+1))
        nextStateVals = torch.zeros(self.batch_size)
        with torch.no_grad():
            nextStateVals[nonFinalMask] = self.target(nonFinalNextStates).max(1)[0]
        # compute expected qvals
        expectedStateActionVals = (nextStateVals * self.gamma) + rewardBatch

        # compute Huber loss
        criterion = nn.SmoothL1Loss()
        loss = criterion(stateActionVals, expectedStateActionVals.unsqueeze(1))
        # optimize model
        self.opt.zero_grad()
        loss.backward()
        # inplace gradient clipping
        torch.nn.utils.clip_grad_value_(self.policy.parameters(), 100)
        self.opt.step()

        # self.update_epsilon()
        if self.trainsteps % self.update_target_every == 0:
            self.update_target()
    
    def update_target(self):
        self.target.load_state_dict(self.policy.state_dict())

    # def update_epsilon(self):
    #     self.epsilon = max(0.05, self.epsilon - 0.0001)

    def save_model(self, path):
        return
    
    def load_model(self, path):
        return