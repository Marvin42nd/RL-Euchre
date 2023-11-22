'''
Proximal Policy Optimization (PPO)
Reference:
https://github.com/ericyangyu/PPO-for-Beginners/blob/master/ppo.py 
'''

import numpy as np
import torch
from torch import nn
import torch.nn.functional as F
from torch.optim import Adam
from torch.distributions import MultivariateNormal

from collections import namedtuple
from copy import deepcopy

from rlcard.utils.utils import remove_illegal

Transition = namedtuple('Transition', ['state', 'action', 'log_prob', 'reward2go', 'length'])

class PPOAgent(object):

    def __init__(self,
                 env,
                 gamma=0.99,
                 alpha=0.00005,
                 device=None,
                 save_path=None):
        
        self.env = env
        self.use_raw = False
        self.gamma = gamma
        self.alpha = alpha
        self.action_num = env.action_num
        self.timesteps_per_batch = 4800
        self.n_updates_per_iteration = 5
        self.train_every = 100

        if device is None:
            self.device = torch.device('cuda:0' if torch.cuda.is_available() else 'cpu')
        else:
            self.device = device

        self.actor = FeedForwardNN(env.state_shape[0], env.action_num)
        self.critic = FeedForwardNN(env.state_shape[0], env.action_num)

        self.actor_optim = Adam(self.actor.parameters(), lr=self.alpha)
        self.critic_optim = Adam(self.critic.parameters(), lr=self.alpha)

        self.reset_batches()

    def reset_batches(self):
        self.batch_acts = []
        self.batch_log_probs = []
        self.batch_obs = []
        self.batch_rews = []
        self.batch_rtgs = []

    def feed(self, ts):
        (state, action, reward, next_state, done) = tuple(ts)
        self.batch_obs.append(state)
        self.batch_rews.append(reward)
        if len(self.batch_obs) >= self.train_every:
            self.train()
    
    def step(self, state):
        A = self.predict_action(state)
        # A = remove_illegal(A, state['legal_actions'])
        # select action probabilistically
        action = np.random.choice(np.arange(len(A)), p=A)
        log_probs = np.log(A[action])
        self.batch_acts.append(action)
        self.batch_log_probs.append(log_probs)
        return action
    
    def eval_step(self, state): 
        A = self.predict_action(state)
        # A = remove_illegal(A, state['legal_actions'])
        action = np.argmax(A) # take best action
        log_probs = np.log(A[action])
        self.batch_acts.append(action)
        self.batch_log_probs.append(log_probs)
        return action, A
    
    def predict_action(self, state):
        with torch.no_grad():
            A = self.actor(state['obs']).numpy()
        A = remove_illegal(A, state['legal_actions'])
        return A
    
    def compute_rewards_to_go(self, rewards):
        batch_rtgs = []
        for ep_rews in reversed(rewards):
            discounted_reward = 0
            for rew in reversed(ep_rews):
                discounted_reward = rew + discounted_reward * self.gamma
                batch_rtgs.insert(0, discounted_reward)
        batch_rtgs = torch.tensor(batch_rtgs, dtype=torch.float)
        return

    # PPO algorithm
    def train(self):
        batch_obs, batch_acts, batch_log_probs, batch_rtgs = self.get_batch()
        # calculate advantage
        V, _ = self.evaluate(batch_obs, batch_acts)
        A_k = batch_rtgs - V.detach() # ALG STEP 5
        # normalize advantages
        A_k = (A_k - A_k.mean()) / (A_k.std() + 1e-10)
        # update network
        for _ in range(self.n_updates_per_iteration): # ALG STEP 6/7
            V, curr_log_probs = self.evaluate(batch_obs, batch_acts)
            ratios = torch.exp(curr_log_probs - batch_log_probs)
            surr1 = ratios * A_k
            surr2 = torch.clamp(ratios, 1 - self.clip, 1 + self.clip) * A_k
            actor_loss = (-torch.min(surr1, surr2)).mean()
            critic_loss = nn.MSELoss()(V, batch_rtgs)

            self.actor_optim.zero_grad()
            actor_loss.backward(retain_graph=True)
            self.actor_optim.step()

            self.critic_optim.zero_grad()
            critic_loss.backward()
            self.critic_optim.step()

        # reset batches
        self.reset_batches()
        return
    
    def evaluate(self, batch_obs, batch_acts):
        V = self.critic(batch_obs).squeeze()
        mean = self.actor(batch_obs)
        dist = MultivariateNormal(mean, self.cov_mat)
        log_probs = dist.log_prob(batch_acts)
        return V, log_probs
    
    def save_model(self, path):
        torch.save(self.actor, path+'ppo_actor.pt')
        torch.save(self.critic, path+'ppo_critic.pt')

    def load_model(self, path):
        self.actor = torch.load(path+'ppo_actor.pt')
        self.actor.eval()
        self.critic = torch.load(path+'ppo_critic.pt')
        self.critic.eval()
    
class FeedForwardNN(nn.Module):
    # https://medium.com/@eyyu/coding-ppo-from-scratch-with-pytorch-part-2-4-f9d8b8aa938a
    def __init__(self, in_dim, out_dim):
        super(FeedForwardNN, self).__init__()

        self.layer1 = nn.Linear(in_dim, 64)
        self.layer2 = nn.Linear(64, 64)
        # self.layer3 = nn.Softmax(out_dim)
        self.layer3 = nn.Linear(64, out_dim)

    def forward(self, obs):
        if isinstance(obs, np.ndarray):
            obs = torch.tensor(obs, dtype=torch.float)

        activation1 = F.relu(self.layer1(obs))
        activation2 = F.relu(self.layer2(activation1))
        # output = self.layer3(activation2)
        output = F.softmax(self.layer3(activation2), dim=0)
        return output