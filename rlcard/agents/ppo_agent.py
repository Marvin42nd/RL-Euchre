'''
Proximal Policy Optimization (PPO)
Uses policy gradient update methods to determine the best policy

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
                 name,
                 gamma=0.99,
                 alpha=0.00005,
                 device=None,
                 train_every=20,
                 updates_per_iteration=5,
                 save_path=None):
        
        self.env = env
        self.name = name
        self.use_raw = False
        self.gamma = gamma
        self.alpha = alpha
        self.action_num = env.action_num
        # self.timesteps_per_batch = 4800
        self.n_updates_per_iteration = updates_per_iteration
        self.train_every = train_every

        self.clip = 0.2

        if device is None:
            self.device = torch.device('cuda:0' if torch.cuda.is_available() else 'cpu')
        else:
            self.device = device

        self.actor = FeedForwardNN(env.state_shape[0], env.action_num)
        self.critic = FeedForwardNN(env.state_shape[0], 1)

        self.actor_optim = Adam(self.actor.parameters(), lr=self.alpha)
        self.critic_optim = Adam(self.critic.parameters(), lr=self.alpha)

        self.cov_var = torch.full(size=(self.action_num,), fill_value=0.5)
        self.cov_mat = torch.diag(self.cov_var)

        self.batch_log_probs = None

        self.reset_batches()

    # clear the memory (post training)
    def reset_batches(self):
        self.batch_acts = []
        if self.batch_log_probs is None:
            self.batch_log_probs = []
        else:
            # retain some actions in case training occurs mid-episode
            self.batch_log_probs = self.batch_log_probs[:self.train_every]
        self.batch_obs = []
        self.batch_rews = [[]]
        self.batch_rtgs = []

    # provide experiences to the memory
    def feed(self, ts):
        (state, action, reward, next_state, done) = tuple(ts)
        self.batch_obs.append(state['obs'])
        self.batch_rews[-1].append(reward)
        self.batch_acts.append(action)
        if len(self.batch_obs) >= self.train_every:
            # train the model if enough experiences have been supplied
            self.train()
        if done:
            # ensure the rewards line up with the actions
            self.batch_rews.append([])
    
    # probabilistic action selection (for training)
    def step(self, state):
        A = self.predict_action(state)
        # select action probabilistically
        action = np.random.choice(np.arange(len(A)), p=A)
        log_prob = np.log(A[action])
        self.batch_log_probs.append(log_prob)
        return action
    
    # greedy action selection (for evaluation)
    def eval_step(self, state): 
        A = self.predict_action(state)
        action = np.argmax(A) # take best action
        return action, A
    
    # state -> action probabilities through actor net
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
        return batch_rtgs

    # PPO algorithm for policy gradient
    def train(self):
        # compile batch tensors
        self.batch_obs = torch.tensor(np.asarray(self.batch_obs), dtype=torch.float)
        self.batch_rtgs = self.compute_rewards_to_go(self.batch_rews) 
        # calculate action advantages
        V, _ = self.evaluate(self.batch_obs, self.batch_acts)
        A_k = self.batch_rtgs - V # ALG STEP 5
        # normalize advantages
        A_k = (A_k - A_k.mean()) / (A_k.std() + 1e-10)
        # update network using n iterations
        for _ in range(self.n_updates_per_iteration): # ALG STEP 6/7
            # calculate values, policies
            V, curr_log_probs = self.evaluate(self.batch_obs, self.batch_acts)
            # ratio + surrogate losses of actor vs episode policies
            ratios = torch.exp(torch.tensor(curr_log_probs - self.batch_log_probs[:self.train_every], dtype=torch.float))
            surr1 = ratios * A_k
            surr2 = torch.clamp(ratios, 1 - self.clip, 1 + self.clip) * A_k
            # calculate loss in actor net
            actor_loss = (-torch.min(surr1, surr2)).mean()
            actor_loss.requires_grad = True
            loss = nn.MSELoss()
            # calculate loss in critic net
            critic_loss = loss(torch.tensor(V), self.batch_rtgs.unsqueeze(1))
            critic_loss.requires_grad = True
            # perform actor gradient update
            self.actor_optim.zero_grad()
            actor_loss.backward(retain_graph=True)
            self.actor_optim.step()
            # perform critic gradient update
            self.critic_optim.zero_grad()
            critic_loss.backward()
            self.critic_optim.step()

        # reset batches for next training set
        self.reset_batches()
        return
    
    # pull state values & state-action values from the networks for training
    def evaluate(self, batch_obs, batch_acts):
        with torch.no_grad():
            V = self.critic(batch_obs).numpy()
            mean = self.actor(batch_obs).numpy()

        log_probs = np.log(mean[np.arange(len(mean)), batch_acts])
        return V, log_probs
    
    # save model once trained
    def save_model(self, path):
        torch.save(self.actor, path+'PPO/'+self.name+'_actor.pt')
        torch.save(self.critic, path+'PPO/'+self.name+'_critic.pt')

    # load in weights from a previously trained model
    def load_model(self, path):
        self.actor = torch.load(path+'PPO/'+self.name+'_actor.pt')
        self.actor.eval()
        self.critic = torch.load(path+'PPO/'+self.name+'_critic.pt')
        self.critic.eval()
    
# feedforward neural network for the actor & critic models in PPO
class FeedForwardNN(nn.Module):
    # Reference:
    # https://medium.com/@eyyu/coding-ppo-from-scratch-with-pytorch-part-2-4-f9d8b8aa938a
    def __init__(self, in_dim, out_dim):
        super(FeedForwardNN, self).__init__()

        self.layer1 = nn.Linear(in_dim, 64)
        self.layer2 = nn.Linear(64, 64)
        self.layer3 = nn.Linear(64, out_dim)

    def forward(self, obs):
        if isinstance(obs, np.ndarray):
            obs = torch.tensor(obs, dtype=torch.float)

        activation1 = F.relu(self.layer1(obs))
        activation2 = F.relu(self.layer2(activation1))
        # use softmax to give positive probabilites for each action
        output = F.softmax(self.layer3(activation2), dim=0)
        return output