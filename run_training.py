'''
Code for training Euchre agents and saving their models
'''

import numpy as np
import rlcard
from rlcard.agents.dqn_agent_pytorch import DQNAgent
from rlcard.agents.nfsp_agent_pytorch import NFSPAgent
from rlcard.agents.ppo_agent import PPOAgent
from rlcard.agents import RandomAgent
from rlcard.utils import tournament

# main training loop for the agents
def train_agent(env, agent, episodes, testEvery):
    for i in range(episodes):
        trajectories, payoffs = env.run(is_training=True)
        for ts in trajectories[0]:
            agent.feed(ts)

        if episodes % testEvery == 0:
            winPercent, lossAvg = test_performance(env)
            # log results
    return

# evaluating agent performance
def test_performance(env, numGames=20):
    gamesWon = 0; lossPoints = []
    for i in range(numGames):
        # run a single game
        t1score = 0; t2score = 0 # in game team scores
        while t1score < 10 and t2score < 10:
            rewards = tournament(env, 1)
            if rewards[0] > rewards[1]: # team 1 won the hand
                t1score += rewards[0]
            else: # team 2 won the hand
                t2score += rewards[1]

        # check who won
        if t1score > t2score:
            gamesWon += 1 # log of games team 1 has won
        else:
            lossPoints.append(t1score)

    # get average points for lost games
    lossPointsAvg = sum(lossPoints) / len(lossPoints)

    return gamesWon/numGames*100, lossPointsAvg

if __name__ == '__main__':
    modelpath = 'experiments/'
    env = rlcard.make('euchre')

    agent_choice = 'dqn'
    episodes = 50000
    check_every = 1000

    if agent_choice == 'dqn':
        agent = DQNAgent('a1',
                         action_num=env.action_num,
                         state_shape=env.state_shape,
                         mlp_layers=[64,64],
                         device='cpu')
    elif agent_choice == 'nfsp':
        agent = NFSPAgent('a1',
                          action_num=env.action_num,
                          state_shape=env.state_shape,
                          hidden_layers_sizes=[64,64],
                          q_mlp_layers=[64,64])
    elif agent_choice == 'ppo':
        agent = PPOAgent(env)
    # agent.load_model(modelpath)

    env.set_agents([agent,
                    RandomAgent,
                    agent,
                    RandomAgent])
    
    train_agent(env, agent, episodes, check_every)

    pass