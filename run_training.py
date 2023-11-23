'''
Code for training Euchre agents and saving their models
'''

import numpy as np
import matplotlib.pyplot as plt
import rlcard
from rlcard.agents.dqn_agent_pytorch import DQNAgent
from rlcard.agents.nfsp_agent_pytorch import NFSPAgent
from rlcard.agents.ppo_agent import PPOAgent
from rlcard.agents import RandomAgent
from rlcard.agents.human_agents.euchre_rule_agent import EuchreRuleAgent
from rlcard.utils import tournament

# main training loop for the agents
def train_agent(env, agent, agentname, episodes, testEvery, savepath):
    trainstats = {'winrate':[], 'lossavg':[]}
    trainep = []
    for i in range(episodes):
        trajectories, payoffs = env.run(is_training=True)
        for ts in trajectories[0]:
            agent.feed(ts)

        if i % testEvery == 0:
            winPercent, lossAvg = test_performance(env)
            # log results
            trainstats['winrate'].append(winPercent)
            trainstats['lossavg'].append(lossAvg)
            trainep.append(i)

    # plot results
    fig, ax = plt.subplots(2,1, figsize=(10,10))
    ax[0].plot(trainep, trainstats['winrate'])
    ax[0].set_title('Winrates')
    ax[0].set_xlabel('Episode')
    ax[0].set_ylabel('Winrate (%)')
    ax[0].set_yticks(np.arange(0,100,10))
    ax[0].grid(visible=True)
    ax[1].plot(trainep, trainstats['lossavg'])
    ax[1].set_title('Loss Pts Average')
    ax[1].set_xlabel('Episode')
    ax[1].set_ylabel('Avg Points in Lost Games')
    ax[1].set_yticks(np.arange(0,10,1))
    ax[1].grid(visible=True)
    fig.suptitle(f'{agentname} Training')
    fig.tight_layout()
    plt.savefig(savepath+agentname+'_trainstats.png')
    # plt.show()
    plt.close()

    # agent.save_model(savepath)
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
    lossPointsAvg = sum(lossPoints) / max(len(lossPoints), 1)

    return gamesWon/numGames*100, lossPointsAvg

if __name__ == '__main__':
    # hyperparameters
    agent_choice = 'NFSP'
    trainstage = 1
    episodes = 50000
    check_every = 1000

    modelpath = 'experiments/'
    env = rlcard.make('euchre')

    if agent_choice == 'DQN':
        agent = DQNAgent('a1',
                         action_num=env.action_num,
                         state_shape=env.state_shape,
                         mlp_layers=[64,64],
                         device='cpu')
    elif agent_choice == 'NFSP':
        agent = NFSPAgent('a1',
                          action_num=env.action_num,
                          state_shape=env.state_shape,
                          hidden_layers_sizes=[64,64],
                          q_mlp_layers=[64,64])
    elif agent_choice == 'PPO':
        agent = PPOAgent(env)

    # set agents, train
    if trainstage == 1:
        env.set_agents([agent, RandomAgent(env.action_num),
                        agent, RandomAgent(env.action_num)])
        train_agent(env, agent, agent_choice, episodes, check_every, modelpath+'random_trained/')
   
    elif trainstage == 2:
        agent.load_model(modelpath+'random_trained/')
        env.set_agents([agent, EuchreRuleAgent(),
                        agent, EuchreRuleAgent()])
        train_agent(env, agent, agent_choice, episodes, check_every, modelpath+'fully_trained/')
    
    # save trained models to correct folder
    if trainstage == 1:
        agent.save_model(modelpath+'random_trained/')
    elif trainstage == 2:
        agent.save_model(modelpath+'fully_trained/')
    pass