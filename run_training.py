'''
Code for training Euchre agents and saving their models
'''

import numpy as np
import matplotlib.pyplot as plt
import pandas
import sys
import random
import rlcard
from rlcard.agents.dqn_agent_pytorch import DQNAgent
from rlcard.agents.nfsp_agent_pytorch import NFSPAgent
from rlcard.agents.ppo_agent import PPOAgent
from rlcard.agents.tabular_q_agent import TabularQLearningAgent
from rlcard.agents import RandomAgent
from rlcard.agents.human_agents.euchre_rule_agent import OptimalAgent
from rlcard.utils import tournament

# main training loop for the agents
def train_agent(env, agent, agentname, episodes, testEvery, savepath):
    trainstats = {'winrate':[], 'lossavg':[]}
    trainep = []
    for i in range(episodes):
        dealer = random.randrange(0, 4)
        trajectories, payoffs = env.run(is_training=True, dealer=dealer)
        for ts1, ts2 in zip(trajectories[0], trajectories[2]):
            agent.feed(ts1)
            agent.feed(ts2)

        if i % testEvery == 0:
            # print(f'Testing: Episode {i}')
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
    ax[0].set_yticks(np.arange(0,110,10))
    ax[0].grid(visible=True)
    ax[1].plot(trainep, trainstats['lossavg'])
    ax[1].set_title('Loss Pts Average')
    ax[1].set_xlabel('Episode')
    ax[1].set_ylabel('Avg Points in Lost Games')
    ax[1].set_yticks(np.arange(0,11,1))
    ax[1].grid(visible=True)
    fig.suptitle(f'{agentname} Training')
    fig.tight_layout()
    plt.savefig(savepath+agentname+'/trainstats.png')
    # plt.show()
    plt.close()

    # agent.save_model(savepath)
    return trainstats['winrate'], trainstats['lossavg']

def test_performance_hands(env, numHands=20):
    gamesWon = 0; lossPoints = []
    for i in range(numHands):
            rewards = tournament(env, 1)
            if rewards[0] > rewards[1]: # team 1 won the hand
                gamesWon += 1
            else: # team 2 won the hand
                lossPoints.append(rewards[0])

    # get average points for lost games
    lossPointsAvg = sum(lossPoints) / max(len(lossPoints), 1)

    return gamesWon/numHands*100, lossPointsAvg

# evaluating agent performance
def test_performance(env, numGames=20):
    gamesWon = 0; lossPoints = []
    for i in range(numGames):
        # run a single game
        t1score = 0; t2score = 0 # in game team scores
        dealer = random.randrange(0, 4)
        while t1score < 10 and t2score < 10:
            rewards = tournament(env, 1, dealer)
            dealer = (dealer+1) % 4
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
    # picking agent: either change agent_choice or pass from command line
    agent_choice = 'PPO'
    if agent_choice is None:
        agent_choice = sys.argv[1]
    print('Using Agent:', agent_choice)

    # trainstage: 0 = train on random, 1 = train on human
    trainstage2 = 0
    if trainstage2 is None:
        trainstage2 = bool(int(sys.argv[2]))
    print(f"Training Stage: {'Human' if trainstage2 else 'Random'}")
    
    # other hyperparameters for 
    episodes = 1000000
    check_every = 10000
    path = 'experiments/'

    if trainstage2: # human training
        loadpath = path+'random_trained/'
        savepath = path+'fully_trained/'
    else: # random training
        loadpath = None
        savepath = path+'random_trained/'

    # build environment
    env = rlcard.make('euchre')

    if agent_choice == 'DQN':
        agent1 = DQNAgent('a1', 
                          action_num=env.action_num, 
                          state_shape=env.state_shape, 
                          mlp_layers=[64,64],
                          batch_size=500,
                          train_every=20,
                          update_target_estimator_every=100)
        # agent2 = DQNAgent('a2', 
        #                   action_num=env.action_num, 
        #                   state_shape=env.state_shape, 
        #                   mlp_layers=[64,64])
    elif agent_choice == 'NFSP':
        agent1 = NFSPAgent('a1',
                          action_num=env.action_num,
                          state_shape=env.state_shape,
                          hidden_layers_sizes=[64,64],
                          q_mlp_layers=[64,64],
                          train_every=20,
                          batch_size=500,
                          q_train_every=30,
                          q_batch_size=500)
        # agent2 = NFSPAgent('a2',
        #                   action_num=env.action_num,
        #                   state_shape=env.state_shape,
        #                   hidden_layers_sizes=[64,64],
        #                   q_mlp_layers=[64,64])
    elif agent_choice == 'PPO':
        agent1 = PPOAgent(env, 
                          'a1',
                          train_every=20,
                          updates_per_iteration=10)
        # agent2 = PPOAgent(env, 'a2')

    # set agents, train
    if not trainstage2:
        env.set_agents([agent1, OptimalAgent(),
                        agent1, OptimalAgent()])
        # env.set_agents([agent1, RandomAgent(env.action_num),
        #                 agent1, RandomAgent(env.action_num)])
    else:
        # agent1.load_model(loadpath)
        # agent2.load_model(loadpath)
        env.set_agents([agent1, OptimalAgent(),
                        agent1, OptimalAgent()])
        
    winrate, lossavg = train_agent(env, agent1, agent_choice, episodes, check_every, savepath)
    
    # save trained models to correct folder
    agent1.save_model(savepath)
    # agent2.save_model(savepath)

    # save train stats to csv
    savestats = np.asarray([winrate, lossavg])
    np.savetxt(savepath+agent_choice+'/training_stats.csv', savestats, delimiter=',')
    pass