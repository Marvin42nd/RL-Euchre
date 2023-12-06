'''
Code for training Euchre agents and saving their models.
Runs for any one of the agents against either random or optimal agents.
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
def train_agent(env, agent1, agent2, agentname, episodes, testEvery, savepath, trainstage):
    trainstats = {'winrate':[], 'lossavg':[]}
    trainep = []
    for i in range(episodes):
        # choose a random dealer for the hand
        dealer = random.randrange(0, 4)
        # play the hand, get experiences and results
        trajectories, payoffs = env.run(is_training=True, dealer=dealer)
        for ts1, ts2 in zip(trajectories[0], trajectories[2]):
            # provide agent with experiences
            agent1.feed(ts1)
            agent1.feed(ts2)
        if trainstage == 2:
            for ts1, ts2 in zip(trajectories[1], trajectories[3]):
                agent2.feed(ts1)
                agent2.feed(ts2)

        if i % testEvery == 0:
            # run validation games to check performance
            winPercent, lossAvg = test_performance(env)
            # log game results
            trainstats['winrate'].append(winPercent)
            trainstats['lossavg'].append(lossAvg)
            trainep.append(i)

    # plot validation results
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
    plt.show()
    plt.close()

    return trainstats['winrate'], trainstats['lossavg']

# runs a set of validation HANDS and averages the agent performance -- not used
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

# runs a set of validation games & averages agent performance
def test_performance(env, numGames=20):
    gamesWon = 0; lossPoints = []
    for i in range(numGames):
        # run a single game
        t1score = 0; t2score = 0 # in game team scores
        # initialize random dealer
        dealer = random.randrange(0, 4)
        # continue playing hands until a team gets to 10 points
        while t1score < 10 and t2score < 10:
            # run a hand using greedy selection for agents
            rewards = tournament(env, 1, dealer)
            # give deal to next player
            dealer = (dealer+1) % 4
            if rewards[0] > rewards[1]: # team 1 won the hand
                t1score += rewards[0]
            else: # team 2 won the hand
                t2score += rewards[1]

        # check who won the game
        if t1score > t2score:
            gamesWon += 1 # log of games team 1 has won
        else:
            lossPoints.append(t1score) # points earned in lost game

    # get average points for lost games
    lossPointsAvg = sum(lossPoints) / max(len(lossPoints), 1)

    return gamesWon/numGames*100, lossPointsAvg

if __name__ == '__main__':
    # picking agent: either change agent_choice or pass from command line using None
    agent_choice = None
    # agent_choice = 'PPO'
    if agent_choice is None:
        agent_choice = sys.argv[1]
    print('Using Agent:', agent_choice)

    # trainstage: 0 = train on random, 1 = train on optimal, 2 = versus training
    trainstage2 = None
    # trainstage2 = 0
    if trainstage2 is None:
        # trainstage2 = bool(int(sys.argv[2]))
        trainstage2 = int(sys.argv[2])
    print(f"Training Stage: {'Optimal' if trainstage2==1 else ('Random' if trainstage2==0 else 'Versus')}")
    
    # other hyperparameters for training
    episodes = 500000
    check_every = 10000 # steps btw validation checks
    path = 'experiments/' # home directory to save logs, plots & models

    if trainstage2==1: # optimal training
        loadpath = path+'random_trained/'
        savepath = path+'fully_trained/'
    elif trainstage2 == 2: # versus training
        loadpath = None
        savepath = path+'vs_trained'
    else: # random training
        loadpath = None
        savepath = path+'random_trained/'

    # build environment
    env = rlcard.make('euchre')

    # build agents (& opponents) based on choice
    if agent_choice == 'DQN':
        agent1 = DQNAgent('a1', 
                          action_num=env.action_num, 
                          state_shape=env.state_shape, 
                          mlp_layers=[64,64,64],
                          batch_size=500,
                          train_every=20,
                          update_target_estimator_every=100)
        agent2 = DQNAgent('a2', 
                          action_num=env.action_num, 
                          state_shape=env.state_shape, 
                          mlp_layers=[64,64,64],
                          batch_size=500,
                          train_every=20,
                          update_target_estimator_every=100)
        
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
        agent2 = NFSPAgent('a2',
                          action_num=env.action_num,
                          state_shape=env.state_shape,
                          hidden_layers_sizes=[64,64],
                          q_mlp_layers=[64,64],
                          train_every=20,
                          batch_size=500,
                          q_train_every=30,
                          q_batch_size=500)
        
    elif agent_choice == 'PPO':
        agent1 = PPOAgent(env, 'a1',
                          train_every=20,
                          updates_per_iteration=10)
        agent2 = PPOAgent(env, 'a2',
                          train_every=20,
                          updates_per_iteration=10)

    # build teams in environment
    if trainstage2==0: # random training
        env.set_agents([agent1, RandomAgent(env.action_num),
                        agent1, RandomAgent(env.action_num)])
    elif trainstage2==2: # vs training
        env.set_agents([agent1, agent2,
                        agent1, agent2])
    else: # optimal training
        agent1.load_model(loadpath)
        env.set_agents([agent1, OptimalAgent(),
                        agent1, OptimalAgent()])
        
    # run training
    winrate, lossavg = train_agent(env, agent1, agent2, agent_choice, episodes, check_every, savepath, trainstage2)
    
    # save trained models to correct folder
    agent1.save_model(savepath)
    if trainstage2 == 2:
        agent2.save_model(savepath)

    # save train stats to csv
    savestats = np.asarray([winrate, lossavg])
    np.savetxt(savepath+agent_choice+'/training_stats.csv', savestats, delimiter=',')
    pass