'''
Functions for testing trained Euchre models collaboratively and competetively
'''

import numpy as np
import matplotlib.pyplot as plt
from math import comb
# import pandas
import rlcard
from rlcard.agents import RandomAgent
from rlcard.agents.human_agents.euchre_rule_agent import EuchreRuleAgent
from rlcard.agents.dqn_agent_pytorch import DQNAgent
from rlcard.agents.nfsp_agent_pytorch import NFSPAgent
from rlcard.agents.ppo_agent import PPOAgent
from rlcard.utils import tournament, Logger

# evaluating agent performance
def run_games(env, numGames=20):
    gamesWon = 0; lossPoints = []
    t1score = []; t2score = [] # in game team scores
    for i in range(numGames):
        # run a single game
        t1score.append(0); t2score.append(0)
        while t1score[-1] < 10 and t2score[-1] < 10:
            rewards = tournament(env, 1)
            if rewards[0] > rewards[1]: # team 1 won the hand
                t1score[-1] += rewards[0]
            else: # team 2 won the hand
                t2score[-1] += rewards[1]

        # check who won
        if t1score[-1] > t2score[-1]:
            gamesWon += 1 # log of games team 1 has won
        else:
            lossPoints.append(t1score)

    return t1score, t2score

# # pit agents against each other, plots score results -- not super useful
# def test_competetive(env):
    
#     t1, t2 = run_games(env, 20)

#     # print(f'Team 1 win average: {winAvg}%')
#     # print(f'Average score in lost games: {lossAvg}')
#     plt.plot(np.arange(len(t1)), t1, label='Team 1')
#     plt.plot(np.arange(len(t2)), t2, label='Team 2')
#     plt.legend()
#     plt.show()
#     return

# # prints matrix of bracket results
# def comp_perf_matrix(matrix, agentnames):
#     print('T1\t T2')
#     line = '\t| '
#     for j in agentnames:
#         line += j + '\t| '
#     print(line)
#     for i,a in enumerate(agentnames):
#         line = a + '\t| '
#         for j,v in enumerate(matrix[i]):
#             line += str(round(v,2)) + '\t| '
#         print(line)

# def coll_perf_matrix(matrix, agentnames):
#     print('\t\t| Rand\t| Human |')
#     for i,v in enumerate(matrix):
#         print(agentnames[i] + '  \t| ' + str(round(v[0],2)) + '\t| ' + str(round(v[1])) + '\t|')
#     return

def get_bracket_scores(t1score, t2score):
    winrate = len([m for m,n in zip(t1score,t2score) if m > n]) / len(t1score) * 100
    losspts = [m for m,n in zip(t1score,t2score) if m < n]
    lossptavg = sum(losspts) / max(len(losspts), 1)
    return winrate, lossptavg

# runs a competetive bracket of selected agents (2 of same agent against another)
def competetive_bracket(env, agents:list, agentnames:list):
    # agents.append(EuchreRuleAgent())
    # agents.append(RandomAgent(env.action_num))
    # agentnames.extend(['Human', 'Random'])
    bsize = len(agents)
    t1names = ['T1 '+a for a in agentnames]
    t2names = ['T2 '+a for a in agentnames]

    bracket = {'winrate':np.full((bsize,bsize), -100),
               'ptavg':np.full((bsize,bsize), -10)}

    for i in range(len(agents)): # i = T1
        for j in range(len(agents)): # j = T2
            if i >= j: 
                continue
            a = agents[i]; b = agents[j]
            env.reset()
            env.set_agents([a, b, a, b])
            t1score, t2score = run_games(env)

            winrate = len([m for m,n in zip(t1score, t2score) if m > n])/len(t1score) * 100
            bracket['winrate'][i,j] = round(winrate, 2)

            losspts = [m for m,n in zip(t1score,t2score) if m < n]
            bracket['ptavg'][i,j] = round(sum(losspts) / max(len(losspts), 1), 2)

    # print out performance matrix
    # print('\n|| Competetive Bracket ||')
    # print('\nWINRATES:')
    # comp_perf_matrix(bracket['winrate'], agentnames)
    # print('\nLOST GAME POINT AVERAGES:')
    # comp_perf_matrix(bracket['ptavg'], agentnames)

    # plot performance matrices
    fig, ax = plt.subplots(2,1, figsize=(8,8))
    ax[0].axis('tight'); ax[1].axis('tight')
    ax[0].axis('off'); ax[1].axis('off')

    norm = plt.Normalize(-100,100)
    winfill = np.flip(bracket['winrate'], axis=1)#.astype(str)
    winrate = ax[0].table(cellText=winfill,#+str('%'),
                          cellColours=plt.cm.viridis(norm(winfill)),
                          colLabels=np.flip(t2names),
                          rowLabels=t1names,
                          bbox=[0,0,1,1])
    ax[0].set_title('Win Percentage (/20)')

    norm = plt.Normalize(-10,10)
    lossfill = np.flip(bracket['ptavg'], axis=1)
    losspts = ax[1].table(lossfill, 
                          cellColours=plt.cm.viridis(norm(lossfill)),
                          colLabels=np.flip(t2names),
                          rowLabels=t1names,
                          bbox=[0,0,1,1])
    ax[1].set_title('Average Score in Lost Games')
    fig.tight_layout()
    plt.show()
    return

# two different models collaborating against baselines
def collaborative_bracket(env, agents:list, agentnames:list):
    bsize = comb(len(agents), 2) # nC2, team pair
    bracket = {'winrate':np.zeros((bsize,2)),
               'ptavg':np.zeros((bsize,2))}
    opponents = [RandomAgent(env.action_num), EuchreRuleAgent()]

    combos = []
    id = 0
    for i in range(len(agents[:-1])):
        for j in range(i+1,len(agents)):
            a = agents[i]; b = agents[j]
            combos.append(agentnames[i] + '+' + agentnames[j])
            for k,c in enumerate(opponents):
                env.reset()
                env.set_agents([a, c, b, c])
                t1score, t2score = run_games(env)

                winrate, lossptavg = get_bracket_scores(t1score, t2score)
                bracket['winrate'][id,k] = round(winrate, 2)
                bracket['ptavg'][id,k] = round(lossptavg, 2)
            id += 1
    # print('\n|| Collaborative Bracket ||')
    # print('\nWINRATES:')
    # coll_perf_matrix(bracket['winrate'], combos)
    # print('\nLOST GAME POINT AVERAGES:')
    # coll_perf_matrix(bracket['ptavg'], combos)

    fig, ax = plt.subplots(1,2, figsize=(12,6))

    norm = plt.Normalize(0,100)
    winrate = ax[0].table(cellText=bracket['winrate'],
                          cellColours=plt.cm.viridis(norm(bracket['winrate'])),
                          colLabels=['vs Random', 'vs Human'],
                          rowLabels=combos,
                          bbox=[0,0,1,1])
    ax[0].set_title('Win Percentage (/20)')

    norm = plt.Normalize(0,10)
    losspts = ax[1].table(bracket['ptavg'], 
                          cellColours=plt.cm.viridis(norm(bracket['ptavg'])),
                          colLabels=['vs Random', 'vs Human'],
                          rowLabels=combos,
                          bbox=[0,0,1,1])
    ax[1].set_title('Average Score in Lost Games')
    ax[0].axis('tight'); ax[1].axis('tight')
    ax[0].axis('off'); ax[1].axis('off')
    fig.tight_layout()
    plt.show()
    return
    

if __name__ == '__main__':
    modelpath = 'experiments/random_trained/'
    # create environment
    env = rlcard.make('euchre')

    dqn = DQNAgent('a1', 
                    action_num=env.action_num,
                    state_shape=env.state_shape,
                    mlp_layers=[64,64],
                    device='cpu')
    dqn.load_model(modelpath)

    nfsp = NFSPAgent('a1',
                      action_num=env.action_num,
                      state_shape=env.state_shape,
                      hidden_layers_sizes=[64,64],
                      q_mlp_layers=[64,64])
    # nfsp.load_model(modelpath)

    ppo = PPOAgent(env, 'a1')
    ppo.load_model(modelpath)

    rules = EuchreRuleAgent()
    random = RandomAgent(env.action_num)

    agents = [dqn, nfsp, ppo, rules, random]
    agentnames = ['DQN', 'NFSP', 'PPO', 'Human', 'Random']

    # env.set_agents([dqn, nfsp, ppo])
    # test_competetive(env)
    
    competetive_bracket(env, agents, agentnames)
    collaborative_bracket(env, agents, agentnames)
    pass