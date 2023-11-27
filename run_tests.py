'''
Functions for testing trained Euchre models collaboratively and competetively
'''

import numpy as np
import matplotlib.pyplot as plt
from matplotlib.font_manager import FontProperties
from math import comb
# import pandas
import rlcard
from rlcard.agents import RandomAgent
from rlcard.agents.human_agents.euchre_rule_agent import (
    OptimalAgent,
    TrumpSaverAgent,
    AlwaysPickupAgent,
    NeverCallAgent,
    LeadWorstAgent
)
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
    t1names = [a for a in agentnames]
    t2names = ['vs '+a for a in agentnames]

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

    # plot performance matrices
    # fig, ax = plt.subplots(2,1)
    # ax[0].axis('tight'); ax[1].axis('tight')
    # ax[0].axis('off'); ax[1].axis('off')

    norm = plt.Normalize(-100,100)
    fig = plt.figure(figsize=(10,10))
    winfill = np.flip(bracket['winrate'], axis=1)#.astype(str)
    winrate = plt.table(cellText=winfill,#+str('%'),
                          cellColours=plt.cm.viridis(norm(winfill)),
                          colLabels=np.flip(t2names),
                          rowLabels=t1names,
                          bbox=[0,0,1,1])
    winrate.auto_set_font_size(False)
    winrate.set_fontsize(12)
    for (row, col), cell in winrate.get_celld().items():
        if row > 0 and col >= 0:
            cell.set_text_props(fontproperties=FontProperties(weight='bold', size='xx-large'))
    plt.title('Win Percentage (/20)')
    plt.axis('off')
    fig.tight_layout()
    plt.show()
    plt.close()

    norm = plt.Normalize(-10,10)
    lossfill = np.flip(bracket['ptavg'], axis=1)
    fig = plt.figure(figsize=(10,10))
    losspts = plt.table(lossfill, 
                          cellColours=plt.cm.viridis(norm(lossfill)),
                          colLabels=np.flip(t2names),
                          rowLabels=t1names,
                          bbox=[0,0,1,1])
    losspts.auto_set_font_size(False)
    losspts.set_fontsize(12)
    for (row, col), cell in losspts.get_celld().items():
        if row > 0 and col >= 0:
            cell.set_text_props(fontproperties=FontProperties(weight='bold', size='xx-large'))
    plt.title('Average Score in Lost Games')
    plt.axis('off')
    fig.tight_layout()
    plt.show()
    plt.close()
    return


# two different models collaborating against baselines
def collaborative_bracket(env, agents:list, agentnames:list):
    opponents = agents[3:]
    opplabs = ['vs '+a for a in agentnames[3:]]

    bsize = comb(len(agents[:3]), 2)# + len(agents[3:])*3 # nC2, team pair

    bracket = {'winrate':np.zeros((bsize,len(opponents))),
               'ptavg':np.zeros((bsize,len(opponents)))}

    combos = []
    id = 0
    for i in range(len(agents[:-1])):
        if i > 2:
            break
        for j in range(i+1,len(agents)):
            if j > 2:
                continue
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

    # fig, ax = plt.subplots(1,2, figsize=(12,6))

    norm = plt.Normalize(0,100)
    fig = plt.figure(figsize=(10,10))
    winrate = plt.table(cellText=bracket['winrate'],
                          cellColours=plt.cm.winter(norm(bracket['winrate'])),
                          colLabels=opplabs,
                          rowLabels=combos,
                          bbox=[0,0,1,1])
    winrate.auto_set_font_size(False)
    winrate.set_fontsize(12)
    for (row, col), cell in winrate.get_celld().items():
        if row > 0 and col >= 0:
            cell.set_text_props(fontproperties=FontProperties(weight='bold', size='xx-large'))
    plt.title('Win Percentage (/20)')
    plt.axis('off')
    fig.tight_layout()
    plt.show()
    plt.close()

    norm = plt.Normalize(0,10)
    fig = plt.figure(figsize=(10,10))
    losspts = plt.table(bracket['ptavg'], 
                          cellColours=plt.cm.winter(norm(bracket['ptavg'])),
                          colLabels=opplabs,
                          rowLabels=combos,
                          bbox=[0,0,1,1])
    losspts.auto_set_font_size(False)
    losspts.set_fontsize(12)
    for (row, col), cell in losspts.get_celld().items():
        if row > 0 and col >= 0:
            cell.set_text_props(fontproperties=FontProperties(weight='bold', size='xx-large'))
    plt.title('Average Score in Lost Games')
    plt.axis('off')
    # ax[0].axis('tight'); ax[1].axis('tight')
    # ax[0].axis('off'); ax[1].axis('off')
    fig.tight_layout()
    plt.show()
    plt.close()
    return
    

if __name__ == '__main__':
    modelpath = 'experiments/fully_trained/'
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
    nfsp.load_model(modelpath)

    ppo = PPOAgent(env, 'a1')
    ppo.load_model(modelpath)

    rules = OptimalAgent()
    random = RandomAgent(env.action_num)
    leadworst = LeadWorstAgent()
    aggro = AlwaysPickupAgent()
    passive = NeverCallAgent()
    saver = TrumpSaverAgent()

    agents = [dqn, nfsp, ppo, rules, aggro, passive, saver, leadworst, random]
    agentnames = ['DQN', 'NFSP', 'PPO', 'Optimal', 'Aggressive', 'Passive', 'HoldTrump', 'LeadWorst', 'Random']

    # env.set_agents([dqn, nfsp, ppo])
    # test_competetive(env)
    
    competetive_bracket(env, agents, agentnames)
    collaborative_bracket(env, agents, agentnames)
    pass