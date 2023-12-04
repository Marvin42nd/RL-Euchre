'''
Functions for generating evaluations for Euchre models collaboratively and competetively
Uses all 3 trained models
'''

import numpy as np
import matplotlib.pyplot as plt
from matplotlib.font_manager import FontProperties
from math import comb
import random
import rlcard
from rlcard.agents import RandomAgent
# rule-based baseline agents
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

# run set of full games to find average agent performance
def run_games(env, numGames=20):
    gamesWon = 0; lossPoints = []
    t1score = []; t2score = [] # in game team scores
    for i in range(numGames):
        # run a single game
        t1score.append(0); t2score.append(0)
        # initialize random dealer
        dealer = random.randrange(0, 4)
        # run hands until any team gets to 10 pts
        while t1score[-1] < 10 and t2score[-1] < 10:
            # run hand using greedy action selection
            rewards = tournament(env, 1, dealer)
            # give deal to next player
            dealer = (dealer+1) % 4
            if rewards[0] > rewards[1]: # team 1 won the hand
                t1score[-1] += rewards[0]
            else: # team 2 won the hand
                t2score[-1] += rewards[1]

        # check who won
        if t1score[-1] > t2score[-1]:
            gamesWon += 1 # log of games team 1 has won
        else:
            lossPoints.append(t1score) # points received in lost game

    return t1score, t2score

# calculate winrate & avg pts gained in lost games based on set scores
def get_bracket_scores(t1score, t2score):
    # winrate across games
    winrate = len([m for m,n in zip(t1score,t2score) if m > n]) / len(t1score) * 100
    # pt avg in lost games
    losspts = [m for m,n in zip(t1score,t2score) if m < n]
    lossptavg = sum(losspts) / max(len(losspts), 1)
    return winrate, lossptavg

# runs a competetive bracket of selected agents (2 of same agent against another)
def competetive_bracket(env, agents:list, agentnames:list):
    bsize = len(agents)
    # agent names for plot labels
    t1names = [a for a in agentnames]
    t2names = ['vs '+a for a in agentnames]

    # holds logs of agent vs agent results
    bracket = {'winrate':np.full((bsize,bsize), -100),
               'ptavg':np.full((bsize,bsize), -10)}

    for i in range(len(agents)): # i = T1
        for j in range(len(agents)): # j = T2
            if i >= j: 
                # only do the first diagonal of the matrix
                continue
            # team of agent 1 vs team of agent 2
            a = agents[i]; b = agents[j]
            env.reset()
            env.set_agents([a, b, a, b])
            # run the evaluation games
            t1score, t2score = run_games(env)
            # compile results, save to bracket
            winrate = len([m for m,n in zip(t1score, t2score) if m > n])/len(t1score) * 100
            bracket['winrate'][i,j] = round(winrate, 2)

            losspts = [m for m,n in zip(t1score,t2score) if m < n]
            bracket['ptavg'][i,j] = round(sum(losspts) / max(len(losspts), 1), 2)

    # plot winrate matrix
    norm = plt.Normalize(-100,100) # colour range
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
        if row > 0 and col >= 0: # bold cells
            cell.set_text_props(fontproperties=FontProperties(weight='bold', size='xx-large'))
    plt.title('Win Percentage (/20)')
    plt.axis('off')
    fig.tight_layout()
    plt.show()
    plt.close()

    # plot loss average points matrix
    norm = plt.Normalize(-10,10) # colour range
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
        if row > 0 and col >= 0: # bold cells
            cell.set_text_props(fontproperties=FontProperties(weight='bold', size='xx-large'))
    plt.title('Average Score in Lost Games')
    plt.axis('off')
    fig.tight_layout()
    plt.show()
    plt.close()
    return

# two different agents played against the baselines
def collaborative_bracket(env, agents:list, agentnames:list):
    opponents = agents[3:]
    # baseline opponent labels for plotting
    opplabs = ['vs '+a for a in agentnames[3:]]

    bsize = comb(len(agents[:3]), 2)# + len(agents[3:])*3 # nC2, team pair
    # log of evaluation results
    bracket = {'winrate':np.zeros((bsize,len(opponents))),
               'ptavg':np.zeros((bsize,len(opponents)))}

    combos = [] # names for agent pairings
    id = 0 # counts pair number
    for i in range(len(agents[:-1])):
        if i > 2:
            # agent 1 must be RL
            break
        for j in range(i+1,len(agents)):
            if j > 2:
                # agent 2 must be RL
                continue
            a = agents[i]; b = agents[j]
            combos.append(agentnames[i] + '+' + agentnames[j])
            # play against each opponent
            for k,c in enumerate(opponents):
                env.reset()
                env.set_agents([a, c, b, c])
                # run evaluation games
                t1score, t2score = run_games(env)
                # calculate metrics based on game scores, save to log
                winrate, lossptavg = get_bracket_scores(t1score, t2score)
                bracket['winrate'][id,k] = round(winrate, 2)
                bracket['ptavg'][id,k] = round(lossptavg, 2)
            id += 1

    # plot winrate table
    norm = plt.Normalize(0,100) # colour range
    fig = plt.figure(figsize=(12,6))
    winrate = plt.table(cellText=bracket['winrate'],
                          cellColours=plt.cm.winter(norm(bracket['winrate'])),
                          colLabels=opplabs,
                          rowLabels=combos,
                          bbox=[0,0,1,1])
    winrate.auto_set_font_size(False)
    winrate.set_fontsize(12)
    for (row, col), cell in winrate.get_celld().items():
        if row > 0 and col >= 0: # bold cell text
            cell.set_text_props(fontproperties=FontProperties(weight='bold', size='xx-large'))
    plt.title('Win Percentage (/20)')
    plt.axis('off')
    fig.tight_layout()
    plt.show()
    plt.close()

    # plot loss point average table
    norm = plt.Normalize(0,10) # colour range
    fig = plt.figure(figsize=(12,6))
    losspts = plt.table(bracket['ptavg'], 
                          cellColours=plt.cm.winter(norm(bracket['ptavg'])),
                          colLabels=opplabs,
                          rowLabels=combos,
                          bbox=[0,0,1,1])
    losspts.auto_set_font_size(False)
    losspts.set_fontsize(12)
    for (row, col), cell in losspts.get_celld().items():
        if row > 0 and col >= 0: # bold cell text
            cell.set_text_props(fontproperties=FontProperties(weight='bold', size='xx-large'))
    plt.title('Average Score in Lost Games')
    plt.axis('off')
    fig.tight_layout()
    plt.show()
    plt.close()
    return
    

if __name__ == '__main__':
    modelpath = 'experiments/fully_trained/'
    # create environment
    env = rlcard.make('euchre')

    # create & load each model from savepoint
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

    # initialize baseline agents
    rules = OptimalAgent()
    rand = RandomAgent(env.action_num)
    leadworst = LeadWorstAgent()
    aggro = AlwaysPickupAgent()
    passive = NeverCallAgent()
    saver = TrumpSaverAgent()

    # declare agents + labels for plotting
    agents = [dqn, nfsp, ppo, rules, aggro, passive, saver, leadworst, rand]
    agentnames = ['DQN', 'NFSP', 'PPO', 'Optimal', 'Aggressive', 'Passive', 'HoldTrump', 'LeadWorst', 'Random']
    
    # run each evaluation
    # competetive_bracket(env, agents, agentnames)
    collaborative_bracket(env, agents, agentnames)
    