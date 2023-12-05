'''
Creates a CSV to display the agent states & actions for a hand of play against
the optimal baseline.
Useful for checking whether the states are accurate, what kind of strategy the
agent is using, etc.
'''

import rlcard
import numpy as np
import random

from rlcard.agents.human_agents.euchre_rule_agent import OptimalAgent
from rlcard.agents.dqn_agent_pytorch import DQNAgent
from rlcard.agents.nfsp_agent_pytorch import NFSPAgent
from rlcard.agents.ppo_agent import PPOAgent
from rlcard.utils.euchre_utils import ACTION_LIST

if __name__ == '__main__':
    # path to load model from, save results to
    path = 'experiments/vs_trained/'
    # create environment
    env = rlcard.make('euchre')
    # initialize and load agents
    dqn = DQNAgent('a1', 
                    action_num=env.action_num,
                    state_shape=env.state_shape,
                    mlp_layers=[64,64,64],
                    device='cpu')
    dqn.load_model(path)

    ppo = PPOAgent(env, 'a1')
    ppo.load_model(path)

    nfsp = NFSPAgent('a1',
                     action_num=env.action_num,
                     state_shape=env.state_shape,
                     q_mlp_layers=[64,64],
                     hidden_layers_sizes=[64,64])
    nfsp.load_model(path)

    # initialize baseline opponents
    opp = OptimalAgent()

    # --- change what agent is used here ---
    env.set_agents([dqn, opp, dqn, opp])
    # env.set_agents([ppo, opp, ppo, opp])
    # env.set_agents([nfsp, opp, nfsp, opp])

    space = 1+6+1+1+4+1+1 # hand, trump, flipped, centre, lead suit, action
    gamerun = np.empty((20, space), dtype=object) # logs
    dex = 0
    # run the hand
    trajectories, payoffs = env.run(is_training=False, dealer=random.randrange(0, 4))
    for ts1 in trajectories[0]: # save experiences for teammate 1
        state = ts1[0]
        gamerun[dex,0] = 'A1'
        gamerun[dex,1:1+len(state['hand'])] = state['hand']
        gamerun[dex,7] = state['trump']
        gamerun[dex,8] = state['flipped']
        gamerun[dex,9] = state['lead_suit']
        gamerun[dex,10:10+len(state['center'])] = state['center']
        gamerun[dex,14] = ACTION_LIST[ts1[1]]
        dex += 1
    for ts2 in trajectories[2]: # save experiences for teammate 2
        state = ts2[0]
        gamerun[dex,0] = 'A2'
        gamerun[dex,1:1+len(state['hand'])] = state['hand']
        gamerun[dex,7] = state['trump']
        gamerun[dex,8] = state['flipped']
        gamerun[dex,9] = state['lead_suit']
        gamerun[dex,10:10+len(state['center'])] = state['center']
        gamerun[dex,14] = ACTION_LIST[ts2[1]]
        dex += 1

    # statelog headings
    header = 'Player,Hand1,Hand2,Hand3,Hand4,Hand5,Hand6,Trump,Flipped,LeadSuit,Center1,Center2,Center3,Center4,Action'
    # save the logs to a CSV
    np.savetxt(path+'DQN/gamelog.csv', gamerun[:dex,:], delimiter=',', header=header, fmt='%s')