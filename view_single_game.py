'''
check one hand results
'''

import rlcard
import numpy as np

from rlcard.agents.human_agents.euchre_rule_agent import EuchreRuleAgent
from rlcard.agents.dqn_agent_pytorch import DQNAgent
from rlcard.agents.nfsp_agent_pytorch import NFSPAgent
from rlcard.agents.ppo_agent import PPOAgent
from rlcard.utils.euchre_utils import ACTION_LIST

if __name__ == '__main__':

    path = 'testing/random_trained/'

    agent = {0:'DQN', 1:'NFSP', 2:'PPO'}

    env = rlcard.make('euchre')

    dqn = DQNAgent('a1', 
                    action_num=env.action_num,
                    state_shape=env.state_shape,
                    mlp_layers=[64,64],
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

    opp = EuchreRuleAgent()

    # env.set_agents([dqn, opp, dqn, opp])
    # env.set_agents([ppo, opp, ppo, opp])
    env.set_agents([nfsp, opp, nfsp, opp])

    space = 6+1+1+4+1+1 # hand, trump, flipped, centre, lead suit, action
    gamerun = np.empty((10, space), dtype=object)
    dex = 0

    trajectories, payoffs = env.run(is_training=False)
    for ts in trajectories[0]:
        state = ts[0]
        gamerun[dex,:len(state['hand'])] = state['hand']
        gamerun[dex,6] = state['trump']
        gamerun[dex,7] = state['flipped']
        gamerun[dex,8] = state['lead_suit']
        gamerun[dex,9:9+len(state['center'])] = state['center']
        gamerun[dex,13] = ACTION_LIST[ts[1]]
        dex += 1

    header = 'Hand1,Hand2,Hand3,Hand4,Hand5,Hand6,Trump,Flipped,LeadSuit,Center1,Center2,Center3,Center4,Action'
    
    np.savetxt(path+'NFSP/'+dqn.scope+'_gamelog.csv', gamerun[:dex,:], delimiter=',', header=header, fmt='%s')