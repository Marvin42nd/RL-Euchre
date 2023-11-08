
import rlcard
from rlcard.agents import RandomAgent
from rlcard.agents.dqn_agent_pytorch import DQNAgent
from rlcard.agents.nfsp_agent_pytorch import NFSPAgent
from rlcard.utils import tournament, reorganize, Logger


if __name__ == '__main__':
    env = rlcard.make('euchre')
    eval_env = rlcard.make('euchre')

    # agent1 = DQNAgent(scope='P1',
    #                  action_num=env.action_num,
    #                  state_shape=env.state_shape,
    #                  mlp_layers=[64,64])
    agent1 = NFSPAgent(scope='P1',
                       action_num=env.action_num,
                       state_shape=env.state_shape,
                       hidden_layers_sizes=[64,64],
                       q_mlp_layers=[64,64])
    
    # agent2 = DQNAgent(scope='P2',
    #                   action_num=env.action_num,
    #                   state_shape=env.state_shape,
    #                   mlp_layers=[64,64])
    agent2 = NFSPAgent(scope='P2',
                       action_num=env.action_num,
                       state_shape=env.state_shape,
                       hidden_layers_sizes=[64,64],
                       q_mlp_layers=[64,64])
    
    env.set_agents([agent1,
                    RandomAgent(env.action_num),
                    agent2,
                    RandomAgent(env.action_num)])
    
    # eval_env.set_agents([agent,
    #                      RandomAgent(env.action_num),
    #                      RandomAgent(env.action_num),
    #                      RandomAgent(env.action_num)])

    print(env.action_num)
    print(env.player_num)
    print(env.state_shape)

    print(f'Player 1: using {agent1.device}')
    print(f'Player 2: using {agent2.device}')

    logger = Logger('experiments/')
    for episode in range(5000):
        # generate env data
        trajectories, payoffs = env.run(is_training=True)
        # feed transitions into agent memory & train agent
        # trajectories = reorganize(trajectories, payoffs)
        for ts in trajectories[0]:
            agent1.feed(ts)
            agent2.feed(ts)
        # evaluate performance, playing with random agents
        if episode % 100 == 0:
            logger.log_performance(episode, tournament(env, 10)[0])
            # logger.log_performance(env.timestep, tournament(eval_env, 50)[0])

    logger.close_files()
    logger.plot('NFSP')
