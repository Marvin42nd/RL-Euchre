
import rlcard
from rlcard.agents import RandomAgent
from rlcard.agents.human_agents.euchre_rule_agent import EuchreRuleAgent
from rlcard.agents.dqn_agent_pytorch import DQNAgent
from rlcard.agents.nfsp_agent_pytorch import NFSPAgent
from rlcard.utils import tournament, reorganize, Logger
from rlcard.agents.QL_Agent import TabularQLearningAgent


if __name__ == '__main__':
    env = rlcard.make('euchre')
    eval_env = rlcard.make('euchre')

    # agent1 = DQNAgent(scope='P1',
    #                   action_num=env.action_num,
    #                  state_shape=env.state_shape,
    #                  mlp_layers=[64,64])
    
    # agent1 = NFSPAgent(scope='P1',
    #                    action_num=env.action_num,
    #                    state_shape=env.state_shape,
    #                    hidden_layers_sizes=[64,64],
    #                    q_mlp_layers=[64,64])
    
    agent1 = TabularQLearningAgent(state_shape=[100], action_num=10)
    agent2 = TabularQLearningAgent(state_shape=[100], action_num=10)
    
    # agent2 = DQNAgent(scope='P2',
    #                   action_num=env.action_num,
    #                   state_shape=env.state_shape,
    #                   mlp_layers=[64,64])
    
    # agent2 = NFSPAgent(scope='P2',
    #                    action_num=env.action_num,
    #                    state_shape=env.state_shape,
    #                    hidden_layers_sizes=[64,64],
    #                    q_mlp_layers=[64,64])
    
    # env.set_agents([agent1,
    #                 RandomAgent(env.action_num),
    #                 agent2,
    #                 RandomAgent(env.action_num)])
    env.set_agents([agent1,EuchreRuleAgent(),agent2,EuchreRuleAgent()])
    
    # eval_env.set_agents([agent,
    #                      RandomAgent(env.action_num),
    #                      RandomAgent(env.action_num),
    #                      RandomAgent(env.action_num)])

    print(env.action_num)
    print(env.player_num)
    print(env.state_shape)

    print(f'Player 1: using {agent1.device}')
    print(f'Player 2: using {agent2.device}')

    logger1 = Logger('experiments')
    # logger2 = Logger('experiments/p2_')

    for episode in range(20000):
        # generate env data
        trajectories, payoffs = env.run(is_training=True)

        # feed transitions into agent memory & train agent
        # trajectories = reorganize(trajectories, payoffs)
        for ts in trajectories[0]:
            agent1.feed(ts)
            agent2.feed(ts)

        # # evaluate performance, playing with random agents
        # if episode % 100 == 0:
        #     rewards = tournament(env, 10)
        #     logger1.log_performance(episode, rewards[0])
        #     # logger2.log_performance(episode, rewards[2])
        #     # logger.log_performance(env.timestep, tournament(eval_env, 50)[0])

    gamesWon = 0; numGames = 20
    for i in range(numGames):
        # run a single game
        t1score = 0; t2score = 0
        scorechart = [[], []]
        while t1score < 10 and t2score < 10:
            rewards = tournament(env, 1)
            scorechart[0].append(rewards[0])
            scorechart[1].append(rewards[1])
            if rewards[0] > rewards[1]:
                t1score += rewards[0]
            else:
                t2score += rewards[1]

        print('Game Score')
        print(f'Team 1: {t1score}')
        print(f'Team 2: {t2score}')
        if t1score > t2score:
            gamesWon += 1

        print('Log:', scorechart)
            
        logger1.log_performance(i, t1score)

    logger1.close_files()
    logger1.plot('T1 Trends')
    # logger2.close_files()
    # logger2.plot('P2 NFSP')

    print(f'\nFinal Results: Won {gamesWon} of {numGames} games')
    
