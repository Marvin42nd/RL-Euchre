# RL Euchre

Welcome to the RL Euchre project for CISC 856!
It runs DQN, NFSP, and PPO for playing the card
game Euchre.

## Package Requirements

RL Euchre requires numpy, PyTorch,
RLCard, and matplotlib.

RLCard: https://pypi.org/project/rlcard/
PyTorch: https://pytorch.org/multipy/main/setup.html 

Use the package manager [pip]
(https://pip.pypa.io/en/stable/) to
install the required packages.

'''bash
pip install numpy
pip install matplotlib
pip install rlcard
pip install torch
'''

## Usage

To run training, use the run_training.py code. The below command runs the training with DQN against random baselines.
'''bash
python run_training.py DQN 0
'''
- arg1, the agent_choice string, updates which RL is used.
- arg2, the trainstage2 int, changes what type of training is used (0 = random, 1 = optimal, 2 = vs another RL agent).

To plot training data on an agent-by-agent basis, use plot_training.py. It requires previously created training data.

To run evaluations on trained agents and view comparative results, use run_tests.py. It requires previously trained 
model weights.

To see an agent team's observations and choices through a hand in csv format, use view_single_game.py. It requires
previously trained model weights.

## Code changes

The following python files were changed from the repository found here:
https://github.com/elipugh/euchre 

rlcard/envs/env.py supports dealer selection.

rlcard/envs/euchre.py supports going alone and a different state space.

rlcard/games/euchre/game.py supports going alone and a different state space.

rlcard/games/euchre/judger.py supports all euchre point rewards.

rlcard/utils/euchre_utils.py supports going alone.

rlcard/utils/utils.py supports dealer selection.

rlcard/agents/dqn_agent_pytorch.py supports model weight saving & loading.

rlcard/agents/nfsp_agent_pytorch.py supports model weight saving & loading.

rlcard/agents/ppo_agent.py is a new addition of a PPO agent.
- Code reference: https://github.com/ericyangyu/PPO-for-Beginners/blob/master/ppo.py 

rlcard/agents/human_agents/euchre_rule_agent.py includes all optimal or suboptimal human baselines
to train & evaluate RL agents against.