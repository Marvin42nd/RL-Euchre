'''
Creates a graph for training data from each agent on the same plot.
Good for training comparison.
'''

import numpy as np
import os
import matplotlib.pyplot as plt

# plots trainng data for each RL agent on the same plot
def plot_training(agents, path):
    fig, ax = plt.subplots(2,1, figsize=(8,6), sharex=True)
    for a in agents:
        # load winrate & loss pt avg data from csv
        data = np.loadtxt(path+a+'/training_stats.csv', delimiter=',')
        winrate = data[0]; lossavg = data[1]
        ax[0].plot(np.arange(len(winrate)), winrate, label=a)
        ax[1].plot(np.arange(len(lossavg)), lossavg, label=a)

    ax[0].set_title('Winrates',size=18,weight='bold')
    # ax[0].set_xlabel('Training Episode',size=12,weight='bold')
    ax[0].set_ylabel('Winrate (%)',size=12,weight='bold')
    ax[0].set_yticks(np.arange(0, 110, 10))
    ax[0].grid(visible=True)
    ax[0].legend(prop={'size':13,'weight':'bold'})

    ax[1].set_title('Loss Pts Average',size=18,weight='bold')
    ax[1].set_xlabel('Performance per 10000 Episodes',size=12,weight='bold')
    ax[1].set_ylabel('Avg Points in Lost Games',size=12,weight='bold')
    ax[1].set_yticks(np.arange(0, 11, 1))
    ax[1].grid(visible=True)
    ax[1].legend(prop={'size':13,'weight':'bold'})

    fig.tight_layout()
    plt.show()
    plt.close()


if __name__ == '__main__':
    # declare agents to plot comparatively
    agents = ['DQN', 'NFSP', 'PPO']
    # requires directory where save data is found
    plot_training(agents, path='testing/fully_trained/')