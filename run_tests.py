'''
Functions for testing trained Euchre models collaboratively and competetively
'''

import rlcard
from rlcard.utils import tournament, Logger

# evaluating agent performance
def test_team_performance(env, numGames=20):
    gamesWon = 0; lossPoints = []
    for i in range(numGames):
        # run a single game
        t1score = 0; t2score = 0 # in game team scores
        while t1score < 10 and t2score < 10:
            rewards = tournament(env, 1)
            if rewards[0] > rewards[1]: # team 1 won the hand
                t1score += rewards[0]
            else: # team 2 won the hand
                t2score += rewards[1]

        # check who won
        if t1score > t2score:
            gamesWon += 1 # log of games team 1 has won
        else:
            lossPoints.append(t1score)

    # get average points for lost games
    lossPointsAvg = sum(lossPoints) / len(lossPoints)

    return gamesWon/numGames*100, lossPointsAvg

# pit agents against each other
def test_competetive(team1, team2):
    # create environment
    env = rlcard.make('euchre')
    env.set_agents([team1[0],
                    team2[0],
                    team1[1],
                    team2[1]])
    
    return