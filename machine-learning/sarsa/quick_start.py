"""Three ways to update a Q-table on the cliff. Standard library only."""

import random

ROWS, COLS, START, GOAL = 4, 12, (3, 0), (3, 11)
MOVES = [(-1, 0), (0, 1), (1, 0), (0, -1)]                # up, right, down, left

def step(cell, action):
    row = min(ROWS - 1, max(0, cell[0] + MOVES[action][0]))
    col = min(COLS - 1, max(0, cell[1] + MOVES[action][1]))
    if row == 3 and 0 < col < 11:                         # fell off the cliff
        return START, -100
    return (row, col), -1

def choose(values, explore):
    if random.random() < explore:
        return random.randrange(4)
    return values.index(max(values))

def train(method, episodes=500, alpha=0.5, explore=0.1):
    Q = {(r, c): [0.0] * 4 for r in range(ROWS) for c in range(COLS)}
    falls = 0
    for _ in range(episodes):
        cell = START
        action = choose(Q[cell], explore)
        while cell != GOAL:
            after, reward = step(cell, action)
            following = choose(Q[after], explore)
            if method == "SARSA":
                ahead = Q[after][following]               # the move it will really make
            elif method == "Q-learning":
                ahead = max(Q[after])                     # the best move
            else:                                         # expected SARSA: the average
                ahead = (1 - explore) * max(Q[after]) + explore * sum(Q[after]) / 4
            Q[cell][action] += alpha * (reward + ahead - Q[cell][action])
            falls += reward == -100
            cell, action = after, following
    return Q, falls

for method in ("Q-learning", "SARSA", "expected SARSA"):
    random.seed(1)
    Q, falls = train(method)
    cell, moves, highest = START, 0, 3
    while cell != GOAL and moves < 100:
        cell, _ = step(cell, choose(Q[cell], 0))
        moves, highest = moves + 1, min(highest, cell[0])
    print(f"{method:15} {falls:4} falls, then {moves} moves, {3 - highest} rows up")
