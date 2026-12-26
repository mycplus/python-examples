"""Monte Carlo tree search in one short file, choosing a move in tic-tac-toe."""

import math
import random

LINES = [(0, 1, 2), (3, 4, 5), (6, 7, 8), (0, 3, 6), (1, 4, 7), (2, 5, 8), (0, 4, 8), (2, 4, 6)]


def winner(board):
    for a, b, c in LINES:
        if board[a] != "." and board[a] == board[b] == board[c]:
            return board[a]
    return None


def moves(board):
    return [] if winner(board) else [i for i, square in enumerate(board) if square == "."]


def play(board, square, player):
    return board[:square] + player + board[square + 1:]


def other(player):
    return "O" if player == "X" else "X"


class Node:
    def __init__(self, board, player, parent=None, move=None):
        self.board, self.player = board, player  # `player` moves next
        self.parent, self.move = parent, move
        self.children, self.untried = [], moves(board)
        self.visits, self.wins = 0, 0.0  # wins of the player who moved INTO this node

    def score(self, c):
        return self.wins / self.visits + c * math.sqrt(math.log(self.parent.visits) / self.visits)


def search(board, player, playouts, c=1.0, seed=0):
    rng = random.Random(seed)
    root = Node(board, player)
    for _ in range(playouts):
        node = root
        # 1. Selection: walk down while every move of the node has been tried
        while not node.untried and node.children:
            node = max(node.children, key=lambda child: child.score(c))
        # 2. Expansion: add one new move to the tree
        if node.untried:
            move = node.untried.pop(rng.randrange(len(node.untried)))
            child = Node(play(node.board, move, node.player), other(node.player), node, move)
            node.children.append(child)
            node = child
        # 3. Simulation: finish the game with random moves
        state, turn = node.board, node.player
        while moves(state):
            state, turn = play(state, rng.choice(moves(state)), turn), other(turn)
        won = winner(state)
        # 4. Backpropagation: tell every node on the path how it ended
        while node:
            node.visits += 1
            node.wins += 0.5 if won is None else float(won != node.player)
            node = node.parent
    return root


if __name__ == "__main__":
    board = "X.O......"  # X and O hold the top corners, X to move
    for playouts in (100, 400, 1600):
        root = search(board, "X", playouts)
        ranked = sorted(root.children, key=lambda child: -child.visits)[:3]
        print(f"{playouts:5} playouts:", ", ".join(f"square {n.move} {n.visits} visits ({n.wins / n.visits:.0%})" for n in ranked))
