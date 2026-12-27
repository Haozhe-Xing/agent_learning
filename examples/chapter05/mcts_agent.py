"""Choose increments of 1 or 2 to reach a target in three moves."""
import math
import random


class MCTSNode:
    """Search tree node with UCB1 score."""
    def __init__(self, state: str, parent=None):
        self.state = state; self.parent = parent
        self.children = []; self.visits = 0; self.value = 0.0
        self.action = ""

    @property
    def ucb1(self) -> float:
        """UCB1 balances exploration and exploitation."""
        if self.visits == 0:
            return float('inf')
        exploit = self.value / self.visits
        explore = math.sqrt(2 * math.log(self.parent.visits) / self.visits)
        return exploit + explore


class MCTSReasoningAgent:
    def __init__(self, max_iterations=100, seed=7):
        self.max_iterations = max_iterations
        self.rng = random.Random(seed)

    def _select(self, node):
        while node.children:
            node = max(node.children, key=lambda n: n.ucb1)
        return node

    def _expand(self, node):
        for move in (1, 2):
            node.children.append(MCTSNode(node.state + [move], node))

    def _simulate(self, node, target):
        moves = node.state + self.rng.choices([1, 2], k=3-len(node.state))
        return float(sum(moves) == target)

    def _backpropagate(self, node, reward):
        while node:
            node.visits += 1
            node.value += reward
            node = node.parent

    def search(self, target):
        root = MCTSNode([])
        for _ in range(self.max_iterations):
            node = self._select(root)
            if len(node.state) < 3:
                self._expand(node)
                node = self.rng.choice(node.children)
            self._backpropagate(node, self._simulate(node, target))
        node = root
        while node.children:
            node = max(node.children, key=lambda child: child.visits)
        return node.state


if __name__ == "__main__":
    print(MCTSReasoningAgent().search(5))
