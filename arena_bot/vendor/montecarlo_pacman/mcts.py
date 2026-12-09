# Python port of the search core of "Monte Carlo Pac-Man"
# Copyright (c) 2013 Stewart MacKenzie-Leigh <www.stewartml.co.uk>
# MIT License -- see LICENSE and NOTICE in this directory (upstream commit 49b12ea; deviations D1-D13 in NOTICE).
"""Junction-level Monte-Carlo tree search for Pac-Man (game-agnostic port).

The host supplies a ForwardModel with:

    copy() -> ForwardModel           independent copy (upstream ``Game.copy``)
    possible_moves() -> tuple        legal moves at the current decision point
    play(move) -> None               set the move to follow (upstream ``playMove``)
    advance_to_node() -> None        advance until the next decision point/terminal/horizon
                                     (upstream ``advanceGameToNextNode`` / ``isAtNode``)
    rollout(rng) -> None             default policy until terminal/horizon (upstream ``rollout``)
    value() -> float                 score incl. death penalty / completion reward (D3, D4)
    terminal -> bool                 dead, completed or horizon reached
"""
from __future__ import annotations

import math
import time
from dataclasses import dataclass
from typing import Any, Callable, Optional

__all__ = ["Parameters", "GameNode", "LevineUcbSelectionPolicy", "MonteCarloSimulator"]


@dataclass
class Parameters:
    """MonteCarloPacManParameters defaults (upstream values kept)."""
    node_expansion_threshold: int = 30
    death_penalty: float = 10000.0
    completion_reward: float = 10000.0
    balance: float = 4000.0                 # LevineUcbSelectionPolicy(4000)
    discard_tree_on_decision: bool = True
    time_buffer_s: float = 0.002            # MyPacMan timeBuffer = 2 ms
    max_simulations: int = 400              # D5


class GameNode:
    """GameNode.java: move, visits, running mean, children keyed by move."""
    __slots__ = ("move", "parent", "children", "visits", "mean", "score_bonus", "deaths")

    def __init__(self, move: Any = None, parent: Optional["GameNode"] = None):
        self.move = move
        self.parent = parent
        self.children: Optional[list[GameNode]] = None
        self.visits = 0
        self.mean = 0.0
        self.score_bonus = 0.0
        self.deaths = 0          # D8: simulations through this node that ended in death (statistics only)

    def is_leaf(self) -> bool:
        return not self.children

    def expand(self, moves) -> None:
        self.children = [GameNode(m, self) for m in moves]

    def update_score(self, score: float) -> None:
        self.visits += 1
        self.mean += (score - self.mean) / self.visits

    def average_score(self) -> float:
        return self.mean + self.score_bonus if self.visits else self.score_bonus


class LevineUcbSelectionPolicy:
    """UCB = average + balance * sqrt(ln(N_parent) / N_child); evaluate all children on expansion."""
    evaluate_all_children_on_expansion = True

    def __init__(self, balance: float = 4000.0):
        self.balance = balance

    def ucb(self, node: GameNode) -> float:
        if node.visits == 0:
            return math.inf
        return node.average_score() + self.balance * math.sqrt(math.log(max(node.parent.visits, 1)) / node.visits)

    def select_child(self, node: GameNode) -> GameNode:
        if not node.children:
            raise ValueError("select_child on a leaf")
        return max(node.children, key=self.ucb)


class MonteCarloSimulator:
    """MonteCarloPacManSimulator.java (useGhostPositions=False configuration, D2)."""

    def __init__(self, parameters: Optional[Parameters] = None):
        self.p = parameters or Parameters()
        self.policy = LevineUcbSelectionPolicy(self.p.balance)
        self.root = GameNode()
        self.game = None
        self.simulations = 0

    def set_game_state(self, game) -> None:
        self.game = game
        if self.p.discard_tree_on_decision or self.root is None:
            self.root = GameNode()
        self.simulations = 0

    def _evaluate(self, game, visited: list[GameNode], rng) -> float:
        # upstream runSimulation(visited, lives): penalty, rollout, backprop to every visited node (D3).
        game.rollout(rng)
        score = game.value()
        dead = bool(getattr(game, "dead", False))
        for n in visited:
            n.update_score(score)
            n.deaths += dead
        return score

    def run_simulation(self, rng) -> None:
        game = self.game.copy()
        node = self.root
        visited = [node]
        while not node.is_leaf() and not game.terminal:
            node = self.policy.select_child(node)
            visited.append(node)
            game.play(node.move)
            game.advance_to_node()
        if not game.terminal and (node.visits >= self.p.node_expansion_threshold or node is self.root):
            moves = game.possible_moves()
            if moves:
                node.expand(moves)
                if self.policy.evaluate_all_children_on_expansion:
                    for child in node.children:
                        g = game.copy()
                        g.play(child.move)
                        g.advance_to_node()
                        self._evaluate(g, visited + [child], rng)
                node = self.policy.select_child(node)
                visited.append(node)
                game.play(node.move)
                game.advance_to_node()
        self._evaluate(game, visited, rng)
        self.simulations += 1

    def search(self, rng, time_due: float, clock: Callable[[], float] = time.perf_counter) -> None:
        """MyPacMan.getMove real-time loop: simulate until time_due - buffer (and max_simulations, D5)."""
        limit = time_due - self.p.time_buffer_s
        self.run_simulation(rng)        # always at least one (expands the root)
        while self.simulations < self.p.max_simulations and clock() < limit:
            self.run_simulation(rng)

    def best_node(self) -> Optional[GameNode]:
        best, best_score = None, -math.inf
        for node in self.root.children or ():
            s = node.average_score()
            if s > best_score:
                best, best_score = node, s
        return best
