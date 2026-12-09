"""Vendored MIT-licensed port of sjmeverett/montecarlo-pacman @49b12ea (see LICENSE, NOTICE)."""
from .mcts import GameNode, LevineUcbSelectionPolicy, MonteCarloSimulator, Parameters

__all__ = ["GameNode", "LevineUcbSelectionPolicy", "MonteCarloSimulator", "Parameters"]
UPSTREAM = "https://github.com/sjmeverett/montecarlo-pacman"
UPSTREAM_COMMIT = "49b12ea86d108d959ee6df4d2969bb81857f79c2"
