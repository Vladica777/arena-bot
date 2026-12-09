from __future__ import annotations

from dataclasses import dataclass, field
from enum import Enum
import time

Cell = tuple[int, int]

class Direction(str, Enum):
    UP = "up"
    RIGHT = "right"
    DOWN = "down"
    LEFT = "left"

    @property
    def delta(self) -> Cell:
        return {self.UP:(0,-1),self.RIGHT:(1,0),self.DOWN:(0,1),self.LEFT:(-1,0)}[self]

    @property
    def opposite(self) -> Direction:
        return {self.UP:self.DOWN,self.DOWN:self.UP,self.LEFT:self.RIGHT,self.RIGHT:self.LEFT}[self]

@dataclass(frozen=True)
class GameState:
    width: int
    height: int
    snake: tuple[Cell, ...]
    food: frozenset[Cell] = field(default_factory=frozenset)
    obstacles: frozenset[Cell] = field(default_factory=frozenset)
    direction: Direction = Direction.RIGHT
    wrap: bool = False
    confidence: float = 1.0
    timestamp: float = field(default_factory=time.monotonic)

    def neighbor(self, cell: Cell, direction: Direction) -> Cell | None:
        dx,dy=direction.delta
        x,y=cell[0]+dx,cell[1]+dy
        if self.wrap:
            return x % self.width, y % self.height
        return (x,y) if 0 <= x < self.width and 0 <= y < self.height else None

@dataclass(frozen=True)
class Plan:
    direction: Direction | None
    path: tuple[Cell, ...] = ()
    reason: str = ""
