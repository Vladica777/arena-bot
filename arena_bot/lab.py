"""Deterministic, pixel-rendered Snake fixtures, never connected to IQOS."""
from __future__ import annotations

import random
from PIL import Image, ImageDraw
import numpy as np
from .model import Direction, GameState

PALETTE = {"head":[255,243,191], "body":[66,212,198], "food":[255,102,136],
           "wall":[89,100,120], "background":[23,33,47]}

class LocalGame:
    def __init__(self, variant="maze", seed=1, cols=20, rows=20):
        self.variant, self.seed = variant, seed
        self.cols, self.rows = cols, rows
        self.reset()

    def reset(self):
        self.rng = random.Random(self.seed)
        self.snake = [(4,2),(3,2),(2,2)]
        self.direction = Direction.RIGHT
        self.walls = set()
        if self.variant == "maze":
            for x in range(6,self.cols-3,6):
                for y in range(4,self.rows-4):
                    if y not in (7,8,13):
                        self.walls.add((x,y))
        self.food = set()
        self.score = self.steps = 0
        self.alive = True
        self.spawn()

    def spawn(self):
        free = [(x,y) for y in range(self.rows) for x in range(self.cols)
                if (x,y) not in self.walls and (x,y) not in self.snake]
        if free:
            self.food = {self.rng.choice(free)}
        else:
            self.food = set()

    def state(self):
        return GameState(self.cols,self.rows,tuple(self.snake),frozenset(self.food),
                         frozenset(self.walls),self.direction,self.variant=="flow")

    def step(self, direction):
        if not self.alive:
            return False
        if direction is not None and direction != self.direction.opposite:
            self.direction = direction
        nxt = self.state().neighbor(self.snake[0],self.direction)
        grow = nxt in self.food
        if nxt is None or nxt in self.walls or nxt in (self.snake if grow else self.snake[:-1]):
            self.alive = False
            return False
        self.snake.insert(0,nxt)
        if grow:
            self.score += 1
            self.spawn()
        else:
            self.snake.pop()
        self.steps += 1
        return True

    def frame(self, cell_size=24, palette=None):
        colors = palette or PALETTE
        im = Image.new("RGB",(self.cols*cell_size,self.rows*cell_size),tuple(colors["background"]))
        draw=ImageDraw.Draw(im)
        for key,cells in (("wall",self.walls),("food",self.food),("body",self.snake[1:]),("head",self.snake[:1])):
            for x,y in cells:
                draw.rectangle((x*cell_size+2,y*cell_size+2,(x+1)*cell_size-3,(y+1)*cell_size-3),fill=tuple(colors[key]))
        return np.asarray(im).copy()
