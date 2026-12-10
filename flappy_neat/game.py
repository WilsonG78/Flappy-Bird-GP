"""Deterministic, headless Flappy Bird. Coordinates are normalized to the arena."""
from dataclasses import dataclass
import random

TRAIN_SEEDS = tuple(range(100, 105))
TEST_SEEDS = tuple(range(10000, 10030))

@dataclass(frozen=True)
class Rules:
    steps: int = 1500
    speed: float = .012
    gravity: float = .0015
    flap: float = -.022
    radius: float = .018
    gap: float = .32
    spacing: float = .65
    width: float = .09


class Game:
    """One shared simulation for training, replay and keyboard play."""

    def __init__(self, seed, rules=Rules()):
        if rules.steps < 1:
            raise ValueError('steps must be positive')
        self.rules = rules
        rng = random.Random(seed)
        self.pipes = [[1.0 + i * rules.spacing, rng.uniform(.25, .75), False]
                      for i in range(int(rules.steps * rules.speed / rules.spacing) + 4)]
        self.y, self.velocity, self.score = .5, 0., 0
        self.steps, self.dead, self.done, self.reason = 0, False, False, 'limit'

    def observation(self):
        r = self.rules
        upcoming = next(p for p in self.pipes if p[0] + r.width >= .2 - r.radius)
        return (self.y, max(-1., min(1., self.velocity / .05)),
                (upcoming[0] - .2) / 1.5, upcoming[1] - r.gap / 2, upcoming[1] + r.gap / 2)

    def step(self, action):
        if self.done:
            return
        r = self.rules
        self.velocity = r.flap if action else self.velocity
        self.velocity += r.gravity
        self.y += self.velocity
        for pipe in self.pipes:
            pipe[0] -= r.speed
        self.dead = self.y - r.radius <= 0 or self.y + r.radius >= 1
        if self.dead:
            self.reason = 'boundary'
        for x, center, _ in self.pipes:
            if x <= .2 + r.radius and x + r.width >= .2 - r.radius:
                if self.y - r.radius <= center - r.gap / 2 or self.y + r.radius >= center + r.gap / 2:
                    self.dead, self.reason = True, 'pipe'
        if not self.dead:
            for pipe in self.pipes:
                if not pipe[2] and pipe[0] + r.width < .2 - r.radius:
                    pipe[2] = True
                    self.score += 1
        self.steps += 1
        self.done = self.dead or self.steps >= r.steps

    def frame(self, action=False):
        return dict(step=self.steps - 1, y=self.y, velocity=self.velocity, action=bool(action),
                    score=self.score, dead=self.dead,
                    pipes=[(x, c) for x, c, _ in self.pipes if -.15 < x < 1.1])


def episode(policy, seed, rules=Rules(), record=False):
    game = Game(seed, rules)
    frames = []
    while not game.done:
        action = bool(policy(game.observation()))
        game.step(action)
        if record:
            frames.append(game.frame(action))
    return dict(score=game.score, steps=game.steps, reason=game.reason, frames=frames)


def evaluate(genome, seeds=TRAIN_SEEDS, rules=Rules()):
    policy = genome.policy()
    return sum(episode(policy, seed, rules)['score'] for seed in seeds) / len(seeds)
