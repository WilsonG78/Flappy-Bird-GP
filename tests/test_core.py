import copy
import random
import unittest
from flappy_neat.game import episode, Rules, TRAIN_SEEDS, TEST_SEEDS
from flappy_neat.neat import Connection, Genome, Innovations, initial, mutate, crossover, distance, speciate, reproduce

class CoreTests(unittest.TestCase):
    def setUp(self):
        self.rng = random.Random(42)
        self.registry = Innovations()

    def test_determinism_controls_and_split(self):
        g = initial(self.rng, self.registry)
        self.assertEqual(episode(g.policy(), 100, record=True), episode(g.policy(), 100, record=True))
        for action in (False, True):
            result = episode(lambda _: action, 100)
            self.assertEqual(result['score'], 0)
            self.assertEqual(result['reason'], 'boundary')
        self.assertFalse(set(TRAIN_SEEDS) & set(TEST_SEEDS))

    def test_collision_precedes_score(self):
        result = episode(lambda _: False, 100, Rules(gravity=0, flap=0, gap=.001))
        self.assertEqual(result['score'], 0)
        self.assertEqual(result['reason'], 'pipe')
        result = episode(lambda _: False, 100, Rules(gravity=0, flap=0, gap=1.5))
        self.assertGreater(result['score'], 20)
        self.assertEqual(result['reason'], 'limit')

    def test_innovations_and_distance(self):
        a, b = initial(self.rng, self.registry), initial(self.rng, self.registry)
        self.assertEqual(set(a.connections), set(b.connections))
        self.assertEqual(self.registry.split(1), self.registry.split(1))
        self.assertEqual(distance(a, a), 0)
        self.assertAlmostEqual(distance(a, b), distance(b, a))
        b = copy.deepcopy(a)
        b.connections[100] = Connection(0, 5, 1, False)
        self.assertAlmostEqual(distance(a, b), 1.)

    def test_cycles_limits_roundtrip(self):
        g = initial(self.rng, self.registry)
        g.nodes.update({6: 0., 7: 0.})
        g.connections[99] = Connection(6, 7, 1)
        g.connections[100] = Connection(7, 6, 1)
        self.assertFalse(g.valid())
        with self.assertRaises(ValueError):
            g.order()
        g.connections[100].enabled = False
        self.assertTrue(g.valid())
        self.assertEqual(g.serialize(), Genome.deserialize(g.serialize()).serialize())
        g.nodes.update({i: 0. for i in range(8, 28)})
        self.assertFalse(g.valid())

    def test_incremental_game_matches_episode(self):
        from flappy_neat.game import Game
        g = initial(self.rng, self.registry)
        policy = g.policy()
        game = Game(100)
        frames = []
        while not game.done:
            action = policy(game.observation())
            game.step(action)
            frames.append(game.frame(action))
        self.assertEqual(frames, episode(policy, 100, record=True)['frames'])
        final = game.frame()
        game.step(True)
        self.assertEqual(final, game.frame())
        self.assertEqual(Game(100).observation(), Game(100).observation())

    def test_seed_reproduces_evolution(self):
        from flappy_neat.game import evaluate
        def run():
            rng, registry = random.Random(7), Innovations()
            pop = [initial(rng, registry) for _ in range(6)]
            history = []
            for _ in range(3):
                for g in pop:
                    g.fitness = evaluate(g)
                history.append([g.serialize() for g in pop])
                pop = reproduce(speciate(pop), len(pop), rng, registry)
            return history
        self.assertEqual(run(), run())

    def test_mutation_crossover_elites(self):
        pop = [initial(self.rng, self.registry) for _ in range(20)]
        for _ in range(70):
            pop = [mutate(crossover(self.rng.choice(pop), self.rng.choice(pop), self.rng), self.rng, self.registry) for _ in pop]
            self.assertTrue(all(g.valid() for g in pop))
        for i, g in enumerate(pop):
            g.fitness = i
        groups = speciate(pop)
        children = reproduce(groups, len(pop), self.rng, self.registry)
        self.assertEqual(len(children), len(pop))
        for group in groups:
            self.assertIn(max(group, key=Genome.key).serialize(), [g.serialize() for g in children])

if __name__ == '__main__':
    unittest.main()
