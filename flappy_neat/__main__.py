import argparse
import copy
import csv
import json
from pathlib import Path
import random
import statistics
import time
from dataclasses import asdict
from .game import TRAIN_SEEDS, TEST_SEEDS, Rules, evaluate, episode
from .neat import Genome, Innovations, initial, mutate, speciate, reproduce
from .artifacts import plot, replay, report


def main():
    parser = argparse.ArgumentParser(description='Reproducible Flappy Bird NEAT checkpoint')
    parser.add_argument('--seed', type=int, default=42)
    parser.add_argument('--population', type=int, default=100)
    parser.add_argument('--generations', type=int, default=200)
    parser.add_argument('--mode', choices=['neat', 'no-speciation', 'random'], default='neat')
    parser.add_argument('--output', type=Path, default=Path('results/c5'))
    parser.add_argument('--benchmark', action='store_true')
    args = parser.parse_args()
    if args.population < 2 or args.generations < 1:
        parser.error('population >= 2 and generations >= 1 required')
    if args.output.exists() and any(args.output.iterdir()):
        parser.error('output directory must be empty (protect existing results)')
    args.output.mkdir(parents=True, exist_ok=True)
    rng, registry, rules = random.Random(args.seed), Innovations(), Rules()
    def random_genome():
        g = initial(rng, registry)
        # Independent variable-size networks, no selection and no inherited winner.
        for _ in range(rng.randrange(1, 81)):
            g = mutate(g, rng, registry)
        return g
    population = [(random_genome() if args.mode == 'random' else initial(rng, registry)) for _ in range(args.population)]
    rows, champion, first = [], None, None
    started = time.perf_counter()
    for generation in range(1, args.generations + 1):
        for g in population:
            g.fitness = evaluate(g, rules=rules)
        groups = speciate(population, args.mode == 'neat')
        best = max(population, key=Genome.key)
        if first is None:
            first = copy.deepcopy(best)
        if champion is None or best.key() > champion.key():
            champion = copy.deepcopy(best)
        rows.append(dict(generation=generation, population=len(population),
                         best=best.fitness, median=statistics.median(g.fitness for g in population),
                         nodes=statistics.mean(len(g.nodes) for g in population),
                         connections=statistics.mean(len(g.connections) for g in population),
                         active=statistics.mean(sum(c.enabled for c in g.connections.values()) for g in population), species=len(groups)))
        print(f"generation={generation} best={best.fitness:.2f} median={rows[-1]['median']:.2f} species={len(groups)}", flush=True)
        if generation < args.generations:
            population = ([random_genome() for _ in population] if args.mode == 'random'
                          else reproduce(groups, args.population, rng, registry))
    elapsed = time.perf_counter() - started
    out = args.output
    def save(name, value):
        (out / name).write_text(json.dumps(value, indent=2, ensure_ascii=False), encoding='utf-8')
    with (out / 'history.csv').open('w', newline='') as stream:
        writer = csv.DictWriter(stream, fieldnames=rows[0])
        writer.writeheader()
        writer.writerows(rows)
    save('winner.json', champion.serialize())
    save('initial.json', first.serialize())
    save('config.json', dict(seed=args.seed, population=args.population, generations=args.generations,
                            mode=args.mode, train_seeds=TRAIN_SEEDS, test_seeds=TEST_SEEDS, rules=asdict(rules)))
    scores = [episode(champion.policy(), seed, rules)['score'] for seed in TEST_SEEDS]
    repeated = evaluate(Genome.deserialize(json.loads((out / 'winner.json').read_text())), rules=rules)
    assert repeated == champion.fitness
    summary = dict(seed=args.seed, mode=args.mode, evaluations=args.population * args.generations,
                   elapsed_seconds=elapsed, train_fitness=champion.fitness,
                   test_mean=statistics.mean(scores), test_success_rate=sum(s >= 20 for s in scores) / len(scores))
    save('summary.json', summary)
    audit = dict(reloaded_fitness=repeated, matches_saved_fitness=repeated == champion.fitness,
                 valid_dag=champion.valid(), test_seeds=TEST_SEEDS, test_scores=scores,
                 never_flap=episode(lambda _: False, 100, rules),
                 always_flap=episode(lambda _: True, 100, rules))
    save('audit.json', audit)
    plot(rows, args.seed, args.mode, out / 'checkpoint.png')
    replay(first, 100, rules, out / 'initial.gif', 'generation 1')
    replay(max(population, key=Genome.key), 100, rules, out / 'final.gif', f'generation {args.generations}')
    # The archived champion can differ from the final generation only in random search.
    replay(champion, 100, rules, out / 'winner.gif', 'best across all generations')
    if args.benchmark:
        measurements = {}
        for name, g in [('initial', first), ('expanded', champion)]:
            if name == 'expanded':
                g = copy.deepcopy(g)
                for _ in range(400):
                    g = mutate(g, rng, registry)
            start = time.perf_counter()
            for _ in range(100):
                evaluate(g, rules=rules)
            seconds = time.perf_counter() - start
            measurements[name] = dict(evaluations=100, seconds=seconds, ms_per_evaluation=seconds * 10,
                                      nodes=len(g.nodes), connections=len(g.connections),
                                      estimated_15_runs_seconds=seconds / 100 * 20000 * 15)
        save('benchmark.json', measurements)
    report(out, rows, summary)
    print(json.dumps(summary, indent=2))

if __name__ == '__main__':
    main()
