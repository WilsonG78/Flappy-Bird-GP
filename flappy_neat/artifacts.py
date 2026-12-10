"""C5 plots, replay and a report derived from actual measurements."""
import json
from .game import episode


def replay(genome, seed, rules, destination, title):
    from PIL import Image, ImageDraw
    result = episode(genome.policy(), seed, rules, record=True)
    frames = []
    for state in result['frames'][::3] + result['frames'][-1:]:
        image = Image.new('RGB', (640, 480), '#e6f4fb')
        draw = ImageDraw.Draw(image)
        for x, center in state['pipes']:
            left, right = int(x * 640), int((x + rules.width) * 640)
            draw.rectangle((left, 40, right, 40 + int((center - rules.gap / 2) * 400)), fill='#298b57')
            draw.rectangle((left, 40 + int((center + rules.gap / 2) * 400), right, 440), fill='#298b57')
        y = 40 + state['y'] * 400
        draw.ellipse((116, y-8, 140, y+8), fill='#e8a021', outline='black')
        draw.line((0, 40, 640, 40), fill='black')
        draw.line((0, 440, 640, 440), fill='black')
        draw.text((10, 8), f'{title} | route seed={seed}', fill='black')
        draw.text((10, 452), f"step={state['step']} score={state['score']} flap={state['action']} end={result['reason']}", fill='black')
        frames.append(image)
    frames[0].save(destination, save_all=True, append_images=frames[1:], duration=60, loop=0)
    return {k: v for k, v in result.items() if k != 'frames'}


def plot(rows, seed, mode, destination):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    fig, axes = plt.subplots(3, 1, figsize=(10, 9), sharex=True, constrained_layout=True)
    x = [r['generation'] for r in rows]
    for key, label in [('best', 'Najlepszy'), ('median', 'Mediana')]:
        axes[0].plot(x, [r[key] for r in rows], label=label, linewidth=2)
    axes[0].set_ylabel('Fitness: średnia liczba\npokonanych przeszkód (5 tras)')
    for key, label in [('nodes', 'Węzły (z wejściami i wyjściem)'), ('connections', 'Geny połączeń (wszystkie)'), ('active', 'Aktywne połączenia')]:
        axes[1].plot(x, [r[key] for r in rows], label=label)
    axes[1].set_ylabel('Średni rozmiar osobnika')
    axes[2].plot(x, [r['species'] for r in rows], color='#8844aa', label='Gatunki')
    axes[2].set_ylabel('Liczba gatunków')
    axes[2].set_xlabel('Ocenione pokolenie (1 = populacja początkowa)')
    for ax in axes:
        ax.grid(alpha=.25)
        ax.legend(loc='upper left')
    fig.suptitle(f'Flappy Bird / własny NEAT | ziarno={seed} | {mode}\n'
                 f"N={rows[0]['population']}, G={len(rows)}, trening: ziarna 100–104, limit 1500 kroków")
    fig.savefig(destination, dpi=160)
    plt.close(fig)


def report(out, rows, summary):
    start, end = rows[0], rows[-1]
    progress = ('Postęp najlepszego fitnessu' if end['best'] > start['best'] else 'Stagnacja najlepszego fitnessu')
    growth = end['connections'] - start['connections']
    from .game import Rules
    rules = Rules()
    cap = sum(1 for i in range(100) if 1 + i * rules.spacing + rules.width - rules.steps * rules.speed < .2 - rules.radius)
    ceiling = f" (pułap {cap} przeszkód przy limicie {rules.steps} kroków)" if end['best'] >= cap else ''
    diagnosis = f"{progress}: {start['best']:.2f} → {end['best']:.2f}{ceiling}, podczas gdy mediana zmieniła się z {start['median']:.2f} na {end['median']:.2f}; wynik lidera trzeba odróżnić od poprawy typowego osobnika. "
    diagnosis += f"Średnia liczba genów połączeń zmieniła się o {growth:+.2f}, a liczba gatunków z {start['species']} do {end['species']}; rozrost bez dalszego wzrostu fitnessu jest sygnałem bloat, ale przy osiągniętym pułapie wymaga weryfikacji na dłuższych trasach."
    budget_note = ''
    if (out / 'benchmark.json').exists():
        benchmark = json.loads((out / 'benchmark.json').read_text())
        budget_note = (f"Zmierzono po 100 ocen: sieć początkowa {benchmark['initial']['ms_per_evaluation']:.2f} ms/ocenę, "
                       f"rozbudowana {benchmark['expanded']['ms_per_evaluation']:.2f} ms/ocenę. "
                       f"Pełny trening trwał {summary['elapsed_seconds'] / 60:.2f} min; ekstrapolacja 15 podobnych przebiegów to "
                       f"{summary['elapsed_seconds'] * 15 / 3600:.2f} h, z zapasem 3×: {summary['elapsed_seconds'] * 45 / 3600:.2f} h. "
                       "Czas oceny zależy od długości życia: szybko ginąca rozbudowana sieć może być tańsza od małego zwycięzcy, dlatego sam mikrobenchmark zaniża budżet.")
    text = f'''# Checkpoint C5 — wynik rzeczywistego uruchomienia

Ziarno: {summary['seed']}; wariant: {summary['mode']}; oceny: {summary['evaluations']}; epizody treningowe: {summary['evaluations'] * 5}.
Limit 1500 kroków przyjęty z planu B, jednakowy dla wszystkich wariantów. Fitness to wyłącznie liczba przeszkód, bez nagrody za czas życia.

## Diagnoza (2 zdania)
{diagnosis}

Materiał „Czy moja ewolucja działa?” nie został dostarczony; terminologię trzeba porównać z materiałem prowadzącego.

## Zwycięzca i kontrola oszukiwania
`initial.gif` i `final.gif`: ta sama trasa treningowa 100, osobniki z pierwszego i ostatniego ocenionego pokolenia. `winner.gif`: najlepszy osobnik całego przebiegu, zgodny z `winner.json`. `winner.json` zawiera genotyp. `audit.json` zawiera powtórzenie wyniku, test na 30 oddzielnych trasach i kontrole sterowania. Animacje należy obejrzeć przed pokazem.
Sterownik dostaje tylko pięć obserwacji i zwraca skok; nie otrzymuje stanu gry, wyniku ani generatora tras. Kolizja sprawdzana jest przed zaliczeniem przeszkody; dotknięcie rury lub granicy kończy epizod. Trasy testowe nie służą selekcji.
Test: średnia {summary['test_mean']:.2f} przeszkód; odsetek tras z wynikiem ≥20: {summary['test_success_rate']:.1%}. Cel karty: średnia ≥20 na 30 trasach. To pojedynczy przebieg C5, nie końcowe porównanie C7.

## Pokaz: 4 minuty + pytania
1. 0:00–1:15: `checkpoint.png`: fitness, rozmiar, gatunki i ziarno.
2. 1:15–1:45: diagnoza powyżej.
3. 1:45–3:00: `initial.gif`, `final.gif`, `winner.gif`, wynik audytu i ograniczenia.
4. 3:00–4:00: plan C7 poniżej.

## Pomiar budżetu
{budget_note}

## Do C7
- Uruchomić 5 ziaren × 3 warianty (`neat`, `no-speciation`, `random`), każdy N=100, G=200: po 20 000 ocen i 100 000 epizodów.
- Dla każdego zwycięzcy wykonać 30 tras testowych (łącznie 450 epizodów); porównać medianę i IQR średnich testowych oraz odsetki sukcesów.
- Przed pełną serią sprawdzić ponownie pomiar 100 ocen przez `--benchmark` i czas całego przebiegu; uwzględnić zapas 3×.
- Sprawdzić przebiegi z niskim i wysokim wynikiem, wpływ specjacji, stagnację i bloat. Przy wielu gatunkach jedna elita na gatunek zajmuje dużą część populacji; zbadać udział elit i wpływ progu 3,0. Ewentualną zmianę progu oznaczyć jako osobny eksperyment, poza głównym porównaniem zgodnym z kartą.
- Uwaga do karty: brak jej treści w repozytorium i poleceniu. Nie oznaczono jej jako zrealizowanej; po otrzymaniu dopisać uwagę, zmianę i dowód weryfikacji.
- Przy pełnym G=200 animacje automatycznie porównają pokolenie 1 z 200. W krótszym przebiegu podpis podaje faktyczne pokolenie.

## Pliki do pokazania i oddania
Wgrać `checkpoint.png` do aktywności C5. Wyniki, konfiguracja, historia i genotyp są zapisane obok; nic nie jest wysyłane automatycznie.
'''
    (out / 'C5.md').write_text(text, encoding='utf-8')
