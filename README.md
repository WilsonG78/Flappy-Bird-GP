# Flappy Bird — własna implementacja NEAT (C5)

Projekt według karty B1 Filipa Latawca. Python 3.12+; wspólny silnik treningu i gry ręcznej, okno Pygame oraz notatnik Jupyter. Algorytm NEAT napisany od podstaw (bez neat-python).

## Uruchomienie

```bash
uv sync --locked
uv run jupyter lab notebooks/C5_analiza.ipynb
```

Notatnik zawiera już wykonane komórki i wykresy rzeczywistego przebiegu C5. W Jupyter wybierz **Run → Run All Cells**, aby przeliczyć je ponownie. W VS Code wybierz kernel `.venv/bin/python`. Zmienna `RUN` wybiera katalog eksperymentu. Wykres z notatnika zapisuje się jako `results/c5/notebook_checkpoint.png`.

### Zagraj sam

```bash
uv run flappy-play --seed 100
```

Spacja lub strzałka w górę: start i skok. **P**: pauza, **.**: jeden krok, **R**: restart tej samej trasy, **N**: kolejne ziarno, **+ / −**: tempo, **Esc**: wyjście. Gra czeka na start; po kolizji naciśnij R. Domyślnie 50 kroków/s; zmiana FPS zmienia tylko tempo prezentacji, a nie fizykę. W trybie ręcznym skok wyzwala pojedyncze naciśnięcie klawisza.

### Obejrzyj grę zapisanej sieci

```bash
uv run flappy-play --genome results/c5/winner.json --seed 10000
uv run flappy-play --genome results/c5/initial.json --seed 100
```

Spacja uruchamia pokaz; skoki wykonuje sieć. Pauza, pojedynczy krok, restart i wybór kolejnej trasy działają tak samo. Opcje `--steps 3000` i `--fps 25` zmieniają horyzont i tempo.

W sekcji 03 notatnika znajduje się także osadzony odtwarzacz HTML z suwakiem, pauzą, zmianą szybkości i krokiem klatka po klatce. Widgety pozwalają wybrać sieć początkową lub zwycięzcę oraz dowolne ziarno trasy; po zmianie kliknij **Odtwórz trasę**. Dynamiczne widgety wymagają działającego kernela; statyczny odtwarzacz zapisuje się z notatnikiem. Dla własnego notatnika włącz **Trust Notebook**, jeśli edytor blokuje HTML.

### Trening i testy

```bash
uv run python -m unittest discover -s tests -v
uv run flappy-train --seed 42 --population 100 --generations 200 --benchmark --output results/new-run
```

Zależności definiuje `pyproject.toml`, dokładne wersje zamraża `uv.lock`, a `.python-version` wskazuje Python 3.12. Nie ma osobnej instalacji pip ani plików requirements. Komendy uruchamiaj z katalogu `projekt/Flappy-Bird-GP`.

Wyniki w `results/c5/`: **checkpoint.png** do oddania, `initial.gif` i `final.gif` do porównania na tej samej trasie, `winner.gif` dla najlepszego osobnika całego przebiegu, `winner.json`, `history.csv`, `config.json`, `audit.json`, `summary.json`, `C5.md`, opcjonalnie `benchmark.json`. Istniejący niepusty katalog wyników jest chroniony przed nadpisaniem. Kolejny przebieg: `--output results/seed43 --seed 43`.

Szybkie sprawdzenie: `uv run flappy-train --population 20 --generations 10 --output results/smoke`. Taki przebieg nie realizuje pełnego budżetu; faktyczne N i G są na wykresie.

## Zgodność z kartą

- DAG, 5 wejść: wysokość, prędkość, dystans do rury, górna i dolna krawędź prześwitu; wyjście sigmoid >0.5. Wejścia mają skalę areny, prędkość jest ograniczona do [-1,1].
- Geny węzłów z biasem, połączenia z numerami innowacji i flagą aktywności; rejestr dzielenia połączeń wspólny dla przebiegu.
- Dopasowanie po innowacjach; geny rozłączne i nadmiarowe lepszego rodzica; przy remisie losowy rodzic, z preferencją mniejszej liczby aktywnych połączeń. Próby utworzenia cyklu odrzucane.
- Mutacje wag i biasów, dodawanie połączenia i dzielenie aktywnego połączenia. Bias dodatkowo podlega mutacji, aby sieć mogła przesuwać próg reakcji.
- Odległość E/N+D/N+0.4W, próg 3.0, N=1 poniżej 20 genów; turniej k=3 wewnątrz gatunku, jedna elita na gatunek. Pozostałe miejsca losowane proporcjonalnie do średniego fitnessu gatunku, czyli sumy fitnessów po sharingu. Przy zerowych fitnessach równy udział gatunków.
- Limity 20 ukrytych węzłów i 100 wszystkich genów połączeń; niepoprawne dziecko zastępowane kopią rodzica.
- Fitness: średnia liczba przeszkód na 5 stałych trasach 100–104. Test: osobne ziarna 10000–10029, niewykorzystywane w selekcji.
- Plan B z karty: limit 1500 kroków dla każdego epizodu i wariantu. Bez wcześniejszego zatrzymywania po osiągnięciu celu. Przy 100 × 200 dokładnie 20 000 ocen treningowych, w tym populacja początkowa.

## C7

`--mode no-speciation` wyłącza podział na gatunki, zachowując pozostałe operatory (jeden globalny turniej i elita). `--mode random` ocenia niezależne, losowe sieci o zmiennym rozmiarze: start minimalny i 1–80 mutacji bez selekcji. To jawnie ustalony rozkład baseline'u, a nie równomierne próbkowanie wszystkich możliwych grafów.

```bash
for seed in 42 43 44 45 46; do
  for mode in neat no-speciation random; do
    uv run flappy-train --seed "$seed" --mode "$mode" --output "results/${mode}-${seed}"
  done
done
uv run python compare.py results/*/summary.json
```

`compare.py` wypisuje medianę i IQR średnich testowych oraz średni odsetek tras osiągających 20 przeszkód. Pełne porównanie wymaga wszystkich 15 przebiegów. Testy po treningu dodają 30 epizodów na zwycięzcę, poza budżetem treningowym. Audyt i animacje dodają powtórki diagnostyczne; benchmark to osobne 200 ocen, również poza budżetem.

Ziarno steruje inicjalizacją i operatorami, trasy mają osobne stałe ziarna. Czas nie jest deterministyczny, wyniki i historia są. `benchmark.json` mierzy 100 ocen sieci początkowej i 100 ocen sieci rozbudowanej przez 400 prób mutacji; zapisuje jej faktyczny rozmiar i prognozę czasu 15 przebiegów. Do planowania porównać mikrobenchmark z czasem całego treningu i uwzględnić zapas ×3; szybko ginąca sieć może zaniżać prognozę.

Treści uwagi prowadzącego do karty i materiału „Czy moja ewolucja działa?” brak w dostarczonych plikach. Raport nie deklaruje realizacji nieznanej uwagi. Przed zajęciami należy uzupełnić tę informację i obejrzeć animacje. Projekt niczego nie wysyła do aktywności C5.

Ponowny podgląd zapisanego zwycięzcy bez treningu (np. trasa testowa):

```bash
uv run python -m flappy_neat.replay results/c5/winner.json --seed 10000 --output replay-test.gif
```

Opcja `--steps 3000` pozwala dodatkowo zbadać zachowanie poza horyzontem treningowym; nie zmienia zapisanych wyników standardowego testu. Wynik może osiągnąć pułap liczby rur dostępnych w 1500 krokach; plateau lidera należy wtedy interpretować jako nasycenie tej miary.
