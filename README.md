# Simulated Annealing vs Evolutionary Algorithm for the 50-city TSP

Coursework for UFCEL1-15-M AI for Search and Optimisation (Practical Skill
Assessment), UWE Bristol.

The project searches for a short closed route through the 50 cities in
`data/cities.csv` (the Travelling Salesman Problem, TSP) using two algorithms
taught in the module, and compares them:

Stage 1, Simulated Annealing (SA): single-solution search with a random
  start, segment-reversal (2-opt) neighbour, Metropolis acceptance and
  geometric cooling.
Stage 2, Evolutionary Algorithm (EA): population of routes with
  tournament selection, order crossover, swap mutation and elitism.

Both are tested on 10, 20, 30, 40 and 50 cities with 30 seeded runs each, the
same 50,000-evaluation budget, Welch t-tests, and measures of solution quality,
run time, convergence and robustness.

## Headline results (50 cities, 30 runs)

| | Mean distance (sd) | Best | Time per run |
|---|---:|---:|---:|
| Simulated Annealing | 575.75 (6.82) | 559.86 | 0.33 s |
| Evolutionary Algorithm | 730.86 (58.52) | 641.11 | 0.81 s |

SA is significantly better from 30 cities upwards (Welch p < 1e-10, Bonferroni
level 0.01). Distances are in coordinate units. The full table for all sizes is
in `results/summary_by_size.csv`.

## Repository structure

```text
data/cities.csv                     input data (City, X, Y)
src/tsp_search/
    problem.py                      loading, distance matrix, route fitness, neighbour move
    annealing.py                    Stage 1: simulated annealing
    evolutionary.py                 Stage 2: evolutionary algorithm
    experiments.py                  repeated seeded runs, summary table, Welch tests
    plotting.py                     figures
scripts/
    run_tsp.py                      solve the TSP: prints distance, writes route file
    run_tuning.py                   parameter tuning (about 8 minutes)
    run_experiments.py              30-run experiments, tables, figures (about 3 minutes)
notebooks/TSP_Search_and_Optimisation.ipynb   complete runnable analysis
tests/test_tsp_search.py            7 unit tests
results/                            CSV results, best route, tuning files, figures/
report/                             technical report (.docx and .md)
docs/                               requirement checklist, function explanations
video/                              video outline / link to the recorded video
```

## Setup

Requires Python 3.10 or newer.

```bash
git clone <your-repository-url>
cd tsp-search-and-optimisation
python -m venv .venv
source .venv/bin/activate          # Windows: .venv\Scripts\activate
pip install -r requirements.txt
```

## Usage

```bash
python scripts/run_tsp.py                      # SA, best of 30 runs
python scripts/run_tsp.py --algorithm EA --runs 10
python scripts/run_tuning.py                   # optional: repeat the tuning
python scripts/run_experiments.py              # optional: repeat the experiments
jupyter notebook notebooks/TSP_Search_and_Optimisation.ipynb
pytest                                         # run the unit tests
flake8 src scripts tests                       # check PEP8 style
```

`run_tsp.py` reads the CSV file, prints the total distance of the shortest
route (for example `Total distance of the shortest route: 559.8647`) and writes
the city order to `results/best_route.txt`.

## Method summary

Representation: a route is a permutation of city indices, so every city
  is visited exactly once. Fitness is the closed Euclidean route length, to be
  minimised.
Fair comparison: both algorithms stop after 50,000 route evaluations.
Reproducibility: each run uses a recorded seed,
  `202600 + 100 x cities + run`. Seeds are saved in
  `results/experiment_results.csv`.
Tuning: done on 50 cities with 20 runs per setting, using seeds
  different from the final runs (`results/tuning_*.csv`,
  `results/best_params.json`).
Statistics: Welch's t-test per problem size, with a Bonferroni-corrected
  significance level of 0.01.

## Limitations

One dataset; parameters were tuned at 50 cities only and reused at smaller
sizes; the chosen EA tournament size is at the edge of the tested values; best
routes above 10 cities are best-known, not proven optimal; the t-test assumes
roughly normal data.

## Video

[Link to the 10-minute video demonstration](ADD-LINK-HERE)

## Data, licensing and use of generative AI

Data: `data/cities.csv` was supplied by the module for this assessment.
Software: NumPy, pandas, SciPy, Matplotlib, Jupyter, pytest and flake8
  are open-source libraries used under their own licences.
Generative AI:** [WRITE YOUR OWN TRUTHFUL STATEMENT HERE. Name each AI tool
  you used (for example ChatGPT, Claude), what you used it for (for example
  explaining concepts, debugging, code suggestions, grammar checking), and
  state that you understand and can explain all submitted code and that the
  ideas and conclusions are your own. The brief allows this use, provided it is
  declared and the work shows your own understanding.]
