# Assignment 3 — Reasoning in NeSy AI: 4x4 Sudoku with LTN, LBM, and MaxSAT

*[Versão em português](README.md)*

**Course:** Foundations of AI, ICOMP/UFAM
**Team:** Busnassum Mauricio Sambú, Cirus Alexandre Tinga, and Paulo Ricardo Lima de Souza
**Professor:** Edjard Mota — ICOMP/UFAM
**Repository:** https://github.com/Cirting/Trabalho3-sudoku

Status: KB (R1–R5), LTN, LBM, MaxSAT with 3 heuristics, experiments
(30 4x4 boards × 3 seeds), and the bonus items: **extra reasoning strategies**,
**9x9 Sudoku** (`sudoku_9x9/`), and a **report in SBC format**
([relatorio.pdf](docs/relatorio/relatorio.pdf), in Portuguese). The **paper** is available in
[English](paper/paper_en.pdf) and in [Portuguese](paper/paper_pt.pdf). The critical analysis is in
[docs/ANALISE_en.md](docs/ANALISE_en.md) ([Portuguese](docs/ANALISE.md)), and the main results are summarized in
[Results](#results).

---

## What this project is

The course material presents Sudoku as an example of reasoning in
NeSy AI (slides 7–15), shows that an RBM is a generative model (slide 16), and
that LBM extends RBM with logical constraints (slides 18–19).

This project implements and compares **three ways of reasoning** over the
same knowledge base (the rules of Sudoku):

1. **LTN** — reasoning by differentiation (gradient).
2. **LBM** — reasoning by sampling (SA). Since LBM extends an RBM
   (a generative model), it generates solutions.
3. **MaxSAT repair** — symbolic reasoning over the KB: when LTN or
   LBM gets stuck, MaxSAT identifies which clues to relax and
   calls the solver again.

---

## Scope

- 4x4 Sudoku (16 cells, four 2x2 blocks, values 1–4).
- 64 propositional variables x[r,c,k].
- KB with 448 base clauses (+ one unit clause per prefilled cell).

---

## Installation

Requires **Python 3.10 or newer** and **Git**. The main experiments ran on
Linux (Ubuntu on WSL) with Python 3.14 and torch 2.16 CPU; the extra strategies
and the temperature test, on Windows with Python 3.12. We did not test on macOS.

`requirements.txt` installs everything the project uses, including LTN
(the `LTNtorch` package, imported as `ltn`) and `python-sat`.

### Windows (PowerShell)

1. Install [Python](https://www.python.org/downloads/), checking "Add python.exe
   to PATH", and [Git](https://git-scm.com/downloads).
2. Open PowerShell in the folder where you want the project and run:

```powershell
git clone https://github.com/Cirting/Trabalho3-sudoku.git
cd Trabalho3-sudoku
python -m venv .venv
.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
```

If PowerShell blocks `Activate.ps1`, first run this in the same window:

```powershell
Set-ExecutionPolicy -Scope Process -ExecutionPolicy RemoteSigned
```

### macOS (Terminal)

With [Homebrew](https://brew.sh/) installed:

```bash
brew install python git
git clone https://github.com/Cirting/Trabalho3-sudoku.git
cd Trabalho3-sudoku
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
```

### Linux (Ubuntu/Debian)

```bash
sudo apt update
sudo apt install python3 python3-venv git
git clone https://github.com/Cirting/Trabalho3-sudoku.git
cd Trabalho3-sudoku
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
```

### After installing

- With the environment active, `(.venv)` appears at the start of the line, and the
  commands below are the same on all three systems.
- When you open a new terminal, go to the project folder and activate the environment again.
- To redraw the temperature chart, also install matplotlib:
  `python -m pip install matplotlib`.
- In PowerShell, a command split into two lines with `\` must be written on a single line.

---

## Checking the installation (tests)

```bash
python -m pytest -v
```

The suite (KB, LTN, LBM, MaxSAT, experiments, and 9x9) runs real solvers and
takes a few minutes.

---

## Repository structure

```
trabalho3-sudoku/
├── README.md / README_en.md         ← this file, in Portuguese and in English
├── ENUNCIADO.tex / .pdf             ← full assignment statement (in Portuguese)
├── requirements.txt
├── paper/                           ← paper in English and in Portuguese (PDF and .tex)
├── docs/
│   ├── teoria.md / neurosymbolic_resumo.md
│   ├── ANALISE_en.md / ANALISE.md   ← critical analysis, in English and in Portuguese
│   └── relatorio/                   ← report in SBC format, written before the paper
├── sudoku/                          ← 4x4
│   ├── kb.py                        ← clauses R1–R5 (448 + clues)
│   ├── ltn_solver.py                ← LTN (LTNtorch), gradient
│   ├── lbm_solver.py                ← LBM, energy + simulated annealing
│   ├── maxsat_repair.py             ← repair loop, degree/random/greedy heuristics
│   ├── experiments.py               ← benchmark, metrics, tables
│   ├── estrategias.py               ← restarts, propagation, RC2, and hybrid
│   ├── temperatura.py               ← effect of the initial LBM temperature
│   └── boards.py                    ← instance generator/counter (benchmark only)
├── sudoku_9x9/                      ← 9x9 bonus (same algorithms, N=9)
│   ├── kb.py, ltn_solver.py, lbm_solver.py, maxsat_repair.py
│   ├── estrategias.py               ← cell-wise LBM, propagation, and hybrid
│   ├── ablacao.py                   ← where the gain of the cell-wise LBM comes from
│   ├── tabuleiros.py                ← generates the benchmark_9x9_busca.csv set
│   └── experiments.py               ← shortcut to the 9x9 benchmark
├── data/
│   ├── sample_boards.csv            ← 6 provided boards
│   ├── generated_4x4.csv            ← 24 generated boards (seed 2026)
│   ├── benchmark_4x4.csv            ← 6 provided + 24 generated = 10 per difficulty
│   ├── benchmark_4x4_sem_solucao.csv ← 8 boards with no solution (extra strategies)
│   ├── benchmark_9x9.csv            ← 9 generated 9x9 boards (seed 2026)
│   ├── benchmark_9x9_sem_solucao.csv ← the same 9 with one clue changed
│   └── benchmark_9x9_busca.csv      ← 15 boards: 36 clues, 26 clues, and no solution
├── tests/                           ← pytest
└── resultados/                      ← experiment outputs (see below)
    ├── 4x4/                         ← main benchmark
    ├── 9x9/                         ← 9x9 bonus
    ├── estrategias/                 ← extra strategies, 4x4 and 9x9
    └── temperatura/                 ← LBM with initial temperatures from 5 to 50
```

---

## Cross-validation with a SAT solver (optional, recommended)

The `write_cnf` function in `sudoku/kb.py` exports the KB to the
DIMACS CNF format, which any SAT solver can read. This lets you **check the
KB independently**: a board with a solution must return
`SATISFIABLE`, and one without a solution, `UNSATISFIABLE`.

### How to run

**Step 1 — Generate the `.cnf` file from your board**

Open a terminal at the project root and run:

```bash
python -c "
from sudoku.kb import build_kb, write_cnf
board = [[1,0,0,0],[0,0,4,0],[0,3,0,0],[0,0,0,2]]
kb = build_kb(board)
write_cnf(kb, 'sudoku.cnf')
print(f'KB generated with {len(kb)} clauses')
"
```

This creates the `sudoku.cnf` file at the project root.

**Step 2 — Choose the SAT solver**

`python-sat` comes with `requirements.txt` and works on all three systems. If you
prefer the Minisat program:

On macOS (with Homebrew):

```bash
brew install minisat
```

On Linux (Ubuntu/Debian):

```bash
sudo apt install minisat
```

**Step 3 — Run the solver on the `.cnf` file**

With Minisat:

```bash
minisat sudoku.cnf result.txt
```

Expected output:

```
SATISFIABLE
```

Or, with `python-sat`:

```bash
python -c "
from pysat.solvers import Minisat22
with open('sudoku.cnf') as f:
    lines = [l for l in f if not l.startswith('p') and not l.startswith('c')]
with Minisat22(bootstrap_with=[[int(x) for x in l.split()[:-1]] for l in lines]) as s:
    print('SATISFIABLE' if s.solve() else 'UNSATISFIABLE')
"
```

### Reading the result

| Answer | Meaning |
|---|---|
| `SATISFIABLE` | there is an assignment that respects the rules and the clues |
| `UNSATISFIABLE` | the board has no solution (like those with indices 2 and 4 in the benchmark) or there is an error in the KB |

---

## Running the experiments

From the project root:

```bash
# 4x4: 30 boards, 3 seeds, and 8 configurations per board and seed
python -m sudoku.experiments --benchmark data/benchmark_4x4.csv --out resultados/4x4/results.csv \
    --seeds 0 1 2 --timeout 120 --workers 3

# only the 6 provided boards
python -m sudoku.experiments --benchmark data/sample_boards.csv --out resultados/4x4/results_sample.csv

# reproduce the 9x9 bonus (seed 0, 60 s timeout)
python -m sudoku_9x9.experiments --workers 4 --timeout 60

# 9x9 with cell-wise LBM, propagation, and hybrid (3 seeds, ~25 min with 12 processes)
python -m sudoku_9x9.estrategias --workers 4

# 9x9: LBM proposal, temperature, and steps, one factor at a time
python -m sudoku_9x9.ablacao --workers 4
# (re)generate the 15 9x9 boards that are independent of the benchmark
python -m sudoku_9x9.tabuleiros

# LBM with five initial temperatures, compared with LTN
python -m sudoku.temperatura

# extra strategies: restarts, unit propagation, RC2, and hybrid
python -m sudoku.estrategias --workers 4
# only the repair on the 8 boards with no solution
python -m sudoku.estrategias --workers 4 --so-reparo

# rebuild the tables from an existing results.csv, without running solvers
python -m sudoku.experiments --out resultados/4x4/results.csv --summarize-only

# (re)generate instances / count the solutions of a CSV
python -m sudoku.boards --n 4 --per-difficulty 8 --seed 2026 --out data/generated_4x4.csv
python -m sudoku.boards --count data/benchmark_4x4.csv
```

Each run takes place in an isolated worker process with a **real timeout**
(the process is terminated). The one-time torch warm-up (~10 s, importing
`torch._dynamo`) happens beforehand and is not part of the measured time. `--workers`
runs N processes in parallel, each with 1 torch thread.

Generated files (prefix = `--out`). The `results.*` files are in `resultados/4x4/`,
the `results_9x9.*` files in `resultados/9x9/`, with the same suffixes, and those of the
extra strategies in `resultados/estrategias/`:

| File | Content |
|---|---|
| `results.csv` | one row per run: method, heuristic, seed, status, outcome, time, iterations, violations (total and per rule R1–R5), repairs, clue preservation, final board |
| `results.summary.csv` | means, (sample) variances, and rates by method × difficulty |
| `results.summary_heuristics.csv` | the same by method × heuristic × difficulty |
| `results.outcomes.csv` | outcomes: solved with the original clues × with relaxed clues × not solved × timeout |
| `results.pairwise*.csv` | LTN × LBM pair by pair (same board and seed): identical solution, differing cells, which was faster, agreement |
| `results.stability.csv` | variation across seeds per board |
| `results.rule_profile.csv` | rules violated in the runs that fail |
| `results.histories.json` | MaxSAT history (violations, reset cells) of all runs |
| `results.repair_traces.json` | complete repair cases with the full LTN/LBM trace |
| `results_estrategias.csv` / `.json` | extra strategies on the 30 boards; violations before extraction and generation from the empty board |
| `results_estrategias_reparo.csv` | heuristics and hybrid on the 8 boards with no solution |
| `results_9x9_estrategias.csv` | 9x9 strategies on the three sets of boards |
| `results_9x9_ablacao.csv` | 9x9 LBM with each combination of proposal, temperature, and steps |
| `temperatura/results_temperatura.csv` / `.summary.csv` | LTN × LBM with initial temperatures from 5 to 50 (`python -m sudoku.temperatura`) |

`iterations` uses different units: Adam epochs for LTN and Metropolis
steps for LBM (`iteration_unit` column in the summaries).

## Results

| Method | 4×4 runs | Solved with original clues | Solved after relaxation | Total solved |
|---|---:|---:|---:|---:|
| LTN | 90 | 68 | 0 | 68 |
| LBM | 90 | 84 | 0 | 84 |
| LTN + MaxSAT | 270 | 216 | 37 | 253 |
| LBM + MaxSAT | 270 | 252 | 18 | 270 |

Extra strategies, in a separate experiment with the same boards and seeds
(84 solvable runs and 6 unsolvable ones):

| Strategy | Solvable, original clues | Unsolvable, rules satisfied |
|---|---:|---:|
| LTN (original configuration) | 68 of 84 | 0 of 6 |
| LTN with restarts | 81 of 84 | 0 of 6 |
| LTN with p-mean and restarts | 84 of 84 | 0 of 6 |
| Hybrid (propagation + LTN with restarts or LBM + RC2) | 84 of 84 | 6 of 6 |

The 9×9 bonus recorded 16 solutions with the original clues in 72 runs.
Two runs ended with violations and 54 reached the 60-second limit.
In a later experiment with 3 seeds (27 runs per method), the original LTN
solved 8, the original LBM 5, the cell-wise LBM 25, and the hybrid 27. On five
boards with only 26 clues (15 runs), propagation alone solved 12,
the cell-wise LBM 9, and the hybrid 15.

In a separate 4×4 test, lowering the initial LBM temperature from 50 to 10 reduced
the median from 7,106 to 1,174 steps, with 83 of the 84 runs solved; with 5,
67 were solved.
Details are in the [4×4 summary](resultados/4x4/results.summary.csv), the
[9×9 summary](resultados/9x9/results_9x9.summary.csv), and the [paper](paper/paper_en.pdf).
