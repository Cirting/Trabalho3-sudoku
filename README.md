# Trabalho 3 — Raciocínio em NeSy AI: Sudoku 4x4 com LTN, LBM e MaxSAT

> **English:** this project compares three ways of reasoning (LTN, LBM, and MaxSAT repair) on 4x4 Sudoku.
> Read the [full analysis in English](docs/ANALISE_en.md), the [paper](paper/paper_en.pdf), or the
> [README in English](README_en.md), which includes the installation steps.

**Disciplina:** Fundamentos de IA, ICOMP/UFAM
**Equipe:** Busnassum Mauricio Sambú, Cirus Alexandre Tinga e Paulo Ricardo Lima de Souza
**Professor:** Edjard Mota — ICOMP/UFAM
**Repositório:** https://github.com/Cirting/Trabalho3-sudoku

Status: KB (R1–R5), LTN, LBM, MaxSAT com 3 heurísticas, experimentos
(30 tabuleiros 4x4 × 3 seeds) e os bônus: **estratégias extras de raciocínio**,
**Sudoku 9x9** (`sudoku_9x9/`) e **relatório no formato SBC**
([relatorio.pdf](docs/relatorio/relatorio.pdf)). O **artigo** está em
[português](paper/paper_pt.pdf) e em [inglês](paper/paper_en.pdf). Análise crítica em
[docs/ANALISE.md](docs/ANALISE.md); resultados resumidos em
[Resultados](#resultados).

---

## O que é este trabalho

O material da disciplina apresenta o Sudoku como exemplo de raciocínio em
NeSy AI (slides 7–15), mostra que RBM é um modelo generativo (slide 16) e
que LBM estende RBM com restrições lógicas (slides 18–19).

O trabalho implementa e compara **três formas de raciocinar** sobre a
mesma base de conhecimento (as regras do Sudoku):

1. **LTN** — raciocínio por diferenciação (gradiente).
2. **LBM** — raciocínio por amostragem (SA). Como LBM estende um RBM
   (modelo generativo), ele gera soluções.
3. **MaxSAT repair** — raciocínio simbólico sobre a KB: quando LTN ou
   LBM ficam presos, o MaxSAT identifica quais pistas relaxar e
   re-invoca o solver.

---

## Escopo

- Sudoku 4x4 (16 células, 4 blocos 2x2, valores 1–4).
- 64 variáveis proposicionais x[r,c,k].
- KB com 448 cláusulas base (+ uma unitária por célula pré-preenchida).

---

## Instalação

Precisa do **Python 3.10 ou mais novo** e do **Git**. Os experimentos principais
rodaram no Linux (Ubuntu no WSL) com Python 3.14 e torch 2.16 CPU; as estratégias
extras e o teste de temperatura, no Windows com Python 3.12. No macOS não testamos.

O `requirements.txt` instala tudo o que o projeto usa, inclusive o LTN
(pacote `LTNtorch`, importado como `ltn`) e o `python-sat`.

### Windows (PowerShell)

1. Instale o [Python](https://www.python.org/downloads/), marcando "Add python.exe
   to PATH", e o [Git](https://git-scm.com/downloads).
2. Abra o PowerShell na pasta em que quer o projeto e rode:

```powershell
git clone https://github.com/Cirting/Trabalho3-sudoku.git
cd Trabalho3-sudoku
python -m venv .venv
.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
```

Se o PowerShell bloquear o `Activate.ps1`, rode antes, na mesma janela:

```powershell
Set-ExecutionPolicy -Scope Process -ExecutionPolicy RemoteSigned
```

### macOS (Terminal)

Com o [Homebrew](https://brew.sh/) instalado:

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

### Depois de instalar

- Com o ambiente ativado, aparece `(.venv)` no começo da linha, e os comandos
  abaixo são iguais nos três sistemas.
- Ao abrir um terminal novo, entre na pasta do projeto e ative o ambiente de novo.
- Para refazer o gráfico das temperaturas, instale também o matplotlib:
  `python -m pip install matplotlib`.
- No PowerShell, um comando dividido em duas linhas com `\` deve ser escrito em uma só.

---

## Verificação da instalação (testes)

```bash
python -m pytest -v
```

A suíte (KB, LTN, LBM, MaxSAT, experimentos e 9x9) roda solvers reais e
leva alguns minutos.

---

## Estrutura do repositório

```
trabalho3-sudoku/
├── README.md / README_en.md         ← este arquivo, em português e em inglês
├── ENUNCIADO.tex / .pdf             ← enunciado completo
├── requirements.txt
├── paper/                           ← artigo em português e em inglês (PDF e .tex)
├── docs/
│   ├── teoria.md / neurosymbolic_resumo.md
│   ├── ANALISE.md / ANALISE_en.md   ← análise crítica, em português e em inglês
│   └── relatorio/                   ← relatório no formato SBC, anterior ao artigo
├── sudoku/                          ← 4x4
│   ├── kb.py                        ← cláusulas R1–R5 (448 + pistas)
│   ├── ltn_solver.py                ← LTN (LTNtorch), gradiente
│   ├── lbm_solver.py                ← LBM, energia + simulated annealing
│   ├── maxsat_repair.py             ← laço de reparo, heurísticas degree/random/greedy
│   ├── experiments.py               ← benchmark, métricas, tabelas
│   ├── estrategias.py               ← reinícios, propagação, RC2 e híbrido
│   ├── temperatura.py               ← efeito da temperatura inicial do LBM
│   └── boards.py                    ← gerador/contador de instâncias (só p/ benchmark)
├── sudoku_9x9/                      ← bônus 9x9 (mesmos algoritmos, N=9)
│   ├── kb.py, ltn_solver.py, lbm_solver.py, maxsat_repair.py
│   ├── estrategias.py               ← LBM por célula, propagação e híbrido
│   ├── ablacao.py                   ← de onde vem o ganho do LBM por célula
│   ├── tabuleiros.py                ← gera o conjunto benchmark_9x9_busca.csv
│   └── experiments.py               ← atalho para o benchmark 9x9
├── data/
│   ├── sample_boards.csv            ← 6 tabuleiros fornecidos
│   ├── generated_4x4.csv            ← 24 tabuleiros gerados (seed 2026)
│   ├── benchmark_4x4.csv            ← 6 fornecidos + 24 gerados = 10 por dificuldade
│   ├── benchmark_4x4_sem_solucao.csv ← 8 tabuleiros sem solução (estratégias extras)
│   ├── benchmark_9x9.csv            ← 9 tabuleiros 9x9 gerados (seed 2026)
│   ├── benchmark_9x9_sem_solucao.csv ← os 9 anteriores com uma pista trocada
│   └── benchmark_9x9_busca.csv      ← 15 tabuleiros: 36 pistas, 26 pistas e sem solução
├── tests/                           ← pytest
└── resultados/                      ← saídas dos experimentos (ver abaixo)
    ├── 4x4/                         ← benchmark principal
    ├── 9x9/                         ← bônus 9x9
    ├── estrategias/                 ← estratégias extras, 4x4 e 9x9
    └── temperatura/                 ← LBM com temperaturas iniciais de 5 a 50
```

---

## Validação cruzada com SAT solver (opcional, recomendado)

A função `write_cnf` em `sudoku/kb.py` exporta a KB para o formato
DIMACS CNF, que qualquer SAT solver entende. Isso serve para **conferir a
KB de forma independente**: um tabuleiro com solução deve dar
`SATISFIABLE`, e um sem solução, `UNSATISFIABLE`.

### Como rodar

**Passo 1 — Gerar o arquivo `.cnf` a partir do seu tabuleiro**

Abra o terminal na raiz do projeto e execute:

```bash
python -c "
from sudoku.kb import build_kb, write_cnf
board = [[1,0,0,0],[0,0,4,0],[0,3,0,0],[0,0,0,2]]
kb = build_kb(board)
write_cnf(kb, 'sudoku.cnf')
print(f'KB gerada com {len(kb)} cláusulas')
"
```

Isso cria o arquivo `sudoku.cnf` na raiz do projeto.

**Passo 2 — Escolher o SAT solver**

O `python-sat` já vem com o `requirements.txt` e funciona nos três sistemas. Se
preferir o programa Minisat:

No macOS (via Homebrew):

```bash
brew install minisat
```

No Linux (Ubuntu/Debian):

```bash
sudo apt install minisat
```

**Passo 3 — Rodar o solver no arquivo `.cnf`**

Com Minisat:

```bash
minisat sudoku.cnf resultado.txt
```

Saída esperada:

```
SATISFIABLE
```

Ou, se usar `python-sat`:

```bash
python -c "
from pysat.solvers import Minisat22
with open('sudoku.cnf') as f:
    lines = [l for l in f if not l.startswith('p') and not l.startswith('c')]
with Minisat22(bootstrap_with=[[int(x) for x in l.split()[:-1]] for l in lines]) as s:
    print('SATISFIABLE' if s.solve() else 'UNSATISFIABLE')
"
```

### Interpretando o resultado

| Resposta | Significado |
|---|---|
| `SATISFIABLE` | existe um preenchimento que respeita as regras e as pistas |
| `UNSATISFIABLE` | o tabuleiro não tem solução (como os de índices 2 e 4 do benchmark) ou há erro na KB |

---

## Como rodar os experimentos

A partir da raiz do projeto:

```bash
# 4x4: 30 tabuleiros, 3 seeds e 8 configurações por tabuleiro e seed
python -m sudoku.experiments --benchmark data/benchmark_4x4.csv --out resultados/4x4/results.csv \
    --seeds 0 1 2 --timeout 120 --workers 3

# só os 6 tabuleiros fornecidos
python -m sudoku.experiments --benchmark data/sample_boards.csv --out resultados/4x4/results_sample.csv

# reproduzir o bônus 9x9 (seed 0, timeout 60 s)
python -m sudoku_9x9.experiments --workers 4 --timeout 60

# 9x9 com LBM por célula, propagação e híbrido (3 seeds, ~25 min com 12 processos)
python -m sudoku_9x9.estrategias --workers 4

# 9x9: proposta, temperatura e passos do LBM, um fator de cada vez
python -m sudoku_9x9.ablacao --workers 4
# (re)gerar os 15 tabuleiros 9x9 independentes do benchmark
python -m sudoku_9x9.tabuleiros

# LBM com cinco temperaturas iniciais, comparado ao LTN
python -m sudoku.temperatura

# estratégias extras: reinícios, propagação unitária, RC2 e híbrido
python -m sudoku.estrategias --workers 4
# só o reparo nos 8 tabuleiros sem solução
python -m sudoku.estrategias --workers 4 --so-reparo

# refazer as tabelas a partir de um results.csv existente, sem rodar solvers
python -m sudoku.experiments --out resultados/4x4/results.csv --summarize-only

# (re)gerar instâncias / contar soluções de um CSV
python -m sudoku.boards --n 4 --per-difficulty 8 --seed 2026 --out data/generated_4x4.csv
python -m sudoku.boards --count data/benchmark_4x4.csv
```

Cada execução roda num processo trabalhador isolado com **timeout real**
(o processo é encerrado). O aquecimento único do torch (~10 s, importação
de `torch._dynamo`) acontece antes e não entra no tempo medido. `--workers`
roda N processos em paralelo, cada um com 1 thread do torch.

Arquivos gerados (prefixo = `--out`). Os `results.*` ficam em `resultados/4x4/`,
os `results_9x9.*` em `resultados/9x9/`, com os mesmos sufixos, e os das
estratégias extras em `resultados/estrategias/`:

| Arquivo | Conteúdo |
|---|---|
| `results.csv` | uma linha por execução: método, heurística, seed, status, desfecho, tempo, iterações, violações (total e por regra R1–R5), reparos, preservação das pistas, tabuleiro final |
| `results.summary.csv` | médias, variâncias (amostrais) e taxas por método × dificuldade |
| `results.summary_heuristics.csv` | idem por método × heurística × dificuldade |
| `results.outcomes.csv` | desfechos: resolvido com as pistas originais × com pistas relaxadas × não resolvido × timeout |
| `results.pairwise*.csv` | LTN × LBM par a par (mesmo tabuleiro e seed): solução idêntica, células diferentes, quem foi mais rápido, concordância |
| `results.stability.csv` | variação entre seeds por tabuleiro |
| `results.rule_profile.csv` | regras violadas nas execuções que falham |
| `results.histories.json` | histórico MaxSAT (violações, células resetadas) de todas as execuções |
| `results.repair_traces.json` | casos completos de reparo com o trace integral do LTN/LBM |
| `results_estrategias.csv` / `.json` | estratégias extras nos 30 tabuleiros; violações antes da extração e geração a partir do vazio |
| `results_estrategias_reparo.csv` | heurísticas e híbrido nos 8 tabuleiros sem solução |
| `results_9x9_estrategias.csv` | estratégias do 9x9 nos três conjuntos de tabuleiros |
| `results_9x9_ablacao.csv` | LBM 9x9 com cada combinação de proposta, temperatura e passos |
| `temperatura/results_temperatura.csv` / `.summary.csv` | LTN × LBM com temperaturas iniciais de 5 a 50 (`python -m sudoku.temperatura`) |

`iterations` soma unidades diferentes: épocas do Adam no LTN e passos de
Metropolis no LBM (coluna `iteration_unit` nos resumos).

## Resultados

| Método | Execuções 4×4 | Soluções com pistas originais | Soluções após relaxamento | Total resolvido |
|---|---:|---:|---:|---:|
| LTN | 90 | 68 | 0 | 68 |
| LBM | 90 | 84 | 0 | 84 |
| LTN + MaxSAT | 270 | 216 | 37 | 253 |
| LBM + MaxSAT | 270 | 252 | 18 | 270 |

Estratégias extras, em experimento separado com os mesmos tabuleiros e seeds
(84 execuções com solução e 6 sem):

| Estratégia | Com solução, pistas originais | Sem solução, regras satisfeitas |
|---|---:|---:|
| LTN (configuração original) | 68 de 84 | 0 de 6 |
| LTN com reinícios | 81 de 84 | 0 de 6 |
| LTN com média-p e reinícios | 84 de 84 | 0 de 6 |
| Híbrido (propagação + LTN com reinícios ou LBM + RC2) | 84 de 84 | 6 de 6 |

O bônus 9×9 registrou 16 soluções com as pistas originais em 72 execuções.
Duas execuções terminaram com violações e 54 atingiram o limite de 60 segundos.
Em experimento posterior, com 3 seeds (27 execuções por método), o LTN original
resolveu 8, o LBM original 5, o LBM por célula 25 e o híbrido 27. Em cinco
tabuleiros com apenas 26 pistas (15 execuções), a propagação sozinha resolveu 12,
o LBM por célula 9 e o híbrido 15.

Em teste à parte no 4×4, baixar a temperatura inicial do LBM de 50 para 10 reduziu
a mediana de 7.106 para 1.174 passos, com 83 das 84 execuções resolvidas; com 5,
foram 67.
Os detalhes estão no [resumo 4×4](resultados/4x4/results.summary.csv), no
[resumo 9×9](resultados/9x9/results_9x9.summary.csv) e no [artigo](paper/paper_pt.pdf).
