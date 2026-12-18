"""De onde vem o ganho do LBM por célula no 9x9: proposta, temperatura ou passos.

Parte do LBM original e muda um fator de cada vez, nos nove tabuleiros do
benchmark e nos dez de solução única de data/benchmark_9x9_busca.csv. A
proposta por bits com 10 x 2 milhões de passos não foi incluída, pelo custo.

Uso:  python -m sudoku_9x9.ablacao --workers 4
Saída: resultados/estrategias/results_9x9_ablacao.csv
"""
from __future__ import annotations
import argparse
import time
from concurrent.futures import ProcessPoolExecutor

from sudoku.boards import read_csv
from sudoku.maxsat_repair import count_violations
from .estrategias import lbm_por_celula
from .kb import build_kb
from .lbm_solver import LogicalBoltzmannMachine

# (proposta, temperatura inicial, temperatura final, tentativas, passos)
CONFIGS = [
    ("bits", 50.0, 0.5, 3, 100_000),         # LBM original
    ("bits", 10.0, 2.5, 3, 100_000),
    ("celula", 50.0, 0.5, 3, 100_000),
    ("celula", 10.0, 2.5, 3, 100_000),
    ("celula", 50.0, 0.5, 10, 2_000_000),
    ("celula", 10.0, 2.5, 10, 2_000_000),    # LBM por célula
]


class LBMTemperatura(LogicalBoltzmannMachine):
    """LBM original, com outras temperaturas."""

    def __init__(self, clauses, tau_init, tau_final):
        super().__init__(clauses)
        self.taus = {"tau_init": tau_init, "tau_final": tau_final}

    def sample(self, *args, **kwargs):
        return super().sample(*args, **{**kwargs, **self.taus})


def executar(tarefa):
    (proposta, t0, t1, tentativas, passos), conjunto, idx, board, seed = tarefa
    ini = time.perf_counter()
    if proposta == "bits":
        res = LBMTemperatura(build_kb(board), t0, t1).solve(
            board, n_restarts=tentativas, n_steps=passos, seed=seed)
    else:
        res = lbm_por_celula(board, seed, tentativas, passos, t0, t1)
    return {"proposta": proposta, "tau_init": t0, "tau_final": t1, "tentativas": tentativas,
            "passos_max": passos, "conjunto": conjunto, "board_idx": idx, "seed": seed,
            "resolvido": count_violations(res["board"], build_kb(board)) == 0,
            "passos": res["steps"], "tempo": time.perf_counter() - ini}


def main(argv=None):
    import pandas as pd
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2])
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--out", default="resultados/estrategias/results_9x9_ablacao.csv")
    a = ap.parse_args(argv)
    nomes = {"easy": "36 pistas", "medium": "26 pistas"}
    boards = [("benchmark", i, x["board"]) for i, x in enumerate(read_csv("data/benchmark_9x9.csv"))]
    boards += [(nomes[x["difficulty"]], i, x["board"])
               for i, x in enumerate(read_csv("data/benchmark_9x9_busca.csv")) if x["difficulty"] in nomes]
    tarefas = [(cfg, conj, i, b, s) for cfg in CONFIGS for conj, i, b in boards for s in a.seeds]
    with ProcessPoolExecutor(a.workers) as ex:
        df = pd.DataFrame(ex.map(executar, tarefas))
    df.to_csv(a.out, index=False)
    print(df.pivot_table(index=["proposta", "tau_init", "tau_final", "tentativas", "passos_max"],
                         columns="conjunto", values="resolvido", aggfunc="sum", sort=False).to_string())


if __name__ == "__main__":
    main()
