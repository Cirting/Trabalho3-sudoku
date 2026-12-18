"""Estratégias para o Sudoku 9x9: LBM por célula, propagação unitária e híbrido.

LBM por célula: mesma energia E(x) = lambda * (cláusulas violadas) e mesma
regra de Metropolis, mas cada proposta troca o número de uma célula livre
inteira (apaga um bit e liga outro). R1 vale sempre, e a busca não precisa
passar por estados com célula vazia ou com dois números. A variação de energia
sai de contadores por linha, coluna e bloco, sem percorrer as cláusulas.

Conjuntos de tabuleiros:
  com_solucao  os nove de data/benchmark_9x9.csv
  sem_solucao  os mesmos nove, com uma pista trocada para ficarem insolúveis
  busca        data/benchmark_9x9_busca.csv: cinco com 36 pistas (easy) e cinco
               com 26 (medium), de solução única, e cinco sem solução (hard).
               Nos de 26 pistas a propagação nem sempre basta.

Uso:  python -m sudoku_9x9.estrategias --workers 4     (requer python-sat)
Saída: resultados/estrategias/results_9x9_estrategias.csv e data/benchmark_9x9_sem_solucao.csv
"""
from __future__ import annotations
import argparse
import copy
import json
import math
import os
import random
import time
from concurrent.futures import ProcessPoolExecutor

from sudoku.boards import count_solutions, read_csv
from sudoku.maxsat_repair import count_violations
from .kb import BLOCK, N, build_kb, var_index

VAZIO = [[0] * N for _ in range(N)]
# Cláusulas violadas num grupo em que um número aparece n vezes:
# 1 se n = 0 ("pelo menos um"); n(n-1)/2 se n >= 1 ("no máximo um").
CUSTO = [1] + [n * (n - 1) // 2 for n in range(1, N * N + 1)]
SOMAR = [CUSTO[n + 1] - CUSTO[n] for n in range(N * N)]
TIRAR = [0] + [CUSTO[n - 1] - CUSTO[n] for n in range(1, N * N + 1)]


def lbm_por_celula(board, seed=0, n_restarts=10, n_steps=2_000_000,
                   tau_init=10.0, tau_final=2.5, lam=10.0):
    """SA sobre a energia da LBM com troca do número da célula inteira."""
    rng = random.Random(seed)
    rand, exp = rng.random, math.exp
    livres = [(r, c) for r in range(N) for c in range(N) if not board[r][c]]
    melhor, melhor_viol, total, trace = None, float("inf"), 0, []
    for tentativa in range(n_restarts):
        g = [[v or rng.randint(1, N) for v in linha] for linha in board]
        # cont[grupo][número]: grupos 0-8 linhas, 9-17 colunas, 18-26 blocos
        cont = [[0] * (N + 1) for _ in range(3 * N)]
        for r in range(N):
            for c in range(N):
                for i in (r, N + c, 2 * N + r // BLOCK * BLOCK + c // BLOCK):
                    cont[i][g[r][c]] += 1
        viol = sum(CUSTO[n] for grupo in cont for n in grupo[1:])
        celulas = [(r, c, cont[r], cont[N + c], cont[2 * N + r // BLOCK * BLOCK + c // BLOCK])
                   for r, c in livres]
        if viol < melhor_viol:
            melhor, melhor_viol = [l[:] for l in g], viol
        tau, rho, m = tau_init, (tau_final / tau_init) ** (1 / max(1, n_steps)), len(celulas)
        inicial = viol
        for passo in range(1, n_steps + 1):
            if not viol or not m:
                break
            r, c, A, B, C = celulas[int(rand() * m)]
            a = g[r][c]
            b = int(rand() * (N - 1)) + 1
            if b >= a:
                b += 1
            d = (TIRAR[A[a]] + TIRAR[B[a]] + TIRAR[C[a]]
                 + SOMAR[A[b]] + SOMAR[B[b]] + SOMAR[C[b]])
            if d <= 0 or rand() < exp(-lam * d / tau):
                g[r][c] = b
                A[a] -= 1; B[a] -= 1; C[a] -= 1
                A[b] += 1; B[b] += 1; C[b] += 1
                viol += d
                if viol < melhor_viol:
                    melhor, melhor_viol = [l[:] for l in g], viol
            tau *= rho
            total += 1
        trace.append({"tentativa": tentativa, "E_inicial": lam * inicial, "E_final": lam * viol})
        if melhor_viol == 0:
            break
    return {"board": melhor, "n_viol": melhor_viol, "steps": total, "trace": trace}


def _dimacs(clauses):
    return [[s * var_index(r, c, k) for r, c, k, s in cl] for cl in clauses]


def propagar(board):
    """Propagação unitária (DPLL) com fila. Retorna (tabuleiro, conflito)."""
    clauses = _dimacs(build_kb(board))
    ocorre = {}
    for i, cl in enumerate(clauses):
        for l in cl:
            ocorre.setdefault(l, []).append(i)
    livres, satisfeita = [len(cl) for cl in clauses], [False] * len(clauses)
    valor, fila = {}, [cl[0] for cl in clauses if len(cl) == 1]
    while fila:
        l = fila.pop()
        if abs(l) in valor:
            if valor[abs(l)] != (l > 0):
                return copy.deepcopy(board), True
            continue
        valor[abs(l)] = l > 0
        for i in ocorre.get(l, ()):
            satisfeita[i] = True
        for i in ocorre.get(-l, ()):
            livres[i] -= 1
            if satisfeita[i]:
                continue
            if livres[i] == 0:
                return copy.deepcopy(board), True
            if livres[i] == 1:
                fila += [q for q in clauses[i] if abs(q) not in valor]
    out = copy.deepcopy(board)
    for r in range(N):
        for c in range(N):
            for k in range(N):
                if valor.get(var_index(r + 1, c + 1, k + 1)):
                    out[r][c] = k + 1
    return out, False


def relaxamento_minimo(board):
    """MaxSAT parcial exato (RC2): menor conjunto de pistas a soltar."""
    from pysat.examples.rc2 import RC2
    from pysat.formula import WCNF
    wcnf = WCNF()
    for cl in _dimacs(build_kb(VAZIO)):
        wcnf.append(cl)
    pistas = [(r, c) for r in range(N) for c in range(N) if board[r][c]]
    for r, c in pistas:
        wcnf.append([var_index(r + 1, c + 1, board[r][c])], weight=1)
    with RC2(wcnf) as rc2:
        modelo = set(rc2.compute())
    return [(r, c) for r, c in pistas
            if var_index(r + 1, c + 1, board[r][c]) not in modelo]


def hibrido(board, seed=0):
    """Propaga, chama a LBM por célula se sobrar vazio e relaxa só se preciso."""
    ativo, relaxadas = copy.deepcopy(board), []
    for _ in range(2):
        saida, conflito = propagar(ativo)
        if not conflito:
            if not all(all(l) for l in saida):
                saida = lbm_por_celula(saida, seed)["board"]
            if count_violations(saida, build_kb(ativo)) == 0:
                break
        if relaxadas:
            break
        relaxadas = relaxamento_minimo(ativo)
        if not relaxadas:            # há solução: o solver travou, não relaxa
            break
        for r, c in relaxadas:
            ativo[r][c] = 0
    return saida, relaxadas


def gerar_sem_solucao(board, rng):
    """Troca uma pista de um tabuleiro por outra que o torna insolúvel sem
    repetir número à vista em linha, coluna ou bloco."""
    pistas = [(r, c) for r in range(N) for c in range(N) if board[r][c]]
    while True:
        (r, c), k = rng.choice(pistas), rng.randint(1, N)
        novo = [l[:] for l in board]
        novo[r][c] = 0
        r0, c0 = r // BLOCK * BLOCK, c // BLOCK * BLOCK
        vistos = {*novo[r], *(novo[i][c] for i in range(N)),
                  *(novo[i][j] for i in range(r0, r0 + BLOCK) for j in range(c0, c0 + BLOCK))}
        if k == board[r][c] or k in vistos:
            continue
        novo[r][c] = k
        if count_solutions(novo) == 0:
            return novo


# Experimento --------------------------------------------------------------
def _lbm_original(board, seed):
    from .lbm_solver import LogicalBoltzmannMachine
    return LogicalBoltzmannMachine(build_kb(board)).solve(board, seed=seed)["board"]


def _ltn(board, seed, media_p=False):
    """LTN original (2000 épocas) ou com média-p e 4 tentativas de 500."""
    import ltn as lib
    from . import ltn_solver as m
    if not media_p:
        return m.solve(board, seed=seed)["board"]
    original = m.ltn.Exists
    m.ltn.Exists = lib.Quantifier(lib.fuzzy_ops.AggregPMean(p=2), quantifier="e")
    try:
        for t in range(4):
            res = m.solve(board, max_iter=500, seed=seed + 1000 * t)
            if res["converged"]:
                break
        return res["board"]
    finally:
        m.ltn.Exists = original


def _executar(tarefa):
    import torch
    torch.set_num_threads(1)
    metodo, conjunto, idx, nivel, board, seed = tarefa
    ini, relaxadas = time.perf_counter(), 0
    if metodo == "ltn":
        saida = _ltn(board, seed)
    elif metodo == "ltn_media_p_reinicios":
        saida = _ltn(board, seed, media_p=True)
    elif metodo == "lbm":
        saida = _lbm_original(board, seed)
    elif metodo == "lbm_por_celula":
        saida = lbm_por_celula(board, seed)["board"]
    elif metodo == "lbm_por_celula+degree":
        from .maxsat_repair import repair
        res = repair(board, lambda b: lbm_por_celula(b, seed), heuristic="degree",
                     seed=seed, verbose=False)
        saida, relaxadas = res["board"], res["n_repairs"]
    elif metodo == "propagacao":
        saida, _ = propagar(board)
    else:
        saida, rel = hibrido(board, seed)
        relaxadas = len(rel)
    tempo = time.perf_counter() - ini
    return {"metodo": metodo, "conjunto": conjunto, "board_idx": idx, "difficulty": nivel,
            "seed": seed, "regras_ok": count_violations(saida, build_kb(VAZIO)) == 0,
            "original_ok": count_violations(saida, build_kb(board)) == 0,
            "pistas_relaxadas": relaxadas, "tempo": tempo, "board": json.dumps(saida)}


SOLVERS = ["ltn", "ltn_media_p_reinicios", "lbm", "lbm_por_celula"]
COMPLETOS = ["lbm_por_celula+degree", "propagacao", "hibrido"]


def main(argv=None):
    import pandas as pd
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2])
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--out", default="resultados/estrategias/results_9x9_estrategias.csv")
    ap.add_argument("--conjuntos", nargs="+", default=["com_solucao", "sem_solucao", "busca"],
                    help="conjuntos a rodar; os demais são mantidos do --out existente")
    a = ap.parse_args(argv)
    com = read_csv("data/benchmark_9x9.csv")
    rng = random.Random(2026)
    sem = [{"board": gerar_sem_solucao(x["board"], rng), "difficulty": x["difficulty"]} for x in com]
    with open("data/benchmark_9x9_sem_solucao.csv", "w", newline="", encoding="utf-8") as f:
        for x in sem:
            f.write(",".join(str(v) for l in x["board"] for v in l) + "," + x["difficulty"] + "\n")
    tarefas = [(m, "com_solucao", i, x["difficulty"], x["board"], s)
               for m in SOLVERS + COMPLETOS for i, x in enumerate(com) for s in a.seeds]
    tarefas += [(m, "sem_solucao", i, x["difficulty"], x["board"], s)
                for m in COMPLETOS for i, x in enumerate(sem) for s in a.seeds]
    busca = read_csv("data/benchmark_9x9_busca.csv")
    tarefas += [(m, "busca", i, x["difficulty"], x["board"], s)
                for m in SOLVERS + COMPLETOS for i, x in enumerate(busca) for s in a.seeds
                if m in COMPLETOS or x["difficulty"] != "hard"]
    tarefas = [t for t in tarefas if t[1] in a.conjuntos]
    with ProcessPoolExecutor(a.workers) as ex:
        df = pd.DataFrame(ex.map(_executar, tarefas))
    if os.path.exists(a.out):
        antigos = pd.read_csv(a.out)
        df = pd.concat([antigos[~antigos.conjunto.isin(a.conjuntos)], df])
    df.to_csv(a.out, index=False)
    print(df.groupby(["conjunto", "metodo", "difficulty"], sort=False)
          .agg(n=("seed", "size"), regras=("regras_ok", "sum"), original=("original_ok", "sum"),
               relaxadas=("pistas_relaxadas", "mean"), tempo=("tempo", "mean"),
               t_max=("tempo", "max")).round(3).to_string())


if __name__ == "__main__":
    main()
