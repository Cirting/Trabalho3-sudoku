"""Estratégias extras de raciocínio para o Sudoku 4x4 e seus experimentos.

1. LTN com reinícios: 4 tentativas de 500 épocas no lugar de uma de 2000.
2. Propagação unitária (DPLL) sobre a KB, antes de chamar o solver.
3. MaxSAT parcial exato (RC2): menor conjunto de pistas a relaxar.
4. Híbrido: propagação -> LTN/LBM -> RC2 somente se não houver solução.

Também mede a troca do operador existencial do LTN, a geração a partir do
tabuleiro vazio e as violações do LBM antes do argmax.

Uso:  python -m sudoku.estrategias --workers 8     (requer python-sat)
Saída, em resultados/estrategias/: results_estrategias.csv, results_estrategias_reparo.csv e results_estrategias.json
"""
from __future__ import annotations
import argparse
import copy
import json
import time
from concurrent.futures import ProcessPoolExecutor

from .boards import read_csv
from .kb import N, build_kb, var_index
from .maxsat_repair import count_violations, repair

TENTATIVAS, EPOCAS = 4, 500
VAZIO = [[0] * N for _ in range(N)]


def _dimacs(clauses):
    return [[s * var_index(r, c, k) for r, c, k, s in cl] for cl in clauses]


def ltn_reinicios(board, seed=0, tentativas=TENTATIVAS, epocas=EPOCAS):
    """LTN com o mesmo orçamento total, dividido em tentativas independentes."""
    from .ltn_solver import solve
    total = 0
    for t in range(tentativas):
        res = solve(board, max_iter=epocas, seed=seed + 1000 * t)
        total += res["iters"]
        if res["converged"]:
            break
    return {**res, "iters": total, "tentativas": t + 1}


def propagar(board):
    """Propagação unitária. Retorna (tabuleiro com deduções, conflito)."""
    clauses, valor, mudou = _dimacs(build_kb(board)), {}, True
    while mudou:
        mudou = False
        for cl in clauses:
            if any(valor.get(abs(l)) == (l > 0) for l in cl):
                continue
            livres = [l for l in cl if abs(l) not in valor]
            if not livres:
                return copy.deepcopy(board), True
            if len(livres) == 1:
                valor[abs(livres[0])] = livres[0] > 0
                mudou = True
    out = copy.deepcopy(board)
    for r in range(N):
        for c in range(N):
            for k in range(N):
                if valor.get(var_index(r + 1, c + 1, k + 1)):
                    out[r][c] = k + 1
    return out, False


def relaxamento_minimo(board):
    """MaxSAT parcial exato: R1-R4 hard, pistas soft. Retorna células a soltar."""
    from pysat.examples.rc2 import RC2
    from pysat.formula import WCNF
    wcnf = WCNF()
    pistas = [(r, c) for r in range(N) for c in range(N) if board[r][c]]
    for cl in _dimacs(build_kb(VAZIO)):
        wcnf.append(cl)
    for r, c in pistas:
        wcnf.append([var_index(r + 1, c + 1, board[r][c])], weight=1)
    with RC2(wcnf) as rc2:
        modelo = set(rc2.compute())
    return [(r, c) for r, c in pistas
            if var_index(r + 1, c + 1, board[r][c]) not in modelo]


def hibrido(board, solver, seed=0):
    """Propaga, chama o solver só se sobrar célula vazia e relaxa só se preciso."""
    ativo, relaxadas, chamadas = copy.deepcopy(board), [], 0
    for _ in range(2):
        deduzido, conflito = propagar(ativo)
        if not conflito:
            if all(all(linha) for linha in deduzido):
                return deduzido, relaxadas, chamadas
            chamadas += 1
            saida = solver(deduzido, seed)["board"]
            if count_violations(saida, build_kb(ativo)) == 0:
                return saida, relaxadas, chamadas
        if relaxadas:
            break
        relaxadas = relaxamento_minimo(ativo)
        if not relaxadas:            # há solução: o solver travou, não relaxa
            break
        for r, c in relaxadas:
            ativo[r][c] = 0
    return (saida if chamadas else deduzido), relaxadas, chamadas


# Experimentos -------------------------------------------------------------
def _lbm(board, seed):
    from .lbm_solver import LogicalBoltzmannMachine
    return LogicalBoltzmannMachine(build_kb(board)).solve(board, seed=seed)


def _ltn(board, seed):
    from .ltn_solver import solve
    return solve(board, seed=seed)


def _ltn_media_p(board, seed, resolver=None):
    """LTN com o existencial padrão do LTNtorch (média-p, p = 2)."""
    import ltn as _ltn_lib
    from . import ltn_solver as m
    original = m.ltn.Exists
    m.ltn.Exists = _ltn_lib.Quantifier(_ltn_lib.fuzzy_ops.AggregPMean(p=2), quantifier="e")
    try:
        return (resolver or m.solve)(board, seed=seed)
    finally:
        m.ltn.Exists = original


def _executar(tarefa):
    import torch
    torch.set_num_threads(1)
    metodo, idx, nivel, board, seed = tarefa
    ini, relaxadas, chamadas = time.perf_counter(), 0, 1
    if metodo == "ltn":
        saida = _ltn(board, seed)["board"]
    elif metodo == "ltn_media_p":
        saida = _ltn_media_p(board, seed)["board"]
    elif metodo == "ltn_media_p_reinicios":
        saida = _ltn_media_p(board, seed, ltn_reinicios)["board"]
    elif metodo == "ltn_reinicios":
        saida = ltn_reinicios(board, seed)["board"]
    elif metodo == "lbm":
        saida = _lbm(board, seed)["board"]
    elif metodo == "propagacao":
        saida, _ = propagar(board)
        chamadas = 0
    elif metodo in ("ltn+degree", "ltn_reinicios+degree", "lbm+degree"):
        f = {"ltn": _ltn, "ltn_reinicios": ltn_reinicios, "lbm": _lbm}[metodo[:-7]]
        res = repair(board, lambda b: f(b, seed), heuristic="degree", seed=seed, verbose=False)
        saida, relaxadas, chamadas = res["board"], res["n_repairs"], len(res["history"])
    else:
        f = {"hibrido_ltn": ltn_reinicios, "hibrido_lbm": _lbm}[metodo]
        saida, rel, chamadas = hibrido(board, f, seed)
        relaxadas = len(rel)
    tempo = time.perf_counter() - ini
    return {"metodo": metodo, "board_idx": idx, "difficulty": nivel, "seed": seed,
            "regras_ok": count_violations(saida, build_kb(VAZIO)) == 0,
            "original_ok": count_violations(saida, build_kb(board)) == 0,
            "pistas_relaxadas": relaxadas, "chamadas": chamadas, "tempo": tempo,
            "minimo_rc2": len(relaxamento_minimo(board)),
            "board": json.dumps(saida)}


def _violacoes_brutas(tarefa):
    """Cláusulas R1-R4 violadas no estado binário do LBM, antes do argmax."""
    import numpy as np
    idx, board, seed = tarefa
    res = _lbm(board, seed)
    x, por_regra = np.asarray(res["x"]), [0, 0, 0, 0]
    for i, cl in enumerate(_dimacs(build_kb(board))[:448]):
        if not any((x[abs(l) - 1] == 1) == (l > 0) for l in cl):
            por_regra[i // 112] += 1
    return {"board_idx": idx, "seed": seed, "R1-R4": por_regra}


def _ltn_bruto(tarefa):
    """Estado do LTN nas falhas, antes do argmax: bits ligados (sigmoide > 0,5),
    cláusulas violadas por regra e células sem valor ou com mais de um."""
    import torch
    from . import ltn_solver as m
    torch.set_num_threads(1)
    idx, board, seed = tarefa
    guardado, original = [], m.extract_solution

    def extrair(model, b):
        guardado[:] = [model]
        return original(model, b)

    m.extract_solution = extrair
    try:
        m.solve(board, seed=seed)
    finally:
        m.extract_solution = original
    x = torch.sigmoid(guardado[0].x_tensor.detach()) > 0.5
    bits, por_regra = x.reshape(-1).tolist(), [0, 0, 0, 0]
    for i, cl in enumerate(_dimacs(build_kb(board))[:448]):
        if not any(bits[abs(l) - 1] == (l > 0) for l in cl):
            por_regra[i // 112] += 1
    n = x.sum(-1)
    return {"board_idx": idx, "seed": seed, "R1-R4": por_regra,
            "celulas_vazias": int((n == 0).sum()), "celulas_multiplas": int((n > 1).sum())}


def _reparar(tarefa):
    """Reparo em tabuleiro sem solução; o mínimo vem do RC2."""
    import torch
    torch.set_num_threads(1)
    solver, heuristica, idx, board, seed = tarefa
    f = {"ltn": _ltn, "ltn_reinicios": ltn_reinicios, "lbm": _lbm}[solver]
    ini = time.perf_counter()
    if heuristica == "hibrido":
        saida, rel, chamadas = hibrido(board, f, seed)
        soltas = len(rel)
    else:
        res = repair(board, lambda b: f(b, seed), heuristic=heuristica, seed=seed, verbose=False)
        saida, soltas, chamadas = res["board"], res["n_repairs"], len(res["history"])
    return {"solver": solver, "heuristica": heuristica, "board_idx": idx, "seed": seed,
            "resolvido": count_violations(saida, build_kb(VAZIO)) == 0,
            "pistas_soltas": soltas, "minimo_rc2": len(relaxamento_minimo(board)),
            "chamadas": chamadas, "tempo": time.perf_counter() - ini}


def reparo_sem_solucao(a):
    """Heurísticas em tabuleiros sem solução e diagnóstico do LTN nas falhas."""
    import pandas as pd
    sem = read_csv("data/benchmark_4x4_sem_solucao.csv")
    tarefas = [(f, h, i, x["board"], s) for f in ("ltn", "ltn_reinicios", "lbm")
               for h in ("degree", "random", "greedy", "hibrido")
               for i, x in enumerate(sem) for s in a.seeds]
    itens = read_csv(a.benchmark)
    ant = pd.read_csv(a.out + ".csv")
    falhas = ant[(ant.metodo == "ltn") & ~ant.original_ok]
    with ProcessPoolExecutor(a.workers) as ex:
        df = pd.DataFrame(ex.map(_reparar, tarefas))
        brutas = list(ex.map(_ltn_bruto, [(int(i), itens[i]["board"], int(s))
                                          for i, s in zip(falhas.board_idx, falhas.seed)]))
    df.to_csv(a.out + "_reparo.csv", index=False)
    with open(a.out + ".json", encoding="utf-8") as f:
        dados = json.load(f)
    dados["ltn_violacoes_brutas"] = brutas
    with open(a.out + ".json", "w", encoding="utf-8") as f:
        json.dump(dados, f, ensure_ascii=False, indent=1)
    df["minimo"] = df.resolvido & (df.pistas_soltas == df.minimo_rc2)
    print(df.groupby(["solver", "heuristica"], sort=False)
          .agg(n=("seed", "size"), resolvido=("resolvido", "sum"), minimo=("minimo", "sum"),
               soltas=("pistas_soltas", "mean"), chamadas=("chamadas", "mean"),
               tempo=("tempo", "mean")).round(2).to_string())


def _gerar(seed):
    res = _lbm(VAZIO, seed)
    return {"seed": seed, "valida": res["n_viol"] == 0, "passos": res["steps"],
            "board": json.dumps(res["board"])}


METODOS = ["ltn", "ltn_media_p", "ltn_reinicios",
           "ltn_media_p_reinicios", "lbm", "ltn+degree",
           "ltn_reinicios+degree", "lbm+degree", "propagacao", "hibrido_ltn", "hibrido_lbm"]


def main(argv=None):
    import pandas as pd
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--benchmark", default="data/benchmark_4x4.csv")
    ap.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2])
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--out", default="resultados/estrategias/results_estrategias")
    ap.add_argument("--so-reparo", action="store_true",
                    help="só os tabuleiros sem solução, com os demais resultados já gravados")
    a = ap.parse_args(argv)
    if a.so_reparo:
        return reparo_sem_solucao(a)
    itens = read_csv(a.benchmark)
    tarefas = [(m, i, x["difficulty"], x["board"], s)
               for m in METODOS for i, x in enumerate(itens) for s in a.seeds]
    with ProcessPoolExecutor(a.workers) as ex:
        df = pd.DataFrame(ex.map(_executar, tarefas))
        falhas = df[(df.metodo == "lbm") & ~df.original_ok]
        brutas = list(ex.map(_violacoes_brutas,
                             [(int(i), itens[i]["board"], int(s))
                              for i, s in zip(falhas.board_idx, falhas.seed)]))
        geradas = list(ex.map(_gerar, range(30)))
    df.to_csv(a.out + ".csv", index=False)
    with open(a.out + ".json", "w", encoding="utf-8") as f:
        json.dump({"lbm_violacoes_brutas": brutas, "geracao_vazio": geradas}, f,
                  ensure_ascii=False, indent=1)
    print(df.groupby("metodo", sort=False)[["regras_ok", "original_ok"]].sum())
    reparo_sem_solucao(a)


if __name__ == "__main__":
    main()
