"""Experimentos do Trabalho 3.

Uso:
    python -m sudoku.experiments --benchmark data/sample_boards.csv --out resultados/4x4/results.csv

Cada execução (tabuleiro x método x heurística x seed) roda num processo
trabalhador isolado. O processo é reaproveitado entre execuções e só é
reiniciado após um timeout, que interrompe a execução de fato.

Medição de tempo: o trabalhador faz um aquecimento único (importação
preguiçosa de ``torch._dynamo`` disparada pelo Adam, ~10 s) antes de
receber tarefas; esse custo único não entra no tempo de nenhuma execução.
O campo ``time`` é medido dentro do trabalhador e cobre o solver e o laço
MaxSAT. Em timeout, ``time`` é o tempo decorrido até o corte.

Arquivos gerados a partir de ``--out resultados/4x4/results.csv``:
    results.csv                    uma linha por execução
    results.summary.csv            agregado por (método, dificuldade)
    results.summary_heuristics.csv agregado por (método, heurística, dificuldade)
    results.outcomes.csv           contagem de desfechos (pistas originais x relaxadas)
    results.stability.csv          variação entre seeds por tabuleiro
    results.rule_profile.csv       violações por regra (R1..R5) nas execuções que falham
    results.pairwise.csv           LTN x LBM (e +maxsat) par a par, mesmo tabuleiro e seed
    results.pairwise_summary.csv   soluções idênticas, quem converge antes, concordância
    results.histories.json         histórico MaxSAT + resumo das chamadas de toda execução
    results.repair_traces.json     casos completos de reparo com traces integrais do solver
"""
from __future__ import annotations

import argparse
import copy
import importlib
import json
import multiprocessing as mp
import threading
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from typing import Dict, List, Optional

import pandas as pd

from functools import lru_cache
from types import SimpleNamespace

METHODS = ["ltn", "lbm", "ltn+maxsat", "lbm+maxsat"]
HEURISTICS = ["degree", "random", "greedy"]
DIFFICULTIES = ["easy", "medium", "hard"]
RULES = ["R1", "R2", "R3", "R4", "R5"]
OUTCOMES = ["solved_original", "solved_relaxed", "unsolved", "timeout", "error"]
# Pacote com KB e solvers para cada tamanho de tabuleiro.
PACKAGES = {4: "sudoku", 9: "sudoku_9x9"}


@lru_cache(maxsize=None)
def backend(n: int) -> SimpleNamespace:
    """KB, LTN, LBM e MaxSAT do pacote correspondente a tabuleiros n x n."""
    if n not in PACKAGES:
        raise ValueError(f"Tamanho de tabuleiro não suportado: {n}x{n}")
    pkg = PACKAGES[n]
    kb = importlib.import_module(f"{pkg}.kb")
    ltn = importlib.import_module(f"{pkg}.ltn_solver")
    lbm = importlib.import_module(f"{pkg}.lbm_solver")
    maxsat = importlib.import_module(f"{pkg}.maxsat_repair")
    return SimpleNamespace(n=n, build_kb=kb.build_kb, solve_ltn=ltn.solve,
                           LBM=lbm.LogicalBoltzmannMachine, repair=maxsat.repair,
                           count_violations=maxsat.count_violations,
                           violated_clauses=maxsat.violated_clauses)


def clauses_per_rule(n: int) -> int:
    """Cláusulas de cada regra R1..R4: n*n grupos x (1 'pelo menos um' + C(n,2) 'no máximo um')."""
    return n * n * (1 + n * (n - 1) // 2)
# Campos pesados que não vão para o CSV.
_HEAVY = ("history", "solver_calls")
# Métricas numéricas agregadas (média e variância amostral).
NUMERIC_METRICS = ["time", "iterations", "solver_calls_n", "n_viol", "n_viol_original",
                   "n_repairs", "n_clues_changed", *[f"viol_{rule}" for rule in RULES]]


# --------------------------------------------------------------------------- #
# Benchmark
# --------------------------------------------------------------------------- #
def load_benchmark(path: Path) -> pd.DataFrame:
    """CSV sem cabeçalho: N*N inteiros (0 = vazio, linha a linha) + dificuldade.

    N = 4 (16 valores) ou N = 9 (81 valores, bônus), igual em todas as linhas.
    Retorna DataFrame com colunas board_idx, board (lista NxN), difficulty, n_clues.
    """
    raw = pd.read_csv(path, header=None, skipinitialspace=True, skip_blank_lines=True)
    sizes = {n * n + 1: n for n in PACKAGES}
    if raw.empty or raw.shape[1] not in sizes:
        raise ValueError("Cada linha deve ter 16 (4x4) ou 81 (9x9) inteiros e uma dificuldade")
    N = sizes[raw.shape[1]]
    rows = []
    for idx, values in enumerate(raw.itertuples(index=False, name=None)):
        cells, difficulty = values[:N * N], str(values[N * N]).strip().lower()
        try:
            numbers = [float(v) for v in cells]
        except (TypeError, ValueError):
            raise ValueError(f"Linha {idx}: valores não numéricos") from None
        if any(not 0 <= v <= N or not v.is_integer() for v in numbers):
            raise ValueError(f"Linha {idx}: valores devem ser inteiros de 0 a {N}")
        if difficulty not in DIFFICULTIES:
            raise ValueError(f"Linha {idx}: dificuldade desconhecida {difficulty!r}")
        board = [[int(numbers[N * r + c]) for c in range(N)] for r in range(N)]
        rows.append({"board_idx": idx, "board": board, "difficulty": difficulty,
                     "n_clues": sum(v != 0 for row in board for v in row)})
    return pd.DataFrame(rows)


# --------------------------------------------------------------------------- #
# Métricas
# --------------------------------------------------------------------------- #
def rule_labels(board) -> List[str]:
    """Rótulo R1..R5 de cada cláusula de build_kb(board), na mesma ordem.

    A rotulação é posicional porque cláusulas de R4 podem coincidir
    sintaticamente com cláusulas de R2/R3 (pares do mesmo bloco e linha).
    """
    n = len(board)
    n_clues = sum(v != 0 for row in board for v in row)
    labels = [rule for rule in RULES[:4] for _ in range(clauses_per_rule(n))] + ["R5"] * n_clues
    if len(labels) != len(backend(n).build_kb(board)):
        raise AssertionError("Ordem/contagem da KB diferente do esperado")
    return labels


def violations_by_rule(solution, board) -> Dict[str, int]:
    """Número de cláusulas violadas por regra, contra a KB de `board`."""
    be = backend(len(board))
    labels = rule_labels(board)
    counts = dict.fromkeys(RULES, 0)
    for i in be.violated_clauses(solution, be.build_kb(board)):
        counts[labels[i]] += 1
    return counts


def solution_metrics(original, active, solution) -> dict:
    """Métricas da solução final.

    original: pistas do benchmark; active: pistas ainda ativas após o
    relaxamento do MaxSAT (igual a `original` sem MaxSAT).
    """
    N = len(original)
    be = backend(N)
    n_viol = be.count_violations(solution, be.build_kb(active))
    per_rule = violations_by_rule(solution, original)
    n_viol_original = sum(per_rule.values())
    changed = sum(1 for r in range(N) for c in range(N)
                  if original[r][c] and original[r][c] != solution[r][c])
    relaxed = sum(1 for r in range(N) for c in range(N)
                  if original[r][c] and not active[r][c])
    solved, solved_original = n_viol == 0, n_viol_original == 0
    return {"solved": solved, "solved_original": solved_original,
            "solved_relaxed": solved and not solved_original,
            "outcome": ("solved_original" if solved_original else
                        "solved_relaxed" if solved else "unsolved"),
            "clues_preserved": changed == 0, "n_clues_changed": changed,
            "n_clues_relaxed": relaxed, "n_viol": n_viol,
            "n_viol_original": n_viol_original,
            **{f"viol_{rule}": per_rule[rule] for rule in RULES}}


# --------------------------------------------------------------------------- #
# Execução (dentro do processo trabalhador)
# --------------------------------------------------------------------------- #
def _call_solver(method, board, seed):
    """Invoca o solver original (hiperparâmetros padrão do pacote)."""
    be = backend(len(board))
    if method.startswith("ltn"):
        out = be.solve_ltn(board, seed=seed)
        return out, out["iters"]
    out = be.LBM(be.build_kb(board)).solve(board, seed=seed)
    return out, out["steps"]


def _execute(board, method, seed, heuristic, emit=None):
    """Roda um método e devolve métricas, histórico MaxSAT e chamadas ao solver.

    `emit(summary)` é chamado após cada chamada ao solver (progresso parcial,
    preservado mesmo se a execução sofrer timeout).
    """
    calls = []
    be = backend(len(board))

    def solver(active):
        start = time.perf_counter()
        out, iterations = _call_solver(method, active, seed)
        call = {"call": len(calls), "input": copy.deepcopy(active),
                "board": copy.deepcopy(out["board"]),
                "n_viol": be.count_violations(out["board"], be.build_kb(active)),
                "iterations": int(iterations), "converged": bool(out["converged"]),
                "time": time.perf_counter() - start}
        if emit is not None:
            emit(dict(call))
        call["trace"] = out["trace"]
        calls.append(call)
        return out

    start = time.perf_counter()
    if method.endswith("+maxsat"):
        output = be.repair(board, solver, heuristic=heuristic, seed=seed, verbose=False)
        elapsed = time.perf_counter() - start
        history, n_repairs = output["history"], output["n_repairs"]
        active = history[-1]["active_clues"]
    else:
        output = solver(copy.deepcopy(board))
        elapsed = time.perf_counter() - start
        history, n_repairs, active = [], 0, board
    solution = output["board"]
    return {"status": "ok", "error": None, "time": elapsed,
            **solution_metrics(board, active, solution),
            "n_repairs": n_repairs, "solver_calls_n": len(calls),
            "iterations": sum(call["iterations"] for call in calls),
            "board": solution, "history": history, "solver_calls": calls}


def _warmup():
    """Aquecimento único: dispara importações preguiçosas do torch (Adam ->
    torch._dynamo) e do LBM, para que esse custo não contamine as medições."""
    backend(4).solve_ltn([[0] * 4 for _ in range(4)], max_iter=1)
    _call_solver("lbm", [[1, 2, 3, 4], [3, 4, 1, 2], [2, 1, 4, 3], [4, 3, 2, 1]], 0)


def _worker_loop(conn, torch_threads):
    import torch
    if torch_threads:
        torch.set_num_threads(torch_threads)
    try:
        _warmup()
        conn.send(("ready", None))
        while True:
            task = conn.recv()
            if task is None:
                break
            try:
                result = _execute(*task, emit=lambda call: conn.send(("call", call)))
                conn.send(("result", result))
            except Exception as exc:  # erro do solver vira linha 'error'
                conn.send(("error", f"{type(exc).__name__}: {exc}"))
    except (EOFError, BrokenPipeError, KeyboardInterrupt):
        pass
    finally:
        conn.close()


def _mp_context():
    """forkserver (Linux) com torch pré-carregado: novos trabalhadores, inclusive
    após um timeout, partem de um processo limpo sem reimportar torch. Em
    plataformas sem forkserver (Windows), usa spawn."""
    if "forkserver" in mp.get_all_start_methods():
        ctx = mp.get_context("forkserver")
        ctx.set_forkserver_preload(["sudoku.experiments", "torch._dynamo"])
        return ctx
    return mp.get_context("spawn")


class Runner:
    """Processo trabalhador reutilizável com timeout por execução."""

    def __init__(self, torch_threads: int = 1, startup_timeout: float = 600.0):
        self.torch_threads = torch_threads
        self.startup_timeout = startup_timeout
        self._ctx = _mp_context()
        self._process = None
        self._conn = None
        self.restarts = 0

    def _start(self):
        # Referência pelo nome do módulo (e não __main__) quando rodado via -m.
        target = importlib.import_module("sudoku.experiments")._worker_loop
        parent, child = self._ctx.Pipe(duplex=True)
        process = self._ctx.Process(target=target, args=(child, self.torch_threads),
                                    daemon=True)
        process.start()
        child.close()
        if not parent.poll(self.startup_timeout):
            process.kill()
            process.join()
            raise RuntimeError("Processo trabalhador não iniciou a tempo")
        kind, _ = parent.recv()
        if kind != "ready":
            raise RuntimeError("Handshake inesperado do trabalhador")
        self._process, self._conn = process, parent

    def _kill(self):
        if self._process is not None:
            if self._process.is_alive():
                self._process.kill()
            self._process.join()
        if self._conn is not None:
            self._conn.close()
        self._process = self._conn = None

    def close(self):
        if self._conn is not None and self._process is not None and self._process.is_alive():
            try:
                self._conn.send(None)
                self._process.join(5)
            except (BrokenPipeError, OSError):
                pass
        self._kill()

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.close()

    def run(self, board, method, seed, heuristic, timeout):
        """Retorna (status, payload, chamadas parciais, tempo decorrido)."""
        if self._process is None or not self._process.is_alive():
            if self._process is not None:
                self._kill()
            self._start()
        start = time.perf_counter()
        self._conn.send((board, method, seed, heuristic))
        deadline = start + timeout
        partial = []
        while True:
            remaining = deadline - time.perf_counter()
            try:
                ready = remaining > 0 and self._conn.poll(remaining)
                if not ready:
                    self._kill()
                    self.restarts += 1
                    return "timeout", None, partial, time.perf_counter() - start
                kind, payload = self._conn.recv()
            except (EOFError, OSError):
                self._kill()
                return "error", "Processo trabalhador terminou sem resultado", partial, \
                    time.perf_counter() - start
            if kind == "call":
                partial.append(payload)
            else:
                return ("ok" if kind == "result" else "error"), payload, partial, \
                    time.perf_counter() - start


# --------------------------------------------------------------------------- #
# API principal
# --------------------------------------------------------------------------- #
def run_one(board, method, timeout=120.0, seed=0, heuristic="degree",
            runner: Optional[Runner] = None) -> dict:
    """Roda um método ('ltn'|'lbm'|'ltn+maxsat'|'lbm+maxsat') com timeout.

    Retorna dict com method, heuristic, seed, status, solved, time, n_viol e
    as demais métricas (ver solution_metrics). `heuristic` só se aplica aos
    métodos +maxsat. Em timeout/erro as métricas da solução ficam None e
    `solver_calls` guarda o progresso parcial observado.
    """
    if method not in METHODS:
        raise ValueError(f"Método desconhecido: {method!r}")
    if heuristic not in HEURISTICS:
        raise ValueError(f"Heurística desconhecida: {heuristic!r}")
    if not timeout > 0:
        raise ValueError("timeout deve ser positivo")
    maxsat = method.endswith("+maxsat")
    result = {"method": method, "heuristic": heuristic if maxsat else "none",
              "seed": seed, "timeout": timeout, "status": None, "error": None,
              "outcome": None, "solved": False, "solved_original": False,
              "solved_relaxed": False, "clues_preserved": None, "n_clues_changed": None,
              "n_clues_relaxed": None, "n_viol": None, "n_viol_original": None,
              **{f"viol_{rule}": None for rule in RULES},
              "n_repairs": None, "solver_calls_n": None, "iterations": None,
              "time": None, "wall_time": None, "board": None,
              "history": [], "solver_calls": []}
    own = runner is None
    runner = Runner() if own else runner
    try:
        status, payload, partial, elapsed = runner.run(
            copy.deepcopy(board), method, seed, heuristic, timeout)
    finally:
        if own:
            runner.close()
    result.update(status=status, wall_time=elapsed)
    if status == "ok":
        result.update(payload)
    else:
        result.update(outcome=status, time=elapsed, solver_calls=partial,
                      solver_calls_n=len(partial),
                      error=payload if status == "error" else
                      f"timeout após {timeout:g} s ({len(partial)} chamada(s) ao solver concluída(s))")
    return result


# --------------------------------------------------------------------------- #
# Agregação
# --------------------------------------------------------------------------- #
def _prepare(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    for column in ("solved", "solved_original", "solved_relaxed"):
        df[column] = df[column].map(lambda v: v is True or v == True)  # noqa: E712 (None/NaN -> False)
    df["clues_preserved"] = pd.to_numeric(df["clues_preserved"].map(
        lambda v: float(v) if isinstance(v, (bool, int, float)) and not pd.isna(v) else float("nan")))
    df["timed_out"] = df["status"].eq("timeout")
    df["errored"] = df["status"].eq("error")
    for column in NUMERIC_METRICS:
        if column in df:
            df[column] = pd.to_numeric(df[column], errors="coerce")
    return df


def summarize(df: pd.DataFrame, by=("method", "difficulty")) -> pd.DataFrame:
    """Agrupa por `by` (padrão: método e dificuldade).

    Taxas são calculadas sobre todas as execuções (timeout/erro contam como
    falha). Médias e variâncias (amostrais, ddof=1) usam apenas execuções com
    valor disponível; `time` inclui os timeouts com o tempo até o corte.
    `clue_preservation_rate` considera apenas execuções concluídas.
    """
    df = _prepare(df)
    aggregations = {
        "runs": ("solved", "size"),
        "success_rate": ("solved", "mean"),
        "original_success_rate": ("solved_original", "mean"),
        "relaxed_success_rate": ("solved_relaxed", "mean"),
        "timeout_rate": ("timed_out", "mean"),
        "error_rate": ("errored", "mean"),
        "clue_preservation_rate": ("clues_preserved", "mean"),
    }
    for name in NUMERIC_METRICS:
        if name in df:
            aggregations[f"{name}_mean"] = (name, "mean")
            aggregations[f"{name}_var"] = (name, "var")
    table = df.groupby(list(by), sort=True).agg(**aggregations).reset_index()
    if "method" in table:
        # 'iterations' soma unidades diferentes por método: não comparar LTN x LBM.
        table.insert(table.columns.get_loc("method") + 1, "iteration_unit",
                     table["method"].map(iteration_unit))
    return table


def iteration_unit(method: str) -> str:
    """Unidade de 'iterations': épocas do Adam (LTN) ou passos de Metropolis (LBM)."""
    return "adam_epochs" if method.startswith("ltn") else "mh_steps"


def outcome_table(df: pd.DataFrame, by=("method", "heuristic", "difficulty")) -> pd.DataFrame:
    """Contagem de desfechos: pistas originais satisfeitas x dependentes de relaxamento."""
    table = (df.groupby(list(by))["outcome"].value_counts().unstack(fill_value=0)
               .reindex(columns=OUTCOMES, fill_value=0))
    table.columns.name = None
    return table.reset_index()


def seed_stability(df: pd.DataFrame) -> pd.DataFrame:
    """Para cada (método, heurística, tabuleiro): variação entre seeds."""
    df = _prepare(df)
    df["board_key"] = df["board"].map(lambda b: json.dumps(b) if isinstance(b, list) else None)
    df.loc[~df.solved, "board_key"] = None
    keys = ["method", "heuristic", "board_idx", "difficulty"]
    return df.groupby(keys).agg(
        seeds=("seed", "nunique"), solved=("solved", "sum"),
        distinct_solutions=("board_key", "nunique"),
        time_mean=("time", "mean"), time_var=("time", "var"),
        n_viol_mean=("n_viol", "mean"), n_viol_var=("n_viol", "var"),
        iterations_mean=("iterations", "mean"), iterations_var=("iterations", "var"),
    ).reset_index()


def _cells_diff(a, b):
    if not isinstance(a, list) or not isinstance(b, list):
        return None
    return sum(x != y for row_a, row_b in zip(a, b) for x, y in zip(row_a, row_b))


def pairwise(df: pd.DataFrame, a: str = "ltn", b: str = "lbm") -> pd.DataFrame:
    """Comparação par a par de dois métodos no mesmo tabuleiro e mesma seed.

    Para métodos +maxsat, pareia também pela heurística. Colunas: soluções
    idênticas, células diferentes, tempos, quem foi mais rápido
    (faster: a|b|tie) e concordância de resolução
    (agreement: both_solved|only_a|only_b|both_failed), com a=method_a, b=method_b.
    """
    df = _prepare(df)
    keys = ["board_idx", "difficulty", "seed", "heuristic"]
    cols = keys + ["board", "solved", "solved_original", "status", "time", "n_viol"]
    left = df[df.method == a][cols]
    right = df[df.method == b][cols]
    if a.endswith("+maxsat") != b.endswith("+maxsat"):
        raise ValueError("Compare métodos do mesmo tipo (ambos com ou sem MaxSAT)")
    pairs = left.merge(right, on=keys, suffixes=("_a", "_b"))
    pairs.insert(0, "method_a", a)
    pairs.insert(1, "method_b", b)
    pairs["cells_diff"] = pd.to_numeric(pd.Series(
        [_cells_diff(x, y) for x, y in zip(pairs.board_a, pairs.board_b)], dtype=object,
        index=pairs.index), errors="coerce")
    pairs["identical"] = pairs["cells_diff"].eq(0)
    pairs["identical_solutions"] = pairs.identical & pairs.solved_a & pairs.solved_b
    pairs["first_converged"] = [
        ("a" if ta < tb else "b" if tb < ta else "tie") if sa and sb else
        "a" if sa else "b" if sb else "neither"
        for sa, sb, ta, tb in zip(pairs.solved_a, pairs.solved_b, pairs.time_a, pairs.time_b)]
    pairs["faster"] = ["a" if ta < tb else "b" if tb < ta else "tie"
                       for ta, tb in zip(pairs.time_a, pairs.time_b)]
    pairs["agreement"] = [("both_solved" if sa and sb else "only_a" if sa else
                           "only_b" if sb else "both_failed")
                          for sa, sb in zip(pairs.solved_a, pairs.solved_b)]
    return pairs.drop(columns=["board_a", "board_b"]).sort_values(keys).reset_index(drop=True)


def pairwise_summary(pairs: pd.DataFrame, by=("difficulty",)) -> pd.DataFrame:
    """Agrega a comparação par a par: soluções idênticas, quem converge
    primeiro e matriz de concordância (contagens), por dificuldade."""
    if pairs.empty:
        return pd.DataFrame()
    a, b = pairs.method_a.iloc[0], pairs.method_b.iloc[0]
    groups = pairs.groupby(list(by), sort=False)
    table = groups.agg(pairs_n=("seed", "size"), identical=("identical", "sum"),
                       cells_diff_mean=("cells_diff", "mean"),
                       time_a_mean=("time_a", "mean"), time_b_mean=("time_b", "mean"))
    for who in ("a", "b", "tie"):
        table[f"faster_{who}"] = groups["faster"].apply(lambda s, w=who: int((s == w).sum()))
    table["identical_solutions"] = groups["identical_solutions"].sum()
    for who in ("a", "b", "tie", "neither"):
        table[f"first_{who}"] = groups["first_converged"].apply(lambda s, w=who: int((s == w).sum()))
    for label in ("both_solved", "only_a", "only_b", "both_failed"):
        table[label] = groups["agreement"].apply(lambda s, l=label: int((s == l).sum()))
    table.insert(0, "method_b", b)
    table.insert(0, "method_a", a)
    return table.reset_index()


def rule_violation_profile(df: pd.DataFrame) -> pd.DataFrame:
    """Padrão de erro: soma de cláusulas violadas por regra (KB original),
    só nas execuções concluídas que terminaram com violações."""
    df = _prepare(df)
    failed = df[(df.status == "ok") & (df.n_viol_original > 0)]
    rules = [f"viol_{rule}" for rule in RULES]
    profile = failed.groupby(["method", "difficulty"])[rules].sum()
    profile.insert(0, "failed_runs", failed.groupby(["method", "difficulty"]).size())
    return profile.reset_index()


# --------------------------------------------------------------------------- #
# Persistência
# --------------------------------------------------------------------------- #
def load_results(path: Path) -> pd.DataFrame:
    """Lê um results.csv gravado por save_results (tabuleiros em JSON)."""
    df = pd.read_csv(path)
    for key in ("board", "initial_board"):
        if key in df:
            df[key] = df[key].map(lambda v: json.loads(v) if isinstance(v, str) else None)
    return df


def _compact_call(call: dict) -> dict:
    """Chamada ao solver sem o trace integral (mantém extremos do trace)."""
    out = {k: v for k, v in call.items() if k != "trace"}
    trace = call.get("trace")
    if trace is not None:
        if trace and isinstance(trace[0], dict) and "restart" in trace[0]:  # LBM
            out["trace_summary"] = [{"restart": run["restart"], "steps": len(run["trace"]) - 1,
                                     "first": run["trace"][0], "last": run["trace"][-1]}
                                    for run in trace]
        else:  # LTN
            out["trace_summary"] = {"points": len(trace), "first": trace[0], "last": trace[-1]}
    return out


def run_record(row: dict) -> dict:
    """Registro do JSON de históricos (sem traces integrais)."""
    record = {k: v for k, v in row.items() if k not in _HEAVY}
    record["maxsat_history"] = row.get("history", [])
    record["solver_calls"] = [_compact_call(call) for call in row.get("solver_calls", [])]
    return record


def _save_json(path, records, **kwargs):
    """Preserva o último histórico completo se a escrita for interrompida."""
    temporary = path.with_suffix(path.suffix + ".tmp")
    with temporary.open("w", encoding="utf-8") as stream:
        json.dump(records, stream, **kwargs)
    temporary.replace(path)


def save_results(rows, output, trace_cases=None):
    """Grava o CSV (uma linha por execução) e o JSON de históricos."""
    output = Path(output)
    records = []
    for row in rows:
        record = {k: v for k, v in row.items() if k not in _HEAVY}
        for key in ("board", "initial_board"):
            if key in record:
                record[key] = json.dumps(record[key])
        records.append(record)
    pd.DataFrame(records).to_csv(output, index=False)
    _save_json(output.with_suffix(".histories.json"), [run_record(row) for row in rows], indent=1)
    if trace_cases is not None:
        _save_json(output.with_suffix(".repair_traces.json"), trace_cases, separators=(",", ":"))


def _case_key(row):
    """Prioridade de um caso de reparo: resolvido primeiro, depois ordem do benchmark."""
    return (not row["solved"], row["board_idx"], row["seed"])


def select_trace_cases(rows, per_group=1) -> List[dict]:
    """Escolhe, por (método, heurística), execuções concluídas com >= 1 reparo.

    Critério determinístico: resolvidas primeiro, depois menor board_idx e
    seed. Os traces do solver são mantidos integralmente.
    """
    groups = {}
    for row in rows:
        if row["status"] == "ok" and (row.get("n_repairs") or 0) >= 1:
            groups.setdefault((row["method"], row["heuristic"]), []).append(row)
    cases = []
    for key in sorted(groups):
        for row in sorted(groups[key], key=_case_key)[:per_group]:
            cases.append({**{k: v for k, v in row.items() if k not in _HEAVY},
                          "maxsat_history": row["history"],
                          "solver_calls": row["solver_calls"]})
    return cases


class _TraceKeeper:
    """Mantém em memória só os traces integrais dos candidatos selecionáveis."""

    def __init__(self, per_group=1):
        self.per_group = per_group
        self.best = {}

    def offer(self, row):
        if row["status"] != "ok" or (row.get("n_repairs") or 0) < 1:
            return
        group = self.best.setdefault((row["method"], row["heuristic"]), [])
        group.append(row)
        group.sort(key=_case_key)
        del group[self.per_group:]

    def cases(self):
        return select_trace_cases([row for group in self.best.values() for row in group],
                                  self.per_group)


# --------------------------------------------------------------------------- #
# CLI
# --------------------------------------------------------------------------- #
def build_tasks(bench, methods, heuristics, seeds):
    tasks = []
    for item in bench.itertuples(index=False):
        for seed in seeds:
            for method in methods:
                for heuristic in (heuristics if method.endswith("+maxsat") else ["none"]):
                    tasks.append((item.board_idx, item.difficulty, item.board, seed, method,
                                  heuristic))
    return tasks


def _order(row):
    return (row["board_idx"], row["seed"], METHODS.index(row["method"]),
            -1 if row["heuristic"] == "none" else HEURISTICS.index(row["heuristic"]))


def run_benchmark(bench, methods=METHODS, heuristics=HEURISTICS, seeds=(0, 1, 2),
                  timeout=120.0, workers=1, out=None, trace_cases_per_group=1, log=print,
                  resume=False):
    """Executa todas as combinações; grava parciais em `out` a cada execução."""
    tasks = build_tasks(bench, methods, heuristics, seeds)
    keeper = _TraceKeeper(trace_cases_per_group)
    rows, lock, local = [], threading.Lock(), threading.local()
    runners = []
    total = len(tasks)
    if resume:
        if out is None:
            raise ValueError("Retomada exige arquivo de saída")
        path = Path(out)
        rows = json.loads(path.with_suffix(".histories.json").read_text(encoding="utf-8"))
        pending = {(task[0], *task[3:]): task for task in tasks}
        for row in rows:
            key = (row["board_idx"], row["seed"], row["method"], row["heuristic"])
            task = pending.pop(key, None)
            if (task is None or task[1] != row["difficulty"] or task[2] != row["initial_board"]
                    or row["timeout"] != timeout):
                raise ValueError(f"Resultado duplicado ou incompatível: {key}")
            row["history"] = row.pop("maxsat_history")
        tasks = list(pending.values())
        traces = path.with_suffix(".repair_traces.json")
        if traces.exists():
            for case in json.loads(traces.read_text(encoding="utf-8")):
                case["history"] = case.pop("maxsat_history")
                if any(_order(row) == _order(case) and row["time"] == case["time"]
                       and row["initial_board"] == case["initial_board"] for row in rows):
                    keeper.offer(case)

    def work(task):
        if not hasattr(local, "runner"):
            local.runner = Runner()
            with lock:
                runners.append(local.runner)
        board_idx, difficulty, board, seed, method, heuristic = task
        row = run_one(board, method, timeout=timeout, seed=seed,
                      heuristic="degree" if heuristic == "none" else heuristic,
                      runner=local.runner)
        row.update(board_idx=board_idx, difficulty=difficulty, initial_board=board)
        return row

    try:
        with ThreadPoolExecutor(max_workers=workers) as pool:
            futures = {pool.submit(work, task) for task in tasks}
            for future in as_completed(futures):
                futures.remove(future)
                row = future.result()
                with lock:
                    keeper.offer(row)
                    # Traces integrais só ficam no keeper; a lista guarda a versão compacta.
                    rows.append({**row, "solver_calls": [_compact_call(c) for c in row["solver_calls"]]})
                    rows.sort(key=_order)
                    if out is not None:
                        save_results(rows, out, trace_cases=keeper.cases() if row.get("n_repairs") else None)
                log(f"[{len(rows)}/{total}] board={row['board_idx']} ({row['difficulty']}) "
                    f"seed={row['seed']} {row['method']}/{row['heuristic']} "
                    f"status={row['status']} outcome={row['outcome']} "
                    f"time={row['time']:.2f}s repairs={row['n_repairs']}")
    finally:
        for runner in runners:
            runner.close()
    cases = keeper.cases()
    if out is not None:
        save_results(rows, out, trace_cases=cases)
    return rows, cases


def write_summaries(df: pd.DataFrame, out: Path) -> Dict[str, pd.DataFrame]:
    tables = {
        "summary": summarize(df, ("method", "difficulty")),
        "summary_heuristics": summarize(df, ("method", "heuristic", "difficulty")),
        "outcomes": outcome_table(df),
        "stability": seed_stability(df),
        "rule_profile": rule_violation_profile(df),
    }
    pair_tables, pair_summaries = [], []
    for a, b in (("ltn", "lbm"), ("ltn+maxsat", "lbm+maxsat")):
        if {a, b} <= set(df.method):
            pairs = pairwise(df, a, b)
            pair_tables.append(pairs)
            pair_summaries.append(pairwise_summary(pairs))
    if pair_tables:
        tables["pairwise"] = pd.concat(pair_tables, ignore_index=True)
        tables["pairwise_summary"] = pd.concat(pair_summaries, ignore_index=True)
    for name, table in tables.items():
        table.to_csv(out.with_suffix(f".{name}.csv"), index=False)
    return tables


def main(argv=None, *, expected_size=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--benchmark", type=Path, default=Path("data/sample_boards.csv"))
    ap.add_argument("--out", type=Path, default=Path("resultados/4x4/results.csv"))
    ap.add_argument("--methods", nargs="+", choices=METHODS, default=METHODS)
    ap.add_argument("--heuristics", nargs="+", choices=HEURISTICS, default=HEURISTICS)
    ap.add_argument("--timeout", type=float, default=120.0)
    ap.add_argument("--seeds", nargs="+", type=int, default=[0, 1, 2])
    ap.add_argument("--seed", type=int, help="atalho para uma única seed")
    ap.add_argument("--resume", action="store_true", help="retoma pelo histórico salvo")
    ap.add_argument("--workers", type=int, default=1,
                    help="processos trabalhadores em paralelo (1 thread torch cada)")
    ap.add_argument("--trace-cases-per-group", type=int, default=1,
                    help="casos com traces integrais por (método, heurística)")
    ap.add_argument("--summarize-only", action="store_true",
                    help="só regera as tabelas a partir de um --out já existente")
    args = ap.parse_args(argv)
    if args.workers < 1 or args.trace_cases_per_group < 0:
        ap.error("--workers deve ser >= 1 e --trace-cases-per-group >= 0")
    if args.summarize_only:
        frame = load_results(args.out)
        if expected_size and not frame.initial_board.map(lambda b: len(b) == expected_size).all():
            ap.error(f"Resultados incompatíveis com {expected_size}x{expected_size}")
        tables = write_summaries(frame, args.out)
    else:
        seeds = [args.seed] if args.seed is not None else args.seeds
        bench = load_benchmark(args.benchmark)
        if expected_size and len(bench.board.iloc[0]) != expected_size:
            ap.error(f"Benchmark incompatível com {expected_size}x{expected_size}")
        start = time.perf_counter()
        rows, cases = run_benchmark(bench, args.methods, args.heuristics, seeds, args.timeout,
                                    args.workers, args.out, args.trace_cases_per_group, resume=args.resume)
        tables = write_summaries(pd.DataFrame(rows), args.out)
        print(f"\n{len(rows)} execuções em {time.perf_counter() - start:.1f} s; "
              f"{len(cases)} caso(s) completo(s) de reparo em "
              f"{args.out.with_suffix('.repair_traces.json')}")
    with pd.option_context("display.width", 200, "display.max_columns", 40):
        print("\n=== Resumo por método e dificuldade ===")
        print(tables["summary"][["method", "difficulty", "runs", "success_rate",
                                 "original_success_rate", "relaxed_success_rate",
                                 "timeout_rate", "time_mean", "time_var",
                                 "iterations_mean", "n_viol_mean", "n_repairs_mean"]]
              .to_string(index=False))
        print("\n=== Desfechos ===")
        print(tables["outcomes"].to_string(index=False))
        if "pairwise_summary" in tables:
            print("\n=== Comparação par a par ===")
            print(tables["pairwise_summary"].to_string(index=False))


if __name__ == "__main__":
    main()
