"""Laço de reparo inspirado em MaxSAT (raciocínio simbólico sobre a KB).

Uso:
    from .maxsat_repair import repair
    result = repair(
        board     = [[1,0,0,0],[0,0,4,0],[0,3,0,0],[0,0,0,2]],
        solver_fn = lambda b: ltn_solve(b, max_iter=500),
        clauses   = build_kb(board),
        heuristic = 'degree',    # 'degree' | 'random' | 'greedy'
        max_iter  = 10,
    )
"""
from __future__ import annotations
import copy
import random
from typing import Callable, Dict, List, Tuple
from .kb import Clause, build_kb, N


def _eval_literal(board, lit):
    r, c, k, sign = lit
    cell = board[r - 1][c - 1]
    if cell == 0:
        return 0
    is_true = (cell == k)
    return int(is_true) if sign == +1 else int(not is_true)


def clause_satisfied(board, clause) -> bool:
    return any(_eval_literal(board, lit) for lit in clause)


def count_violations(board, clauses) -> int:
    return sum(1 for cl in clauses if not clause_satisfied(board, cl))


def violated_clauses(board, clauses) -> List[int]:
    return [i for i, cl in enumerate(clauses)
            if not clause_satisfied(board, cl)]


def _cells_of_clause(clause):
    seen = set()
    cells = []
    for (r, c, _, _) in clause:
        if (r, c) not in seen:
            seen.add((r, c))
            cells.append((r, c))
    return cells


# Heurísticas
def heuristic_degree(board, clauses, violadas, k=1):
    """Reseta as k células em mais cláusulas violadas."""
    counts = {}
    for i in violadas:
        for cell in _cells_of_clause(clauses[i]):
            counts[cell] = counts.get(cell, 0) + 1
    return sorted(counts, key=lambda cell: (-counts[cell], cell))[:max(0, k)]


def heuristic_random(board, clauses, violadas, k=1, rng=None):
    """Escolhe k células aleatórias entre as violadas."""
    rng = random.Random() if rng is None else rng
    cells = sorted({cell for i in violadas for cell in _cells_of_clause(clauses[i])})
    return rng.sample(cells, min(max(0, k), len(cells)))


def heuristic_greedy(board, clauses, violadas, k=1):
    """Para cada célula candidata, testa reset e conta violações restantes;
    escolhe as k que mais reduzem."""
    cells = sorted({cell for i in violadas for cell in _cells_of_clause(clauses[i])})
    scores = {}
    for r, c in cells:
        candidate = copy.deepcopy(board)
        candidate[r - 1][c - 1] = 0
        scores[r, c] = count_violations(candidate, clauses)
    return sorted(cells, key=lambda cell: (scores[cell], cell))[:max(0, k)]


HEURISTICS = {
    'degree': heuristic_degree,
    'random': heuristic_random,
    'greedy': heuristic_greedy,
}


# Laço principal
def repair(board, solver_fn, clauses=None, heuristic="degree",
           max_iter=10, k_reset=1, seed=0, verbose=True) -> Dict:
    """Laço de reparo estilo MaxSAT.

    Retorna dict: 'solved', 'board', 'n_repairs', 'history'.
    O 'history' é lista de dicts com 'iter', 'n_viol', 'reset_cells',
    'board'. Deve ser mostrado no relatório.
    """
    if heuristic not in HEURISTICS:
        raise ValueError("Unknown repair heuristic")
    if max_iter < 0 or k_reset < 1:
        raise ValueError("max_iter must be nonnegative and k_reset positive")
    original = copy.deepcopy(board)
    active = copy.deepcopy(board)
    active_clauses = copy.deepcopy(build_kb(board) if clauses is None else clauses)
    rng = random.Random(seed)
    history, relaxed = [], []
    n_repairs = 0
    for iteration in range(max_iter + 1):
        # Only active original clues are passed back; predictions never become clues.
        output = solver_fn(copy.deepcopy(active))
        solution = copy.deepcopy(output["board"] if isinstance(output, dict) else output)
        violations = violated_clauses(solution, active_clauses)
        entry = {"iter": iteration, "n_viol": len(violations), "reset_cells": [],
                 "board": copy.deepcopy(solution), "active_clues": copy.deepcopy(active),
                 "original_clues": copy.deepcopy(original), "relaxed_cells": list(relaxed)}
        history.append(entry)
        if verbose:
            print(f"iter={iteration} n_viol={len(violations)}")
        if not violations or iteration == max_iter:
            break
        choose = HEURISTICS[heuristic]
        kwargs = {"rng": rng} if heuristic == "random" else {}
        ranked = choose(solution, active_clauses, violations, k=N*N, **kwargs)
        selected = [(r, c) for r, c in ranked if active[r-1][c-1] != 0][:k_reset]
        if not selected:
            break
        entry["reset_cells"] = list(selected)
        for r, c in selected:
            unit = [(r, c, active[r-1][c-1], +1)]
            active_clauses = [cl for cl in active_clauses if cl != unit]
            active[r-1][c-1] = 0
            relaxed.append((r, c))
        n_repairs += 1
    return {"solved": not violations, "board": solution,
            "n_repairs": n_repairs, "history": history}
