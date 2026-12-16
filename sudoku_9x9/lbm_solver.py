"""Solucionador LBM para Sudoku 9x9 (bônus): mesma energia e SA do 4x4, N=9.

Diferenças em relação a ``sudoku/lbm_solver.py`` (apenas de implementação e
orçamento, o algoritmo é o mesmo):

* ``sample`` calcula phi_i das cláusulas afetadas por um movimento de forma
  vetorizada (numpy). Propostas, critério de Metropolis, cronograma de
  temperatura e sequência de números aleatórios são idênticos aos de
  ``sample_reference`` (cópia literal do laço do 4x4); o teste
  ``test_vectorized_sampler_matches_reference`` verifica traces idênticos.
* Orçamento padrão ``n_steps=100_000`` por reinício (o 4x4 usa 20 000 para
  64 variáveis; aqui são 729 variáveis). Fixado a priori pelo tamanho do
  problema e limitado pelo timeout, não ajustado no benchmark.
"""
from __future__ import annotations
import numpy as np
from typing import List
from .kb import Clause, var_index, N

N_STEPS_9X9 = 100_000


class LogicalBoltzmannMachine:
    def __init__(self, clauses: List[Clause], lam: float = 10.0):
        if not np.isfinite(lam) or lam <= 0:
            raise ValueError("lam must be finite and positive")
        self.clauses = clauses
        self.lam = lam
        self._clause_idx = self._precompute()
        self._build_arrays()

    def _precompute(self):
        """Para cada cláusula, lista de (idx0, sign)."""
        return [[(var_index(r, c, k) - 1, sign) for r, c, k, sign in clause]
                for clause in self.clauses]

    def _build_arrays(self):
        """Representação densa (C x L) das cláusulas para avaliação vetorizada."""
        n_clauses = len(self._clause_idx)
        width = max((len(cl) for cl in self._clause_idx), default=1)
        self._lit_idx = np.zeros((n_clauses, width), dtype=np.int64)
        self._lit_pos = np.zeros((n_clauses, width), dtype=bool)
        self._lit_mask = np.zeros((n_clauses, width), dtype=bool)
        affected = [[] for _ in range(N ** 3)]
        for i, clause in enumerate(self._clause_idx):
            for j, (idx, sign) in enumerate(clause):
                self._lit_idx[i, j] = idx
                self._lit_pos[i, j] = sign == 1
                self._lit_mask[i, j] = True
                affected[idx].append(i)
        self._affected = [np.unique(np.asarray(a, dtype=np.int64)) for a in affected]

    def _phi(self, x: np.ndarray, rows) -> np.ndarray:
        """phi_i(x) = PROD (1 - val_x(l)) para as cláusulas `rows` (vetorizado)."""
        values = x[self._lit_idx[rows]]
        lit_val = np.where(self._lit_pos[rows], values, 1.0 - values)
        return np.where(self._lit_mask[rows], 1.0 - lit_val, 1.0).prod(axis=1)

    def clause_violation(self, x: np.ndarray, i: int) -> float:
        """phi_i(x) = PROD (1 - val_x(l))."""
        return float(np.prod([1.0 - (x[idx] if sign == 1 else 1.0 - x[idx])
                              for idx, sign in self._clause_idx[i]]))

    def energy(self, x: np.ndarray) -> float:
        """E(x) = lambda * SUM_i phi_i(x)."""
        x = np.asarray(x, dtype=float).reshape(-1)
        return float(self.lam * self._phi(x, slice(None)).sum())

    def n_violations(self, x: np.ndarray) -> int:
        """Número de cláusulas violadas."""
        x = np.asarray(x, dtype=float).reshape(-1)
        return int(np.count_nonzero(self._phi(x, slice(None)) > 0))

    def sample(self, x_init, n_steps=20_000, tau_init=5.0, tau_final=0.05,
               rng=None, fixed=None):
        """SA com Metropolis-Hastings (vetorizado). Retorna (best_x, best_energy, trace).
        O trace é lista de (step, energy, n_viol)."""
        if n_steps < 0 or tau_init <= 0 or tau_final <= 0:
            raise ValueError("Invalid annealing schedule")
        rng = np.random.default_rng() if rng is None else rng
        x = np.array(x_init, dtype=float, copy=True).reshape(N ** 3)
        if not np.all((x == 0) | (x == 1)):
            raise ValueError("Sampling requires a binary state")
        fixed = np.zeros(N ** 3, dtype=bool) if fixed is None else np.asarray(fixed, dtype=bool)
        free = np.flatnonzero(~fixed)
        violations = self._phi(x, slice(None))
        n_viol = int(np.count_nonzero(violations))
        energy = float(self.lam * violations.sum())
        best_x, best_energy = x.copy(), energy
        trace = [(0, energy, n_viol)]
        for step in range(1, n_steps + 1):
            if not len(free) or best_energy == 0:
                break
            idx = int(rng.choice(free))
            changed = [idx]
            # Symmetric one-bit and two-bit proposals; pairs allow value swaps.
            peers = [j for j in range(idx // N * N, idx // N * N + N)
                     if j != idx and not fixed[j]]
            if peers and rng.random() < 0.5:
                changed.append(int(rng.choice(peers)))
            touched = (self._affected[changed[0]] if len(changed) == 1 else
                       np.union1d(self._affected[changed[0]], self._affected[changed[1]]))
            x[changed] = 1 - x[changed]
            proposed = self._phi(x, touched)
            current = violations[touched]
            delta = float(self.lam * (proposed.sum() - current.sum()))
            fraction = (step - 1) / max(1, n_steps - 1)
            tau = tau_init * (tau_final / tau_init) ** fraction
            if delta <= 0 or rng.random() < np.exp(-delta / tau):
                n_viol += int(np.count_nonzero(proposed)) - int(np.count_nonzero(current))
                violations[touched] = proposed
                energy = float(self.lam * violations.sum())
                if energy < best_energy:
                    best_x, best_energy = x.copy(), energy
            else:
                x[changed] = 1 - x[changed]
            trace.append((step, energy, n_viol))
        return best_x, best_energy, trace

    def sample_reference(self, x_init, n_steps=20_000, tau_init=5.0, tau_final=0.05,
                         rng=None, fixed=None):
        """Laço original do 4x4, sem vetorização (referência para testes)."""
        if n_steps < 0 or tau_init <= 0 or tau_final <= 0:
            raise ValueError("Invalid annealing schedule")
        rng = np.random.default_rng() if rng is None else rng
        x = np.array(x_init, dtype=float, copy=True).reshape(N ** 3)
        if not np.all((x == 0) | (x == 1)):
            raise ValueError("Sampling requires a binary state")
        fixed = np.zeros(N ** 3, dtype=bool) if fixed is None else np.asarray(fixed, dtype=bool)
        free = np.flatnonzero(~fixed)
        affected = [set() for _ in range(N ** 3)]
        for i, clause in enumerate(self._clause_idx):
            for idx, _ in clause:
                affected[idx].add(i)
        violations = np.array([self.clause_violation(x, i) for i in range(len(self.clauses))])
        energy = float(self.lam * violations.sum())
        best_x, best_energy = x.copy(), energy
        trace = [(0, energy, int(np.count_nonzero(violations)))]
        for step in range(1, n_steps + 1):
            if not len(free) or best_energy == 0:
                break
            idx = int(rng.choice(free))
            changed = [idx]
            peers = [j for j in range(idx // N * N, idx // N * N + N)
                     if j != idx and not fixed[j]]
            if peers and rng.random() < 0.5:
                changed.append(int(rng.choice(peers)))
            touched = sorted(set().union(*(affected[j] for j in changed)))
            x[changed] = 1 - x[changed]
            proposed = np.array([self.clause_violation(x, i) for i in touched])
            delta = float(self.lam * (proposed.sum() - violations[touched].sum()))
            fraction = (step - 1) / max(1, n_steps - 1)
            tau = tau_init * (tau_final / tau_init) ** fraction
            if delta <= 0 or rng.random() < np.exp(-delta / tau):
                violations[touched] = proposed
                energy = float(self.lam * violations.sum())
                if energy < best_energy:
                    best_x, best_energy = x.copy(), energy
            else:
                x[changed] = 1 - x[changed]
            trace.append((step, energy, int(np.count_nonzero(violations))))
        return best_x, best_energy, trace

    def solve(self, board, n_restarts=3, n_steps=N_STEPS_9X9, seed=0) -> dict:
        """Retorna dict com 'x', 'board', 'energy', 'n_viol', 'trace'."""
        if n_restarts < 1:
            raise ValueError("n_restarts must be positive")
        rng = np.random.default_rng(seed)
        fixed = np.repeat(np.asarray(board).reshape(-1) != 0, N)
        runs = []
        best_x, best_energy = None, float("inf")
        for restart in range(n_restarts):
            initial = board_to_state(board, rng=rng)
            x, energy, trace = self.sample(initial, n_steps=n_steps, rng=rng, fixed=fixed,
                                           tau_init=5.0 * self.lam, tau_final=0.05 * self.lam)
            runs.append({"restart": restart, "trace": trace})
            if energy < best_energy:
                best_x, best_energy = x, energy
            if best_energy == 0:
                break
        n_viol = self.n_violations(best_x)
        return {"x": best_x, "board": state_to_board(best_x, board),
                "energy": best_energy, "n_viol": n_viol,
                "trace": runs, "steps": sum(run["trace"][-1][0] for run in runs),
                "restarts": len(runs), "converged": n_viol == 0}


def board_to_state(board, noise=0.1, rng=None):
    """Tabuleiro 9x9 -> x (729,) com ruído Bernoulli."""
    if not 0 <= noise <= 1:
        raise ValueError("noise must lie in [0, 1]")
    rng = np.random.default_rng() if rng is None else rng
    x = np.zeros((N, N, N), dtype=float)
    for r in range(N):
        for c in range(N):
            if board[r][c]:
                x[r, c, board[r][c] - 1] = 1
            else:
                x[r, c] = rng.binomial(1, noise, size=N)
    return x.reshape(-1)


def state_to_board(x, original):
    """x (729,) -> tabuleiro 9x9 preservando fixas."""
    solution = (np.asarray(x).reshape(N, N, N).argmax(axis=-1) + 1).tolist()
    for r in range(N):
        for c in range(N):
            if original[r][c]:
                solution[r][c] = int(original[r][c])
    return solution
