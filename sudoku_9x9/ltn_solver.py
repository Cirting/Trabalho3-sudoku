"""Solucionador LTN para Sudoku 9x9 (bônus): mesma formulação do 4x4, N=9, blocos 3x3."""
from __future__ import annotations
import torch
import ltn as _ltn
from types import SimpleNamespace
from typing import List
from .kb import N, BLOCK, N_BLOCKS


if not hasattr(_ltn, "LTNObject"):
    raise ImportError("Este solver requer LTNtorch, que fornece a API ltn para PyTorch.")


class _AggregProbOr(_ltn.fuzzy_ops.AggregationOperator):
    """Disjunção existencial 1 - prod(1 - x), com gradientes para todas as opções."""

    def __call__(self, xs, dim=None, keepdim=False):
        complements = 1.0 - xs
        if dim is None:
            return 1.0 - complements.prod()
        if isinstance(dim, int):
            dim = (dim,)
        for axis in sorted(dim, reverse=True):
            complements = complements.prod(dim=axis, keepdim=keepdim)
        return 1.0 - complements


# Operadores locais: mantêm a notação fornecida em R1 sem modificar o pacote ltn.
ltn = SimpleNamespace(
    Not=_ltn.Connective(_ltn.fuzzy_ops.NotStandard()),
    And=_ltn.Connective(_ltn.fuzzy_ops.AndProd(stable=False)),
    Implies=_ltn.Connective(_ltn.fuzzy_ops.ImpliesReichenbach(stable=False)),
    Exists=_ltn.Quantifier(_AggregProbOr(), quantifier="e"),
    Forall=_ltn.Quantifier(_ltn.fuzzy_ops.AggregPMeanError(p=4), quantifier="f"),
    eq=_ltn.Predicate(func=lambda a, b: (a == b).float()),
    SatAgg=_ltn.fuzzy_ops.SatAgg(),
)


class LTNSudoku(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.x_tensor = torch.nn.Parameter(torch.zeros(N, N, N))

    def x(self, r, c, k):
        return torch.sigmoid(self.x_tensor[r.long(), c.long(), k.long()])

    def x_block(self, b, dr, dc, k):
        xb = (self.x_tensor
              .reshape(BLOCK, BLOCK, BLOCK, BLOCK, N)
              .permute(0, 2, 1, 3, 4)
              .reshape(N_BLOCKS, BLOCK, BLOCK, N))
        return torch.sigmoid(xb[b.long(), dr.long(), dc.long(), k.long()])


def compute_R1(x_fn, r, c, k, k1, k2) -> torch.Tensor:
    """R1: cada célula tem exatamente um número (FORNECIDO como referência)."""
    at_least = ltn.Exists(k, x_fn(r, c, k))
    neq      = ltn.Not(ltn.eq(k1, k2))
    both     = ltn.And(x_fn(r, c, k1), x_fn(r, c, k2))
    at_most  = ltn.Forall(k1, ltn.Forall(k2, ltn.Implies(neq, ltn.Not(both))))
    return ltn.Forall(r, ltn.Forall(c, ltn.And(at_least, at_most)))


def compute_R2(x_fn, r, c, k, c1, c2) -> torch.Tensor:
    """R2: cada número aparece exatamente uma vez por linha."""
    at_least = ltn.Exists(c, x_fn(r, c, k))
    neq = ltn.Not(ltn.eq(c1, c2))
    both = ltn.And(x_fn(r, c1, k), x_fn(r, c2, k))
    at_most = ltn.Forall(c1, ltn.Forall(c2, ltn.Implies(neq, ltn.Not(both))))
    return ltn.Forall(r, ltn.Forall(k, ltn.And(at_least, at_most)))


def compute_R3(x_fn, r, c, k, r1, r2) -> torch.Tensor:
    """R3: cada número aparece exatamente uma vez por coluna."""
    at_least = ltn.Exists(r, x_fn(r, c, k))
    neq = ltn.Not(ltn.eq(r1, r2))
    both = ltn.And(x_fn(r1, c, k), x_fn(r2, c, k))
    at_most = ltn.Forall(r1, ltn.Forall(r2, ltn.Implies(neq, ltn.Not(both))))
    return ltn.Forall(c, ltn.Forall(k, ltn.And(at_least, at_most)))


def compute_R4(x_fn_block, b, k, dr, dc, dr1, dc1, dr2, dc2) -> torch.Tensor:
    """R4: cada número aparece exatamente uma vez por bloco 3x3."""
    at_least = ltn.Exists(dr, ltn.Exists(dc, x_fn_block(b, dr, dc, k)))
    same_cell = ltn.And(ltn.eq(dr1, dr2), ltn.eq(dc1, dc2))
    neq = ltn.Not(same_cell)
    both = ltn.And(x_fn_block(b, dr1, dc1, k), x_fn_block(b, dr2, dc2, k))
    at_most = ltn.Forall(
        dr1, ltn.Forall(dc1, ltn.Forall(
            dr2, ltn.Forall(dc2, ltn.Implies(neq, ltn.Not(both)))
        ))
    )
    return ltn.Forall(b, ltn.Forall(k, ltn.And(at_least, at_most)))


def prefilled_loss(x_tensor, board):
    mask = torch.zeros_like(x_tensor)
    for r in range(N):
        for c in range(N):
            k = board[r][c]
            if k > 0:
                mask[r, c, k - 1] = 1.0
    probs = torch.sigmoid(x_tensor)
    return ((1.0 - probs) * mask).pow(2).sum()


def _rule_satisfaction(model):
    def variable(name, size=N):
        indices = torch.arange(size, device=model.x_tensor.device)
        var = _ltn.Variable(name, indices, add_batch_dim=False)
        # LTNtorch escolhe CUDA automaticamente; siga o dispositivo do modelo.
        var.value = var.value.to(model.x_tensor.device)
        return var

    r, c, k = (variable(name) for name in ("r", "c", "k"))
    r1, r2 = variable("r1"), variable("r2")
    c1, c2 = variable("c1"), variable("c2")
    k1, k2 = variable("k1"), variable("k2")
    b = variable("b", N_BLOCKS)
    dr, dc, dr1, dc1, dr2, dc2 = (
        variable(name, BLOCK) for name in ("dr", "dc", "dr1", "dc1", "dr2", "dc2")
    )
    x_fn = _ltn.Predicate(func=lambda r, c, k: model.x(r, c, k))
    x_fn_block = _ltn.Predicate(func=lambda b, dr, dc, k: model.x_block(b, dr, dc, k))
    return ltn.SatAgg(
        compute_R1(x_fn, r, c, k, k1, k2),
        compute_R2(x_fn, r, c, k, c1, c2),
        compute_R3(x_fn, r, c, k, r1, r2),
        compute_R4(x_fn_block, b, k, dr, dc, dr1, dc1, dr2, dc2),
    )


def ltn_loss(model, board, lambda_prefilled=10.0):
    """L = 1 - SatAgg(R1,R2,R3,R4) + lambda * prefilled_loss."""
    return 1.0 - _rule_satisfaction(model) + lambda_prefilled * prefilled_loss(model.x_tensor, board)


def _is_valid(solution, board):
    expected = set(range(1, N + 1))
    rows = all(set(row) == expected for row in solution)
    cols = all({solution[r][c] for r in range(N)} == expected for c in range(N))
    blocks = all(
        {solution[r + dr][c + dc] for dr in range(BLOCK) for dc in range(BLOCK)} == expected
        for r in range(0, N, BLOCK) for c in range(0, N, BLOCK)
    )
    clues = all(board[r][c] == 0 or solution[r][c] == board[r][c]
                for r in range(N) for c in range(N))
    return rows and cols and blocks and clues


def solve(board, max_iter=2000, lr=1e-2, lambda_prefilled=10.0, seed=0) -> dict:
    """Loop de treino com Adam. Retorna dict com 'board', 'sat', 'iters',
    'converged', 'trace' e 'loss'. O trace inclui o estado inicial (iter=0).

    Convergência significa um Sudoku discreto válido; esgotar o orçamento
    de iterações não garante uma solução, pois a otimização é não convexa.
    """
    if max_iter < 0:
        raise ValueError("max_iter deve ser não negativo.")
    model = LTNSudoku()
    generator = torch.Generator().manual_seed(seed)
    with torch.no_grad():
        model.x_tensor.normal_(mean=0.0, std=0.1, generator=generator)
        for r in range(N):
            for c in range(N):
                if board[r][c] != 0:
                    model.x_tensor[r, c].fill_(-4.0)
                    model.x_tensor[r, c, board[r][c] - 1] = 4.0

    optimizer = torch.optim.Adam(model.parameters(), lr=lr)
    trace = []
    for iteration in range(max_iter + 1):
        optimizer.zero_grad()
        loss = ltn_loss(model, board, lambda_prefilled)
        if not torch.isfinite(loss):
            raise FloatingPointError("Loss LTN não finita.")
        with torch.no_grad():
            penalty = prefilled_loss(model.x_tensor, board)
            sat = (1.0 - loss + lambda_prefilled * penalty).item()
            solution = extract_solution(model, board)
        trace.append({"iter": iteration, "loss": loss.item(), "sat": sat})
        converged = _is_valid(solution, board)
        if converged or iteration == max_iter:
            break
        loss.backward()
        if not torch.isfinite(model.x_tensor.grad).all():
            raise FloatingPointError("Gradiente LTN não finito.")
        optimizer.step()

    return {"board": solution, "sat": sat, "iters": iteration,
            "converged": converged, "trace": trace, "loss": loss.item()}


def extract_solution(model, board) -> List[List[int]]:
    """argmax_k sigmoid(x_tensor[r,c,k]); preserva as pistas fixas."""
    with torch.no_grad():
        solution = (torch.sigmoid(model.x_tensor).argmax(dim=-1) + 1).tolist()
    for r in range(N):
        for c in range(N):
            if board[r][c] != 0:
                solution[r][c] = int(board[r][c])
    return solution
