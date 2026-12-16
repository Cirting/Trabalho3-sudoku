import math

import ltn
import pytest
import torch

from sudoku.ltn_solver import (
    LTNSudoku,
    compute_R2,
    compute_R3,
    compute_R4,
    extract_solution,
    ltn_loss,
    prefilled_loss,
    solve,
)


@pytest.fixture
def board():
    return [[1, 0, 0, 4], [0, 4, 1, 0], [2, 0, 0, 3], [0, 3, 2, 0]]


def test_solve_produces_valid_sudoku_and_preserves_clues(board):
    original = [row[:] for row in board]
    result = solve(board, seed=0)
    solution = result["board"]
    expected = {1, 2, 3, 4}

    assert torch.tensor(solution).shape == (4, 4)
    assert all(isinstance(value, int) and 1 <= value <= 4
               for row in solution for value in row)
    assert all(board[r][c] == 0 or solution[r][c] == board[r][c]
               for r in range(4) for c in range(4))
    assert all(set(row) == expected for row in solution)
    assert all({solution[r][c] for r in range(4)} == expected for c in range(4))
    assert all({solution[r + dr][c + dc] for dr in range(2) for dc in range(2)} == expected
               for r in (0, 2) for c in (0, 2))
    assert board == original
    assert result["converged"]
    assert 0 <= result["iters"] <= 2000
    assert len(result["trace"]) == result["iters"] + 1
    assert result["loss"] == result["trace"][-1]["loss"]
    assert result["sat"] == result["trace"][-1]["sat"]
    assert all(math.isfinite(step["loss"]) and math.isfinite(step["sat"])
               for step in result["trace"])


@pytest.mark.parametrize("logit", [-1000.0, 0.0, 1000.0])
def test_loss_formula_and_gradients_are_finite(board, logit):
    model = LTNSudoku()
    with torch.no_grad():
        model.x_tensor.fill_(logit)
    rule_loss = ltn_loss(model, board, lambda_prefilled=0.0)
    loss = ltn_loss(model, board, lambda_prefilled=10.0)

    assert loss.ndim == 0
    assert torch.isfinite(loss)
    assert torch.allclose(loss, rule_loss + 10.0 * prefilled_loss(model.x_tensor, board))
    loss.backward()
    assert model.x_tensor.grad is not None
    assert torch.isfinite(model.x_tensor.grad).all()


def test_extract_solution_uses_argmax_and_keeps_clues(board):
    model = LTNSudoku()
    with torch.no_grad():
        model.x_tensor.copy_(torch.tensor([-2.0, 3.0, 1.0, 0.0]).expand(4, 4, 4))
    solution = extract_solution(model, board)

    assert solution == [[value if value else 2 for value in row] for row in board]


def test_seed_reproduces_short_optimization(board):
    first = solve(board, max_iter=3, seed=17)
    second = solve(board, max_iter=3, seed=17)

    assert first == second
    assert first["iters"] <= 3


def test_zero_budget_and_conflicting_clues_do_not_claim_convergence():
    board = [[1, 1, 0, 0], [0, 0, 0, 0], [0, 0, 0, 0], [0, 0, 0, 0]]
    initial = solve(board, max_iter=0, seed=0)
    trained = solve(board, max_iter=3, seed=0)

    assert initial["iters"] == 0
    assert len(initial["trace"]) == 1
    assert trained["iters"] == 3
    for result in (initial, trained):
        assert not result["converged"]
        assert result["board"][0][:2] == [1, 1]
        assert math.isfinite(result["loss"])


def _model_for(grid):
    model = LTNSudoku()
    one_hot = torch.nn.functional.one_hot(torch.tensor(grid) - 1, num_classes=4)
    with torch.no_grad():
        model.x_tensor.copy_(one_hot * 24.0 - 12.0)
    return model


def _rule_values(model):
    names = ("r", "c", "k", "r1", "r2", "c1", "c2", "b")
    r, c, k, r1, r2, c1, c2, b = (
        ltn.Variable(name, torch.arange(4), add_batch_dim=False) for name in names
    )
    dr, dc, dr1, dc1, dr2, dc2 = (
        ltn.Variable(name, torch.arange(2), add_batch_dim=False)
        for name in ("dr", "dc", "dr1", "dc1", "dr2", "dc2")
    )
    predicate = ltn.Predicate(func=lambda r, c, k: model.x(r, c, k))
    block_predicate = ltn.Predicate(func=lambda b, dr, dc, k: model.x_block(b, dr, dc, k))
    return [rule.value.item() for rule in (
        compute_R2(predicate, r, c, k, c1, c2),
        compute_R3(predicate, r, c, k, r1, r2),
        compute_R4(block_predicate, b, k, dr, dc, dr1, dc1, dr2, dc2),
    )]


def test_rules_distinguish_axes_and_same_row_or_column_block_duplicates():
    valid = [[1, 2, 3, 4], [3, 4, 1, 2], [2, 1, 4, 3], [4, 3, 2, 1]]
    assert all(value > 0.99 for value in _rule_values(_model_for(valid)))
    rows = _rule_values(_model_for([[1, 2, 3, 4]] * 4))
    columns = _rule_values(_model_for([[value] * 4 for value in range(1, 5)]))
    assert rows[0] > 0.99 and rows[1] < 0.9
    assert columns[1] > 0.99 and columns[0] < 0.9

    # Keep every value present, adding a second true location for value 1.
    # These pairs share an axis and must still violate block uniqueness.
    for r, c in ((0, 1), (1, 0)):
        model = _model_for(valid)
        with torch.no_grad():
            model.x_tensor[r, c, 0] = 12.0
        assert _rule_values(model)[2] < 0.9
