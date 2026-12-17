"""Testes do bônus 9x9 (pasta sudoku_9x9/)."""
import random

import numpy as np
import pytest
import torch

from sudoku import experiments as exp
from sudoku.boards import count_solutions, make_puzzle, random_solution
from sudoku_9x9.kb import N, block_cells, block_of, build_kb, var_index
from sudoku_9x9.lbm_solver import LogicalBoltzmannMachine, board_to_state, state_to_board
from sudoku_9x9.ltn_solver import LTNSudoku, solve as ltn_solve
from sudoku_9x9.maxsat_repair import count_violations, repair

SOLUTION = random_solution(9, random.Random(7))


def _with_holes(board, cells):
    out = [row[:] for row in board]
    for r, c in cells:
        out[r][c] = 0
    return out


def _is_valid(grid):
    full = set(range(1, 10))
    return (all(set(row) == full for row in grid)
            and all({grid[r][c] for r in range(9)} == full for c in range(9))
            and all({grid[r + i][c + j] for i in range(3) for j in range(3)} == full
                    for r in (0, 3, 6) for c in (0, 3, 6)))


def test_generated_solution_is_valid_and_unique_puzzles():
    assert _is_valid(SOLUTION)
    puzzle = make_puzzle(9, 40, random.Random(3))
    assert sum(v != 0 for row in puzzle for v in row) == 40
    assert count_solutions(puzzle, limit=2) == 1


def test_kb_counts_and_indexing():
    empty = [[0] * 9 for _ in range(9)]
    assert N == 9 and len(build_kb(empty)) == 4 * 81 * (1 + 36) == 11988
    assert len(build_kb(SOLUTION)) == 11988 + 81
    assert block_cells(5) == [(r, c) for r in (4, 5, 6) for c in (4, 5, 6)]
    assert block_of(1, 1) == 1 and block_of(9, 9) == 9 and block_of(4, 7) == 6
    assert sorted(var_index(r, c, k) for r in range(1, 10) for c in range(1, 10)
                  for k in range(1, 10)) == list(range(1, 730))
    assert count_violations(SOLUTION, build_kb(SOLUTION)) == 0


def test_ltn_block_view_matches_kb_blocks():
    model = LTNSudoku()
    with torch.no_grad():
        model.x_tensor.copy_(torch.linspace(-2, 2, 729).reshape(9, 9, 9))
    for b in range(1, 10):
        for (r, c) in block_cells(b):
            dr, dc = (r - 1) % 3, (c - 1) % 3
            got = model.x_block(torch.tensor(b - 1), torch.tensor(dr), torch.tensor(dc),
                                torch.tensor(0))
            assert torch.isclose(got, torch.sigmoid(model.x_tensor[r - 1, c - 1, 0]))


def test_ltn_solves_nearly_complete_board():
    board = _with_holes(SOLUTION, [(0, 0), (4, 4), (8, 8), (2, 6)])
    result = ltn_solve(board, seed=0)
    assert result["converged"] and result["board"] == SOLUTION


def test_vectorized_sampler_matches_reference():
    board = _with_holes(SOLUTION, [(r, c) for r in range(9) for c in range(9) if (r + c) % 3 == 0])
    model = LogicalBoltzmannMachine(build_kb(board))
    fixed = np.repeat(np.asarray(board).reshape(-1) != 0, N)
    x0 = board_to_state(board, rng=np.random.default_rng(1))
    ref = model.sample_reference(x0, 1500, 50.0, 0.5, np.random.default_rng(4), fixed)
    vec = model.sample(x0, 1500, 50.0, 0.5, np.random.default_rng(4), fixed)
    assert ref[2] == vec[2] and np.array_equal(ref[0], vec[0]) and ref[1] == vec[1]
    assert model.energy(x0) == pytest.approx(
        model.lam * sum(model.clause_violation(x0, i) for i in range(len(model.clauses))))


def test_lbm_solves_easy_board_and_keeps_clues():
    board = _with_holes(SOLUTION, [(r, c) for r in range(9) for c in range(9) if (r * 9 + c) % 5 == 0])
    result = LogicalBoltzmannMachine(build_kb(board)).solve(board, seed=0)
    assert result["converged"] and result["n_viol"] == 0 and _is_valid(result["board"])
    assert all(not board[r][c] or result["board"][r][c] == board[r][c]
               for r in range(9) for c in range(9))
    assert state_to_board(board_to_state(SOLUTION, noise=0), [[0] * 9] * 9) == SOLUTION


@pytest.mark.parametrize("heuristic", ["degree", "random", "greedy"])
def test_maxsat_relaxes_contradictory_clue(heuristic):
    board = _with_holes(SOLUTION, [(0, 1), (0, 2)])
    board[0][1] = SOLUTION[0][0]  # duplica um valor na linha 1: KB insatisfazível

    def lbm(active):
        return LogicalBoltzmannMachine(build_kb(active)).solve(active, seed=0, n_steps=20_000)

    result = repair(board, lbm, heuristic=heuristic, seed=0, verbose=False)
    assert result["n_repairs"] >= 1 and result["history"][0]["n_viol"] > 0
    final = result["history"][-1]
    if result["solved"]:
        assert final["n_viol"] == 0 and _is_valid(result["board"])


def test_experiment_harness_runs_9x9(tmp_path):
    path = tmp_path / "b9.csv"
    board = _with_holes(SOLUTION, [(0, 0), (4, 4), (8, 8)])
    path.write_text(",".join(str(v) for row in board for v in row) + ",easy\n")
    bench = exp.load_benchmark(path)
    assert bench.n_clues[0] == 78 and len(bench.board[0]) == 9
    assert len(exp.rule_labels(board)) == 11988 + 78
    with exp.Runner() as runner:
        for method in exp.METHODS:
            row = exp.run_one(board, method, timeout=300, seed=0, runner=runner)
            assert row["status"] == "ok" and row["outcome"] == "solved_original"
            assert row["board"] == SOLUTION


def test_bonus_rejects_4x4_before_writing(tmp_path):
    from sudoku_9x9.experiments import main
    out = tmp_path / "bonus.csv"
    with pytest.raises(SystemExit) as error:
        main(["--benchmark", "data/sample_boards.csv", "--out", str(out)])
    assert error.value.code == 2 and not out.exists()
