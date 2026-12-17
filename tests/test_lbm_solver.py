import numpy as np
from sudoku.kb import build_kb
from sudoku.lbm_solver import LogicalBoltzmannMachine, board_to_state, state_to_board

BOARD = [[1,0,0,0],[0,0,4,0],[0,3,0,0],[0,0,0,2]]
VALID = [[1,4,2,3],[3,2,4,1],[2,3,1,4],[4,1,3,2]]


def test_conversion_and_energy():
    model = LogicalBoltzmannMachine(build_kb(BOARD))
    x = board_to_state(VALID, noise=0)
    assert x.shape == (64,)
    assert state_to_board(x, [[0]*4 for _ in range(4)]) == VALID
    assert model.energy(x) == 0
    assert model.n_violations(x) == 0
    invalid = np.zeros(64)
    assert np.isfinite(model.energy(invalid))
    assert model.n_violations(invalid) == 68
    assert model.energy(invalid) == 680
    assert model.energy(x) < model.energy(invalid)


def test_literal_polarity_and_product():
    model = LogicalBoltzmannMachine([[(1,1,1,1),(1,1,2,-1)]], lam=2)
    x = np.zeros(64)
    x[0], x[1] = 0.25, 0.8
    assert np.isclose(model.clause_violation(x, 0), 0.75*0.8)
    assert np.isclose(model.energy(x), 1.2)


def test_solve_and_reproducibility():
    model = LogicalBoltzmannMachine(build_kb(BOARD))
    first = model.solve(BOARD, seed=0)
    second = model.solve(BOARD, seed=0)
    assert np.array_equal(first['x'], second['x'])
    assert first['trace'] == second['trace']
    result = first['board']
    assert np.asarray(result).shape == (4,4)
    assert all(1 <= v <= 4 for row in result for v in row)
    assert all(not BOARD[r][c] or result[r][c] == BOARD[r][c]
               for r in range(4) for c in range(4))
    assert all(set(row) == {1,2,3,4} for row in result)
    assert all(set(col) == {1,2,3,4} for col in zip(*result))
    assert all({result[r+dr][c+dc] for dr in range(2) for dc in range(2)} == {1,2,3,4}
               for r in (0,2) for c in (0,2))
    assert first['energy'] == 0 and first['n_viol'] == 0
    assert first['steps'] <= 60000 and first['restarts'] <= 3
    assert first['energy'] == model.energy(first['x'])
    assert all(np.isfinite(energy) for run in first['trace'] for _,energy,_ in run['trace'])


def test_zero_budget_preserves_clues():
    model = LogicalBoltzmannMachine(build_kb(BOARD))
    result = model.solve(BOARD, n_steps=0)
    assert result['steps'] == 0
    assert all(not BOARD[r][c] or result['board'][r][c] == BOARD[r][c]
               for r in range(4) for c in range(4))
