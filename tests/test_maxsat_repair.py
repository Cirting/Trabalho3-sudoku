import copy
import random
import pytest
from sudoku.kb import build_kb
from sudoku.maxsat_repair import (repair, heuristic_degree, heuristic_random,
    heuristic_greedy, count_violations)

VALID = [[1,4,2,3],[3,2,4,1],[2,3,1,4],[4,1,3,2]]
BAD = [[4,4,2,3],[3,2,4,1],[2,3,1,4],[4,1,3,2]]


def test_degree_counts_cells_once_per_clause():
    clauses = [[(1,1,1,1),(1,1,2,1),(1,2,1,1)], [(1,2,2,1)]]
    assert heuristic_degree(BAD, clauses, [0,1]) == [(1,2)]
    assert heuristic_degree(BAD, clauses, [], k=2) == []


def test_random_seed_and_unique_candidates():
    clauses = build_kb(BAD)
    a = heuristic_random(BAD, clauses, list(range(448)), k=16, rng=random.Random(2))
    b = heuristic_random(BAD, clauses, list(range(448)), k=16, rng=random.Random(2))
    assert a == b and len(set(a)) == 16


def test_greedy_matches_reset_scores_without_mutation():
    clauses = build_kb(BAD)
    original = copy.deepcopy(BAD)
    from sudoku.maxsat_repair import violated_clauses, _cells_of_clause
    violated = violated_clauses(BAD, clauses)
    candidates = {cell for i in violated for cell in _cells_of_clause(clauses[i])}
    scores = {}
    for r,c in candidates:
        board = copy.deepcopy(BAD)
        board[r-1][c-1] = 0
        scores[r,c] = count_violations(board, clauses)
    assert heuristic_greedy(BAD, clauses, violated, k=16) == sorted(scores, key=lambda c:(scores[c],c))
    assert BAD == original


def test_solved_board_and_history_isolation():
    result = repair(VALID, lambda b: {'board': b}, verbose=False)
    assert result['solved'] and result['n_repairs'] == 0
    assert result['history'][0]['reset_cells'] == []
    result['board'][0][0] = 0
    assert result['history'][0]['board'] == VALID


def test_budget_and_seed():
    def failing(b):
        return {'board': copy.deepcopy(BAD)}
    a = repair(BAD, failing, heuristic='random', seed=7, max_iter=2, verbose=False)
    b = repair(BAD, failing, heuristic='random', seed=7, max_iter=2, verbose=False)
    assert a == b and not a['solved']
    assert a['n_repairs'] == 2 and len(a['history']) == 3
    assert a['history'][-1]['reset_cells'] == []
    assert repair(BAD, failing, max_iter=0, verbose=False)['n_repairs'] == 0


@pytest.mark.parametrize('method', ['ltn', 'lbm'])
def test_real_solver_repairs_conflicting_clue(method):
    if method == 'ltn':
        from sudoku.ltn_solver import solve
        solver = lambda b: solve(b, max_iter=500, seed=0)
    else:
        from sudoku.lbm_solver import LogicalBoltzmannMachine
        solver = lambda b: LogicalBoltzmannMachine(build_kb(b)).solve(b, seed=0)
    original = copy.deepcopy(BAD)
    clauses = build_kb(BAD)
    result = repair(BAD, solver, clauses=clauses, max_iter=3, verbose=False)
    assert result['solved'] and result['n_repairs'] >= 1
    assert result['history'][0]['n_viol'] > 0
    assert result['history'][-1]['n_viol'] == 0
    assert len(result['history']) == result['n_repairs'] + 1
    assert clauses == build_kb(BAD) and BAD == original
    for i, entry in enumerate(result['history']):
        assert entry['iter'] == i
        assert entry['original_clues'] == original
        assert entry['n_viol'] == count_violations(entry['board'], build_kb(entry['active_clues']))
        if i:
            previous = result['history'][i-1]
            for r,c in previous['reset_cells']:
                assert entry['active_clues'][r-1][c-1] == 0
                assert (r,c) in entry['relaxed_cells']
    assert count_violations(result['board'], build_kb([[0]*4 for _ in range(4)])) == 0
    assert count_violations(result['board'], build_kb(original)) > 0
