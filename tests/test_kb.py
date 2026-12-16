from collections import Counter
from itertools import product

import pytest

from sudoku.kb import (
    build_kb,
    clause_block_has_value,
    clause_block_unique,
    clause_cell_has_value,
    clause_cell_unique,
    clause_col_has_value,
    clause_col_unique,
    clause_prefilled,
    clause_row_has_value,
    clause_row_unique,
)


def test_empty_board_has_448_clauses():
    board = [[0] * 4 for _ in range(4)]
    clauses = build_kb(board)

    assert len(clauses) == 448
    assert Counter(map(len, clauses)) == {4: 64, 2: 384}
    assert clause_prefilled(board) == []
    for clause in clauses:
        for literal in clause:
            assert isinstance(literal, tuple) and len(literal) == 4
            assert all(1 <= index <= 4 for index in literal[:3])
            assert literal[3] in (-1, +1)


def test_four_clues_add_four_positive_units():
    board = [[1, 0, 0, 0], [0, 4, 0, 0], [0, 0, 4, 0], [0, 0, 0, 1]]
    original = [row[:] for row in board]
    expected = [[(1, 1, 1, +1)], [(2, 2, 4, +1)],
                [(3, 3, 4, +1)], [(4, 4, 1, +1)]]
    clauses = build_kb(board)

    assert len(clauses) == 452
    assert clause_prefilled(board) == expected
    assert clauses == build_kb([[0] * 4 for _ in range(4)]) + expected
    assert board == original


@pytest.mark.parametrize(
    "has_value, unique, args, variables",
    [
        (clause_cell_has_value, clause_cell_unique, (2, 3),
         [(2, 3, 1), (2, 3, 2), (2, 3, 3), (2, 3, 4)]),
        (clause_row_has_value, clause_row_unique, (2, 3),
         [(2, 1, 3), (2, 2, 3), (2, 3, 3), (2, 4, 3)]),
        (clause_col_has_value, clause_col_unique, (2, 3),
         [(1, 2, 3), (2, 2, 3), (3, 2, 3), (4, 2, 3)]),
        (clause_block_has_value, clause_block_unique, (4, 3),
         [(3, 3, 3), (3, 4, 3), (4, 3, 3), (4, 4, 3)]),
    ],
    ids=["R1", "R2", "R3", "R4"],
)
def test_rule_group_requires_exactly_one_value(has_value, unique, args, variables):
    positive = has_value(*args)
    negative = unique(*args)

    assert positive == [(*variable, +1) for variable in variables]
    assert len(negative) == 6
    assert all(len(clause) == 2 and all(lit[3] == -1 for lit in clause)
               for clause in negative)
    for values in product((False, True), repeat=4):
        assignment = dict(zip(variables, values))
        satisfied = all(
            any(assignment[lit[:3]] == (lit[3] == +1) for lit in clause)
            for clause in [positive] + negative
        )
        assert satisfied == (sum(values) == 1)
