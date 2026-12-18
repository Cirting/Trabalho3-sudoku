"""Testes das estratégias extras (propagação, RC2 e híbrido)."""
from sudoku.boards import count_solutions, read_csv
from sudoku.estrategias import VAZIO, hibrido, propagar, relaxamento_minimo, _lbm
from sudoku.kb import build_kb
from sudoku.maxsat_repair import count_violations

ITENS = read_csv("data/benchmark_4x4.csv")


def test_propagacao_e_correta():
    for item in ITENS:
        board = item["board"]
        deduzido, conflito = propagar(board)
        assert not conflito or count_solutions(board) == 0
        if all(all(linha) for linha in deduzido):
            assert count_violations(deduzido, build_kb(board)) == 0


def test_rc2_relaxa_so_sem_solucao():
    for item in ITENS:
        board = [linha[:] for linha in item["board"]]
        soltas = relaxamento_minimo(board)
        assert (count_solutions(board) == 0) == bool(soltas)
        for r, c in soltas:
            board[r][c] = 0
        assert count_solutions(board) > 0



def test_conjunto_sem_solucao_relaxa_uma_pista():
    for item in read_csv("data/benchmark_4x4_sem_solucao.csv"):
        assert count_solutions(item["board"]) == 0
        assert len(relaxamento_minimo(item["board"])) == 1


def test_hibrido_preserva_pistas_quando_ha_solucao():
    for item in ITENS:
        board = item["board"]
        saida, relaxadas, _ = hibrido(board, _lbm)
        assert count_violations(saida, build_kb(VAZIO)) == 0
        if count_solutions(board):
            assert not relaxadas
            assert count_violations(saida, build_kb(board)) == 0
