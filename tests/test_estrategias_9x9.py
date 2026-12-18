"""Testes das estratégias do 9x9."""
from sudoku.boards import read_csv
from sudoku.maxsat_repair import count_violations
from sudoku_9x9.estrategias import VAZIO, hibrido, lbm_por_celula, propagar, relaxamento_minimo
from sudoku_9x9.kb import build_kb

COM = [x["board"] for x in read_csv("data/benchmark_9x9.csv")]
SEM = [x["board"] for x in read_csv("data/benchmark_9x9_sem_solucao.csv")]


def test_lbm_por_celula_resolve_e_preserva_pistas():
    res = lbm_por_celula(COM[0], seed=0)
    assert res["n_viol"] == 0 == count_violations(res["board"], build_kb(COM[0]))


def test_contadores_batem_com_a_kb():
    res = lbm_por_celula(COM[8], seed=0, n_restarts=1, n_steps=200)
    assert res["n_viol"] == count_violations(res["board"], build_kb(VAZIO))


def test_propagacao_resolve_o_benchmark():
    for board in COM:
        saida, conflito = propagar(board)
        assert not conflito and count_violations(saida, build_kb(board)) == 0


def test_hibrido_relaxa_o_minimo():
    saida, relaxadas = hibrido(SEM[0])
    assert len(relaxadas) == len(relaxamento_minimo(SEM[0])) == 1
    assert count_violations(saida, build_kb(VAZIO)) == 0


def test_hibrido_resolve_onde_a_propagacao_para():
    item = read_csv("data/benchmark_9x9_busca.csv")[5]
    parcial, conflito = propagar(item["board"])
    assert not conflito and any(0 in linha for linha in parcial)
    saida, relaxadas = hibrido(item["board"])
    assert not relaxadas and count_violations(saida, build_kb(item["board"])) == 0
