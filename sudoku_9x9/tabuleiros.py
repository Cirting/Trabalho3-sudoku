"""Gera data/benchmark_9x9_busca.csv: 15 tabuleiros 9x9 independentes do benchmark.

Cinco com 36 pistas (easy) e cinco com 26 (medium), de solução única, e cinco
com 30 pistas e sem solução (hard), com uma pista trocada. As grades completas
são sorteadas e nenhuma coincide com as de data/benchmark_9x9.csv nem entre si.
Os tabuleiros entram na ordem do sorteio, sem olhar o resultado dos métodos.

Uso:  python -m sudoku_9x9.tabuleiros
"""
from __future__ import annotations
import argparse
import random
from pathlib import Path

from sudoku.boards import make_puzzle, read_csv, write_csv
from .estrategias import gerar_sem_solucao, hibrido

NIVEIS = [("easy", 36), ("medium", 26), ("hard", 30)]


def gerar(seed=2027, por_nivel=5):
    rng = random.Random(seed)
    usadas = {str(hibrido(x["board"])[0]) for x in read_csv("data/benchmark_9x9.csv")}
    itens = []
    for nivel, pistas in NIVEIS:
        feitos = 0
        while feitos < por_nivel:
            board = make_puzzle(9, pistas, rng)
            grade = str(hibrido(board)[0])
            if grade in usadas:
                continue
            usadas.add(grade)
            if nivel == "hard":
                board = gerar_sem_solucao(board, rng)
            itens.append({"board": board, "difficulty": nivel})
            feitos += 1
    return itens


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--seed", type=int, default=2027)
    ap.add_argument("--out", type=Path, default=Path("data/benchmark_9x9_busca.csv"))
    a = ap.parse_args()
    write_csv(gerar(a.seed), a.out)
