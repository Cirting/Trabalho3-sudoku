"""Experimentos do bônus 9x9 (reaproveita o harness de sudoku/experiments.py).

Uso:
    python -m sudoku_9x9.experiments            # benchmark padrão abaixo
    python -m sudoku_9x9.experiments --seeds 0 1 2 --timeout 600

O harness detecta o tamanho do tabuleiro (81 valores por linha) e usa a KB e
os solvers deste pacote. Padrões: data/benchmark_9x9.csv, seed 0, timeout
300 s, saída resultados/9x9/results_9x9.csv (+ arquivos auxiliares).
"""
import sys

from sudoku.experiments import main as _main

DEFAULTS = ["--benchmark", "data/benchmark_9x9.csv", "--out", "resultados/9x9/results_9x9.csv",
            "--seeds", "0", "--timeout", "300"]


def main(argv=None):
    """Argumentos explícitos sobrescrevem os padrões (o último valor vence)."""
    _main(DEFAULTS + list(sys.argv[1:] if argv is None else argv), expected_size=9)


if __name__ == "__main__":
    main()
