"""Geração e validação de instâncias de Sudoku N x N (N = 4 ou 9).

Ferramenta auxiliar do benchmark: NÃO é um dos métodos comparados. Usa
busca exata (backtracking com MRV) apenas para
  * contar soluções de um tabuleiro (detectar instâncias inconsistentes);
  * gerar instâncias com solução única, de forma reprodutível (seed).

Uso:
    python -m sudoku.boards --n 4 --per-difficulty 8 --seed 2026 --out data/generated_4x4.csv
    python -m sudoku.boards --count data/sample_boards.csv
"""
from __future__ import annotations

import argparse
import csv
import math
import random
from pathlib import Path
from typing import Dict, List, Optional

# Número de pistas por dificuldade nas instâncias geradas.
CLUES = {4: {"easy": 8, "medium": 6, "hard": 4},
         9: {"easy": 45, "medium": 36, "hard": 30}}


def _block(n):
    b = math.isqrt(n)
    if b * b != n:
        raise ValueError("N deve ser quadrado perfeito (4, 9, ...)")
    return b


def count_solutions(board: List[List[int]], limit: int = 2) -> int:
    """Conta soluções (até `limit`) por backtracking com MRV e bitmasks."""
    n = len(board)
    b = _block(n)
    full = (1 << n) - 1
    rows, cols, boxes = [0] * n, [0] * n, [0] * n
    empty = []
    for r in range(n):
        for c in range(n):
            v = board[r][c]
            if v:
                bit = 1 << (v - 1)
                k = (r // b) * b + c // b
                if rows[r] & bit or cols[c] & bit or boxes[k] & bit:
                    return 0  # pistas contraditórias
                rows[r] |= bit
                cols[c] |= bit
                boxes[k] |= bit
            else:
                empty.append((r, c))
    count = 0

    def search():
        nonlocal count
        best, best_mask, best_n = None, 0, n + 1
        for i, (r, c) in enumerate(empty):
            mask = full & ~(rows[r] | cols[c] | boxes[(r // b) * b + c // b])
            pc = bin(mask).count("1")
            if pc < best_n:
                best, best_mask, best_n = i, mask, pc
                if pc <= 1:
                    break
        if best is None:
            count += 1
            return count >= limit
        if best_n == 0:
            return False
        r, c = empty[best]
        empty[best] = empty[-1]
        empty.pop()
        k = (r // b) * b + c // b
        mask = best_mask
        stop = False
        while mask and not stop:
            bit = mask & -mask
            mask ^= bit
            rows[r] |= bit
            cols[c] |= bit
            boxes[k] |= bit
            stop = search()
            rows[r] ^= bit
            cols[c] ^= bit
            boxes[k] ^= bit
        empty.append((r, c))
        empty[best], empty[-1] = empty[-1], empty[best]
        return stop

    search()
    return count


def random_solution(n: int, rng: random.Random) -> List[List[int]]:
    """Grade completa válida: padrão base + permutações que preservam a validade."""
    b = _block(n)
    base = [[(b * (r % b) + r // b + c) % n + 1 for c in range(n)] for r in range(n)]
    bands = rng.sample(range(b), b)
    rows = [band * b + r for band in bands for r in rng.sample(range(b), b)]
    stacks = rng.sample(range(b), b)
    cols = [stack * b + c for stack in stacks for c in rng.sample(range(b), b)]
    symbols = rng.sample(range(1, n + 1), n)
    return [[symbols[base[r][c] - 1] for c in cols] for r in rows]


def make_puzzle(n: int, n_clues: int, rng: random.Random,
                max_attempts: int = 200) -> List[List[int]]:
    """Remove pistas de uma grade aleatória mantendo solução única até restarem n_clues."""
    for _ in range(max_attempts):
        board = random_solution(n, rng)
        cells = [(r, c) for r in range(n) for c in range(n)]
        rng.shuffle(cells)
        clues = n * n
        for r, c in cells:
            if clues == n_clues:
                break
            value, board[r][c] = board[r][c], 0
            if count_solutions(board, 2) == 1:
                clues -= 1
            else:
                board[r][c] = value
        if clues == n_clues:
            return board
    raise RuntimeError(f"Não foi possível gerar {n}x{n} com {n_clues} pistas")


def generate(n: int, per_difficulty: int, seed: int,
             clues: Optional[Dict[str, int]] = None) -> List[dict]:
    rng = random.Random(seed)
    clues = CLUES[n] if clues is None else clues
    out, seen = [], set()
    for difficulty, k in clues.items():
        made = 0
        while made < per_difficulty:
            board = make_puzzle(n, k, rng)
            key = tuple(v for row in board for v in row)
            if key in seen:
                continue
            seen.add(key)
            out.append({"board": board, "difficulty": difficulty})
            made += 1
    return out


def write_csv(items, path: Path):
    with open(path, "w", newline="") as f:
        writer = csv.writer(f, lineterminator="\n")
        for item in items:
            writer.writerow([v for row in item["board"] for v in row] + [item["difficulty"]])


def read_csv(path: Path) -> List[dict]:
    items = []
    with open(path, newline="") as f:
        for row in csv.reader(f):
            if not row:
                continue
            values = [int(v) for v in row[:-1]]
            n = math.isqrt(len(values))
            items.append({"board": [values[n * r:n * r + n] for r in range(n)],
                          "difficulty": row[-1].strip()})
    return items


def main(argv=None):
    ap = argparse.ArgumentParser(description="Gera/valida instâncias de Sudoku.")
    ap.add_argument("--n", type=int, default=4)
    ap.add_argument("--per-difficulty", type=int, default=8)
    ap.add_argument("--seed", type=int, default=2026)
    ap.add_argument("--out", type=Path)
    ap.add_argument("--count", type=Path, help="só conta soluções de um CSV existente")
    args = ap.parse_args(argv)
    if args.count:
        for i, item in enumerate(read_csv(args.count)):
            clues = sum(v != 0 for row in item["board"] for v in row)
            print(i, item["difficulty"], "pistas", clues,
                  "soluções", count_solutions(item["board"], limit=1000))
        return
    items = generate(args.n, args.per_difficulty, args.seed)
    if args.out:
        write_csv(items, args.out)
    for item in items:
        print(item["difficulty"], item["board"])


if __name__ == "__main__":
    main()
