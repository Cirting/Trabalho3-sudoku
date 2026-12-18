"""Efeito da temperatura inicial do LBM na comparação de velocidade com o LTN.

O LTN e o LBM com cada temperatura inicial rodam em sequência, no mesmo
processo, para cada tabuleiro e semente. Só a temperatura inicial muda: a
final (0,5), o limite de passos e as três tentativas são os do solver.

Uso:  python -m sudoku.temperatura
      python -m sudoku.temperatura --grafico     (só o gráfico, em português e em inglês; requer matplotlib)
Saída, em resultados/temperatura/: results_temperatura.csv (uma linha por
execução) e results_temperatura.summary.csv (uma linha por método)
"""
from __future__ import annotations
import argparse
import json
import os
import time

from .boards import read_csv
from .kb import build_kb
from .lbm_solver import LogicalBoltzmannMachine
from .maxsat_repair import count_violations


# Textos do gráfico: resolvidas, passos, eixo e separador de milhar.
TEXTOS = {
    "pt": ("Execuções resolvidas (de {})", "Passos até resolver (mediana)", "Temperatura inicial", "."),
    "en": ("Runs solved (out of {})", "Steps to solve (median)", "Initial temperature", ","),
}


class LBMTemperatura(LogicalBoltzmannMachine):
    """LBM original, com outra temperatura inicial."""

    def __init__(self, clauses, tau0):
        super().__init__(clauses)
        self.tau0 = float(tau0)

    def sample(self, *args, **kwargs):
        kwargs["tau_init"] = self.tau0
        return super().sample(*args, **kwargs)


def executar(board, seed, tau0=None):
    """Executa o LTN (tau0=None) ou o LBM com a temperatura inicial dada."""
    ini = time.perf_counter()
    if tau0 is None:
        from .ltn_solver import solve
        res = solve(board, seed=seed)
        passos = res["iters"]
    else:
        res = LBMTemperatura(build_kb(board), tau0).solve(board, seed=seed)
        passos = res["steps"]
    tempo = time.perf_counter() - ini
    return {"resolvido": count_violations(res["board"], build_kb(board)) == 0,
            "passos": passos, "tempo": tempo, "board": json.dumps(res["board"])}


def resumir(df):
    """Por temperatura: resolvidos, medianas e quem terminou primeiro.

    Um par conta para quem resolveu em menos tempo; se só um resolveu, conta
    para ele. As medianas usam apenas as execuções resolvidas.
    """
    import pandas as pd
    chave = ["board_idx", "seed"]
    ltn = df[df.metodo == "ltn"].set_index(chave)
    linhas = []
    for (metodo, tau0), g in df.groupby(["metodo", "tau0"], sort=False, dropna=False):
        ok = g[g.resolvido]
        linha = {"metodo": metodo, "tau0": tau0, "n": len(g), "resolvidos": len(ok),
                 "passos_mediana": ok.passos.median(), "tempo_mediana": ok.tempo.median(),
                 "tempo_medio": g.tempo.mean()}
        if metodo == "lbm":
            par = g.set_index(chave).join(ltn, rsuffix="_ltn")
            t_lbm = par.tempo.where(par.resolvido, float("inf"))
            t_ltn = par.tempo_ltn.where(par.resolvido_ltn, float("inf"))
            linha.update(lbm_primeiro=int((t_lbm < t_ltn).sum()),
                         ltn_primeiro=int((t_ltn < t_lbm).sum()),
                         nenhum=int((~par.resolvido & ~par.resolvido_ltn).sum()))
        linhas.append(linha)
    return pd.DataFrame(linhas)


def grafico(resumo, destino, com_solucao=84, idioma="pt"):
    """Dois painéis: execuções resolvidas e mediana de passos por temperatura."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    resolvidas, passos, eixo_x, milhar = TEXTOS[idioma]
    lbm = resumo[resumo.metodo == "lbm"].sort_values("tau0", ascending=False)
    x = range(len(lbm))
    fig, eixos = plt.subplots(1, 2, figsize=(8.4, 3.2), dpi=160)
    paineis = [(lbm.resolvidos, resolvidas.format(com_solucao), com_solucao * 1.14),
               (lbm.passos_mediana, passos, lbm.passos_mediana.max() * 1.14)]
    for ax, (y, titulo, topo) in zip(eixos, paineis):
        ax.plot(x, y, color="#2a78d6", lw=2, marker="o", ms=8, clip_on=False)
        for i, v in zip(x, y):
            ax.annotate(f"{int(v):,}".replace(",", milhar), (i, v), xytext=(4, 9),
                        textcoords="offset points", ha="left", fontsize=9, color="#333333")
        ax.set_title(titulo, loc="left", fontsize=10, color="#222222", pad=10)
        ax.set_xticks(list(x), [f"{t:g}" for t in lbm.tau0])
        ax.set_xlabel(eixo_x, fontsize=9, color="#555555")
        ax.set_ylim(0, topo)
        ax.yaxis.set_major_formatter(lambda v, _: f"{int(v):,}".replace(",", milhar))
        ax.tick_params(colors="#555555", labelsize=9, length=0)
        ax.grid(axis="y", color="#e6e6e6", lw=0.8)
        ax.set_axisbelow(True)
        for lado in ("top", "right", "left"):
            ax.spines[lado].set_visible(False)
        ax.spines["bottom"].set_color("#bbbbbb")
    fig.tight_layout(w_pad=3)
    fig.savefig(destino, facecolor="white")


def main(argv=None):
    import pandas as pd
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--benchmark", default="data/benchmark_4x4.csv")
    ap.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2])
    ap.add_argument("--tau0", type=float, nargs="+", default=[50, 30, 20, 10, 5])
    ap.add_argument("--out", default="resultados/temperatura/results_temperatura")
    ap.add_argument("--grafico", action="store_true",
                    help="só refaz o gráfico a partir do resumo já gravado")
    a = ap.parse_args(argv)
    if a.grafico:
        resumo = pd.read_csv(a.out + ".summary.csv")
        for idioma, nome in (("pt", "temperatura.png"), ("en", "temperatura_en.png")):
            grafico(resumo, os.path.join(os.path.dirname(a.out), nome), idioma=idioma)
        return
    import torch
    torch.set_num_threads(1)
    itens, metodos, linhas = read_csv(a.benchmark), [None, *a.tau0], []
    for tau0 in metodos:            # aquecimento, fora da medição
        executar(itens[0]["board"], 99, tau0)
    for i, x in enumerate(itens):
        for s in a.seeds:
            for tau0 in metodos:
                linhas.append({"metodo": "ltn" if tau0 is None else "lbm", "tau0": tau0,
                               "board_idx": i, "difficulty": x["difficulty"], "seed": s,
                               **executar(x["board"], s, tau0)})
        print(f"tabuleiro {i + 1}/{len(itens)}", flush=True)
    df = pd.DataFrame(linhas)
    os.makedirs(os.path.dirname(a.out) or ".", exist_ok=True)
    df.to_csv(a.out + ".csv", index=False)
    resumo = resumir(df)
    resumo.to_csv(a.out + ".summary.csv", index=False)
    print(resumo.round(3).to_string(index=False))


if __name__ == "__main__":
    main()
