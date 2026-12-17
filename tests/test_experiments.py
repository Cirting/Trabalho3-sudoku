import json
import time
from pathlib import Path

import pandas as pd
import pytest

from sudoku import experiments as exp
from sudoku.kb import build_kb
from sudoku.maxsat_repair import count_violations

ROOT = Path(__file__).resolve().parents[1]
BENCH = ROOT / "data" / "sample_boards.csv"
VALID = [[1, 4, 2, 3], [3, 2, 4, 1], [2, 3, 1, 4], [4, 1, 3, 2]]
EASY = [[1, 0, 0, 0], [0, 0, 4, 0], [0, 3, 0, 0], [0, 0, 0, 2]]   # benchmark linha 0
LTN_HARD = [[0, 0, 3, 4], [0, 0, 1, 0], [2, 0, 0, 0], [0, 3, 0, 0]]  # LTN não converge (seed 0)
CONFLICT = [[1, 1, 0, 0], [0, 0, 0, 0], [0, 0, 0, 0], [0, 0, 0, 0]]  # pistas inconsistentes


@pytest.fixture(scope="module")
def runner():
    with exp.Runner() as shared:
        yield shared


# ----------------------------------------------------------------- benchmark
def test_load_benchmark():
    frame = exp.load_benchmark(BENCH)
    assert len(frame) == 6
    assert list(frame.columns) == ["board_idx", "board", "difficulty", "n_clues"]
    assert frame.difficulty.value_counts().to_dict() == {"easy": 2, "medium": 2, "hard": 2}
    assert frame.board_idx.tolist() == list(range(6))
    assert frame.iloc[0].board == EASY and frame.iloc[0].n_clues == 4
    assert all(len(b) == 4 and all(len(r) == 4 for r in b) for b in frame.board)


def test_full_benchmark_has_ten_boards_per_difficulty():
    from sudoku.boards import count_solutions
    full = exp.load_benchmark(ROOT / "data" / "benchmark_4x4.csv")
    sample = exp.load_benchmark(BENCH)
    assert full.difficulty.value_counts().to_dict() == {"easy": 10, "medium": 10, "hard": 10}
    assert full.board[:6].tolist() == sample.board.tolist()          # originais em 0..5
    assert [count_solutions(b, 1000) for b in sample.board] == [1, 1, 0, 1, 0, 2]
    assert all(count_solutions(b, 2) == 1 for b in full.board[6:])   # gerados: solução única
    assert len({json.dumps(b) for b in full.board}) == 30


@pytest.mark.parametrize("content", [
    "0,1,easy\n",                                    # colunas a menos
    "5" + ",0" * 15 + ",easy\n",                     # valor fora de 0..4
    "1.5" + ",0" * 15 + ",easy\n",                   # não inteiro
    "x" + ",0" * 15 + ",easy\n",                     # não numérico
    "1" + ",0" * 15 + ",impossible\n",               # dificuldade desconhecida
    "",                                              # vazio
])
def test_invalid_benchmark(tmp_path, content):
    path = tmp_path / "bad.csv"
    path.write_text(content)
    with pytest.raises((ValueError, pd.errors.EmptyDataError)):
        exp.load_benchmark(path)


def test_benchmark_normalizes_difficulty(tmp_path):
    path = tmp_path / "ok.csv"
    path.write_text("1" + ",0" * 15 + ", Hard \n")
    assert exp.load_benchmark(path).difficulty.tolist() == ["hard"]


# ------------------------------------------------------------------- métricas
def test_rule_labels_follow_kb_order():
    labels = exp.rule_labels(EASY)
    assert len(labels) == len(build_kb(EASY)) == 448 + 4
    assert [labels.count(rule) for rule in exp.RULES] == [112, 112, 112, 112, 4]


def test_violations_by_rule():
    assert exp.violations_by_rule(VALID, EASY) == dict.fromkeys(exp.RULES, 0)
    swapped = [row[:] for row in VALID]
    swapped[0][0], swapped[0][1] = swapped[0][1], swapped[0][0]  # troca 1<->4 na linha 1
    counts = exp.violations_by_rule(swapped, EASY)
    assert counts["R1"] == 0 and counts["R2"] == 0  # linha continua permutação
    assert counts["R3"] > 0 and counts["R4"] == 0 and counts["R5"] == 1
    assert sum(counts.values()) == count_violations(swapped, build_kb(EASY))


def test_solution_metrics_classification():
    other = [[2, 1, 4, 3], [4, 3, 2, 1], [1, 4, 3, 2], [3, 2, 1, 4]]  # válido, ignora pista (1,1)=1
    original = [[1, 0, 0, 0], [0, 0, 0, 0], [0, 0, 0, 0], [0, 0, 0, 0]]
    relaxed = [[0] * 4 for _ in range(4)]
    m = exp.solution_metrics(original, original, VALID)
    assert m["outcome"] == "solved_original" and m["clues_preserved"] and m["n_viol"] == 0
    m = exp.solution_metrics(original, relaxed, other)
    assert m["outcome"] == "solved_relaxed" and m["solved"] and not m["solved_original"]
    assert not m["clues_preserved"] and m["n_clues_changed"] == 1 and m["n_clues_relaxed"] == 1
    assert m["n_viol"] == 0 and m["n_viol_original"] == m["viol_R5"] == 1
    m = exp.solution_metrics(original, original, other)
    assert m["outcome"] == "unsolved" and not m["solved"] and m["n_viol"] == 1


# ------------------------------------------------------------------- execução
@pytest.mark.parametrize("method", exp.METHODS)
def test_four_methods_on_benchmark_board(runner, method):
    row = exp.run_one(EASY, method, timeout=120, seed=0, runner=runner)
    assert row["status"] == "ok" and row["error"] is None
    assert row["method"] == method and row["seed"] == 0
    assert row["heuristic"] == ("degree" if "+maxsat" in method else "none")
    assert row["outcome"] == "solved_original" and row["solved"] and row["clues_preserved"]
    assert row["n_viol"] == row["n_viol_original"] == 0
    assert count_violations(row["board"], build_kb(EASY)) == 0
    assert row["iterations"] > 0 and row["solver_calls_n"] == 1 and row["n_repairs"] == 0
    assert 0 < row["time"] <= row["wall_time"] < 120
    assert len(row["solver_calls"]) == 1 and row["solver_calls"][0]["trace"]
    if "+maxsat" in method:
        assert len(row["history"]) == 1 and row["history"][0]["n_viol"] == 0


def test_same_seed_is_reproducible(runner):
    a = exp.run_one(EASY, "lbm", seed=1, runner=runner)
    b = exp.run_one(EASY, "lbm", seed=1, runner=runner)
    assert a["board"] == b["board"] and a["iterations"] == b["iterations"]


def test_maxsat_repair_records_relaxation(runner):
    row = exp.run_one(CONFLICT, "lbm+maxsat", seed=0, heuristic="greedy", runner=runner)
    assert row["status"] == "ok" and row["heuristic"] == "greedy"
    history = row["history"]
    assert history[0]["n_viol"] > 0 and row["n_repairs"] >= 1
    assert len(history) == row["n_repairs"] + 1 == row["solver_calls_n"]
    assert row["n_clues_relaxed"] == row["n_repairs"]
    assert row["iterations"] == sum(c["iterations"] for c in row["solver_calls"])
    # As pistas originais são contraditórias: nunca podem ser todas satisfeitas.
    assert not row["solved_original"] and row["n_viol_original"] > 0
    if row["solved"]:
        assert row["outcome"] == "solved_relaxed" and not row["clues_preserved"]


def test_invalid_arguments():
    with pytest.raises(ValueError):
        exp.run_one(EASY, "sat")
    with pytest.raises(ValueError):
        exp.run_one(EASY, "ltn+maxsat", heuristic="tabu")
    with pytest.raises(ValueError):
        exp.run_one(EASY, "ltn", timeout=0)


def test_timeout_kills_run_and_runner_recovers(runner):
    start = time.perf_counter()
    row = exp.run_one(LTN_HARD, "ltn+maxsat", timeout=1.0, seed=0, runner=runner)
    elapsed = time.perf_counter() - start
    assert row["status"] == row["outcome"] == "timeout" and "timeout" in row["error"]
    assert not row["solved"] and row["n_viol"] is None and row["iterations"] is None
    assert 1.0 <= row["time"] < 2.0 and elapsed < 3.0
    assert row["solver_calls_n"] == len(row["solver_calls"]) == 0
    after = exp.run_one(EASY, "lbm", seed=0, runner=runner)
    assert after["status"] == "ok" and after["solved"]


def test_timeout_keeps_partial_progress(runner):
    # 7 pistas contraditórias (linha e coluna de 1s): cada reparo relaxa uma
    # só, então as primeiras chamadas ao LTN nunca convergem (2000 iterações).
    # Com timeout = 2x o custo medido de uma chamada, >=1 chamada termina e o
    # laço MaxSAT é cortado antes do fim.
    contradictory = [[1, 1, 1, 1], [1, 0, 0, 0], [1, 0, 0, 0], [1, 0, 0, 0]]
    single = exp.run_one(contradictory, "ltn", timeout=300, seed=0, runner=runner)
    assert single["status"] == "ok" and single["iterations"] == 2000
    row = exp.run_one(contradictory, "ltn+maxsat", timeout=2 * single["time"], seed=0,
                      runner=runner)
    assert row["status"] == "timeout"
    assert row["solver_calls_n"] == len(row["solver_calls"]) >= 1
    first = row["solver_calls"][0]
    assert first["input"] == contradictory and first["iterations"] == 2000
    assert first["n_viol"] > 0 and not first["converged"]


def test_solver_error_is_reported(runner):
    bad = [[7, 0, 0, 0]] + [[0] * 4 for _ in range(3)]
    row = exp.run_one(bad, "ltn", seed=0, runner=runner)
    assert row["status"] == row["outcome"] == "error" and row["error"]
    assert not row["solved"]


# ------------------------------------------------------------------ agregação
def _row(method, difficulty, solved, duration, n_viol, heuristic="none", status="ok", seed=0):
    ok = status == "ok"
    return dict(method=method, heuristic=heuristic, difficulty=difficulty, seed=seed,
                board_idx=0, status=status,
                outcome=("solved_original" if solved else "unsolved") if ok else status,
                solved=solved, solved_original=solved, solved_relaxed=False,
                clues_preserved=True if ok else None, n_clues_changed=0 if ok else None,
                time=duration, iterations=10 if ok else None, solver_calls_n=1,
                n_viol=n_viol, n_viol_original=n_viol, n_repairs=0 if ok else None,
                board=VALID if ok else None, history=[], solver_calls=[],
                **{f"viol_{r}": 0 for r in exp.RULES})


def test_summarize_means_variances_and_rates():
    rows = [_row("ltn", "easy", True, 1.0, 0, seed=0), _row("ltn", "easy", False, 3.0, 2, seed=1),
            _row("ltn", "easy", False, 120.0, None, status="timeout", seed=2),
            _row("lbm", "hard", True, 0.5, 0)]
    summary = exp.summarize(pd.DataFrame(rows)).set_index(["method", "difficulty"])
    ltn = summary.loc[("ltn", "easy")]
    assert ltn.runs == 3 and ltn.success_rate == pytest.approx(1 / 3)
    assert ltn.timeout_rate == pytest.approx(1 / 3) and ltn.clue_preservation_rate == 1.0
    assert ltn.time_mean == pytest.approx(124 / 3)
    assert ltn.n_viol_mean == 1 and ltn.n_viol_var == 2        # [0, 2], ddof=1
    assert ltn.iterations_mean == 10 and ltn.iterations_var == 0
    assert summary.loc[("lbm", "hard")].success_rate == 1.0
    assert ltn.iteration_unit == "adam_epochs"
    assert summary.loc[("lbm", "hard")].iteration_unit == "mh_steps"


def test_summary_by_heuristic_and_outcomes():
    rows = [_row("lbm+maxsat", "easy", True, 1.0, 0, heuristic=h) for h in exp.HEURISTICS]
    rows.append(_row("lbm+maxsat", "easy", False, 1.0, 3, heuristic="random", seed=1))
    df = pd.DataFrame(rows)
    by_h = exp.summarize(df, ("method", "heuristic", "difficulty")).set_index("heuristic")
    assert by_h.loc["random"].success_rate == 0.5 and by_h.loc["greedy"].runs == 1
    outcomes = exp.outcome_table(df).set_index("heuristic")
    assert list(outcomes.columns[-5:]) == exp.OUTCOMES
    assert outcomes.loc["random", "solved_original"] == 1 and outcomes.loc["random", "unsolved"] == 1
    stability = exp.seed_stability(df).set_index("heuristic")
    assert stability.loc["random"].seeds == 2 and stability.loc["random"].distinct_solutions == 1


def test_pairwise_comparison_and_agreement():
    other = [[2, 1, 4, 3], [4, 3, 2, 1], [1, 4, 3, 2], [3, 2, 1, 4]]
    rows = [_row("ltn", "easy", True, 2.0, 0, seed=0), _row("lbm", "easy", True, 1.0, 0, seed=0),
            _row("ltn", "easy", False, 1.0, 3, seed=1), _row("lbm", "easy", True, 4.0, 0, seed=1),
            _row("ltn", "easy", False, 9.0, None, status="timeout", seed=2),
            _row("lbm", "easy", False, 1.0, 2, seed=2)]
    rows[3]["board"] = other
    pairs = exp.pairwise(pd.DataFrame(rows), "ltn", "lbm")
    assert pairs.seed.tolist() == [0, 1, 2]
    assert pairs.identical.tolist() == [True, False, False]
    expected = sum(VALID[r][c] != other[r][c] for r in range(4) for c in range(4))
    assert pairs.cells_diff[0] == 0 and pairs.cells_diff[1] == expected == 14
    assert pd.isna(pairs.cells_diff[2])
    assert pairs.faster.tolist() == ["b", "a", "b"]
    assert pairs.first_converged.tolist() == ["b", "b", "neither"]
    assert pairs.agreement.tolist() == ["both_solved", "only_b", "both_failed"]
    summary = exp.pairwise_summary(pairs).iloc[0]
    assert summary.method_a == "ltn" and summary.method_b == "lbm"
    assert summary.pairs_n == 3 and summary.identical == 1
    assert summary.faster_b == 2 and summary.faster_a == 1 and summary.faster_tie == 0
    assert summary.only_a == 0 and summary.only_b == 1 and summary.both_failed == 1
    with pytest.raises(ValueError):
        exp.pairwise(pd.DataFrame(rows), "ltn", "lbm+maxsat")


def test_rule_violation_profile_counts_only_failures():
    rows = [_row("ltn", "hard", False, 1.0, 3), _row("ltn", "hard", True, 1.0, 0),
            _row("lbm", "hard", False, 1.0, None, status="timeout")]
    rows[0].update(viol_R2=2, viol_R4=1)
    profile = exp.rule_violation_profile(pd.DataFrame(rows))
    assert len(profile) == 1
    ltn = profile.iloc[0]
    assert ltn.failed_runs == 1 and ltn.viol_R2 == 2 and ltn.viol_R4 == 1 and ltn.viol_R1 == 0


def test_summarize_only_rebuilds_tables_from_csv(tmp_path):
    rows = [_row(m, "easy", True, 1.0, 0, seed=s) for m in ("ltn", "lbm") for s in (0, 1)]
    out = tmp_path / "results.csv"
    exp.save_results(rows, out)
    loaded = exp.load_results(out)
    assert loaded.board[0] == VALID
    exp.main(["--out", str(out), "--summarize-only"])
    pairs = pd.read_csv(out.with_suffix(".pairwise.csv"))
    assert len(pairs) == 2 and pairs.identical.all()
    for suffix in ("summary", "summary_heuristics", "outcomes", "stability", "pairwise_summary"):
        assert out.with_suffix(f".{suffix}.csv").exists()


# ---------------------------------------------------------------- persistência
def test_save_results_and_trace_selection(tmp_path):
    full_call = {"call": 0, "input": EASY, "board": VALID, "n_viol": 0, "iterations": 3,
                 "converged": True, "time": 0.1,
                 "trace": [{"iter": 0, "loss": 1.0, "sat": 0.0}, {"iter": 3, "loss": 0.1, "sat": 0.9}]}
    rows = [dict(_row("ltn+maxsat", "easy", True, 1.0, 0, heuristic="degree", seed=s),
                 n_repairs=1, history=[{"iter": 0, "n_viol": 2, "reset_cells": [(1, 1)]}],
                 solver_calls=[full_call]) for s in (2, 1)]
    rows.append(_row("ltn", "easy", True, 1.0, 0))
    cases = exp.select_trace_cases(rows)
    assert len(cases) == 1 and cases[0]["seed"] == 1
    assert cases[0]["solver_calls"][0]["trace"] == full_call["trace"]
    out = tmp_path / "results.csv"
    exp.save_results(rows, out, trace_cases=cases)
    csv = pd.read_csv(out)
    assert len(csv) == 3 and "history" not in csv and "solver_calls" not in csv
    assert json.loads(csv.board[0]) == VALID
    histories = json.loads(out.with_suffix(".histories.json").read_text())
    assert histories[0]["maxsat_history"][0]["reset_cells"] == [[1, 1]]
    assert "trace" not in histories[0]["solver_calls"][0]
    assert histories[0]["solver_calls"][0]["trace_summary"]["points"] == 2
    assert json.loads(out.with_suffix(".repair_traces.json").read_text())[0]["seed"] == 1


def test_cli_generates_result_files(tmp_path, capsys):
    bench = tmp_path / "bench.csv"
    bench.write_text("1,0,0,0,0,0,4,0,0,3,0,0,0,0,0,2,easy\n"
                     "1,1,0,0,0,0,0,0,0,0,0,0,0,0,0,0,hard\n")
    out = tmp_path / "results.csv"
    exp.main(["--benchmark", str(bench), "--out", str(out), "--methods", "lbm", "lbm+maxsat",
              "--heuristics", "degree", "random", "--seeds", "0", "1", "--timeout", "60"])
    df = pd.read_csv(out)
    assert len(df) == 2 * 2 * (1 + 2)
    assert set(df.seed) == {0, 1} and set(df.difficulty) == {"easy", "hard"}
    assert set(df.heuristic) == {"none", "degree", "random"} and (df.status == "ok").all()
    for suffix in ("summary", "summary_heuristics", "outcomes", "stability"):
        assert not pd.read_csv(out.with_suffix(f".{suffix}.csv")).empty
    cases = json.loads(out.with_suffix(".repair_traces.json").read_text())
    assert cases and all(c["n_repairs"] >= 1 and c["solver_calls"][0]["trace"] for c in cases)
    assert "Resumo por método e dificuldade" in capsys.readouterr().out


def test_failed_boards_are_not_solutions():
    rows = [_row(m, "hard", False, 1.0, 3) for m in ("ltn", "lbm")]
    frame = pd.DataFrame(rows)
    assert exp.seed_stability(frame).distinct_solutions.sum() == 0
    assert not exp.pairwise(frame).identical_solutions.any()


def test_resume_reuses_matching_rows_only(tmp_path, monkeypatch):
    out = tmp_path / "partial.csv"
    bench = pd.DataFrame([dict(board_idx=0, board=VALID, difficulty="easy")])
    saved = dict(_row("ltn", "easy", True, 1.0, 0), timeout=120, initial_board=VALID)
    exp.save_results([saved], out)
    calls = []
    def run(board, method, **kwargs):
        calls.append(kwargs["seed"])
        return dict(saved, seed=kwargs["seed"])
    monkeypatch.setattr(exp, "run_one", run)
    rows, _ = exp.run_benchmark(bench, methods=["ltn"], seeds=[0, 1], out=out, resume=True)
    assert calls == [1] and len(rows) == 2
    with pytest.raises(ValueError):
        exp.run_benchmark(bench, methods=["ltn"], seeds=[0, 1], out=out, resume=True, timeout=5)
