# Neuro-symbolic reasoning applied to Sudoku

*[Versão em português](ANALISE.md)*

- **Team:** Busnassum Mauricio Sambú, Cirus Alexandre Tinga, and Paulo Ricardo Lima de Souza.
- **Course:** Foundations of AI, ICOMP/UFAM.
- **Repository:** [Trabalho3-sudoku](https://github.com/Cirting/Trabalho3-sudoku).

## 1. Context and approaches

A Sudoku cell is tied to its row, its column, and its block. Filling in a number changes the possibilities of several other cells, including cells that are still empty. The task therefore lets us observe how different models incorporate the same constraints and how they deal with states that satisfy only part of them. The knowledge base (KB) uses one literal per combination of row, column, and number. The presence of at least one number and the pairwise exclusions impose exactly one value for each group of R1–R4. The clues form unit clauses, identified as R5. The 4×4 board has 64 variables and 448 clauses before clues are added. Of the 448, 384 are distinct: pairs of cells in the same block that also share a row or column appear twice. This does not change the solutions. The KB was checked with MiniSat: without clues, it admits exactly 288 models, the number of valid 4×4 grids, and the answer matches the solution counter on all 30 boards.

LTN represents continuous truth values with sigmoids. The satisfaction of the four structural rules is aggregated in the loss function, which adds a penalty for clues that are incompatible with the continuous state. Adam adjusts the parameter tensor. Extraction takes the largest value in each cell and keeps the fixed clues. High fuzzy satisfaction is informative during training, but approval of the extracted board depends on the discrete check of the clauses. This makes it possible to follow both the quality of the continuous state and the result that the user actually receives.

LBM assigns energy to binary configurations. In the reference paper (Tran et al.), LBM builds on a restricted Boltzmann machine, with hidden units. Here, as the assignment asks, we use only the clause energy over the board variables. Each clause contributes the product of the complements of the values of its literals, and the energy is the weighted sum of these contributions. Simulated annealing proposes local changes and accepts some increases in energy, depending on the temperature. The model is generative because it can start from a random configuration and sample candidates favored by the logical energy, without ever receiving a solved board. The MaxSAT-inspired loop observes the output of the solvers, identifies violated clauses, relaxes a selected clue, and calls the same solver again. In this cycle, the structural KB remains mandatory. Degree uses how often the cell appears in the violations, random chooses among the candidates with a fixed seed, and greedy evaluates the effect of testing each reset.

## 2. Protocol and 4×4 results

The benchmark has ten boards per difficulty. Six came from the original sample and 24 were generated with a unique solution. Among the original ones, indices 2 and 4 are inconsistent and index 5 admits two solutions. Indices start at zero. For each board, seeds 0, 1, and 2 were used in eight configurations: two standalone methods and six combinations of the two solvers with the three repair heuristics. This gives 720 runs, of which 620 satisfied all the original clues, 55 solved only the relaxed KB, 40 ended with violations, and five reached the 120-second timeout.

Each rate uses the total number of attempts in the group. The mean time includes runs cut off by the timeout, while the means of violations, repairs, and iterations use the metrics available. The variance is the sample variance. An Adam epoch and a Metropolis step have different costs, so iterations are recorded with the corresponding unit. The benchmark was resumed from a checkpoint. The CPU load varied between batches, partly because the test suite and the bonus ran at the same time, so the times are descriptive and depend on the environment. The initial warm-up of the workers is not part of the solver time.

|Level|Method|N|Orig. %|Total %|Time (s)|Var. (s²)|Viol.|
|---|---|---|---|---|---|---|---|
|easy|LTN|30|93.33|93.33|2.50|52.85|1.00|
|easy|LBM|30|100.00|100.00|1.15|0.06|0.00|
|easy|LTN + MaxSAT|90|96.67|100.00|2.91|82.15|0.00|
|easy|LBM + MaxSAT|90|100.00|100.00|1.15|0.08|0.00|
|medium|LTN|30|66.67|66.67|12.87|360.11|2.93|
|medium|LBM|30|90.00|90.00|2.69|8.10|0.67|
|medium|LTN + MaxSAT|90|76.67|92.22|20.49|959.90|0.34|
|medium|LBM + MaxSAT|90|90.00|100.00|2.76|9.94|0.00|
|hard|LTN|30|66.67|66.67|19.56|881.42|2.60|
|hard|LBM|30|90.00|90.00|6.81|19.14|0.67|
|hard|LTN + MaxSAT|90|66.67|88.89|22.99|1220.19|0.48|
|hard|LBM + MaxSAT|90|90.00|100.00|7.44|29.67|0.00|

Orig. is the rate that satisfies the original KB. Total includes the relaxed KB. Viol. is the mean number of residual violations in the active KB. All cells are filled in the final output of both solvers, and the evaluation compares the extracted board with the KB. An output with zero active violations may still contradict clues of the original problem. Besides the table, the per-run records keep the seed, the board, the changed clues, and the count of original violations. The files [results.csv](../resultados/4x4/results.csv) and [results.summary.csv](../resultados/4x4/results.summary.csv) include the number of epochs or steps and the other means and variances.

|Method|Heuristic|Orig.|Relax.|Fail|Timeout|Mean repairs|
|---|---|---|---|---|---|---|
|LTN + MaxSAT|degree|73|13|3|1|0.27|
|LTN + MaxSAT|random|70|12|5|3|0.26|
|LTN + MaxSAT|greedy|73|12|4|1|0.27|
|LBM + MaxSAT|degree|84|6|0|0|0.07|
|LBM + MaxSAT|random|84|6|0|0|0.10|
|LBM + MaxSAT|greedy|84|6|0|0|0.07|

With LTN, degree had 86 successes out of 90, greedy had 85, and random had 82. The difference between degree and greedy is one attempt in this sample and does not establish general superiority. The three LBM heuristics reached 90 successes with the active KB and 84 with the original KB. This is the maximum possible with all the clues, since 6 of the 90 runs of each configuration use boards with no solution. On the 84 solvable ones, standalone LBM solved all (100%) and standalone LTN solved 68 (80.95%). With LBM, the choice of heuristic can change which clues are removed and how many calls are needed, even when the final rate is the same. The detailed comparison by difficulty is in [results.summary_heuristics.csv](../resultados/4x4/results.summary_heuristics.csv).

## 3. Pairwise comparison and discussion

### 3.1 The five questions of the LTN × LBM comparison

Each board was solved by the two standalone methods with the same seed, which gives 90 pairs.

#### Question 1. Identical solution?

**Yes, in 67 of the 68 pairs in which both solved.** The exception is board 5 with seed 0, with 12 differing cells: it admits two solutions, and each method found one.

Board × differing cells. (L) means that only LTN failed, and (X), that both failed.

|Board|Level|Seed 0|Seed 1|Seed 2|
|---|---|---|---|---|
|1|easy|3 (L)|0|0|
|2|medium|6 (X)|0 (X)|5 (X)|
|4|hard|5 (X)|6 (X)|5 (X)|
|5|hard|12|0|0|
|7|easy|0|2 (L)|0|
|14|medium|5 (L)|3 (L)|0|
|15|medium|0|3 (L)|0|
|16|medium|0|2 (L)|0|
|21|medium|6 (L)|6 (L)|4 (L)|
|23|hard|3 (L)|0|6 (L)|
|28|hard|0|6 (L)|6 (L)|
|29|hard|2 (L)|5 (L)|3 (L)|
|Other 18|all|0|0|0|

Of the 68 pairs in which both standalone solvers succeeded, 67 produced identical solutions. The cell-by-cell comparison is recorded in [results.pairwise.csv](../resultados/4x4/results.pairwise.csv), which includes the cells_diff column for each pair with two outputs. A matching board may be invalid for both, as happened once in medium. For this reason, identical outputs were counted separately from identical valid solutions. The existence of an instance with two solutions also allows two different answers to satisfy the same clues.

#### Question 2. Which converged first?

**In mean time, LBM, at all three levels, and the difference grows from easy to medium and hard. In the pair count, LTN finished first in most cases.**

The mean of standalone LBM was lower at all three levels, with 1.15 s, 2.69 s, and 6.81 s, against 2.50 s, 12.87 s, and 19.56 s for LTN. Counting which method converged first gives another view. LTN finished first in 26 easy, 17 medium, and 18 hard pairs. LBM finished first in 4, 10, and 9 pairs, respectively, also counting the cases in which only it solved. The two readings are compatible with a skewed distribution. LTN was fast in many of the cases it solved, but the long attempts raised its mean. Under this protocol, small time differences may depend on the machine load, so the timing result should be read together with the agreement in solving.

**Effect of the initial LBM temperature.** The pair count depends on an LBM parameter. In a separate test, LTN and LBM with five initial temperatures ran in sequence, on the same 30 boards and three seeds. Only the initial temperature changed; the final one (0.5), the step limit, and the three attempts stayed the same. Temperature 50 is the one used in the benchmark.

|Initial temperature|Solved (of 84 solvable)|Median steps|Median time (s)|LBM first|LTN first|Neither|
|---|---|---|---|---|---|---|
|50|84|7,106|0.73|27|57|6|
|30|84|5,254|0.53|48|36|6|
|20|83|3,621|0.36|75|8|7|
|10|83|1,174|0.12|73|10|7|
|5|67|646|0.07|55|23|12|

The medians use only the solved runs. "LBM first" and "LTN first" count the 90 pairs, including those in which only one of the two solved. LTN solved 68, with a median of 0.58 s.

![Runs solved and median LBM steps by initial temperature](../resultados/temperatura/temperatura_en.png)

There is a trade-off between speed and success. At 50, LBM solves everything but spends many steps accepting almost any change. Between 30 and 10, it gets faster and loses at most one run. At 5, it cools too early: it is the fastest when it succeeds, but it gets stuck more often and drops to 67. The advantage of LTN in the pair count therefore comes partly from the temperature chosen for LBM.

The pairs at temperature 50 do not exactly repeat the benchmark count (27 and 57, against 23 and 61) because they depend on measured time, and the test ran on another machine. The steps and the successes were the same. Since the test used the benchmark boards, it shows the trend, not the best temperature for any Sudoku. The code is in [temperatura.py](../sudoku/temperatura.py) and the data in [results_temperatura.summary.csv](../resultados/temperatura/results_temperatura.summary.csv).

#### Question 3. Stability

**LTN varies more across seeds.** It switched between success and failure on 7 of the 30 boards, and LBM on none. The variance across seeds, averaged per board:

|Method|Time variance (s²)|Variance of violations|
|---|---|---|
|LTN|177.76|12.04|
|LBM|4.96|0.09|

Stability was computed by grouping the three seeds by board, method, and heuristic. Among the standalone methods, each solver produced more than one valid solution on one of the 30 boards. Among the repair configurations, 22 board–heuristic groups for LTN and nine for LBM had multiple valid solutions for their respective active KBs. These counts include solutions after relaxation and should be read alongside clue preservation. The variation across seeds also appears in the times, violations, and iterations per board, in the file [results.stability.csv](../resultados/4x4/results.stability.csv). A method may always return the same board when it converges and still fail with other seeds.

#### Question 4. Quality and agreement

**When both solve, the solutions are equally valid. When LBM fails, LTN also fails, but the converse does not hold.** Agreement matrix for the 90 pairs:

||LBM solves|LBM fails|
|---|---|---|
|**LTN solves**|68|0|
|**LTN fails**|16|6|

By difficulty, with 30 pairs in each row:

|Level|Both valid|Identical valid|Only LTN|Only LBM|Both fail|
|---|---|---|---|---|---|
|easy|28|28|0|2|0|
|medium|20|20|0|7|3|
|hard|20|19|0|7|3|

LTN was faster in many pairs with two valid solutions. LBM had a higher original solving rate (84 of 90 against 68 of 90) and solved seven medium and seven hard cases in which LTN failed. The six cases in which both failed correspond to the two inconsistent inputs under the three seeds. On these, no assignment can preserve all the clues. The raw gain from MaxSAT was larger for LTN when the relaxed KB is accepted: 75.56% to 93.70%, against 93.33% to 100% for LBM. If all the original clues are required, the gain falls to 4.44 percentage points for LTN and zero for LBM.

#### Question 5. Error pattern

**Both fail in rows, columns, and blocks (R2, R3, and R4), with a slight predominance of the column rule, and never in R1 on the final board.** Before extraction, both also violate R1, and for LTN it is the most violated rule (section 4). For LBM, all failures come from the two boards with no solution.

Among the standalone methods, the column rule (R3) had the largest number of violations. For LTN, the total counts in R2, R3, and R4 were 64, 70, and 62. For LBM, they were 12, 16, and 12. Discrete extraction fills each cell with one value and keeps the fixed clues, which explains the absence of R1 and R5 violations in these standalone results. The remaining errors lie in coordinating the values between cells. In the cases solved after repair, violations of R5 in the original KB measure the cost of changing clues and should be distinguished from row, column, or block failures.

### 3.2 General discussion

Fuzzy optimization can settle in regions where the truth degrees do not produce a valid discrete assignment. Annealing can also remain in configurations with positive energy if the budget runs out or if the temperature drops before useful moves are found. In the repair, a clue linked to many violated clauses may be correct. Relaxing it opens new possibilities, but it is an intervention that must remain visible in the history. The small sample per difficulty and the small set of seeds limit the generalization of these results. The generation of the additional boards uses a uniqueness checker outside the measurements, and the reported solutions are produced by the methods under evaluation.

#### 6. When was LTN better?

In speed, when it converges: it finished first in 61 of the 90 pairs. In these cases, a few dozen or a few hundred epochs are enough. There was no pair in which only LTN solved. Its advantage not measured here is being differentiable, which allows coupling it to a neural network.

#### 7. When was LBM better?

In solving rate and in stability: it solved all 84 solvable runs, against 68 for LTN. Sampling accepts increases in energy and starts over up to three times, which allows it to leave local minima. LTN made a single attempt of 2000 epochs. Section 4 shows that a good part of the difference comes from this.

#### 8. Which heuristic performed best?

Degree and greedy were practically tied. With LTN, degree had 86 successes, greedy 85, and random 82. On the two boards with no solution, with LBM, degree and greedy dropped 1 clue, which is the minimum according to RC2, and random dropped 1.5 on average. Since two boards are few, we repeated the comparison on eight others with no solution (section 4), and the difference did not hold: with LBM, the three dropped between 1.00 and 1.04 clues. On these small boards, therefore, the data do not point to a better heuristic.

#### 9. Which method benefits more from MaxSAT?

LTN, if satisfying the relaxed KB is enough: 75.56% to 93.70%, against 93.33% to 100% for LBM. Part of this gain, however, comes from dropping correct clues. In 41 runs on boards that had a solution, LTN got stuck and the loop relaxed clues unnecessarily. In 26 of them, the final solution contradicted some original clue; in 12, it matched the clues anyway; and three ended with violations. This did not happen with LBM, for which the repair acted only on the boards with no solution.

#### 10. Does LBM generate solutions from the empty board?

Yes. With 30 seeds and no clues, it generated 30 valid grids, all different, in 11,861 steps on average. This illustrates its generative nature: the energy is zero exactly on the valid grids, and sampling reaches them without solved examples. The test does not show that the sampling is uniform over the 288 grids.

#### 11. Limitations

- **LTN:** it depends on the starting point and on the existential operator, and each attempt that gets stuck uses up all the epochs.
- **LBM:** it depends on the temperature, the number of steps, and the type of move, which matters on 9×9 (section 6.2).
- **Repair:** it does not distinguish a board with no solution from a solver that got stuck.

## 4. Extra reasoning strategies

This experiment came after the main benchmark and does not change its results. It was run on another machine, with the same 30 boards and three seeds. LTN repeated the same successes and failures in the 90 runs, but the times should not be compared with those in section 2. The code is in [estrategias.py](../sudoku/estrategias.py) and the data in [results_estrategias.csv](../resultados/estrategias/results_estrategias.csv).

|Strategy|Solvable (84): original clues|Unsolvable (6): rules satisfied|Clues dropped unnecessarily|Mean time (s), solvable|
|---|---|---|---|---|
|LTN (original configuration)|68|0|–|7.55|
|LTN with p-mean existential|80|0|–|4.69|
|LTN with restarts|81|0|–|4.10|
|LTN with p-mean and restarts|84|0|–|4.25|
|LBM|84|0|–|2.14|
|LTN + degree|73|5|17|9.06|
|LTN with restarts + degree|81|5|1|4.38|
|LBM + degree|84|6|0|2.37|
|Unit propagation only|81|0|–|0.003|
|Hybrid with LTN|84|6|0|0.05|
|Hybrid with LBM|84|6|0|0.05|

**Restarts in LTN.** One attempt of 2000 epochs was replaced by up to four of 500, with the same total limit. LTN usually converges in a few hundred epochs or gets stuck, so starting over pays off more than insisting.

**Existential operator.** The LTN in this project uses the probabilistic sum, 1 − ∏(1 − x), rather than the p-mean of LTNtorch. With the mean (p = 2), even the correct solution receives a satisfaction of 0.50, against 0.999 with the sum. Even so, the mean solved more boards. Our interpretation is that this happens because training stops as soon as the argmax forms a valid board, without requiring high satisfaction. The fuzzy value should therefore not be read as a probability of success.

**Unit propagation.** This is the DPLL rule: when only one possible literal remains in a clause, it is fixed. It solved the 27 boards with a unique solution on its own and reported a conflict on the two with no solution. This shows that the 4×4 benchmark boards, including the hard ones, do not require search when they have a unique solution.

**Exact MaxSAT.** RC2, from PySAT, computes the smallest number of clues to drop: 1 on each of the two boards with no solution.

**Hybrid.** It propagates, calls LTN (with restarts) or LBM only if an empty cell remains, and only relaxes clues when RC2 shows that there is no solution. This resolves the limitation of the repair pointed out in question 11. On 4×4, however, it called LTN or LBM in only 9 of the 90 runs; the others were settled by propagation alone. The role of the solver is clearer on the 9×9 boards with fewer clues (section 6.2).

**Repair on more boards with no solution.** The main benchmark has only two boards with no solution, too few to compare heuristics. We added eight, each with four clues and no visible repetition in a row, column, or block. On all of them, RC2 confirms that dropping one clue is enough. There are 24 runs per row (8 boards × 3 seeds).

|Solver|Strategy|Rules satisfied (of 24)|With the minimum of 1 clue|Clues dropped, mean|Mean time (s)|
|---|---|---|---|---|---|
|LTN|degree|16|15|1.04|49.95|
|LTN|random|16|15|1.12|55.19|
|LTN|greedy|16|15|1.04|51.18|
|LTN|hybrid|22|22|1.00|4.21|
|LTN with restarts|degree|20|19|1.04|49.69|
|LTN with restarts|random|20|19|1.17|54.55|
|LTN with restarts|greedy|20|19|1.04|51.79|
|LTN with restarts|hybrid|24|24|1.00|2.71|
|LBM|degree|24|23|1.04|15.38|
|LBM|random|24|24|1.00|13.29|
|LBM|greedy|24|23|1.04|14.37|
|LBM|hybrid|24|24|1.00|0.97|

The result depends more on the solver than on the heuristic: replacing degree with greedy or random did not change any success total, and replacing LTN with LBM changed it from 16 to 24. The loop spends an entire search to find out that the board has no solution, and the hybrid avoids this cost because RC2 answers first. The boards are in [benchmark_4x4_sem_solucao.csv](../data/benchmark_4x4_sem_solucao.csv) and the runs in [results_estrategias_reparo.csv](../resultados/estrategias/results_estrategias_reparo.csv).

**What happens before extraction.** The argmax chooses one number per cell and thereby hides the R1 violations. To see the error of each method, we counted the violated clauses in the state before extraction (for LTN, a literal counts as true when its degree exceeds 0.5):

|Method|Failures|R1|R2|R3|R4|Cells with no value|Cells with more than one value|
|---|---|---|---|---|---|---|---|
|LTN|22|85|23|23|23|54|31|
|LBM|6|6|6|12|6|–|–|

For LTN, more than half of the violations are in R1. Training stalls with cells in which no number exceeds 0.5 and others in which two do, and rows, columns, and blocks are almost satisfied by this incomplete assignment. When the argmax forces each cell to have one number, the error reappears as repetition in R2, R3, and R4, which is what question 5 records. For LBM, the six cases are the boards with no solution: the energy stops at the smallest conflict that the search found, and no state has zero energy.

## 5. Three complete repair histories

The summaries below record all the repair calls and their boards. The linked files keep every point of satisfaction or energy, including the LBM attempts. Cases 1 and 2 come from the run on the six-board sample, and case 3 comes from the extended benchmark. This makes it possible to reproduce three distinct trajectories without mixing their times in the same statistics. The coordinates of the resets start at 1.

**Case 1. LBM + MaxSAT with degree, board 2, seed 0.**

Input: `0 0 0 1 / 3 0 0 0 / 0 2 0 0 / 0 0 3 0`. Output: `4 3 2 1 / 2 1 4 3 / 3 2 1 4 / 1 4 3 2`. Repairs: 1. Final violations: 0 in the active KB and 1 in the original.

|Iter.|Viol.|Reset|Trace summary|Proposed board|
|---|---|---|---|---|
|0|6|(2,1)|60000 steps. initial → final energy per attempt: 430 → 60, 360 → 80, 450 → 60|4 3 2 1 / 3 1 4 3 / 3 2 1 4 / 1 4 3 2|
|1|0|none|7624 steps. initial → final energy per attempt: 420 → 0|4 3 2 1 / 2 1 4 3 / 3 2 1 4 / 1 4 3 2|

[Full traces and active clues](../resultados/4x4/results.sample.repair_traces.json).

**Case 2. LTN + MaxSAT with greedy, board 1, seed 0.**

Input: `0 0 3 4 / 0 0 1 0 / 2 0 0 0 / 0 3 0 0`. Output: `1 2 3 4 / 3 4 1 2 / 4 1 2 3 / 2 3 4 1`. Repairs: 2. Final violations: 0 in the active KB and 1 in the original.

|Iter.|Viol.|Reset|Trace summary|Proposed board|
|---|---|---|---|---|
|0|18|(1,3)|2000 epochs. satisfaction 0.68 → 0.78|1 2 3 4 / 3 2 1 2 / 2 1 3 3 / 1 3 2 1|
|1|12|(3,1)|2000 epochs. satisfaction 0.69 → 0.77|2 1 3 4 / 4 3 1 2 / 2 4 2 1 / 1 3 4 4|
|2|0|none|96 epochs. satisfaction 0.69 → 0.73|1 2 3 4 / 3 4 1 2 / 4 1 2 3 / 2 3 4 1|

[Full traces and active clues](../resultados/4x4/results.sample.repair_traces.json).

**Case 3. LTN + MaxSAT with random, board 28, seed 1.**

Input: `0 0 0 0 / 1 4 0 0 / 0 0 4 3 / 0 0 0 0`. Output: `2 1 3 4 / 3 4 1 2 / 1 2 4 3 / 4 3 2 1`. Repairs: 1. Final violations: 0 in the active KB and 1 in the original.

|Iter.|Viol.|Reset|Trace summary|Proposed board|
|---|---|---|---|---|
|0|6|(2,1)|2000 epochs. satisfaction 0.69 → 0.80|2 3 1 4 / 1 4 3 2 / 1 2 4 3 / 3 1 2 1|
|1|0|none|136 epochs. satisfaction 0.70 → 0.75|2 1 3 4 / 3 4 1 2 / 1 2 4 3 / 4 3 2 1|

[Full traces and active clues](../resultados/4x4/results.repair_traces.json).

## 6. 9×9 bonus

### 6.1 Original benchmark

The adaptation uses 3×3 blocks, 729 variables, and 11,988 clauses before the clues. Nine boards were evaluated, three per level, with seed 0 and a 60-second cutoff for each configuration. The totals include the three heuristics in the methods with MaxSAT. In 72 runs, 16 solved with the original clues, two returned invalid results, and 54 reached the limit. The high number of interruptions limits the comparison between heuristics and comes from both the budget and the machine load. This protocol differs from the 4×4 one and uses a single seed.

|Method|N|Original|Invalid|Timeout|
|---|---|---|---|---|
|LTN|9|3|0|6|
|LBM|9|1|2|6|
|LTN + MaxSAT|27|9|0|18|
|LBM + MaxSAT|27|3|0|24|

In a controlled demonstration, cell (1,1) received a value that duplicated a clue in the first row. With degree, LTN and LBM identified six initial violations and obtained zero violations in the active KB after one repair at that coordinate. In both, the original KB kept one violation. This demonstration checks the 9×9 repair cycle and was recorded separately to preserve the interpretation of the benchmark. See [results_9x9.csv](../resultados/9x9/results_9x9.csv) and [bonus_9x9_demo.json](../resultados/9x9/bonus_9x9_demo.json).

### 6.2 Cell-wise LBM and hybrid

A later experiment, on the same nine boards, with seeds 0, 1, and 2, on another machine, and with no time cutoff. The original methods were run again to make the comparison fair. Each level has nine runs; the table counts those that respect all the original clues.

|Method|Easy|Medium|Hard|Mean time (s): easy / medium / hard|
|---|---|---|---|---|
|Original LTN|6|2|0|21.7 / 41.2 / 46.0|
|LTN with p-mean and restarts|0|0|0|45.6 / 44.6 / 47.7|
|Original LBM|5|0|0|20.2 / 28.2 / 26.7|
|Cell-wise LBM|9|9|7|0.02 / 0.65 / 7.45|
|Unit propagation|9|9|9|0.04 / 0.04 / 0.04|
|Hybrid|9|9|9|0.10 / 0.08 / 0.07|

**Cell-wise LBM.** The energy and the Metropolis rule are the same. What changes is the proposal: instead of flipping one or two bits, the number of a whole cell is changed. In the original LBM, many number changes pass through a state in which the cell is empty or has two numbers, which costs energy. With the direct change, R1 always holds. The temperatures also changed (from 10 to 2.5, instead of 50 to 0.5), as did the budget (up to ten attempts of two million steps, instead of three of 100 thousand). The temperatures were tuned on the same boards, mostly with other seeds.

**Where the gain comes from.** To separate the effects, we started from the original LBM and changed one factor at a time, with three seeds. The table counts the runs solved, on the nine benchmark boards and on the ten with fewer clues described below.

|Proposal|Temperatures|Steps|Benchmark (27)|36 clues (15)|26 clues (15)|
|---|---|---|---|---|---|
|Bits (original LBM)|50 to 0.5|3 × 100 thousand|5|1|0|
|Bits|10 to 2.5|3 × 100 thousand|8|1|0|
|Cell|50 to 0.5|3 × 100 thousand|8|3|0|
|Cell|10 to 2.5|3 × 100 thousand|15|6|0|
|Cell|50 to 0.5|10 × 2 million|26|15|6|
|Cell (cell-wise LBM)|10 to 2.5|10 × 2 million|25|15|9|

No single change explains the gain. The cell-wise move with more steps is the combination that matters most. With 100 thousand steps, the new temperatures help; with two million, the difference is small. The cell-wise move is also cheaper: with the same step limit, each run took about 0.3 s, against 23 to 31 s for the bit proposal, partly because the change in energy comes from counters rather than from the clauses. We did not test the bit proposal with two million steps because of the cost. The code is in [ablacao.py](../sudoku_9x9/ablacao.py) and the data in [results_9x9_ablacao.csv](../resultados/estrategias/results_9x9_ablacao.csv).

**What did not work.** The p-mean with restarts, the best LTN configuration on 4×4, did not solve any 9×9 board. The 4×4 result does not transfer.

**Propagation.** It solved all nine boards on its own. Even the hard ones, with 30 clues, are solved by direct deduction, without search. On them, therefore, we cannot tell whether the hybrid needs the solver. The set with fewer clues, below, answers this.

**Boards with no solution.** We replaced one clue on each board with another that makes it unsolvable without any visible repeated number. RC2 confirms that dropping one clue is enough on each of them. In the 27 runs, the hybrid always dropped 1 clue, in 0.24 s on average. The cell-wise LBM with degree also finished all of them, but dropped 1.56 clues on average and took 26.7 s.

**Boards with fewer clues.** To require search, we used ten other boards with a unique solution, five with 36 clues and five with 26, obtained by removing clues from complete grids as long as the solution stayed unique. The grids were drawn separately, and none matches those of the benchmark ([tabuleiros.py](../sudoku_9x9/tabuleiros.py)). There are 15 runs per column.

|Method|36 clues|26 clues|Mean time (s): 36 / 26 clues|
|---|---|---|---|
|Original LTN|12|0|23.2 / 43.5|
|LTN with p-mean and restarts|0|0|45.7 / 45.4|
|Original LBM|1|0|26.2 / 27.0|
|Cell-wise LBM|15|9|0.30 / 9.1|
|Unit propagation|15|12|0.02 / 0.03|
|Hybrid|15|15|0.10 / 0.42|

With 26 clues, neither part solves everything: propagation stops on one of the five boards, and the cell-wise LBM fails in six of the 15 runs. Together, they solve all 15. Propagation fixes the cells that can be deduced, and LBM searches only the remaining ones. The set also has five boards with no solution, with 30 clues: the hybrid always dropped 1 clue (0.32 s), and the cell-wise LBM with degree dropped 1.47 on average (27.7 s). The boards are in [benchmark_9x9_busca.csv](../data/benchmark_9x9_busca.csv).

The original LTN solved 12 of 15 with 36 clues, but only 2 of 9 on the medium boards of the benchmark, which have the same number of clues. The result depends heavily on the board, and five per group is a small sample. With 30 clues or fewer, it solved none.

The code is in [sudoku_9x9/estrategias.py](../sudoku_9x9/estrategias.py) and the data in [results_9x9_estrategias.csv](../resultados/estrategias/results_9x9_estrategias.csv).

## References

- Mota, E. Assignment 3 of Foundations of AI. [Assignment statement](../ENUNCIADO.pdf) and [theory notes](teoria.md), in Portuguese, ICOMP/UFAM, 2026.
- Badreddine, S., d’Avila Garcez, A., Serafini, L., and Spranger, M. Logic Tensor Networks. Artificial Intelligence, 303, 103649, 2022.
- Carraro, T., Serafini, L., and Aiolli, F. LTNtorch: PyTorch Implementation of Logic Tensor Networks. arXiv:2409.16045, 2024.
- Tran, S., Mota, E., and d’Avila Garcez, A. Reasoning in Neurosymbolic AI. arXiv:2505.20313, 2025.
- Cai, S. and Lei, Z. Old techniques in new ways: Clause weighting, unit propagation and hybridization for maximum satisfiability. Artificial Intelligence, 287, 103354, 2020.
- Ignatiev, A., Morgado, A., and Marques-Silva, J. RC2: an efficient MaxSAT solver. Journal on Satisfiability, Boolean Modeling and Computation, 11(1), 53–64, 2019.
- Kirkpatrick, S., Gelatt, C. D., and Vecchi, M. P. Optimization by Simulated Annealing. Science, 220(4598), 671–680, 1983.
- OpenAI. ChatGPT/Codex. Support in consolidating the metrics, writing, and revision.
- Anthropic. Claude. Support in revising the text and the report.
