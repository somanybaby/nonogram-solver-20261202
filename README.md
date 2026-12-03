# Nonogram solver — make.fun nonogram-solver-01-run-20261202

[![make.fun](https://make.fun/badge/nonogram-solver-01-run-20261202.svg)](https://make.fun/bounty/nonogram-solver-01-run-20261202)
[![rank](https://make.fun/badge/nonogram-solver-01-run-20261202/somanybaby/nonogram-solver-20261202/rank.svg)](https://make.fun/bounty/nonogram-solver-01-run-20261202)
[![reward](https://make.fun/badge/nonogram-solver-01-run-20261202/somanybaby/nonogram-solver-20261202/reward.svg)](https://make.fun/bounty/nonogram-solver-01-run-20261202)

Entry for the make.fun bounty "Build the best nonogram solver, 2 December 2026"
($150 over 50 places). One program, `main.ts`, answers 10 nonograms in one run
of at most 60 seconds on Node 22 — no installs, no network, no clock reads.
Any grid satisfying every row and column clue scores the instance's 1,000
points, whether or not it is the grid the generator planted.

## How it works

- **Line solver**: a finite-state machine over (clue index, run progress).
  Forward/backward reachability gives, per cell, whether it can be filled or
  empty in some legal placement; single-way cells are forced. The same DP
  counts legal placements (capped) and enumerates them for branching.
- **Propagation**: dirty-line queue with a whole-search cache keyed by
  (line, input hash), content-verified on every hit.
- **Root probing** (small/mid boards): every unknown cell is tried both ways;
  a value that propagates to a contradiction forces the opposite.
- **Search**: branch on the line with the fewest legal placements and
  enumerate its placements; otherwise probe the tightest lines' cells and
  branch on the best worst-case gain. Deterministic restarts grow the node
  budget geometrically and rotate placement/value order by attempt.
- **Belief propagation** (the workhorse on 60–70 boards, where root
  propagation determines almost nothing): sum-product messages on the
  row/column automaton factor graph — forward/backward DP per line factor
  with active-state lists and dirty-line scheduling — followed by
  decimation: the most-biased cells are fixed in small batches, with a
  decision stack that flips a batch's first cell on contradiction.
  Variants layer soft fixing (prior logits ramped up over rounds),
  cross-restart consensus priors, and a BP-guided DFS finish.
- **Local search**: min-conflicts over per-line min-flip costs, maintained
  as forward/backward cost tables so a flip's delta is an O(states)
  lookup. Moves are steepest-descent flips across the worst lines plus
  exact line repairs — the legal placement of a line minimizing total
  cost, computed by DP over perpendicular deltas — with tabu, noisy repair
  weights, repair-sweep kicks and restarts. Used as a polish/endgame
  phase around BP's near-miss assignments (flip DFS, rectangle BP,
  conflict-driven free-set DFS). RNG is seeded from the puzzle content,
  so runs are byte-identical.
- **LNS**: cells in zero-cost rows and columns of local search's best
  assignment are fixed and DFS solves the rest exactly, relaxing the fixing
  set (full → half → quarter) when it proves inconsistent.
- **Batch allocation**: puzzles are attempted smallest first under per-tier
  caps; leftover budget goes to the unsolved puzzle closest to done (lowest
  local-search cost), each time as a fresh salted exploration.

Everything is budgeted in work counts (search nodes, probes, local-search
steps), never wall-clock time, so two executions write the same bytes.

## Measured results (kit practice set, official scorer)

| entry | score / 1,000,000 | solved | time |
|---|---|---|---|
| this entry | **1,000,000** | 10/10 | ~8 s |
| house baseline line-guess 1.0.0 | 200,000 | 2/10 | ~4 s |

The four 60–70 boards are random planted grids at density ≈0.5 filtered to
defeat line solving alone (root propagation determines under 1% of cells).
Pure local search stalls at a total line cost of ~260–290 on them; belief
propagation on the line-automaton factor graph closes them. On fresh
generator draws the entry scores 800,000–1,000,000 with a worst observed
wall of ~33 s of the 60 s budget; unsolved boards are answered in valid
format regardless, so the entry passes the format gate.

## Files

- `main.ts` — entry point: reads `MAKEFUN_INPUT_DIR/<id>/puzzle.txt`
  (defaults `/input`), writes `MAKEFUN_OUTPUT_DIR/<id>/solution.txt`
  (defaults `/output`), i001–i010.
- `solver.ts` — the solver core described above (no dependencies, erasable
  TypeScript only).
- `LICENSE` — MIT (kit starter).

## Run locally

```sh
mkdir -p out
MAKEFUN_INPUT_DIR=practice/input MAKEFUN_OUTPUT_DIR=out node main.ts
```
