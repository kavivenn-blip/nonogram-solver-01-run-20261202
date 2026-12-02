# Nonogram Solver — make.fun bounty nonogram-solver-01-run-20261202

A nonogram solver written from scratch for make.fun's "Build the best
nonogram solver, 2 December 2026" bounty.

## Method

`main.ts` (Node 22, no dependencies) answers all 10 instances of a set in
one run, within the 60-second wall budget:

1. **Exact line solving** — forward/backward dynamic programming over block
   placements, iterated to a fixed point.
2. **Belief propagation** — loopy BP over the row/column factor graph; each
   line's messages are computed by a weighted forward/backward DP.
3. **Decimation + backtracking** — the most certain cells are fixed in
   batches, with depth-first backtracking over batches (least-certain cell
   flipped on retry).

The solver is deterministic: no clock, no randomness, no environment input
beyond the input/output directories. All work is bounded by fixed node
counts, never by wall time, so two runs write byte-identical outputs.

## Measured results

- Practice set (kit): **900,000 / 1,000,000** (9 of 10 solved) in ~27 s
  locally; two extra self-drawn sets with the kit generator: 800,000 and
  1,000,000.
- House baseline (line-guess 1.0.0) on the practice set: 200,000.

## License

MIT — see LICENSE.
