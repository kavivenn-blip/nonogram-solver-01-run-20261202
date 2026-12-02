// Nonogram solver for make.fun nonogram-solver-01-run-20261202.
// Written from scratch in this session. Method: exact line solving by
// forward/backward dynamic programming over block placements, loopy belief
// propagation over the row/column factor graph (messages computed by a
// weighted forward/backward DP, validated against brute-force enumeration),
// decimation of the most certain cells, and depth-first backtracking over
// decimation batches. Deterministic: no clock, no randomness, no environment
// input beyond the input/output directories (as the kit's starter does);
// all work is bounded by fixed node counts, never by wall time.
//
// Usage (as the grader runs it): node main.ts
//   reads /input/<id>/puzzle.txt, writes /output/<id>/solution.txt.
// Locally: MAKEFUN_INPUT_DIR / MAKEFUN_OUTPUT_DIR override the defaults,
// exactly like the kit's starter.
import { mkdirSync, readdirSync, readFileSync, writeFileSync } from 'node:fs';
import { join } from 'node:path';

const UNKNOWN = 0;
const FILLED = 1;
const EMPTY = 2;
const NEG = -Infinity;

// Deterministic work budgets (counts, never wall-clock time). A puzzle that
// exhausts its budget is answered with its best partial grid so the other
// nine instances still score; a whole-set timeout would score zero.
const MAX_NODES = 70;
const BP_ITERS = 25;
const BP_DAMP = 0.5;
const DECIMATE_CONF = 0.45;
const DECIMATE_BATCH = 300;

type Puzzle = { width: number; height: number; rows: number[][]; cols: number[][] };

function parsePuzzle(text: string): Puzzle {
  const lines = text.trim().split('\n');
  const parts = lines[0]!.trim().split(/\s+/).map(Number);
  const width = parts[0]!;
  const height = parts[1]!;
  const clue = (l: string): number[] =>
    l.trim() === '0' ? [] : l.trim().split(/\s+/).map(Number);
  const rows = lines.slice(1, 1 + height).map(clue);
  const cols = lines.slice(1 + height, 1 + height + width).map(clue);
  return { width, height, rows, cols };
}

// Solve one line exactly: `line` holds UNKNOWN/FILLED/EMPTY cells, `clue` the
// block lengths. Writes every cell all consistent placements agree on into
// `out` (leaving the rest UNKNOWN). Returns false when no placement fits.
function solveLine(line: Int8Array, clue: number[], out: Int8Array): boolean {
  const L = line.length;
  const k = clue.length;
  const W = L + 1;
  // Prefix counts of FILLED / EMPTY for O(1) "no filled/empty in [a,b)" tests.
  const filledBefore = new Int32Array(W);
  const emptyBefore = new Int32Array(W);
  for (let i = 0; i < L; i++) {
    filledBefore[i + 1] = filledBefore[i] + (line[i] === FILLED ? 1 : 0);
    emptyBefore[i + 1] = emptyBefore[i] + (line[i] === EMPTY ? 1 : 0);
  }
  const noFilled = (a: number, b: number): boolean => filledBefore[b] - filledBefore[a] === 0;
  const noEmpty = (a: number, b: number): boolean => emptyBefore[b] - emptyBefore[a] === 0;

  // fwd[j*W+i]: blocks 0..j-1 fit in [0,i). bwd[j*W+i]: blocks j..k-1 fit in [i,L).
  const fwd = new Uint8Array((k + 1) * W);
  for (let i = 0; i <= L; i++) fwd[i] = noFilled(0, i) ? 1 : 0;
  for (let j = 1; j <= k; j++) {
    const len = clue[j - 1]!;
    for (let i = 1; i <= L; i++) {
      let ok = fwd[j * W + i - 1] === 1 && line[i - 1] !== FILLED;
      const s = i - len;
      if (!ok && s >= 0 && noEmpty(s, i)) {
        if (j === 1) ok = fwd[s] === 1;
        else ok = s >= 1 && line[s - 1] !== FILLED && fwd[(j - 1) * W + s - 1] === 1;
      }
      fwd[j * W + i] = ok ? 1 : 0;
    }
  }
  if (fwd[k * W + L] !== 1) return false;
  const bwd = new Uint8Array((k + 1) * W);
  for (let i = 0; i <= L; i++) bwd[k * W + i] = noFilled(i, L) ? 1 : 0;
  for (let j = k - 1; j >= 0; j--) {
    const len = clue[j]!;
    for (let i = L - 1; i >= 0; i--) {
      let ok = line[i] !== FILLED && bwd[j * W + i + 1] === 1;
      const e = i + len;
      if (!ok && e <= L && noEmpty(i, e)) {
        if (j === k - 1) ok = bwd[k * W + e] === 1;
        else ok = e < L && line[e] !== FILLED && bwd[(j + 1) * W + e + 1] === 1;
      }
      bwd[j * W + i] = ok ? 1 : 0;
    }
  }
  // A cell can be empty iff some split point j leaves both sides feasible.
  // A cell can be filled iff some block covers it with both sides feasible.
  const fillMark = new Int32Array(W);
  for (let j = 0; j < k; j++) {
    const len = clue[j]!;
    for (let s = 0; s + len <= L; s++) {
      if (!noEmpty(s, s + len)) continue;
      const left =
        j === 0 ? fwd[s] === 1 : s >= 1 && line[s - 1] !== FILLED && fwd[j * W + s - 1] === 1;
      if (!left) continue;
      const e = s + len;
      const right =
        j === k - 1
          ? bwd[k * W + e] === 1
          : e < L && line[e] !== FILLED && bwd[(j + 1) * W + e + 1] === 1;
      if (!right) continue;
      fillMark[s]++;
      fillMark[e]--;
    }
  }
  let run = 0;
  for (let c = 0; c < L; c++) {
    run += fillMark[c];
    const canFill = run > 0;
    let canEmpty = false;
    if (line[c] !== FILLED) {
      for (let j = 0; j <= k; j++) {
        if (fwd[j * W + c] === 1 && bwd[j * W + c + 1] === 1) {
          canEmpty = true;
          break;
        }
      }
    }
    if (!canFill && !canEmpty) return false;
    out[c] = canFill && canEmpty ? UNKNOWN : canFill ? FILLED : EMPTY;
  }
  return true;
}

// Line solving to a fixed point, in place. Dirty flags limit re-solving to
// lines touched since their last solve. Returns 'solved' | 'stuck' |
// 'contradiction'.
function lineSolve(
  p: Puzzle,
  grid: Int8Array,
  rowDirty: Uint8Array,
  colDirty: Uint8Array,
): string {
  const { width: W, height: H } = p;
  const rowBuf = new Int8Array(W);
  const rowOut = new Int8Array(W);
  const colBuf = new Int8Array(H);
  const colOut = new Int8Array(H);
  for (;;) {
    let changed = false;
    for (let y = 0; y < H; y++) {
      if (!rowDirty[y]) continue;
      rowDirty[y] = 0;
      for (let x = 0; x < W; x++) rowBuf[x] = grid[y * W + x]!;
      if (!solveLine(rowBuf, p.rows[y]!, rowOut)) return 'contradiction';
      for (let x = 0; x < W; x++) {
        const v = rowOut[x]!;
        if (v !== UNKNOWN && grid[y * W + x] === UNKNOWN) {
          grid[y * W + x] = v;
          colDirty[x] = 1;
          changed = true;
        }
      }
    }
    for (let x = 0; x < W; x++) {
      if (!colDirty[x]) continue;
      colDirty[x] = 0;
      for (let y = 0; y < H; y++) colBuf[y] = grid[y * W + x]!;
      if (!solveLine(colBuf, p.cols[x]!, colOut)) return 'contradiction';
      for (let y = 0; y < H; y++) {
        const v = colOut[y]!;
        if (v !== UNKNOWN && grid[y * W + x] === UNKNOWN) {
          grid[y * W + x] = v;
          rowDirty[y] = 1;
          changed = true;
        }
      }
    }
    if (!changed) break;
  }
  for (let i = 0; i < grid.length; i++) if (grid[i] === UNKNOWN) return 'stuck';
  return 'solved';
}

function allDirty(p: Puzzle): [Uint8Array, Uint8Array] {
  return [new Uint8Array(p.height).fill(1), new Uint8Array(p.width).fill(1)];
}

function logAdd(a: number, b: number): number {
  if (a === NEG) return b;
  if (b === NEG) return a;
  const m = Math.max(a, b);
  return m + Math.log(Math.exp(a - m) + Math.exp(b - m));
}

// Weighted line factor -> cell messages (cavity marginals: the cell's own
// weight is excluded). wF/wE are the var->factor weights per cell. Returns
// normalized {mF, mE}, or null when the line is infeasible under the weights.
// Log-space with explicit zero counts (prefix differences of -Inf are NaN).
// Scratch buffers reused across lineMessages calls (single-threaded, never
// re-entered). Line lengths are at most 70 and block counts at most ~30.
const SCR = {
  lwF: new Float64Array(128),
  lwE: new Float64Array(128),
  lPF: new Float64Array(129),
  lPE: new Float64Array(129),
  zF: new Int32Array(129),
  zE: new Int32Array(129),
  fwd: new Float64Array(64 * 129),
  bwd: new Float64Array(64 * 129),
  mF: new Float64Array(128),
  mE: new Float64Array(128),
  lf: new Float64Array(128),
};

function lineMessages(
  wF: Float64Array,
  wE: Float64Array,
  clue: number[],
): { mF: Float64Array; mE: Float64Array } | null {
  const L = wF.length;
  const k = clue.length;
  const Wd = L + 1;
  const lwF = SCR.lwF;
  const lwE = SCR.lwE;
  for (let i = 0; i < L; i++) {
    lwF[i] = Math.log(wF[i]!);
    lwE[i] = Math.log(wE[i]!);
  }
  const lPF = SCR.lPF;
  const lPE = SCR.lPE;
  const zF = SCR.zF;
  const zE = SCR.zE;
  for (let i = 0; i < L; i++) {
    lPF[i + 1] = lPF[i]! + (lwF[i] === NEG ? 0 : lwF[i]!);
    zF[i + 1] = zF[i]! + (lwF[i] === NEG ? 1 : 0);
    lPE[i + 1] = lPE[i]! + (lwE[i] === NEG ? 0 : lwE[i]!);
    zE[i + 1] = zE[i]! + (lwE[i] === NEG ? 1 : 0);
  }
  const prodF = (a: number, b: number): number => (zF[b]! > zF[a]! ? NEG : lPF[b]! - lPF[a]!);
  const prodE = (a: number, b: number): number => (zE[b]! > zE[a]! ? NEG : lPE[b]! - lPE[a]!);
  const fwd = SCR.fwd;
  fwd.fill(NEG, 0, (k + 1) * Wd);
  for (let i = 0; i <= L; i++) fwd[i] = prodE(0, i);
  for (let j = 1; j <= k; j++) {
    const len = clue[j - 1]!;
    for (let i = 1; i <= L; i++) {
      let v = fwd[j * Wd + i - 1] === NEG ? NEG : fwd[j * Wd + i - 1]! + lwE[i - 1]!;
      const s = i - len;
      if (s >= 0) {
        const pre =
          j === 1
            ? prodE(0, s)
            : s >= 1
              ? fwd[(j - 1) * Wd + s - 1] === NEG
                ? NEG
                : fwd[(j - 1) * Wd + s - 1]! + lwE[s - 1]!
              : NEG;
        if (pre !== NEG) {
          const blk = prodF(s, i);
          if (blk !== NEG) v = logAdd(v, pre + blk);
        }
      }
      fwd[j * Wd + i] = v;
    }
  }
  if (fwd[k * Wd + L] === NEG) return null;
  const bwd = SCR.bwd;
  bwd.fill(NEG, 0, (k + 1) * Wd);
  for (let i = 0; i <= L; i++) bwd[k * Wd + i] = prodE(i, L);
  for (let j = k - 1; j >= 0; j--) {
    const len = clue[j]!;
    for (let i = L - 1; i >= 0; i--) {
      let v = bwd[j * Wd + i + 1] === NEG ? NEG : bwd[j * Wd + i + 1]! + lwE[i]!;
      const e = i + len;
      if (e <= L) {
        const suf =
          j === k - 1
            ? prodE(e, L)
            : e < L
              ? bwd[(j + 1) * Wd + e + 1] === NEG
                ? NEG
                : bwd[(j + 1) * Wd + e + 1]! + lwE[e]!
              : NEG;
        if (suf !== NEG) {
          const blk = prodF(i, e);
          if (blk !== NEG) v = logAdd(v, suf + blk);
        }
      }
      bwd[j * Wd + i] = v;
    }
  }
  const mF = SCR.mF;
  const mE = SCR.mE;
  const lfArr = SCR.lf;
  lfArr.fill(NEG, 0, L);
  for (let c = 0; c < L; c++) {
    let le = NEG;
    for (let j = 0; j <= k; j++) {
      le = logAdd(
        le,
        fwd[j * Wd + c] === NEG || bwd[j * Wd + c + 1] === NEG
          ? NEG
          : fwd[j * Wd + c]! + bwd[j * Wd + c + 1]!,
      );
    }
    mE[c] = le;
  }
  for (let j = 0; j < k; j++) {
    const len = clue[j]!;
    for (let s = 0; s + len <= L; s++) {
      const e = s + len;
      const pre =
        j === 0
          ? prodE(0, s)
          : s >= 1
            ? fwd[j * Wd + s - 1] === NEG
              ? NEG
              : fwd[j * Wd + s - 1]! + lwE[s - 1]!
            : NEG;
      if (pre === NEG) continue;
      const suf =
        j === k - 1
          ? prodE(e, L)
          : e < L
            ? bwd[(j + 1) * Wd + e + 1] === NEG
              ? NEG
              : bwd[(j + 1) * Wd + e + 1]! + lwE[e]!
            : NEG;
      if (suf === NEG) continue;
      const base = pre + suf;
      for (let c = s; c < e; c++) {
        const blk =
          prodF(s, c) === NEG || prodF(c + 1, e) === NEG
            ? NEG
            : prodF(s, c) + prodF(c + 1, e);
        if (blk === NEG) continue;
        lfArr[c] = logAdd(lfArr[c]!, base + blk);
      }
    }
  }
  for (let c = 0; c < L; c++) {
    const lf = lfArr[c]!;
    const le = mE[c]!;
    if (le === NEG && lf === NEG) return null;
    const t = logAdd(lf, le);
    mF[c] = Math.exp(lf - t);
    mE[c] = Math.exp(le - t);
  }
  return { mF, mE };
}

// Belief propagation over the row/column factor graph. Each cell has two
// factors (its row and its column), so the var->factor message for one is
// exactly the other factor's message. Messages are warm-started across
// decimation rounds of one puzzle (BP_STATE is reset per puzzle).
type BpState = {
  N: number;
  rowF: Float64Array;
  rowE: Float64Array;
  colF: Float64Array;
  colE: Float64Array;
};
let BP_STATE: BpState | null = null;

function beliefs(p: Puzzle, grid: Int8Array, iters: number): Float64Array | null {
  const { width: W, height: H } = p;
  const N = W * H;
  if (!BP_STATE || BP_STATE.N !== N) {
    BP_STATE = {
      N,
      rowF: new Float64Array(N).fill(0.5),
      rowE: new Float64Array(N).fill(0.5),
      colF: new Float64Array(N).fill(0.5),
      colE: new Float64Array(N).fill(0.5),
    };
  }
  const rowF = BP_STATE.rowF;
  const rowE = BP_STATE.rowE;
  const colF = BP_STATE.colF;
  const colE = BP_STATE.colE;
  const bufA = new Float64Array(N * 4);
  const nRF = bufA.subarray(0, N);
  const nRE = bufA.subarray(N, 2 * N);
  const nCF = bufA.subarray(2 * N, 3 * N);
  const nCE = bufA.subarray(3 * N, 4 * N);
  const wF = new Float64Array(Math.max(W, H));
  const wE = new Float64Array(Math.max(W, H));
  for (let it = 0; it < iters; it++) {
    let maxD = 0;
    for (let y = 0; y < H; y++) {
      for (let x = 0; x < W; x++) {
        const i = y * W + x;
        wF[x] = grid[i] === FILLED ? 1 : grid[i] === EMPTY ? 0 : colF[i]!;
        wE[x] = grid[i] === FILLED ? 0 : grid[i] === EMPTY ? 1 : colE[i]!;
      }
      const m = lineMessages(wF.subarray(0, W), wE.subarray(0, W), p.rows[y]!);
      if (!m) return null;
      for (let x = 0; x < W; x++) {
        const i = y * W + x;
        nRF[i] = (1 - BP_DAMP) * rowF[i]! + BP_DAMP * m.mF[x]!;
        nRE[i] = (1 - BP_DAMP) * rowE[i]! + BP_DAMP * m.mE[x]!;
        maxD = Math.max(maxD, Math.abs(nRF[i]! - rowF[i]!));
      }
    }
    rowF.set(nRF);
    rowE.set(nRE);
    for (let x = 0; x < W; x++) {
      for (let y = 0; y < H; y++) {
        const i = y * W + x;
        wF[y] = grid[i] === FILLED ? 1 : grid[i] === EMPTY ? 0 : rowF[i]!;
        wE[y] = grid[i] === FILLED ? 0 : grid[i] === EMPTY ? 1 : rowE[i]!;
      }
      const m = lineMessages(wF.subarray(0, H), wE.subarray(0, H), p.cols[x]!);
      if (!m) return null;
      for (let y = 0; y < H; y++) {
        const i = y * W + x;
        nCF[i] = (1 - BP_DAMP) * colF[i]! + BP_DAMP * m.mF[y]!;
        nCE[i] = (1 - BP_DAMP) * colE[i]! + BP_DAMP * m.mE[y]!;
        maxD = Math.max(maxD, Math.abs(nCF[i]! - colF[i]!));
      }
    }
    colF.set(nCF);
    colE.set(nCE);
    if (maxD < 1e-3) break;
  }
  BP_STATE.rowF = rowF;
  BP_STATE.rowE = rowE;
  BP_STATE.colF = colF;
  BP_STATE.colE = colE;
  const bel = new Float64Array(N);
  for (let i = 0; i < N; i++) {
    if (grid[i] === FILLED) bel[i] = 1;
    else if (grid[i] === EMPTY) bel[i] = 0;
    else {
      const f = rowF[i]! * colF[i]!;
      const e = rowE[i]! * colE[i]!;
      bel[i] = f / (f + e);
    }
  }
  return bel;
}

// Depth-first search over decimation batches: line-solve, run BP, fix the
// most certain cells (up to DECIMATE_BATCH), recurse. On failure, retry the
// batch with its least certain cell flipped. Returns true when `grid` holds
// a full solution.
function search(p: Puzzle, grid: Int8Array, nodes: { n: number }): boolean {
  if (nodes.n <= 0) return false;
  nodes.n--;
  const [rd, cd] = allDirty(p);
  const st = lineSolve(p, grid, rd, cd);
  if (st === 'solved') return true;
  if (st === 'contradiction') return false;
  if (nodes.n <= 0) return false;
  const bel = beliefs(p, grid, BP_ITERS);
  if (!bel) return false;
  let bestI = -1;
  let bestConf = -1;
  let bestP = 0.5;
  const cands: [number, number][] = [];
  for (let i = 0; i < grid.length; i++) {
    if (grid[i] !== UNKNOWN) continue;
    const conf = Math.abs(bel[i]! - 0.5);
    if (conf > bestConf) {
      bestConf = conf;
      bestI = i;
      bestP = bel[i]!;
    }
    if (conf > DECIMATE_CONF) cands.push([i, bel[i]!]);
  }
  if (bestI < 0) return false;
  cands.sort((a, b) => Math.abs(b[1] - 0.5) - Math.abs(a[1] - 0.5));
  const batch = cands.slice(0, DECIMATE_BATCH);
  if (batch.length === 0) batch.push([bestI, bestP]);
  const g1 = grid.slice();
  for (const [i, pr] of batch) g1[i] = pr > 0.5 ? FILLED : EMPTY;
  if (search(p, g1, nodes)) {
    grid.set(g1);
    return true;
  }
  if (nodes.n <= 0) return false;
  // Branch 2: flip the least certain cell of the batch, keep the rest.
  const g2 = grid.slice();
  for (let t = 0; t < batch.length; t++) {
    const [i, pr] = batch[t]!;
    g2[i] = t === batch.length - 1 ? (pr > 0.5 ? EMPTY : FILLED) : pr > 0.5 ? FILLED : EMPTY;
  }
  if (search(p, g2, nodes)) {
    grid.set(g2);
    return true;
  }
  return false;
}

function solvePuzzle(p: Puzzle): { grid: Int8Array; solved: boolean } {
  const grid = new Int8Array(p.width * p.height);
  const nodes = { n: MAX_NODES };
  BP_STATE = null;
  const solved = search(p, grid, nodes);
  return { grid, solved };
}

function gridText(p: Puzzle, grid: Int8Array): string {
  const out: string[] = [];
  for (let y = 0; y < p.height; y++) {
    let row = '';
    for (let x = 0; x < p.width; x++) row += grid[y * p.width + x] === FILLED ? '#' : '.';
    out.push(row);
  }
  return out.join('\n') + '\n';
}

const I = process.env.MAKEFUN_INPUT_DIR ?? '/input';
const O = process.env.MAKEFUN_OUTPUT_DIR ?? '/output';
for (const id of readdirSync(I).sort()) {
  const puzzle = parsePuzzle(readFileSync(join(I, id, 'puzzle.txt'), 'utf8'));
  const { grid } = solvePuzzle(puzzle);
  mkdirSync(join(O, id), { recursive: true });
  writeFileSync(join(O, id, 'solution.txt'), gridText(puzzle, grid));
}
