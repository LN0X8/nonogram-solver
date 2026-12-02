// Nonogram solver for make.fun nonogram-solver-01-run-20261202.
// Own implementation, v2: a bitset line solver (a small DFA over the clue's
// blocks, its state set held as machine words and stepped with shifts and
// masks) to a fixed point, probing at the root for small/medium puzzles,
// then deterministic depth-first search. Search branches on the whole line
// with the fewest placements when that count is small, else on the
// (line, block) with the fewest possible start positions (a block branch
// fixes a whole run plus its separators, far stronger than one cell), else
// on one cell. Work is counted in line-solve passes, never the wall clock,
// so two runs agree byte for byte. Node 22, stdlib only.
import { mkdirSync, readdirSync, readFileSync, writeFileSync } from 'node:fs';
import { join } from 'node:path';

const UNKNOWN = 0;
const FILLED = 1;
const EMPTY = 2;

type Puzzle = { width: number; height: number; rows: number[][]; cols: number[][] };

function readPuzzle(text: string): Puzzle {
  const lines = text.trim().split('\n');
  const [width, height] = lines[0]!.split(' ').map(Number);
  const clue = (l: string) => (l.trim() === '0' ? [] : l.trim().split(/\s+/).map(Number));
  return {
    width: width!, height: height!,
    rows: lines.slice(1, 1 + height!).map(clue),
    cols: lines.slice(1 + height!, 1 + height! + width!).map(clue),
  };
}

// ---- Bitset line solver: a DFA over the clue's blocks ----
// States, in bit order: G_0, then for each block j its cells B_{j,0..len-1},
// then G_{j+1}; G_j is the gap state "j blocks placed, ready for block j".
// Reading '#': G_j -> B_{j,0}, B_{j,o} -> B_{j,o+1} (a full block cannot
// take '#'); reading '.': G_j -> G_j, B_{j,len-1} -> G_{j+1}. The state set
// is a bitset of N = k + sum(len) + 1 bits, held as W = ceil(N/32) machine
// words, so a step is a shift plus a few AND/ORs. A forward pass gives the
// reachable state set before each cell, a backward pass the sets from which
// the suffix completes; a cell can be '#' (resp. '.') iff the '#' (resp.
// '.') step from the forward set meets the backward set. The same two
// passes give every block's possible start positions, for branching.
type LineDFA = {
  L: number; k: number; lens: number[]; W: number;
  hashDest: Uint32Array; dotStay: Uint32Array; dotDest: Uint32Array;
  hashSrc: Uint32Array; dotSrc: Uint32Array; accept: Uint32Array;
  gBit: Int32Array; bEndBit: Int32Array;
};

function makeLineDFA(clue: number[], L: number): LineDFA {
  const k = clue.length;
  const pref = new Int32Array(k + 1);
  for (let j = 0; j < k; j++) pref[j + 1] = pref[j]! + clue[j]!;
  const N = k + pref[k]! + 1;
  const W = Math.max(1, Math.ceil(N / 32));
  const gBit = new Int32Array(k + 1);
  const bEndBit = new Int32Array(k);
  for (let j = 0; j <= k; j++) gBit[j] = j + pref[j]!;
  for (let j = 0; j < k; j++) bEndBit[j] = gBit[j]! + clue[j]!;
  const set = (a: Uint32Array, bit: number) => { a[bit >> 5]! |= (1 << (bit & 31)); };
  const hashDest = new Uint32Array(W);
  const dotStay = new Uint32Array(W);
  const dotDest = new Uint32Array(W);
  const hashSrc = new Uint32Array(W);
  const dotSrc = new Uint32Array(W);
  const accept = new Uint32Array(W);
  for (let j = 0; j < k; j++) {
    for (let o = 0; o < clue[j]!; o++) set(hashDest, gBit[j]! + 1 + o);
    set(hashSrc, gBit[j]!);
    for (let o = 0; o < clue[j]! - 1; o++) set(hashSrc, gBit[j]! + 1 + o);
    set(dotSrc, bEndBit[j]!);
  }
  for (let j = 0; j <= k; j++) set(dotStay, gBit[j]!);
  for (let j = 1; j <= k; j++) set(dotDest, gBit[j]!);
  set(accept, gBit[k]!);
  if (k > 0) set(accept, bEndBit[k - 1]!);
  return { L, k, lens: clue, W, hashDest, dotStay, dotDest, hashSrc, dotSrc, accept, gBit, bEndBit };
}

// Scratch reused across solveLineDFA calls (single-threaded, sequential).
// fwd/bwd hold the forward/backward state set at each position, stride 4
// words (W <= 4 for lines up to 70 cells: N <= 106).
const dfaScratch = {
  fwd: new Uint32Array(71 * 4),
  bwd: new Uint32Array(71 * 4),
  emptyBefore: new Int32Array(71),
  s: new Uint32Array(4),
  t: new Uint32Array(4),
  sh: new Uint32Array(4),
};

function shl1(dst: Uint32Array, src: Uint32Array, W: number, srcOff = 0): void {
  for (let w = 0; w < W; w++) dst[w] = (src[srcOff + w]! << 1) | (w > 0 ? src[srcOff + w - 1]! >>> 31 : 0);
}
function shr1(dst: Uint32Array, src: Uint32Array, W: number, srcOff = 0): void {
  for (let w = 0; w < W; w++) dst[w] = (src[srcOff + w]! >>> 1) | (w + 1 < W ? src[srcOff + w + 1]! << 31 : 0);
}
function isZero(a: Uint32Array, W: number): boolean {
  for (let w = 0; w < W; w++) if (a[w] !== 0) return false;
  return true;
}

// One line solved exactly. Writes the cells every consistent placement
// agrees on into `out`. When `starts` is given, it is filled with every
// block's possible start positions (same pass). Returns false on
// contradiction. `line` is not modified.
function solveLineDFA(line: Int8Array, dfa: LineDFA, out: Int8Array, starts: number[][] | null): boolean {
  const L = dfa.L;
  const W = dfa.W;
  const k = dfa.k;
  const { fwd, bwd, emptyBefore, s: S, t: T, sh } = dfaScratch;
  for (let i = 0; i < L; i++) emptyBefore[i + 1] = emptyBefore[i]! + (line[i] === EMPTY ? 1 : 0);
  const noEmpty = (a: number, b: number) => emptyBefore[b]! - emptyBefore[a]! === 0;
  // Forward pass: S is the state set before cell i; fwd[i] stores it.
  for (let w = 0; w < W; w++) { S[w] = 0; fwd[w] = 0; }
  S[0] = 1; fwd[0] = 1;
  for (let i = 0; i < L; i++) {
    const v = line[i]!;
    shl1(sh, S, W);
    if (v === FILLED) {
      for (let w = 0; w < W; w++) S[w] = sh[w]! & dfa.hashDest[w]!;
    } else if (v === EMPTY) {
      for (let w = 0; w < W; w++) S[w] = (S[w]! & dfa.dotStay[w]!) | (sh[w]! & dfa.dotDest[w]!);
    } else {
      for (let w = 0; w < W; w++) S[w] = (sh[w]! & dfa.hashDest[w]!) | (S[w]! & dfa.dotStay[w]!) | (sh[w]! & dfa.dotDest[w]!);
    }
    if (isZero(S, W)) return false;
    for (let w = 0; w < W; w++) fwd[(i + 1) * 4 + w] = S[w]!;
  }
  let acc = false;
  for (let w = 0; w < W; w++) if ((S[w]! & dfa.accept[w]!) !== 0) { acc = true; break; }
  if (!acc) return false;
  // Backward pass: T is the state set after cell i; bwd[i] stores the set
  // before cell i (states from which the suffix starting at i completes).
  for (let w = 0; w < W; w++) { T[w] = dfa.accept[w]!; bwd[L * 4 + w] = T[w]!; }
  for (let i = L - 1; i >= 0; i--) {
    const v = line[i]!;
    shr1(sh, T, W);
    if (v === FILLED) {
      for (let w = 0; w < W; w++) T[w] = sh[w]! & dfa.hashSrc[w]!;
    } else if (v === EMPTY) {
      for (let w = 0; w < W; w++) T[w] = (T[w]! & dfa.dotStay[w]!) | (sh[w]! & dfa.dotSrc[w]!);
    } else {
      for (let w = 0; w < W; w++) T[w] = (sh[w]! & dfa.hashSrc[w]!) | (T[w]! & dfa.dotStay[w]!) | (sh[w]! & dfa.dotSrc[w]!);
    }
    if (isZero(T, W)) return false;
    for (let w = 0; w < W; w++) bwd[i * 4 + w] = T[w]!;
  }
  if ((bwd[0]! & 1) === 0) return false; // G_0 must reach the suffix
  // Forced cells: '#' is possible iff the '#' step from fwd[i] meets
  // bwd[i+1]; '.' likewise.
  for (let i = 0; i < L; i++) {
    if (line[i] !== UNKNOWN) { out[i] = line[i]!; continue; }
    shl1(sh, fwd, W, i * 4);
    let canHash = false;
    let canDot = false;
    for (let w = 0; w < W; w++) {
      const bw = bwd[(i + 1) * 4 + w]!;
      if (((sh[w]! & dfa.hashDest[w]!) & bw) !== 0) canHash = true;
      const dot = (fwd[i * 4 + w]! & dfa.dotStay[w]!) | (sh[w]! & dfa.dotDest[w]!);
      if ((dot & bw) !== 0) canDot = true;
    }
    if (!canHash && !canDot) return false;
    out[i] = canHash && canDot ? UNKNOWN : canHash ? FILLED : EMPTY;
  }
  if (starts !== null) {
    for (let j = 0; j < k; j++) {
      const len = dfa.lens[j]!;
      const arr: number[] = [];
      const gBit = dfa.gBit[j]!;
      const gw = gBit >> 5;
      const gm = 1 << (gBit & 31);
      const eBit = dfa.bEndBit[j]!;
      const ew = eBit >> 5;
      const em = 1 << (eBit & 31);
      const nBit = j + 1 <= k ? dfa.gBit[j + 1]! : 0;
      const nw = nBit >> 5;
      const nm = 1 << (nBit & 31);
      for (let s = 0; s + len <= L; s++) {
        if (emptyBefore[s + len]! - emptyBefore[s]! !== 0) continue;
        if ((fwd[s * 4 + gw]! & gm) === 0) continue;
        const e = s + len;
        if (j === k - 1) {
          if ((bwd[e * 4 + ew]! & em) === 0) continue;
        } else {
          if (e >= L) continue;
          if (line[e] === FILLED) continue;
          if ((bwd[(e + 1) * 4 + nw]! & nm) === 0) continue;
        }
        arr.push(s);
      }
      starts.push(arr);
    }
  }
  return true;
}

type Prep = { p: Puzzle; rowDFA: LineDFA[]; colDFA: LineDFA[] };

function prepare(p: Puzzle): Prep {
  return {
    p,
    rowDFA: p.rows.map((c) => makeLineDFA(c, p.width)),
    colDFA: p.cols.map((c) => makeLineDFA(c, p.height)),
  };
}

function lineClue(cells: ArrayLike<number>): number[] {
  const out: number[] = [];
  let n = 0;
  for (let i = 0; i < cells.length; i++) {
    if (cells[i] === FILLED) n++;
    else if (n > 0) { out.push(n); n = 0; }
  }
  if (n > 0) out.push(n);
  return out;
}

function verify(p: Puzzle, grid: Int8Array): boolean {
  const { width: W, height: H } = p;
  const same = (a: number[], b: number[]) => a.length === b.length && a.every((v, i) => v === b[i]);
  for (let y = 0; y < H; y++) if (!same(lineClue(grid.subarray(y * W, (y + 1) * W)), p.rows[y]!)) return false;
  for (let x = 0; x < W; x++) {
    const col = new Int8Array(H);
    for (let y = 0; y < H; y++) col[y] = grid[y * W + x]!;
    if (!same(lineClue(col), p.cols[x]!)) return false;
  }
  return true;
}

type Status = 'solved' | 'stuck' | 'contradiction';

// Line solving to a fixed point on `grid` in place. `work` counts DFA line
// passes; stops at `budget` with status 'stuck'. Dirty flags limit the
// first pass to lines whose cells changed since the parent's fixed point.
const lsBuf = { row: new Int8Array(70), rowOut: new Int8Array(70), col: new Int8Array(70), colOut: new Int8Array(70) };
function lineSolve(pp: Prep, grid: Int8Array, budget: number,
    dirtyRows: Uint8Array | null = null, dirtyCols: Uint8Array | null = null): { status: Status; work: number } {
  const { p } = pp;
  const { width: W, height: H } = p;
  const rowDirty = dirtyRows ?? new Uint8Array(H).fill(1);
  const colDirty = dirtyCols ?? new Uint8Array(W).fill(1);
  const { row: rowBuf, rowOut, col: colBuf, colOut } = lsBuf;
  let work = 0;
  for (let more = true; more;) {
    more = false;
    for (let y = 0; y < H; y++) {
      if (!rowDirty[y]) continue;
      rowDirty[y] = 0;
      let unknown = 0;
      for (let x = 0; x < W; x++) { rowBuf[x] = grid[y * W + x]!; if (rowBuf[x] === UNKNOWN) unknown++; }
      if (unknown === 0) continue;
      if (++work > budget) return { status: 'stuck', work };
      if (!solveLineDFA(rowBuf, pp.rowDFA[y]!, rowOut, null)) return { status: 'contradiction', work };
      for (let x = 0; x < W; x++) {
        if (rowOut[x] !== rowBuf[x]) { grid[y * W + x] = rowOut[x]!; colDirty[x] = 1; more = true; }
      }
    }
    for (let x = 0; x < W; x++) {
      if (!colDirty[x]) continue;
      colDirty[x] = 0;
      let unknown = 0;
      for (let y = 0; y < H; y++) { colBuf[y] = grid[y * W + x]!; if (colBuf[y] === UNKNOWN) unknown++; }
      if (unknown === 0) continue;
      if (++work > budget) return { status: 'stuck', work };
      if (!solveLineDFA(colBuf, pp.colDFA[x]!, colOut, null)) return { status: 'contradiction', work };
      for (let y = 0; y < H; y++) {
        if (colOut[y] !== colBuf[y]) { grid[y * W + x] = colOut[y]!; rowDirty[y] = 1; more = true; }
      }
    }
  }
  for (let i = 0; i < grid.length; i++) if (grid[i] === UNKNOWN) return { status: 'stuck', work };
  return { status: verify(p, grid) ? 'solved' : 'contradiction', work };
}

// One trial: set cell to value on a copy, line-solve only its row and column
// (propagation spreads from there).
function trial(pp: Prep, grid: Int8Array, cell: number, value: number, budget: number) {
  const p = pp.p;
  const g = grid.slice();
  g[cell] = value;
  const dr = new Uint8Array(p.height);
  const dc = new Uint8Array(p.width);
  dr[(cell / p.width) | 0] = 1;
  dc[cell % p.width] = 1;
  const r = lineSolve(pp, g, budget, dr, dc);
  return { grid: g, status: r.status, work: r.work };
}

// Probing in place: line-solve, then try every unknown cell both ways.
// A value that contradicts is ruled out; cells both trials agree on are set.
// Repeats until a full pass moves nothing.
// A single probe call is capped so one root probe cannot eat a puzzle's
// whole budget; the search branches and probes again deeper instead.
const PROBE_CAP = 120000;
function probe(pp: Prep, grid: Int8Array, budget: number): { status: Status; work: number } {
  budget = Math.min(budget, PROBE_CAP);
  let work = 0;
  let r = lineSolve(pp, grid, budget);
  work += r.work;
  if (r.status !== 'stuck' || work > budget) return { status: r.status, work };
  for (let moved = true; moved;) {
    moved = false;
    for (let cell = 0; cell < grid.length; cell++) {
      if (grid[cell] !== UNKNOWN) continue;
      const a = trial(pp, grid, cell, FILLED, budget - work);
      work += a.work;
      if (work > budget) return { status: 'stuck', work };
      if (a.status === 'solved') { grid.set(a.grid); return { status: 'solved', work }; }
      const b = trial(pp, grid, cell, EMPTY, budget - work);
      work += b.work;
      if (work > budget) return { status: 'stuck', work };
      if (b.status === 'solved' && a.status === 'contradiction') { grid.set(b.grid); return { status: 'solved', work }; }
      if (a.status === 'contradiction' && b.status === 'contradiction') return { status: 'contradiction', work };
      let changed = false;
      if (a.status === 'contradiction') { grid.set(b.grid); changed = true; }
      else if (b.status === 'contradiction') { grid.set(a.grid); changed = true; }
      else {
        for (let i = 0; i < grid.length; i++) {
          if (grid[i] === UNKNOWN && a.grid[i] !== UNKNOWN && a.grid[i] === b.grid[i]) {
            grid[i] = a.grid[i]!; changed = true;
          }
        }
        if (changed) {
          r = lineSolve(pp, grid, budget - work);
          work += r.work;
          if (work > budget) return { status: 'stuck', work };
          if (r.status !== 'stuck') return { status: r.status, work };
        }
      }
      if (changed) moved = true;
    }
  }
  return { status: 'stuck', work };
}

// First unknown cell of the row or column with the fewest unknown cells.
function branchCell(p: Puzzle, grid: Int8Array): number {
  const { width: W, height: H } = p;
  let best = -1;
  let bestCount = Infinity;
  for (let y = 0; y < H; y++) {
    let n = 0; let first = -1;
    for (let x = 0; x < W; x++) if (grid[y * W + x] === UNKNOWN) { n++; if (first < 0) first = y * W + x; }
    if (n > 0 && n < bestCount) { bestCount = n; best = first; }
  }
  for (let x = 0; x < W; x++) {
    let n = 0; let first = -1;
    for (let y = 0; y < H; y++) if (grid[y * W + x] === UNKNOWN) { n++; if (first < 0) first = y * W + x; }
    if (n > 0 && n < bestCount) { bestCount = n; best = first; }
  }
  return best;
}

// ---- Line placement counting / enumeration (for branching) ----
// Count table for placements of `clue` in `line` consistent with known
// cells, capped at cap+1. cnt[j*(L+1)+i] = ways to place blocks j..k-1 in
// [i, L). Built bottom-up with plain loops (no recursion).
function placementCounts(line: Int8Array, clue: number[], cap: number): Int32Array {
  const L = line.length;
  const k = clue.length;
  const filledBefore = new Int32Array(L + 1);
  const emptyBefore = new Int32Array(L + 1);
  for (let i = 0; i < L; i++) {
    filledBefore[i + 1] = filledBefore[i] + (line[i] === FILLED ? 1 : 0);
    emptyBefore[i + 1] = emptyBefore[i] + (line[i] === EMPTY ? 1 : 0);
  }
  const noFilled = (a: number, b: number) => filledBefore[b] - filledBefore[a] === 0;
  const noEmpty = (a: number, b: number) => emptyBefore[b] - emptyBefore[a] === 0;
  const W = L + 1;
  const cnt = new Int32Array((k + 1) * W);
  for (let i = 0; i <= L; i++) cnt[k * W + i] = noFilled(i, L) ? 1 : 0;
  for (let j = k - 1; j >= 0; j--) {
    const len = clue[j]!;
    for (let i = L - 1; i >= 0; i--) {
      let total = 0;
      if (line[i] !== FILLED) total += cnt[j * W + i + 1]!;
      const e = i + len;
      if (e <= L && noEmpty(i, e) && (e === L || line[e] !== FILLED)) {
        total += cnt[(j + 1) * W + Math.min(e + 1, L)]!;
      }
      cnt[j * W + i] = total > cap ? cap + 1 : total;
    }
  }
  return cnt;
}

// Enumerate placements guided by the count table: only branches that can
// lead to a placement are followed, so work is O(placements * L + states).
function enumPlacements(line: Int8Array, clue: number[], cnt: Int32Array, cap: number): Int8Array[] {
  const L = line.length;
  const k = clue.length;
  const W = L + 1;
  const emptyBefore = new Int32Array(L + 1);
  for (let i = 0; i < L; i++) emptyBefore[i + 1] = emptyBefore[i] + (line[i] === EMPTY ? 1 : 0);
  const noEmpty = (a: number, b: number) => emptyBefore[b] - emptyBefore[a] === 0;
  const out: Int8Array[] = [];
  const cur = new Int8Array(L).fill(EMPTY);
  const rec = (j: number, i: number): void => {
    if (out.length > cap || cnt[j * W + i] === 0) return;
    if (j === k) { out.push(cur.slice()); return; }
    if (i >= L) return;
    if (line[i] !== FILLED && cnt[j * W + i + 1]! > 0) rec(j, i + 1);
    const len = clue[j]!;
    const e = i + len;
    if (e <= L && noEmpty(i, e) && (e === L || line[e] !== FILLED) && cnt[(j + 1) * W + Math.min(e + 1, L)]! > 0) {
      for (let c = i; c < e; c++) cur[c] = FILLED;
      rec(j + 1, Math.min(e + 1, L));
      for (let c = i; c < e; c++) cur[c] = EMPTY;
    }
  };
  rec(0, 0);
  return out;
}

// Depth-first search: settle each node (probe at the root for small/medium
// puzzles, line-solving elsewhere), then branch on the whole line with the
// fewest consistent placements when that count is small, else on the
// (line, block) with the fewest possible start positions, else on one cell.
// Child dirty sets cover exactly the lines the branch changed, so a node
// only re-solves lines its parent's fixed point did not already settle.
// Block starts are cached per line (exact cell comparison) because a node
// differs from its parent in one line plus its crossings.
function search(pp: Prep, budget: number): { grid: Int8Array; solved: boolean; work: number } {
  const { p } = pp;
  const { width: W, height: H } = p;
  const bigTier = W * H > 2200;
  let work = 0;
  let out = false;
  let nodes = 0;
  const start = new Int8Array(W * H);
  // Per-line cache of block starts, keyed by the line's exact cells.
  const rowCacheCells = new Int8Array(H * W);
  const colCacheCells = new Int8Array(W * H);
  const rowCacheStarts: (number[][] | null)[] = new Array(H).fill(null);
  const colCacheStarts: (number[][] | null)[] = new Array(W).fill(null);
  const rowCacheValid = new Uint8Array(H);
  const colCacheValid = new Uint8Array(W);
  const lineOut = new Int8Array(70);
  const getStarts = (isRow: boolean, idx: number, line: Int8Array): number[][] | null => {
    const cells = isRow ? rowCacheCells : colCacheCells;
    const valid = isRow ? rowCacheValid : colCacheValid;
    const cache = isRow ? rowCacheStarts : colCacheStarts;
    const off = idx * line.length;
    if (valid[idx]) {
      let same = true;
      for (let i = 0; i < line.length; i++) if (cells[off + i] !== line[i]) { same = false; break; }
      if (same) return cache[idx]!;
    }
    const starts: number[][] = [];
    work += 1;
    if (work > budget) { out = true; return null; }
    const ok = solveLineDFA(line, isRow ? pp.rowDFA[idx]! : pp.colDFA[idx]!, lineOut, starts);
    if (!ok) return null;
    cells.set(line, off);
    cache[idx] = starts;
    valid[idx] = 1;
    return starts;
  };
  const allDirtyRows = (): Uint8Array => new Uint8Array(H).fill(1);
  const allDirtyCols = (): Uint8Array => new Uint8Array(W).fill(1);
  const visit = (grid: Int8Array, depth: number, dirtyRows: Uint8Array, dirtyCols: Uint8Array): Int8Array | null => {
    if (out) return null;
    nodes++;
    let status: Status;
    if (depth === 0) {
      if (bigTier) {
        const r = lineSolve(pp, grid, budget - work, dirtyRows, dirtyCols);
        work += r.work; status = r.status;
      } else {
        const pr = probe(pp, grid, budget - work);
        work += pr.work; status = pr.status;
      }
    } else {
      const r = lineSolve(pp, grid, budget - work, dirtyRows, dirtyCols);
      work += r.work; status = r.status;
    }
    if (work > budget) { out = true; return null; }
    if (status === 'contradiction') return null;
    if (status === 'solved') return grid;
    const rowBuf = new Int8Array(W);
    const colBuf = new Int8Array(H);
    // Whole-line branching when some line has few placements. The count
    // scan costs a DP pass a line, so the big tier skips it and goes
    // straight to block branching.
    let bestCount = Infinity;
    let bestIsRow = true;
    let bestIdx = -1;
    let bestCnt: Int32Array | null = null;
    if (!bigTier) {
      for (let y = 0; y < H && bestCount > 2; y++) {
        let unknown = 0;
        for (let x = 0; x < W; x++) { rowBuf[x] = grid[y * W + x]!; if (rowBuf[x] === UNKNOWN) unknown++; }
        if (unknown === 0) continue;
        work += 1;
        if (work > budget) { out = true; return null; }
        const cnt = placementCounts(rowBuf, p.rows[y]!, 64);
        const c = cnt[0]!;
        if (c === 0) return null;
        if (c < bestCount) { bestCount = c; bestIsRow = true; bestIdx = y; bestCnt = cnt; }
      }
      for (let x = 0; x < W && bestCount > 2; x++) {
        let unknown = 0;
        for (let y = 0; y < H; y++) { colBuf[y] = grid[y * W + x]!; if (colBuf[y] === UNKNOWN) unknown++; }
        if (unknown === 0) continue;
        work += 1;
        if (work > budget) { out = true; return null; }
        const cnt = placementCounts(colBuf, p.cols[x]!, 64);
        const c = cnt[0]!;
        if (c === 0) return null;
        if (c < bestCount) { bestCount = c; bestIsRow = false; bestIdx = x; bestCnt = cnt; }
      }
    }
    if (bestIdx >= 0 && bestCnt !== null && bestCount <= 48) {
      let placements: Int8Array[];
      if (bestIsRow) {
        for (let x = 0; x < W; x++) rowBuf[x] = grid[bestIdx * W + x]!;
        placements = enumPlacements(rowBuf, p.rows[bestIdx]!, bestCnt, 64);
      } else {
        for (let y = 0; y < H; y++) colBuf[y] = grid[y * W + bestIdx]!;
        placements = enumPlacements(colBuf, p.cols[bestIdx]!, bestCnt, 64);
      }
      for (const pl of placements) {
        const g = grid.slice();
        const dr = new Uint8Array(H);
        const dc = new Uint8Array(W);
        if (bestIsRow) {
          dr[bestIdx] = 1;
          for (let x = 0; x < W; x++) {
            g[bestIdx * W + x] = pl[x]!;
            if (pl[x] !== grid[bestIdx * W + x]) dc[x] = 1;
          }
        } else {
          dc[bestIdx] = 1;
          for (let y = 0; y < H; y++) {
            g[y * W + bestIdx] = pl[y]!;
            if (pl[y] !== grid[y * W + bestIdx]) dr[y] = 1;
          }
        }
        const found = visit(g, depth + 1, dr, dc);
        if (found) return found;
        if (out) return null;
      }
      return null;
    }
    // Block branching: the (line, block) with the fewest possible starts.
    // A start that fixes no cell is not a real branch: the child grid is
    // identical to this one, so the search would loop on the same block
    // forever. Only a block whose every start fixes a cell may be branched
    // on; otherwise fall through to cell branching (which stays complete).
    let bsBest = Infinity;
    let bsIsRow = true; let bsIdx = -1; let bsBlock = -1; let bsStarts: number[] = [];
    for (let y = 0; y < H; y++) {
      let unknown = 0;
      for (let x = 0; x < W; x++) { rowBuf[x] = grid[y * W + x]!; if (rowBuf[x] === UNKNOWN) unknown++; }
      if (unknown === 0) continue;
      const st = getStarts(true, y, rowBuf);
      if (out) return null;
      if (st === null) return null;
      for (let j = 0; j < st.length; j++) {
        const n = st[j]!.length;
        if (n === 0) return null;
        if (n >= 2 && n < bsBest) { bsBest = n; bsIsRow = true; bsIdx = y; bsBlock = j; bsStarts = st[j]!; }
      }
    }
    for (let x = 0; x < W; x++) {
      let unknown = 0;
      for (let y = 0; y < H; y++) { colBuf[y] = grid[y * W + x]!; if (colBuf[y] === UNKNOWN) unknown++; }
      if (unknown === 0) continue;
      const st = getStarts(false, x, colBuf);
      if (out) return null;
      if (st === null) return null;
      for (let j = 0; j < st.length; j++) {
        const n = st[j]!.length;
        if (n === 0) return null;
        if (n >= 2 && n < bsBest) { bsBest = n; bsIsRow = false; bsIdx = x; bsBlock = j; bsStarts = st[j]!; }
      }
    }
    if (bsIdx >= 0) {
      const len = (bsIsRow ? p.rows[bsIdx]! : p.cols[bsIdx]!)[bsBlock]!;
      const fixes = (st0: number): number => {
        let n = 0;
        if (bsIsRow) {
          if (st0 > 0 && grid[bsIdx * W + st0 - 1] === UNKNOWN) n++;
          for (let c = st0; c < st0 + len; c++) if (grid[bsIdx * W + c] === UNKNOWN) n++;
          if (st0 + len < W && grid[bsIdx * W + st0 + len] === UNKNOWN) n++;
        } else {
          if (st0 > 0 && grid[(st0 - 1) * W + bsIdx] === UNKNOWN) n++;
          for (let c = st0; c < st0 + len; c++) if (grid[c * W + bsIdx] === UNKNOWN) n++;
          if (st0 + len < H && grid[(st0 + len) * W + bsIdx] === UNKNOWN) n++;
        }
        return n;
      };
      if (bsStarts.every((st0) => fixes(st0) > 0)) {
        for (const st0 of bsStarts) {
          const g = grid.slice();
          const dr = new Uint8Array(H);
          const dc = new Uint8Array(W);
          if (bsIsRow) {
            dr[bsIdx] = 1;
            if (st0 > 0) { g[bsIdx * W + st0 - 1] = EMPTY; dc[st0 - 1] = 1; }
            for (let c = st0; c < st0 + len; c++) { if (g[bsIdx * W + c] === UNKNOWN) dc[c] = 1; g[bsIdx * W + c] = FILLED; }
            if (st0 + len < W) { g[bsIdx * W + st0 + len] = EMPTY; dc[st0 + len] = 1; }
          } else {
            dc[bsIdx] = 1;
            if (st0 > 0) { g[(st0 - 1) * W + bsIdx] = EMPTY; dr[st0 - 1] = 1; }
            for (let c = st0; c < st0 + len; c++) { if (g[c * W + bsIdx] === UNKNOWN) dr[c] = 1; g[c * W + bsIdx] = FILLED; }
            if (st0 + len < H) { g[(st0 + len) * W + bsIdx] = EMPTY; dr[st0 + len] = 1; }
          }
          const found = visit(g, depth + 1, dr, dc);
          if (found) return found;
          if (out) return null;
        }
        return null;
      }
    }
    const cell = branchCell(p, grid);
    if (cell < 0) return null;
    for (const v of [FILLED, EMPTY]) {
      const g = grid.slice();
      g[cell] = v;
      const dr = new Uint8Array(H);
      const dc = new Uint8Array(W);
      dr[(cell / W) | 0] = 1;
      dc[cell % W] = 1;
      const found = visit(g, depth + 1, dr, dc);
      if (found) return found;
      if (out) return null;
    }
    return null;
  };
  const found = visit(start, 0, allDirtyRows(), allDirtyCols());
  if (process.env.NONO_DEBUG) console.error('nodes', nodes);
  return { grid: found ?? start, solved: found !== null, work };
}


// ---- Big-tier Gibbs sampler (rows always valid) ----
// Energy E = sum over columns of D_x, D_x = exact min-flip distance of
// column x to its clue (0 iff the column is satisfied). A sweep rebuilds
// the backward min-flip tables per column once, then resamples every row
// in order (alternating direction) from its exact Boltzmann conditional:
// for cell (y,x), g_x(v) is D_x with that cell set to v, other cells as
// they currently are; the row placement is sampled from the Boltzmann
// distribution over its valid placements with energy sum_x g_x(bit_x).
// The forward tables are advanced incrementally (O(states) per column
// per row), so the conditional is exact (Gauss-Seidel), not a stale
// Jacobi update. Beta rises geometrically 0.05 -> 4 over the sweeps,
// then a short argmin polish runs from the best grid seen. Work is
// counted in sweeps, the RNG is seeded from the puzzle's clues, and no
// clock is read for any decision, so two runs agree byte for byte.
// If it does not reach E = 0, the best grid seen is still returned: a
// valid-format answer (rows valid, columns close) worth 0 unless solved.
const GIBBS_SWEEPS = 300;
const GIBBS_POLISH = 12;

function gibbsSeed(p: Puzzle): number {
  let h = 2166136261 >>> 0;
  const mix = (v: number) => { h ^= (v + 1) & 0xffffffff; h = Math.imul(h, 16777619); };
  mix(p.width); mix(p.height);
  for (const cl of p.rows) for (const v of cl) mix(v);
  for (const cl of p.cols) for (const v of cl) mix(v);
  return h >>> 0;
}

type GibbsCtx = {
  p: Puzzle; W: number; H: number;
  colS: Int32Array; colDot: Int16Array[]; colHash: Int16Array[]; colAcc: number[][];
  bwdT: Float64Array; fwdT: Float64Array;
  fwdCur: Float64Array; bwdCur: Float64Array; fwdNxt: Float64Array; bwdNxt: Float64Array;
  costF: Float64Array; costE: Float64Array; prefF: Float64Array; prefE: Float64Array;
  dpF: Float64Array; dpChoice: Int8Array; logF: Float64Array;
  rowCnt: Float64Array[];
  rng: number;
};

function gibbsRnd(ctx: GibbsCtx): number {
  ctx.rng = (ctx.rng + 0x6d2b79f5) >>> 0;
  let t = ctx.rng;
  t = Math.imul(t ^ (t >>> 15), t | 1);
  t ^= t + Math.imul(t ^ (t >>> 7), t | 61);
  return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
}
function gibbsRndInt(ctx: GibbsCtx, n: number): number { return (gibbsRnd(ctx) * n) | 0; }

function gibbsInit(pp: Prep, seed: number): GibbsCtx {
  const p = pp.p;
  const W = p.width; const H = p.height;
  const SMAX = 64;
  const colS = new Int32Array(W);
  const colDot: Int16Array[] = [];
  const colHash: Int16Array[] = [];
  const colAcc: number[][] = [];
  for (let x = 0; x < W; x++) {
    const t = p.cols[x]!;
    const k = t.length;
    const pref = new Int32Array(k + 1);
    for (let j = 0; j < k; j++) pref[j + 1] = pref[j]! + t[j]!;
    const S = k + pref[k]! + 1;
    colS[x] = S;
    const gBit = new Int32Array(k + 1);
    for (let j = 0; j <= k; j++) gBit[j] = j + pref[j]!;
    const dotTo = new Int16Array(S).fill(-1);
    const hashTo = new Int16Array(S).fill(-1);
    for (let j = 0; j <= k; j++) dotTo[gBit[j]!] = gBit[j]!;
    for (let j = 0; j < k; j++) dotTo[gBit[j]! + t[j]!] = gBit[j + 1]!;
    for (let j = 0; j < k; j++) hashTo[gBit[j]!] = gBit[j]! + 1;
    for (let j = 0; j < k; j++) for (let o = 0; o < t[j]! - 1; o++) hashTo[gBit[j]! + 1 + o] = gBit[j]! + 2 + o;
    const acc = [gBit[k]!];
    if (k > 0) acc.push(gBit[k - 1]! + t[k - 1]!);
    colDot.push(dotTo); colHash.push(hashTo); colAcc.push(acc);
  }
  const rowCnt = pp.p.rows.map((cl) => {
    const L = W; const k = cl.length; const stride = L + 1;
    const cnt = new Float64Array((k + 1) * stride);
    for (let i = 0; i <= L; i++) cnt[k * stride + i] = 1;
    for (let j = k - 1; j >= 0; j--) {
      const len = cl[j]!;
      for (let i = L - 1; i >= 0; i--) {
        let total = cnt[j * stride + i + 1]!;
        const e = i + len;
        if (e <= L) total += cnt[(j + 1) * stride + Math.min(e + 1, L)]!;
        cnt[j * stride + i] = total;
      }
    }
    return cnt;
  });
  return {
    p, W, H, colS, colDot, colHash, colAcc,
    bwdT: new Float64Array(W * (H + 1) * SMAX),
    fwdT: new Float64Array(W * (H + 1) * SMAX),
    fwdCur: new Float64Array(W * SMAX), bwdCur: new Float64Array(W * SMAX),
    fwdNxt: new Float64Array(W * SMAX), bwdNxt: new Float64Array(W * SMAX),
    costF: new Float64Array(W), costE: new Float64Array(W),
    prefF: new Float64Array(W + 1), prefE: new Float64Array(W + 1),
    dpF: new Float64Array(40 * 80), dpChoice: new Int8Array(40 * 80), logF: new Float64Array(40 * 80),
    rowCnt, rng: seed >>> 0,
  };
}

const GIBBS_INF = 1e9;

function gibbsBuildBwd(ctx: GibbsCtx, grid: Int8Array): void {
  const { W, H, colS, colDot, colHash, colAcc, bwdT } = ctx;
  const SMAX = 64;
  for (let x = 0; x < W; x++) {
    const S = colS[x]!;
    const dotTo = colDot[x]!; const hashTo = colHash[x]!;
    const base = x * (H + 1) * SMAX;
    const blast = base + H * SMAX;
    for (let s = 0; s < S; s++) bwdT[blast + s] = GIBBS_INF;
    for (const s of colAcc[x]!) bwdT[blast + s] = 0;
    for (let y = H - 1; y >= 0; y--) {
      const v = grid[y * W + x]!;
      const cur = base + y * SMAX;
      const nxt = base + (y + 1) * SMAX;
      for (let s = 0; s < S; s++) {
        let best = GIBBS_INF;
        const nd = dotTo[s]!;
        if (nd >= 0) { const c = bwdT[nxt + nd]!; if (c < GIBBS_INF) best = Math.min(best, c + (v === 1 ? 1 : 0)); }
        const nh = hashTo[s]!;
        if (nh >= 0) { const c = bwdT[nxt + nh]!; if (c < GIBBS_INF) best = Math.min(best, c + (v === 0 ? 1 : 0)); }
        bwdT[cur + s] = best;
      }
    }
  }
}
function gibbsBuildFwd(ctx: GibbsCtx, grid: Int8Array): void {
  const { W, H, colS, colDot, colHash, fwdT } = ctx;
  const SMAX = 64;
  for (let x = 0; x < W; x++) {
    const S = colS[x]!;
    const dotTo = colDot[x]!; const hashTo = colHash[x]!;
    const base = x * (H + 1) * SMAX;
    for (let s = 0; s < S; s++) fwdT[base + s] = s === 0 ? 0 : GIBBS_INF;
    for (let y = 0; y < H; y++) {
      const v = grid[y * W + x]!;
      const cur = base + y * SMAX;
      const nxt = base + (y + 1) * SMAX;
      for (let s = 0; s < S; s++) fwdT[nxt + s] = GIBBS_INF;
      for (let s = 0; s < S; s++) {
        const c = fwdT[cur + s]!; if (c >= GIBBS_INF) continue;
        const nd = dotTo[s]!;
        if (nd >= 0) { const nc = c + (v === 1 ? 1 : 0); if (nc < fwdT[nxt + nd]!) fwdT[nxt + nd] = nc; }
        const nh = hashTo[s]!;
        if (nh >= 0) { const nc = c + (v === 0 ? 1 : 0); if (nc < fwdT[nxt + nh]!) fwdT[nxt + nh] = nc; }
      }
    }
  }
}

function gibbsExactFromFwd(ctx: GibbsCtx): number {
  const { W, colS, colAcc, fwdCur } = ctx;
  const SMAX = 64;
  let tot = 0;
  for (let x = 0; x < W; x++) {
    const fb = x * SMAX;
    let d = GIBBS_INF;
    for (const s of colAcc[x]!) d = Math.min(d, fwdCur[fb + s]!);
    tot += d;
  }
  return tot;
}

function gibbsGVals(ctx: GibbsCtx, x: number, y: number, increasing: boolean): [number, number] {
  const SMAX = 64;
  const { H, colS, colDot, colHash, bwdT, fwdT, fwdCur, bwdCur } = ctx;
  const S = colS[x]!;
  const dotTo = colDot[x]!; const hashTo = colHash[x]!;
  let g0 = GIBBS_INF; let g1 = GIBBS_INF;
  if (increasing) {
    const fb = x * SMAX;
    const bb = x * (H + 1) * SMAX + (y + 1) * SMAX;
    for (let s = 0; s < S; s++) {
      const c = fwdCur[fb + s]!; if (c >= GIBBS_INF) continue;
      const nd = dotTo[s]!;
      if (nd >= 0) { const bc = bwdT[bb + nd]!; if (bc < GIBBS_INF) { g0 = Math.min(g0, c + bc); g1 = Math.min(g1, c + 1 + bc); } }
      const nh = hashTo[s]!;
      if (nh >= 0) { const bc = bwdT[bb + nh]!; if (bc < GIBBS_INF) { g0 = Math.min(g0, c + 1 + bc); g1 = Math.min(g1, c + bc); } }
    }
  } else {
    const bb = x * SMAX;
    const fb = x * (H + 1) * SMAX + y * SMAX;
    for (let s = 0; s < S; s++) {
      const c = fwdT[fb + s]!; if (c >= GIBBS_INF) continue;
      const nd = dotTo[s]!;
      if (nd >= 0) { const bc = bwdCur[bb + nd]!; if (bc < GIBBS_INF) { g0 = Math.min(g0, c + bc); g1 = Math.min(g1, c + 1 + bc); } }
      const nh = hashTo[s]!;
      if (nh >= 0) { const bc = bwdCur[bb + nh]!; if (bc < GIBBS_INF) { g0 = Math.min(g0, c + 1 + bc); g1 = Math.min(g1, c + bc); } }
    }
  }
  return [g0, g1];
}

function gibbsStepFwd(ctx: GibbsCtx, grid: Int8Array, x: number, y: number): void {
  const SMAX = 64;
  const { W, colS, colDot, colHash, fwdCur, fwdNxt } = ctx;
  const S = colS[x]!;
  const dotTo = colDot[x]!; const hashTo = colHash[x]!;
  const v = grid[y * W + x]!;
  const fb = x * SMAX;
  for (let s = 0; s < S; s++) fwdNxt[fb + s] = GIBBS_INF;
  for (let s = 0; s < S; s++) {
    const c = fwdCur[fb + s]!; if (c >= GIBBS_INF) continue;
    const nd = dotTo[s]!;
    if (nd >= 0) { const nc = c + (v === 1 ? 1 : 0); if (nc < fwdNxt[fb + nd]!) fwdNxt[fb + nd] = nc; }
    const nh = hashTo[s]!;
    if (nh >= 0) { const nc = c + (v === 0 ? 1 : 0); if (nc < fwdNxt[fb + nh]!) fwdNxt[fb + nh] = nc; }
  }
  fwdCur.set(fwdNxt.subarray(fb, fb + S), fb);
}
function gibbsStepBwd(ctx: GibbsCtx, grid: Int8Array, x: number, y: number): void {
  const SMAX = 64;
  const { W, colS, colDot, colHash, bwdCur, bwdNxt } = ctx;
  const S = colS[x]!;
  const dotTo = colDot[x]!; const hashTo = colHash[x]!;
  const v = grid[y * W + x]!;
  const bb = x * SMAX;
  for (let s = 0; s < S; s++) {
    let best = GIBBS_INF;
    const nd = dotTo[s]!;
    if (nd >= 0) { const c = bwdCur[bb + nd]!; if (c < GIBBS_INF) best = Math.min(best, c + (v === 1 ? 1 : 0)); }
    const nh = hashTo[s]!;
    if (nh >= 0) { const c = bwdCur[bb + nh]!; if (c < GIBBS_INF) best = Math.min(best, c + (v === 0 ? 1 : 0)); }
    bwdNxt[bb + s] = best;
  }
  bwdCur.set(bwdNxt.subarray(bb, bb + S), bb);
}

// Row placement: argmin over valid placements of sum_x cost(bit_x),
// or a Boltzmann sample of the same energy (log-space DP).
function gibbsRowPlacement(ctx: GibbsCtx, y: number, sample: boolean): Int16Array {
  const { W, p, costF, costE, prefF, prefE, dpF, dpChoice, logF } = ctx;
  const cl = p.rows[y]!;
  const k = cl.length;
  for (let x = 0; x < W; x++) { prefF[x + 1] = prefF[x]! + costF[x]!; prefE[x + 1] = prefE[x]! + costE[x]!; }
  const stride = W + 1;
  const starts = new Int16Array(k);
  if (!sample) {
    for (let i = 0; i <= W; i++) dpF[i] = prefE[i]!;
    for (let j = 1; j <= k; j++) {
      const len = cl[j - 1]!;
      for (let i = 1; i <= W; i++) {
        let best = dpF[j * stride + i - 1]! + (prefE[i]! - prefE[i - 1]!);
        let ch = 0;
        const s0 = i - len;
        if (s0 >= 0) {
          let base: number;
          if (j === 1) base = prefE[s0]!;
          else base = s0 >= 1 ? dpF[(j - 1) * stride + s0 - 1]! + (prefE[s0]! - prefE[s0 - 1]!) : Infinity;
          if (base < Infinity) {
            const cand = base + (prefF[i]! - prefF[s0]!);
            if (cand < best) { best = cand; ch = 1; }
          }
        }
        dpF[j * stride + i] = best; dpChoice[j * stride + i] = ch;
      }
    }
    let i = W;
    for (let j = k; j >= 1; j--) {
      while (i > 0 && dpChoice[j * stride + i] === 0) i--;
      const len = cl[j - 1]!;
      starts[j - 1] = i - len;
      i = i - len - 1; if (i < 0) i = 0;
    }
    return starts;
  }
  const NEG = -1e18;
  for (let i = 0; i <= W; i++) logF[i] = -prefE[i]!;
  for (let j = 1; j <= k; j++) {
    const len = cl[j - 1]!;
    for (let i = 0; i <= W; i++) logF[j * stride + i] = NEG;
    for (let i = 1; i <= W; i++) {
      const a = logF[j * stride + i - 1]! - (prefE[i]! - prefE[i - 1]!);
      let best = a;
      const s0 = i - len;
      if (s0 >= 0) {
        let base: number;
        if (j === 1) base = -prefE[s0]!;
        else base = s0 >= 1 ? logF[(j - 1) * stride + s0 - 1]! - (prefE[s0]! - prefE[s0 - 1]!) : NEG;
        if (base > NEG / 2) {
          const cand = base - (prefF[i]! - prefF[s0]!);
          const mx = Math.max(best, cand);
          best = mx + Math.log(Math.exp(best - mx) + Math.exp(cand - mx));
        }
      }
      logF[j * stride + i] = best;
    }
  }
  let i = W;
  for (let j = k; j >= 1; j--) {
    for (;;) {
      const len = cl[j - 1]!;
      const skipW = i > 0 ? logF[j * stride + i - 1]! - (prefE[i]! - prefE[i - 1]!) : NEG;
      let placeW = NEG;
      const s0 = i - len;
      if (s0 >= 0) {
        let base: number;
        if (j === 1) base = -prefE[s0]!;
        else base = s0 >= 1 ? logF[(j - 1) * stride + s0 - 1]! - (prefE[s0]! - prefE[s0 - 1]!) : NEG;
        if (base > NEG / 2) placeW = base - (prefF[i]! - prefF[s0]!);
      }
      const tot = logF[j * stride + i]!;
      const pPlace = placeW > NEG / 2 ? Math.exp(placeW - tot) : 0;
      if (gibbsRnd(ctx) < pPlace || skipW <= NEG / 2) { starts[j - 1] = s0; i = s0 - 1; if (i < 0) i = 0; break; }
      else i--;
    }
  }
  return starts;
}

function gibbsSamplePlacement(ctx: GibbsCtx, cl: number[], cnt: Float64Array): Int16Array {
  const W = ctx.W;
  const k = cl.length; const stride = W + 1;
  const starts = new Int16Array(k);
  let i = 0;
  for (let j = 0; j < k; j++) {
    const len = cl[j]!;
    for (;;) {
      const skipW = cnt[j * stride + i + 1]!;
      const e = i + len;
      const placeW = e <= W ? cnt[(j + 1) * stride + Math.min(e + 1, W)]! : 0;
      if (gibbsRnd(ctx) * (skipW + placeW) < skipW) { i++; continue; }
      starts[j] = i; i = Math.min(e + 1, W); break;
    }
  }
  return starts;
}

function gibbsApplyRow(grid: Int8Array, rowStarts: Int16Array[], p: Puzzle, y: number, starts: Int16Array): void {
  const W = p.width;
  const old = rowStarts[y]!;
  const cl = p.rows[y]!;
  for (let j = 0; j < old.length; j++) for (let c = old[j]!; c < old[j]! + cl[j]!; c++) grid[y * W + c] = 0;
  for (let j = 0; j < starts.length; j++) for (let c = starts[j]!; c < starts[j]! + cl[j]!; c++) grid[y * W + c] = 1;
  rowStarts[y] = starts;
}

function gibbsSolve(pp: Prep): { grid: Int8Array; solved: boolean; best: number } {
  const p = pp.p;
  const W = p.width; const H = p.height;
  const ctx = gibbsInit(pp, gibbsSeed(p));
  const grid = new Uint8Array(W * H);
  const rowStarts: Int16Array[] = [];
  for (let y = 0; y < H; y++) {
    const st = gibbsSamplePlacement(ctx, p.rows[y]!, ctx.rowCnt[y]!);
    rowStarts.push(st);
    for (let j = 0; j < st.length; j++) for (let c = st[j]!; c < st[j]! + p.rows[y]![j]!; c++) grid[y * W + c] = 1;
  }
  let best = Infinity;
  let bestGrid = grid.slice();
  let solved = false;
  const SMAX = 64;
  for (let sweep = 0; sweep < GIBBS_SWEEPS && !solved; sweep++) {
    const increasing = sweep % 2 === 0;
    const frac = sweep / Math.max(1, GIBBS_SWEEPS - 1);
    const beta = 0.05 * Math.pow(4.0 / 0.05, frac);
    let exact: number;
    if (increasing) {
      gibbsBuildBwd(ctx, grid);
      for (let x = 0; x < W; x++) { const fb = x * SMAX; for (let s = 0; s < SMAX; s++) ctx.fwdCur[fb + s] = s === 0 ? 0 : GIBBS_INF; }
      for (let y = 0; y < H; y++) {
        for (let x = 0; x < W; x++) { const [g0, g1] = gibbsGVals(ctx, x, y, true); ctx.costE[x] = beta * g0; ctx.costF[x] = beta * g1; }
        gibbsApplyRow(grid, rowStarts, p, y, gibbsRowPlacement(ctx, y, true));
        for (let x = 0; x < W; x++) gibbsStepFwd(ctx, grid, x, y);
      }
      exact = gibbsExactFromFwd(ctx);
    } else {
      gibbsBuildFwd(ctx, grid);
      for (let x = 0; x < W; x++) {
        const bb = x * SMAX;
        for (let s = 0; s < SMAX; s++) ctx.bwdCur[bb + s] = GIBBS_INF;
        for (const s of ctx.colAcc[x]!) ctx.bwdCur[bb + s] = 0;
      }
      for (let y = H - 1; y >= 0; y--) {
        for (let x = 0; x < W; x++) { const [g0, g1] = gibbsGVals(ctx, x, y, false); ctx.costE[x] = beta * g0; ctx.costF[x] = beta * g1; }
        gibbsApplyRow(grid, rowStarts, p, y, gibbsRowPlacement(ctx, y, true));
        for (let x = 0; x < W; x++) gibbsStepBwd(ctx, grid, x, y);
      }
      exact = 0;
      for (let x = 0; x < W; x++) exact += ctx.bwdCur[x * SMAX + 0]!;
    }
    if (exact === 0) { solved = true; best = 0; bestGrid = grid.slice(); break; }
    if (exact < best) { best = exact; bestGrid = grid.slice(); }
  }
  // Argmin polish from the best grid seen.
  if (!solved && bestGrid) {
    grid.set(bestGrid);
    // Rebuild row starts from the grid.
    for (let y = 0; y < H; y++) {
      const cl = p.rows[y]!; const st = new Int16Array(cl.length);
      let jj = 0; let run = 0; let s0 = -1;
      for (let x = 0; x <= W; x++) {
        const v = x < W ? grid[y * W + x]! : 0;
        if (v && run === 0) s0 = x;
        if (v) run++;
        else if (run) { st[jj++] = s0; run = 0; }
      }
      rowStarts[y] = st;
    }
    for (let sweep = 0; sweep < GIBBS_POLISH && !solved; sweep++) {
      const increasing = sweep % 2 === 0;
      let exact: number;
      if (increasing) {
        gibbsBuildBwd(ctx, grid);
        for (let x = 0; x < W; x++) { const fb = x * SMAX; for (let s = 0; s < SMAX; s++) ctx.fwdCur[fb + s] = s === 0 ? 0 : GIBBS_INF; }
        for (let y = 0; y < H; y++) {
          for (let x = 0; x < W; x++) { const [g0, g1] = gibbsGVals(ctx, x, y, true); ctx.costE[x] = g0; ctx.costF[x] = g1; }
          gibbsApplyRow(grid, rowStarts, p, y, gibbsRowPlacement(ctx, y, false));
          for (let x = 0; x < W; x++) gibbsStepFwd(ctx, grid, x, y);
        }
        exact = gibbsExactFromFwd(ctx);
      } else {
        gibbsBuildFwd(ctx, grid);
        for (let x = 0; x < W; x++) {
          const bb = x * SMAX;
          for (let s = 0; s < SMAX; s++) ctx.bwdCur[bb + s] = GIBBS_INF;
          for (const s of ctx.colAcc[x]!) ctx.bwdCur[bb + s] = 0;
        }
        for (let y = H - 1; y >= 0; y--) {
          for (let x = 0; x < W; x++) { const [g0, g1] = gibbsGVals(ctx, x, y, false); ctx.costE[x] = g0; ctx.costF[x] = g1; }
          gibbsApplyRow(grid, rowStarts, p, y, gibbsRowPlacement(ctx, y, false));
          for (let x = 0; x < W; x++) gibbsStepBwd(ctx, grid, x, y);
        }
        exact = 0;
        for (let x = 0; x < W; x++) exact += ctx.bwdCur[x * SMAX + 0]!;
      }
      if (exact === 0) { solved = true; best = 0; bestGrid = grid.slice(); break; }
      if (exact < best) { best = exact; bestGrid = grid.slice(); }
    }
  }
  const out = bestGrid ?? grid;
  if (solved && !verify(p, out)) solved = false;
  return { grid: Int8Array.from(out), solved, best };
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
const ids = readdirSync(I).sort();
const puzzles = ids.map((id) => ({ id, p: readPuzzle(readFileSync(join(I, id, 'puzzle.txt'), 'utf8')) }));
// Budget by size tier, in DFA line passes. Small puzzles solve in under 1k
// passes; the 40-50 tier needs a full root probe plus search; the 60-70
// tier gets the most now that a pass costs a few microseconds and a node
// only re-solves the lines its branch touched.
for (const { id, p } of puzzles) {
  const cells = p.width * p.height;
  const budget = cells <= 1500 ? 20000 : cells <= 2200 ? 150000 : 500000;
  const t0 = Date.now();
  const pp = prepare(p);
  let grid: Int8Array;
  let solved: boolean;
  if (cells > 2200) {
    const g = gibbsSolve(pp);
    grid = g.grid; solved = g.solved;
    if (process.env.NONO_DEBUG) console.error(id, p.width + 'x' + p.height, 'gibbs bestExact', g.best, 'solved', solved, 'ms', Date.now() - t0);
  } else {
    const r = search(pp, budget);
    grid = r.grid; solved = r.solved;
    if (process.env.NONO_DEBUG) console.error(id, p.width + 'x' + p.height, 'budget', budget, 'work', r.work, 'solved', solved, 'ms', Date.now() - t0);
  }
  // If unsolved, the grid is still a valid-format answer (small/medium:
  // the start grid; big tier: the Gibbs best grid, rows valid), so the
  // instance stays answered in format.
  void solved;
  mkdirSync(join(O, id), { recursive: true });
  writeFileSync(join(O, id, 'solution.txt'), gridText(p, grid));
}
