// Nonogram solver core. No external dependencies. Erasable TypeScript only
// (runs under Node 22 type stripping and Node 24 alike).
//
// Method:
//  1. Line solver: a finite-state machine over (clue index, run progress).
//     Forward/backward reachability yields, per cell, whether it can be
//     filled / empty in some legal placement; single-way cells are forced.
//     The same DP counts legal placements (capped) and can enumerate them.
//  2. Propagation: queue of dirty lines seeded from changed cells; forced
//     cells enqueue perpendicular lines. Line results are cached by
//     (line, input hash) across the whole search.
//  3. Search: branch on the line with the fewest legal placements and
//     enumerate its placements (classic strong branching for nonograms).
//     When every line has many placements, fall back to cell branching
//     with probing (try both values, propagate, prefer contradictions
//     and high forced-cell yield).
//  4. Restarts: deterministic schedule of growing node budgets; the
//     attempt index rotates placement/candidate order. Budget is counted
//     in search nodes, never wall clock, so output is byte-identical
//     across runs and machines.

export const UNKNOWN = 0;
export const FILLED = 1;
export const EMPTY = 2;

export interface Puzzle {
  rows: number[][];
  cols: number[][];
}

export interface SolveResult {
  // One string per row, '#' filled, '.' empty. Null only when the puzzle
  // is provably unsatisfiable. When the node budget runs out mid-search,
  // the most-determined grid found is returned with unknowns as '.'
  // (deterministic fallback; scoring is all-or-nothing per puzzle).
  grid: string[] | null;
  solved: boolean;
  nodes: number;
  lineSolves: number;
  // Best total line cost local search reached (0 = solved). Lets the
  // batch allocator spend leftover budget on the closest puzzles first.
  // Large when local search never ran.
  bestCost: number;
}

function normalizeClue(clue: number[]): number[] {
  const out: number[] = [];
  for (const v of clue) if (v > 0) out.push(v);
  return out;
}

// ---------------------------------------------------------------------------
// Line machine
// ---------------------------------------------------------------------------

// State ids for a line with k clues:
//   GAP(j)     j in [0..k]      -> id j
//   MUSTGAP(j) j in [0..k]      -> id (k+1) + j
//   RUN(j, r)  r in [1..c[j]-1] -> sequential ids after that
// RUN(j, r): clue j in progress, needs r more filled cells from here.
interface LineMachine {
  nStates: number;
  start: number;
  accept: Uint8Array;
  nextEmpty: Int32Array;
  nextFilled: Int32Array;
}

function buildMachine(clue: number[]): LineMachine {
  const k = clue.length;
  const gapBase = 0;
  const mustBase = k + 1;
  let runBase = 2 * (k + 1);
  const runId: number[][] = [];
  for (let j = 0; j < k; j++) {
    runId.push([]);
    for (let r = 1; r < clue[j]; r++) runId[j].push(runBase++);
  }
  const nStates = runBase;
  const nextEmpty = new Int32Array(nStates).fill(-1);
  const nextFilled = new Int32Array(nStates).fill(-1);
  const accept = new Uint8Array(nStates);
  accept[gapBase + k] = 1;
  accept[mustBase + k] = 1;
  for (let j = 0; j <= k; j++) {
    nextEmpty[gapBase + j] = gapBase + j;
    if (j < k) {
      nextFilled[gapBase + j] =
        clue[j] === 1 ? mustBase + j + 1 : runId[j][clue[j] - 2];
    }
    nextEmpty[mustBase + j] = gapBase + j;
  }
  for (let j = 0; j < k; j++) {
    for (let r = 1; r < clue[j]; r++) {
      nextFilled[runId[j][r - 1]] = r === 1 ? mustBase + j + 1 : runId[j][r - 2];
    }
  }
  return { nStates, start: gapBase, accept, nextEmpty, nextFilled };
}

const COUNT_CAP = 4096;

// Analyses one line: fills fwd/bwd reachability, writes forced cells into
// `line`, returns placement count (capped at COUNT_CAP+1) or -1 if the
// line is infeasible. fwd/bwd remain valid for placement enumeration.
function analyzeLine(
  line: Uint8Array,
  m: LineMachine,
  fwd: Uint8Array[],
  bwd: Uint8Array[],
  activeF: Int32Array[],
  activeB: Int32Array[],
): number {
  const n = line.length;
  const S = m.nStates;
  for (let p = 0; p <= n; p++) {
    fwd[p].fill(0);
    bwd[p].fill(0);
  }
  fwd[0][m.start] = 1;
  activeF[0][0] = m.start;
  let fCount = 1;
  for (let p = 0; p < n; p++) {
    const cell = line[p];
    const nxt = fwd[p + 1];
    let nc = 0;
    for (let i = 0; i < fCount; i++) {
      const s = activeF[p][i];
      if (cell !== FILLED) {
        const t = m.nextEmpty[s];
        if (t >= 0 && !nxt[t]) {
          nxt[t] = 1;
          activeF[p + 1][nc++] = t;
        }
      }
      if (cell !== EMPTY) {
        const t = m.nextFilled[s];
        if (t >= 0 && !nxt[t]) {
          nxt[t] = 1;
          activeF[p + 1][nc++] = t;
        }
      }
    }
    fCount = nc;
    if (fCount === 0) return -1;
  }
  let feasible = false;
  for (let i = 0; i < fCount; i++) {
    if (m.accept[activeF[n][i]]) feasible = true;
  }
  if (!feasible) return -1;
  // backward reachability
  let bCount = 0;
  for (let s = 0; s < S; s++) {
    if (m.accept[s]) {
      bwd[n][s] = 1;
      activeB[n][bCount++] = s;
    }
  }
  for (let p = n - 1; p >= 0; p--) {
    const cell = line[p];
    const cur = bwd[p];
    const nxt = bwd[p + 1];
    let nc = 0;
    // predecessor states: scan all states but break via transitions;
    // state count is small (<= ~150), scan is cheap.
    for (let s = 0; s < S; s++) {
      let ok = false;
      if (cell !== FILLED) {
        const t = m.nextEmpty[s];
        if (t >= 0 && nxt[t]) ok = true;
      }
      if (!ok && cell !== EMPTY) {
        const t = m.nextFilled[s];
        if (t >= 0 && nxt[t]) ok = true;
      }
      if (ok && fwd[p][s]) {
        cur[s] = 1;
        activeB[p][nc++] = s;
      }
    }
    bCount = nc;
    if (bCount === 0) return -1;
  }
  // forced cells + placement count
  const cnt = new Int32Array(S);
  const cntNext = new Int32Array(S);
  for (let s = 0; s < S; s++) cntNext[s] = m.accept[s] ? 1 : 0;
  for (let p = n - 1; p >= 0; p--) {
    const cell = line[p];
    cnt.fill(0);
    const viable = activeB[p];
    // count only states viable at p (bwd[p] already intersected with fwd)
    for (let s = 0; s < S; s++) {
      if (!bwd[p][s]) continue;
      let sum = 0;
      if (cell !== FILLED) {
        const t = m.nextEmpty[s];
        if (t >= 0) sum += cntNext[t];
      }
      if (cell !== EMPTY) {
        const t = m.nextFilled[s];
        if (t >= 0) sum += cntNext[t];
      }
      cnt[s] = sum > COUNT_CAP ? COUNT_CAP + 1 : sum;
    }
    cntNext.set(cnt);
    void viable;
  }
  const placements = cntNext[m.start];
  for (let p = 0; p < n; p++) {
    if (line[p] !== UNKNOWN) continue;
    let canFill = false;
    let canEmpty = false;
    const bn = bwd[p + 1];
    for (let s = 0; s < S; s++) {
      if (!bwd[p][s]) continue;
      const te = m.nextEmpty[s];
      if (te >= 0 && bn[te]) canEmpty = true;
      const tf = m.nextFilled[s];
      if (tf >= 0 && bn[tf]) canFill = true;
      if (canFill && canEmpty) break;
    }
    if (!canFill && !canEmpty) return -1;
    if (canFill && !canEmpty) line[p] = FILLED;
    else if (canEmpty && !canFill) line[p] = EMPTY;
  }
  return placements;
}

// Enumerates legal placements of a line (assumes analyzeLine just ran and
// fwd/bwd are current). Each placement is a Uint8Array of FILLED/EMPTY.
// Deterministic order: empty-branch first. Caller caps via count check.
function enumeratePlacements(
  line: Uint8Array,
  m: LineMachine,
  bwd: Uint8Array[],
): Uint8Array[] {
  const n = line.length;
  const out: Uint8Array[] = [];
  const cur = new Uint8Array(n);
  const dfs = (p: number, s: number): void => {
    if (p === n) {
      if (m.accept[s]) out.push(new Uint8Array(cur));
      return;
    }
    const cell = line[p];
    if (cell !== FILLED) {
      const t = m.nextEmpty[s];
      if (t >= 0 && bwd[p + 1][t]) {
        cur[p] = EMPTY;
        dfs(p + 1, t);
      }
    }
    if (cell !== EMPTY) {
      const t = m.nextFilled[s];
      if (t >= 0 && bwd[p + 1][t]) {
        cur[p] = FILLED;
        dfs(p + 1, t);
      }
    }
  };
  dfs(0, m.start);
  return out;
}

// ---------------------------------------------------------------------------
// Propagation + search
// ---------------------------------------------------------------------------

interface SolverCtx {
  R: number;
  C: number;
  rowMachines: LineMachine[];
  colMachines: LineMachine[];
  rowFillTarget: Int32Array;
  colFillTarget: Int32Array;
  lineSolves: number;
  nodes: number;
  nodeBudget: number;
  attempt: number;
  scratch: Uint8Array;
  fwd: Uint8Array[];
  bwd: Uint8Array[];
  activeF: Int32Array[];
  activeB: Int32Array[];
  lineCache: Map<number, { input: Uint8Array; line: Uint8Array; count: number }>; // key: lineIdx * 2^32 + hash
  bestGrid: Uint8Array | null;
  bestDetermined: number;
}

function makeCtx(p: Puzzle, nodeBudget: number): SolverCtx {
  const rowClues = p.rows.map(normalizeClue);
  const colClues = p.cols.map(normalizeClue);
  const R = rowClues.length;
  const C = colClues.length;
  const maxLen = Math.max(R, C);
  const maxStates = 2 * (maxLen + 2) + maxLen + 8;
  const fwd: Uint8Array[] = [];
  const bwd: Uint8Array[] = [];
  const activeF: Int32Array[] = [];
  const activeB: Int32Array[] = [];
  for (let i = 0; i <= maxLen; i++) {
    fwd.push(new Uint8Array(maxStates));
    bwd.push(new Uint8Array(maxStates));
    activeF.push(new Int32Array(maxStates));
    activeB.push(new Int32Array(maxStates));
  }
  const rowFillTarget = new Int32Array(R);
  const colFillTarget = new Int32Array(C);
  rowClues.forEach((c, i) => (rowFillTarget[i] = c.reduce((a, b) => a + b, 0)));
  colClues.forEach((c, i) => (colFillTarget[i] = c.reduce((a, b) => a + b, 0)));
  return {
    R,
    C,
    rowMachines: rowClues.map(buildMachine),
    colMachines: colClues.map(buildMachine),
    rowFillTarget,
    colFillTarget,
    lineSolves: 0,
    nodes: 0,
    nodeBudget,
    attempt: 0,
    scratch: new Uint8Array(maxLen),
    fwd,
    bwd,
    activeF,
    activeB,
    lineCache: new Map(),
    bestGrid: null,
    bestDetermined: -1,
  };
}

function hashLine(buf: Uint8Array, len: number): number {
  let h = 2166136261;
  for (let i = 0; i < len; i++) {
    h ^= buf[i] + 1;
    h = Math.imul(h, 16777619);
  }
  return h | 0;
}

function extractLine(ctx: SolverCtx, grid: Uint8Array, li: number): number {
  const { R, C } = ctx;
  const buf = ctx.scratch;
  if (li < R) {
    const base = li * C;
    for (let i = 0; i < C; i++) buf[i] = grid[base + i];
    return C;
  }
  const c = li - R;
  for (let i = 0; i < R; i++) buf[i] = grid[i * C + c];
  return R;
}

// Cached line analysis: returns forced line + placement count, or null
// on contradiction. Cache key includes the line input hash, so results
// are shared across the whole search tree.
function analyzeLineCached(
  ctx: SolverCtx,
  grid: Uint8Array,
  li: number,
): { line: Uint8Array; count: number } | null {
  const len = extractLine(ctx, grid, li);
  const h = hashLine(ctx.scratch, len);
  const key = li * 4294967296 + (h >>> 0);
  const hit = ctx.lineCache.get(key);
  if (hit) {
    // Verify content: a 32-bit hash collision must never serve a wrong
    // forced-cell result.
    let same = hit.input.length === len;
    for (let i = 0; same && i < len; i++) {
      if (hit.input[i] !== ctx.scratch[i]) same = false;
    }
    if (same) return hit;
  }
  const input = new Uint8Array(ctx.scratch.subarray(0, len));
  const view = new Uint8Array(input);
  const machine = li < ctx.R ? ctx.rowMachines[li] : ctx.colMachines[li - ctx.R];
  ctx.lineSolves++;
  const cnt = analyzeLine(view, machine, ctx.fwd, ctx.bwd, ctx.activeF, ctx.activeB);
  if (cnt < 0) return null;
  const entry = { input, line: view, count: cnt };
  if (ctx.lineCache.size > 400000) ctx.lineCache.clear();
  ctx.lineCache.set(key, entry);
  return entry;
}

// Propagates from seed lines to a fixpoint. Mutates grid.
function propagate(ctx: SolverCtx, grid: Uint8Array, seeds: number[]): boolean {
  const { R, C } = ctx;
  const total = R + C;
  const inQueue = new Uint8Array(total);
  const queue: number[] = [];
  for (const s of seeds) {
    if (!inQueue[s]) {
      queue.push(s);
      inQueue[s] = 1;
    }
  }
  let head = 0;
  while (head < queue.length) {
    const li = queue[head++];
    inQueue[li] = 0;
    const isRow = li < R;
    const entry = analyzeLineCached(ctx, grid, li);
    if (!entry) return false;
    const solved = entry.line;
    const len = solved.length;
    for (let i = 0; i < len; i++) {
      const pos = isRow ? li * C + i : i * C + (li - R);
      if (grid[pos] !== solved[i]) {
        if (grid[pos] !== UNKNOWN) return false;
        grid[pos] = solved[i];
        const perp = isRow ? R + i : i;
        if (!inQueue[perp]) {
          queue.push(perp);
          inQueue[perp] = 1;
        }
      }
    }
  }
  return true;
}

function allSeeds(ctx: SolverCtx): number[] {
  const out: number[] = [];
  for (let i = 0; i < ctx.R + ctx.C; i++) out.push(i);
  return out;
}

function countDetermined(grid: Uint8Array): number {
  let n = 0;
  for (let i = 0; i < grid.length; i++) if (grid[i] !== UNKNOWN) n++;
  return n;
}

// Finds the line with fewest legal placements (>= 2). Returns placements
// when count <= ENUM_LIMIT, else null (caller falls back to cell probing).
const ENUM_LIMIT = 128;

// Finds the tightest line (fewest legal placements). Returns its index
// and count; placements are enumerated only when count <= ENUM_LIMIT.
function tightestLine(
  ctx: SolverCtx,
  grid: Uint8Array,
): { li: number; count: number } | null {
  const { R, C } = ctx;
  let bestLi = -1;
  let bestCount = Infinity;
  for (let li = 0; li < R + C; li++) {
    const len = extractLine(ctx, grid, li);
    let unknowns = 0;
    for (let i = 0; i < len; i++) if (ctx.scratch[i] === UNKNOWN) unknowns++;
    if (unknowns === 0) continue;
    const entry = analyzeLineCached(ctx, grid, li);
    if (!entry) return null;
    if (entry.count < bestCount) {
      bestCount = entry.count;
      bestLi = li;
      if (bestCount === 2) break;
    }
  }
  if (bestLi < 0) return null;
  return { li: bestLi, count: bestCount };
}

function chooseLineBranch(
  ctx: SolverCtx,
  grid: Uint8Array,
): { li: number; placements: Uint8Array[] } | null {
  const tight = tightestLine(ctx, grid);
  if (!tight || tight.count > ENUM_LIMIT) return null;
  const { R } = ctx;
  const len = extractLine(ctx, grid, tight.li);
  const view = new Uint8Array(ctx.scratch.subarray(0, len));
  const machine =
    tight.li < R ? ctx.rowMachines[tight.li] : ctx.colMachines[tight.li - R];
  analyzeLine(view, machine, ctx.fwd, ctx.bwd, ctx.activeF, ctx.activeB);
  const placements = enumeratePlacements(view, machine, ctx.bwd);
  if (placements.length === 0) return null;
  const rot = (ctx.attempt * 7) % placements.length;
  const rotated =
    rot === 0 ? placements : placements.slice(rot).concat(placements.slice(0, rot));
  return { li: tight.li, placements: rotated };
}

interface CellCand {
  pos: number;
  r: number;
  c: number;
  score: number;
}

function cellCandidates(ctx: SolverCtx, grid: Uint8Array, limit: number): CellCand[] {
  const { R, C } = ctx;
  const rowUnknown = new Int32Array(R);
  const colUnknown = new Int32Array(C);
  for (let r = 0; r < R; r++) {
    const base = r * C;
    for (let c = 0; c < C; c++) {
      if (grid[base + c] === UNKNOWN) {
        rowUnknown[r]++;
        colUnknown[c]++;
      }
    }
  }
  const cands: CellCand[] = [];
  for (let r = 0; r < R; r++) {
    if (rowUnknown[r] === 0) continue;
    const base = r * C;
    for (let c = 0; c < C; c++) {
      if (grid[base + c] !== UNKNOWN) continue;
      cands.push({ pos: base + c, r, c, score: rowUnknown[r] + colUnknown[c] });
    }
  }
  cands.sort((a, b) => a.score - b.score || a.pos - b.pos);
  return cands.slice(0, limit);
}

// Probes one cell value: returns forced-cell gain, or -1 on contradiction.
function probe(
  ctx: SolverCtx,
  grid: Uint8Array,
  cand: CellCand,
  value: number,
  baseDetermined: number,
): number {
  ctx.nodes += 1;
  const copy = new Uint8Array(grid);
  copy[cand.pos] = value;
  if (!propagate(ctx, copy, [cand.r, ctx.R + cand.c])) return -1;
  return countDetermined(copy) - baseDetermined;
}

function search(ctx: SolverCtx, grid: Uint8Array, seeds: number[]): Uint8Array | null {
  if (ctx.nodes >= ctx.nodeBudget) return null;
  ctx.nodes++;
  if (!propagate(ctx, grid, seeds)) return null;
  const determined = countDetermined(grid);
  if (determined > ctx.bestDetermined) {
    ctx.bestDetermined = determined;
    ctx.bestGrid = new Uint8Array(grid);
  }
  if (determined === grid.length) return grid;

  // 1) Line-placement branching when some line is tight.
  const lineBranch = chooseLineBranch(ctx, grid);
  if (lineBranch) {
    const { li, placements } = lineBranch;
    const isRow = li < ctx.R;
    for (const pl of placements) {
      if (ctx.nodes >= ctx.nodeBudget) return null;
      const next = new Uint8Array(grid);
      const nextSeeds: number[] = [li];
      for (let i = 0; i < pl.length; i++) {
        const pos = isRow ? li * ctx.C + i : i * ctx.C + (li - ctx.R);
        if (next[pos] !== pl[i]) {
          next[pos] = pl[i];
          nextSeeds.push(isRow ? ctx.R + i : i);
        }
      }
      const res = search(ctx, next, nextSeeds);
      if (res) return res;
    }
    return null;
  }

  // 2) Tight-line probing: probe unknown cells of the tightest few lines
  // (capped). A contradiction on one value forces the other value for
  // free; otherwise branch on the cell with the best worst-case gain.
  const lineCounts: { li: number; count: number }[] = [];
  for (let li = 0; li < ctx.R + ctx.C; li++) {
    const entry = analyzeLineCached(ctx, grid, li);
    if (!entry) return null;
    if (entry.count >= 2) lineCounts.push({ li, count: entry.count });
  }
  if (lineCounts.length === 0) return grid;
  lineCounts.sort((a, b) => a.count - b.count || a.li - b.li);
  const minCount = lineCounts[0].count;
  const tightLines = lineCounts
    .filter((l) => l.count <= Math.max(minCount * 2, minCount + 8))
    .slice(0, 3);
  const seenPos = new Set<number>();
  const cells: CellCand[] = [];
  for (const { li } of tightLines) {
    const isRow = li < ctx.R;
    const lineLen = isRow ? ctx.C : ctx.R;
    for (let i = 0; i < lineLen; i++) {
      const r = isRow ? li : i;
      const c = isRow ? i : li - ctx.R;
      const pos = r * ctx.C + c;
      if (grid[pos] === UNKNOWN && !seenPos.has(pos)) {
        seenPos.add(pos);
        cells.push({ pos, r, c, score: 0 });
      }
    }
  }
  if (cells.length === 0) return grid;
  const perpUnknown = (cand: CellCand): number => {
    let n = 0;
    for (let r = 0; r < ctx.R; r++) if (grid[r * ctx.C + cand.c] === UNKNOWN) n++;
    const base = cand.r * ctx.C;
    for (let c = 0; c < ctx.C; c++) if (grid[base + c] === UNKNOWN) n++;
    return n;
  };
  cells.sort((a, b) => perpUnknown(a) - perpUnknown(b) || a.pos - b.pos);
  const probeSet = cells.slice(0, 14);
  let bestCand: CellCand | null = null;
  let bestFirst = FILLED;
  let bestScore = -Infinity;
  for (const cand of probeSet) {
    if (ctx.nodes >= ctx.nodeBudget) return null;
    const gF = probe(ctx, grid, cand, FILLED, determined);
    if (gF < 0) {
      grid[cand.pos] = EMPTY;
      return search(ctx, grid, [cand.r, ctx.R + cand.c]);
    }
    const gE = probe(ctx, grid, cand, EMPTY, determined);
    if (gE < 0) {
      grid[cand.pos] = FILLED;
      return search(ctx, grid, [cand.r, ctx.R + cand.c]);
    }
    const score = Math.min(gF, gE) * 1000 + Math.max(gF, gE);
    if (score > bestScore) {
      bestScore = score;
      bestCand = cand;
      bestFirst = gF >= gE ? FILLED : EMPTY;
    }
  }
  if (!bestCand) return null;
  // Restart diversity: deterministically flip value order for some cells
  // on later attempts (heavy-tailed search benefits from varied order).
  if (ctx.attempt > 0) {
    const h = (Math.imul(bestCand.pos + 1, 2654435761) + ctx.attempt * 40503) >>> 0;
    if (h % 4 === 0) bestFirst = bestFirst === FILLED ? EMPTY : FILLED;
  }
  const second = bestFirst === FILLED ? EMPTY : FILLED;
  for (const v of [bestFirst, second]) {
    if (ctx.nodes >= ctx.nodeBudget) return null;
    const next = new Uint8Array(grid);
    next[bestCand.pos] = v;
    const res = search(ctx, next, [bestCand.r, ctx.R + bestCand.c]);
    if (res) return res;
  }
  return null;
}

function gridToStrings(ctx: SolverCtx, grid: Uint8Array): string[] {
  const out: string[] = [];
  for (let r = 0; r < ctx.R; r++) {
    let s = "";
    const base = r * ctx.C;
    for (let c = 0; c < ctx.C; c++) s += grid[base + c] === FILLED ? "#" : ".";
    out.push(s);
  }
  return out;
}

// Verifies a completed grid against all clues.
export function verifySolution(p: Puzzle, grid: string[]): boolean {
  const rowClues = p.rows.map(normalizeClue);
  const colClues = p.cols.map(normalizeClue);
  const R = rowClues.length;
  const C = colClues.length;
  if (grid.length !== R) return false;
  const runsOf = (cells: boolean[]): number[] => {
    const runs: number[] = [];
    let run = 0;
    for (const f of cells) {
      if (f) run++;
      else if (run > 0) {
        runs.push(run);
        run = 0;
      }
    }
    if (run > 0) runs.push(run);
    return runs;
  };
  const eq = (a: number[], b: number[]) =>
    a.length === b.length && a.every((v, i) => v === b[i]);
  for (let r = 0; r < R; r++) {
    if (grid[r].length !== C) return false;
    const cells: boolean[] = [];
    for (let c = 0; c < C; c++) cells.push(grid[r][c] === "#");
    if (!eq(runsOf(cells), rowClues[r])) return false;
  }
  for (let c = 0; c < C; c++) {
    const cells: boolean[] = [];
    for (let r = 0; r < R; r++) cells.push(grid[r][c] === "#");
    if (!eq(runsOf(cells), colClues[c])) return false;
  }
  return true;
}

// ---------------------------------------------------------------------------
// Local search (min-conflicts) — fallback for loose, many-solution boards
// where DFS thrashes. Deterministic: RNG seeded from the puzzle content.
// ---------------------------------------------------------------------------

function mulberry32(seed: number): () => number {
  let a = seed >>> 0;
  return () => {
    a |= 0;
    a = (a + 0x6d2b79f5) | 0;
    let t = Math.imul(a ^ (a >>> 15), 1 | a);
    t = (t + Math.imul(t ^ (t >>> 7), 61 | t)) ^ t;
    return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
  };
}

function puzzleSeed(p: Puzzle): number {
  let h = 2166136261;
  const mix = (v: number) => {
    h ^= v + 1;
    h = Math.imul(h, 16777619);
  };
  mix(p.rows.length);
  mix(p.cols.length);
  for (const row of p.rows) for (const v of row) mix(v);
  for (const col of p.cols) for (const v of col) mix(v);
  return h >>> 0;
}

const INF_COST = 1e9;

// Table-based min-conflicts local search. For every line we maintain
// forward/backward min-flip cost tables over the line machine, so the
// cost of forcing any single cell to a value is an O(states) lookup and
// a flip only rebuilds its row and column tables. That makes a step
// roughly 30x cheaper than re-running a DP per candidate, which is what
// lets large random boards (60-70 a side, the bulk of the score) get
// the tens of thousands of steps they need inside the wall budget.
// `fixed` cells (from root propagation) never flip. Steps count 1 node
// each against ctx.nodes. Deterministic: RNG seeded from the puzzle
// content plus a caller salt (fresh explorations, never replays).
interface LsOutcome {
  grid: Uint8Array | null;
  bestCost: number;
  // Best assignment found (0/1 per cell) and its per-line costs, for
  // the LNS phase in solve(): cells in zero-cost rows and columns of
  // the best assignment are likely correct and can be fixed.
  bestAssign: Uint8Array;
  bestCosts: Int32Array;
}

function localSearch(
  ctx: SolverCtx,
  p: Puzzle,
  rootGrid: Uint8Array,
  stepBudget: number,
  salt: number,
  mode = 0,
): LsOutcome {
  const { R, C } = ctx;
  const rand = mulberry32((puzzleSeed(p) ^ Math.imul(salt + 1, 0x9e3779b9)) >>> 0);
  const fixed = new Uint8Array(R * C);
  for (let i = 0; i < rootGrid.length; i++) {
    if (rootGrid[i] !== UNKNOWN) fixed[i] = 1;
  }
  const totalLines = R + C;
  const lineLen = (li: number): number => (li < R ? C : R);
  const machineOf = (li: number): LineMachine =>
    li < R ? ctx.rowMachines[li] : ctx.colMachines[li - R];
  const posOf = (li: number, i: number): number =>
    li < R ? li * C + i : i * C + (li - R);

  const assign = new Uint8Array(R * C);
  const costs = new Int32Array(totalLines);
  const costF: Int32Array[] = [];
  const costB: Int32Array[] = [];
  for (let li = 0; li < totalLines; li++) {
    const cells = (lineLen(li) + 1) * machineOf(li).nStates;
    costF.push(new Int32Array(cells));
    costB.push(new Int32Array(cells));
  }

  const buildTables = (li: number): void => {
    const m = machineOf(li);
    const S = m.nStates;
    const n = lineLen(li);
    const F = costF[li];
    const B = costB[li];
    F.fill(INF_COST);
    B.fill(INF_COST);
    F[m.start] = 0;
    for (let i = 0; i < n; i++) {
      const pos = posOf(li, i);
      const a = assign[pos];
      const fx = fixed[pos] === 1;
      const baseF = i * S;
      const nextF = (i + 1) * S;
      for (let s = 0; s < S; s++) {
        const cur = F[baseF + s];
        if (cur >= INF_COST) continue;
        if (!(fx && a === 1)) {
          const t = m.nextEmpty[s];
          if (t >= 0) {
            const c = cur + (a === 1 ? 1 : 0);
            if (c < F[nextF + t]) F[nextF + t] = c;
          }
        }
        if (!(fx && a === 0)) {
          const t = m.nextFilled[s];
          if (t >= 0) {
            const c = cur + (a === 0 ? 1 : 0);
            if (c < F[nextF + t]) F[nextF + t] = c;
          }
        }
      }
    }
    const lastB = n * S;
    for (let s = 0; s < S; s++) if (m.accept[s]) B[lastB + s] = 0;
    for (let i = n - 1; i >= 0; i--) {
      const pos = posOf(li, i);
      const a = assign[pos];
      const fx = fixed[pos] === 1;
      const baseB = i * S;
      const nextB = (i + 1) * S;
      for (let s = 0; s < S; s++) {
        let best = INF_COST;
        if (!(fx && a === 1)) {
          const t = m.nextEmpty[s];
          if (t >= 0 && B[nextB + t] < INF_COST) {
            const c = B[nextB + t] + (a === 1 ? 1 : 0);
            if (c < best) best = c;
          }
        }
        if (!(fx && a === 0)) {
          const t = m.nextFilled[s];
          if (t >= 0 && B[nextB + t] < INF_COST) {
            const c = B[nextB + t] + (a === 0 ? 1 : 0);
            if (c < best) best = c;
          }
        }
        B[baseB + s] = best;
      }
    }
    costs[li] = B[m.start];
  };

  // Cost of line li if its cell i is forced to value v (0/1).
  const forcedCost = (li: number, i: number, v: number): number => {
    const m = machineOf(li);
    const S = m.nStates;
    const F = costF[li];
    const B = costB[li];
    const a = assign[posOf(li, i)];
    const trans = v === 1 ? m.nextFilled : m.nextEmpty;
    const flip = v === a ? 0 : 1;
    let best = INF_COST;
    const baseF = i * S;
    const nextB = (i + 1) * S;
    for (let s = 0; s < S; s++) {
      const f = F[baseF + s];
      if (f >= INF_COST) continue;
      const t = trans[s];
      if (t < 0) continue;
      const b = B[nextB + t];
      if (b >= INF_COST) continue;
      const c = f + flip + b;
      if (c < best) best = c;
    }
    return best;
  };

  const flipDelta = (r: number, c: number): number => {
    const pos = r * C + c;
    const v = 1 - assign[pos];
    return (
      forcedCost(r, c, v) - costs[r] + (forcedCost(R + c, r, v) - costs[R + c])
    );
  };

  let total = 0;
  const applyFlip = (r: number, c: number): void => {
    const pos = r * C + c;
    assign[pos] = 1 - assign[pos];
    const oldRow = costs[r];
    const oldCol = costs[R + c];
    buildTables(r);
    buildTables(R + c);
    total += costs[r] - oldRow + (costs[R + c] - oldCol);
  };

  // Sample a random legal placement for one line, respecting fixed cells.
  const sampleLine = (li: number): void => {
    const m = machineOf(li);
    const n = lineLen(li);
    const view = new Uint8Array(n);
    for (let i = 0; i < n; i++) {
      const pos = posOf(li, i);
      view[i] = fixed[pos] ? rootGrid[pos] : UNKNOWN;
    }
    analyzeLine(view, m, ctx.fwd, ctx.bwd, ctx.activeF, ctx.activeB);
    let s = m.start;
    for (let i = 0; i < n; i++) {
      const cell = view[i];
      let pickV = -1;
      let pickT = -1;
      let opts = 0;
      if (cell !== FILLED) {
        const t = m.nextEmpty[s];
        if (t >= 0 && ctx.bwd[i + 1][t]) {
          opts++;
          if (rand() < 1 / opts) {
            pickV = 0;
            pickT = t;
          }
        }
      }
      if (cell !== EMPTY) {
        const t = m.nextFilled[s];
        if (t >= 0 && ctx.bwd[i + 1][t]) {
          opts++;
          if (rand() < 1 / opts) {
            pickV = 1;
            pickT = t;
          }
        }
      }
      assign[posOf(li, i)] = pickV;
      s = pickT;
    }
  };

  let restarts = 0;
  const initAssign = (): void => {
    // Alternate row-legal and column-legal starts across restarts.
    if (restarts % 2 === 0) {
      for (let r = 0; r < R; r++) sampleLine(r);
    } else {
      for (let c = 0; c < C; c++) sampleLine(R + c);
    }
    restarts++;
    total = 0;
    for (let li = 0; li < totalLines; li++) {
      buildTables(li);
      total += costs[li];
    }
  };

  initAssign();
  let bestTotal = total;
  let bestAssign = new Uint8Array(assign);
  const tabuUntil = new Int32Array(R * C);
  let steps = 0;
  let sinceImprove = 0;
  let perturbations = 0;
  const stagnateLimit = 1500 + Math.floor((R * C) / 2);

  // Exact line repair: choose the legal placement of line li minimizing
  // total cost. Each perpendicular line changes in exactly one cell, so
  // its cost delta under value v is forcedCost(...) - costs[perp], and
  // the placement DP over those weights is exact steepest descent over
  // all legal placements of the line. Returns the total delta.
  const repairLine = (li: number): number => {
    const m = machineOf(li);
    const S = m.nStates;
    const n = lineLen(li);
    const w0 = new Float64Array(n);
    const w1 = new Float64Array(n);
    for (let i = 0; i < n; i++) {
      const perp = li < R ? R + i : i;
      const perpPos = li < R ? li : li - R;
      w0[i] = forcedCost(perp, perpPos, 0) - costs[perp] + rand() * 0.6;
      w1[i] = forcedCost(perp, perpPos, 1) - costs[perp] + rand() * 0.6;
    }
    const dp = new Float64Array((n + 1) * S).fill(Infinity);
    const back = new Int32Array((n + 1) * S).fill(-1);
    dp[m.start] = 0;
    for (let i = 0; i < n; i++) {
      const pos = posOf(li, i);
      const fx = fixed[pos] === 1;
      const a = assign[pos];
      for (let s = 0; s < S; s++) {
        const cur = dp[i * S + s];
        if (!Number.isFinite(cur)) continue;
        if (!(fx && a === 1)) {
          const t = m.nextEmpty[s];
          if (t >= 0 && cur + w0[i] < dp[(i + 1) * S + t]) {
            dp[(i + 1) * S + t] = cur + w0[i];
            back[(i + 1) * S + t] = s * 2 + 0;
          }
        }
        if (!(fx && a === 0)) {
          const t = m.nextFilled[s];
          if (t >= 0 && cur + w1[i] < dp[(i + 1) * S + t]) {
            dp[(i + 1) * S + t] = cur + w1[i];
            back[(i + 1) * S + t] = s * 2 + 1;
          }
        }
      }
    }
    let bestState = -1;
    let bestVal = Infinity;
    for (let s = 0; s < S; s++) {
      if (m.accept[s] && dp[n * S + s] < bestVal) {
        bestVal = dp[n * S + s];
        bestState = s;
      }
    }
    if (bestState < 0) return Infinity;
    const placement = new Uint8Array(n);
    let s = bestState;
    for (let i = n; i >= 1; i--) {
      const b = back[i * S + s];
      placement[i - 1] = b % 2;
      s = Math.floor(b / 2);
    }
    const delta = bestVal - costs[li];
    const changedPerp: number[] = [];
    for (let i = 0; i < n; i++) {
      const pos = posOf(li, i);
      if (assign[pos] !== placement[i]) {
        assign[pos] = placement[i];
        changedPerp.push(li < R ? R + i : i);
        tabuUntil[pos] = steps + 10 + Math.floor(rand() * 20);
      }
    }
    const oldLineCost = costs[li];
    let perpDelta = 0;
    for (const perp of changedPerp) {
      const old = costs[perp];
      buildTables(perp);
      perpDelta += costs[perp] - old;
    }
    buildTables(li);
    total += costs[li] - oldLineCost + perpDelta;
    return delta;
  };

  const lineTabuUntil = new Int32Array(totalLines);
  if (mode === 1) {
    // WalkSAT-style focused search: pick a violated line (usually the
    // worst, sometimes cost-weighted random), flip its best cell or,
    // with walk probability, a random one. Far less greedy than the
    // steepest-descent loop below; escapes the deep local minima that
    // exact repair moves create on near-phase-transition boards.
    let sinceRestart = 0;
    while (total > 0 && steps < stepBudget) {
      steps++;
      ctx.nodes++;
      sinceRestart++;
      let pickLi = -1;
      if (rand() < 0.7) {
        let pickCost = 0;
        let ties = 0;
        for (let li = 0; li < totalLines; li++) {
          if (costs[li] <= 0) continue;
          if (costs[li] > pickCost) {
            pickCost = costs[li];
            pickLi = li;
            ties = 1;
          } else if (costs[li] === pickCost) {
            ties++;
            if (rand() < 1 / ties) pickLi = li;
          }
        }
      } else {
        let sum = 0;
        for (let li = 0; li < totalLines; li++) sum += costs[li];
        let x = rand() * sum;
        for (let li = 0; li < totalLines; li++) {
          x -= costs[li];
          if (x <= 0 && costs[li] > 0) {
            pickLi = li;
            break;
          }
        }
        if (pickLi < 0) pickLi = 0;
      }
      if (pickLi < 0 || costs[pickLi] <= 0) break;
      const n = lineLen(pickLi);
      let bestPos = -1;
      let bestDelta = Infinity;
      let ties = 0;
      let walkPos = -1;
      let walkSeen = 0;
      const walk = rand() < 0.4;
      for (let i = 0; i < n; i++) {
        const pos = posOf(pickLi, i);
        if (fixed[pos]) continue;
        if (walk) {
          walkSeen++;
          if (rand() < 1 / walkSeen) walkPos = pos;
          continue;
        }
        const r = pickLi < R ? pickLi : i;
        const c = pickLi < R ? i : pickLi - R;
        const delta = flipDelta(r, c);
        if (delta < bestDelta) {
          bestDelta = delta;
          bestPos = pos;
          ties = 1;
        } else if (delta === bestDelta) {
          ties++;
          if (rand() < 1 / ties) bestPos = pos;
        }
      }
      const chosen = walk ? walkPos : bestPos;
      if (chosen < 0) continue;
      applyFlip(Math.floor(chosen / C), chosen % C);
      if (total < bestTotal) {
        bestTotal = total;
        bestAssign = new Uint8Array(assign);
        sinceImprove = 0;
      } else {
        sinceImprove++;
      }
      if (sinceImprove > 12000) {
        initAssign();
        sinceImprove = 0;
        sinceRestart = 0;
      }
    }
  }
  while (mode === 0 && total > 0 && steps < stepBudget) {
    steps++;
    ctx.nodes++;
    // Top violated lines by cost (seeded order among equals via scan).
    const violated: number[] = [];
    for (let li = 0; li < totalLines; li++) {
      if (costs[li] > 0) violated.push(li);
    }
    if (violated.length === 0) break;
    violated.sort((a, b) => costs[b] - costs[a] || a - b);
    const topLines = violated.slice(0, 3);
    // Steepest flip across the top lines' unfixed cells.
    let bestPos = -1;
    let bestDelta = Infinity;
    let candTies = 0;
    const walk = rand() < 0.03;
    let walkPos = -1;
    let walkSeen = 0;
    for (const li of topLines) {
      const n = lineLen(li);
      for (let i = 0; i < n; i++) {
        const pos = posOf(li, i);
        if (fixed[pos]) continue;
        if (walk) {
          walkSeen++;
          if (rand() < 1 / walkSeen) walkPos = pos;
          continue;
        }
        const r = li < R ? li : i;
        const c = li < R ? i : li - R;
        const delta = flipDelta(r, c);
        const tabu = steps < tabuUntil[pos];
        if (tabu && total + delta >= bestTotal) continue;
        if (delta < bestDelta) {
          bestDelta = delta;
          bestPos = pos;
          candTies = 1;
        } else if (delta === bestDelta) {
          candTies++;
          if (rand() < 1 / candTies) bestPos = pos;
        }
      }
      if (!walk && bestDelta < 0) break; // improving flip found; take it
    }
    let moved = false;
    if (walk && walkPos >= 0) {
      applyFlip(Math.floor(walkPos / C), walkPos % C);
      tabuUntil[walkPos] = steps + 10 + Math.floor(rand() * 20);
      moved = true;
    } else if (bestPos >= 0 && bestDelta < 0) {
      applyFlip(Math.floor(bestPos / C), bestPos % C);
      tabuUntil[bestPos] = steps + 10 + Math.floor(rand() * 20);
      moved = true;
    } else {
      // No improving flip in the top lines: repair the worst line that
      // is not line-tabu (a coordinated multi-cell move).
      let repaired = false;
      for (const li of topLines) {
        if (steps < lineTabuUntil[li]) continue;
        repairLine(li);
        ctx.nodes += 8;
        steps += 8;
        lineTabuUntil[li] = steps + 6;
        repaired = true;
        break;
      }
      if (!repaired && bestPos >= 0) {
        applyFlip(Math.floor(bestPos / C), bestPos % C);
        tabuUntil[bestPos] = steps + 10 + Math.floor(rand() * 20);
        repaired = true;
      }
      moved = repaired;
    }
    if (!moved) {
      sinceImprove = stagnateLimit;
    } else if (total < bestTotal) {
      bestTotal = total;
      bestAssign = new Uint8Array(assign);
      sinceImprove = 0;
    } else {
      sinceImprove++;
    }
    if (sinceImprove >= stagnateLimit && total > 0) {
      perturbations++;
      if (perturbations % 4 === 0) {
        initAssign();
        tabuUntil.fill(0);
        lineTabuUntil.fill(0);
      } else {
        assign.set(bestAssign);
        total = 0;
        for (let li = 0; li < totalLines; li++) {
          buildTables(li);
          total += costs[li];
        }
        // Kick: repair every violated row, then every violated column
        // (two block-descent sweeps with noisy weights), then a few
        // random flips. Far stronger than flips alone on large boards.
        for (let sweep = 0; sweep < 2; sweep++) {
          for (let r = 0; r < R; r++) if (costs[r] > 0) repairLine(r);
          for (let c = 0; c < C; c++) if (costs[R + c] > 0) repairLine(R + c);
          ctx.nodes += 40;
          steps += 40;
          if (total === 0) break;
        }
        const flips = 3 + Math.floor(rand() * 9);
        for (let f = 0; f < flips; f++) {
          const pos = Math.floor(rand() * assign.length);
          if (!fixed[pos]) {
            applyFlip(Math.floor(pos / C), pos % C);
          }
        }
      }
      if (total < bestTotal) {
        bestTotal = total;
        bestAssign = new Uint8Array(assign);
      }
      sinceImprove = 0;
    }
  }
  if (total !== 0) {
    // Rebuild per-line costs for the best assignment (the live tables
    // track the current assignment, which may be worse).
    assign.set(bestAssign);
    for (let li = 0; li < totalLines; li++) buildTables(li);
    return {
      grid: null,
      bestCost: bestTotal,
      bestAssign: new Uint8Array(bestAssign),
      bestCosts: new Int32Array(costs),
    };
  }
  const grid = new Uint8Array(R * C);
  for (let i = 0; i < grid.length; i++) grid[i] = assign[i] === 1 ? FILLED : EMPTY;
  return {
    grid,
    bestCost: 0,
    bestAssign: new Uint8Array(assign),
    bestCosts: new Int32Array(costs),
  };
}

// Solves one puzzle. Deterministic restart schedule: per-attempt node
// budgets grow geometrically until the total budget is spent.
export function solve(p: Puzzle, nodeBudget: number, salt = 0): SolveResult {
  const ctx = makeCtx(p, nodeBudget);
  ctx.attempt = salt;
  const area = ctx.R * ctx.C;
  const large = area > 2400;
  let bestCost = Number.MAX_SAFE_INTEGER;
  // Unsatisfiability pre-check via root propagation.
  const root = new Uint8Array(ctx.R * ctx.C);
  if (!propagate(ctx, root, allSeeds(ctx))) {
    return {
      grid: null,
      solved: false,
      nodes: ctx.nodes,
      lineSolves: ctx.lineSolves,
      bestCost,
    };
  }
  const solvedOut = (res: Uint8Array): SolveResult => ({
    grid: gridToStrings(ctx, res),
    solved: true,
    nodes: ctx.nodes,
    lineSolves: ctx.lineSolves,
    bestCost: 0,
  });
  if (countDetermined(root) === root.length) return solvedOut(root);

  // Root contradiction probing: test every unknown cell both ways;
  // a value that propagates to contradiction forces the opposite.
  // Small boards only — on large boards each probe is a full
  // propagation and local search spends the budget better.
  if (!large) {
    const rootProbe = (): boolean => {
      for (let round = 0; round < 4; round++) {
        let forcedAny = false;
        const cands = cellCandidates(ctx, root, Number.MAX_SAFE_INTEGER);
        for (const cand of cands) {
          if (ctx.nodes >= Math.floor(nodeBudget * 0.25)) return true;
          if (root[cand.pos] !== UNKNOWN) continue;
          ctx.nodes += 1;
          const copyF = new Uint8Array(root);
          copyF[cand.pos] = FILLED;
          const okF = propagate(ctx, copyF, [cand.r, ctx.R + cand.c]);
          ctx.nodes += 1;
          const copyE = new Uint8Array(root);
          copyE[cand.pos] = EMPTY;
          const okE = propagate(ctx, copyE, [cand.r, ctx.R + cand.c]);
          if (!okF && !okE) return false;
          if (!okF || !okE) {
            root[cand.pos] = okF ? FILLED : EMPTY;
            if (!propagate(ctx, root, [cand.r, ctx.R + cand.c])) return false;
            forcedAny = true;
          }
        }
        if (!forcedAny) break;
      }
      return true;
    };
    if (!rootProbe()) {
      return {
        grid: null,
        solved: false,
        nodes: ctx.nodes,
        lineSolves: ctx.lineSolves,
        bestCost,
      };
    }
    if (countDetermined(root) === root.length) return solvedOut(root);
  }
  ctx.bestGrid = new Uint8Array(root);
  ctx.bestDetermined = countDetermined(root);
  const runDfs = (untilNodes: number): Uint8Array | null => {
    let attemptBudget = 1500;
    for (let attempt = 0; ; attempt++) {
      ctx.attempt = salt + attempt;
      const cap = Math.min(untilNodes, ctx.nodes + attemptBudget);
      const savedBudget = ctx.nodeBudget;
      ctx.nodeBudget = cap;
      const res = search(ctx, new Uint8Array(root), allSeeds(ctx));
      ctx.nodeBudget = savedBudget;
      if (res) return res;
      if (ctx.nodes >= untilNodes) return null;
      attemptBudget = Math.min(attemptBudget * 2, 200000);
    }
  };
  let lsBest: LsOutcome | null = null;
  const runLs = (steps: number, lsSalt: number): Uint8Array | null => {
    if (steps <= 0) return null;
    const out = localSearch(ctx, p, root, steps, lsSalt);
    if (out.bestCost < bestCost) bestCost = out.bestCost;
    if (!lsBest || out.bestCost < lsBest.bestCost) lsBest = out;
    return out.grid;
  };
  // LNS: fix the cells local search is most confident about (zero-cost
  // row and column in its best assignment) and let DFS solve the rest
  // exactly. Attempts relax the fixing set (full, half, quarter of the
  // confident cells by a deterministic hash) when DFS proves the
  // fixings inconsistent or stalls.
  const runLns = (untilNodes: number): Uint8Array | null => {
    if (!lsBest) return null;
    const { bestAssign, bestCosts } = lsBest;
    for (let attempt = 0; attempt < 3; attempt++) {
      if (ctx.nodes >= untilNodes) return null;
      const start = new Uint8Array(root);
      for (let r = 0; r < ctx.R; r++) {
        for (let c = 0; c < ctx.C; c++) {
          const pos = r * ctx.C + c;
          if (start[pos] !== UNKNOWN) continue;
          if (bestCosts[r] !== 0 || bestCosts[ctx.R + c] !== 0) continue;
          if (attempt > 0) {
            const h = (Math.imul(pos + 1, 2654435761) >>> 0) % (attempt === 1 ? 2 : 4);
            if (h !== 0) continue;
          }
          start[pos] = bestAssign[pos] === 1 ? FILLED : EMPTY;
        }
      }
      ctx.attempt = salt + 500 + attempt * 17;
      const cap = Math.min(
        untilNodes,
        ctx.nodes + Math.floor((untilNodes - ctx.nodes) / (3 - attempt)),
      );
      const savedBudget = ctx.nodeBudget;
      ctx.nodeBudget = cap;
      const res = search(ctx, start, allSeeds(ctx));
      ctx.nodeBudget = savedBudget;
      if (res) return res;
    }
    return null;
  };

  if (large) {
    // Large random boards: a bounded DFS first (some cascade-solve),
    // then local search (the only phase that scales there), a second
    // DFS angle, and a fresh local-search exploration with the rest.
    const dfs0 = runDfs(Math.min(nodeBudget, 12000));
    if (dfs0) return solvedOut(dfs0);
    const ls1 = runLs(Math.floor(nodeBudget * 0.45), salt);
    if (ls1) return solvedOut(ls1);
    const lnsCap = Math.min(nodeBudget, ctx.nodes + Math.floor(nodeBudget * 0.3));
    const lns = runLns(lnsCap);
    if (lns) return solvedOut(lns);
    const dfsCap = Math.min(nodeBudget, ctx.nodes + Math.floor(nodeBudget * 0.15));
    const dfs = runDfs(dfsCap);
    if (dfs) return solvedOut(dfs);
    const ls2 = runLs(nodeBudget - ctx.nodes, salt + 1000);
    if (ls2) return solvedOut(ls2);
  } else {
    // Small/mid boards: DFS wins fast on structured puzzles; local
    // search covers loose many-solution ones; DFS finishes.
    const dfs1 = runDfs(Math.floor(nodeBudget * 0.3));
    if (dfs1) return solvedOut(dfs1);
    const ls = runLs(Math.floor(nodeBudget * 0.35), salt);
    if (ls) return solvedOut(ls);
    const lnsCap = Math.min(nodeBudget, ctx.nodes + Math.floor(nodeBudget * 0.2));
    const lns = runLns(lnsCap);
    if (lns) return solvedOut(lns);
    const dfs2 = runDfs(nodeBudget);
    if (dfs2) return solvedOut(dfs2);
  }
  const fallback = ctx.bestGrid ?? root;
  return {
    grid: gridToStrings(ctx, fallback),
    solved: false,
    nodes: ctx.nodes,
    lineSolves: ctx.lineSolves,
    bestCost,
  };
}

export function countSolutions(p: Puzzle, limit: number, nodeBudget: number): number {
  const ctx = makeCtx(p, nodeBudget);
  let count = 0;
  const dfs = (grid: Uint8Array, seeds: number[]): void => {
    if (count >= limit || ctx.nodes >= ctx.nodeBudget) return;
    ctx.nodes++;
    if (!propagate(ctx, grid, seeds)) return;
    const lb = chooseLineBranch(ctx, grid);
    if (lb) {
      const isRow = lb.li < ctx.R;
      for (const pl of lb.placements) {
        const next = new Uint8Array(grid);
        const ns: number[] = [lb.li];
        for (let i = 0; i < pl.length; i++) {
          const pos = isRow ? lb.li * ctx.C + i : i * ctx.C + (lb.li - ctx.R);
          if (next[pos] !== pl[i]) {
            next[pos] = pl[i];
            ns.push(isRow ? ctx.R + i : i);
          }
        }
        dfs(next, ns);
        if (count >= limit) return;
      }
      return;
    }
    const cands = cellCandidates(ctx, grid, 1);
    if (cands.length === 0) {
      count++;
      return;
    }
    const cand = cands[0];
    for (const v of [FILLED, EMPTY]) {
      const next = new Uint8Array(grid);
      next[cand.pos] = v;
      dfs(next, [cand.r, ctx.R + cand.c]);
      if (count >= limit) return;
    }
  };
  dfs(new Uint8Array(ctx.R * ctx.C), allSeeds(ctx));
  return count;
}

// Solves a batch easiest-first under one shared work budget.
// Pass 1 gives every puzzle a cap by size tier (small boards solve in
// a few hundred nodes; large ones get a serious local-search run).
// Later passes spend what remains on the unsolved puzzles closest to
// done (lowest local-search cost first), each as a fresh exploration
// with a new salt rather than a replay. All budgets are work counts,
// never the clock, so output is byte-identical across runs.
export function solveAll(puzzles: Puzzle[], totalNodeBudget: number): SolveResult[] {
  const areas = puzzles.map((p) => p.rows.length * p.cols.length);
  const order = puzzles
    .map((_, i) => i)
    .sort((a, b) => areas[a] - areas[b] || a - b);
  const results: SolveResult[] = new Array(puzzles.length);
  let remaining = totalNodeBudget;
  const capFor = (area: number): number =>
    area <= 900 ? 20000 : area <= 2100 ? 80000 : 75000;
  for (const i of order) {
    if (remaining <= 0) break;
    const grant = Math.min(remaining, capFor(areas[i]));
    const res = solve(puzzles[i], grant, 0);
    results[i] = res;
    remaining -= res.nodes;
    if (remaining < 0) remaining = 0;
  }
  let salt = 0;
  while (remaining > 5000) {
    const unsolved = order.filter((i) => results[i] && !results[i].solved);
    if (unsolved.length === 0) break;
    unsolved.sort(
      (a, b) =>
        results[a].bestCost - results[b].bestCost || areas[a] - areas[b] || a - b,
    );
    const i = unsolved[0];
    const grant = Math.min(remaining, 50000);
    salt++;
    const res = solve(puzzles[i], grant, salt);
    remaining -= res.nodes;
    if (remaining < 0) remaining = 0;
    if (res.solved || res.bestCost < results[i].bestCost) results[i] = res;
    if (res.nodes === 0) break;
  }
  // Any puzzle never attempted (budget exhausted in pass 1) still needs
  // a format-valid answer: solve with a token budget so the fallback
  // grid is at least propagation-determined where possible.
  for (let i = 0; i < puzzles.length; i++) {
    if (!results[i]) results[i] = solve(puzzles[i], 200, 0);
  }
  return results;
}

export const DEFAULT_TOTAL_NODE_BUDGET = 300_000;
