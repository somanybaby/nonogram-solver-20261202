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
  seedAssign?: Uint8Array,
  seedLogits?: Float64Array,
  baseGrid?: Uint8Array,
): LsOutcome {
  const { R, C } = ctx;
  const rand = mulberry32((puzzleSeed(p) ^ Math.imul(salt + 1, 0x9e3779b9)) >>> 0);
  const effRoot = new Uint8Array(rootGrid);
  if (baseGrid) {
    for (let i = 0; i < effRoot.length; i++) {
      if (baseGrid[i] !== UNKNOWN) effRoot[i] = baseGrid[i];
    }
  }
  const fixed = new Uint8Array(R * C);
  for (let i = 0; i < effRoot.length; i++) {
    if (effRoot[i] !== UNKNOWN) fixed[i] = 1;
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

  // Scratch active-state lists for buildTables (shared, rebuilt per call).
  let maxS = 0;
  for (let li = 0; li < totalLines; li++) {
    const s = machineOf(li).nStates;
    if (s > maxS) maxS = s;
  }
  const actT = new Int32Array((Math.max(R, C) + 1) * maxS);
  const cntT = new Int32Array(Math.max(R, C) + 1);

  const buildTables = (li: number): void => {
    const m = machineOf(li);
    const S = m.nStates;
    const n = lineLen(li);
    const F = costF[li];
    const B = costB[li];
    const nE = m.nextEmpty;
    const nF = m.nextFilled;
    const acc = m.accept;
    const isRow = li < R;
    const rowBase = li * C;
    const colIdx = li - R;
    F.fill(INF_COST);
    B.fill(INF_COST);
    F[m.start] = 0;
    cntT[0] = 1;
    actT[0] = m.start;
    for (let i = 0; i < n; i++) {
      const pos = isRow ? rowBase + i : i * C + colIdx;
      const a = assign[pos];
      const fx = fixed[pos] === 1;
      const allowE = !(fx && a === 1);
      const allowF = !(fx && a === 0);
      const cE = a === 1 ? 1 : 0;
      const cF = a === 0 ? 1 : 0;
      const baseF = i * S;
      const nextF = (i + 1) * S;
      const actBase = i * maxS;
      const nextActBase = (i + 1) * maxS;
      let nc = 0;
      for (let ai = 0; ai < cntT[i]; ai++) {
        const s = actT[actBase + ai];
        const cur = F[baseF + s];
        if (allowE) {
          const t = nE[s];
          if (t >= 0) {
            const c = cur + cE;
            if (c < F[nextF + t]) {
              if (F[nextF + t] >= INF_COST) actT[nextActBase + nc++] = t;
              F[nextF + t] = c;
            }
          }
        }
        if (allowF) {
          const t = nF[s];
          if (t >= 0) {
            const c = cur + cF;
            if (c < F[nextF + t]) {
              if (F[nextF + t] >= INF_COST) actT[nextActBase + nc++] = t;
              F[nextF + t] = c;
            }
          }
        }
      }
      cntT[i + 1] = nc;
    }
    const lastB = n * S;
    const lastActBase = n * maxS;
    for (let ai = 0; ai < cntT[n]; ai++) {
      const s = actT[lastActBase + ai];
      if (acc[s]) B[lastB + s] = 0;
    }
    for (let i = n - 1; i >= 0; i--) {
      const pos = isRow ? rowBase + i : i * C + colIdx;
      const a = assign[pos];
      const fx = fixed[pos] === 1;
      const allowE = !(fx && a === 1);
      const allowF = !(fx && a === 0);
      const cE = a === 1 ? 1 : 0;
      const cF = a === 0 ? 1 : 0;
      const baseB = i * S;
      const nextB = (i + 1) * S;
      const actBase = i * maxS;
      for (let ai = 0; ai < cntT[i]; ai++) {
        const s = actT[actBase + ai];
        let best = INF_COST;
        if (allowE) {
          const t = nE[s];
          if (t >= 0) {
            const bv = B[nextB + t];
            if (bv < INF_COST) {
              const c = bv + cE;
              if (c < best) best = c;
            }
          }
        }
        if (allowF) {
          const t = nF[s];
          if (t >= 0) {
            const bv = B[nextB + t];
            if (bv < INF_COST) {
              const c = bv + cF;
              if (c < best) best = c;
            }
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
      view[i] = fixed[pos] ? effRoot[pos] : UNKNOWN;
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
  let seedUsed = false;
  const initAssign = (): void => {
    if (seedAssign && !seedUsed) {
      seedUsed = true;
      assign.set(seedAssign);
      restarts++;
      total = 0;
      for (let li = 0; li < totalLines; li++) {
        buildTables(li);
        total += costs[li];
      }
      return;
    }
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
  const repairLine = (li: number, noise = 0.6, wts?: Float64Array): number => {
    const m = machineOf(li);
    const S = m.nStates;
    const n = lineLen(li);
    const w0 = new Float64Array(n);
    const w1 = new Float64Array(n);
    for (let i = 0; i < n; i++) {
      const perp = li < R ? R + i : i;
      const perpPos = li < R ? li : li - R;
      const wgt = wts ? wts[perp] : 1;
      w0[i] = wgt * (forcedCost(perp, perpPos, 0) - costs[perp]) + rand() * noise;
      w1[i] = wgt * (forcedCost(perp, perpPos, 1) - costs[perp]) + rand() * noise;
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
  // ---- BP machinery (shared by modes 6 and 10) ----
    const rowMsg = new Float64Array(R * C); // P(x=1) from row factor
    const colMsg = new Float64Array(R * C); // P(x=1) from column factor
    const maxN = Math.max(R, C);
    const F = new Float64Array((maxN + 1) * 512);
    const B = new Float64Array((maxN + 1) * 512);
    const w1buf = new Float64Array(maxN);
    const bpFixed = new Uint8Array(R * C);
    const priorLogit = new Float64Array(R * C);
    let usePrior = false;
    const belief = new Float64Array(R * C);
    const lineDirty = new Uint8Array(totalLines);
    const votes1 = new Int32Array(R * C); // cross-restart consensus votes
    let voteN = 0;
    // Update messages of one line factor. Returns max message change,
    // or -1 on contradiction (zero-mass line under fixed cells).
    // Active-state lists keep the DP off unreachable states and avoid
    // full-array zeroing.
    const actFlat = new Int32Array((maxN + 1) * 512);
    const actCnt = new Int32Array(maxN + 1);
    const seenStamp = new Int32Array(512);
    let stampGen = 0;
    const updateLine = (li: number): number => {
      const m = machineOf(li);
      const S = m.nStates;
      const n = lineLen(li);
      const isRow = li < R;
      for (let i = 0; i < n; i++) {
        const pos = posOf(li, i);
        if (bpFixed[pos] !== UNKNOWN) {
          w1buf[i] = bpFixed[pos] === FILLED ? 1 : 0;
        } else if (usePrior) {
          const om1 = isRow ? colMsg[pos] : rowMsg[pos];
          const e = Math.exp(priorLogit[pos]);
          const num = om1 * e;
          w1buf[i] = num / (num + (1 - om1));
        } else {
          w1buf[i] = isRow ? colMsg[pos] : rowMsg[pos];
        }
      }
      stampGen++;
      actCnt[0] = 1;
      actFlat[0] = m.start;
      F[m.start] = 1;
      let contradiction = false;
      for (let i = 0; i < n && !contradiction; i++) {
        const wi = w1buf[i];
        const base = i * S;
        const nextBase = (i + 1) * S;
        const actBase = (i + 1) * 512;
        let cnt = 0;
        const stamp = stampGen * 1024 + i + 1;
        for (let ai = 0; ai < actCnt[i]; ai++) {
          const s = actFlat[i * 512 + ai];
          const cur = F[base + s];
          if (cur === 0) continue;
          const te = m.nextEmpty[s];
          if (te >= 0) {
            if (seenStamp[te] !== stamp) {
              seenStamp[te] = stamp;
              actFlat[actBase + cnt++] = te;
            }
            F[nextBase + te] += cur * (1 - wi);
          }
          const tf = m.nextFilled[s];
          if (tf >= 0) {
            if (seenStamp[tf] !== stamp) {
              seenStamp[tf] = stamp;
              actFlat[actBase + cnt++] = tf;
            }
            F[nextBase + tf] += cur * wi;
          }
        }
        actCnt[i + 1] = cnt;
        let sum = 0;
        for (let ai = 0; ai < cnt; ai++) sum += F[nextBase + actFlat[actBase + ai]];
        if (sum === 0) {
          contradiction = true;
          break;
        }
        for (let ai = 0; ai < cnt; ai++) F[nextBase + actFlat[actBase + ai]] /= sum;
      }
      let maxChange = 0;
      if (!contradiction) {
        for (let ai = 0; ai < actCnt[n]; ai++) {
          const s = actFlat[n * 512 + ai];
          B[n * S + s] = m.accept[s] ? 1 : 0;
        }
        for (let i = n - 1; i >= 0 && !contradiction; i--) {
          const wi = w1buf[i];
          const base = i * S;
          const nextBase = (i + 1) * S;
          let sum = 0;
          for (let ai = 0; ai < actCnt[i]; ai++) {
            const s = actFlat[i * 512 + ai];
            let v = 0;
            const te = m.nextEmpty[s];
            if (te >= 0) v += (1 - wi) * B[nextBase + te];
            const tf = m.nextFilled[s];
            if (tf >= 0) v += wi * B[nextBase + tf];
            B[base + s] = v;
            sum += v;
          }
          if (sum === 0) {
            contradiction = true;
            break;
          }
          for (let ai = 0; ai < actCnt[i]; ai++) B[base + actFlat[i * 512 + ai]] /= sum;
        }
      }
      if (!contradiction) {
        for (let i = 0; i < n; i++) {
          const pos = posOf(li, i);
          if (bpFixed[pos] !== UNKNOWN) continue;
          let m0 = 0;
          let m1 = 0;
          const base = i * S;
          const nextBase = (i + 1) * S;
          for (let ai = 0; ai < actCnt[i]; ai++) {
            const s = actFlat[i * 512 + ai];
            const f = F[base + s];
            if (f === 0) continue;
            const te = m.nextEmpty[s];
            if (te >= 0) m0 += f * B[nextBase + te];
            const tf = m.nextFilled[s];
            if (tf >= 0) m1 += f * B[nextBase + tf];
          }
          const tot = m0 + m1;
          if (tot === 0) {
            contradiction = true;
            break;
          }
          const msg = m1 / tot;
          const old = isRow ? rowMsg[pos] : colMsg[pos];
          const damped = 0.5 * old + 0.5 * msg;
          const change = Math.abs(damped - old);
          if (change > maxChange) maxChange = change;
          if (change > 1e-3) {
            if (isRow) rowMsg[pos] = damped;
            else colMsg[pos] = damped;
            lineDirty[isRow ? R + i : i] = 1;
          }
        }
      }
      // Reset DP entries written above.
      for (let i = 0; i <= n; i++) {
        const base = i * S;
        for (let ai = 0; ai < actCnt[i]; ai++) {
          const s = actFlat[i * 512 + ai];
          F[base + s] = 0;
          B[base + s] = 0;
        }
        actCnt[i] = 0;
      }
      return contradiction ? -1 : maxChange;
    };
    let bpLimit = stepBudget;
    const runBp = (maxSweeps = 200): boolean => {
      // Returns false on contradiction.
      for (let sweep = 0; sweep < maxSweeps; sweep++) {
        let anyDirty = false;
        const order: number[] = [];
        for (let li = 0; li < totalLines; li++) if (lineDirty[li]) order.push(li);
        for (let i = order.length - 1; i > 0; i--) {
          const j = Math.floor(rand() * (i + 1));
          const tmp = order[i];
          order[i] = order[j];
          order[j] = tmp;
        }
        for (const li of order) {
          if (!lineDirty[li]) continue;
          anyDirty = true;
          lineDirty[li] = 0;
          if (updateLine(li) < 0) return false;
          steps++;
          ctx.nodes++;
          if (steps >= bpLimit) return true;
        }
        if (!anyDirty) return true;
      }
      return true;
    };
    const markDirtyFromChanges = (before: Uint8Array): void => {
      for (let pos = 0; pos < R * C; pos++) {
        if (bpFixed[pos] !== before[pos]) {
          lineDirty[Math.floor(pos / C)] = 1;
          lineDirty[R + (pos % C)] = 1;
        }
      }
    };
    // BP-guided exact DFS: propagate, run warm BP, branch on the
    // most-biased unknown cell (belief direction first). Returns the
    // solved grid, or null with `exhausted` distinguishing proof of
    // unsat from cap exhaustion.
    let bpDfsExhausted = false;
    const bpDfs = (capSteps: number): Uint8Array | null => {
      const startSteps = steps;
      const savedLimit = bpLimit;
      bpLimit = startSteps + capSteps;
      bpDfsExhausted = true;
      const rec = (
        grid: Uint8Array,
        parent: Uint8Array,
        msgR: Float64Array,
        msgC: Float64Array,
        seeds: number[],
        depth = 0,
      ): Uint8Array | null => {
        if (steps - startSteps >= capSteps) {
          bpDfsExhausted = false;
          return null;
        }
        steps++;
        ctx.nodes++;
        const g = new Uint8Array(grid);
        if (!propagate(ctx, g, seeds)) return null;
        if (countDetermined(g) === R * C) return g;
        bpFixed.set(g);
        rowMsg.set(msgR);
        colMsg.set(msgC);
        markDirtyFromChanges(parent);
        if (!runBp(14)) return null;
        let bestPos = -1;
        let bestBias = -1;
        let bestVal = FILLED;
        for (let pos = 0; pos < R * C; pos++) {
          if (g[pos] !== UNKNOWN) continue;
          const a = rowMsg[pos] * colMsg[pos];
          const b = (1 - rowMsg[pos]) * (1 - colMsg[pos]);
          const bel = a + b === 0 ? 0.5 : a / (a + b);
          const bias = Math.abs(bel - 0.5);
          if (bias > bestBias) {
            bestBias = bias;
            bestPos = pos;
            bestVal = bel > 0.5 ? FILLED : EMPTY;
          }
        }
        if (bestPos < 0) return g;
        const mR = new Float64Array(rowMsg);
        const mC = new Float64Array(colMsg);
        const r = Math.floor(bestPos / C);
        const c = bestPos % C;
        for (const v of [bestVal, bestVal === FILLED ? EMPTY : FILLED]) {
          const g2 = new Uint8Array(g);
          g2[bestPos] = v;
          const res = rec(g2, g, mR, mC, [r, R + c], depth + 1);
          if (res) return res;
          if (steps - startSteps >= capSteps) {
            bpDfsExhausted = false;
            return null;
          }
        }
        return null;
      };
      const res = rec(
        new Uint8Array(bpFixed),
        new Uint8Array(bpFixed),
        new Float64Array(rowMsg),
        new Float64Array(colMsg),
        allSeeds(ctx),
      );
      bpLimit = savedLimit;
      return res;
    };

  // ---- Mode 6: belief-propagation guided decimation with backtracking ----
  // Factor graph: cells are variables, each row/column line automaton
  // is a factor; every cell sits in exactly two factors, so messages
  // alternate row<->column. Line factor marginals come from a
  // sum-product forward-backward DP over the line machine. BP runs with
  // dirty-line scheduling (a line re-updates only when an incoming
  // message moved). Decimation fixes batches of the most biased cells
  // as decisions on a stack; contradiction backtracks to the latest
  // unflipped decision and flips its first cell (BP-guided DPLL), with
  // messages kept warm. A DFS finish closes the remainder.
  if (mode === 6 || mode === 14) {
    interface Decision {
      snapshot: Uint8Array; // bpFixed before this decision
      firstPos: number;
      firstVal: number;
      flipped: boolean;
    }
    let solvedGrid: Uint8Array | null = null;
    let restarts6 = 0;
    while (!solvedGrid && steps < stepBudget) {
      restarts6++;
      bpFixed.set(effRoot);
      const noiseAmp = 0.04 + (restarts6 % 4) * 0.03;
      for (let i = 0; i < R * C; i++) {
        const noise = (rand() - 0.5) * noiseAmp;
        rowMsg[i] = 0.5 + noise;
        colMsg[i] = 0.5 - noise;
      }
      lineDirty.fill(1);
      bpLimit = Math.min(
        stepBudget,
        steps + Math.max(25000, Math.floor(stepBudget * (restarts6 <= 1 ? 0.75 : 0.4))),
      );
      const stack: Decision[] = [];
      let contradiction = false;
      let guard = 0;
      let dfsTimeouts = 0;
      while (!solvedGrid && steps < bpLimit) {
        guard++;
        if (guard > 4000) break;
        if (contradiction) {
          // Backtrack to latest unflipped decision.
          let restored = false;
          while (stack.length > 0) {
            const d = stack[stack.length - 1];
            if (!d.flipped) {
              d.flipped = true;
              const beforeFlip = new Uint8Array(bpFixed);
              bpFixed.set(d.snapshot);
              bpFixed[d.firstPos] = d.firstVal === FILLED ? EMPTY : FILLED;
              if (propagate(ctx, bpFixed, allSeeds(ctx))) {
                restored = true;
              }
              markDirtyFromChanges(beforeFlip);
              break;
            }
            stack.pop();
          }
          contradiction = false;
          if (!restored) {
            if (stack.length === 0) break; // restart with new noise
            continue;
          }
          if (countDetermined(bpFixed) === R * C) {
            solvedGrid = new Uint8Array(bpFixed);
            break;
          }
          continue;
        }
        if (!runBp()) {
          contradiction = true;
          continue;
        }
        // Beliefs.
        let unknownCount = 0;
        const cand: { pos: number; bias: number }[] = [];
        for (let pos = 0; pos < R * C; pos++) {
          if (bpFixed[pos] !== UNKNOWN) continue;
          unknownCount++;
          const a = rowMsg[pos] * colMsg[pos];
          const b = (1 - rowMsg[pos]) * (1 - colMsg[pos]);
          const bel = a + b === 0 ? 0.5 : a / (a + b);
          belief[pos] = bel;
          cand.push({ pos, bias: Math.abs(bel - 0.5) });
        }
        if (unknownCount === 0) {
          solvedGrid = new Uint8Array(bpFixed);
          break;
        }
        cand.sort((x, y) => y.bias - x.bias || x.pos - y.pos);
        const remainingFrac = unknownCount / (R * C);
        // Exact finish when very few cells remain.
        if (unknownCount <= 90) {
          const cap = Math.min(25000, Math.max(2000, stepBudget - steps));
          const savedBudget = ctx.nodeBudget;
          const startNodes = ctx.nodes;
          ctx.nodeBudget = startNodes + cap;
          ctx.attempt = salt + stack.length;
          const res = search(ctx, new Uint8Array(bpFixed), allSeeds(ctx));
          ctx.nodeBudget = savedBudget;
          steps += ctx.nodes - startNodes;
          if (res) {
            solvedGrid = res;
            break;
          }
          if (ctx.nodes - startNodes < cap) {
            contradiction = true;
            continue;
          }
          const cd = cand[0];
          const snapshot = new Uint8Array(bpFixed);
          bpFixed[cd.pos] = belief[cd.pos] > 0.5 ? FILLED : EMPTY;
          stack.push({ snapshot, firstPos: cd.pos, firstVal: bpFixed[cd.pos], flipped: false });
          if (!propagate(ctx, bpFixed, allSeeds(ctx))) contradiction = true;
          markDirtyFromChanges(snapshot);
          continue;
        }
        // BP-guided DFS finish once few cells remain and BP is unsure;
        // confident beliefs keep decimating in batches instead.
        if (remainingFrac < 0.4 && cand[0].bias < 0.35) {
          const res = bpDfs(Math.min(35000, Math.max(1000, bpLimit - steps)));
          if (res) {
            solvedGrid = res;
            break;
          }
          if (bpDfsExhausted) {
            contradiction = true;
            continue;
          }
          // Cap hit: single-cell decision, then decimation continues.
          const cd = cand[0];
          const snapshot = new Uint8Array(bpFixed);
          bpFixed[cd.pos] = belief[cd.pos] > 0.5 ? FILLED : EMPTY;
          stack.push({ snapshot, firstPos: cd.pos, firstVal: bpFixed[cd.pos], flipped: false });
          if (!propagate(ctx, bpFixed, allSeeds(ctx))) contradiction = true;
          markDirtyFromChanges(snapshot);
          continue;
        }
        // Decimation batch decision.
        const maxBatch = Math.max(1, Math.floor(R * C * 0.04));
        const snapshot = new Uint8Array(bpFixed);
        let firstPos = -1;
        let firstVal = 0;
        let fixedNow = 0;
        const biasThresh = 0.4 + (restarts6 % 3) * 0.03;
        for (const cd of cand) {
          if (fixedNow >= maxBatch) break;
          if (cd.bias < biasThresh && fixedNow >= 1) break;
          const v = belief[cd.pos] > 0.5 ? FILLED : EMPTY;
          bpFixed[cd.pos] = v;
          if (firstPos < 0) {
            firstPos = cd.pos;
            firstVal = v;
          }
          fixedNow++;
        }
        stack.push({ snapshot, firstPos, firstVal, flipped: false });
        if (!propagate(ctx, bpFixed, allSeeds(ctx))) {
          contradiction = true;
          continue;
        }
        if (countDetermined(bpFixed) === R * C) {
          solvedGrid = new Uint8Array(bpFixed);
          break;
        }
        markDirtyFromChanges(snapshot);
      }
      if (solvedGrid) break;
      // Per-restart fallback: BP rounding + repair sweeps gives a
      // low-cost assignment; polish it with exact free-set DFS
      // (free the k highest-cost lines, grow k on unsat/timeout).
      const rebuildAll6 = (): void => {
        total = 0;
        for (let li = 0; li < totalLines; li++) {
          buildTables(li);
          total += costs[li];
        }
      };
      for (let pos = 0; pos < R * C; pos++) {
        if (bpFixed[pos] !== UNKNOWN) {
          assign[pos] = bpFixed[pos] === FILLED ? 1 : 0;
        } else {
          const a = rowMsg[pos] * colMsg[pos];
          const b = (1 - rowMsg[pos]) * (1 - colMsg[pos]);
          assign[pos] = a >= b ? 1 : 0;
        }
      }
      rebuildAll6();
      for (let sweep = 0; sweep < 3 && total > 0; sweep++) {
        for (let r = 0; r < R; r++) if (costs[r] > 0) repairLine(r, 0.1);
        for (let c = 0; c < C; c++) if (costs[R + c] > 0) repairLine(R + c, 0.1);
      }
      if (total < bestTotal) {
        bestTotal = total;
        bestAssign = new Uint8Array(assign);
      }
      voteN++;
      for (let pos = 0; pos < R * C; pos++) if (assign[pos] === 1) votes1[pos]++;
      const polishEnd = Math.min(stepBudget, steps + (bestTotal <= 30 ? 45000 : bestTotal <= 40 ? 18000 : 10000));
      if (bestTotal > 0 && bestTotal <= 16 && steps < polishEnd) {
        // Flip-DFS: exact search over flip combinations. Branch on a
        // violated line's candidate flips (cached per line version);
        // a cell flips at most once per path.
        assign.set(bestAssign);
        rebuildAll6();
        const startTotal = total;
        let flipCalls = 0;
        const lineVer = new Int32Array(totalLines);
        const candCache: { ver: number; flips: { pos: number; d: number }[] }[] = [];
        for (let li = 0; li < totalLines; li++) candCache.push({ ver: -1, flips: [] });
        const getCands = (li: number): { pos: number; d: number }[] => {
          const cache = candCache[li];
          if (cache.ver === lineVer[li]) return cache.flips;
          const flips: { pos: number; d: number }[] = [];
          const n = lineLen(li);
          for (let i = 0; i < n; i++) {
            const pos = posOf(li, i);
            if (fixed[pos]) continue;
            const v = 1 - assign[pos];
            const ld = forcedCost(li, i, v) - costs[li];
            const d = flipDelta(Math.floor(pos / C), pos % C);
            if (ld <= 0 || (ld === 1 && d <= 1)) flips.push({ pos, d });
          }
          flips.sort((a, b) => a.d - b.d || a.pos - b.pos);
          cache.ver = lineVer[li];
          cache.flips = flips;
          return flips;
        };
        const flippedSet = new Set<number>();
        const flipDfs = (depth: number): boolean => {
          if (total === 0) return true;
          if (depth >= 12 || steps >= polishEnd || flipCalls > 80000) return false;
          flipCalls++;
          steps += 3;
          ctx.nodes += 3;
          let pickLi = -1;
          let pickFlips: { pos: number; d: number }[] = [];
          for (let li = 0; li < totalLines; li++) {
            if (costs[li] <= 0) continue;
            const flips = getCands(li).filter((f) => !flippedSet.has(f.pos));
            if (flips.length === 0) continue;
            if (pickLi < 0 || flips.length < pickFlips.length) {
              pickLi = li;
              pickFlips = flips;
              if (flips.length <= 2) break;
            }
          }
          if (pickLi < 0) return false;
          for (const fl of pickFlips) {
            const r = Math.floor(fl.pos / C);
            const c = fl.pos % C;
            applyFlip(r, c);
            lineVer[r]++;
            lineVer[R + c]++;
            flippedSet.add(fl.pos);
            if (total <= startTotal + 3 && flipDfs(depth + 1)) return true;
            flippedSet.delete(fl.pos);
            applyFlip(r, c);
            lineVer[r]++;
            lineVer[R + c]++;
            if (steps >= polishEnd || flipCalls > 80000) return false;
          }
          return false;
        };
        if (flipDfs(0)) {
          bestTotal = 0;
          bestAssign = new Uint8Array(assign);
          const g = new Uint8Array(R * C);
          for (let i = 0; i < R * C; i++) g[i] = bestAssign[i] === 1 ? FILLED : EMPTY;
          solvedGrid = g;
        }
      }
      if (!solvedGrid && bestTotal > 0 && bestTotal <= 30 && steps < polishEnd) {
        // Endgame: free the violated lines of the best assignment and
        // solve exactly; grow the free set on unsat/timeout.
        assign.set(bestAssign);
        rebuildAll6();
        const violated: number[] = [];
        for (let li = 0; li < totalLines; li++) if (costs[li] > 0) violated.push(li);
        const lineOrderE: number[] = [];
        for (let li = 0; li < totalLines; li++) lineOrderE.push(li);
        lineOrderE.sort((a, b) => costs[b] - costs[a] || a - b);
        const ks = [violated.length, violated.length + 6, 16, 24, 36, 52];
        for (const k of ks) {
          if (solvedGrid || steps >= polishEnd) break;
          const freeSet = new Set(lineOrderE.slice(0, Math.max(k, violated.length)));
          const grid = new Uint8Array(R * C);
          for (let pos = 0; pos < R * C; pos++) {
            grid[pos] = bestAssign[pos] === 1 ? FILLED : EMPTY;
          }
          for (const li of freeSet) {
            const n = lineLen(li);
            for (let i = 0; i < n; i++) {
              const pos = posOf(li, i);
              if (!fixed[pos]) grid[pos] = UNKNOWN;
            }
          }
          const cap = Math.min(30000, Math.max(1000, polishEnd - steps));
          const savedBudget = ctx.nodeBudget;
          const startNodes = ctx.nodes;
          ctx.nodeBudget = startNodes + cap;
          ctx.attempt = salt + restarts6 * 11 + k;
          const res = search(ctx, grid, allSeeds(ctx));
          ctx.nodeBudget = savedBudget;
          steps += ctx.nodes - startNodes;
          if (res) {
            solvedGrid = res;
            break;
          }
        }
      }
      if (!solvedGrid && bestTotal > 0 && bestTotal <= 200 && steps < polishEnd) {
        // LS descent polish from the BP assignment: steepest flips in
        // violated lines + exact repairs, with kicks on stagnation.
        const lsPolish = (stepCap: number): void => {
          assign.set(bestAssign);
          rebuildAll6();
          let stagnate = 0;
          let kicks = 0;
          while (total > 0 && steps < stepCap && kicks <= 6) {
            let bestPos = -1;
            let bestDelta = Infinity;
            let ties = 0;
            for (let li = 0; li < totalLines; li++) {
              if (costs[li] <= 0) continue;
              const n = lineLen(li);
              for (let i = 0; i < n; i++) {
                const pos = posOf(li, i);
                if (fixed[pos]) continue;
                const d = flipDelta(Math.floor(pos / C), pos % C);
                if (d < bestDelta) {
                  bestDelta = d;
                  bestPos = pos;
                  ties = 1;
                } else if (d === bestDelta) {
                  ties++;
                  if (rand() < 1 / ties) bestPos = pos;
                }
              }
            }
            steps++;
            ctx.nodes++;
            if (bestPos >= 0 && bestDelta < 0) {
              applyFlip(Math.floor(bestPos / C), bestPos % C);
            } else {
              let worstLi = -1;
              let worstCost = 0;
              for (let li = 0; li < totalLines; li++) {
                if (costs[li] > worstCost) {
                  worstCost = costs[li];
                  worstLi = li;
                }
              }
              if (worstLi < 0) break;
              repairLine(worstLi, 0.25);
              steps += 8;
              ctx.nodes += 8;
            }
            if (total < bestTotal) {
              bestTotal = total;
              bestAssign = new Uint8Array(assign);
              stagnate = 0;
            } else {
              stagnate++;
            }
            if (stagnate >= 700 && total > 0) {
              kicks++;
              stagnate = 0;
              assign.set(bestAssign);
              rebuildAll6();
              for (let r = 0; r < R; r++) if (costs[r] > 0) { repairLine(r, 1.1); steps += 8; ctx.nodes += 8; }
              for (let c = 0; c < C; c++) if (costs[R + c] > 0) { repairLine(R + c, 1.1); steps += 8; ctx.nodes += 8; }
              const flips = 3 + Math.floor(rand() * 8);
              for (let f = 0; f < flips; f++) {
                const pos = Math.floor(rand() * assign.length);
                if (!fixed[pos]) applyFlip(Math.floor(pos / C), pos % C);
              }
              if (total < bestTotal) {
                bestTotal = total;
                bestAssign = new Uint8Array(assign);
              }
            }
          }
          if (total === 0) {
            bestTotal = 0;
            bestAssign = new Uint8Array(assign);
          }
        };
        if (bestTotal > 0 && steps < polishEnd) {
          // Fixed-LS: hold BP-decimated cells fixed, descend on the
          // rest; then progressively unfix violated lines.
          const savedFixed = new Uint8Array(fixed);
          for (let pos = 0; pos < R * C; pos++) {
            if (bpFixed[pos] !== UNKNOWN) fixed[pos] = 1;
          }
          lsPolish(Math.min(polishEnd, steps + 5000));
          for (const k of [8, 16, 24, 32, 48]) {
            if (bestTotal === 0 || steps >= polishEnd) break;
            assign.set(bestAssign);
            rebuildAll6();
            const order: number[] = [];
            for (let li = 0; li < totalLines; li++) if (costs[li] > 0) order.push(li);
            order.sort((a, b) => costs[b] - costs[a] || a - b);
            for (const li of order.slice(0, k)) {
              const n = lineLen(li);
              for (let i = 0; i < n; i++) fixed[posOf(li, i)] = savedFixed[posOf(li, i)];
            }
            lsPolish(Math.min(polishEnd, steps + 4000));
          }
          fixed.set(savedFixed);
        }
        if (bestTotal > 0 && steps < polishEnd) {
          lsPolish(polishEnd);
        }
        if (bestTotal > 0 && steps < polishEnd) {
          // SA polish seeded at the best assignment, BP-decimated
          // cells held fixed: traverses barriers descent cannot.
          const savedFixed2 = new Uint8Array(fixed);
          for (let pos = 0; pos < R * C; pos++) {
            if (bpFixed[pos] !== UNKNOWN) fixed[pos] = 1;
          }
          assign.set(bestAssign);
          rebuildAll6();
          const saStart = steps;
          const saCap = polishEnd;
          let sinceImp = 0;
          while (total > 0 && steps < saCap) {
            const frac = (steps - saStart) / Math.max(1, saCap - saStart);
            const T = 1.4 * Math.pow(0.04 / 1.4, frac);
            const mv = rand();
            if (mv < 0.1) {
              let worstLi = -1;
              let worstCost = 0;
              for (let li = 0; li < totalLines; li++) {
                if (costs[li] > worstCost) {
                  worstCost = costs[li];
                  worstLi = li;
                }
              }
              if (worstLi < 0) break;
              repairLine(worstLi, 0.3);
              steps += 8;
              ctx.nodes += 8;
            } else if (mv < 0.4) {
              let sum = 0;
              for (let li = 0; li < totalLines; li++) sum += costs[li];
              if (sum <= 0) break;
              let x = rand() * sum;
              let li = -1;
              for (let k = 0; k < totalLines; k++) {
                x -= costs[k];
                if (x <= 0 && costs[k] > 0) { li = k; break; }
              }
              if (li < 0) continue;
              const n = lineLen(li);
              const a0 = Math.floor(rand() * n);
              const len = 2 + Math.floor(rand() * rand() * 14);
              const before = total;
              const flipped: number[] = [];
              for (let i = a0; i < Math.min(n, a0 + len); i++) {
                const pos = posOf(li, i);
                if (fixed[pos]) continue;
                applyFlip(Math.floor(pos / C), pos % C);
                flipped.push(pos);
                steps++;
                ctx.nodes++;
              }
              if (flipped.length === 0) continue;
              const delta = total - before;
              if (delta > 0 && rand() >= Math.exp(-delta / T)) {
                for (const pos of flipped) {
                  applyFlip(Math.floor(pos / C), pos % C);
                  steps++;
                  ctx.nodes++;
                }
              }
            } else {
              const pos = Math.floor(rand() * assign.length);
              if (fixed[pos]) continue;
              const r = Math.floor(pos / C);
              const c = pos % C;
              if (costs[r] === 0 && costs[R + c] === 0 && rand() < 0.8) continue;
              const delta = flipDelta(r, c);
              steps++;
              ctx.nodes++;
              if (delta <= 0 || rand() < Math.exp(-delta / T)) applyFlip(r, c);
            }
            if (total < bestTotal) {
              bestTotal = total;
              bestAssign = new Uint8Array(assign);
              sinceImp = 0;
            } else {
              sinceImp++;
            }
            if (sinceImp >= 6000 && total > 0) {
              assign.set(bestAssign);
              rebuildAll6();
              sinceImp = 0;
            }
          }
          if (total === 0) {
            bestTotal = 0;
            bestAssign = new Uint8Array(assign);
            const g = new Uint8Array(R * C);
            for (let i = 0; i < R * C; i++) g[i] = bestAssign[i] === 1 ? FILLED : EMPTY;
            solvedGrid = g;
          }
          fixed.set(savedFixed2);
        }
        if (bestTotal === 0) {
          const g = new Uint8Array(R * C);
          for (let i = 0; i < R * C; i++) g[i] = bestAssign[i] === 1 ? FILLED : EMPTY;
          solvedGrid = g;
        }
      }
      if (!solvedGrid && bestTotal > 0 && bestTotal <= 160 && steps < polishEnd) {
        assign.set(bestAssign);
        rebuildAll6();
        const lineOrder: number[] = [];
        for (let li = 0; li < totalLines; li++) lineOrder.push(li);
        lineOrder.sort((a, b) => costs[b] - costs[a] || a - b);
        for (const k of [6, 12, 20, 32, 48]) {
          if (steps >= polishEnd || solvedGrid) break;
          const freeSet = new Set(lineOrder.slice(0, k));
          const grid = new Uint8Array(R * C);
          for (let pos = 0; pos < R * C; pos++) {
            grid[pos] = bestAssign[pos] === 1 ? FILLED : EMPTY;
          }
          for (const li of freeSet) {
            const n = lineLen(li);
            for (let i = 0; i < n; i++) {
              const pos = posOf(li, i);
              if (!fixed[pos]) grid[pos] = UNKNOWN;
            }
          }
          const cap = Math.min(3000 + k * 150, Math.max(500, polishEnd - steps));
          const savedBudget = ctx.nodeBudget;
          const startNodes = ctx.nodes;
          ctx.nodeBudget = startNodes + cap;
          ctx.attempt = salt + restarts6 * 7 + k;
          const res = search(ctx, grid, allSeeds(ctx));
          ctx.nodeBudget = savedBudget;
          steps += ctx.nodes - startNodes;
          if (res) {
            solvedGrid = res;
            break;
          }
        }
      }
      // Cross-restart consensus: cells every restart agreed on are
      // very likely correct; fix them and let DFS close the rest.
      if (!solvedGrid && voteN >= 3 && steps < Math.floor(stepBudget * 0.85)) {
        for (const slack of [0, 1, 2]) {
          if (solvedGrid || steps >= stepBudget) break;
          const grid = new Uint8Array(R * C);
          for (let pos = 0; pos < R * C; pos++) {
            if (fixed[pos]) {
              grid[pos] = rootGrid[pos];
            } else if (votes1[pos] >= voteN - slack) {
              grid[pos] = FILLED;
            } else if (votes1[pos] <= slack) {
              grid[pos] = EMPTY;
            } else {
              grid[pos] = UNKNOWN;
            }
          }
          if (R * C - countDetermined(grid) > R * C * 0.45) continue;
          if (countDetermined(grid) === R * C) {
            solvedGrid = grid;
            break;
          }
          const cap = Math.min(8000, Math.max(500, stepBudget - steps));
          const savedBudget = ctx.nodeBudget;
          const startNodes = ctx.nodes;
          ctx.nodeBudget = startNodes + cap;
          ctx.attempt = salt + restarts6 * 13 + slack;
          const res = search(ctx, grid, allSeeds(ctx));
          ctx.nodeBudget = savedBudget;
          steps += ctx.nodes - startNodes;
          if (res) solvedGrid = res;
        }
      }
      if (solvedGrid) break;
      if (restarts6 > 40) break;
    }
    if (solvedGrid) {
      for (let i = 0; i < R * C; i++) assign[i] = solvedGrid[i] === FILLED ? 1 : 0;
      total = 0;
      for (let li = 0; li < totalLines; li++) {
        buildTables(li);
        total += costs[li];
      }
      bestTotal = total;
      bestAssign = new Uint8Array(assign);
    } else {
      assign.set(bestAssign);
      total = 0;
      for (let li = 0; li < totalLines; li++) {
        buildTables(li);
        total += costs[li];
      }
    }
  }

  // ---- Mode 9: seeded endgame ----
  // From a low-cost seed assignment: flip-DFS (exact flip-combination
  // search), LS descent with kicks, and free-set exact DFS, looping
  // while the cost keeps dropping.
  if (mode === 9) {
    const rebuildAll9 = (): void => {
      total = 0;
      for (let li = 0; li < totalLines; li++) {
        buildTables(li);
        total += costs[li];
      }
    };
    const flipDfs9 = (stepCap: number): boolean => {
      assign.set(bestAssign);
      rebuildAll9();
      const startTotal = total;
      let calls = 0;
      const lineVer = new Int32Array(totalLines);
      const candCache: { ver: number; flips: { pos: number; d: number }[] }[] = [];
      for (let li = 0; li < totalLines; li++) candCache.push({ ver: -1, flips: [] });
      const getCands = (li: number): { pos: number; d: number }[] => {
        const cache = candCache[li];
        if (cache.ver === lineVer[li]) return cache.flips;
        const flips: { pos: number; d: number }[] = [];
        const n = lineLen(li);
        for (let i = 0; i < n; i++) {
          const pos = posOf(li, i);
          if (fixed[pos]) continue;
          const v = 1 - assign[pos];
          const d = flipDelta(Math.floor(pos / C), pos % C);
          if (d <= 2) flips.push({ pos, d });
        }
        flips.sort((a, b) => a.d - b.d || a.pos - b.pos);
        cache.ver = lineVer[li];
        cache.flips = flips;
        return flips;
      };
      const flippedSet = new Set<number>();
      const rec = (depth: number): boolean => {
        if (total === 0) return true;
        if (depth >= 16 || steps >= stepCap || calls > 80000) return false;
        calls++;
        steps += 3;
        ctx.nodes += 3;
        let pickLi = -1;
        let pickFlips: { pos: number; d: number }[] = [];
        for (let li = 0; li < totalLines; li++) {
          if (costs[li] <= 0) continue;
          const flips = getCands(li).filter((f) => !flippedSet.has(f.pos));
          if (flips.length === 0) continue;
          if (pickLi < 0 || flips.length < pickFlips.length) {
            pickLi = li;
            pickFlips = flips;
            if (flips.length <= 2) break;
          }
        }
        if (pickLi < 0) return false;
        for (const fl of pickFlips) {
          const r = Math.floor(fl.pos / C);
          const c = fl.pos % C;
          applyFlip(r, c);
          lineVer[r]++;
          lineVer[R + c]++;
          flippedSet.add(fl.pos);
          if (total <= startTotal + 6 && rec(depth + 1)) return true;
          flippedSet.delete(fl.pos);
          applyFlip(r, c);
          lineVer[r]++;
          lineVer[R + c]++;
          if (steps >= stepCap || calls > 80000) return false;
        }
        return false;
      };
      if (rec(0)) {
        bestTotal = 0;
        bestAssign = new Uint8Array(assign);
        return true;
      }
      return false;
    };
    const descent9 = (stepCap: number): void => {
      assign.set(bestAssign);
      rebuildAll9();
      let stagnate = 0;
      let kicks = 0;
      while (total > 0 && steps < stepCap && kicks <= 8) {
        let bestPos = -1;
        let bestDelta = Infinity;
        let ties = 0;
        for (let li = 0; li < totalLines; li++) {
          if (costs[li] <= 0) continue;
          const n = lineLen(li);
          for (let i = 0; i < n; i++) {
            const pos = posOf(li, i);
            if (fixed[pos]) continue;
            const d = flipDelta(Math.floor(pos / C), pos % C);
            if (d < bestDelta) {
              bestDelta = d;
              bestPos = pos;
              ties = 1;
            } else if (d === bestDelta) {
              ties++;
              if (rand() < 1 / ties) bestPos = pos;
            }
          }
        }
        steps++;
        ctx.nodes++;
        if (bestPos >= 0 && bestDelta < 0) {
          applyFlip(Math.floor(bestPos / C), bestPos % C);
        } else {
          let worstLi = -1;
          let worstCost = 0;
          for (let li = 0; li < totalLines; li++) {
            if (costs[li] > worstCost) {
              worstCost = costs[li];
              worstLi = li;
            }
          }
          if (worstLi < 0) break;
          repairLine(worstLi, 0.25);
          steps += 8;
          ctx.nodes += 8;
        }
        if (total < bestTotal) {
          bestTotal = total;
          bestAssign = new Uint8Array(assign);
          stagnate = 0;
        } else {
          stagnate++;
        }
        if (stagnate >= 600 && total > 0) {
          kicks++;
          stagnate = 0;
          assign.set(bestAssign);
          rebuildAll9();
          for (let r = 0; r < R; r++) if (costs[r] > 0) { repairLine(r, 1.1); steps += 8; ctx.nodes += 8; }
          for (let c = 0; c < C; c++) if (costs[R + c] > 0) { repairLine(R + c, 1.1); steps += 8; ctx.nodes += 8; }
          const flips = 3 + Math.floor(rand() * 8);
          for (let f = 0; f < flips; f++) {
            const pos = Math.floor(rand() * assign.length);
            if (!fixed[pos]) applyFlip(Math.floor(pos / C), pos % C);
          }
          if (total < bestTotal) {
            bestTotal = total;
            bestAssign = new Uint8Array(assign);
          }
        }
      }
      if (total === 0) {
        bestTotal = 0;
        bestAssign = new Uint8Array(assign);
      }
    };
    let prevBest = bestTotal;
    while (bestTotal > 0 && steps < stepBudget) {
      if (flipDfs9(Math.min(stepBudget, steps + 40000))) break;
      descent9(Math.min(stepBudget, steps + 8000));
      if (bestTotal === 0) break;
      if (bestTotal >= prevBest) {
        // Rectangle endgame: free the rectangle spanning violated
        // lines and their candidate perpendicular lines; exact DFS
        // with growing margins. More constrained than freeing whole
        // lines, so DFS closes patches line-freeing cannot.
        assign.set(bestAssign);
        rebuildAll9();
        const candRows = new Set<number>();
        const candCols = new Set<number>();
        for (let li = 0; li < totalLines; li++) {
          if (costs[li] <= 0) continue;
          const n = lineLen(li);
          for (let i = 0; i < n; i++) {
            const pos = posOf(li, i);
            if (fixed[pos]) continue;
            const v = 1 - assign[pos];
            const fc = forcedCost(li, i, v);
            if (fc <= costs[li]) {
              if (li < R) candCols.add(i);
              else candRows.add(i);
            }
          }
          if (li < R) candRows.add(li);
          else candCols.add(li - R);
        }
        if (candRows.size > 0 && candCols.size > 0) {
          const rMin0 = Math.min(...candRows);
          const rMax0 = Math.max(...candRows);
          const cMin0 = Math.min(...candCols);
          const cMax0 = Math.max(...candCols);
          let rectSolved = false;
          for (const margin of [3, 7, 12, 20, 30]) {
            if (steps >= stepBudget) break;
            const r0 = Math.max(0, rMin0 - margin);
            const r1 = Math.min(R - 1, rMax0 + margin);
            const c0 = Math.max(0, cMin0 - margin);
            const c1 = Math.min(C - 1, cMax0 + margin);
            const grid = new Uint8Array(R * C);
            for (let pos = 0; pos < R * C; pos++) {
              grid[pos] = bestAssign[pos] === 1 ? FILLED : EMPTY;
            }
            for (let r = r0; r <= r1; r++) {
              for (let c = c0; c <= c1; c++) {
                const pos = r * C + c;
                if (!fixed[pos]) grid[pos] = UNKNOWN;
              }
            }
            const cap = Math.min(35000, Math.max(500, stepBudget - steps));
            const startNodes = ctx.nodes;
            const out14 = localSearch(ctx, p, rootGrid, cap, salt + margin, 14, undefined, undefined, grid);
            steps += ctx.nodes - startNodes;
            const res = out14.grid;
            if (res) {
              for (let r = 0; r < R; r++) {
                for (let c = 0; c < C; c++) assign[r * C + c] = res[r][c] === "#" ? 1 : 0;
              }
              rebuildAll9();
              bestTotal = total;
              bestAssign = new Uint8Array(assign);
              rectSolved = true;
              break;
            }
          }
          if (rectSolved) break;
        }
        // Conflict-driven free-set DFS: free the violated lines, then
        // repeatedly free whichever line propagation proves infeasible
        // (or the tightest fixed lines after an unsat DFS), until the
        // exact DFS closes the grid.
        assign.set(bestAssign);
        rebuildAll9();
        const freeSet = new Set<number>();
        for (let li = 0; li < totalLines; li++) if (costs[li] > 0) freeSet.add(li);
        let solved9 = false;
        for (let iter = 0; iter < 28 && steps < stepBudget; iter++) {
          const grid = new Uint8Array(R * C);
          for (let pos = 0; pos < R * C; pos++) {
            grid[pos] = bestAssign[pos] === 1 ? FILLED : EMPTY;
          }
          for (const li of freeSet) {
            const n = lineLen(li);
            for (let i = 0; i < n; i++) {
              const pos = posOf(li, i);
              if (!fixed[pos]) grid[pos] = UNKNOWN;
            }
          }
          const g2 = new Uint8Array(grid);
          const okProp = propagate(ctx, g2, allSeeds(ctx));
          steps += 60;
          ctx.nodes += 60;
          if (okProp) {
            if (countDetermined(g2) === R * C) {
              for (let i = 0; i < R * C; i++) assign[i] = g2[i] === FILLED ? 1 : 0;
              rebuildAll9();
              bestTotal = total;
              bestAssign = new Uint8Array(assign);
              solved9 = true;
              break;
            }
            const cap = Math.min(45000, Math.max(500, stepBudget - steps));
            const savedBudget = ctx.nodeBudget;
            const startNodes = ctx.nodes;
            ctx.nodeBudget = startNodes + cap;
            ctx.attempt = salt + iter * 3;
            const res = search(ctx, g2, allSeeds(ctx));
            ctx.nodeBudget = savedBudget;
            steps += ctx.nodes - startNodes;
            if (res) {
              for (let i = 0; i < R * C; i++) assign[i] = res[i] === FILLED ? 1 : 0;
              rebuildAll9();
              bestTotal = total;
              bestAssign = new Uint8Array(assign);
              solved9 = true;
              break;
            }
            if (ctx.nodes - startNodes >= cap) break; // DFS timeout: give up
            // Unsat: free the tightest fixed lines (fewest placements).
            const tight: { li: number; count: number }[] = [];
            for (let li = 0; li < totalLines; li++) {
              if (freeSet.has(li)) continue;
              const entry = analyzeLineCached(ctx, g2, li);
              if (entry && entry.count >= 2) tight.push({ li, count: entry.count });
            }
            tight.sort((a, b) => a.count - b.count || a.li - b.li);
            if (tight.length === 0) break;
            for (const t of tight.slice(0, 4)) freeSet.add(t.li);
          } else {
            // Find a line propagation proves infeasible/conflicting.
            let badLi = -1;
            for (let li = 0; li < totalLines; li++) {
              const entry = analyzeLineCached(ctx, g2, li);
              if (!entry || entry.count <= 0) {
                badLi = li;
                break;
              }
              const isRow = li < R;
              const n = lineLen(li);
              let conflict = false;
              for (let i = 0; i < n; i++) {
                const pos = posOf(li, i);
                if (g2[pos] !== UNKNOWN && entry.line[i] !== g2[pos]) {
                  conflict = true;
                  break;
                }
              }
              if (conflict) {
                badLi = li;
                break;
              }
            }
            if (badLi < 0) break;
            if (!freeSet.has(badLi)) {
              freeSet.add(badLi);
            } else {
              // Free line infeasible through fixed perpendicular cells:
              // free its tightest perpendicular lines.
              const isRow = badLi < R;
              const n = lineLen(badLi);
              const perps: { li: number; count: number }[] = [];
              const seenPerp = new Set<number>();
              for (let i = 0; i < n; i++) {
                const pos = posOf(badLi, i);
                if (g2[pos] === UNKNOWN) continue;
                const perp = isRow ? R + i : i;
                if (freeSet.has(perp) || seenPerp.has(perp)) continue;
                seenPerp.add(perp);
                const entry = analyzeLineCached(ctx, g2, perp);
                perps.push({ li: perp, count: entry ? entry.count : 0 });
              }
              perps.sort((a, b) => a.count - b.count || a.li - b.li);
              if (perps.length === 0) break;
              for (const t of perps.slice(0, 4)) freeSet.add(t.li);
            }
          }
        }
        if (solved9) break;
        break;
      }
      prevBest = bestTotal;
    }
    if (bestTotal === 0) {
      assign.set(bestAssign);
      rebuildAll9();
      total = 0;
    }
  }

  // ---- Mode 11: soft (reinforced) BP decimation ----
  // Cells accumulate a prior logit toward their BP belief (odds x6
  // per round for the most biased cells); strong accumulated evidence
  // hard-fixes a cell. Unlike hard decimation, early mistakes stay
  // overturnable while evidence is still weak.
  if (mode === 11) {
    usePrior = true;
    const rebuildAll11 = (): void => {
      total = 0;
      for (let li = 0; li < totalLines; li++) {
        buildTables(li);
        total += costs[li];
      }
    };
    interface HardDecision {
      snapshot: Uint8Array;
      logitSnapshot: Float64Array;
      firstPos: number;
      firstVal: number;
      flipped: boolean;
    }
    let solved11: Uint8Array | null = null;
    let restart11 = 0;
    const HARD_L = Math.log(4000);
    const STEP_L = Math.log(3.5);
    while (!solved11 && steps < stepBudget) {
      restart11++;
      bpFixed.set(effRoot);
      if (seedLogits && restart11 === 1) priorLogit.set(seedLogits);
      else priorLogit.fill(0);
      const noiseAmp = 0.02 + (restart11 % 4) * 0.02;
      for (let i = 0; i < R * C; i++) {
        const noise = (rand() - 0.5) * noiseAmp;
        rowMsg[i] = 0.5 + noise;
        colMsg[i] = 0.5 - noise;
      }
      lineDirty.fill(1);
      bpLimit = Math.min(stepBudget, steps + Math.max(30000, Math.floor(stepBudget * 0.7)));
      const stack: HardDecision[] = [];
      let contradiction = false;
      let guard = 0;
      while (!solved11 && steps < bpLimit) {
        guard++;
        if (guard > 6000) break;
        if (contradiction) {
          let restored = false;
          while (stack.length > 0) {
            const d = stack[stack.length - 1];
            if (!d.flipped) {
              d.flipped = true;
              const beforeFlip = new Uint8Array(bpFixed);
              bpFixed.set(d.snapshot);
              priorLogit.set(d.logitSnapshot);
              bpFixed[d.firstPos] = d.firstVal === FILLED ? EMPTY : FILLED;
              priorLogit[d.firstPos] = d.firstVal === FILLED ? -HARD_L : HARD_L;
              if (propagate(ctx, bpFixed, allSeeds(ctx))) restored = true;
              markDirtyFromChanges(beforeFlip);
              lineDirty[Math.floor(d.firstPos / C)] = 1;
              lineDirty[R + (d.firstPos % C)] = 1;
              break;
            }
            stack.pop();
          }
          contradiction = false;
          if (!restored) {
            if (stack.length === 0) break;
            continue;
          }
          if (countDetermined(bpFixed) === R * C) {
            solved11 = new Uint8Array(bpFixed);
            break;
          }
          continue;
        }
        if (!runBp()) {
          contradiction = true;
          continue;
        }
        let unknownCount = 0;
        const cand: { pos: number; bias: number }[] = [];
        for (let pos = 0; pos < R * C; pos++) {
          if (bpFixed[pos] !== UNKNOWN) continue;
          unknownCount++;
          const a = rowMsg[pos] * colMsg[pos] * Math.exp(priorLogit[pos]);
          const b = (1 - rowMsg[pos]) * (1 - colMsg[pos]);
          const bel = a + b === 0 ? 0.5 : a / (a + b);
          belief[pos] = bel;
          cand.push({ pos, bias: Math.abs(bel - 0.5) });
        }
        if (unknownCount === 0) {
          solved11 = new Uint8Array(bpFixed);
          break;
        }
        cand.sort((x, y) => y.bias - x.bias || x.pos - y.pos);
        // Exact finish when few cells remain.
        if (unknownCount <= 90 || unknownCount < R * C * 0.3) {
          const cap = Math.min(25000, Math.max(2000, stepBudget - steps));
          const savedBudget = ctx.nodeBudget;
          const startNodes = ctx.nodes;
          ctx.nodeBudget = startNodes + cap;
          ctx.attempt = salt + stack.length;
          const res = search(ctx, new Uint8Array(bpFixed), allSeeds(ctx));
          ctx.nodeBudget = savedBudget;
          steps += ctx.nodes - startNodes;
          if (res) {
            solved11 = res;
            break;
          }
          if (ctx.nodes - startNodes < cap) {
            contradiction = true;
            continue;
          }
        }
        // Reinforce the most biased cells; hard-fix saturated ones.
        const batch = Math.min(cand.length, 4);
        const snapshot = new Uint8Array(bpFixed);
        const logitSnapshot = new Float64Array(priorLogit);
        let firstPos = -1;
        let firstVal = 0;
        let hardFixed = 0;
        for (let bi = 0; bi < batch; bi++) {
          const cd = cand[bi];
          const sign = belief[cd.pos] > 0.5 ? 1 : -1;
          priorLogit[cd.pos] += sign * STEP_L;
          lineDirty[Math.floor(cd.pos / C)] = 1;
          lineDirty[R + (cd.pos % C)] = 1;
          if (Math.abs(priorLogit[cd.pos]) >= HARD_L && bpFixed[cd.pos] === UNKNOWN) {
            const v = priorLogit[cd.pos] > 0 ? FILLED : EMPTY;
            bpFixed[cd.pos] = v;
            if (firstPos < 0) {
              firstPos = cd.pos;
              firstVal = v;
            }
            hardFixed++;
          }
        }
        if (hardFixed > 0) {
          stack.push({ snapshot, logitSnapshot, firstPos, firstVal, flipped: false });
          if (!propagate(ctx, bpFixed, allSeeds(ctx))) {
            contradiction = true;
            continue;
          }
          if (countDetermined(bpFixed) === R * C) {
            solved11 = new Uint8Array(bpFixed);
            break;
          }
          markDirtyFromChanges(snapshot);
        }
      }
      if (solved11) break;
      // Fallback assignment from beliefs for best tracking.
      for (let pos = 0; pos < R * C; pos++) {
        if (bpFixed[pos] !== UNKNOWN) {
          assign[pos] = bpFixed[pos] === FILLED ? 1 : 0;
        } else {
          const a = rowMsg[pos] * colMsg[pos] * Math.exp(priorLogit[pos]);
          const b = (1 - rowMsg[pos]) * (1 - colMsg[pos]);
          assign[pos] = a >= b ? 1 : 0;
        }
      }
      rebuildAll11();
      for (let sweep = 0; sweep < 3 && total > 0; sweep++) {
        for (let r = 0; r < R; r++) if (costs[r] > 0) repairLine(r, 0.1);
        for (let c = 0; c < C; c++) if (costs[R + c] > 0) repairLine(R + c, 0.1);
      }
      if (total < bestTotal) {
        bestTotal = total;
        bestAssign = new Uint8Array(assign);
      }
      if (restart11 > 20) break;
    }
    usePrior = false;
    if (solved11) {
      for (let i = 0; i < R * C; i++) assign[i] = solved11[i] === FILLED ? 1 : 0;
      rebuildAll11();
      bestTotal = total;
      bestAssign = new Uint8Array(assign);
    } else {
      assign.set(bestAssign);
      rebuildAll11();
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
  const lsAssigns: Uint8Array[] = [];
  const runLs = (
    steps: number,
    lsSalt: number,
    lsMode = 0,
    seed?: Uint8Array,
    logits?: Float64Array,
    base?: Uint8Array,
  ): Uint8Array | null => {
    if (steps <= 0) return null;
    const out = localSearch(ctx, p, root, steps, lsSalt, lsMode, seed, logits, base);
    if (out.bestCost < bestCost) bestCost = out.bestCost;
    if (!lsBest || out.bestCost < lsBest.bestCost) lsBest = out;
    if (out.bestCost < 200) lsAssigns.push(new Uint8Array(out.bestAssign));
    return out.grid;
  };
  // Consensus prior logits from collected LS/BP assignments: cells
  // every run agreed on get a strong prior, disagreements stay neutral.
  const consensusLogits = (): Float64Array | undefined => {
    if (lsAssigns.length < 2) return undefined;
    const logits = new Float64Array(ctx.R * ctx.C);
    for (let pos = 0; pos < logits.length; pos++) {
      let ones = 0;
      for (const a of lsAssigns) if (a[pos] === 1) ones++;
      if (ones === lsAssigns.length) logits[pos] = 2.5;
      else if (ones === 0) logits[pos] = -2.5;
    }
    return logits;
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

  // Endgame: seeded flip-DFS / descent / free-set DFS (mode 9) from
  // the best assignment so far, when its cost is low.
  const runEndgame = (): Uint8Array | null => {
    if (!lsBest || lsBest.bestCost === 0 || lsBest.bestCost > 40) return null;
    const remaining = nodeBudget - ctx.nodes;
    if (remaining <= 500) return null;
    const out9 = runLs(Math.floor(remaining * 0.55), salt + 900, 9, new Uint8Array(lsBest.bestAssign));
    if (out9) return out9;
    // Consensus-fixed BP: fix cells every collected assignment agreed
    // on, let BP solve the rest (data-driven complement).
    if (lsAssigns.length >= 2) {
      const grid = new Uint8Array(ctx.R * ctx.C);
      for (let pos = 0; pos < grid.length; pos++) {
        let ones = 0;
        for (const a of lsAssigns) if (a[pos] === 1) ones++;
        grid[pos] =
          ones === lsAssigns.length ? FILLED : ones === 0 ? EMPTY : UNKNOWN;
      }
      const out14 = runLs(nodeBudget - ctx.nodes, salt + 1200, 14, undefined, undefined, grid);
      if (out14) return out14;
    }
    return runLs(nodeBudget - ctx.nodes, salt + 1500, 9, new Uint8Array(lsBest.bestAssign));
  };

  if (large) {
    // Large random boards: BP-guided decimation first (it cracks the
    // near-phase-transition boards LS cannot), then a bounded DFS,
    // LNS from the best assignment so far, and weighted SA with rest.
    const bp = runLs(Math.floor(nodeBudget * 0.35), salt, 6);
    if (bp) return solvedOut(bp);
    const eg1 = runEndgame();
    if (eg1) return solvedOut(eg1);
    const bp2 = runLs(Math.floor(nodeBudget * 0.2), salt + 500, 6);
    if (bp2) return solvedOut(bp2);
    const eg2 = runEndgame();
    if (eg2) return solvedOut(eg2);
    const soft = runLs(
      Math.floor(nodeBudget * 0.22),
      salt + 300,
      11,
      undefined,
      consensusLogits(),
    );
    if (soft) return solvedOut(soft);
    const eg3 = runEndgame();
    if (eg3) return solvedOut(eg3);
    const lnsCap = Math.min(nodeBudget, ctx.nodes + Math.floor(nodeBudget * 0.08));
    const lns = runLns(lnsCap);
    if (lns) return solvedOut(lns);
    const bp3 = runLs(nodeBudget - ctx.nodes, salt + 900, 6);
    if (bp3) return solvedOut(bp3);
  } else {
    // Small/mid boards: DFS wins fast on structured puzzles; local
    // search covers loose many-solution ones; DFS finishes.
    const dfs1 = runDfs(Math.floor(nodeBudget * 0.3));
    if (dfs1) return solvedOut(dfs1);
    if (area > 900) {
      const bp = runLs(Math.floor(nodeBudget * 0.4), salt + 77, 6);
      if (bp) return solvedOut(bp);
      const eg0 = runEndgame();
      if (eg0) return solvedOut(eg0);
    }
    const ls = runLs(Math.floor(nodeBudget * 0.2), salt);
    if (ls) return solvedOut(ls);
    const eg = runEndgame();
    if (eg) return solvedOut(eg);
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
    area <= 900 ? 20000 : area <= 2100 ? 85000 : 80000;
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
    const grant = Math.min(remaining, results[i].bestCost <= 10 ? 50000 : 30000);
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

export const DEFAULT_TOTAL_NODE_BUDGET = 290000;

// Experiment harness (expB only): run localSearch directly with a mode.
export function lsExperiment(
  p: Puzzle,
  stepBudget: number,
  salt: number,
  mode: number,
): SolveResult {
  const ctx = makeCtx(p, stepBudget);
  ctx.attempt = salt;
  const root = new Uint8Array(ctx.R * ctx.C);
  if (!propagate(ctx, root, allSeeds(ctx))) {
    return { grid: null, solved: false, nodes: ctx.nodes, lineSolves: ctx.lineSolves, bestCost: Number.MAX_SAFE_INTEGER };
  }
  const out = localSearch(ctx, p, root, stepBudget, salt, mode);
  return {
    grid: out.grid ? gridToStrings(ctx, out.grid) : null,
    solved: out.grid !== null,
    nodes: ctx.nodes,
    lineSolves: ctx.lineSolves,
    bestCost: out.bestCost,
  };
}
