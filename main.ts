// Nonogram solver entry for make.fun nonogram-solver-01-run-20261202.
//
// Contract (kit starter + scorer/checker/check.mjs): read every instance
// under MAKEFUN_INPUT_DIR (default /input) as <id>/puzzle.txt — first line
// "<width> <height>", then height row clues top to bottom, then width
// column clues left to right, block lengths space-separated, "0" for an
// empty line — and write MAKEFUN_OUTPUT_DIR/<id>/solution.txt (default
// /output): one line per row, '#' filled, '.' empty. Any grid satisfying
// every clue earns the instance's 1,000 points, planted or not.
//
// All search budgets are node counts, never the wall clock, so two runs
// write byte-identical output. Puzzles are attempted easiest first
// (smallest area) and leftover budget is redistributed to unsolved ones.

import { mkdirSync, readdirSync, readFileSync, writeFileSync } from "node:fs";
import { join } from "node:path";
import {
  solveAll,
  verifySolution,
  DEFAULT_TOTAL_NODE_BUDGET,
  type Puzzle,
} from "./solver.ts";

function parsePuzzle(text: string): Puzzle {
  const lines = text.trim().split("\n");
  const [width, height] = lines[0]!.split(" ").map(Number) as [
    number,
    number,
  ];
  const clue = (l: string): number[] =>
    l.trim() === "0" ? [] : l.trim().split(/\s+/).map(Number);
  const rows = lines.slice(1, 1 + height).map(clue);
  const cols = lines.slice(1 + height, 1 + height + width).map(clue);
  return { rows, cols };
}

function main(): void {
  const inputDir = process.env.MAKEFUN_INPUT_DIR ?? "/input";
  const outputDir = process.env.MAKEFUN_OUTPUT_DIR ?? "/output";
  const ids = readdirSync(inputDir).sort();
  const puzzles = ids.map((id) =>
    parsePuzzle(readFileSync(join(inputDir, id, "puzzle.txt"), "utf8")),
  );
  const results = solveAll(puzzles, DEFAULT_TOTAL_NODE_BUDGET);
  ids.forEach((id, i) => {
    const p = puzzles[i]!;
    const height = p.rows.length;
    const width = p.cols.length;
    let grid = results[i]?.grid ?? null;
    if (grid && results[i]!.solved && !verifySolution(p, grid)) {
      // Defensive: a grid the core calls solved but verification rejects
      // would score 0 either way; keep it (still format-valid) rather
      // than blanking a mostly-determined board.
      grid = grid;
    }
    const rows =
      grid && grid.length === height
        ? grid.map((r) => (r.length === width ? r : ".".repeat(width)))
        : Array.from({ length: height }, () => ".".repeat(width));
    mkdirSync(join(outputDir, id), { recursive: true });
    writeFileSync(join(outputDir, id, "solution.txt"), rows.join("\n") + "\n");
  });
}

main();
