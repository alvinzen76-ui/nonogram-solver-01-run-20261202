// MIT licensed. Standalone, dependency-free Node 22 nonogram solver.
import { readFileSync, mkdirSync, writeFileSync } from 'node:fs';
import { resolve, join } from 'node:path';
import { pathToFileURL } from 'node:url';

// One batch, not one puzzle. These are deterministic operation counts, not ms.
export const TOTAL_WORK = 4_800_000_000;
export const INITIAL_WORK = 32_000_000;
export const NODE_LIMIT = 500_000;
const PROBE_WORK = 2_000_000;
const BRANCH_CANDIDATES = 8;

// Cell values: 0 unknown, 1 white, 2 black.
export function runs(cells) {
  const result = [];
  let length = 0;
  for (let i = 0; i <= cells.length; i++) {
    if (i < cells.length && cells[i] === 2) length++;
    else if (length !== 0) {
      result.push(length);
      length = 0;
    }
  }
  return result;
}

export function makePuzzle(width, height, rows, columns) {
  if (!Number.isInteger(width) || !Number.isInteger(height) ||
      width < 1 || height < 1 || width > 70 || height > 70 ||
      rows.length !== height || columns.length !== width) {
    throw new Error('Invalid puzzle dimensions');
  }
  const clues = rows.concat(columns).map((clue) => {
    if (clue.some((n) => !Number.isInteger(n) || n < 1)) {
      throw new Error('Invalid run length');
    }
    return clue.slice();
  });
  return { width, height, clues };
}

export function parsePuzzle(text) {
  const lines = text.replace(/^﻿/, '').trim().split(/\r?\n/);
  const header = lines[0].trim().split(/\s+/);
  if (header.length !== 2 || !header.every((s) => /^\d+$/.test(s))) {
    throw new Error('Invalid puzzle header');
  }
  const [width, height] = header.map(Number);
  if (lines.length !== 1 + height + width) {
    throw new Error('Wrong number of clue lines');
  }
  const clues = lines.slice(1).map((line) => {
    const tokens = line.trim().split(/\s+/);
    if (!tokens.every((s) => /^\d+$/.test(s))) throw new Error('Invalid clue');
    const values = tokens.map(Number);
    if (values.length === 1 && values[0] === 0) return [];
    if (values.some((n) => n === 0)) throw new Error('Mixed zero clue');
    return values;
  });
  return makePuzzle(width, height, clues.slice(0, height), clues.slice(height));
}

// A state after a nonfinal run requires a white cell before the next gap
// state. The final run's completed state accepts immediately, or after whites.
export function compileLine(clue, length) {
  let minimum = Math.max(0, clue.length - 1);
  for (let k = 0; k < clue.length; k++) {
    if (!Number.isInteger(clue[k]) || clue[k] < 1) throw new Error('Invalid clue');
    minimum += clue[k];
  }
  const impossible = minimum > length;
  const states = impossible ? 1 : (clue.length === 0 ? 1 : minimum + 1);
  const white = new Int16Array(states);
  const black = new Int16Array(states);
  white.fill(-1);
  black.fill(-1);
  let q = 0;
  if (!impossible) {
    white[0] = 0;
    for (let k = 0; k < clue.length; k++) {
      for (let j = 0; j < clue[k]; j++) {
        black[q] = q + 1;
        q++;
      }
      if (k + 1 < clue.length) {
        white[q] = q + 1;
        q++;
        white[q] = q;
      } else white[q] = q;
    }
  }
  // Unconstrained left/right alignments are only a branching tie-breaker.
  const overlap = new Uint8Array(length);
  if (!impossible) {
    const slack = length - minimum;
    let start = 0;
    for (let k = 0; k < clue.length; k++) {
      for (let j = 0; j < clue[k]; j++) {
        overlap[start + j]++;
        overlap[start + slack + j]++;
      }
      start += clue[k] + 1;
    }
  }
  return {
    length, states, white, black, accept: q, impossible, overlap,
    cost: 6 * (length + 1) * states + 10 * length + 1,
  };
}

export class LineWorkspace {
  constructor(maxLength, maxStates) {
    this.forward = new Float64Array((maxLength + 1) * maxStates);
    this.backward = new Float64Array((maxLength + 1) * maxStates);
    this.allowed = new Uint8Array(maxLength);
    this.result = new Uint8Array(maxLength);
    this.votes = new Uint8Array(maxLength);
    this.probability = new Float64Array(maxLength);
    this.ways = 0;
  }

  // No board mutations: a contradiction never leaves half-applied deductions.
  // The caller must consume result/votes before the next invocation.
  analyze(line, blackBits, whiteBits, offset = 0) {
    if (line.impossible) return -1;
    const n = line.length;
    const s = line.states;
    const f = this.forward;
    const b = this.backward;
    const allowed = this.allowed;
    const zero = line.white;
    const one = line.black;
    const size = (n + 1) * s;
    f.fill(0, 0, size);
    b.fill(0, 0, size);
    for (let i = 0; i < n; i++) {
      const word = offset + (i >>> 5);
      const bit = 1 << (i & 31);
      allowed[i] = ((blackBits[word] & bit) === 0 ? 1 : 0) |
                   ((whiteBits[word] & bit) === 0 ? 2 : 0);
      if (allowed[i] === 0) return -1;
    }
    // Counts also provide conditioned branching marginals. Even 2^70 fits
    // comfortably in Float64; only positivity is used for logical deductions.
    // At position i, q <= i and q >= i - slack on every accepting path.
    const slack = n - (s - 1);
    f[0] = 1;
    for (let i = 0; i < n; i++) {
      const row = i * s;
      const next = row + s;
      const a = allowed[i];
      let any = 0;
      const last = Math.min(s - 1, i);
      for (let q = Math.max(0, i - slack); q <= last; q++) {
        const prefix = f[row + q];
        if (prefix === 0) continue;
        const z = zero[q];
        const o = one[q];
        if ((a & 1) !== 0 && z >= 0) {
          f[next + z] += prefix;
          any = 1;
        }
        if ((a & 2) !== 0 && o >= 0) {
          f[next + o] += prefix;
          any = 1;
        }
      }
      if (any === 0) return -1;
    }
    const total = f[n * s + line.accept];
    if (total === 0) return -1;
    this.ways = total;
    b[n * s + line.accept] = 1;
    for (let i = n - 1; i >= 0; i--) {
      const row = i * s;
      const next = row + s;
      const a = allowed[i];
      let support = 0;
      let blackWays = 0;
      const last = Math.min(s - 1, i);
      for (let q = Math.max(0, i - slack); q <= last; q++) {
        const prefix = f[row + q];
        if (prefix === 0) continue;
        const z = zero[q];
        const o = one[q];
        const whiteWays = (a & 1) !== 0 && z >= 0 ? b[next + z] : 0;
        const suffix = (a & 2) !== 0 && o >= 0 ? b[next + o] : 0;
        b[row + q] = whiteWays + suffix;
        if (whiteWays !== 0) support |= 1;
        if (suffix !== 0) {
          support |= 2;
          blackWays += prefix * suffix;
        }
      }
      if (support === 0) return -1;
      this.result[i] = support === 3 ? 0 : support;
      this.probability[i] = Math.max(0, Math.min(1, blackWays / total));
    }
    // Two feasible extreme witnesses, conditioned on all current known cells.
    // Black-first moves runs left; white-first moves them right.
    this.votes.fill(0, 0, n);
    for (let pass = 0; pass < 2; pass++) {
      let q = 0;
      for (let i = 0; i < n; i++) {
        const next = (i + 1) * s;
        const z = zero[q];
        const o = one[q];
        const canWhite = (allowed[i] & 1) !== 0 && z >= 0 && b[next + z] !== 0;
        const canBlack = (allowed[i] & 2) !== 0 && o >= 0 && b[next + o] !== 0;
        const takeBlack = canBlack && (pass === 0 || !canWhite);
        if (takeBlack) {
          this.votes[i]++;
          q = o;
        } else q = z;
      }
    }
    return 1;
  }
}

export class Budget {
  constructor(limit, nodeLimit = NODE_LIMIT) {
    this.limit = Math.max(0, Math.floor(limit));
    this.used = 0;
    this.nodes = 0;
    this.nodeLimit = nodeLimit;
    this.probeUsed = 0;
  }

  take(work) {
    if (work > this.limit - this.used) return false;
    this.used += work;
    return true;
  }

  takeNode() {
    if (this.nodes >= this.nodeLimit || !this.take(1)) return false;
    this.nodes++;
    return true;
  }
}

export class Solver {
  constructor(puzzle) {
    this.puzzle = puzzle;
    this.width = puzzle.width;
    this.height = puzzle.height;
    this.lineCount = this.width + this.height;
    this.maxLength = Math.max(this.width, this.height);
    this.words = (this.maxLength + 31) >>> 5;
    this.lines = new Array(this.lineCount);
    let maxStates = 1;
    for (let id = 0; id < this.lineCount; id++) {
      const n = id < this.height ? this.width : this.height;
      this.lines[id] = compileLine(puzzle.clues[id], n);
      maxStates = Math.max(maxStates, this.lines[id].states);
    }
    this.workspace = new LineWorkspace(this.maxLength, maxStates);
    this.lineWays = new Float64Array(this.lineCount);
    this.lineProbability = new Float64Array(this.lineCount * this.maxLength);
    this.cacheDirty = new Uint8Array(this.lineCount);
    this.cacheDirty.fill(1);
    this.branchCell = new Int32Array(BRANCH_CANDIDATES);
    this.branchColor = new Uint8Array(BRANCH_CANDIDATES);
    this.branchScore = new Float64Array(BRANCH_CANDIDATES);
    this.board = new Uint8Array(this.width * this.height);
    this.black = new Uint32Array(this.lineCount * this.words);
    this.white = new Uint32Array(this.lineCount * this.words);
    this.unknown = new Uint16Array(this.lineCount);
    for (let id = 0; id < this.lineCount; id++) this.unknown[id] = this.lines[id].length;
    this.remaining = this.board.length;
    this.trail = new Int32Array(this.board.length);
    this.probeBoard = new Uint8Array(this.board.length);
    this.probeCommon = new Int32Array(this.board.length);
    this.top = 0;
    this.queue = new Int32Array(this.lineCount);
    this.queued = new Uint8Array(this.lineCount);
    this.head = 0;
    this.tail = 0;
    this.queueSize = 0;
    const area = this.board.length;
    this.frameCell = new Int32Array(area);
    this.frameMark = new Int32Array(area);
    this.frameColor = new Uint8Array(area);
    this.framePhase = new Uint8Array(area);
    for (let id = 0; id < this.lineCount; id++) this.enqueue(id);
  }

  enqueue(id) {
    if (this.queued[id] !== 0) return;
    this.queued[id] = 1;
    this.queue[this.tail] = id;
    this.tail = (this.tail + 1) % this.lineCount;
    this.queueSize++;
  }

  clearQueue() {
    this.queued.fill(0);
    this.head = 0;
    this.tail = 0;
    this.queueSize = 0;
  }

  setCell(cell, color, source = -1) {
    const old = this.board[cell];
    if (old !== 0) return old === color;
    const row = Math.floor(cell / this.width);
    const column = cell % this.width;
    const columnId = this.height + column;
    const bits = color === 2 ? this.black : this.white;
    bits[row * this.words + (column >>> 5)] |= 1 << (column & 31);
    bits[columnId * this.words + (row >>> 5)] |= 1 << (row & 31);
    this.board[cell] = color;
    this.trail[this.top++] = cell;
    this.remaining--;
    this.unknown[row]--;
    this.unknown[columnId]--;
    this.cacheDirty[row] = 1;
    this.cacheDirty[columnId] = 1;
    if (row !== source) this.enqueue(row);
    if (columnId !== source) this.enqueue(columnId);
    return true;
  }

  undo(mark) {
    // Every search frame was created at a propagation fixed point.
    this.clearQueue();
    while (this.top > mark) {
      const cell = this.trail[--this.top];
      const row = Math.floor(cell / this.width);
      const column = cell % this.width;
      const columnId = this.height + column;
      const bits = this.board[cell] === 2 ? this.black : this.white;
      bits[row * this.words + (column >>> 5)] &= ~(1 << (column & 31));
      bits[columnId * this.words + (row >>> 5)] &= ~(1 << (row & 31));
      this.board[cell] = 0;
      this.remaining++;
      this.unknown[row]++;
      this.unknown[columnId]++;
      this.cacheDirty[row] = 1;
      this.cacheDirty[columnId] = 1;
    }
  }

  rememberLine(id) {
    this.lineWays[id] = this.workspace.ways;
    const offset = id * this.maxLength;
    for (let p = 0; p < this.lines[id].length; p++) {
      this.lineProbability[offset + p] = this.workspace.probability[p];
    }
    this.cacheDirty[id] = 0;
  }

  // 1 fixed point, -1 contradiction, 0 deterministic budget exhausted.
  propagate(budget) {
    while (this.queueSize !== 0) {
      const id = this.queue[this.head];
      const line = this.lines[id];
      // Charge before dequeuing: interrupted preparation is resumable.
      if (!budget.take(line.cost)) return 0;
      this.head = (this.head + 1) % this.lineCount;
      this.queueSize--;
      this.queued[id] = 0;
      if (this.workspace.analyze(line, this.black, this.white, id * this.words) < 0) {
        return -1;
      }
      for (let p = 0; p < line.length; p++) {
        const color = this.workspace.result[p];
        if (color === 0) continue;
        const cell = id < this.height ? id * this.width + p :
                     p * this.width + id - this.height;
        if (!this.setCell(cell, color, id)) return -1;
      }
      // Deductions on this line were already true in every counted pattern.
      this.rememberLine(id);
    }
    return 1;
  }

  chooseBranch(budget) {
    let id = -1;
    let least = this.maxLength + 1;
    for (let k = 0; k < this.lineCount; k++) {
      if (this.unknown[k] > 0 && this.unknown[k] < least) {
        least = this.unknown[k];
        id = k;
      }
    }
    if (id < 0) throw new Error('No branch on incomplete board');
    const line = this.lines[id];
    if (!budget.take(line.cost)) return -1;
    if (this.workspace.analyze(line, this.black, this.white, id * this.words) < 0) {
      throw new Error('Branch selection was not at a fixed point');
    }
    let chosen = -1;
    let bestConfidence = -1;
    let bestOther = this.maxLength + 1;
    let chosenColor = 1;
    for (let p = 0; p < line.length; p++) {
      const row = id < this.height ? id : p;
      const column = id < this.height ? p : id - this.height;
      const cell = row * this.width + column;
      if (this.board[cell] !== 0) continue;
      const other = id < this.height ? this.height + column : row;
      const otherPosition = id < this.height ? row : column;
      const votes = this.workspace.votes[p] + this.lines[other].overlap[otherPosition];
      const confidence = Math.abs(votes - 2);
      if (confidence > bestConfidence ||
          (confidence === bestConfidence && this.unknown[other] < bestOther)) {
        chosen = cell;
        bestConfidence = confidence;
        bestOther = this.unknown[other];
        chosenColor = votes >= 2 ? 2 : 1;
      }
    }
    // Encodes cell and first color without an allocation per search node.
    return chosen * 2 + (chosenColor === 2 ? 1 : 0);
  }

  // Large boards need both conditioned line domains, not static edge overlap.
  // -2 means a sound forced literal (or a complete solution); -1 means budget.
  chooseLargeBranch(budget, depth) {
    if (!budget.take(2 * this.board.length + this.lineCount)) return -1;
    for (let id = 0; id < this.lineCount; id++) {
      if (this.unknown[id] === 0 || this.cacheDirty[id] === 0) continue;
      const line = this.lines[id];
      if (!budget.take(line.cost)) return -1;
      if (this.workspace.analyze(line, this.black, this.white, id * this.words) < 0) {
        throw new Error('Branch selection was not at a fixed point');
      }
      this.rememberLine(id);
    }
    const limit = depth < 8 ? BRANCH_CANDIDATES : (depth < 32 ? 4 : 2);
    let count = 0;
    for (let cell = 0; cell < this.board.length; cell++) {
      if (this.board[cell] !== 0) continue;
      const row = Math.floor(cell / this.width);
      const column = cell % this.width;
      const columnId = this.height + column;
      const r = this.lineProbability[row * this.maxLength + column];
      const c = this.lineProbability[columnId * this.maxLength + row];
      const black = r * c;
      const white = (1 - r) * (1 - c);
      const probability = black + white === 0 ? 0.5 : black / (black + white);
      // Few feasible patterns in both crossing lines, then a balanced split.
      // Marginals only order search; rounding can never force a cell.
      const score = (0.5 + 2 * probability * (1 - probability)) /
                    ((1 + this.lineWays[row]) * (1 + this.lineWays[columnId]));
      if (count === limit && score <= this.branchScore[count - 1]) continue;
      let position = Math.min(count, limit - 1);
      while (position > 0 && score > this.branchScore[position - 1]) {
        this.branchCell[position] = this.branchCell[position - 1];
        this.branchColor[position] = this.branchColor[position - 1];
        this.branchScore[position] = this.branchScore[position - 1];
        position--;
      }
      this.branchCell[position] = cell;
      this.branchColor[position] = probability >= 0.5 ? 2 : 1;
      this.branchScore[position] = score;
      if (count < limit) count++;
    }
    if (count === 0) throw new Error('No branch on incomplete board');
    let best = 0;
    let bestImpact = -1;
    const mark = this.top;
    // At most one third of this search allocation may go into lookahead.
    // Incomplete trials are NOT contradictions. All work, even undone work,
    // is charged to the parent budget; leave a node for the actual DFS branch.
    probe: for (let k = 0; k < count; k++) {
      const copyWork = 2 * this.board.length;
      if (budget.nodeLimit - budget.nodes < 3 ||
          copyWork > Math.floor(budget.limit / 3) - budget.probeUsed ||
          !budget.take(copyWork)) break;
      budget.probeUsed += copyWork;
      const cell = this.branchCell[k];
      const row = Math.floor(cell / this.width);
      const columnId = this.height + cell % this.width;
      let firstGain = 0;
      let complete = true;
      for (let pass = 0; pass < 2; pass++) {
        const cap = Math.min(PROBE_WORK, budget.limit - budget.used - 1,
                             Math.floor(budget.limit / 3) - budget.probeUsed - 1);
        if (budget.nodeLimit - budget.nodes < 3 ||
            cap < this.lines[row].cost + this.lines[columnId].cost) break probe;
        if (!budget.takeNode()) break probe;
        budget.probeUsed++;
        const color = pass === 0 ? this.branchColor[k] : 3 - this.branchColor[k];
        this.setCell(cell, color);
        const trial = new Budget(Math.min(cap, budget.limit - budget.used), 0);
        const status = this.propagate(trial);
        if (!budget.take(trial.used)) throw new Error('Uncharged probe work');
        budget.probeUsed += trial.used;
        const gain = this.top - mark;
        if (status === 1 && this.remaining === 0) return -2;
        let common = 0;
        if (status === 1 && complete) {
          if (pass === 0) this.probeBoard.set(this.board);
          else {
            for (let t = mark; t < this.top; t++) {
              const changed = this.trail[t];
              if (this.board[changed] === this.probeBoard[changed]) {
                this.probeCommon[common++] = changed;
              }
            }
          }
        }
        this.undo(mark);
        if (status < 0) {
          this.setCell(cell, 3 - color);
          return -2;
        }
        // Consequences shared by both colors are unconditional, even when
        // neither color contradicts. Apply only after restoring the root.
        if (common !== 0) {
          for (let t = 0; t < common; t++) {
            const changed = this.probeCommon[t];
            this.setCell(changed, this.probeBoard[changed]);
          }
          return -2;
        }
        if (status === 0) complete = false;
        if (pass === 0) firstGain = gain;
        else if (complete) {
          const impact = (firstGain + 1) * (gain + 1);
          if (impact > bestImpact) {
            bestImpact = impact;
            best = k;
          }
        }
      }
    }
    return this.branchCell[best] * 2 + (this.branchColor[best] === 2 ? 1 : 0);
  }

  search(budget) {
    let status = this.propagate(budget);
    if (status !== 1) return status === 0 ? 'budget' : 'unsat';
    const root = this.top;
    let depth = 0;
    while (true) {
      if (status === 0) {
        this.undo(root);
        return 'budget';
      }
      if (status === 1) {
        if (this.remaining === 0) {
          if (!validateSolution(this.puzzle, this.board)) throw new Error('Invalid completed board');
          return 'solved';
        }
        if (budget.nodes >= budget.nodeLimit) {
          this.undo(root);
          return 'budget';
        }
        const choice = this.maxLength >= 40 ? this.chooseLargeBranch(budget, depth) :
                       this.chooseBranch(budget);
        if (choice === -2) {
          status = this.propagate(budget);
          continue;
        }
        if (choice < 0 || !budget.takeNode()) {
          this.undo(root);
          return 'budget';
        }
        const cell = Math.floor(choice / 2);
        const color = (choice & 1) !== 0 ? 2 : 1;
        this.frameCell[depth] = cell;
        this.frameColor[depth] = color;
        this.frameMark[depth] = this.top;
        this.framePhase[depth] = 0;
        depth++;
        this.setCell(cell, color);
        status = this.propagate(budget);
        continue;
      }
      // Iterative DFS avoids overflowing the JS call stack on a 70x70 board.
      let resumed = false;
      while (depth > 0) {
        const frame = depth - 1;
        this.undo(this.frameMark[frame]);
        if (this.framePhase[frame] === 0) {
          if (!budget.takeNode()) {
            this.undo(root);
            return 'budget';
          }
          this.framePhase[frame] = 1;
          this.setCell(this.frameCell[frame], 3 - this.frameColor[frame]);
          status = this.propagate(budget);
          resumed = true;
          break;
        }
        depth--;
      }
      if (!resumed) {
        this.undo(root);
        return 'unsat';
      }
    }
  }
}

export function validateSolution(puzzle, board) {
  if (board.length !== puzzle.width * puzzle.height) return false;
  for (let cell = 0; cell < board.length; cell++) {
    if (board[cell] !== 1 && board[cell] !== 2) return false;
  }
  const buffer = new Uint8Array(Math.max(puzzle.width, puzzle.height));
  for (let id = 0; id < puzzle.clues.length; id++) {
    const n = id < puzzle.height ? puzzle.width : puzzle.height;
    for (let p = 0; p < n; p++) {
      const cell = id < puzzle.height ? id * puzzle.width + p :
                   p * puzzle.width + id - puzzle.height;
      buffer[p] = board[cell];
    }
    const actual = runs(buffer.subarray(0, n));
    const expected = puzzle.clues[id];
    if (actual.length !== expected.length) return false;
    for (let k = 0; k < actual.length; k++) if (actual[k] !== expected[k]) return false;
  }
  return true;
}

export function formatSolution(solver) {
  let text = '';
  for (let row = 0; row < solver.height; row++) {
    for (let column = 0; column < solver.width; column++) {
      text += solver.board[row * solver.width + column] === 2 ? '#' : '.';
    }
    text += '\n';
  }
  return text;
}

// Preparation and search share one deterministic pool. A small equitable floor
// plus size-weighted shares protects both tiers; unused work flows forward.
// Only directory overrides are read from the environment.
export function solveBatch(puzzles, totalWork = TOTAL_WORK, nodeLimit = NODE_LIMIT) {
  const solvers = puzzles.map((puzzle) => new Solver(puzzle));
  const states = new Array(solvers.length).fill('pending');
  const work = new Float64Array(solvers.length);
  const nodes = new Uint32Array(solvers.length);
  const searchWork = new Float64Array(solvers.length);
  const lastNodes = new Uint32Array(solvers.length);
  const nodeCaps = solvers.map((solver) => Math.min(nodeLimit,
    solver.maxLength >= 60 ? 500_000 : (solver.maxLength >= 40 ? 150_000 : 25_000)));
  let available = Math.max(0, Math.floor(totalWork));
  for (let i = 0; i < solvers.length; i++) {
    const preparation = Math.min(INITIAL_WORK, Math.floor(available / (solvers.length - i)));
    const budget = new Budget(preparation, nodeLimit);
    const status = solvers[i].propagate(budget);
    available -= budget.used;
    work[i] += budget.used;
    if (status < 0) states[i] = 'unsat';
    else if (status > 0 && solvers[i].remaining === 0) {
      if (!validateSolution(puzzles[i], solvers[i].board)) throw new Error('Invalid preparation result');
      states[i] = 'solved';
    }
  }
  const order = [];
  for (let i = 0; i < solvers.length; i++) if (states[i] === 'pending') order.push(i);
  order.sort((a, b) => solvers[a].remaining - solvers[b].remaining || a - b);
  const weights = new Float64Array(solvers.length);
  let remainingWeight = 0;
  for (let k = 0; k < order.length; k++) {
    const i = order[k];
    // Line DP becomes more expensive as both length and state count grow.
    weights[i] = (solvers[i].board.length + 2 * solvers[i].remaining) * solvers[i].maxLength;
    remainingWeight += weights[i];
  }
  for (let k = 0; k < order.length; k++) {
    const i = order[k];
    const floor = Math.floor(available / (4 * (order.length - k)));
    const share = k + 1 === order.length ? available :
                  floor + Math.floor((available - floor * (order.length - k)) *
                                     weights[i] / remainingWeight);
    const budget = new Budget(share, nodeCaps[i]);
    states[i] = solvers[i].search(budget);
    available -= budget.used;
    work[i] += budget.used;
    searchWork[i] = budget.used;
    nodes[i] = budget.nodes;
    lastNodes[i] = budget.nodes;
    remainingWeight -= weights[i];
  }
  // An early work-limited puzzle must be able to use later puzzles' leftovers.
  // Search restores its root on exhaustion, so restarts need a substantially
  // larger allocation. Count duplicated work and keep the cumulative node cap.
  for (let round = 0; round < 2; round++) {
    const retry = [];
    remainingWeight = 0;
    for (let k = 0; k < order.length; k++) {
      const i = order[k];
      if (states[i] !== 'budget' || available < Math.max(INITIAL_WORK, 2 * searchWork[i]) ||
          nodeCaps[i] - nodes[i] < Math.max(1, 2 * lastNodes[i])) continue;
      retry.push(i);
      remainingWeight += weights[i];
    }
    if (retry.length === 0) break;
    retry.sort((a, b) => searchWork[a] - searchWork[b] || a - b);
    for (let k = 0; k < retry.length; k++) {
      const i = retry[k];
      const floor = Math.floor(available / (4 * (retry.length - k)));
      const share = k + 1 === retry.length ? available :
                    floor + Math.floor((available - floor * (retry.length - k)) *
                                       weights[i] / remainingWeight);
      remainingWeight -= weights[i];
      if (share < Math.max(INITIAL_WORK, 2 * searchWork[i])) continue;
      const budget = new Budget(share, nodeCaps[i] - nodes[i]);
      states[i] = solvers[i].search(budget);
      available -= budget.used;
      work[i] += budget.used;
      searchWork[i] = budget.used;
      nodes[i] += budget.nodes;
      lastNodes[i] = budget.nodes;
    }
  }
  return { solvers, states, work, nodes, used: Math.floor(totalWork) - available };
}

export function main() {
  const input = process.env.MAKEFUN_INPUT_DIR || '/input';
  const output = process.env.MAKEFUN_OUTPUT_DIR || '/output';
  const puzzles = [];
  for (let i = 1; i <= 10; i++) {
    const id = 'i' + String(i).padStart(3, '0');
    puzzles.push(parsePuzzle(readFileSync(join(input, id, 'puzzle.txt'), 'utf8')));
  }
  const result = solveBatch(puzzles);
  for (let i = 0; i < result.solvers.length; i++) {
    const id = 'i' + String(i + 1).padStart(3, '0');
    const directory = join(output, id);
    const text = formatSolution(result.solvers[i]);
    if (Buffer.byteLength(text, 'utf8') > 8192) throw new Error('Solution too large');
    mkdirSync(directory, { recursive: true });
    writeFileSync(join(directory, 'solution.txt'), text, 'utf8');
  }
}

if (process.argv[1] && pathToFileURL(resolve(process.argv[1])).href === import.meta.url) main();
