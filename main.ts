// MIT licensed. Standalone, dependency-free Node 22 nonogram solver.
import { readFileSync, mkdirSync, writeFileSync } from 'node:fs';
import { resolve, join } from 'node:path';
import { pathToFileURL } from 'node:url';

// One batch, not one puzzle. These are deterministic operation counts, not ms.
export const TOTAL_WORK = 4_800_000_000;
export const INITIAL_WORK = 32_000_000;
export const NODE_LIMIT = 500_000;

const MASK30 = 0x3fffffff;

const PORTFOLIO = [
  { initIt: 45, damp: 0.45, reinforce: 0.00,  logDamp: true,  hiB: 16, midB: 4, loB: 1, refIt: 5, tol: 5e-4, mode: 0, maxBT: 24, jitter: 0.00 },
  { initIt: 55, damp: 0.40, reinforce: 0.00,  logDamp: false, hiB: 12, midB: 3, loB: 1, refIt: 6, tol: 2e-4, mode: 0, maxBT: 32, jitter: 0.00 },
  { initIt: 70, damp: 0.65, reinforce: 0.005, logDamp: false, hiB: 8,  midB: 2, loB: 1, refIt: 6, tol: 2e-4, mode: 0, maxBT: 40, jitter: 0.03 },
  { initIt: 75, damp: 0.75, reinforce: 0.005, logDamp: false, hiB: 6,  midB: 2, loB: 1, refIt: 8, tol: 1e-4, mode: 0, maxBT: 48, jitter: 0.05 },
  { initIt: 65, damp: 0.55, reinforce: 0.01,  logDamp: true,  hiB: 8,  midB: 2, loB: 1, refIt: 6, tol: 2e-4, mode: 1, maxBT: 48, jitter: 0.06 },
  { initIt: 80, damp: 0.70, reinforce: 0.00,  logDamp: true,  hiB: 4,  midB: 1, loB: 1, refIt: 7, tol: 1e-4, mode: 0, maxBT: 64, jitter: 0.08 },
  { initIt: 80, damp: 0.35, reinforce: 0.015, logDamp: false, hiB: 4,  midB: 1, loB: 1, refIt: 6, tol: 1e-4, mode: 0, maxBT: 64, jitter: 0.10 },
  { initIt: 90, damp: 0.80, reinforce: 0.005, logDamp: false, hiB: 4,  midB: 1, loB: 1, refIt: 8, tol: 0,    mode: 0, maxBT: 80, jitter: 0.12 },
];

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
  const lines = text.replace(/^\uFEFF/, '').trim().split(/\r?\n/);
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
  const ws = [0, 0, 0];
  const wn = [0, 0, 0];
  const bn = [0, 0, 0];
  const setBit = (arr, idx) => {
    if (idx < 30) arr[0] |= (1 << idx);
    else if (idx < 60) arr[1] |= (1 << (idx - 30));
    else arr[2] |= (1 << (idx - 60));
  };
  let q = 0;
  if (!impossible) {
    setBit(ws, 0);
    white[0] = 0;
    for (let k = 0; k < clue.length; k++) {
      for (let j = 0; j < clue[k]; j++) {
        setBit(bn, q);
        black[q] = q + 1;
        q++;
      }
      if (k + 1 < clue.length) {
        setBit(wn, q);
        white[q] = q + 1;
        q++;
        setBit(ws, q);
        white[q] = q;
      } else {
        setBit(ws, q);
        white[q] = q;
      }
    }
  }
  const acc = [0, 0, 0];
  setBit(acc, q);
  const words = states <= 30 ? 1 : (states <= 60 ? 2 : 3);
  const slack = length - minimum;
  const overlap = new Uint8Array(length);
  if (!impossible) {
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
    clueLen: clue.length, slack, words,
    ws0: ws[0], ws1: ws[1], ws2: ws[2],
    wn0: wn[0], wn1: wn[1], wn2: wn[2],
    bn0: bn[0], bn1: bn[1], bn2: bn[2],
    acc0: acc[0], acc1: acc[1], acc2: acc[2],
    cost: 6 * (length + 1) * states + 10 * length + 1,
    fastCost: length * words * 12 + 10,
    bpCost: Math.max(1, (slack + 1) * length * 8),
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

function bpLineFast(line, known, pIn, pOut, F, B) {
  if (line.impossible) return false;
  const n = line.length;
  const s = line.states;
  if (line.clueLen === 0) {
    for (let i = 0; i < n; i++) {
      if (known[i] === 2) return false;
      pOut[i] = 0;
    }
    return true;
  }
  const zero = line.white;
  const one = line.black;
  const slack = line.slack;
  F[0] = 1;
  for (let i = 0; i < n; i++) {
    const row = i * s;
    const next = row + s;
    const nlo = i + 1 > slack ? i + 1 - slack : 0;
    const nhi = i + 1 < s - 1 ? i + 1 : s - 1;
    for (let q = nlo; q <= nhi; q++) F[next + q] = 0;
    const kn = known[i];
    const pb = kn === 2 ? 1 : (kn === 1 ? 0 : pIn[i]);
    const pw = 1 - pb;
    let sum = 0;
    const lo = i > slack ? i - slack : 0;
    const hi = i < s - 1 ? i : s - 1;
    for (let q = lo; q <= hi; q++) {
      const v = F[row + q];
      if (v === 0) continue;
      const z = zero[q];
      if (z >= nlo && pw > 0) {
        const x = v * pw;
        F[next + z] += x;
        sum += x;
      }
      const o = one[q];
      if (o >= nlo && pb > 0) {
        const x = v * pb;
        F[next + o] += x;
        sum += x;
      }
    }
    if (sum === 0) return false;
    const inv = 1 / sum;
    for (let q = nlo; q <= nhi; q++) F[next + q] *= inv;
  }
  if (F[n * s + line.accept] === 0) return false;
  B[n * s + line.accept] = 1;
  for (let i = n - 1; i >= 0; i--) {
    const row = i * s;
    const next = row + s;
    const lo = i > slack ? i - slack : 0;
    const hi = i < s - 1 ? i : s - 1;
    const nlo = i + 1 > slack ? i + 1 - slack : 0;
    const nhi = i + 1 < s - 1 ? i + 1 : s - 1;
    const kn = known[i];
    const pb = kn === 2 ? 1 : (kn === 1 ? 0 : pIn[i]);
    const pw = 1 - pb;
    let blackMass = 0;
    let whiteMass = 0;
    let bSum = 0;
    for (let q = lo; q <= hi; q++) {
      const f = F[row + q];
      const z = zero[q];
      const bw = (z >= nlo && z <= nhi && pw > 0) ? B[next + z] : 0;
      const o = one[q];
      const bb = (o >= nlo && o <= nhi && pb > 0) ? B[next + o] : 0;
      const bv = bw * pw + bb * pb;
      B[row + q] = bv;
      bSum += bv;
      if (f > 0) {
        if (kn !== 2) whiteMass += f * bw;
        if (kn !== 1) blackMass += f * bb;
      }
    }
    if (bSum > 0) {
      const inv = 1 / bSum;
      for (let q = lo; q <= hi; q++) B[row + q] *= inv;
    }
    const tot = blackMass + whiteMass;
    pOut[i] = tot === 0 ? (kn === 2 ? 1 : (kn === 1 ? 0 : 0.5)) : blackMass / tot;
  }
  return true;
}

// V4 solver: bitmask NFA propagation + selective adaptive BP + conflict-line LNS + portfolio.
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
      const line = compileLine(puzzle.clues[id], n);
      this.lines[id] = line;
      if (line.states > maxStates) maxStates = line.states;
    }
    const area = this.width * this.height;
    this.board = new Uint8Array(area);
    this.black = new Uint32Array(this.lineCount * this.words);
    this.white = new Uint32Array(this.lineCount * this.words);
    this.unknown = new Uint16Array(this.lineCount);
    for (let id = 0; id < this.lineCount; id++) this.unknown[id] = this.lines[id].length;
    this.remaining = area;
    this.trail = new Int32Array(area);
    this.top = 0;
    this.dirty = new Uint8Array(this.lineCount).fill(1);
    this.dirtyCount = this.lineCount;
    this.bpDirty = new Uint8Array(this.lineCount);
    this.f0 = new Int32Array(this.maxLength + 1);
    this.f1 = new Int32Array(this.maxLength + 1);
    this.f2 = new Int32Array(this.maxLength + 1);
    this.dedPos = new Int32Array(this.maxLength);
    this.dedCol = new Uint8Array(this.maxLength);
    this.F = new Float64Array((this.maxLength + 1) * maxStates);
    this.B = new Float64Array((this.maxLength + 1) * maxStates);
    this.msgR2C = new Float64Array(area).fill(0.5);
    this.msgC2R = new Float64Array(area).fill(0.5);
    this.post = new Float64Array(area).fill(0.5);
    this.pIn = new Float64Array(this.maxLength);
    this.pOut = new Float64Array(this.maxLength);
    this.knBuf = new Uint8Array(this.maxLength);
    this.candBoard = new Uint8Array(area);
    this.savedBoard = new Uint8Array(area);
    this.badRow = new Uint8Array(this.height);
    this.badCol = new Uint8Array(this.width);
    this.lineBuf = new Uint8Array(this.maxLength);
    this.frameCell = new Int32Array(area);
    this.frameMark = new Int32Array(area);
    this.frameColor = new Uint8Array(area);
    this.framePhase = new Uint8Array(area);
    this.dfsCell = new Int32Array(area);
    this.dfsMark = new Int32Array(area);
    this.dfsColor = new Uint8Array(area);
    this.dfsPhase = new Uint8Array(area);
    this.lastConflictLine = -1;
  }

  enqueue(id) {
    if (this.dirty[id] === 0) {
      this.dirty[id] = 1;
      this.dirtyCount++;
    }
  }

  setCell(cell, color, source = -1) {
    const old = this.board[cell];
    if (old !== 0) return old === color;
    const r = (cell / this.width) | 0;
    const c = cell - r * this.width;
    const colId = this.height + c;
    const bits = color === 2 ? this.black : this.white;
    bits[r * this.words + (c >>> 5)] |= 1 << (c & 31);
    bits[colId * this.words + (r >>> 5)] |= 1 << (r & 31);
    this.board[cell] = color;
    this.trail[this.top++] = cell;
    this.remaining--;
    this.unknown[r]--;
    this.unknown[colId]--;
    this.bpDirty[r] = 1;
    this.bpDirty[colId] = 1;
    if (r !== source) this.enqueue(r);
    if (colId !== source) this.enqueue(colId);
    return true;
  }

  undo(mark) {
    this.dirty.fill(0);
    this.dirtyCount = 0;
    const W = this.width;
    const H = this.height;
    const words = this.words;
    while (this.top > mark) {
      const cell = this.trail[--this.top];
      const r = (cell / W) | 0;
      const c = cell - r * W;
      const colId = H + c;
      const bits = this.board[cell] === 2 ? this.black : this.white;
      bits[r * words + (c >>> 5)] &= ~(1 << (c & 31));
      bits[colId * words + (r >>> 5)] &= ~(1 << (r & 31));
      this.board[cell] = 0;
      this.remaining++;
      this.unknown[r]++;
      this.unknown[colId]++;
      this.bpDirty[r] = 1;
      this.bpDirty[colId] = 1;
    }
  }

  analyzeLine(id) {
    const line = this.lines[id];
    if (line.impossible) return -1;
    const n = line.length;
    const off = id * this.words;
    const b0w = this.black[off];
    const b1w = n > 32 ? this.black[off + 1] : 0;
    const b2w = n > 64 ? this.black[off + 2] : 0;
    const w0w = this.white[off];
    const w1w = n > 32 ? this.white[off + 1] : 0;
    const w2w = n > 64 ? this.white[off + 2] : 0;
    if ((b0w & w0w) | (b1w & w1w) | (b2w & w2w)) return -1;
    if (line.clueLen === 0) {
      if ((b0w | b1w | b2w) !== 0) return -1;
      let dc = 0;
      for (let i = 0; i < n; i++) {
        const w = i < 32 ? w0w : (i < 64 ? w1w : w2w);
        if ((w & (1 << (i & 31))) === 0) {
          this.dedPos[dc] = i;
          this.dedCol[dc++] = 1;
        }
      }
      return dc;
    }
    const F0 = this.f0;
    const ws0 = line.ws0;
    const wn0 = line.wn0;
    const bn0 = line.bn0;
    if (line.words === 1) {
      let s0 = 1;
      for (let i = 0; i < n; i++) {
        F0[i] = s0;
        const bit = 1 << (i & 31);
        const bw = i < 32 ? b0w : (i < 64 ? b1w : b2w);
        const ww = i < 32 ? w0w : (i < 64 ? w1w : w2w);
        let ns0 = 0;
        if ((bw & bit) === 0) ns0 = (s0 & ws0) | (((s0 & wn0) << 1) & MASK30);
        if ((ww & bit) === 0) ns0 |= ((s0 & bn0) << 1) & MASK30;
        if (ns0 === 0) return -1;
        s0 = ns0;
      }
      if ((s0 & line.acc0) === 0) return -1;
      let b0 = line.acc0;
      let dc = 0;
      for (let i = n - 1; i >= 0; i--) {
        const ff0 = F0[i];
        const r0 = b0 >>> 1;
        const bit = 1 << (i & 31);
        const bw = i < 32 ? b0w : (i < 64 ? b1w : b2w);
        const ww = i < 32 ? w0w : (i < 64 ? w1w : w2w);
        const allowW = (bw & bit) === 0;
        const allowB = (ww & bit) === 0;
        let nb0 = 0;
        let canW = 0;
        let canB = 0;
        if (allowW) {
          const t0 = ((b0 & ws0) | (r0 & wn0)) & ff0;
          if (t0 !== 0) { canW = 1; nb0 = t0; }
        }
        if (allowB) {
          const t0 = (r0 & bn0) & ff0;
          if (t0 !== 0) { canB = 2; nb0 |= t0; }
        }
        if (allowW && allowB && (canW | canB) !== 3) {
          this.dedPos[dc] = i;
          this.dedCol[dc++] = canW | canB;
        }
        b0 = nb0;
      }
      return dc;
    }
    const F1 = this.f1;
    const ws1 = line.ws1;
    const wn1 = line.wn1;
    const bn1 = line.bn1;
    if (line.words === 2) {
      let s0 = 1;
      let s1 = 0;
      for (let i = 0; i < n; i++) {
        F0[i] = s0;
        F1[i] = s1;
        const bit = 1 << (i & 31);
        const bw = i < 32 ? b0w : (i < 64 ? b1w : b2w);
        const ww = i < 32 ? w0w : (i < 64 ? w1w : w2w);
        let ns0 = 0;
        let ns1 = 0;
        if ((bw & bit) === 0) {
          const t0 = s0 & wn0;
          const t1 = s1 & wn1;
          ns0 = (s0 & ws0) | ((t0 << 1) & MASK30);
          ns1 = (s1 & ws1) | ((t1 << 1) & MASK30) | (t0 >>> 29);
        }
        if ((ww & bit) === 0) {
          const t0 = s0 & bn0;
          const t1 = s1 & bn1;
          ns0 |= (t0 << 1) & MASK30;
          ns1 |= ((t1 << 1) & MASK30) | (t0 >>> 29);
        }
        if ((ns0 | ns1) === 0) return -1;
        s0 = ns0;
        s1 = ns1;
      }
      if (((s0 & line.acc0) | (s1 & line.acc1)) === 0) return -1;
      let b0 = line.acc0;
      let b1 = line.acc1;
      let dc = 0;
      for (let i = n - 1; i >= 0; i--) {
        const ff0 = F0[i];
        const ff1 = F1[i];
        const r0 = (b0 >>> 1) | ((b1 & 1) << 29);
        const r1 = b1 >>> 1;
        const bit = 1 << (i & 31);
        const bw = i < 32 ? b0w : (i < 64 ? b1w : b2w);
        const ww = i < 32 ? w0w : (i < 64 ? w1w : w2w);
        const allowW = (bw & bit) === 0;
        const allowB = (ww & bit) === 0;
        let nb0 = 0;
        let nb1 = 0;
        let canW = 0;
        let canB = 0;
        if (allowW) {
          const t0 = ((b0 & ws0) | (r0 & wn0)) & ff0;
          const t1 = ((b1 & ws1) | (r1 & wn1)) & ff1;
          if ((t0 | t1) !== 0) { canW = 1; nb0 = t0; nb1 = t1; }
        }
        if (allowB) {
          const t0 = (r0 & bn0) & ff0;
          const t1 = (r1 & bn1) & ff1;
          if ((t0 | t1) !== 0) { canB = 2; nb0 |= t0; nb1 |= t1; }
        }
        if (allowW && allowB && (canW | canB) !== 3) {
          this.dedPos[dc] = i;
          this.dedCol[dc++] = canW | canB;
        }
        b0 = nb0;
        b1 = nb1;
      }
      return dc;
    }
    const F2 = this.f2;
    const ws2 = line.ws2;
    const wn2 = line.wn2;
    const bn2 = line.bn2;
    let s0 = 1;
    let s1 = 0;
    let s2 = 0;
    for (let i = 0; i < n; i++) {
      F0[i] = s0;
      F1[i] = s1;
      F2[i] = s2;
      const bit = 1 << (i & 31);
      const bw = i < 32 ? b0w : (i < 64 ? b1w : b2w);
      const ww = i < 32 ? w0w : (i < 64 ? w1w : w2w);
      let ns0 = 0;
      let ns1 = 0;
      let ns2 = 0;
      if ((bw & bit) === 0) {
        const t0 = s0 & wn0;
        const t1 = s1 & wn1;
        const t2 = s2 & wn2;
        ns0 = (s0 & ws0) | ((t0 << 1) & MASK30);
        ns1 = (s1 & ws1) | ((t1 << 1) & MASK30) | (t0 >>> 29);
        ns2 = (s2 & ws2) | ((t2 << 1) & MASK30) | (t1 >>> 29);
      }
      if ((ww & bit) === 0) {
        const t0 = s0 & bn0;
        const t1 = s1 & bn1;
        const t2 = s2 & bn2;
        ns0 |= (t0 << 1) & MASK30;
        ns1 |= ((t1 << 1) & MASK30) | (t0 >>> 29);
        ns2 |= ((t2 << 1) & MASK30) | (t1 >>> 29);
      }
      if ((ns0 | ns1 | ns2) === 0) return -1;
      s0 = ns0;
      s1 = ns1;
      s2 = ns2;
    }
    if (((s0 & line.acc0) | (s1 & line.acc1) | (s2 & line.acc2)) === 0) return -1;
    let b0 = line.acc0;
    let b1 = line.acc1;
    let b2 = line.acc2;
    let dc = 0;
    for (let i = n - 1; i >= 0; i--) {
      const ff0 = F0[i];
      const ff1 = F1[i];
      const ff2 = F2[i];
      const r0 = (b0 >>> 1) | ((b1 & 1) << 29);
      const r1 = (b1 >>> 1) | ((b2 & 1) << 29);
      const r2 = b2 >>> 1;
      const bit = 1 << (i & 31);
      const bw = i < 32 ? b0w : (i < 64 ? b1w : b2w);
      const ww = i < 32 ? w0w : (i < 64 ? w1w : w2w);
      const allowW = (bw & bit) === 0;
      const allowB = (ww & bit) === 0;
      let nb0 = 0;
      let nb1 = 0;
      let nb2 = 0;
      let canW = 0;
      let canB = 0;
      if (allowW) {
        const t0 = ((b0 & ws0) | (r0 & wn0)) & ff0;
        const t1 = ((b1 & ws1) | (r1 & wn1)) & ff1;
        const t2 = ((b2 & ws2) | (r2 & wn2)) & ff2;
        if ((t0 | t1 | t2) !== 0) { canW = 1; nb0 = t0; nb1 = t1; nb2 = t2; }
      }
      if (allowB) {
        const t0 = (r0 & bn0) & ff0;
        const t1 = (r1 & bn1) & ff1;
        const t2 = (r2 & bn2) & ff2;
        if ((t0 | t1 | t2) !== 0) { canB = 2; nb0 |= t0; nb1 |= t1; nb2 |= t2; }
      }
      if (allowW && allowB && (canW | canB) !== 3) {
        this.dedPos[dc] = i;
        this.dedCol[dc++] = canW | canB;
      }
      b0 = nb0;
      b1 = nb1;
      b2 = nb2;
    }
    return dc;
  }

  // 1 fixed point, -1 contradiction, 0 deterministic budget exhausted.
  propagate(budget) {
    const H = this.height;
    const W = this.width;
    const lc = this.lineCount;
    while (this.dirtyCount > 0) {
      let bestId = -1;
      let bestKey = 1e9;
      for (let id = 0; id < lc; id++) {
        if (this.dirty[id] === 0) continue;
        const key = (this.unknown[id] << 8) + this.lines[id].slack;
        if (key < bestKey) {
          bestKey = key;
          bestId = id;
        }
      }
      const line = this.lines[bestId];
      // Charge before clearing dirty flag so interrupted preparation is resumable.
      if (!budget.take(line.fastCost)) return 0;
      this.dirty[bestId] = 0;
      this.dirtyCount--;
      const dc = this.analyzeLine(bestId);
      if (dc < 0) {
        this.lastConflictLine = bestId;
        return -1;
      }
      for (let k = 0; k < dc; k++) {
        const p2 = this.dedPos[k];
        const cell = bestId < H ? bestId * W + p2 : p2 * W + bestId - H;
        if (!this.setCell(cell, this.dedCol[k], bestId)) {
          this.lastConflictLine = bestId;
          return -1;
        }
      }
    }
    return 1;
  }

  // Selective dirty-line belief propagation with optional log-damping & reinforcement.
  // Returns 2 solved, 1 converged/iter-limit, 0 budget exhausted, -1 contradiction.
  runBP(iters, damp, reinforce, logDamp, budget, fullAll, deltaTol) {
    const W = this.width;
    const H = this.height;
    const area = W * H;
    const eps = 1e-10;
    if (fullAll) this.bpDirty.fill(1);
    for (let it = 0; it < iters; it++) {
      let maxDiff = 0;
      let anyUpdated = false;
      const g = reinforce > 0 ? Math.min(0.45, reinforce * (it + 1)) : 0;
      for (let r = 0; r < H; r++) {
        if (this.unknown[r] === 0 || (!fullAll && this.bpDirty[r] === 0)) continue;
        const line = this.lines[r];
        if (!budget.take(line.bpCost)) return 0;
        this.bpDirty[r] = 0;
        anyUpdated = true;
        const base = r * W;
        for (let c = 0; c < W; c++) {
          const cell = base + c;
          this.knBuf[c] = this.board[cell];
          let m = this.msgC2R[cell];
          if (g > 0 && this.board[cell] === 0) {
            const pp = this.post[cell];
            const a = m * Math.pow(pp, g);
            const b = (1 - m) * Math.pow(1 - pp, g);
            m = Math.max(eps, Math.min(1 - eps, a / (a + b)));
          }
          this.pIn[c] = m;
        }
        if (!bpLineFast(line, this.knBuf, this.pIn, this.pOut, this.F, this.B)) return -1;
        for (let c = 0; c < W; c++) {
          const cell = base + c;
          if (this.board[cell] !== 0) continue;
          const cl = Math.max(eps, Math.min(1 - eps, this.pOut[c]));
          let nv;
          if (!logDamp) {
            nv = damp * this.msgR2C[cell] + (1 - damp) * cl;
          } else {
            const old = this.msgR2C[cell];
            const ln = damp * Math.log(old / (1 - old)) + (1 - damp) * Math.log(cl / (1 - cl));
            const e = Math.exp(ln > 24 ? 24 : (ln < -24 ? -24 : ln));
            nv = e / (1 + e);
          }
          const d = Math.abs(nv - this.msgR2C[cell]);
          if (d > maxDiff) maxDiff = d;
          if (d > deltaTol) this.bpDirty[H + c] = 1;
          this.msgR2C[cell] = nv;
        }
      }
      for (let c = 0; c < W; c++) {
        if (this.unknown[H + c] === 0 || (!fullAll && this.bpDirty[H + c] === 0)) continue;
        const line = this.lines[H + c];
        if (!budget.take(line.bpCost)) return 0;
        this.bpDirty[H + c] = 0;
        anyUpdated = true;
        for (let r = 0; r < H; r++) {
          const cell = r * W + c;
          this.knBuf[r] = this.board[cell];
          let m = this.msgR2C[cell];
          if (g > 0 && this.board[cell] === 0) {
            const pp = this.post[cell];
            const a = m * Math.pow(pp, g);
            const b = (1 - m) * Math.pow(1 - pp, g);
            m = Math.max(eps, Math.min(1 - eps, a / (a + b)));
          }
          this.pIn[r] = m;
        }
        if (!bpLineFast(line, this.knBuf, this.pIn, this.pOut, this.F, this.B)) return -1;
        for (let r = 0; r < H; r++) {
          const cell = r * W + c;
          if (this.board[cell] !== 0) continue;
          const cl = Math.max(eps, Math.min(1 - eps, this.pOut[r]));
          let nv;
          if (!logDamp) {
            nv = damp * this.msgC2R[cell] + (1 - damp) * cl;
          } else {
            const old = this.msgC2R[cell];
            const ln = damp * Math.log(old / (1 - old)) + (1 - damp) * Math.log(cl / (1 - cl));
            const e = Math.exp(ln > 24 ? 24 : (ln < -24 ? -24 : ln));
            nv = e / (1 + e);
          }
          const d = Math.abs(nv - this.msgC2R[cell]);
          if (d > maxDiff) maxDiff = d;
          if (d > deltaTol) this.bpDirty[r] = 1;
          this.msgC2R[cell] = nv;
        }
      }
      fullAll = false;
      if (g > 0) {
        for (let i = 0; i < area; i++) {
          if (this.board[i] !== 0) {
            this.post[i] = this.board[i] === 2 ? 1 : 0;
            continue;
          }
          const a = this.msgR2C[i];
          const b = this.msgC2R[i];
          const den = a * b + (1 - a) * (1 - b);
          this.post[i] = den === 0 ? 0.5 : (a * b) / den;
        }
        this.bpDirty.fill(1);
      }
      if (!anyUpdated || (reinforce === 0 && maxDiff < 1e-4)) break;
      if ((it & 15) === 15 && maxDiff < 0.02) {
        for (let i = 0; i < area; i++) {
          this.candBoard[i] = this.board[i] !== 0 ? this.board[i] :
            ((this.msgR2C[i] * this.msgC2R[i] >= (1 - this.msgR2C[i]) * (1 - this.msgC2R[i])) ? 2 : 1);
        }
        if (validateSolution(this.puzzle, this.candBoard)) {
          this.board.set(this.candBoard);
          this.remaining = 0;
          return 2;
        }
      }
    }
    return 1;
  }

  // Conflict-line LNS repair: keep ultra-confident cells off violated lines, then solve hole by exact DFS.
  // Returns 2 solved, 1 not repaired (restored to rootMark), 0 budget exhausted (restored to rootMark).
  tryLNSRepair(rootMark, budget) {
    const W = this.width;
    const H = this.height;
    const area = W * H;
    if (!budget.take(2 * area)) {
      this.undo(rootMark);
      return 0;
    }
    for (let i = 0; i < area; i++) {
      this.candBoard[i] = this.board[i] !== 0 ? this.board[i] :
        ((this.msgR2C[i] * this.msgC2R[i] >= (1 - this.msgR2C[i]) * (1 - this.msgC2R[i])) ? 2 : 1);
    }
    if (validateSolution(this.puzzle, this.candBoard)) {
      this.board.set(this.candBoard);
      this.remaining = 0;
      return 2;
    }
    const badRow = this.badRow;
    const badCol = this.badCol;
    const buf = this.lineBuf;
    badRow.fill(0);
    badCol.fill(0);
    let badR = 0;
    let badC = 0;
    for (let r = 0; r < H; r++) {
      const base = r * W;
      for (let c = 0; c < W; c++) buf[c] = this.candBoard[base + c];
      const act = runs(buf.subarray(0, W));
      const exp = this.puzzle.clues[r];
      let mismatch = act.length !== exp.length;
      if (!mismatch) {
        for (let k = 0; k < act.length; k++) {
          if (act[k] !== exp[k]) { mismatch = true; break; }
        }
      }
      if (mismatch) { badRow[r] = 1; badR++; }
    }
    for (let c = 0; c < W; c++) {
      for (let r = 0; r < H; r++) buf[r] = this.candBoard[r * W + c];
      const act = runs(buf.subarray(0, H));
      const exp = this.puzzle.clues[H + c];
      let mismatch = act.length !== exp.length;
      if (!mismatch) {
        for (let k = 0; k < act.length; k++) {
          if (act[k] !== exp[k]) { mismatch = true; break; }
        }
      }
      if (mismatch) { badCol[c] = 1; badC++; }
    }
    if (badR > 25 || badC > 25) {
      this.undo(rootMark);
      return 1;
    }
    this.savedBoard.set(this.candBoard);
    const keepConfThresholds = [14.0, 20.0];
    for (let t = 0; t < keepConfThresholds.length; t++) {
      const thr = keepConfThresholds[t];
      this.undo(rootMark);
      let ok = true;
      for (let r = 0; r < H; r++) {
        if (badRow[r] !== 0) continue;
        const base = r * W;
        for (let c = 0; c < W; c++) {
          if (badCol[c] !== 0) continue;
          const i = base + c;
          if (this.board[i] !== 0) continue;
          const a = this.msgR2C[i];
          const b = this.msgC2R[i];
          const la = Math.log(a / (1 - a));
          const lb = Math.log(b / (1 - b));
          if (la * lb > 0 && Math.min(Math.abs(la), Math.abs(lb)) >= thr) {
            if (!this.setCell(i, this.savedBoard[i])) { ok = false; break; }
          }
        }
        if (!ok) break;
      }
      if (!ok) continue;
      const st = this.propagate(budget);
      if (st === 0) {
        this.undo(rootMark);
        return 0;
      }
      if (st < 0) continue;
      if (this.remaining === 0 && validateSolution(this.puzzle, this.board)) return 2;
      if (this.remaining <= 1000) {
        const sub = this.exactSmallDFS(budget, 2000);
        if (sub === 2 && validateSolution(this.puzzle, this.board)) return 2;
        if (sub === 0) {
          this.undo(rootMark);
          return 0;
        }
      }
    }
    this.undo(rootMark);
    return 1;
  }

  // Exact iterative DFS with deterministic line ordering & BP value preference.
  // Returns 2 solved, 0 budget exhausted, -1 unsat, -2 backtrack limit reached.
  exactSmallDFS(budget, maxBT) {
    const fCell = this.dfsCell;
    const fCol = this.dfsColor;
    const fMark = this.dfsMark;
    const fPhase = this.dfsPhase;
    let depth = 0;
    let bt = 0;
    let st = 1;
    const startMark = this.top;
    while (true) {
      if (st === 0) {
        this.undo(startMark);
        return 0;
      }
      if (st === 1) {
        if (this.remaining === 0) return 2;
        if (!budget.takeNode()) {
          this.undo(startMark);
          return 0;
        }
        let bestLine = -1;
        let bestKey = 1e9;
        for (let id = 0; id < this.lineCount; id++) {
          if (this.unknown[id] > 0) {
            const key = (this.unknown[id] << 8) + this.lines[id].slack;
            if (key < bestKey) {
              bestKey = key;
              bestLine = id;
            }
          }
        }
        let cell = -1;
        if (bestLine < this.height) {
          const base = bestLine * this.width;
          for (let c = 0; c < this.width; c++) {
            if (this.board[base + c] === 0) { cell = base + c; break; }
          }
        } else {
          const c = bestLine - this.height;
          for (let r = 0; r < this.height; r++) {
            if (this.board[r * this.width + c] === 0) { cell = r * this.width + c; break; }
          }
        }
        const a = this.msgR2C[cell];
        const b = this.msgC2R[cell];
        const col = (a * b >= (1 - a) * (1 - b)) ? 2 : 1;
        fCell[depth] = cell;
        fCol[depth] = col;
        fMark[depth] = this.top;
        fPhase[depth] = 0;
        depth++;
        this.setCell(cell, col);
        st = this.propagate(budget);
        continue;
      }
      bt++;
      if (bt > maxBT) {
        this.undo(startMark);
        return -2;
      }
      let resumed = false;
      while (depth > 0) {
        const fr = depth - 1;
        this.undo(fMark[fr]);
        if (fPhase[fr] === 0) {
          if (!budget.takeNode()) {
            this.undo(startMark);
            return 0;
          }
          fPhase[fr] = 1;
          this.setCell(fCell[fr], 3 - fCol[fr]);
          st = this.propagate(budget);
          resumed = true;
          break;
        }
        depth--;
      }
      if (!resumed) {
        this.undo(startMark);
        return -1;
      }
    }
  }

  pickBestBPCell(mode) {
    const area = this.width * this.height;
    let bestCell = -1;
    let bestScore = -1e9;
    let bestCol = 2;
    let bestMinL = 0;
    for (let i = 0; i < area; i++) {
      if (this.board[i] !== 0) continue;
      const a = this.msgR2C[i];
      const b = this.msgC2R[i];
      const la = Math.log(a / (1 - a));
      const lb = Math.log(b / (1 - b));
      const ltot = la + lb;
      const agree = la * lb > 0;
      const minL = agree ? Math.min(Math.abs(la), Math.abs(lb)) : -Math.min(Math.abs(la), Math.abs(lb));
      const r = (i / this.width) | 0;
      const c = i - r * this.width;
      const lu = Math.min(this.unknown[r], this.unknown[this.height + c]);
      const sc = mode === 0
        ? (agree ? minL * 10 : -100) + Math.abs(ltot) - lu * 0.001
        : Math.abs(ltot) - lu * 0.01;
      if (sc > bestScore) {
        bestScore = sc;
        bestCell = i;
        bestCol = ltot >= 0 ? 2 : 1;
        bestMinL = minL;
      }
    }
    return { cell: bestCell, col: bestCol, minL: bestMinL };
  }

  search(budget) {
    const initSt = this.propagate(budget);
    if (initSt !== 1) return initSt === 0 ? 'budget' : 'unsat';
    if (this.remaining === 0) {
      if (!validateSolution(this.puzzle, this.board)) throw new Error('Invalid completed board');
      return 'solved';
    }

    if (this.remaining <= 64) {
      const r = this.exactSmallDFS(budget, 20000);
      if (r === 2) {
        if (!validateSolution(this.puzzle, this.board)) throw new Error('Invalid completed board');
        return 'solved';
      }
      if (r === 0 || r === -1) return r === 0 ? 'budget' : 'unsat';
    }

    const rootMark = this.top;
    const area = this.width * this.height;
    const fCell = this.frameCell;
    const fCol = this.frameColor;
    const fMark = this.frameMark;
    const fPhase = this.framePhase;

    for (let att = 0; att < PORTFOLIO.length; att++) {
      if (budget.used >= budget.limit || budget.nodes >= budget.nodeLimit) {
        this.undo(rootMark);
        return 'budget';
      }
      const cfg = PORTFOLIO[att];
      this.undo(rootMark);
      if (cfg.jitter === 0) {
        this.msgR2C.fill(0.5);
        this.msgC2R.fill(0.5);
      } else {
        // Fixed-seed deterministic LCG symmetry-breaking jitter.
        let h = ((att + 1) * 2654435761) >>> 0;
        for (let i = 0; i < area; i++) {
          h = (Math.imul(h, 1664525) + 1013904223) >>> 0;
          const j = ((h >>> 24) / 256 - 0.5) * cfg.jitter * 2;
          this.msgR2C[i] = 0.5 + j;
          this.msgC2R[i] = 0.5 - j;
        }
      }
      this.post.fill(0.5);

      const bpSt = this.runBP(cfg.initIt, cfg.damp, cfg.reinforce, cfg.logDamp, budget, true, cfg.tol);
      if (bpSt === 2) return 'solved';
      if (bpSt === 0) {
        this.undo(rootMark);
        return 'budget';
      }
      if (bpSt < 0) continue;

      const lns = this.tryLNSRepair(rootMark, budget);
      if (lns === 2) return 'solved';
      if (lns === 0) {
        this.undo(rootMark);
        return 'budget';
      }

      let depth = 0;
      let bt = 0;
      let stepsSinceBP = 0;
      let st = 1;
      while (true) {
        if (st === 0) {
          this.undo(rootMark);
          return 'budget';
        }
        if (st === 1) {
          if (this.remaining === 0) {
            if (!validateSolution(this.puzzle, this.board)) throw new Error('Invalid completed board');
            return 'solved';
          }
          if (this.remaining <= 48) {
            const sub = this.exactSmallDFS(budget, 300);
            if (sub === 2 && validateSolution(this.puzzle, this.board)) return 'solved';
            if (sub === 0) {
              this.undo(rootMark);
              return 'budget';
            }
            if (sub === -1) { st = -1; continue; }
          }

          let pick = this.pickBestBPCell(cfg.mode);
          const needRef = (pick.minL < 6 && stepsSinceBP >= cfg.loB) ||
                          (pick.minL < 14 && stepsSinceBP >= cfg.midB) ||
                          (stepsSinceBP >= cfg.hiB);
          if (needRef && this.remaining > 16) {
            const rSt = this.runBP(cfg.refIt, cfg.damp, cfg.reinforce, cfg.logDamp, budget, cfg.tol === 0, cfg.tol);
            stepsSinceBP = 0;
            if (rSt === 2) return 'solved';
            if (rSt === 0) {
              this.undo(rootMark);
              return 'budget';
            }
            if (rSt < 0) { st = -1; continue; }
            pick = this.pickBestBPCell(cfg.mode);
          }

          if (!budget.takeNode()) {
            this.undo(rootMark);
            return 'budget';
          }
          fCell[depth] = pick.cell;
          fCol[depth] = pick.col;
          fMark[depth] = this.top;
          fPhase[depth] = 0;
          depth++;
          stepsSinceBP++;
          this.setCell(pick.cell, pick.col);
          st = this.propagate(budget);
          continue;
        }
        bt++;
        if (bt > cfg.maxBT) {
          const lns2 = this.tryLNSRepair(rootMark, budget);
          if (lns2 === 2) return 'solved';
          if (lns2 === 0) {
            this.undo(rootMark);
            return 'budget';
          }
          break;
        }
        let resumed = false;
        while (depth > 0) {
          const fr = depth - 1;
          this.undo(fMark[fr]);
          if (fPhase[fr] === 0) {
            if (!budget.takeNode()) {
              this.undo(rootMark);
              return 'budget';
            }
            fPhase[fr] = 1;
            this.setCell(fCell[fr], 3 - fCol[fr]);
            st = this.propagate(budget);
            resumed = true;
            break;
          }
          depth--;
        }
        if (!resumed) {
          this.undo(rootMark);
          return 'unsat';
        }
      }
    }

    // Fallback to exact DFS with remaining deterministic budget if portfolio did not finish.
    this.undo(rootMark);
    const fb = this.exactSmallDFS(budget, Number.MAX_SAFE_INTEGER);
    if (fb === 2) {
      if (!validateSolution(this.puzzle, this.board)) throw new Error('Invalid completed board');
      return 'solved';
    }
    this.undo(rootMark);
    return fb === -1 ? 'unsat' : 'budget';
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
    solver.maxLength >= 60 ? 500_000 : 150_000));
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
