// The engine's simulated shot map: a game (or many) of this exact matchup,
// played out from the model's own predictions — no real shots involved.
//
// Every heat-map grid point carries two model outputs. `attainability` is the
// predicted share of the shooter's diet from that point's SUB-zone (the wide
// zones split into centre and wing, the same share repeated on every point
// in it), and `make_probability` is the chance a shot from that spot goes
// in. A simulated shot picks a sub-zone by the shares, a spot in it, and a
// make or a miss by that spot's probability. Seeded, so the same matchup
// always plays out the same way until someone asks for a new game.

import type { HeatmapPoint } from "./shot-vision-data";
import { CORNER_JOIN_Y, FT } from "@/components/shot-vision/engine/court/geometry";

/** Shots in one simulated game: about a starter's night. A stand-in volume,
 *  not this player's — the engine predicts where and how well, not how often. */
export const SHOTS_PER_GAME = 20;

type SubZone = {
  key: string;
  zone: string;
  share: number;
  points: number[];
  meanProb: number;
  meanExpectedPoints: number;
};

export type ShotModel = {
  subZones: SubZone[];
  /** Share-weighted make rate over the predicted diet. */
  expectedFgPct: number;
  /** Share-weighted points per shot. */
  expectedPointsPerShot: number;
  /** Per NBA zone: the model's share of shots and make rate there. */
  zones: { zone: string; share: number; fgPct: number }[];
};

const pointsFor = (p: HeatmapPoint) => (p.shot_type.startsWith("3") ? 3 : 2);

/** The model's predicted shot diet and make rates, from the scored grid.
 *  Null when there is no diet to simulate (no attainability model). */
export function shotModel(points: HeatmapPoint[]): ShotModel | null {
  const groups = new Map<string, SubZone>();
  points.forEach((p, i) => {
    // An older backend sent no sub_zone; points in one sub-zone share one
    // attainability value, so zone + value names the same group.
    const key = p.sub_zone ?? `${p.zone}|${p.attainability}`;
    let g = groups.get(key);
    if (!g) {
      g = {
        key,
        zone: p.zone,
        share: p.attainability ?? NaN,
        points: [],
        meanProb: 0,
        meanExpectedPoints: 0,
      };
      groups.set(key, g);
    }
    g.points.push(i);
  });
  const subZones = [...groups.values()].filter((g) => Number.isFinite(g.share) && g.share > 0);
  // The model scores each sub-zone's share separately; they come out summing
  // to roughly, not exactly, one.
  const total = subZones.reduce((s, g) => s + g.share, 0);
  if (!subZones.length || total <= 0) return null;
  for (const g of subZones) {
    g.share /= total;
    g.meanProb = g.points.reduce((s, i) => s + points[i].make_probability, 0) / g.points.length;
    g.meanExpectedPoints =
      g.points.reduce((s, i) => s + points[i].make_probability * pointsFor(points[i]), 0) /
      g.points.length;
  }
  const byZone = new Map<string, { share: number; made: number }>();
  for (const g of subZones) {
    const z = byZone.get(g.zone) ?? { share: 0, made: 0 };
    z.share += g.share;
    z.made += g.share * g.meanProb;
    byZone.set(g.zone, z);
  }
  return {
    subZones,
    expectedFgPct: subZones.reduce((s, g) => s + g.share * g.meanProb, 0),
    expectedPointsPerShot: subZones.reduce((s, g) => s + g.share * g.meanExpectedPoints, 0),
    zones: [...byZone.entries()].map(([zone, z]) => ({
      zone,
      share: z.share,
      fgPct: z.made / z.share,
    })),
  };
}

// ── Randomness ──────────────────────────────────────────────────────────────
export function seedFrom(text: string): number {
  // FNV-1a.
  let h = 2166136261;
  for (let i = 0; i < text.length; i++) {
    h ^= text.charCodeAt(i);
    h = Math.imul(h, 16777619);
  }
  return h >>> 0;
}

function mulberry32(seed: number) {
  let a = seed;
  return () => {
    a = (a + 0x6d2b79f5) | 0;
    let t = Math.imul(a ^ (a >>> 15), 1 | a);
    t = (t + Math.imul(t ^ (t >>> 7), 61 | t)) ^ t;
    return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
  };
}

// ── Placing a shot ──────────────────────────────────────────────────────────
/** Coarse court region of a spot (tenths of a foot, hoop-centred), so a
 *  jittered shot never crosses a line into a different kind of shot. */
function region(x: number, y: number): "rim" | "paint" | "mid" | "three" {
  const fx = x / 10;
  const fy = y / 10;
  if (Math.abs(fx) >= FT.cornerThreeX && fy <= CORNER_JOIN_Y) return "three";
  if (Math.hypot(fx, fy) >= FT.arcRadius && fy > CORNER_JOIN_Y) return "three";
  if (Math.hypot(fx, fy) <= FT.restrictedRadius) return "rim";
  if (Math.abs(fx) <= FT.laneWidth / 2 && fy <= FT.laneDepth - FT.hoopFromBaseline) return "paint";
  return "mid";
}

// The grid's points sit about 1.25 ft apart; spreading each shot up to this
// far off its point turns a lattice of stacked dots into a shot chart.
const JITTER = 12; // tenths of a foot
const SIDELINE = 247;
const BASELINE = -48;

function place(p: HeatmapPoint, rand: () => number): [number, number] {
  const home = region(p.loc_x, p.loc_y);
  for (let tries = 0; tries < 6; tries++) {
    const r = JITTER * Math.sqrt(rand());
    const a = rand() * Math.PI * 2;
    const x = p.loc_x + r * Math.cos(a);
    const y = p.loc_y + r * Math.sin(a);
    if (Math.abs(x) <= SIDELINE && y >= BASELINE && region(x, y) === home) return [x, y];
  }
  return [p.loc_x, p.loc_y];
}

export type Simulation = {
  /** [loc_x, loc_y, made, period or game] per shot, in order — the shot
   *  replay's format. One game counts quarters; several count games. */
  shots: [number, number, number, number][];
  /** The grid point each shot came from, for the shot-detail panel. */
  pointIndex: number[];
  attempts: number;
  makes: number;
  games: number;
};

export function simulate(
  points: HeatmapPoint[],
  model: ShotModel,
  games: number,
  seed: number,
): Simulation {
  const rand = mulberry32(seed);
  const n = games * SHOTS_PER_GAME;
  const cumulative: number[] = [];
  model.subZones.reduce((s, g) => {
    cumulative.push(s + g.share);
    return s + g.share;
  }, 0);
  const shots: Simulation["shots"] = [];
  const pointIndex: number[] = [];
  let makes = 0;
  for (let i = 0; i < n; i++) {
    const u = rand();
    // Rounding can leave the last cumulative share a hair under 1.
    let k = cumulative.findIndex((c) => u < c);
    if (k < 0) k = model.subZones.length - 1;
    const g = model.subZones[k];
    const idx = g.points[Math.floor(rand() * g.points.length)];
    const p = points[idx];
    const [x, y] = place(p, rand);
    const made = rand() < p.make_probability ? 1 : 0;
    makes += made;
    const unit = games === 1 ? Math.floor((i * 4) / n) + 1 : Math.floor(i / SHOTS_PER_GAME) + 1;
    shots.push([x, y, made, unit]);
    pointIndex.push(idx);
  }
  return { shots, pointIndex, attempts: n, makes, games };
}
