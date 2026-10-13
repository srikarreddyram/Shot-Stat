import { ReactNode, useEffect, useRef, useState } from "react";
import {
  FetchState,
  ShotChange,
  ShotChangeZone,
  ShotGrid,
  ShotMapData,
  ShotMapGroup,
  ShotMapZone,
  ShotList,
  ShotMetric,
  SubsetMap,
  ZONE_SHORT,
  useShotMap,
} from "../../lib/shot-maps";
import { ShotFilter, ShotReplay } from "./ShotReplay";
import { drawCourtLines, drawHardwood, fillZone } from "../shot-vision/engine/court/courtDrawing";
import {
  COURT_AREA_H,
  COURT_CW,
  DIVERGING_RAMP,
  HEAT_RAMP,
  LEGEND_BG,
  LEGEND_H,
  divergingColor,
  heatColor,
  heatSwatch,
} from "../shot-vision/engine/court/geometry";
import { formatStat, percentileOf, rankOf } from "../../lib/stat-engine";
import {
  C,
  Card,
  ChartHeader,
  Chips,
  F,
  MiniTable,
  NUM,
  RankPill,
  Segmented,
  ViewMode,
  useViewMode,
} from "./ui";

// Shot maps on the Stat Engine profiles: where a player (or a team, or its
// opponents) shoots from, and how well in each zone compared with the
// league. The statistics (smoothing, the shrinkage toward the league, why
// efficiency is shown by zone rather than spot by spot, and the like-for-like
// league baselines) all live server-side in src/inference/shot_maps.py; this
// file only paints the results onto the same hardwood court the engine uses
// (courtDrawing.ts), with the same multiply tint so the wood shows through.

/** ±6 percentage points spans the whole diverging ramp: the true spread
 *  between players in any zone is only 3-5.5 points (shot_maps.py), so a
 *  wider scale would leave every map pale. Fixed rather than fitted per
 *  player, so the same colour means the same gap on every map. */
const VS_LEAGUE_SCALE = 0.06;

/** Below this many shots a subset's headline gap is shown but not coloured:
 *  two dunks are not a dunking record. */
const SMALL_SAMPLE = 25;

// The Stat Engine's own zone FG% columns, for the league rank.
const ZONE_SLUG: Record<string, string> = {
  "Restricted Area": "rim",
  "In The Paint (Non-RA)": "paint",
  "Mid-Range": "midrange",
  "Left Corner 3": "left_corner3",
  "Right Corner 3": "right_corner3",
  "Above the Break 3": "above_break3",
};

// ── Painting ─────────────────────────────────────────────────────────────────
type Paint =
  | { kind: "frequency"; grid: ShotGrid; values: (number | null)[] }
  | { kind: "vs_league"; zones: ShotMapZone[] }
  | {
      kind: "change";
      grid: ShotGrid;
      values: (number | null)[];
      confidence: (number | null)[];
      scale: number;
    };

/** Lay an offscreen layer onto the court area as a multiply tint, so the
 *  wood's grain and seams show through at every intensity. */
function multiplyOnto(ctx: CanvasRenderingContext2D, layer: CanvasImageSource, blur: string) {
  ctx.save();
  ctx.beginPath();
  ctx.rect(0, 0, COURT_CW, COURT_AREA_H);
  ctx.clip();
  ctx.imageSmoothingEnabled = true;
  ctx.imageSmoothingQuality = "high";
  ctx.filter = blur;
  ctx.globalCompositeOperation = "multiply";
  ctx.drawImage(layer, 0, 0, COURT_CW, COURT_AREA_H);
  ctx.restore();
}

/** A per-square-foot field (baseline row first) → a small image, coloured
 *  and faded by `shade`, then blurred up onto the court. */
function paintField(
  ctx: CanvasRenderingContext2D,
  grid: ShotGrid,
  shade: (i: number) => { r: number; g: number; b: number; a: number } | null,
) {
  const { nx, ny } = grid;
  const field = ctx.createImageData(nx, ny);
  for (let iy = 0; iy < ny; iy++) {
    for (let ix = 0; ix < nx; ix++) {
      const c = shade(iy * nx + ix);
      if (!c) continue;
      const px = ((ny - 1 - iy) * nx + ix) * 4; // canvas rows run top-down
      field.data[px] = c.r;
      field.data[px + 1] = c.g;
      field.data[px + 2] = c.b;
      field.data[px + 3] = Math.round(246 * c.a);
    }
  }
  const tmp = document.createElement("canvas");
  tmp.width = nx;
  tmp.height = ny;
  tmp.getContext("2d")!.putImageData(field, 0, 0);
  multiplyOnto(ctx, tmp, "blur(3px)");
}

function paint(ctx: CanvasRenderingContext2D, p: Paint) {
  if (p.kind === "frequency") {
    let max = 1e-9;
    for (const v of p.values) if (v != null && v > max) max = v;
    paintField(ctx, p.grid, (i) => {
      // A power below 1 lifts the arc out from under the rim, which
      // otherwise takes most of the range for any player who drives.
      const t = Math.pow((p.values[i] ?? 0) / max, 0.6);
      return { ...heatColor(t), a: Math.min(1, t / 0.12) };
    });
  } else if (p.kind === "change") {
    paintField(ctx, p.grid, (i) => {
      const t = (p.values[i] ?? 0) / Math.max(p.scale, 1e-9);
      // Only changes well beyond sampling noise show (shot_maps.py).
      return {
        ...divergingColor(Math.sign(t) * Math.pow(Math.min(1, Math.abs(t)), 0.6)),
        a: p.confidence[i] ?? 0,
      };
    });
  } else {
    // Each zone filled in its own shape, by its adjusted gap to the league,
    // faded where few shots are behind it.
    const layer = document.createElement("canvas");
    layer.width = COURT_CW;
    layer.height = COURT_AREA_H;
    const lctx = layer.getContext("2d")!;
    for (const z of p.zones) {
      if (z.vs_league_adjusted == null || z.support <= 0) continue;
      const { r, g, b } = divergingColor(z.vs_league_adjusted / VS_LEAGUE_SCALE);
      fillZone(lctx, z.zone, `rgba(${r}, ${g}, ${b}, ${(0.96 * z.support).toFixed(3)})`);
    }
    multiplyOnto(ctx, layer, "blur(1.5px)");
  }
}

const LEGEND: Record<
  Paint["kind"],
  { label: string; ticks: [string, string, string]; ramp: typeof HEAT_RAMP }
> = {
  frequency: { label: "WHERE", ticks: ["RARELY", "", "OFTEN"], ramp: HEAT_RAMP },
  vs_league: {
    label: "FG% VS LG",
    ticks: ["−6 PTS", "LEAGUE AVG", "+6 PTS"],
    ramp: DIVERGING_RAMP,
  },
  change: { label: "CHANGE", ticks: ["FEWER", "SAME", "MORE"], ramp: DIVERGING_RAMP },
};

function drawLegend(ctx: CanvasRenderingContext2D, kind: Paint["kind"]) {
  const { label, ticks, ramp } = LEGEND[kind];
  ctx.fillStyle = LEGEND_BG;
  ctx.fillRect(0, COURT_AREA_H, COURT_CW, LEGEND_H);
  const barX = 96;
  const barW = COURT_CW - barX - 64;
  const barY = COURT_AREA_H + 12;
  const grad = ctx.createLinearGradient(barX, 0, barX + barW, 0);
  ramp.forEach(([r, g, b], i) => grad.addColorStop(i / (ramp.length - 1), heatSwatch(r, g, b)));
  ctx.fillStyle = grad;
  ctx.fillRect(barX, barY, barW, 6);
  ctx.font = "9px JetBrains Mono, monospace";
  ctx.textBaseline = "top";
  ctx.fillStyle = "#9BA8A0";
  (["left", "center", "right"] as const).forEach((align, i) => {
    ctx.textAlign = align;
    ctx.fillText(ticks[i], barX + (barW * i) / 2, barY + 11);
  });
  ctx.textAlign = "right";
  ctx.fillStyle = "#71807A";
  ctx.fillText(label, barX - 10, barY + 11);
}

/** The court with one map on it. `legend` adds the scale strip under the
 *  court; a gallery of small maps shares one legend instead. */
function CourtMap({
  paint: p,
  label,
  legend = true,
}: {
  paint: Paint;
  label: string;
  legend?: boolean;
}) {
  const ref = useRef<HTMLCanvasElement>(null);
  const ch = COURT_AREA_H + (legend ? LEGEND_H : 0);
  useEffect(() => {
    const ctx = ref.current?.getContext("2d");
    if (!ctx) return;
    ctx.clearRect(0, 0, COURT_CW, ch);
    drawHardwood(ctx, ch);
    paint(ctx, p);
    drawCourtLines(ctx);
    if (legend) drawLegend(ctx, p.kind);
  }, [p, ch, legend]);
  return (
    <canvas
      ref={ref}
      width={COURT_CW}
      height={ch}
      role="img"
      aria-label={label}
      style={{ width: "100%", height: "auto", display: "block", borderRadius: 4 }}
    />
  );
}

function paintFor(data: ShotMapData, metric: ShotMetric): Paint {
  return metric !== "vs_league"
    ? { kind: "frequency", grid: data.grid, values: data.frequency }
    : { kind: "vs_league", zones: data.zones };
}

/** The legend strip as page elements, for a gallery's shared scale. */
function LegendBar({ kind }: { kind: Paint["kind"] }) {
  const { label, ticks, ramp } = LEGEND[kind];
  const stops = ramp.map(
    ([r, g, b], i) => `${heatSwatch(r, g, b)} ${(i / (ramp.length - 1)) * 100}%`,
  );
  return (
    <div
      style={{
        display: "flex",
        alignItems: "center",
        gap: 12,
        maxWidth: 420,
        margin: "4px 0 14px",
      }}
    >
      <span
        style={{
          ...NUM,
          fontSize: 9,
          color: C.muted,
          letterSpacing: "0.12em",
          whiteSpace: "nowrap",
        }}
      >
        {label}
      </span>
      <div style={{ flex: 1 }}>
        <div
          style={{
            height: 6,
            borderRadius: 1,
            background: `linear-gradient(to right, ${stops.join(", ")})`,
          }}
        />
        <div
          style={{
            ...NUM,
            display: "flex",
            justifyContent: "space-between",
            fontSize: 8.5,
            color: C.muted,
            marginTop: 4,
          }}
        >
          {ticks.map((t, i) => (
            <span key={i}>{t}</span>
          ))}
        </div>
      </div>
    </div>
  );
}

// ── Numbers ──────────────────────────────────────────────────────────────────
function signed(v: number | null) {
  if (v == null) return "—";
  const pts = v * 100;
  return `${pts > 0 ? "+" : pts < 0 ? "−" : ""}${Math.abs(pts).toFixed(1)}`;
}

/** Green for good, red for bad. On a defensive map (the shots a player or
 *  team allowed) a gap below the league is the good one. */
function gapColor(v: number | null, attempts = Infinity, lowerIsBetter = false) {
  if (v == null || Math.abs(v) < 0.01 || attempts < SMALL_SAMPLE) return C.muted;
  return v > 0 !== lowerIsBetter ? "#16A34A" : "#DC2626";
}

export function ZoneTable({
  data,
  distributions,
  lowerIsBetter = false,
}: {
  data: ShotMapData;
  distributions?: Map<string, number[]>;
  /** A defensive map: below the league is good. */
  lowerIsBetter?: boolean;
}) {
  // League ranks are the leaderboard's: one regular season, qualified
  // players only (the page empties the distribution when he isn't).
  const ranked =
    data.season_type === "regular" && data.seasons.length === 1 && distributions != null;
  const rank = (z: ShotMapZone): ReactNode => {
    if (!ranked || z.fg_pct == null) return "—";
    const key = `zone_fg_pct_${ZONE_SLUG[z.zone]}`;
    const sorted = distributions!.get(key) ?? [];
    const pct = percentileOf(z.fg_pct, sorted, key);
    const r = rankOf(z.fg_pct, sorted, key);
    return r && pct != null ? <RankPill rank={r.rank} outOf={r.outOf} pct={pct} /> : "—";
  };
  return (
    <MiniTable
      headers={[
        "Zone",
        "FGA",
        "Of shots",
        "FG%",
        "League",
        "+/− pts",
        "Adjusted",
        ...(ranked ? ["Rank"] : []),
      ]}
      rows={data.zones.map((z) => [
        ZONE_SHORT[z.zone] ?? z.zone,
        z.fga,
        formatStat(z.share, "pct"),
        formatStat(z.fg_pct, "pct"),
        formatStat(z.league_fg_pct, "pct"),
        <span style={{ color: gapColor(z.vs_league, Infinity, lowerIsBetter) }}>
          {signed(z.vs_league)}
        </span>,
        <span style={{ color: gapColor(z.vs_league_adjusted, Infinity, lowerIsBetter) }}>
          {signed(z.vs_league_adjusted)}
        </span>,
        ...(ranked ? [rank(z)] : []),
      ])}
    />
  );
}

const muted: React.CSSProperties = {
  fontFamily: F.mono,
  fontSize: 10.5,
  color: C.muted,
  letterSpacing: "0.2em",
  padding: "22px 0",
  textAlign: "center",
};

// ── Season range ────────────────────────────────────────────────────────────
// Any season with data, on its own or clustered with others: FROM and TO
// pickers over the seasons this player or team has shots in
// (/stats/.../shot-seasons). A map over several seasons sums them, league
// baseline included (shot_maps.py).
type Range = { type: "regular" | "playoffs"; from: string; to: string };
type ShotSeasons = { offense: string[]; defense: string[] };

const rangeQuery = (r: Range) => `season=${r.to}&start=${r.from}&season_type=${r.type}`;

function rangeLabel(seasons: string[]) {
  return seasons.length > 1
    ? `${seasons[0]} to ${seasons[seasons.length - 1]}`
    : (seasons[0] ?? "");
}

function seasonsLabel(data: { season: string; seasons: string[]; season_type: string }) {
  return `${rangeLabel(data.seasons)} ${data.season_type === "playoffs" ? "playoffs" : "regular season"}`;
}

/** The first available season at or after `s`, else the newest. */
function snap(s: string, seasons: string[]) {
  return seasons.find((x) => x >= s) ?? seasons[seasons.length - 1];
}

/** A range over `seasons`. Opens on `preferred` (the profile's season, else
 *  the newest available) and opens there again when `preferred` changes;
 *  when only the available seasons change (OFFENSE to DEFENSE, whose data
 *  starts in 2017-18) the reader's range is kept, pulled inside them. */
function useSeasonRange(seasons: string[] | null, preferred: string) {
  const [range, setRange] = useState<Range | null>(null);
  const openedOn = useRef<string | null>(null);
  useEffect(() => {
    if (!seasons?.length) return;
    const home = seasons.includes(preferred) ? preferred : seasons[seasons.length - 1];
    const reopen = openedOn.current !== preferred;
    openedOn.current = preferred;
    setRange((r) => {
      if (!r || reopen) return { type: r?.type ?? "regular", from: home, to: home };
      const to = snap(r.to, seasons);
      const from = snap(r.from, seasons);
      return { ...r, from: from > to ? to : from, to };
    });
  }, [seasons, preferred]);
  return [range, setRange] as const;
}

const SELECT_STYLE: React.CSSProperties = {
  background: C.surface,
  color: C.gold,
  border: `1px solid ${C.edgeStrong}`,
  borderRadius: 3,
  padding: "5px 8px",
  fontFamily: F.mono,
  fontSize: 11,
  letterSpacing: "0.08em",
  cursor: "pointer",
};

function SeasonRangeControl({
  seasons,
  range,
  onChange,
  label,
  withType = true,
  withAll = true,
}: {
  seasons: string[];
  range: Range;
  onChange: (r: Range) => void;
  /** THEN / NOW, in compare mode. */
  label?: string;
  withType?: boolean;
  withAll?: boolean;
}) {
  const first = seasons[0];
  const last = seasons[seasons.length - 1];
  const prefix = label ? `${label.charAt(0)}${label.slice(1).toLowerCase()}: ` : "";
  const picker = (label: string, value: string, set: (v: string) => void) => (
    <label style={{ display: "inline-flex", alignItems: "center", gap: 6 }}>
      <span style={{ ...NUM, fontSize: 9, color: C.muted, letterSpacing: "0.22em" }}>{label}</span>
      <select
        value={value}
        onChange={(e) => set(e.target.value)}
        aria-label={`${prefix}${label === "FROM" ? "First season" : "Last season"}`}
        style={SELECT_STYLE}
      >
        {seasons.map((x) => (
          <option key={x} value={x}>
            {x}
          </option>
        ))}
      </select>
    </label>
  );
  return (
    <div style={{ display: "flex", gap: 10, alignItems: "center", flexWrap: "wrap" }}>
      {label && (
        <span
          style={{ ...NUM, fontSize: 9.5, color: C.gold, letterSpacing: "0.25em", minWidth: 38 }}
        >
          {label}
        </span>
      )}
      {picker("FROM", range.from, (v) =>
        onChange({ ...range, from: v, to: v > range.to ? v : range.to }),
      )}
      {picker("TO", range.to, (v) =>
        onChange({ ...range, to: v, from: v < range.from ? v : range.from }),
      )}
      {withAll && seasons.length > 1 && (
        <Chips
          value={range.from === first && range.to === last ? "all" : ""}
          onChange={() => onChange({ ...range, from: first, to: last })}
          options={[{ value: "all", label: `All ${seasons.length} seasons` }]}
        />
      )}
      {withType && (
        <Chips
          value={range.type}
          onChange={(v) => onChange({ ...range, type: v as Range["type"] })}
          options={[
            { value: "regular", label: "Regular season" },
            { value: "playoffs", label: "Playoffs" },
          ]}
        />
      )}
    </div>
  );
}

// ── One shot map, with its controls (basic view) ────────────────────────────
type SeasonSpan = { from: string; to: string };

/** The replay's cap (shot_maps.MAX_SHOTS): past it, an even sample. The
 *  season limits below keep every replay the page offers under it. */
const MAX_REPLAY = 8000;
/** The shot-by-shot court, drawn this much larger than the other views. */
const REPLAY_SCALE = 1.6;
const SEASON_WORDS = ["", "one season", "two seasons", "three seasons"];

const seasonCount = (r: SeasonSpan) => Number(r.to.slice(0, 4)) - Number(r.from.slice(0, 4)) + 1;
const seasonName = (year: number) => `${year}-${String(year + 1).slice(-2)}`;
/** The last available season at or before `s` (else the first). */
const snapDown = (s: string, seasons: string[]) =>
  [...seasons].reverse().find((x) => x <= s) ?? seasons[0];
/** Two replays side by side: each court a little larger than the default,
 *  smaller than the single replay's, so both fit across the card. */
const COMPARE_REPLAY_SCALE = 1.35;

const COMPARE_CAPTION =
  "Then against now: each range's map side by side, and below them where the shots moved — orange where more of them come from now, blue where fewer. A spot only colours once its change is bigger than chance, so small ranges show little.";

/** In place of a replay whose range is over the limit: why, and the two ways
 *  out. */
function ReplayLimit({
  seasons,
  limit,
  narrowLabel,
  onNarrow,
  whereLabel,
  onWhere,
}: {
  seasons: number;
  limit: string;
  narrowLabel: string;
  onNarrow: () => void;
  whereLabel: string;
  onWhere: () => void;
}) {
  return (
    <div
      style={{
        border: `1px dashed ${C.edgeStrong}`,
        borderRadius: 4,
        padding: "70px 18px",
        textAlign: "center",
        display: "flex",
        flexDirection: "column",
        alignItems: "center",
        gap: 14,
      }}
    >
      <div
        style={{ ...NUM, fontSize: 10.5, color: C.dim, letterSpacing: "0.14em", lineHeight: 1.7 }}
      >
        SHOT-BY-SHOT SHOWS UP TO {limit.toUpperCase()} AT A TIME
        <br />
        <span style={{ color: C.muted }}>
          THIS RANGE IS {seasons} SEASONS — MORE WOULD BURY THE FLOOR IN DOTS
        </span>
      </div>
      <div style={{ display: "flex", gap: 8, flexWrap: "wrap", justifyContent: "center" }}>
        <Chips value="" onChange={onNarrow} options={[{ value: "narrow", label: narrowLabel }]} />
        <Chips value="" onChange={onWhere} options={[{ value: "where", label: whereLabel }]} />
      </div>
    </div>
  );
}

function CompareBody({
  then,
  now,
  change,
  metric,
  mode,
  title,
  thenShots,
  nowShots,
  filter,
  thenSpan,
  nowSpan,
  maxReplaySeasons,
  limit,
  onNarrowThen,
  onNarrowNow,
  onWhere,
  noun,
}: {
  then: FetchState<ShotMapData>;
  now: FetchState<ShotMapData>;
  change: FetchState<ShotChange>;
  metric: ShotMetric;
  mode: ViewMode;
  title: string;
  thenShots: FetchState<ShotList>;
  nowShots: FetchState<ShotList>;
  filter: ShotFilter;
  thenSpan: SeasonSpan;
  nowSpan: SeasonSpan;
  maxReplaySeasons: number;
  limit: string;
  onNarrowThen: () => void;
  onNarrowNow: () => void;
  onWhere: () => void;
  noun: string;
}) {
  const side = (label: string, st: FetchState<ShotMapData>, shots: FetchState<ShotList>) => {
    const span = label === "THEN" ? thenSpan : nowSpan;
    const over = metric === "shots" && seasonCount(span) > maxReplaySeasons;
    return (
      <div key={label} style={{ minWidth: 0 }}>
        <div style={{ ...NUM, fontSize: 10.5, color: C.dim, marginBottom: 6 }}>
          <span style={{ color: C.gold, letterSpacing: "0.2em" }}>{label}</span>
          {st.data && (
            <>
              {" "}
              · {rangeLabel(st.data.seasons)} · {st.data.attempts.toLocaleString()} shots ·{" "}
              {formatStat(st.data.fg_pct, "pct")} FG
            </>
          )}
        </div>
        {st.error ? (
          <div style={{ color: C.red, fontSize: 12 }}>{st.error}</div>
        ) : st.missing ? (
          <div style={muted}>NO SHOTS IN THIS RANGE</div>
        ) : over ? (
          <ReplayLimit
            seasons={seasonCount(span)}
            limit={limit}
            narrowLabel={label === "THEN" ? `First ${limit} of THEN` : `Last ${limit} of NOW`}
            onNarrow={label === "THEN" ? onNarrowThen : onNarrowNow}
            whereLabel={`Show ${noun.toLowerCase()}`}
            onWhere={onWhere}
          />
        ) : !st.data ? (
          <div style={{ fontSize: 12, color: C.muted, padding: "18px 0" }}>Loading…</div>
        ) : metric === "shots" ? (
          shots.data ? (
            <ShotReplay
              data={shots.data}
              filter={filter}
              scale={COMPARE_REPLAY_SCALE}
              label={`${title}, ${label.toLowerCase()} (${rangeLabel(st.data.seasons)}): every shot, replayed in order`}
            />
          ) : (
            <div style={{ ...muted, padding: "120px 0" }}>{shots.error ?? "LOADING SHOTS…"}</div>
          )
        ) : (
          <CourtMap
            paint={paintFor(st.data, metric)}
            label={`${title}, ${label.toLowerCase()} (${rangeLabel(st.data.seasons)}): ${metric === "frequency" ? "shot locations" : "FG% vs league by zone"}`}
          />
        )}
      </div>
    );
  };
  const moved = change.error ? (
    <div style={{ color: C.red, fontSize: 12 }}>{change.error}</div>
  ) : change.missing ? (
    <div style={muted}>NEEDS SHOTS IN BOTH RANGES</div>
  ) : !change.data ? (
    <div style={{ fontSize: 12, color: C.muted, padding: "18px 0" }}>Loading…</div>
  ) : (
    <ChangeView data={change.data} mode={mode} />
  );
  if (mode === "table") return moved;
  return (
    <div className="se-rise">
      <div
        style={{
          display: "grid",
          gridTemplateColumns: "repeat(auto-fit, minmax(300px, 1fr))",
          gap: 20,
          maxWidth: metric === "shots" ? COURT_CW * COMPARE_REPLAY_SCALE * 2 + 20 : 940,
        }}
      >
        {side("THEN", then, thenShots)}
        {side("NOW", now, nowShots)}
      </div>
      <div
        style={{
          ...NUM,
          fontSize: 9.5,
          color: C.gold,
          letterSpacing: "0.3em",
          margin: "20px 0 8px",
        }}
      >
        WHERE THE SHOTS MOVED
      </div>
      {moved}
    </div>
  );
}

function ShotMapPanel({
  title,
  pathFor,
  shotsPathFor,
  captions,
  noun,
  distributions,
  defaultMode = "chart",
  extra,
  lowerIsBetter = false,
  seasons,
  preferredSeason,
  rankSeason,
  changePathFor,
  maxReplaySeasons = 3,
}: {
  title: string;
  pathFor: (range: Range) => string;
  /** Where the individual shots come from, for the SHOTS replay; without it
   *  the replay is not offered. */
  shotsPathFor?: (range: Range) => string;
  captions: Partial<Record<ShotMetric, string>>;
  /** "WHERE HE SHOOTS" / "WHERE THEY SHOOT" */
  noun: string;
  distributions?: Map<string, number[]>;
  defaultMode?: ViewMode;
  extra?: ReactNode;
  /** A defensive map (shots allowed): below the league is good. */
  lowerIsBetter?: boolean;
  /** The seasons with data for this map, oldest first (null while loading). */
  seasons: string[] | null;
  /** The season it opens on: the profile's. */
  preferredSeason: string;
  /** The season the league ranks in the zone table belong to: shown only
   *  when the map is exactly that one regular season. */
  rankSeason?: string;
  /** Where the change between two ranges comes from; without it the card
   *  offers no compare mode. */
  changePathFor?: (then: SeasonSpan, now: Range) => string;
  /** How many seasons the shot-by-shot replay takes at once: more and the
   *  dots bury the floor. Three for a player (5,101 shots at most); one for
   *  a team, which takes some 7,000 a season. */
  maxReplaySeasons?: number;
}) {
  const [mode, setMode] = useViewMode(defaultMode);
  const [metric, setMetric] = useState<ShotMetric>(shotsPathFor ? "shots" : "frequency");
  const [range, setRange] = useSeasonRange(seasons, preferredSeason);
  const [filter, setFilter] = useState<ShotFilter>("all");
  const { data, missing, error } = useShotMap(range ? pathFor(range) : null);
  const nowFits = range != null && seasonCount(range) <= maxReplaySeasons;
  const shots = useShotMap<ShotList>(
    range && nowFits && metric === "shots" && shotsPathFor ? shotsPathFor(range) : null,
  );
  const ranked =
    data != null &&
    rankSeason != null &&
    data.season_type === "regular" &&
    data.seasons.length === 1 &&
    data.seasons[0] === rankSeason;
  const ranks = ranked ? distributions : undefined;

  // ── The replay's season limit, kept in the open ───────────────────────
  const [replayNote, setReplayNote] = useState<string | null>(null);
  const limit = SEASON_WORDS[maxReplaySeasons] ?? `${maxReplaySeasons} seasons`;
  // The pickers move one end at a time, so a range passes through wider
  // ones on the way to the one wanted (FROM 2013-14 while TO still reads
  // 2025-26). Changing the view at that moment threw SHOTS away for good;
  // so a range over the limit only puts a note on the court, with the two
  // ways out, and the replay comes back as soon as the range fits.
  const onRange = (r: Range) => {
    setReplayNote(null);
    setRange(r);
  };
  const narrowNow = () => {
    if (!range || !seasons) return;
    const from = snap(seasonName(Number(range.to.slice(0, 4)) - maxReplaySeasons + 1), seasons);
    setRange({ ...range, from });
    return rangeLabel([from, range.to]);
  };
  // Choosing SHOTS on a longer range: the latest seasons of it, said so.
  const onMetric = (m: ShotMetric) => {
    setReplayNote(null);
    if (m === "shots" && range && seasons) {
      const notes: string[] = [];
      if (seasonCount(range) > maxReplaySeasons) {
        notes.push(`${compare ? "NOW" : "it's showing"} the last of your range: ${narrowNow()}`);
      }
      if (compare && thenSpan && seasonCount(thenSpan) > maxReplaySeasons) {
        notes.push(`THEN the first of its range: ${narrowThen()}`);
      }
      if (notes.length) {
        setReplayNote(
          `Shot-by-shot shows up to ${limit} ${compare ? "a side" : "at a time"}, so ${notes.join("; ")}.`,
        );
      }
    }
    setMetric(m);
  };

  // ── Compare: THEN against NOW, two ranges on one card ─────────────────
  const [compare, setCompare] = useState(false);
  const [thenSpan, setThenSpan] = useState<SeasonSpan | null>(null);
  const canCompare = changePathFor != null && seasons != null && seasons.length >= 2;
  // Opens on his first seasons against his last (up to three each, never
  // overlapping): Luka Dončić's 2018-19 to 2020-21 against 2023-24 to 2025-26.
  const startCompare = () => {
    if (!seasons || !range) return;
    let k = Math.min(3, Math.floor(seasons.length / 2));
    if (metric === "shots") k = Math.min(k, maxReplaySeasons);
    setThenSpan({ from: seasons[0], to: seasons[k - 1] });
    setRange({ ...range, from: seasons[seasons.length - k], to: seasons[seasons.length - 1] });
    setReplayNote(null);
    setCompare(true);
  };
  // OFFENSE to DEFENSE changes the seasons on offer: keep THEN inside them.
  useEffect(() => {
    if (!seasons?.length) return;
    if (seasons.length < 2) setCompare(false);
    setThenSpan((t) => {
      if (!t) return t;
      const to = snap(t.to, seasons);
      const from = snap(t.from, seasons);
      return { from: from > to ? to : from, to };
    });
  }, [seasons]);
  const comparing = compare && canCompare && thenSpan != null && range != null;
  const thenState = useShotMap(comparing ? pathFor({ ...range!, ...thenSpan! }) : null);
  const thenFits = thenSpan != null && seasonCount(thenSpan) <= maxReplaySeasons;
  const thenShots = useShotMap<ShotList>(
    comparing && thenFits && metric === "shots" && shotsPathFor
      ? shotsPathFor({ ...range!, ...thenSpan! })
      : null,
  );
  // Each side of a comparison keeps the replay's limit too.
  const onThen = (r: Range) => {
    setReplayNote(null);
    setThenSpan({ from: r.from, to: r.to });
  };
  function narrowThen() {
    if (!thenSpan || !seasons) return;
    const to = snapDown(
      seasonName(Number(thenSpan.from.slice(0, 4)) + maxReplaySeasons - 1),
      seasons,
    );
    setThenSpan({ from: thenSpan.from, to });
    return rangeLabel([thenSpan.from, to]);
  }
  const change = useShotMap<ShotChange>(comparing ? changePathFor!(thenSpan!, range!) : null);

  return (
    <Card style={{ padding: "16px 20px 18px", marginBottom: 16 }}>
      <ChartHeader title={title} mode={mode} onChange={setMode} />
      <div
        style={{
          display: "flex",
          justifyContent: "space-between",
          alignItems: "center",
          gap: 12,
          flexWrap: "wrap",
          margin: "10px 0",
        }}
      >
        <div style={{ display: "flex", gap: 14, flexWrap: "wrap" }}>
          {extra}
          <Segmented
            value={metric}
            onChange={(v) => onMetric(v as ShotMetric)}
            options={[
              ...(shotsPathFor ? [{ value: "shots", label: "SHOTS" }] : []),
              { value: "frequency", label: noun },
              { value: "vs_league", label: "FG% VS LEAGUE" },
            ]}
          />
        </div>
        <div style={{ display: "flex", gap: 14, flexWrap: "wrap" }}>
          {metric === "shots" && (
            <Chips
              value={filter}
              onChange={(v) => setFilter(v as ShotFilter)}
              options={[
                { value: "all", label: "All" },
                { value: "made", label: "Makes" },
                { value: "missed", label: "Misses" },
              ]}
            />
          )}
          {canCompare && (
            <Chips
              value={comparing ? "on" : ""}
              onChange={() => (comparing ? setCompare(false) : startCompare())}
              options={[{ value: "on", label: "Compare ranges" }]}
            />
          )}
          {range && seasons && !comparing && (
            <SeasonRangeControl seasons={seasons} range={range} onChange={onRange} />
          )}
        </div>
      </div>
      {comparing && seasons && (
        <div style={{ display: "flex", flexDirection: "column", gap: 8, margin: "0 0 12px" }}>
          <SeasonRangeControl
            label="THEN"
            seasons={seasons}
            range={{ ...range!, ...thenSpan! }}
            onChange={onThen}
            withType={false}
            withAll={false}
          />
          <SeasonRangeControl
            label="NOW"
            seasons={seasons}
            range={range!}
            onChange={onRange}
            withAll={false}
          />
        </div>
      )}
      <div
        style={{ fontSize: 11, color: C.faint, marginBottom: 12, lineHeight: 1.5, maxWidth: 780 }}
      >
        {comparing ? COMPARE_CAPTION : captions[metric]}
        {metric === "shots" && !replayNote && (
          <>
            {" "}
            Shot-by-shot shows up to {limit} {comparing ? "a side" : "at a time"}; the other two
            views take any range.
          </>
        )}
        {replayNote && <span style={{ color: C.gold }}> {replayNote}</span>}
        {!comparing &&
          metric === "shots" &&
          shots.data &&
          shots.data.shots.length < shots.data.attempts && (
            <>
              {" "}
              Past {MAX_REPLAY.toLocaleString()} shots the floor fills up, so the replay draws an
              even sample in order: {shots.data.shots.length.toLocaleString()} of{" "}
              {data && data.attempts !== shots.data.attempts
                ? `the ${shots.data.attempts.toLocaleString()} with a court location (${(data.attempts - shots.data.attempts).toLocaleString()} have none)`
                : `these ${shots.data.attempts.toLocaleString()}`}
              . The count here, the table and the other two views use every shot.
            </>
          )}
        {data && !comparing && (
          <span style={{ ...NUM, color: C.muted }}>
            {"  "}
            {data.attempts.toLocaleString()} shots · {formatStat(data.fg_pct, "pct")} FG ·{" "}
            {seasonsLabel(data)}
          </span>
        )}
      </div>

      {comparing ? (
        <CompareBody
          then={thenState}
          now={{ data, missing, error }}
          change={change}
          metric={metric}
          mode={mode}
          title={title}
          thenShots={thenShots}
          nowShots={shots}
          filter={filter}
          thenSpan={thenSpan!}
          nowSpan={range!}
          maxReplaySeasons={maxReplaySeasons}
          limit={limit}
          onNarrowThen={() => narrowThen()}
          onNarrowNow={() => narrowNow()}
          onWhere={() => onMetric("frequency")}
          noun={noun}
        />
      ) : error ? (
        <div style={{ color: C.red, fontSize: 12 }}>{error}</div>
      ) : seasons && seasons.length === 0 ? (
        <div style={muted}>NO SHOTS IN THE DATA</div>
      ) : missing ? (
        <div style={muted}>NO SHOTS FOR THIS SELECTION</div>
      ) : !data ? (
        <div style={{ fontSize: 12, color: C.muted, padding: "18px 0" }}>Loading shot map…</div>
      ) : mode === "table" ? (
        <ZoneTable data={data} distributions={ranks} lowerIsBetter={lowerIsBetter} />
      ) : (
        <div
          className="se-rise"
          style={{ display: "flex", gap: 20, flexWrap: "wrap", alignItems: "flex-start" }}
        >
          <div
            style={
              metric === "shots"
                ? { flex: "1 1 520px", maxWidth: COURT_CW * REPLAY_SCALE }
                : { flex: "1 1 340px", maxWidth: 460 }
            }
          >
            {metric === "shots" && !nowFits && range ? (
              <ReplayLimit
                seasons={seasonCount(range)}
                limit={limit}
                narrowLabel={`Show the last ${limit}`}
                onNarrow={() => narrowNow()}
                whereLabel={`Show ${noun.toLowerCase()}`}
                onWhere={() => onMetric("frequency")}
              />
            ) : metric === "shots" ? (
              shots.data ? (
                <ShotReplay
                  data={shots.data}
                  filter={filter}
                  scale={REPLAY_SCALE}
                  label={`${title}: every shot, replayed in order`}
                />
              ) : (
                <div style={{ ...muted, padding: "120px 0" }}>
                  {shots.error ?? "LOADING SHOTS…"}
                </div>
              )
            ) : (
              <CourtMap
                paint={paintFor(data, metric)}
                label={`${title}: ${metric === "frequency" ? "shot locations" : "FG% vs league by zone"}`}
              />
            )}
          </div>
          <div style={{ flex: "1 1 300px", minWidth: 0 }}>
            <ZoneTable data={data} distributions={ranks} lowerIsBetter={lowerIsBetter} />
          </div>
        </div>
      )}
    </Card>
  );
}

const VS_LEAGUE_CAPTION = (who: string) =>
  `Each zone's FG% against the league's in that zone, adjusted for sample size: a zone is pulled toward league average in proportion to how few shots back it, because one season rarely separates a hot zone from a lucky one. Raw and adjusted gaps are in the table; ${who}`;

export function ShotMapCard({
  playerId,
  season,
  distributions,
  defaultMode = "chart",
}: {
  playerId: string;
  season: string;
  distributions?: Map<string, number[]>;
  defaultMode?: ViewMode;
}) {
  // OFFENSE: his own shots. DEFENSE: the shots of the players he was matched
  // up on — the same switch the team card has, from the same matchup data.
  const [side, setSide] = useState<"offense" | "defense">("offense");
  const base = `/stats/player/${encodeURIComponent(playerId)}`;
  const available = useShotMap<ShotSeasons>(`${base}/shot-seasons`);
  return (
    <ShotMapPanel
      seasons={available.data?.[side] ?? null}
      preferredSeason={season}
      rankSeason={season}
      title={side === "offense" ? "Shot map" : "Shot map — shots taken on him"}
      noun={side === "offense" ? "WHERE HE SHOOTS" : "WHERE THEY SHOOT ON HIM"}
      // League ranks are for a player's own zone FG%; there are none for the
      // shots he allows.
      distributions={side === "offense" ? distributions : undefined}
      defaultMode={defaultMode}
      lowerIsBetter={side === "defense"}
      extra={
        <Segmented
          value={side}
          onChange={(v) => setSide(v as "offense" | "defense")}
          options={[
            { value: "offense", label: "OFFENSE" },
            { value: "defense", label: "DEFENSE" },
          ]}
        />
      }
      pathFor={(r) => `${base}/shot-map?${rangeQuery(r)}&side=${side}`}
      shotsPathFor={(r) => `${base}/shots?${rangeQuery(r)}&side=${side}`}
      changePathFor={(t, r) =>
        `${base}/shot-map/change?${rangeQuery(r)}&then_start=${t.from}&then_season=${t.to}&side=${side}`
      }
      captions={
        side === "offense"
          ? {
              shots:
                "Every shot, replayed in the order he took it: each ball flies from its spot to the rim and leaves a green dot if it went in, a red cross if it didn't.",
              frequency:
                "Where his shots came from — darker means more often. Heaves from beyond 33 ft are counted but not drawn.",
              vs_league: VS_LEAGUE_CAPTION("several seasons together give the steadier picture."),
            }
          : {
              shots:
                "Every shot taken by the players he guarded, replayed in order — green went in, red didn't. The matchup is whoever he guarded most in each game, from the NBA's matchup data, not who contested each shot.",
              frequency:
                "Where the players he guarded shot from — darker means more often. The matchup is per game, not per shot.",
              vs_league: VS_LEAGUE_CAPTION(
                "for a defender, blue (the players he guards shooting below league average) is good.",
              ),
            }
      }
    />
  );
}

export function TeamShotMapCard({
  teamId,
  season,
  defaultMode = "chart",
}: {
  teamId: string;
  season: string;
  defaultMode?: ViewMode;
}) {
  const [side, setSide] = useState<"offense" | "defense">("offense");
  const base = `/stats/team/${encodeURIComponent(teamId)}`;
  const available = useShotMap<ShotSeasons>(`${base}/shot-seasons`);
  return (
    <ShotMapPanel
      seasons={available.data?.[side] ?? null}
      preferredSeason={season}
      maxReplaySeasons={1}
      title={side === "offense" ? "Shot map — their shots" : "Shot map — opponents' shots"}
      noun={side === "offense" ? "WHERE THEY SHOOT" : "WHERE OPPONENTS SHOOT"}
      defaultMode={defaultMode}
      lowerIsBetter={side === "defense"}
      extra={
        <Segmented
          value={side}
          onChange={(v) => setSide(v as "offense" | "defense")}
          options={[
            { value: "offense", label: "OFFENSE" },
            { value: "defense", label: "DEFENSE" },
          ]}
        />
      }
      pathFor={(r) => `${base}/shot-map?${rangeQuery(r)}&side=${side}`}
      shotsPathFor={(r) => `${base}/shots?${rangeQuery(r)}&side=${side}`}
      changePathFor={(t, r) =>
        `${base}/shot-map/change?${rangeQuery(r)}&then_start=${t.from}&then_season=${t.to}&side=${side}`
      }
      captions={
        side === "offense"
          ? {
              shots:
                "Their shots, one by one: each ball flies from its spot to the rim and leaves a green dot if it went in, a red cross if it didn't.",
              frequency: "Where the team's shots came from — darker means more often.",
              vs_league: VS_LEAGUE_CAPTION(
                "a team's thousands of shots mean the two barely differ.",
              ),
            }
          : {
              shots:
                "Every shot opponents took against them, replayed in order — green went in, red didn't.",
              frequency: "Where opponents shot from against them — darker means more often.",
              vs_league: VS_LEAGUE_CAPTION(
                "for a defense, blue (opponents below league average) is good.",
              ),
            }
      }
    />
  );
}

// ── More shot maps (advanced view) ──────────────────────────────────────────
type GalleryTab = "shot_types" | "clutch" | "defense" | "change";

const GALLERY_CAPTION: Record<GalleryTab, string> = {
  shot_types:
    "His shots split by the league's own play-by-play shot type. Each kind is compared with the league on the same kind — pull-ups against pull-ups — and 'expected' is what an average player makes on his exact mix of those shots and zones.",
  clutch:
    "Clutch time is the last five minutes of the fourth quarter or overtime with the score within five. Both maps are compared with the league in the same situation. Clutch samples are small; a range of seasons helps.",
  defense:
    "Shots by the player he guarded most in each game, compared with the league from the same zones — blue means his assignments shot worse than usual. The NBA assigns the matchup per game, not per shot, so this shows where his assignments shot, not who contested each one.",
  change:
    "Where his shots moved since last season: red where a bigger share of his shots now comes from, blue where a smaller one. A spot is only coloured when the change is well beyond what two samples of the same shooter would show by chance (2+ standard errors).",
};

function MiniMap({ map, metric }: { map: SubsetMap; metric: ShotMetric }) {
  const thin = map.attempts < SMALL_SAMPLE;
  return (
    <div>
      <div
        style={{
          display: "flex",
          justifyContent: "space-between",
          alignItems: "baseline",
          gap: 8,
          marginBottom: 6,
        }}
      >
        <span style={{ fontSize: 12.5, color: C.text, fontWeight: 600 }}>{map.label}</span>
        <span style={{ ...NUM, fontSize: 10, color: C.muted }}>
          {formatStat(map.share, "pct")} of shots
        </span>
      </div>
      {map.attempts === 0 ? (
        <div
          style={{ ...muted, border: `1px dashed ${C.edge}`, borderRadius: 4, padding: "60px 0" }}
        >
          NONE
        </div>
      ) : (
        <CourtMap
          paint={paintFor(map, metric)}
          label={`${map.label}: ${map.note}`}
          legend={false}
        />
      )}
      <div style={{ ...NUM, fontSize: 10.5, color: C.dim, marginTop: 6, lineHeight: 1.5 }}>
        {map.attempts} shots · {formatStat(map.fg_pct, "pct")}
        {map.expected_fg_pct != null && (
          <span style={{ color: C.muted }}> (exp. {formatStat(map.expected_fg_pct, "pct")})</span>
        )}{" "}
        <span style={{ color: gapColor(map.vs_expected, map.attempts, map.key === "defense") }}>
          {signed(map.vs_expected)}
        </span>
        {thin && map.attempts > 0 && <span style={{ color: C.muted }}> · small sample</span>}
      </div>
      <div style={{ fontSize: 10.5, color: C.faint, marginTop: 2, lineHeight: 1.45 }}>
        {map.note}
      </div>
    </div>
  );
}

function ChangeView({ data, mode }: { data: ShotChange; mode: ViewMode }) {
  const then = rangeLabel(data.previous_seasons ?? [data.previous_season]);
  const now = rangeLabel(data.seasons ?? [data.season]);
  const table = (
    <MiniTable
      headers={["Zone", "Share then", "Share now", "Change", "FG% then", "FG% now"]}
      rows={data.zones.map((z: ShotChangeZone) => [
        ZONE_SHORT[z.zone] ?? z.zone,
        formatStat(z.previous_share, "pct"),
        formatStat(z.share, "pct"),
        <span
          style={{
            color:
              Math.abs(z.share_change) < 0.01
                ? C.muted
                : z.share_change > 0
                  ? "#B4491C"
                  : "#5E86C4",
          }}
        >
          {signed(z.share_change)}
        </span>,
        formatStat(z.previous_fg_pct, "pct"),
        formatStat(z.fg_pct, "pct"),
      ])}
    />
  );
  if (mode === "table") return table;
  return (
    <div
      className="se-rise"
      style={{ display: "flex", gap: 20, flexWrap: "wrap", alignItems: "flex-start" }}
    >
      <div style={{ flex: "1 1 340px", maxWidth: 460 }}>
        <CourtMap
          paint={{
            kind: "change",
            grid: data.grid,
            values: data.change,
            confidence: data.confidence,
            scale: data.scale,
          }}
          label={`Change in shot locations from ${then} to ${now}`}
        />
      </div>
      <div style={{ flex: "1 1 300px", minWidth: 0 }}>
        <div style={{ ...NUM, fontSize: 10.5, color: C.muted, marginBottom: 8 }}>
          Then {then}: {data.previous_attempts.toLocaleString()} shots → now {now}:{" "}
          {data.attempts.toLocaleString()}
        </div>
        {table}
      </div>
    </div>
  );
}

export function ShotMapGallery({
  playerId,
  season,
  defaultMode = "chart",
}: {
  playerId: string;
  season: string;
  defaultMode?: ViewMode;
}) {
  const [mode, setMode] = useViewMode(defaultMode);
  const [tab, setTab] = useState<GalleryTab>("shot_types");
  const [metric, setMetric] = useState<Exclude<ShotMetric, "shots">>("vs_league");
  const id = encodeURIComponent(playerId);
  const available = useShotMap<ShotSeasons>(`/stats/player/${id}/shot-seasons`);
  const [range, setRange] = useSeasonRange(
    available.data ? available.data[tab === "defense" ? "defense" : "offense"] : null,
    season,
  );
  const group = useShotMap<ShotMapGroup>(
    tab === "change" || !range
      ? null
      : `/stats/player/${id}/shot-maps?group=${tab}&${rangeQuery(range)}`,
  );
  const change = useShotMap<ShotChange>(
    tab === "change"
      ? `/stats/player/${id}/shot-map/change?season=${season}&season_type=${range?.type ?? "regular"}`
      : null,
  );
  const state = tab === "change" ? change : group;

  return (
    <Card style={{ padding: "16px 20px 18px", marginBottom: 16 }}>
      <ChartHeader title="More shot maps" mode={mode} onChange={setMode} />
      <div
        style={{
          display: "flex",
          justifyContent: "space-between",
          alignItems: "center",
          gap: 12,
          flexWrap: "wrap",
          margin: "10px 0",
        }}
      >
        <Segmented
          value={tab}
          onChange={(v) => setTab(v as GalleryTab)}
          options={[
            { value: "shot_types", label: "SHOT TYPES" },
            { value: "clutch", label: "CLUTCH" },
            { value: "defense", label: "DEFENSE" },
            { value: "change", label: "VS LAST SEASON" },
          ]}
        />
        {tab !== "change" && (
          <div style={{ display: "flex", gap: 14, flexWrap: "wrap" }}>
            <Chips
              value={metric}
              onChange={(v) => setMetric(v as Exclude<ShotMetric, "shots">)}
              options={[
                { value: "frequency", label: "Where" },
                { value: "vs_league", label: "FG% vs league" },
              ]}
            />
            {range && available.data && (
              <SeasonRangeControl
                seasons={available.data[tab === "defense" ? "defense" : "offense"]}
                range={range}
                onChange={setRange}
              />
            )}
          </div>
        )}
      </div>
      <div
        style={{ fontSize: 11, color: C.faint, marginBottom: 8, lineHeight: 1.5, maxWidth: 780 }}
      >
        {GALLERY_CAPTION[tab]}
        {group.data && tab !== "change" && (
          <span style={{ ...NUM, color: C.muted }}>
            {"  "}
            {seasonsLabel(group.data)}
          </span>
        )}
      </div>

      {state.error ? (
        <div style={{ color: C.red, fontSize: 12 }}>{state.error}</div>
      ) : state.missing ? (
        <div style={muted}>
          {tab === "change" ? "NEEDS SHOTS IN BOTH SEASONS" : "NO SHOTS FOR THIS SELECTION"}
        </div>
      ) : tab === "change" ? (
        change.data ? (
          <ChangeView data={change.data} mode={mode} />
        ) : (
          <div style={{ fontSize: 12, color: C.muted, padding: "18px 0" }}>Loading…</div>
        )
      ) : !group.data ? (
        <div style={{ fontSize: 12, color: C.muted, padding: "18px 0" }}>Loading shot maps…</div>
      ) : mode === "table" ? (
        <MiniTable
          headers={["Map", "Shots", "Of shots", "FG%", "Expected", "+/− pts"]}
          rows={group.data.maps.map((m) => [
            m.label,
            m.attempts,
            formatStat(m.share, "pct"),
            formatStat(m.fg_pct, "pct"),
            formatStat(m.expected_fg_pct, "pct"),
            <span style={{ color: gapColor(m.vs_expected, m.attempts, m.key === "defense") }}>
              {signed(m.vs_expected)}
            </span>,
          ])}
        />
      ) : (
        <>
          <LegendBar kind={metric} />
          <div
            className="se-rise"
            style={{
              display: "grid",
              gridTemplateColumns: "repeat(auto-fill, minmax(230px, 1fr))",
              gap: 18,
            }}
          >
            {group.data.maps.map((m) => (
              <MiniMap key={m.key} map={m} metric={metric} />
            ))}
          </div>
        </>
      )}
    </Card>
  );
}

// ── Compare: shot maps side by side ─────────────────────────────────────────
function ComparedMap({
  playerId,
  name,
  season,
  color,
  metric,
}: {
  playerId: string;
  name: string;
  season: string;
  color: string;
  metric: Exclude<ShotMetric, "shots">;
}) {
  const { data, missing, error } = useShotMap(
    `/stats/player/${encodeURIComponent(playerId)}/shot-map?season=${season}`,
  );
  return (
    <div>
      <div style={{ display: "flex", alignItems: "center", gap: 8, marginBottom: 6 }}>
        <span style={{ width: 8, height: 8, borderRadius: 2, background: color, flexShrink: 0 }} />
        <span style={{ fontSize: 12.5, color: C.text, fontWeight: 600 }}>{name}</span>
      </div>
      {error ? (
        <div style={{ color: C.red, fontSize: 12 }}>{error}</div>
      ) : missing ? (
        <div
          style={{ ...muted, border: `1px dashed ${C.edge}`, borderRadius: 4, padding: "60px 0" }}
        >
          NO SHOTS
        </div>
      ) : !data ? (
        <div style={{ ...muted, padding: "80px 0" }}>LOADING…</div>
      ) : (
        <>
          <div style={{ borderRadius: 4, boxShadow: `0 0 0 1px ${color}55` }}>
            <CourtMap
              paint={paintFor(data, metric)}
              label={`${name}: ${metric === "frequency" ? "shot locations" : "FG% vs league by zone"}`}
              legend={false}
            />
          </div>
          <div style={{ ...NUM, fontSize: 10.5, color: C.dim, marginTop: 6, lineHeight: 1.5 }}>
            {data.attempts} shots · {formatStat(data.fg_pct, "pct")}
            {data.expected_fg_pct != null && (
              <span style={{ color: C.muted }}>
                {" "}
                (exp. {formatStat(data.expected_fg_pct, "pct")})
              </span>
            )}{" "}
            <span style={{ color: gapColor(data.vs_expected, data.attempts) }}>
              {signed(data.vs_expected)}
            </span>
          </div>
          <div style={{ ...NUM, fontSize: 9.5, color: C.muted, marginTop: 2 }}>
            {data.zones
              .filter((z) => z.share >= 0.15)
              .sort((a, b) => b.share - a.share)
              .map((z) => `${ZONE_SHORT[z.zone] ?? z.zone} ${formatStat(z.share, "pct")}`)
              .join(" · ")}
          </div>
        </>
      )}
    </div>
  );
}

/** Two or three players' shot maps on one shared scale — where each shoots,
 *  or how well by zone. */
export function CompareShotMaps({
  players,
  season,
}: {
  players: { id: string; name: string; color: string }[];
  season: string;
}) {
  const [metric, setMetric] = useState<Exclude<ShotMetric, "shots">>("frequency");
  return (
    <Card style={{ padding: "16px 20px 18px", marginBottom: 16 }}>
      <div
        style={{
          display: "flex",
          justifyContent: "space-between",
          alignItems: "center",
          gap: 12,
          flexWrap: "wrap",
        }}
      >
        <SectionLabelLike>Shot maps</SectionLabelLike>
        <Chips
          value={metric}
          onChange={(v) => setMetric(v as Exclude<ShotMetric, "shots">)}
          options={[
            { value: "frequency", label: "Where" },
            { value: "vs_league", label: "FG% vs league" },
          ]}
        />
      </div>
      <div
        style={{
          fontSize: 11,
          color: C.faint,
          margin: "8px 0 4px",
          lineHeight: 1.5,
          maxWidth: 760,
        }}
      >
        {metric === "frequency"
          ? `Where each player's ${season} shots came from — darker means more often. The line under each map is his share of shots from his main zones.`
          : "Each zone's FG% against the league's there, adjusted for sample size (see a player's own shot map for the raw numbers)."}
      </div>
      <LegendBar kind={metric} />
      <div
        style={{
          display: "grid",
          gridTemplateColumns: "repeat(auto-fit, minmax(240px, 1fr))",
          gap: 18,
        }}
      >
        {players.map((p) => (
          <ComparedMap
            key={p.id}
            playerId={p.id}
            name={p.name}
            season={season}
            color={p.color}
            metric={metric}
          />
        ))}
      </div>
    </Card>
  );
}

function SectionLabelLike({ children }: { children: ReactNode }) {
  return (
    <div
      style={{
        fontFamily: F.mono,
        fontSize: 10,
        color: C.gold,
        letterSpacing: "0.4em",
        textTransform: "uppercase",
      }}
    >
      {children}
    </div>
  );
}
