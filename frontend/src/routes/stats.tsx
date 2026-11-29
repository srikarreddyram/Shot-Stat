import { createFileRoute } from "@tanstack/react-router";
import { useEffect, useMemo, useState } from "react";
import { CareerPanel } from "../components/stat-engine/CareerPanel";
import { SeasonAverages } from "../components/stat-engine/SeasonAverages";
import { ComparePlayers } from "../components/stat-engine/ComparePlayers";
import {
  ArchetypeCard, DefenseCategoryChart, PlayTypeBars, StrengthsChart,
} from "../components/stat-engine/Visuals";
import { ShotMapCard, ShotMapGallery, TeamShotMapCard } from "../components/stat-engine/ShotMap";
import { GameLogCard } from "../components/stat-engine/GameLog";
import { ModeTabs, PlayerLeaderboard, TeamLeaderboard } from "../components/stat-engine/Leaderboard";
import { FormerPlayers } from "../components/stat-engine/FormerPlayers";
import { NewSeasonBanner, SeasonStatus } from "../components/stat-engine/NewSeasonBanner";
import { RadarChart, RADAR_W } from "../components/stat-engine/ComparePlayers";
import {
  C, F, NUM, Bar, Card, DEFAULT_ACCENT, EmptyState,
  ErrorState, GhostButton, RankPill, SectionLabel,
  PlayerAvatar, Segmented, TableSkeleton, TeamBackdrop, TeamChip, TeamPageTint,
  accentVars, teamColor, tierColor, NBAEdgeBezel, NBADefaultWash,
  ChartHeader, CountUp, MOTION_CSS, MiniTable, riseDelay, useViewMode, AppHeader,
} from "../components/stat-engine/ui";
import {
  ArchetypeCatalogueEntry, ArchetypesResponse, Column,
  PlayerArchetype, Row, Stat, PlayerProfile, TeamProfile,
  buildDistributions, formatStat, isRankable, numericValue,
  percentileOf, rankOf, meetsQualifier,
  RADAR_AXES, axisScore, chartOwnedKey,
} from "../lib/stat-engine";

// Stat Engine — browse every stat this project has collected, for every
// player and every team, basic through niche. This answers "what does this
// PLAYER (or team) actually do"; the model-introspection page that used to
// live here now lives at /model.
//
// Three shapes, because they answer different questions:
//   • leaderboard — sortable, "who leads the league in X, and where does
//     this player sit in that list" (the rank column survives a name search,
//     so searching a player inside a sorted stat shows their real rank)
//   • profile     — one entity, every stat, sectioned basic-to-advanced
//   • compare     — two or three players side by side, radar plus every stat
//
// Column names, labels, formats and section grouping all come from the API
// (src/inference/stat_engine.py's STAT_GROUPS). This page deliberately does
// not keep its own copy of that list: a duplicated column list is how a
// renamed stat quietly becomes a permanently-empty column.
//
// Percentiles and ranks are computed here rather than server-side because
// the leaderboard payload is already the whole league — ranking a value
// against it is free on the client and would cost a round trip per profile.
// The logic lives in src/lib/stat-engine.ts; the visual language, shared with
// EnginePage, lives in src/components/stat-engine/ui.tsx.

export const Route = createFileRoute("/stats")({
  head: () => ({
    meta: [
      { title: "SHOT STAT — Stat Engine" },
      { name: "description", content: "Browse, rank and compare every player and team stat the engine tracks, from box-score basics to tracking-derived creation and defensive-activity metrics." },
    ],
  }),
  component: StatEnginePage,
});

const API_BASE = import.meta.env.VITE_API_BASE ?? "http://127.0.0.1:8000";

// Table behaviour that inline styles cannot express: sticky row headers that
// stay put under horizontal scroll, hover that covers a whole row, and zebra
// banding. Sticky cells need an OPAQUE background or the columns they are
// meant to occlude show straight through them, so each state sets a solid
// colour rather than a translucent overlay.
const TABLE_CSS = `
.se-table { border-collapse: separate; border-spacing: 0; width: 100%; }
.se-table th {
  position: sticky; top: 0; z-index: 2; background: ${C.surface};
  padding: 11px 12px; white-space: nowrap; cursor: pointer; user-select: none;
  font-family: ${F.mono}; font-size: 9px; letter-spacing: 0.14em;
  text-transform: uppercase; color: ${C.muted}; text-align: right;
  border-bottom: 1px solid ${C.edge}; transition: color 200ms;
}
.se-table th:hover { color: ${C.gold}; }
.se-table th.se-active { color: ${C.gold}; }
.se-table th.se-left, .se-table td.se-left { text-align: left; }
.se-table td {
  padding: 9px 12px; white-space: nowrap; text-align: right;
  font-family: ${F.mono}; font-variant-numeric: tabular-nums; font-size: 12px;
  color: rgba(240,240,240,0.8); border-bottom: 1px solid ${C.rule};
  transition: background 150ms;
}
.se-table td.se-name { font-family: ${F.body}; font-size: 13px; color: ${C.text}; }
.se-table th.se-stick, .se-table td.se-stick { position: sticky; }
.se-table th.se-stick { z-index: 4; }
.se-table td.se-stick { z-index: 1; background: ${C.surface}; }
/* The pinned offsets must match the rendered widths EXACTLY. A table cell
   sizes itself from its content, so a bare width is only a hint — if the
   rank column renders wider than the offset the name column is pinned at,
   a strip of the scrolling columns shows through the gap between them. */
.se-table th.se-col-rank, .se-table td.se-col-rank {
  left: 0; box-sizing: border-box; width: 58px; min-width: 58px; max-width: 58px;
}
.se-table th.se-col-name, .se-table td.se-col-name { left: 58px; }
.se-table tbody tr:nth-child(even) td,
.se-table tbody tr:nth-child(even) td.se-stick { background: #101018; }
.se-table tbody tr:hover { cursor: pointer; }
.se-table tbody tr:hover td,
.se-table tbody tr:hover td.se-stick { background: #1c1c27; }
/* The pinned region needs a deliberate edge, or the seam where the sticky
   columns occlude the scrolling ones reads as a rendering artefact. */
.se-table th.se-col-name, .se-table td.se-col-name { border-right: 1px solid rgba(201,168,76,0.13); }
/* The game log's chosen game: tinted in the accent, opaque like the rest. */
.se-table tbody tr.se-picked td { background: color-mix(in srgb, var(--se-accent) 15%, ${C.surface}); }
.se-table tbody tr.se-picked td:first-child { box-shadow: inset 3px 0 0 var(--se-accent); }
.se-scroll { overflow: auto; max-height: 70vh; border-radius: 6px; }
.se-scroll::-webkit-scrollbar { height: 9px; width: 9px; }
.se-scroll::-webkit-scrollbar-thumb { background: rgba(201,168,76,0.22); border-radius: 5px; }
.se-scroll::-webkit-scrollbar-track { background: transparent; }
`;

type Mode = "players" | "teams" | "compare" | "former";

function StatEnginePage() {
  const [mode, setMode] = useState<Mode>("players");
  const [playerCols, setPlayerCols] = useState<Column[]>([]);
  const [playerRows, setPlayerRows] = useState<Row[]>([]);
  const [teamCols, setTeamCols] = useState<Column[]>([]);
  const [teamRows, setTeamRows] = useState<Row[]>([]);
  const [archetypeCatalogue, setArchetypeCatalogue] = useState<ArchetypeCatalogueEntry[]>([]);
  const [archetypeByPlayer, setArchetypeByPlayer] = useState<Map<string, PlayerArchetype>>(new Map());
  const [season, setSeason] = useState<string | null>(null);
  // The season the page shows: null is the engine's own default, which stays
  // on last season until the new one is a few weeks old (seasons.py).
  const [viewSeason, setViewSeason] = useState<string | null>(null);
  const [seasonStatus, setSeasonStatus] = useState<SeasonStatus | null>(null);
  const [error, setError] = useState<string | null>(null);
  const [loading, setLoading] = useState(true);

  // `season`: open a player's profile at it (a former player, at his last).
  const [selected, setSelected] = useState<{ kind: "player" | "team"; id: string; season?: string } | null>(null);

  useEffect(() => {
    let cancelled = false;
    const get = (path: string) =>
      fetch(`${API_BASE}${path}`).then((r) => {
        if (!r.ok) throw new Error(`engine returned ${r.status}`);
        return r.json();
      });

    type PlayersResponse = { columns?: Column[]; players?: Row[]; season?: string; season_status?: SeasonStatus };
    type TeamsResponse = { columns?: Column[]; teams?: Row[]; season?: string };

    setLoading(true);
    setError(null);
    const query = viewSeason ? `?season=${encodeURIComponent(viewSeason)}` : "";
    Promise.all([get(`/stats/players${query}`), get(`/stats/teams${query}`), get(`/stats/archetypes${query}`)])
      .then(([p, t, a]: [PlayersResponse, TeamsResponse, ArchetypesResponse]) => {
        if (cancelled) return;
        setSeasonStatus(p.season_status ?? null);
        setPlayerCols(p.columns ?? []);
        setPlayerRows(p.players ?? []);
        setTeamCols(t.columns ?? []);
        setTeamRows(t.teams ?? []);
        setSeason(p.season ?? t.season ?? null);
        setArchetypeCatalogue(a.catalogue ?? []);
        setArchetypeByPlayer(new Map((a.players ?? []).map((pa) => [pa.player_id, pa])));
        setLoading(false);
      })
      .catch((e) => {
        if (cancelled) return;
        setError(e instanceof Error ? e.message : "Could not load");
        setLoading(false);
      });
    return () => { cancelled = true; };
  }, [viewSeason]);

  const teamNames = useMemo(() => {
    const map = new Map<string, string>();
    for (const t of teamRows) {
      const id = t.team_id == null ? null : String(t.team_id);
      if (id) map.set(id, String(t.team_abbrev ?? t.team_name ?? id));
    }
    return map;
  }, [teamRows]);

  // Which team, if any, themes the page. A team profile is its own team; a
  // player profile takes the team they play for. The leaderboards stay on
  // SHOT STAT gold, since no single team owns a league-wide table.
  const themeTeamId = useMemo(() => {
    if (!selected) return null;
    if (selected.kind === "team") return selected.id;
    const row = playerRows.find((r) => String(r.player_id) === selected.id);
    return row?.team_id == null ? null : String(row.team_id);
  }, [selected, playerRows]);
  const themeAbbrev = themeTeamId ? teamNames.get(themeTeamId) ?? null : null;
  const accent = themeAbbrev ? teamColor(themeAbbrev) : DEFAULT_ACCENT;

  return (
    <div style={{
      minHeight: "100vh", background: C.bg, color: C.text, fontFamily: F.body,
      // 400ms, so switching between two players on different teams reads as
      // the page re-theming rather than as a flash.
      transition: "background 400ms",
      ...accentVars(accent),
    }}>
      <style>{TABLE_CSS + MOTION_CSS}</style>
      <NBAEdgeBezel />
      {/* No wash behind the front page's tables: flat reads calmer. */}
      {themeAbbrev ? <TeamPageTint abbrev={themeAbbrev} /> : selected ? <NBADefaultWash /> : null}

      <AppHeader active="stats" sub={season ? `STAT ENGINE · LEAGUE-WIDE ${season}` : "STAT ENGINE · LEAGUE-WIDE"} />

      <div style={{ maxWidth: 1280, margin: "0 auto", padding: "26px 28px 64px", position: "relative", zIndex: 1 }}>
        {error && <ErrorState message={error} />}

        {loading && !error && (
          <>
            <div style={{ height: 34, width: 340, background: "rgba(255,255,255,0.04)", borderRadius: 4, marginBottom: 18 }} />
            <TableSkeleton />
          </>
        )}

        {!loading && !error && (
          selected ? (
            selected.kind === "player" ? (
              <PlayerProfileView
                playerId={selected.id}
                initialSeason={selected.season}
                leagueRows={playerRows}
                leagueColumns={playerCols}
                teamNames={teamNames}
                onBack={() => setSelected(null)}
                onOpenTeam={(id) => setSelected({ kind: "team", id })}
              />
            ) : (
              <TeamProfileView
                teamId={selected.id}
                teamRows={teamRows}
                teamCols={teamCols}
                onBack={() => setSelected(null)}
                onOpenPlayer={(id) => setSelected({ kind: "player", id })}
              />
            )
          ) : (
            <>
              {seasonStatus && season && (
                <NewSeasonBanner status={seasonStatus} showing={season}
                                 onShow={(s) => setViewSeason(s === seasonStatus.default ? null : s)} />
              )}
              <ModeTabs
                value={mode}
                onChange={(v) => setMode(v as Mode)}
                options={[
                  { value: "players", label: "Players" },
                  { value: "teams", label: "Teams" },
                  { value: "compare", label: "Compare" },
                  { value: "former", label: "Legends & former" },
                ]}
              />

              {mode === "players" && (
                <PlayerLeaderboard
                  columns={playerCols}
                  rows={playerRows}
                  teamNames={teamNames}
                  archetypeCatalogue={archetypeCatalogue}
                  archetypeByPlayer={archetypeByPlayer}
                  onOpen={(id) => setSelected({ kind: "player", id })}
                />
              )}
              {mode === "teams" && (
                <TeamLeaderboard
                  columns={teamCols}
                  rows={teamRows}
                  onOpen={(id) => setSelected({ kind: "team", id })}
                />
              )}
              {mode === "former" && (
                <FormerPlayers
                  teamNames={teamNames}
                  onOpen={(id, s) => setSelected({ kind: "player", id, season: s })}
                />
              )}
              {mode === "compare" && (
                <ComparePlayers
                  columns={playerCols}
                  rows={playerRows}
                  teamNames={teamNames}
                  onOpenPlayer={(id) => setSelected({ kind: "player", id })}
                />
              )}
            </>
          )
        )}
      </div>
    </div>
  );
}

// ── Profiles ────────────────────────────────────────────────────────────────

function findStat(profile: PlayerProfile, key: string): Stat | null {
  for (const section of profile.sections) {
    const hit = section.stats.find((s) => s.key === key);
    if (hit) return hit;
  }
  return null;
}

function PlayerProfileView({ playerId, initialSeason, leagueRows, leagueColumns, teamNames, onBack, onOpenTeam }: {
  playerId: string;
  /** Open at this season rather than the leaderboard's (a former player's last). */
  initialSeason?: string;
  leagueRows: Row[];
  leagueColumns: Column[];
  teamNames: Map<string, string>;
  onBack: () => void;
  onOpenTeam: (id: string) => void;
}) {
  const [profile, setProfile] = useState<PlayerProfile | null>(null);
  const [error, setError] = useState<string | null>(null);
  const [view, setView] = useState<"season" | "career">("season");
  const [side, setSide] = useState<"offense" | "defense">("offense");
  // VISUAL (default): a profile-shape radar up top and dense sections
  // rendered as compact bar charts instead of a tall list. LIST: every stat
  // exactly as before, one row apiece — the toggle the user asked for, so
  // switching back costs nothing and loses no information either way.
  const [density, setDensity] = useState<"visual" | "list">("visual");
  const chartDefault = density === "visual" ? "chart" : "table";
  const [radarMode, setRadarMode] = useViewMode(chartDefault);
  const [advanced, toggleAdvanced] = useAdvancedOpen();

  // Which season the profile shows; null is the leaderboard's own season.
  // Starts at initialSeason, not null: one render on the leaderboard's season
  // asked for a former player at a season he never played (a 404).
  const [season, setSeason] = useState<string | null>(initialSeason ?? null);
  useEffect(() => { setSeason(initialSeason ?? null); }, [playerId, initialSeason]);
  const currentSeason = leagueRows.length ? String(leagueRows[0].season ?? "") : null;
  const pickedPast = season != null && season !== currentSeason;
  // A past season is ranked against THAT season's league, not this one's —
  // percentiles against the wrong population would be wrong on every row.
  const [pastLeague, setPastLeague] = useState<{ season: string; rows: Row[]; columns: Column[] } | null>(null);
  useEffect(() => {
    if (!pickedPast || pastLeague?.season === season) return;
    let cancelled = false;
    fetch(`${API_BASE}/stats/players?season=${encodeURIComponent(season!)}`)
      .then((r) => (r.ok ? r.json() : null))
      .then((d) => {
        if (!cancelled && d) setPastLeague({ season: season!, rows: d.players ?? [], columns: d.columns ?? [] });
      })
      .catch(() => { /* ranks fall back to dashes */ });
    return () => { cancelled = true; };
  }, [pickedPast, season, pastLeague?.season]);
  const pastReady = pickedPast && pastLeague?.season === season;
  const rankRows = pastReady ? pastLeague!.rows : leagueRows;
  const rankColumns = pastReady ? pastLeague!.columns : leagueColumns;
  const columnsByKey = useMemo(() => new Map(rankColumns.map((c) => [c.key, c])), [rankColumns]);

  useEffect(() => {
    let cancelled = false;
    setProfile(null);
    setError(null);
    // No season picked: the one the page's leaderboard shows, so the ranks
    // below are always against the same league as the numbers.
    const want = season ?? currentSeason;
    const query = want ? `?season=${encodeURIComponent(want)}` : "";
    fetch(`${API_BASE}/stats/player/${encodeURIComponent(playerId)}${query}`)
      .then((r) => {
        if (!r.ok) throw new Error(`engine returned ${r.status}`);
        return r.json();
      })
      .then((d: PlayerProfile) => { if (!cancelled) setProfile(d); })
      .catch((e) => { if (!cancelled) setError(e instanceof Error ? e.message : "Could not load"); });
    return () => { cancelled = true; };
  }, [playerId, season, currentSeason]);

  // Sorted values per column, once, so each stat row can locate itself in the
  // league without re-scanning the whole table. Also covers every stat
  // RADAR_AXES needs, since those are all already members of some section.
  const distributions = useMemo(
    () => buildDistributions(
      rankRows,
      profile ? profile.sections.flatMap((s) => s.stats.map((x) => x.key)) : [],
      rankColumns
    ),
    [profile, rankRows, rankColumns]
  );

  // This player's own leaderboard row, for the profile-shape radar — the
  // same RADAR_AXES/axisScore ComparePlayers.tsx already uses, just with one
  // series instead of two or three.
  const playerRow = useMemo(
    () => rankRows.find((r) => String(r.player_id) === String(playerId)) ?? null,
    [rankRows, playerId]
  );
  // Below a stat's attempt minimum a player is shown his number but not
  // ranked: ranking him against the qualified field alone put a 25-attempt
  // mid-range shooter at "#198 of 197". An empty distribution is how every
  // bar and rank on the page already says "not ranked".
  const rankDistributions = useMemo(() => {
    if (!playerRow) return distributions;
    const out = new Map(distributions);
    for (const key of distributions.keys()) {
      const column = columnsByKey.get(key);
      if (column && !meetsQualifier(playerRow, column)) out.set(key, []);
    }
    return out;
  }, [distributions, playerRow, columnsByKey]);

  const radarAxes = useMemo(() => {
    if (!playerRow) return [];
    return RADAR_AXES
      .map((axis) => ({ axis, value: axisScore(playerRow, axis, distributions, rankColumns) }))
      .filter((a): a is { axis: typeof RADAR_AXES[number]; value: number } => a.value != null);
  }, [playerRow, distributions, rankColumns]);

  if (error) return <><GhostButton onClick={onBack}>← ALL STATS</GhostButton><div style={{ marginTop: 16 }}><ErrorState message={error} /></div></>;
  if (!profile || (pickedPast && !pastReady)) {
    return (
      <>
        <GhostButton onClick={onBack}>← ALL STATS</GhostButton>
        <div style={{ marginTop: 16 }}><TableSkeleton rows={8} /></div>
      </>
    );
  }

  const teamLabel = profile.team_id ? teamNames.get(String(profile.team_id)) : null;
  const accent = teamLabel ? teamColor(teamLabel) : C.gold;
  const physique = ["position", "height", "weight"]
    .map((k) => {
      const s = findStat(profile, k);
      if (!s || s.value == null) return null;
      return k === "weight" ? `${formatStat(s.value, s.fmt)} lb` : formatStat(s.value, s.fmt);
    })
    .filter(Boolean)
    .join("  ·  ");

  const headline = [
    { key: "off_rating", label: "Offense" },
    { key: "def_rating_ours", label: "Defense" },
    { key: "two_k_overall", label: "NBA 2K" },
  ]
    .map(({ key, label }) => {
      const s = findStat(profile, key);
      const v = numericValue(s?.value);
      if (v == null) return null;
      const sorted = distributions.get(key) ?? [];
      return { label, value: v, pct: percentileOf(v, sorted, key), rank: rankOf(v, sorted, key) };
    })
    .filter((x): x is NonNullable<typeof x> => x != null);

  const infoSections = profile.sections.filter((s) => s.side === "info");
  const officialAdvanced = profile.sections.find((s) => s.side === "advanced" && s.stats.length > 0);
  // A stat a chart already shows in full is left out of the lists below it.
  const sideSections = profile.sections
    .filter((s) => s.side === side)
    .map((s) => ({ ...s, stats: s.stats.filter((x) => !chartOwnedKey(x.key, side)) }))
    .filter((s) => s.stats.length > 0);

  const sectionCard = (section: (typeof profile.sections)[number], key: string, i: number) => (
    <div key={key} className="se-rise" style={{ breakInside: "avoid", marginBottom: 16, ...riseDelay(i) }}>
      <Card style={{ padding: "15px 19px 9px" }}>
        <div style={{ marginBottom: 12 }}><SectionLabel>{section.label}</SectionLabel></div>
        {density === "visual" && section.stats.length > COMPACT_THRESHOLD ? (
          <CompactStatBars rows={foldVolumes(section.stats, columnsByKey)} distributions={rankDistributions} />
        ) : (
          foldVolumes(section.stats, columnsByKey).map(({ stat, volume }) => (
            <StatRow key={stat.key} stat={stat} volume={volume} sorted={rankDistributions.get(stat.key) ?? []} />
          ))
        )}
      </Card>
    </div>
  );

  return (
    <>
      <div style={{ display: "flex", justifyContent: "space-between", alignItems: "center", gap: 12, marginBottom: 16 }}>
        <GhostButton onClick={onBack}>← ALL STATS</GhostButton>
        <SeasonPicker
          value={profile.season}
          seasons={profile.available_seasons ?? [profile.season]}
          onChange={(v) => setSeason(v === currentSeason ? null : v)}
        />
      </div>

      {/* ── BASIC ─────────────────────────────────────────────────────────
          What most visits are for: who he is, his box score season by
          season, and where he shoots. Everything else sits behind the
          ADVANCED STATS button below. */}
      <div className="se-rise">
      <Card accent={accent} style={{ padding: "22px 26px", marginBottom: 16, position: "relative", overflow: "hidden" }}>
        <TeamBackdrop teamId={profile.team_id} abbrev={teamLabel} height={260} />
        <div style={{ display: "flex", justifyContent: "space-between", gap: 28, flexWrap: "wrap", alignItems: "flex-end", position: "relative", zIndex: 1 }}>
          <div style={{ minWidth: 220, display: "flex", alignItems: "center", gap: 18 }}>
            <PlayerAvatar playerId={playerId} teamAbbrev={teamLabel} size={86} variant="large" />
            <div>
            <div style={{ fontFamily: F.display, fontSize: 42, lineHeight: 1.05, letterSpacing: "0.02em" }}>
              {profile.name}
            </div>
            <div style={{ display: "flex", gap: 12, alignItems: "center", marginTop: 8, flexWrap: "wrap" }}>
              {profile.team_id && (
                <button
                  onClick={() => onOpenTeam(String(profile.team_id))}
                  style={{
                    background: `${accent}1F`, border: `1px solid ${accent}55`,
                    color: accent, cursor: "pointer", borderRadius: 2, padding: "3px 9px",
                    fontFamily: F.mono, fontSize: 10, letterSpacing: "0.2em", transition: "all 200ms",
                  }}
                  onMouseEnter={(e) => (e.currentTarget.style.background = `${accent}38`)}
                  onMouseLeave={(e) => (e.currentTarget.style.background = `${accent}1F`)}
                >
                  {teamLabel ?? "TEAM"} →
                </button>
              )}
              {physique && (
                <span style={{ ...NUM, fontSize: 11, color: C.muted, letterSpacing: "0.06em" }}>{physique}</span>
              )}
            </div>
            </div>
          </div>

          <div style={{ display: "flex", gap: 30, flexWrap: "wrap" }}>
            {headline.map((h) => (
              <div key={h.label} style={{ minWidth: 78 }}>
                <div style={{ fontFamily: F.mono, fontSize: 9, color: C.muted, letterSpacing: "0.25em", textTransform: "uppercase" }}>
                  {h.label}
                </div>
                <div style={{ fontFamily: F.display, fontSize: 44, lineHeight: 1.05, color: tierColor(h.pct) }}>
                  <CountUp value={h.value} />
                </div>
                {h.rank && (
                  <div style={{ ...NUM, fontSize: 9.5, color: C.muted }}>
                    #{h.rank.rank} / {h.rank.outOf}
                  </div>
                )}
              </div>
            ))}
          </div>
        </div>
      </Card>
      </div>

      <div className="se-rise" style={riseDelay(1)}>
        <SeasonAverages kind="player" id={playerId} />
      </div>

      <div className="se-rise" style={riseDelay(2)}>
        <ShotMapCard playerId={playerId} season={profile.season} distributions={rankDistributions} defaultMode={chartDefault} />
      </div>

      <div className="se-rise" style={riseDelay(3)}>
        <GameLogCard kind="player" id={playerId} season={profile.season} />
      </div>

      {/* "Info" sections (Overview, Ratings) belong to neither side of the
          ball — shown once here, above the split, rather than duplicated
          into both tabs or hidden behind either one. */}
      <div style={{ columnWidth: 320, columnGap: 16 }}>
        <div style={{ breakInside: "avoid", marginBottom: 16 }}>
          <ArchetypeCard playerId={playerId} season={profile.season} />
        </div>
        {infoSections.map((section, i) => sectionCard(section, section.group, i + 3))}
      </div>

      <AdvancedToggle open={advanced} onToggle={toggleAdvanced}
                      contents="Official NBA advanced stats · shot maps by shot type, clutch, defense and vs last season · profile shape · strengths & weaknesses · shot difficulty · play types · creation · hustle · defense" />

      {/* ── ADVANCED ──────────────────────────────────────────────────── */}
      {advanced && (
        <div className="se-rise">
          {officialAdvanced && (
            <Card style={{ padding: "15px 19px 9px", marginBottom: 16 }}>
              <div style={{ marginBottom: 6 }}><SectionLabel>{officialAdvanced.label}</SectionLabel></div>
              <div style={{ fontSize: 11.5, color: C.faint, marginBottom: 10, lineHeight: 1.55, maxWidth: 780 }}>
                {profile.season} regular season, as the NBA publishes them, ranked among players with 1,000+
                possessions. The on-court ratings are his team's points scored and allowed per 100 possessions
                while he plays — not this page's 0-99 offense and defense ratings.
              </div>
              {density === "visual" ? (
                <div style={{ columnWidth: 300, columnGap: 28 }}>
                  <CompactStatBars rows={foldVolumes(officialAdvanced.stats, columnsByKey)} distributions={rankDistributions} />
                </div>
              ) : (
                foldVolumes(officialAdvanced.stats, columnsByKey).map(({ stat, volume }) => (
                  <StatRow key={stat.key} stat={stat} volume={volume} sorted={rankDistributions.get(stat.key) ?? []} />
                ))
              )}
            </Card>
          )}

          <SeasonAverages kind="player" id={playerId} set="advanced" />

          <ShotMapGallery playerId={playerId} season={profile.season} defaultMode={chartDefault} />

          {radarAxes.length >= 3 && (
            <Card style={{ padding: "18px 22px 20px", marginBottom: 16 }}>
              <ChartHeader title="Profile shape" mode={radarMode} onChange={setRadarMode} />
              <div style={{ fontSize: 11.5, color: C.faint, margin: "8px 0 14px", lineHeight: 1.55, maxWidth: 720 }}>
                Each axis is the league percentile of this player's measured stats in that area — a
                summary of the sections below, not a separate rating. Further out is better on every axis.
              </div>
              {radarMode === "table" ? (
                <MiniTable
                  headers={["Area", "League percentile"]}
                  rows={radarAxes.map((a) => [
                    a.axis.label,
                    <span style={{ color: tierColor(a.value) }}>{Math.round(a.value * 100)}</span>,
                  ])}
                />
              ) : (
                <div style={{ display: "flex", justifyContent: "center" }}>
                  <div style={{ maxWidth: RADAR_W, width: "100%" }}>
                    <RadarChart
                      axes={radarAxes.map((a) => a.axis.label)}
                      series={[{ color: accent, values: radarAxes.map((a) => a.value) }]}
                    />
                  </div>
                </div>
              )}
            </Card>
          )}

          <StrengthsChart profile={profile} distributions={rankDistributions} defaultMode={chartDefault} />

          <div style={{ display: "flex", justifyContent: "space-between", alignItems: "center", gap: 16, flexWrap: "wrap", marginBottom: 16 }}>
            <Segmented
              value={side}
              onChange={(v) => setSide(v as "offense" | "defense")}
              options={[
                { value: "offense", label: "OFFENSE" },
                { value: "defense", label: "DEFENSE" },
              ]}
            />
            <div style={{ display: "flex", gap: 16, flexWrap: "wrap" }}>
              <Segmented
                value={density}
                onChange={(v) => setDensity(v as "visual" | "list")}
                options={[
                  { value: "visual", label: "VISUAL" },
                  { value: "list", label: "LIST" },
                ]}
              />
              <Segmented
                value={view}
                onChange={(v) => setView(v as "season" | "career")}
                options={[
                  { value: "season", label: "THIS SEASON" },
                  { value: "career", label: "CAREER" },
                ]}
              />
            </div>
          </div>

          {view === "career" ? (
            <CareerPanel playerId={playerId} season={profile.season} side={side} defaultMode={chartDefault} />
          ) : (
            <>
              <div style={{ fontSize: 11.5, color: C.faint, marginBottom: 16, lineHeight: 1.6, maxWidth: 780 }}>
                Bars and ranks place this player against everyone the stat is measured for, and are coloured
                by tier — green is top of the league, red is bottom. A dash means no measurement, not a zero.
                Stats with no better-or-worse direction (height, shot-diet shares) are shown without a rank.
              </div>

              <div key={side} className="se-rise">
                {side === "offense" && <PlayTypeBars profile={profile} distributions={rankDistributions} defaultMode={chartDefault} />}
                {side === "defense" && <DefenseCategoryChart profile={profile} distributions={rankDistributions} defaultMode={chartDefault} />}
              </div>

              {sideSections.length === 0 ? (
                <EmptyState>NO {side.toUpperCase()} STATS FOR THIS PLAYER</EmptyState>
              ) : (
                /* Columns, not grid: the sections are wildly different heights
                   (Shooting has 16 rows, Overview 6) and a grid leaves a tall
                   hole under the short ones. CSS columns pack them. */
                <div style={{ columnWidth: 350, columnGap: 16 }}>
                  {sideSections.map((section, i) => sectionCard(section, `${side}-${section.group}`, i))}
                </div>
              )}
            </>
          )}
        </div>
      )}
    </>
  );
}

// ── Basic / advanced ─────────────────────────────────────────────────────────
// A profile opens on the basics; the long tail of advanced and tracking stats
// is one click away rather than five screens of scrolling. Whether it was
// left open is remembered per viewer, so someone who always wants the
// advanced view does not have to keep asking for it.
const ADVANCED_KEY = "se-profile-advanced";

function useAdvancedOpen() {
  const [open, setOpen] = useState(false);
  useEffect(() => {
    try { setOpen(window.localStorage.getItem(ADVANCED_KEY) === "1"); } catch { /* storage unavailable */ }
  }, []);
  const toggle = () => {
    setOpen((was) => {
      try { window.localStorage.setItem(ADVANCED_KEY, was ? "0" : "1"); } catch { /* storage unavailable */ }
      return !was;
    });
  };
  return [open, toggle] as const;
}

function AdvancedToggle({ open, onToggle, contents }: { open: boolean; onToggle: () => void; contents: string }) {
  const [hover, setHover] = useState(false);
  return (
    <button
      onClick={onToggle}
      aria-expanded={open}
      onMouseEnter={() => setHover(true)}
      onMouseLeave={() => setHover(false)}
      style={{
        width: "100%", display: "flex", alignItems: "center", justifyContent: "space-between", gap: 16,
        background: open || hover ? C.hover : C.surface, cursor: "pointer", textAlign: "left",
        border: `1px solid ${open || hover ? C.edgeStrong : C.edge}`, borderRadius: 6,
        padding: "14px 20px", marginBottom: 16, transition: "all 200ms", color: C.text,
      }}
    >
      <span style={{ minWidth: 0 }}>
        <span style={{ display: "block", fontFamily: F.display, fontSize: 22, letterSpacing: "0.06em", color: C.gold, lineHeight: 1.1 }}>
          {open ? "HIDE ADVANCED STATS" : "ADVANCED STATS"}
        </span>
        <span style={{ display: "block", fontSize: 11.5, color: C.faint, marginTop: 4 }}>{contents}</span>
      </span>
      <span aria-hidden style={{
        fontFamily: F.mono, fontSize: 16, color: C.gold, flexShrink: 0,
        transform: open ? "rotate(180deg)" : "none", transition: "transform 250ms",
      }}>▾</span>
    </button>
  );
}

/** The profile's season: every season he has shot data for, newest first. */
function SeasonPicker({ value, seasons, onChange }: { value: string; seasons: string[]; onChange: (s: string) => void }) {
  if (seasons.length <= 1) {
    return <span style={{ ...NUM, fontSize: 10, color: C.muted, letterSpacing: "0.25em" }}>{value}</span>;
  }
  return (
    <label style={{ display: "inline-flex", alignItems: "center", gap: 8 }}>
      <span style={{ ...NUM, fontSize: 9, color: C.muted, letterSpacing: "0.25em" }}>SEASON</span>
      <select
        value={value}
        onChange={(e) => onChange(e.target.value)}
        aria-label="Season"
        style={{
          background: C.surface, color: C.gold, border: `1px solid ${C.edgeStrong}`, borderRadius: 3,
          padding: "5px 9px", fontFamily: F.mono, fontSize: 11, letterSpacing: "0.12em", cursor: "pointer",
        }}
      >
        {seasons.map((s) => (
          <option key={s} value={s}>{s}</option>
        ))}
      </select>
    </label>
  );
}

// A rate and the attempts behind it used to be two rows ("Pull-up — FG%",
// then "Pull-up — attempts"), which doubled the length of every shooting
// list. When a rate's qualifying volume (Column.qualify_key) is in the same
// section, it is printed under the rate instead of on a row of its own.
type FoldedRow = { stat: Stat; volume?: Stat };

function foldVolumes(stats: Stat[], columns: Map<string, Column>): FoldedRow[] {
  const byKey = new Map(stats.map((s) => [s.key, s]));
  const folded = new Set<string>();
  const rows: FoldedRow[] = [];
  for (const stat of stats) {
    const volumeKey = columns.get(stat.key)?.qualify_key;
    // Games played is the minimum behind per-game averages, but it is a stat in
    // its own right, not a footnote to one of them.
    const volume = volumeKey && volumeKey !== stat.key && volumeKey !== "games_played"
      ? byKey.get(volumeKey) : undefined;
    if (volume && !folded.has(volume.key)) {
      folded.add(volume.key);
      rows.push({ stat, volume });
    } else {
      rows.push({ stat });
    }
  }
  return rows.filter((r) => !folded.has(r.stat.key));
}

/** "Pull-up — attempts" → "attempts"; "Rim (< 6 ft) — shots defended" →
 *  "shots defended"; "Restricted area attempts" → "attempts";
 *  "Possessions played" → "possessions". */
function volumeNoun(label: string): string {
  if (label.includes(" — ")) return label.split(" — ").pop()!;
  const noun = label.match(/attempts|possessions|shots/i);
  return noun ? noun[0].toLowerCase() : label.split(" ").pop()!;
}

function VolumeNote({ volume }: { volume?: Stat }) {
  if (!volume || volume.value == null || volume.value === "") return null;
  return (
    <span style={{ ...NUM, display: "block", fontSize: 9.5, color: C.muted, marginTop: 2 }}>
      {formatStat(volume.value, volume.fmt)} {volumeNoun(volume.label)}
    </span>
  );
}

function StatRow({ stat, sorted, volume }: { stat: Stat; sorted: number[]; volume?: Stat }) {
  const numeric = numericValue(stat.value);
  const rankable = isRankable(stat.key, stat.fmt);
  const pct = rankable && numeric != null ? percentileOf(numeric, sorted, stat.key) : null;
  const rank = rankable && numeric != null ? rankOf(numeric, sorted, stat.key) : null;
  const missing = stat.value == null || stat.value === "";

  return (
    <div style={{ padding: "8px 0", borderBottom: `1px solid ${C.rule}` }}>
      <div style={{ display: "flex", justifyContent: "space-between", gap: 12, alignItems: "baseline" }}>
        <div style={{ fontSize: 12.5, color: missing ? C.faint : C.dim }}>
          {stat.label}
          <VolumeNote volume={volume} />
        </div>
        <div style={{ ...NUM, fontSize: 13, color: missing ? C.muted : C.text, whiteSpace: "nowrap", fontWeight: missing ? 400 : 500 }}>
          {formatStat(stat.value, stat.fmt)}
        </div>
      </div>
      {pct != null && (
        <div style={{ display: "flex", alignItems: "center", gap: 9, marginTop: 6 }}>
          <Bar pct={pct} />
          {rank && <RankPill rank={rank.rank} outOf={rank.outOf} pct={pct} />}
        </div>
      )}
    </div>
  );
}

// Sections past this many stats get the compact treatment in VISUAL mode —
// short sections (Overview, Ratings, most Hustle groups) are already
// scannable at a glance and gain nothing from being squeezed further; the
// long ones (Shooting ~20 rows, Creation ~17, Defense ~24) are exactly what
// made the page feel like an endless scroll.
const COMPACT_THRESHOLD = 8;

// One line per stat instead of StatRow's two (label+value, then bar+rank on
// its own row below) — same bar, same rank pill, same every underlying
// number, just laid out so a 20-stat section reads as one glance down a
// column of thin bars rather than a page and a half of scrolling.
function CompactStatBars({ rows, distributions }: { rows: FoldedRow[]; distributions: Map<string, number[]> }) {
  return (
    <div>
      {rows.map(({ stat, volume }) => {
        const numeric = numericValue(stat.value);
        const rankable = isRankable(stat.key, stat.fmt);
        const sorted = distributions.get(stat.key) ?? [];
        const pct = rankable && numeric != null ? percentileOf(numeric, sorted, stat.key) : null;
        const rank = rankable && numeric != null ? rankOf(numeric, sorted, stat.key) : null;
        const missing = stat.value == null || stat.value === "";

        return (
          <div
            key={stat.key}
            style={{ display: "flex", alignItems: "center", gap: 10, padding: "5px 0", borderBottom: `1px solid ${C.rule}` }}
          >
            <div style={{ flex: "1.3 1 0", minWidth: 0, fontSize: 11, color: missing ? C.faint : C.dim, lineHeight: 1.3 }}>
              {stat.label}
              <VolumeNote volume={volume} />
            </div>
            <div style={{ flex: "1 1 0", minWidth: 36 }}>
              {pct != null && <Bar pct={pct} height={5} />}
            </div>
            <div style={{
              ...NUM, fontSize: 11.5, width: 52, flexShrink: 0, textAlign: "right",
              color: missing ? C.muted : C.text, fontWeight: missing ? 400 : 500,
            }}>
              {formatStat(stat.value, stat.fmt)}
            </div>
            <div style={{ width: 46, flexShrink: 0 }}>
              {rank && pct != null && <RankPill rank={rank.rank} outOf={rank.outOf} pct={pct} />}
            </div>
          </div>
        );
      })}
    </div>
  );
}

function TeamProfileView({ teamId, teamRows, teamCols, onBack, onOpenPlayer }: {
  teamId: string;
  teamRows: Row[];
  teamCols: Column[];
  onBack: () => void;
  onOpenPlayer: (id: string) => void;
}) {
  const [profile, setProfile] = useState<TeamProfile | null>(null);
  const [error, setError] = useState<string | null>(null);
  const [advanced, toggleAdvanced] = useAdvancedOpen();
  // The season the page's leaderboard shows, so the profile matches it.
  const leagueSeason = teamRows.length ? String(teamRows[0].season ?? "") : "";

  useEffect(() => {
    let cancelled = false;
    setProfile(null);
    setError(null);
    fetch(`${API_BASE}/stats/team/${encodeURIComponent(teamId)}${leagueSeason ? `?season=${encodeURIComponent(leagueSeason)}` : ""}`)
      .then((r) => {
        if (!r.ok) throw new Error(`engine returned ${r.status}`);
        return r.json();
      })
      .then((d: TeamProfile) => { if (!cancelled) setProfile(d); })
      .catch((e) => { if (!cancelled) setError(e instanceof Error ? e.message : "Could not load"); });
    return () => { cancelled = true; };
  }, [teamId, leagueSeason]);

  const leagueRow = useMemo(
    () => teamRows.find((r) => String(r.team_id) === String(teamId)) ?? null,
    [teamRows, teamId]
  );
  const distributions = useMemo(
    () => buildDistributions(teamRows, teamCols.map((c) => c.key)),
    [teamCols, teamRows]
  );
  const rosterDistributions = useMemo(() => {
    const players = (profile?.roster ?? []).map((p) => ({
      off_rating: p.off_rating, def_rating_ours: p.def_rating_ours,
    })) as Row[];
    return buildDistributions(players, ["off_rating", "def_rating_ours"]);
  }, [profile]);

  if (error) return <><GhostButton onClick={onBack}>← ALL STATS</GhostButton><div style={{ marginTop: 16 }}><ErrorState message={error} /></div></>;
  if (!profile) {
    return (
      <>
        <GhostButton onClick={onBack}>← ALL STATS</GhostButton>
        <div style={{ marginTop: 16 }}><TableSkeleton rows={8} /></div>
      </>
    );
  }

  const defRating = numericValue(leagueRow?.def_rating);
  const defPct = defRating != null ? percentileOf(defRating, distributions.get("def_rating") ?? [], "def_rating") : null;
  const defRank = defRating != null ? rankOf(defRating, distributions.get("def_rating") ?? [], "def_rating") : null;

  return (
    <>
      <div style={{ display: "flex", justifyContent: "space-between", alignItems: "center", gap: 12, marginBottom: 16 }}>
        <GhostButton onClick={onBack}>← ALL STATS</GhostButton>
        <span style={{ ...NUM, fontSize: 10, color: C.muted, letterSpacing: "0.25em" }}>{profile.season}</span>
      </div>

      <Card accent={teamColor(profile.team_abbrev)} style={{ padding: "26px 26px", marginBottom: 16, position: "relative", overflow: "hidden" }}>
        <TeamBackdrop teamId={profile.team_id} abbrev={profile.team_abbrev} height={300} />
        <div style={{ display: "flex", justifyContent: "space-between", gap: 28, flexWrap: "wrap", alignItems: "flex-end", position: "relative", zIndex: 1 }}>
          <div>
            <div style={{ fontFamily: F.display, fontSize: 42, lineHeight: 1.05, letterSpacing: "0.02em" }}>
              {profile.team_name ?? profile.team_id}
            </div>
            <div style={{ display: "flex", gap: 12, alignItems: "center", marginTop: 8 }}>
              <TeamChip abbrev={profile.team_abbrev} size="lg" />
              <span style={{ ...NUM, fontSize: 10, color: C.muted, letterSpacing: "0.25em" }}>
                {profile.roster.length} PLAYERS
              </span>
            </div>
          </div>
          {defRating != null && (
            <div style={{ minWidth: 96 }}>
              <div style={{ fontFamily: F.mono, fontSize: 9, color: C.muted, letterSpacing: "0.25em", textTransform: "uppercase" }}>
                Def rating
              </div>
              <div style={{ fontFamily: F.display, fontSize: 44, lineHeight: 1.05, color: tierColor(defPct) }}>
                {defRating.toFixed(1)}
              </div>
              {defRank && <div style={{ ...NUM, fontSize: 9.5, color: C.muted }}>#{defRank.rank} / {defRank.outOf}</div>}
            </div>
          )}
        </div>
      </Card>

      <Card style={{ padding: "15px 19px 12px", marginBottom: 16 }}>
        <div style={{ marginBottom: 12 }}>
          <SectionLabel>Roster · {profile.roster_season ?? profile.season}</SectionLabel>
          {profile.roster_season && profile.roster_season !== profile.season && (
            <div style={{ fontSize: 11, color: C.faint, marginTop: 6, lineHeight: 1.5 }}>
              Signed for {profile.roster_season}. Ratings are from {profile.season}; NEW players have no{" "}
              {profile.season} numbers.
            </div>
          )}
        </div>
        <table className="se-table" style={{ marginTop: -2 }}>
          <thead>
            <tr>
              <th className="se-left" style={{ cursor: "default", position: "static" }}>Player</th>
              <th style={{ cursor: "default", position: "static" }}>Pos</th>
              <th style={{ cursor: "default", position: "static" }}>Off</th>
              <th style={{ cursor: "default", position: "static" }}>Def</th>
            </tr>
          </thead>
          <tbody>
            {profile.roster.map((p) => (
              <tr key={p.player_id} onClick={p.no_stats ? undefined : () => onOpenPlayer(p.player_id)}
                  style={p.no_stats ? { cursor: "default" } : undefined}>
                <td className="se-name se-left" style={{ padding: "7px 12px" }}>
                  <span style={{ display: "inline-flex", alignItems: "center", gap: 9 }}>
                    <PlayerAvatar playerId={p.player_id} teamAbbrev={profile.team_abbrev} size={24} />
                    {p.name}
                    {/* A rookie or new arrival: on the signed roster, no numbers yet. */}
                    {p.no_stats && (
                      <span title={`No ${profile.season} stats`} style={{ ...NUM, fontSize: 8.5, letterSpacing: "0.16em", color: C.gold,
                                     border: `1px solid ${C.edgeStrong}`, borderRadius: 2, padding: "1px 5px" }}>
                        NEW
                      </span>
                    )}
                  </span>
                </td>
                <td style={{ color: C.muted, fontSize: 11, padding: "7px 12px" }}>{p.position ?? "—"}</td>
                <RosterRating value={p.off_rating} sorted={rosterDistributions.get("off_rating") ?? []} statKey="off_rating" />
                <RosterRating value={p.def_rating_ours} sorted={rosterDistributions.get("def_rating_ours") ?? []} statKey="def_rating_ours" />
              </tr>
            ))}
          </tbody>
        </table>
        {profile.roster.length === 0 && <EmptyState>NO ROSTERED PLAYERS THIS SEASON</EmptyState>}
      </Card>

      <div className="se-rise">
        <SeasonAverages kind="team" id={teamId} />
      </div>

      <div className="se-rise" style={riseDelay(1)}>
        <TeamShotMapCard teamId={teamId} season={profile.season} />
      </div>

      <div className="se-rise" style={riseDelay(2)}>
        <GameLogCard kind="team" id={teamId} season={profile.season} onOpenPlayer={onOpenPlayer} />
      </div>

      <AdvancedToggle open={advanced} onToggle={toggleAdvanced}
                      contents="Official NBA advanced stats, season by season · team overall, offense and defense, ranked against the league" />

      {advanced && (
        <div className="se-rise">
        <SeasonAverages kind="team" id={teamId} set="advanced" />
        <div style={{ display: "grid", gridTemplateColumns: "repeat(auto-fit, minmax(300px, 1fr))", gap: 16, alignItems: "start" }}>
          {(["info", "offense", "defense"] as const).map((side) => {
            const cols = teamCols.filter((c) => c.side === side && c.key !== "roster_size");
            if (cols.length === 0) return null;
            return (
              <Card key={side} style={{ padding: "15px 19px 9px" }}>
                <div style={{ marginBottom: 12 }}><SectionLabel>{side === "info" ? "Team overall" : `Team ${side}`}</SectionLabel></div>
                {cols.map((c) => (
                  <StatRow
                    key={c.key}
                    stat={{
                      key: c.key,
                      label: c.derived ? `${c.label} (roster avg)` : c.label,
                      fmt: c.fmt,
                      value: leagueRow ? (leagueRow[c.key] as number | string | null) : null,
                    }}
                    sorted={distributions.get(c.key) ?? []}
                  />
                ))}
              </Card>
            );
          })}
        </div>
        </div>
      )}
    </>
  );
}

/** A roster rating cell, tinted against THIS ROSTER rather than the league —
 *  the question a roster list answers is "who on this team", so a league tint
 *  would paint a whole rebuilding roster uniformly red and say nothing. */
function RosterRating({ value, sorted, statKey }: { value: number | null; sorted: number[]; statKey: string }) {
  const pct = value != null ? percentileOf(value, sorted, statKey) : null;
  return (
    <td style={{ padding: "7px 12px", color: pct != null ? tierColor(pct) : C.muted, fontSize: 11.5 }}>
      {formatStat(value, "num")}
    </td>
  );
}
