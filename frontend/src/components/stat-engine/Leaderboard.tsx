import { ReactNode, useMemo, useState } from "react";
import {
  ArchetypeCatalogueEntry,
  Column,
  LOWER_IS_BETTER,
  PlayerArchetype,
  Row,
  buildDistributions,
  foldAccents,
  formatStat,
  hasArchetype,
  isRankable,
  matchesQuery,
  meetsQualifier,
  numericValue,
  percentileOf,
  rankOf,
  sortRows,
} from "../../lib/stat-engine";
import { C, Card, EmptyState, F, PlayerAvatar, teamColor, tierColor } from "./ui";

// The Stat Engine's front page: the player and team tables. Deliberately
// calmer than the profile pages — one toolbar row, sentence-case headers, no
// banding — with its own `.sb` styles so the profile tables (`.se-table`) are
// not affected.

const BOARD_CSS = `
.sb-scroll { overflow: auto; max-height: calc(100vh - 250px); min-height: 380px; }
.sb { border-collapse: separate; border-spacing: 0; width: 100%; font-variant-numeric: tabular-nums; }
.sb th {
  position: sticky; top: 0; z-index: 2; background: ${C.surface};
  height: 42px; padding: 6px 12px; cursor: pointer; user-select: none;
  font: 500 11px/1.3 ${F.body}; color: ${C.muted}; text-align: right; vertical-align: middle;
  border-bottom: 1px solid ${C.edge};
}
.sb th:hover { color: ${C.text}; }
.sb th.sb-active { color: ${C.gold}; }
.sb th > span { display: inline-block; max-width: 110px; }
.sb td {
  height: 48px; padding: 0 12px; text-align: right; white-space: nowrap;
  font: 400 13px ${F.body}; color: ${C.dim}; border-bottom: 1px solid ${C.rule};
  background: ${C.surface};
}
.sb tbody tr { cursor: pointer; }
.sb tbody tr:hover td { background: #171721; }
.sb tbody tr:last-child td { border-bottom: none; }
.sb .sb-rank, .sb .sb-name { position: sticky; z-index: 1; text-align: left; }
.sb th.sb-rank, .sb th.sb-name { z-index: 4; }
/* The name column is pinned at the rank column's exact rendered width. */
.sb .sb-rank { left: 0; box-sizing: border-box; width: 50px; min-width: 50px; max-width: 50px; padding: 0 0 0 16px; }
.sb .sb-name { left: 50px; width: 30%; min-width: 190px; color: ${C.text}; }
.sb td.sb-rank { color: ${C.muted}; font-size: 12px; }
/* On a phone the pinned columns give up the photo and wrap long names, so
   there is room left for the numbers. */
@media (max-width: 640px) {
  .sb .sb-rank { width: 36px; min-width: 36px; max-width: 36px; padding-left: 10px; }
  .sb .sb-name { left: 36px; width: auto; min-width: 128px; max-width: 128px; padding: 0 8px; white-space: normal; }
  .sb .sb-avatar, .sb .sb-arch { display: none; }
  .sb td, .sb th { padding-left: 8px; padding-right: 8px; }
}
.sb-control {
  height: 36px; box-sizing: border-box; background: ${C.surface}; color: ${C.text};
  border: 1px solid ${C.edge}; border-radius: 6px; padding: 0 12px;
  font: 400 13px ${F.body}; outline: none;
}
.sb-control:focus-visible { border-color: ${C.edgeStrong}; }
button.sb-control { cursor: pointer; }
.sb-tab {
  background: none; border: none; border-bottom: 2px solid transparent; cursor: pointer;
  padding: 0 0 10px; margin-bottom: -1px; font: 500 14px ${F.body}; color: ${C.muted};
}
.sb-tab:hover { color: ${C.text}; }
.sb-tab[aria-pressed="true"] { color: ${C.text}; border-bottom-color: ${C.gold}; }
`;

/** The front page's tabs: underlined text rather than a boxed control. */
export function ModeTabs({
  options,
  value,
  onChange,
}: {
  options: { value: string; label: string }[];
  value: string;
  onChange: (v: string) => void;
}) {
  return (
    <div
      style={{
        display: "flex",
        gap: 26,
        flexWrap: "wrap",
        borderBottom: `1px solid ${C.edge}`,
        marginBottom: 16,
      }}
    >
      <style>{BOARD_CSS}</style>
      {options.map((o) => (
        <button
          key={o.value}
          className="sb-tab"
          aria-pressed={o.value === value}
          onClick={() => onChange(o.value)}
        >
          {o.label}
        </button>
      ))}
    </div>
  );
}

// The view the players table opens on: the box-score line most visits are
// after, picked from several of the API's groups. Only the keys and their
// short headings live here; formats, qualifiers and full names still come
// from the API, and a key it stops sending simply drops out.
const SUMMARY = "summary";
const SUMMARY_COLUMNS: [key: string, short: string][] = [
  ["games_played", "GP"],
  ["min_per_game", "MIN"],
  ["pts", "PTS"],
  ["reb", "REB"],
  ["ast", "AST"],
  ["stl_per_game", "STL"],
  ["blk_per_game", "BLK"],
  ["season_fg_pct", "FG%"],
  ["adv_ts_pct", "TS%"],
];
const SHORT_LABELS = new Map(SUMMARY_COLUMNS);

type Sort = { key: string; dir: "asc" | "desc" };

const NAME_KEYS = new Set(["name", "team_name"]);

/** A fresh column opens on "who leads the league": descending, except where
 *  lower is better (and names, which read A to Z). */
const openingSort = (key: string): Sort => ({
  key,
  dir: NAME_KEYS.has(key) || LOWER_IS_BETTER.has(key) ? "asc" : "desc",
});

function useSort(initial: Sort) {
  const [sort, setSort] = useState<Sort>(initial);
  const toggle = (key: string) =>
    setSort((s) =>
      s.key === key ? { key, dir: s.dir === "asc" ? "desc" : "asc" } : openingSort(key),
    );
  return { sort, setSort, toggle };
}

/** The column being sorted on, when it is one that can be ranked at all. */
function useRanking(columns: Column[], rows: Row[], sortKey: string) {
  const sorted = columns.find((c) => c.key === sortKey);
  const rankingBy = sorted && isRankable(sorted.key, sorted.fmt) ? sorted : null;
  const distribution = useMemo(
    () =>
      rankingBy
        ? (buildDistributions(rows, [rankingBy.key], columns).get(rankingBy.key) ?? [])
        : [],
    [rows, rankingBy, columns],
  );
  return { rankingBy, distribution };
}

/** A row's league rank and percentile on the ranked column, if it has one. */
function standing(row: Row, rankingBy: Column | null, distribution: number[]) {
  const value =
    rankingBy && meetsQualifier(row, rankingBy) ? numericValue(row[rankingBy.key]) : null;
  if (value == null) return { rank: null, pct: null };
  return {
    rank: rankOf(value, distribution, rankingBy!.key),
    pct: percentileOf(value, distribution, rankingBy!.key),
  };
}

function Th({
  label,
  title,
  sortKey,
  sort,
  onToggle,
  className = "",
}: {
  label: string;
  title?: string;
  sortKey: string;
  sort: Sort;
  onToggle: (key: string) => void;
  className?: string;
}) {
  const active = sort.key === sortKey;
  return (
    <th
      className={`${className}${active ? " sb-active" : ""}`}
      title={title ?? label}
      aria-sort={active ? (sort.dir === "asc" ? "ascending" : "descending") : undefined}
      onClick={() => onToggle(sortKey)}
    >
      <span>
        {label}
        {active && (sort.dir === "asc" ? " ↑" : " ↓")}
      </span>
    </th>
  );
}

function Toolbar({ children }: { children: ReactNode }) {
  return (
    <div style={{ display: "flex", gap: 10, flexWrap: "wrap", marginBottom: 12 }}>{children}</div>
  );
}

function Search({
  value,
  onChange,
  placeholder,
}: {
  value: string;
  onChange: (v: string) => void;
  placeholder: string;
}) {
  return (
    <input
      className="sb-control"
      style={{ flex: "1 1 220px", maxWidth: 320 }}
      value={value}
      onChange={(e) => onChange(e.target.value)}
      placeholder={placeholder}
      aria-label={placeholder}
    />
  );
}

function Footer({ children }: { children: ReactNode }) {
  return (
    <div
      style={{
        display: "flex",
        justifyContent: "space-between",
        gap: 16,
        flexWrap: "wrap",
        padding: "10px 16px",
        borderTop: `1px solid ${C.edge}`,
        fontSize: 11.5,
        lineHeight: 1.5,
        color: C.muted,
      }}
    >
      {children}
    </div>
  );
}

function rankingNote(rankingBy: Column | null, columns: Column[], ranked: number): string {
  if (!rankingBy) return "Click a column to rank by it.";
  const volume = rankingBy.qualify_key
    ? (columns.find((c) => c.key === rankingBy.qualify_key)?.label ?? "attempts").toLowerCase()
    : null;
  return (
    `Ranked by ${rankingBy.label.toLowerCase()} among ${ranked}` +
    (volume ? ` with at least ${rankingBy.qualify_min} ${volume}` : "") +
    "."
  );
}

export function PlayerLeaderboard({
  columns,
  rows,
  teamNames,
  archetypeCatalogue,
  archetypeByPlayer,
  onOpen,
}: {
  columns: Column[];
  rows: Row[];
  teamNames: Map<string, string>;
  archetypeCatalogue: ArchetypeCatalogueEntry[];
  archetypeByPlayer: Map<string, PlayerArchetype>;
  onOpen: (id: string) => void;
}) {
  // Too many columns for one readable table, so the profile page's sections
  // double as the column chooser, with the summary line in front of them.
  const groups = useMemo(() => {
    const seen = new Map<string, string>();
    for (const c of columns) {
      if (c.group && !seen.has(c.group)) seen.set(c.group, c.group_label ?? c.group);
    }
    return [[SUMMARY, "Summary"], ...seen];
  }, [columns]);
  const columnsIn = (group: string) =>
    group === SUMMARY
      ? SUMMARY_COLUMNS.flatMap(([key]) => columns.find((c) => c.key === key) ?? [])
      : columns.filter((c) => c.group === group);

  const [group, setGroup] = useState(SUMMARY);
  const shown = columnsIn(group);
  const { sort, setSort, toggle } = useSort(openingSort("pts"));
  const { rankingBy, distribution } = useRanking(columns, rows, sort.key);

  // Ranks from a column that is no longer on screen would be unexplained.
  const chooseGroup = (next: string) => {
    setGroup(next);
    if (sort.key !== "name" && !columnsIn(next).some((c) => c.key === sort.key)) {
      setSort(openingSort(next === SUMMARY ? "pts" : "name"));
    }
  };

  const [query, setQuery] = useState("");
  const [filtersOpen, setFiltersOpen] = useState(false);
  const [team, setTeam] = useState("");
  const [archetype, setArchetype] = useState("");
  // A volume floor independent of the ranked column. Empty means no floor,
  // not zero, so an unset filter never silently excludes anyone.
  const [minGames, setMinGames] = useState("");
  const [minMpg, setMinMpg] = useState("");
  const activeFilters = [team, archetype, minGames.trim(), minMpg.trim()].filter(Boolean).length;
  const clearFilters = () => {
    setTeam("");
    setArchetype("");
    setMinGames("");
    setMinMpg("");
  };

  const filtered = useMemo(() => {
    const q = foldAccents(query.trim().toLowerCase());
    let base = q ? rows.filter((r) => matchesQuery(String(r.name ?? ""), q)) : rows;
    if (team) base = base.filter((r) => String(r.team_id) === team);
    if (archetype) {
      // Any of his labels, not just the headline one: Wembanyama is a
      // Defensive Anchor first, and still belongs in the Paint Anchor list.
      base = base.filter((r) =>
        hasArchetype(archetypeByPlayer.get(String(r.player_id)), archetype),
      );
    }
    for (const [key, raw] of [
      ["games_played", minGames],
      ["min_per_game", minMpg],
    ]) {
      const floor = raw.trim() === "" ? null : Number(raw);
      if (floor == null || Number.isNaN(floor)) continue;
      base = base.filter((r) => {
        const v = numericValue(r[key]);
        return v != null && v >= floor;
      });
    }
    const sorted = sortRows(base, sort.key, sort.dir);
    if (!rankingBy?.qualify_key) return sorted;
    // Unqualified players keep their row but sink below everyone who cleared
    // the threshold — otherwise a 1-for-2 sample still owns the top of the
    // table, just without a rank badge next to it.
    const ok = sorted.filter((r) => meetsQualifier(r, rankingBy));
    return [...ok, ...sorted.filter((r) => !meetsQualifier(r, rankingBy))];
  }, [rows, query, team, archetype, archetypeByPlayer, minGames, minMpg, sort, rankingBy]);

  const teamOptions = useMemo(
    () => [...teamNames].sort((a, b) => a[1].localeCompare(b[1])),
    [teamNames],
  );
  const categories = useMemo(() => {
    const out = new Map<string, ArchetypeCatalogueEntry[]>();
    for (const e of archetypeCatalogue) out.set(e.category, [...(out.get(e.category) ?? []), e]);
    return [...out];
  }, [archetypeCatalogue]);

  return (
    <>
      <Toolbar>
        <Search value={query} onChange={setQuery} placeholder="Search players" />
        <select
          className="sb-control"
          value={group}
          onChange={(e) => chooseGroup(e.target.value)}
          aria-label="Stats shown"
        >
          {groups.map(([value, label]) => (
            <option key={value} value={value}>
              {label}
            </option>
          ))}
        </select>
        <button
          className="sb-control"
          aria-expanded={filtersOpen}
          onClick={() => setFiltersOpen((v) => !v)}
          style={activeFilters ? { color: C.gold, borderColor: C.edgeStrong } : undefined}
        >
          Filters{activeFilters ? ` (${activeFilters})` : ""} {filtersOpen ? "▴" : "▾"}
        </button>
      </Toolbar>

      {filtersOpen && (
        <Toolbar>
          <select
            className="sb-control"
            value={team}
            onChange={(e) => setTeam(e.target.value)}
            aria-label="Team"
          >
            <option value="">All teams</option>
            {teamOptions.map(([id, abbrev]) => (
              <option key={id} value={id}>
                {abbrev}
              </option>
            ))}
          </select>
          <select
            className="sb-control"
            value={archetype}
            onChange={(e) => setArchetype(e.target.value)}
            aria-label="Archetype"
          >
            <option value="">All archetypes</option>
            {categories.map(([category, entries]) => (
              <optgroup key={category} label={category}>
                {entries.map((e) => (
                  <option key={e.key} value={e.key}>
                    {e.label}
                  </option>
                ))}
              </optgroup>
            ))}
          </select>
          <input
            className="sb-control"
            type="number"
            min={0}
            inputMode="numeric"
            style={{ width: 130 }}
            value={minGames}
            onChange={(e) => setMinGames(e.target.value)}
            placeholder="Min games"
            aria-label="Minimum games"
          />
          <input
            className="sb-control"
            type="number"
            min={0}
            inputMode="numeric"
            style={{ width: 130 }}
            value={minMpg}
            onChange={(e) => setMinMpg(e.target.value)}
            placeholder="Min minutes"
            aria-label="Minimum minutes per game"
          />
          {activeFilters > 0 && (
            <button className="sb-control" onClick={clearFilters}>
              Clear
            </button>
          )}
        </Toolbar>
      )}

      <Card style={{ overflow: "hidden" }}>
        <div className="sb-scroll">
          <table className="sb">
            <thead>
              <tr>
                <th className="sb-rank" style={{ cursor: "default" }}>
                  #
                </th>
                <Th
                  className="sb-name"
                  label="Player"
                  sortKey="name"
                  sort={sort}
                  onToggle={toggle}
                />
                {shown.map((c) => (
                  <Th
                    key={c.key}
                    label={(group === SUMMARY && SHORT_LABELS.get(c.key)) || c.label}
                    title={c.label}
                    sortKey={c.key}
                    sort={sort}
                    onToggle={toggle}
                  />
                ))}
              </tr>
            </thead>
            <tbody>
              {filtered.map((r, i) => {
                const id = String(r.player_id);
                const { rank, pct } = standing(r, rankingBy, distribution);
                const abbrev = r.team_id != null ? teamNames.get(String(r.team_id)) : null;
                return (
                  <tr key={id} onClick={() => onOpen(id)}>
                    <td className="sb-rank">{rankingBy ? (rank?.rank ?? "—") : i + 1}</td>
                    <td className="sb-name">
                      <span style={{ display: "flex", alignItems: "center", gap: 10 }}>
                        <span className="sb-avatar">
                          <PlayerAvatar playerId={id} teamAbbrev={abbrev} size={30} />
                        </span>
                        <span>
                          <span style={{ display: "block", fontWeight: 500 }}>
                            {String(r.name ?? "—")}
                          </span>
                          <Subline team={abbrev} archetype={archetypeByPlayer.get(id)} />
                        </span>
                      </span>
                    </td>
                    {shown.map((c) => (
                      // Only the ranked column is tinted: colouring every cell
                      // would stop the tint meaning anything.
                      <td
                        key={c.key}
                        style={
                          rankingBy?.key === c.key
                            ? { color: tierColor(pct), fontWeight: 600 }
                            : undefined
                        }
                      >
                        {group === SUMMARY && c.fmt === "num"
                          ? (numericValue(r[c.key])?.toFixed(1) ?? "—")
                          : formatStat(r[c.key], c.fmt)}
                      </td>
                    ))}
                  </tr>
                );
              })}
            </tbody>
          </table>
          {filtered.length === 0 && <EmptyState>NO PLAYERS MATCH</EmptyState>}
        </div>
        <Footer>
          <span>{rankingNote(rankingBy, columns, distribution.length)}</span>
          <span>
            {filtered.length === rows.length
              ? `${rows.length} players`
              : `${filtered.length} of ${rows.length} players`}
          </span>
        </Footer>
      </Card>
    </>
  );
}

/** Team and headline archetype under the name; all his labels on hover. */
function Subline({ team, archetype }: { team?: string | null; archetype?: PlayerArchetype }) {
  const label = archetype?.archetype_label;
  const more = archetype?.archetype_secondary.length ?? 0;
  const all = label
    ? [label, ...archetype.archetype_secondary.map((s) => s.label)].join(" · ")
    : undefined;
  return (
    <span title={all} style={{ display: "block", fontSize: 11, color: C.muted, marginTop: 1 }}>
      {team ?? "No team"}
      {label && (
        <span className="sb-arch">
          {" · "}
          {label}
          {more > 0 && ` +${more}`}
        </span>
      )}
    </span>
  );
}

export function TeamLeaderboard({
  columns,
  rows,
  onOpen,
}: {
  columns: Column[];
  rows: Row[];
  onOpen: (id: string) => void;
}) {
  const [query, setQuery] = useState("");
  const { sort, toggle } = useSort(openingSort("team_name"));
  const { rankingBy, distribution } = useRanking(columns, rows, sort.key);

  const filtered = useMemo(() => {
    const q = foldAccents(query.trim().toLowerCase());
    const base = q
      ? rows.filter((r) => matchesQuery(`${r.team_name ?? ""} ${r.team_abbrev ?? ""}`, q))
      : rows;
    return sortRows(base, sort.key, sort.dir);
  }, [rows, query, sort]);

  return (
    <>
      <Toolbar>
        <Search value={query} onChange={setQuery} placeholder="Search teams" />
      </Toolbar>

      <Card style={{ overflow: "hidden" }}>
        <div className="sb-scroll">
          <table className="sb">
            <thead>
              <tr>
                <th className="sb-rank" style={{ cursor: "default" }}>
                  #
                </th>
                <Th
                  className="sb-name"
                  label="Team"
                  sortKey="team_name"
                  sort={sort}
                  onToggle={toggle}
                />
                {columns.map((c) => (
                  <Th key={c.key} label={c.label} sortKey={c.key} sort={sort} onToggle={toggle} />
                ))}
              </tr>
            </thead>
            <tbody>
              {filtered.map((r, i) => {
                const { rank, pct } = standing(r, rankingBy, distribution);
                return (
                  <tr key={String(r.team_id)} onClick={() => onOpen(String(r.team_id))}>
                    <td className="sb-rank">{rankingBy ? (rank?.rank ?? "—") : i + 1}</td>
                    <td className="sb-name">
                      <span style={{ display: "flex", alignItems: "center", gap: 10 }}>
                        <span
                          style={{
                            width: 3,
                            height: 18,
                            borderRadius: 1,
                            flexShrink: 0,
                            background: teamColor(
                              r.team_abbrev == null ? null : String(r.team_abbrev),
                            ),
                          }}
                        />
                        <span style={{ fontWeight: 500 }}>
                          {String(r.team_name ?? r.team_abbrev ?? "—")}
                        </span>
                      </span>
                    </td>
                    {columns.map((c) => (
                      <td
                        key={c.key}
                        style={
                          rankingBy?.key === c.key
                            ? { color: tierColor(pct), fontWeight: 600 }
                            : c.derived
                              ? { color: C.muted }
                              : undefined
                        }
                      >
                        {formatStat(r[c.key], c.fmt)}
                      </td>
                    ))}
                  </tr>
                );
              })}
            </tbody>
          </table>
          {filtered.length === 0 && <EmptyState>NO TEAMS MATCH</EmptyState>}
        </div>
        <Footer>
          <span>
            {rankingNote(rankingBy, columns, distribution.length)} "Avg" columns are roster averages
            of player stats; defensive rating is the only team-level measurement.
          </span>
        </Footer>
      </Card>
    </>
  );
}
