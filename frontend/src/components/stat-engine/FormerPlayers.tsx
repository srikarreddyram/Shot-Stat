import { useMemo, useState } from "react";
import { foldAccents, formatStat, matchesQuery } from "../../lib/stat-engine";
import { useShotMap } from "../../lib/shot-maps";
import {
  C,
  Card,
  Chips,
  EmptyState,
  ErrorState,
  F,
  NUM,
  PlayerAvatar,
  SearchInput,
  TableSkeleton,
  TeamChip,
} from "./ui";

// Legends and former players (src/inference/former_players.py): everyone with
// data who isn't on the current season, retired or unsigned, with a career
// line from the box scores. A list of its own, so the current leaderboards,
// their ranks and the team pages are untouched. Opening one shows his
// ordinary profile at his last season, ranked against that season's league.

export type FormerPlayer = {
  player_id: string;
  name: string;
  position: string | null;
  first_season: string;
  last_season: string;
  seasons: number;
  /** First and last NBA season (start years), from the NBA's player index. */
  career_from: number | null;
  career_to: number | null;
  /** His career began before the data does (2010-11): only its later
   *  seasons are here. */
  before_data: boolean;
  /** The season his profile opens at. */
  open_season: string;
  last_team_id: string | null;
  last_team: string | null;
  gp: number;
  pts_total: number;
  min: number | null;
  pts: number;
  reb: number;
  ast: number;
  ts_pct: number | null;
  /** "signed": on a new-season roster after missing the current season. */
  status: "former" | "signed";
  signed_team_id: string | null;
};

type SortKey =
  "pts_total" | "name" | "last_season" | "gp" | "min" | "pts" | "reb" | "ast" | "ts_pct";

const COLUMNS: { key: SortKey; label: string; cell: (p: FormerPlayer) => string }[] = [
  { key: "gp", label: "GP", cell: (p) => String(p.gp) },
  { key: "min", label: "MIN", cell: (p) => (p.min == null ? "—" : p.min.toFixed(1)) },
  { key: "pts", label: "PTS", cell: (p) => p.pts.toFixed(1) },
  { key: "reb", label: "REB", cell: (p) => p.reb.toFixed(1) },
  { key: "ast", label: "AST", cell: (p) => p.ast.toFixed(1) },
  { key: "ts_pct", label: "TS%", cell: (p) => formatStat(p.ts_pct, "pct") },
];

const TH: React.CSSProperties = { cursor: "pointer" };

export function FormerPlayers({
  teamNames,
  onOpen,
}: {
  /** team id -> abbreviation, for where a signed player is going. */
  teamNames: Map<string, string>;
  onOpen: (playerId: string, season: string) => void;
}) {
  const { data, error } = useShotMap<{ season: string; players: FormerPlayer[] }>(
    "/stats/former-players",
  );
  const [status, setStatus] = useState<FormerPlayer["status"]>("former");
  const [query, setQuery] = useState("");
  // Career points in the data first: the legends lead.
  const [sort, setSort] = useState<{ key: SortKey; dir: "asc" | "desc" }>({
    key: "pts_total",
    dir: "desc",
  });
  const toggle = (key: SortKey) =>
    setSort((s) =>
      s.key === key
        ? { key, dir: s.dir === "desc" ? "asc" : "desc" }
        : { key, dir: key === "name" ? "asc" : "desc" },
    );

  const counts = useMemo(() => {
    const out = { former: 0, signed: 0 };
    for (const p of data?.players ?? []) out[p.status] += 1;
    return out;
  }, [data]);

  const rows = useMemo(() => {
    const q = foldAccents(query.trim().toLowerCase());
    const base = (data?.players ?? []).filter(
      (p) => p.status === status && (!q || matchesQuery(p.name, q)),
    );
    const value = (p: FormerPlayer) => p[sort.key];
    return [...base].sort((a, b) => {
      const x = value(a);
      const y = value(b);
      if (x == null) return 1;
      if (y == null) return -1;
      const c = typeof x === "string" ? x.localeCompare(String(y)) : (x as number) - (y as number);
      return sort.dir === "asc" ? c : -c;
    });
  }, [data, status, query, sort]);

  if (error) return <ErrorState message={error} />;
  if (!data) return <TableSkeleton />;

  const arrow = (key: SortKey) => (
    <span style={{ opacity: sort.key === key ? 1 : 0, marginLeft: 4 }}>
      {sort.dir === "asc" ? "▲" : "▼"}
    </span>
  );

  return (
    <>
      <div
        style={{
          display: "flex",
          gap: 14,
          alignItems: "center",
          flexWrap: "wrap",
          marginBottom: 12,
        }}
      >
        <SearchInput value={query} onChange={setQuery} placeholder="Search former players…" />
        <Chips
          value={status}
          onChange={(v) => setStatus(v as FormerPlayer["status"])}
          options={[
            { value: "former", label: `Retired & unsigned (${counts.former})` },
            { value: "signed", label: `Signed, missed ${data.season} (${counts.signed})` },
          ]}
        />
      </div>
      <div
        style={{
          fontSize: 11.5,
          color: C.muted,
          lineHeight: 1.55,
          maxWidth: 820,
          marginBottom: 12,
        }}
      >
        {status === "former"
          ? `Everyone with data who isn't playing in ${data.season}: retired, unsigned or out of the league.`
          : `On a roster for next season but without a game in ${data.season}, injured or away: not former, just not on this season's leaderboard.`}{" "}
        Career numbers are per game from the box scores, which start in 2010-11; an{" "}
        <span style={{ color: C.gold }}>NBA SINCE</span> tag means his career began before that, so
        only its later years are here. Open a player for his profile at his last season, ranked
        against that season's league.
        {sort.key === "pts_total" && " Sorted by career points in the data."}
      </div>

      <Card style={{ overflow: "hidden" }}>
        <div className="se-scroll">
          <table className="se-table">
            <thead>
              <tr>
                <th className="se-stick se-col-rank" style={{ cursor: "default" }}>
                  #
                </th>
                <th
                  className={`se-stick se-col-name se-left${sort.key === "name" ? " se-active" : ""}`}
                  style={TH}
                  onClick={() => toggle("name")}
                >
                  Player{arrow("name")}
                </th>
                <th
                  className={`se-left${sort.key === "last_season" ? " se-active" : ""}`}
                  style={TH}
                  onClick={() => toggle("last_season")}
                >
                  Seasons{arrow("last_season")}
                </th>
                <th className="se-left" style={{ cursor: "default" }}>
                  {status === "signed" ? "Last → now" : "Last team"}
                </th>
                {COLUMNS.map((c) => (
                  <th
                    key={c.key}
                    className={sort.key === c.key ? "se-active" : undefined}
                    style={TH}
                    onClick={() => toggle(c.key)}
                  >
                    {c.label}
                    {arrow(c.key)}
                  </th>
                ))}
              </tr>
            </thead>
            <tbody>
              {rows.map((p, i) => (
                <tr key={p.player_id} onClick={() => onOpen(p.player_id, p.open_season)}>
                  <td className="se-stick se-col-rank" style={{ color: C.muted, fontSize: 11 }}>
                    {i + 1}
                  </td>
                  <td className="se-stick se-col-name se-name se-left">
                    <span style={{ display: "inline-flex", alignItems: "center", gap: 9 }}>
                      <PlayerAvatar playerId={p.player_id} teamAbbrev={p.last_team} size={24} />
                      <button
                        type="button"
                        style={{
                          background: "none",
                          border: "none",
                          padding: 0,
                          color: "inherit",
                          font: "inherit",
                          cursor: "pointer",
                        }}
                      >
                        {p.name}
                      </button>
                      {p.before_data && (
                        <span
                          title={`His NBA career began ${p.career_from != null ? `in ${p.career_from}-${String(p.career_from + 1).slice(-2)}` : "before the data does"}: only 2010-11 on is here.`}
                          style={{
                            ...NUM,
                            fontSize: 8,
                            letterSpacing: "0.14em",
                            color: C.gold,
                            border: `1px solid ${C.edgeStrong}`,
                            borderRadius: 2,
                            padding: "1px 4px",
                          }}
                        >
                          {p.career_from != null ? `NBA SINCE ${p.career_from}` : "BEFORE 2010-11"}
                        </span>
                      )}
                    </span>
                  </td>
                  <td className="se-left" style={{ ...NUM, fontSize: 11, color: C.dim }}>
                    {p.first_season === p.last_season
                      ? p.first_season
                      : `${p.first_season} → ${p.last_season}`}
                    <span style={{ color: C.muted }}> · {p.seasons}</span>
                  </td>
                  <td className="se-left">
                    <span style={{ display: "inline-flex", alignItems: "center", gap: 6 }}>
                      <TeamChip abbrev={p.last_team} />
                      {p.status === "signed" && p.signed_team_id && (
                        <>
                          <span style={{ color: C.muted, fontFamily: F.mono, fontSize: 10 }}>
                            →
                          </span>
                          <TeamChip abbrev={teamNames.get(p.signed_team_id) ?? null} />
                        </>
                      )}
                    </span>
                  </td>
                  {COLUMNS.map((c) => (
                    <td
                      key={c.key}
                      style={sort.key === c.key ? { color: C.text, fontWeight: 600 } : undefined}
                    >
                      {c.cell(p)}
                    </td>
                  ))}
                </tr>
              ))}
            </tbody>
          </table>
          {rows.length === 0 && <EmptyState>NO PLAYERS MATCH THAT SEARCH</EmptyState>}
        </div>
      </Card>
    </>
  );
}
