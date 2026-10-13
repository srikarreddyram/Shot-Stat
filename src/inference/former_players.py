"""
Legends and former players: everyone with data who isn't on the Stat
Engine's current season — retired, unsigned or out of the league (Carmelo
Anthony, Derrick Rose, Dirk Nowitzki) — each with a career line from the
box scores and the season to open their profile at.

Kept apart from the current season on purpose: nothing here touches the
leaderboards, their ranks or the team pages. A former player's profile is
the ordinary profile at his last season, ranked against that season's league.

Box scores, like the shots, start in 2010-11, so a career that began before
then is only its later years here; `career_from` (the NBA's player index,
player_career_years) says whose did.
"""
from __future__ import annotations

import weakref

import pandas as pd
from sqlalchemy import text

from src.inference.seasons import stat_engine_season
from src.inference.stat_engine.players import signed_rosters

# Rebuilt only with the API, like every Stat Engine cache.
_CACHE: "weakref.WeakKeyDictionary[object, list[dict]]" = weakref.WeakKeyDictionary()


def former_players(engine) -> list[dict]:
    """Every player with a regular-season game in the data and no row in the
    current season, most career points first. `status` is "former" (retired
    or unsigned), or "signed" for one on a new-season roster who missed the
    current season."""
    if engine in _CACHE:
        return _CACHE[engine]
    current = stat_engine_season(engine)
    rows = pd.read_sql(text("""
        WITH career AS (
            SELECT player_id, MIN(season) AS first_season, MAX(season) AS last_season,
                   COUNT(DISTINCT season) AS seasons, COUNT(*) AS gp, SUM(minutes) AS minutes,
                   SUM(pts) AS pts, SUM(reb) AS reb, SUM(ast) AS ast, SUM(fga) AS fga, SUM(fta) AS fta
            FROM player_game_logs
            WHERE season_type = 'Regular Season' AND season < :current
            GROUP BY player_id
        ),
        -- SQLite's bare columns beside MAX(): the row of his last game.
        last_game AS (
            SELECT player_id, player_name, team_id, team_abbrev, MAX(game_date) AS last_game
            FROM player_game_logs WHERE season_type = 'Regular Season' GROUP BY player_id
        ),
        -- The newest season his profile can open at.
        profile_season AS (
            SELECT player_id, MAX(season) AS open_season, position FROM players
            WHERE season < :current GROUP BY player_id
        )
        SELECT c.*, l.player_name AS name, l.team_id, l.team_abbrev, l.last_game, p.open_season, p.position,
               y.from_year AS career_from, y.to_year AS career_to
        FROM career c
        JOIN last_game l USING (player_id)
        JOIN profile_season p USING (player_id)
        LEFT JOIN player_career_years y USING (player_id)
        WHERE c.player_id NOT IN (SELECT player_id FROM players WHERE season = :current)
    """), engine, params={"current": current})
    with engine.connect() as conn:
        earliest = conn.execute(text("SELECT MIN(season) FROM player_game_logs")).scalar()
    signed = signed_rosters(engine, current)
    signed_team = signed.set_index("player_id")["team_id"] if signed is not None else pd.Series(dtype=object)

    out = []
    for r in rows.sort_values("pts", ascending=False).itertuples(index=False):
        shots = 2 * (r.fga + 0.44 * r.fta)
        out.append({
            "player_id": str(r.player_id), "name": r.name,
            "position": r.position if pd.notna(r.position) else None,
            "first_season": r.first_season, "last_season": r.last_season, "seasons": int(r.seasons),
            # When his NBA career began (the start year of his first
            # season), and whether that's before the data does: Kobe
            # Bryant's six seasons here are his last six. Without the
            # player index, a first season equal to the data's first is
            # the only hint.
            "career_from": int(r.career_from) if pd.notna(r.career_from) else None,
            "career_to": int(r.career_to) if pd.notna(r.career_to) else None,
            "before_data": (bool(r.career_from < int(earliest[:4])) if pd.notna(r.career_from)
                            else r.first_season == earliest),
            "open_season": r.open_season,
            "last_team_id": str(r.team_id) if r.team_id is not None else None, "last_team": r.team_abbrev,
            "gp": int(r.gp), "pts_total": int(r.pts),
            "min": round(float(r.minutes) / r.gp, 1) if pd.notna(r.minutes) else None,
            "pts": round(r.pts / r.gp, 1), "reb": round(r.reb / r.gp, 1), "ast": round(r.ast / r.gp, 1),
            "ts_pct": round(r.pts / shots, 4) if shots else None,
            # On a roster for the new season after a season without a game:
            # not former at all (Damian Lillard, Tyrese Haliburton: injured
            # all of 2025-26). Shown apart, and reachable nowhere else.
            "signed_team_id": signed_team.get(str(r.player_id)),
            "status": "signed" if str(r.player_id) in signed_team.index else "former",
        })
    _CACHE[engine] = out
    return out
