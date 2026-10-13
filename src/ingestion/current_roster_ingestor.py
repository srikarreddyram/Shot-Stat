"""
Current-Season Roster Ingestion.

roster_ingestor.py sources from LeagueDashPlayerStats, which is derived from
played games — it returns nothing for a season before that season's games
have started. This ingestor sources from CommonTeamRoster instead, which
reflects each team's currently-signed roster independent of games played, so
it works for the upcoming season during the offseason (new draftees, trades,
signings already show up).

Populates only identity fields (name, position, team). Stat columns are left
NULL — there is no real data to put there yet. A player who has never
appeared in the `shots` table has no measured shooting profile; predictions
for them fall back to src/training/position_priors.py's labeled prior,
never to a value from this ingestor.

Usage:
    python -m src.ingestion.current_roster_ingestor              # config.CURRENT_SEASONS
    python -m src.ingestion.current_roster_ingestor --seasons 2026-27
"""
import sys
import time
from pathlib import Path

import pandas as pd
from nba_api.stats.endpoints import commonteamroster
from nba_api.stats.static import teams as nba_teams_static
from sqlalchemy import update
from sqlalchemy.dialects.sqlite import insert as sqlite_upsert
from tqdm import tqdm

sys.path.insert(0, str(Path(__file__).resolve().parent.parent.parent))
import config
from src.db.database import get_engine, get_session_factory
from src.db.models import Player


def _normalize_position(pos) -> str | None:
    # A missing position arrives as None or NaN; str() of either is a truthy
    # "None"/"nan", which went into the table as a position (a new signing
    # showed "None" on his team's roster).
    if pos is None or pd.isna(pos) or not str(pos).strip() or str(pos).strip() in ("None", "nan"):
        return None
    pos = str(pos).strip()
    position_map = {
        "Guard": "G", "Point Guard": "PG", "Shooting Guard": "SG",
        "Forward": "F", "Small Forward": "SF", "Power Forward": "PF",
        "Center": "C", "Forward-Center": "F-C", "Center-Forward": "C-F",
        "Guard-Forward": "G-F", "Forward-Guard": "F-G",
    }
    return position_map.get(pos, pos)


def replace_team_roster(session, season: str, team_id: str, players: list[dict]) -> int:
    """Make the stored roster for (season, team) exactly `players`: upsert
    each one, and take the team off anyone stored with it who isn't on the
    roster any more. Upserting alone never removed anyone, so a player
    signed in July and waived in September stayed on the team for good
    (teams had 24 "signed" players). Called only with a roster the API
    actually returned, so a failed call can't empty a team. Returns how
    many players were taken off."""
    for p_data in players:
        stmt = sqlite_upsert(Player.__table__).values(**p_data)
        stmt = stmt.on_conflict_do_update(
            index_elements=["player_id", "season"],
            set_={
                "name": stmt.excluded.name,
                "position": stmt.excluded.position,
                "team_id": stmt.excluded.team_id,
            },
        )
        session.execute(stmt)
    on_roster = [p["player_id"] for p in players]
    released = session.execute(
        update(Player.__table__)
        .where(Player.__table__.c.season == season, Player.__table__.c.team_id == team_id,
               Player.__table__.c.player_id.notin_(on_roster))
        .values(team_id=None)
    )
    return released.rowcount or 0


def ingest_current_rosters(seasons: list[str]):
    engine = get_engine()
    Session = get_session_factory(engine)
    all_teams = nba_teams_static.get_teams()

    print(f"\n{'='*60}")
    print("  CURRENT ROSTER INGESTION")
    print(f"  {len(seasons)} season(s) x {len(all_teams)} teams")
    print(f"{'='*60}")

    total_players = 0
    failed_calls = []

    for season in seasons:
        season_players = 0
        print(f"\n  Season {season}:")

        for team in tqdm(all_teams, desc=f"  {season}"):
            team_id = team["id"]
            team_abbr = team["abbreviation"]

            try:
                roster = commonteamroster.CommonTeamRoster(team_id=team_id, season=season)
                df = roster.get_data_frames()[0]
            except Exception as e:
                failed_calls.append((season, team_abbr, str(e)))
                time.sleep(config.REQUEST_DELAY * 2)
                continue

            if df.empty:
                time.sleep(config.REQUEST_DELAY)
                continue

            players_to_upsert = []
            for _, row in df.iterrows():
                players_to_upsert.append({
                    "player_id": str(row["PLAYER_ID"]),
                    "season": season,
                    "name": row["PLAYER"],
                    "position": _normalize_position(row.get("POSITION")),
                    "team_id": str(team_id),
                })

            with Session() as session:
                released = replace_team_roster(session, season, str(team_id), players_to_upsert)
                session.commit()
            if released:
                print(f"    {team_abbr}: {released} no longer on the roster")

            season_players += len(players_to_upsert)
            time.sleep(config.REQUEST_DELAY)

        total_players += season_players
        print(f"  ✓ {season}: {season_players} players rostered")

    print(f"\n{'='*60}")
    print(f"  ✓ Current roster ingestion complete: {total_players} records")
    if failed_calls:
        print(f"  ⚠ {len(failed_calls)} team calls failed:")
        for season, team, err in failed_calls[:5]:
            print(f"    • {season} {team}: {err}")
    print(f"{'='*60}\n")

    return total_players


if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser(description="Ingest current NBA rosters (pre-season, no games played yet).")
    parser.add_argument("--seasons", nargs="+", default=None, help="Specific seasons. Default: config.CURRENT_SEASONS.")
    args = parser.parse_args()

    seasons = args.seasons if args.seasons else config.CURRENT_SEASONS
    ingest_current_rosters(seasons)
