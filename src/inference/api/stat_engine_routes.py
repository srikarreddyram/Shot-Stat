"""The Stat Engine: player/team stat browser.

Distinct from model_features.py's /stats/features: that endpoint answers
"what does the MODEL use and how much" (model transparency). This answers
"what does this PLAYER or TEAM actually do", independent of any model — a
SofaScore-style browse-everything page. See src/inference/stat_engine.py
and src/inference/career_stats.py for the actual table-building logic;
this module is only the thin HTTP layer over them.
"""
from typing import Optional

import numpy as np
from fastapi import APIRouter, HTTPException, Query

from src.inference import api as _state

router = APIRouter()


def _records(df) -> list[dict]:
    """DataFrame -> JSON-safe list of dicts. NaN is pandas' native missing-
    value marker but is not valid JSON — a bare NaN reaches a browser's
    JSON.parse as a syntax error, not a null, so every leaderboard response
    has to scrub it here rather than trust a client to tolerate it."""
    return df.replace({np.nan: None}).to_dict(orient="records")


@router.get("/stats/players")
def stat_engine_players(season: Optional[str] = None):
    """Every rostered player, every stat this project tracks, one wide row
    each — sortable/filterable client-side. See stat_engine.STAT_GROUPS for
    what each column means and which section it belongs to."""
    if _state.db_engine is None:
        raise HTTPException(status_code=503, detail="Database not loaded.")
    from src.inference.seasons import games_per_team, season_status
    from src.inference.stat_engine import build_player_stat_table, player_column_metadata

    table = build_player_stat_table(_state.db_engine, season)
    shown = table.iloc[0]["season"] if not table.empty else season
    team_games = games_per_team(_state.db_engine, shown) if not table.empty else 0
    return {
        "season": shown,
        # Where the newest season stands, so the page can say why it opened
        # on last season and offer the new one (see seasons.py).
        "season_status": season_status(_state.db_engine),
        "columns": player_column_metadata(table.columns, team_games),
        "players": _records(table),
    }


@router.get("/stats/former-players")
def stat_engine_former_players():
    """Legends and former players: everyone with data who isn't on the
    current season, with a career line and the season to open them at. A
    separate list, so the current leaderboards are untouched."""
    if _state.db_engine is None:
        raise HTTPException(status_code=503, detail="Database not loaded.")
    from src.inference.former_players import former_players
    from src.inference.seasons import stat_engine_season

    return {"season": stat_engine_season(_state.db_engine), "players": former_players(_state.db_engine)}


@router.get("/stats/player/{player_id}")
def stat_engine_player(player_id: str, season: Optional[str] = None):
    """One player's full stat profile, organized into basic-to-advanced
    sections (stat_engine.GROUP_ORDER)."""
    if _state.db_engine is None:
        raise HTTPException(status_code=503, detail="Database not loaded.")
    from src.inference.stat_engine import player_full_profile

    profile = player_full_profile(_state.db_engine, player_id, season)
    if profile is None:
        raise HTTPException(status_code=404, detail=f"No stats for player {player_id}.")
    return profile


@router.get("/stats/teams")
def stat_engine_teams(season: Optional[str] = None):
    """Every team's real stat (def_rating) plus roster-derived aggregates —
    see stat_engine.build_team_stat_table's docstring for why these are
    labeled roster_avg_* rather than presented as separately-measured team
    numbers we don't actually have."""
    if _state.db_engine is None:
        raise HTTPException(status_code=503, detail="Database not loaded.")
    from src.inference.stat_engine import build_team_stat_table, team_column_metadata

    table = build_team_stat_table(_state.db_engine, season)
    return {
        "season": table.iloc[0]["season"] if not table.empty else season,
        "columns": team_column_metadata(table.columns),
        "teams": _records(table),
    }


@router.get("/stats/team/{team_id}")
def stat_engine_team(team_id: str, season: Optional[str] = None):
    """One team's real stat plus its full roster, each player carrying
    their own off_rating/def_rating_ours for a quick scan."""
    if _state.db_engine is None:
        raise HTTPException(status_code=503, detail="Database not loaded.")
    from src.inference.stat_engine import team_full_profile

    profile = team_full_profile(_state.db_engine, team_id, season)
    if profile is None:
        raise HTTPException(status_code=404, detail=f"No stats for team {team_id}.")
    return profile


@router.get("/stats/player/{player_id}/career")
def stat_engine_player_career(player_id: str, season: Optional[str] = None):
    """One player's stats over time: current season, the season before it,
    a career average and a career total, for every stat we track them for.

    "Career" means career within this project's data, and the window differs
    per stat — the response carries first_season/last_season/seasons so a
    client can say how much history is actually behind each number.
    """
    if _state.db_engine is None:
        raise HTTPException(status_code=503, detail="Database not loaded.")
    from src.inference.career_stats import career_panel
    from src.inference.player_ratings import resolve_rating_season
    from src.inference.seasons import stat_engine_season

    resolved = (resolve_rating_season(_state.db_engine, season) if season
                else stat_engine_season(_state.db_engine))
    return career_panel(_state.db_engine, player_id, resolved)


@router.get("/stats/player/{player_id}/seasons")
def stat_engine_player_seasons(player_id: str, stat_set: str = Query("box", alias="set")):
    """Season-by-season averages of the major box-score stats, regular
    season and playoffs, plus a career line — or, with set=advanced, the
    NBA's own advanced stats season by season. See season_averages.py."""
    if _state.db_engine is None:
        raise HTTPException(status_code=503, detail="Database not loaded.")
    from src.inference.season_averages import player_advanced_seasons, player_seasons

    if stat_set not in ("box", "advanced"):
        raise HTTPException(status_code=422, detail="set must be box or advanced.")
    fn = player_advanced_seasons if stat_set == "advanced" else player_seasons
    out = fn(_state.db_engine, player_id)
    if out is None:
        raise HTTPException(status_code=404, detail=f"No box scores for player {player_id}.")
    return out


@router.get("/stats/team/{team_id}/seasons")
def stat_engine_team_seasons(team_id: str, stat_set: str = Query("box", alias="set")):
    """A team's season-by-season averages, its opponents' line, and its
    league rank in each stat that season — or, with set=advanced, its
    official advanced stats and their league ranks."""
    if _state.db_engine is None:
        raise HTTPException(status_code=503, detail="Database not loaded.")
    from src.inference.season_averages import team_advanced_seasons, team_seasons

    if stat_set not in ("box", "advanced"):
        raise HTTPException(status_code=422, detail="set must be box or advanced.")
    fn = team_advanced_seasons if stat_set == "advanced" else team_seasons
    out = fn(_state.db_engine, team_id)
    if out is None:
        raise HTTPException(status_code=404, detail=f"No box scores for team {team_id}.")
    return out


def _shot_map_args(season_type: str, span: int = 1, start: Optional[str] = None,
                   season: Optional[str] = None):
    """`start` makes a map cover start..season (any range); without it,
    span counts back from season (1 or 3)."""
    import re

    from src.inference.shot_maps import SEASON_TYPES

    if season_type not in SEASON_TYPES:
        raise HTTPException(status_code=422, detail=f"season_type must be one of {sorted(SEASON_TYPES)}.")
    if span not in (1, 3):
        raise HTTPException(status_code=422, detail="span must be 1 or 3 seasons.")
    if start is not None:
        if not re.fullmatch(r"\d{4}-\d{2}", start):
            raise HTTPException(status_code=422, detail="start must be a season like 2019-20.")
        if season is not None and start > season:
            raise HTTPException(status_code=422, detail=f"start ({start}) is after season ({season}).")


def _side_arg(side: str):
    if side not in ("offense", "defense"):
        raise HTTPException(status_code=422, detail="side must be offense or defense.")


def _latest_shot_season(player_id: str) -> Optional[str]:
    from sqlalchemy import text

    with _state.db_engine.connect() as conn:
        return conn.execute(text("SELECT MAX(season) FROM shots WHERE player_id = :pid"),
                            {"pid": player_id}).scalar()


@router.get("/stats/player/{player_id}/shot-seasons")
def stat_engine_player_shot_seasons(player_id: str):
    """The seasons a player's shot maps can cover, oldest first: those he
    shot in (offense), and those with shots taken on him (defense, from
    2017-18, when the matchup data starts)."""
    if _state.db_engine is None:
        raise HTTPException(status_code=503, detail="Database not loaded.")
    from src.inference.shot_maps import player_shot_seasons

    return player_shot_seasons(_state.db_engine, player_id)


@router.get("/stats/team/{team_id}/shot-seasons")
def stat_engine_team_shot_seasons(team_id: str):
    """The seasons a team's shot maps can cover: every season with shots."""
    if _state.db_engine is None:
        raise HTTPException(status_code=503, detail="Database not loaded.")
    from src.inference.shot_maps import league_seasons

    seasons = league_seasons(_state.db_engine)
    return {"offense": seasons, "defense": seasons}


@router.get("/stats/player/{player_id}/shot-map")
def stat_engine_player_shot_map(player_id: str, season: Optional[str] = None,
                                season_type: str = "regular", span: int = 1, side: str = "offense",
                                start: Optional[str] = None):
    """Where a player shoots from (a smooth density on a 1-ft grid) and how
    well vs the league by zone, for one season or the three ending in it —
    or, side=defense, the same for the shots taken by the players he guarded.
    See shot_maps.py for why efficiency is by zone, and the shrinkage."""
    if _state.db_engine is None:
        raise HTTPException(status_code=503, detail="Database not loaded.")
    from src.inference.shot_maps import player_shot_map

    season = season or _latest_shot_season(player_id)
    _shot_map_args(season_type, span, start, season)
    _side_arg(side)
    out = player_shot_map(_state.db_engine, player_id, season, season_type, span, side, start) if season else None
    if out is None:
        raise HTTPException(status_code=404, detail=f"No shots for player {player_id} in {season}.")
    return out


@router.get("/stats/player/{player_id}/shots")
def stat_engine_player_shots(player_id: str, season: Optional[str] = None,
                             season_type: str = "regular", span: int = 1, side: str = "offense",
                             start: Optional[str] = None):
    """Every shot in the window (his, or side=defense the ones taken on
    him), in order, for the animated shot replay."""
    if _state.db_engine is None:
        raise HTTPException(status_code=503, detail="Database not loaded.")
    from src.inference.shot_maps import player_shots

    season = season or _latest_shot_season(player_id)
    _shot_map_args(season_type, span, start, season)
    _side_arg(side)
    out = (player_shots(_state.db_engine, player_id, season, season_type, span, side=side, start=start)
           if season else None)
    if out is None:
        raise HTTPException(status_code=404, detail=f"No shots for player {player_id} in {season}.")
    return out


@router.get("/stats/player/{player_id}/shot-maps")
def stat_engine_player_shot_maps(player_id: str, group: str, season: Optional[str] = None,
                                 season_type: str = "regular", span: int = 1, start: Optional[str] = None):
    """The advanced view's extra maps: by shot type, clutch vs the rest, or
    the shots his defensive assignments took (group = shot_types | clutch |
    defense). Each subset is compared with the league's rate for the same
    subset."""
    if _state.db_engine is None:
        raise HTTPException(status_code=503, detail="Database not loaded.")
    from src.inference.shot_maps import MAP_GROUPS, player_shot_maps

    if group not in MAP_GROUPS:
        raise HTTPException(status_code=422, detail=f"group must be one of {list(MAP_GROUPS)}.")
    season = season or _latest_shot_season(player_id)
    _shot_map_args(season_type, span, start, season)
    out = (player_shot_maps(_state.db_engine, player_id, season, group, season_type, span, start)
           if season else None)
    if out is None:
        raise HTTPException(status_code=404, detail=f"No shots for player {player_id} in {season}.")
    return out


def _change_args(season: Optional[str], start: Optional[str], then_start: Optional[str],
                 then_season: Optional[str]):
    """A "then" range has to be a range, and end before "now" begins."""
    if then_season is not None:
        _shot_map_args("regular", 1, then_start, then_season)
        if season is not None and then_season > season:
            raise HTTPException(status_code=422, detail="then_season is after season.")
    elif then_start is not None:
        raise HTTPException(status_code=422, detail="then_start needs then_season.")


@router.get("/stats/player/{player_id}/shot-map/change")
def stat_engine_player_shot_change(player_id: str, season: Optional[str] = None, season_type: str = "regular",
                                   start: Optional[str] = None, then_start: Optional[str] = None,
                                   then_season: Optional[str] = None, side: str = "offense"):
    """How a player's shot diet moved between two ranges of seasons: by
    default the previous season to this one; any then_start..then_season
    against any start..season."""
    if _state.db_engine is None:
        raise HTTPException(status_code=503, detail="Database not loaded.")
    from src.inference.shot_maps import player_shot_change

    season = season or _latest_shot_season(player_id)
    _shot_map_args(season_type, 1, start, season)
    _change_args(season, start, then_start, then_season)
    _side_arg(side)
    out = (player_shot_change(_state.db_engine, player_id, season, season_type, start, then_start,
                              then_season, side) if season else None)
    if out is None:
        raise HTTPException(status_code=404, detail="Need shots in both ranges.")
    return out


@router.get("/stats/team/{team_id}/shot-map/change")
def stat_engine_team_shot_change(team_id: str, season: str, side: str = "offense", season_type: str = "regular",
                                 start: Optional[str] = None, then_start: Optional[str] = None,
                                 then_season: Optional[str] = None):
    """How a team's shots (or its opponents') moved between two ranges."""
    if _state.db_engine is None:
        raise HTTPException(status_code=503, detail="Database not loaded.")
    from src.inference.shot_maps import team_shot_change

    _shot_map_args(season_type, 1, start, season)
    _change_args(season, start, then_start, then_season)
    _side_arg(side)
    out = team_shot_change(_state.db_engine, team_id, season, side, season_type, start, then_start, then_season)
    if out is None:
        raise HTTPException(status_code=404, detail="Need shots in both ranges.")
    return out


@router.get("/stats/team/{team_id}/shots")
def stat_engine_team_shots(team_id: str, season: str, side: str = "offense",
                           season_type: str = "regular", span: int = 1, start: Optional[str] = None):
    """A team's shots (side=offense) or its opponents' (side=defense), in
    order, for the team shot replay."""
    if _state.db_engine is None:
        raise HTTPException(status_code=503, detail="Database not loaded.")
    from src.inference.shot_maps import team_shots

    _shot_map_args(season_type, span, start, season)
    _side_arg(side)
    out = team_shots(_state.db_engine, team_id, season, side, season_type, span, start=start)
    if out is None:
        raise HTTPException(status_code=404, detail=f"No shots for team {team_id} in {season}.")
    return out


@router.get("/stats/team/{team_id}/shot-map")
def stat_engine_team_shot_map(team_id: str, season: str, side: str = "offense",
                              season_type: str = "regular", span: int = 1, start: Optional[str] = None):
    """A team's shots (side=offense) or its opponents' (side=defense): where
    from, and how well vs the league by zone."""
    if _state.db_engine is None:
        raise HTTPException(status_code=503, detail="Database not loaded.")
    from src.inference.shot_maps import team_shot_map

    _shot_map_args(season_type, span, start, season)
    _side_arg(side)
    out = team_shot_map(_state.db_engine, team_id, season, side, season_type, span, start)
    if out is None:
        raise HTTPException(status_code=404, detail=f"No shots for team {team_id} in {season}.")
    return out


# ── Game by game ───────────────────────────────────────────────────────────
def _game_log_args(season_type: str):
    from src.inference.game_logs import SEASON_TYPES

    if season_type not in SEASON_TYPES:
        raise HTTPException(status_code=422, detail=f"season_type must be one of {sorted(SEASON_TYPES)}.")


@router.get("/stats/player/{player_id}/games")
def stat_engine_player_games(player_id: str, season: Optional[str] = None, season_type: str = "regular"):
    """Every game of a player's season (box scores from 2016-17 on), newest
    first, with the season's averages and highs over those games."""
    if _state.db_engine is None:
        raise HTTPException(status_code=503, detail="Database not loaded.")
    from sqlalchemy import text

    from src.inference.game_logs import player_game_log

    _game_log_args(season_type)
    if season is None:
        with _state.db_engine.connect() as conn:
            season = conn.execute(text("SELECT MAX(season) FROM player_game_logs WHERE player_id = :pid"),
                                  {"pid": player_id}).scalar()
    out = player_game_log(_state.db_engine, player_id, season, season_type) if season else None
    if out is None:
        raise HTTPException(status_code=404, detail=f"No box scores for player {player_id} in {season}.")
    return out


@router.get("/stats/player/{player_id}/games/{game_id}")
def stat_engine_player_game(player_id: str, game_id: str):
    """One game: the box score against the season average, and every shot."""
    if _state.db_engine is None:
        raise HTTPException(status_code=503, detail="Database not loaded.")
    from src.inference.game_logs import player_game_detail

    out = player_game_detail(_state.db_engine, player_id, game_id)
    if out is None:
        raise HTTPException(status_code=404, detail=f"Player {player_id} did not play in game {game_id}.")
    return out


@router.get("/stats/team/{team_id}/games")
def stat_engine_team_games(team_id: str, season: str, season_type: str = "regular"):
    """Every game of a team's season, newest first, with its box score."""
    if _state.db_engine is None:
        raise HTTPException(status_code=503, detail="Database not loaded.")
    from src.inference.game_logs import team_game_log

    _game_log_args(season_type)
    out = team_game_log(_state.db_engine, team_id, season, season_type)
    if out is None:
        raise HTTPException(status_code=404, detail=f"No box scores for team {team_id} in {season}.")
    return out


@router.get("/stats/team/{team_id}/games/{game_id}")
def stat_engine_team_game(team_id: str, game_id: str, side: str = "offense"):
    """One game: both box scores, the team's player lines, and every shot
    the team (side=offense) or its opponent (side=defense) took."""
    if _state.db_engine is None:
        raise HTTPException(status_code=503, detail="Database not loaded.")
    from src.inference.game_logs import team_game_detail

    if side not in ("offense", "defense"):
        raise HTTPException(status_code=422, detail="side must be offense or defense.")
    out = team_game_detail(_state.db_engine, team_id, game_id, side)
    if out is None:
        raise HTTPException(status_code=404, detail=f"Team {team_id} did not play in game {game_id}.")
    return out
