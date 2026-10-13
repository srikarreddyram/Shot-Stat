"""
Tests for src/inference/former_players.py: who counts as former, the career
line, and where a profile opens.
"""
from datetime import date

import pytest
from sqlalchemy import create_engine
from sqlalchemy.orm import sessionmaker
from sqlalchemy.pool import StaticPool

from src.db.models import Base, Game, Player, PlayerCareerYears, PlayerGameLog, Shot
from src.inference.former_players import former_players

BOX = dict(oreb=0, dreb=0, stl=0, blk=0, tov=0, pf=0, fgm=5, fg3m=0, fg3a=0, ftm=0, plus_minus=0.0)


@pytest.fixture()
def engine():
    eng = create_engine("sqlite:///:memory:", connect_args={"check_same_thread": False}, poolclass=StaticPool)
    Base.metadata.create_all(eng)
    Session = sessionmaker(bind=eng)
    with Session() as s:
        # MELO: 2010-11 to 2012-13, retired. CURRENT: plays 2012-13 (the
        # current season here). HURT: played 2011-12, missed 2012-13, signed
        # for 2013-14.
        for pid, seasons in (("MELO", ("2010-11", "2011-12")), ("CURRENT", ("2011-12", "2012-13")),
                             ("HURT", ("2011-12",))):
            for i, season in enumerate(seasons):
                s.add(Player(player_id=pid, season=season, name=pid, position="F", team_id="T1"))
                s.add(Shot(shot_id=f"{pid}{season}", game_id=f"G{season}", player_id=pid, season=season,
                           shot_made=1))
                for g in range(2):
                    s.add(PlayerGameLog(player_id=pid, game_id=f"{pid}{season}{g}", season=season,
                                        season_type="Regular Season", game_date=date(2011 + i, 1, 1 + g),
                                        player_name=pid.title(), team_id="T1", team_abbrev="ONE",
                                        opp_abbrev="TWO", home=1, win=1, minutes=30.0, pts=20, reb=6,
                                        ast=3, fga=10, fta=5, **BOX))
        s.add(Player(player_id="HURT", season="2013-14", name="HURT", position="G", team_id="T2"))
        # MELO's career began in 2003, before the data; HURT's in 2011.
        s.add(PlayerCareerYears(player_id="MELO", from_year=2003, to_year=2011))
        s.add(PlayerCareerYears(player_id="HURT", from_year=2011, to_year=2013))
        # 2012-13 under way (10 games a team), so it is the current season.
        for g in range(150):
            s.add(Game(game_id=f"00212{g:05d}", date=date(2012, 11, 1), home_team="ONE", away_team="TWO",
                       playoff_flag=0))
        s.commit()
    return eng


def test_former_players_are_everyone_off_the_current_season(engine):
    ids = {p["player_id"]: p for p in former_players(engine)}
    assert set(ids) == {"MELO", "HURT"}  # CURRENT is on 2012-13
    melo = ids["MELO"]
    assert (melo["first_season"], melo["last_season"], melo["open_season"]) == ("2010-11", "2011-12", "2011-12")
    assert melo["before_data"] and melo["career_from"] == 2003 and melo["status"] == "former"
    assert (melo["gp"], melo["pts"], melo["reb"], melo["ast"], melo["min"]) == (4, 20.0, 6.0, 3.0, 30.0)
    assert melo["ts_pct"] == pytest.approx(20 / (2 * (10 + 0.44 * 5)), abs=1e-4)


def test_a_signed_player_who_missed_the_season_is_not_former(engine):
    hurt = next(p for p in former_players(engine) if p["player_id"] == "HURT")
    assert hurt["status"] == "signed" and hurt["signed_team_id"] == "T2"


def test_a_career_that_began_with_the_data_is_not_tagged(engine):
    """Only a career that began before 2010-11 is marked partial: a 2010 rookie
    (John Wall) used to be tagged just for starting in the data's first season."""
    hurt = next(p for p in former_players(engine) if p["player_id"] == "HURT")
    assert hurt["career_from"] == 2011 and not hurt["before_data"]
