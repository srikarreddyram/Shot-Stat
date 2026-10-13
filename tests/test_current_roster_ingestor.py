"""
Tests for src/ingestion/current_roster_ingestor.py's roster write: a
team's fetched roster replaces the stored one, so departed players leave.
"""
from sqlalchemy import create_engine
from sqlalchemy.orm import sessionmaker
from sqlalchemy.pool import StaticPool

from src.db.models import Base, Player
from src.ingestion.current_roster_ingestor import _normalize_position, replace_team_roster

SEASON = "2026-27"


def _team_of(session, pid, season=SEASON):
    return session.get(Player, (pid, season)).team_id


def test_a_fetched_roster_replaces_the_stored_one():
    eng = create_engine("sqlite:///:memory:", connect_args={"check_same_thread": False}, poolclass=StaticPool)
    Base.metadata.create_all(eng, tables=[Player.__table__])
    Session = sessionmaker(bind=eng)
    with Session() as s:
        # July: A and B signed with team 1; C with team 2; A also has last season's row.
        s.add_all([Player(player_id="A", season=SEASON, name="A", team_id="1"),
                   Player(player_id="B", season=SEASON, name="B", team_id="1"),
                   Player(player_id="C", season=SEASON, name="C", team_id="2"),
                   Player(player_id="A", season="2025-26", name="A", team_id="1")])
        s.commit()
        # September: team 1 is A and newly signed D; B was waived.
        released = replace_team_roster(s, SEASON, "1", [
            {"player_id": "A", "season": SEASON, "name": "A", "position": "G", "team_id": "1"},
            {"player_id": "D", "season": SEASON, "name": "D", "position": "F", "team_id": "1"},
        ])
        s.commit()
        assert released == 1
        assert (_team_of(s, "A"), _team_of(s, "D"), _team_of(s, "B")) == ("1", "1", None)
        assert _team_of(s, "C") == "2"                 # another team's roster is untouched
        assert _team_of(s, "A", "2025-26") == "1"      # and so is last season


def test_a_missing_position_is_stored_as_none_not_the_text_none():
    for missing in (None, float("nan"), "", "  ", "None", "nan"):
        assert _normalize_position(missing) is None
    assert _normalize_position("Forward-Guard") == "F-G"
