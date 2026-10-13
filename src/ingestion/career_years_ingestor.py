"""
Career Years Ingestor: every player's first and last NBA season, from the
NBA's player index (CommonAllPlayers). One request covers the whole league,
past and present (5,000+ players), so it is simply rerun in full.

Used by the Stat Engine's legends and former players list
(src/inference/former_players.py) to say whose career began before the
data does (2010-11): Carmelo Anthony's, in 2003, did; Kemba Walker's didn't.

Usage:
    python -m src.ingestion.career_years_ingestor
"""
import sys
from pathlib import Path

import pandas as pd
from nba_api.stats.endpoints import commonallplayers
from sqlalchemy.dialects.sqlite import insert as sqlite_upsert

sys.path.insert(0, str(Path(__file__).resolve().parent.parent.parent))
from src.db.database import get_engine, get_session_factory
from src.db.models import PlayerCareerYears


def _year(v) -> int | None:
    try:
        return int(v)
    except (TypeError, ValueError):
        return None


def career_rows(df: pd.DataFrame) -> list[dict]:
    return [{"player_id": str(r.PERSON_ID), "from_year": _year(r.FROM_YEAR), "to_year": _year(r.TO_YEAR)}
            for r in df.itertuples(index=False)]


def ingest_career_years() -> int:
    engine = get_engine()
    PlayerCareerYears.__table__.create(engine, checkfirst=True)
    df = commonallplayers.CommonAllPlayers(is_only_current_season=0, timeout=60).get_data_frames()[0]
    rows = career_rows(df)
    Session = get_session_factory(engine)
    with Session() as session:
        for i in range(0, len(rows), 500):
            stmt = sqlite_upsert(PlayerCareerYears.__table__).values(rows[i:i + 500])
            stmt = stmt.on_conflict_do_update(index_elements=["player_id"],
                                              set_={"from_year": stmt.excluded.from_year,
                                                    "to_year": stmt.excluded.to_year})
            session.execute(stmt)
        session.commit()
    print(f"✓ Career years for {len(rows):,} players")
    return len(rows)


if __name__ == "__main__":
    ingest_career_years()
