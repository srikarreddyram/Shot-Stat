"""
Shot Quality API — FastAPI serving layer for the recommendation engine.

This package used to be a single 1,261-line api.py. It is now this
__init__.py (app setup, shared state, lifespan, and the one /health
endpoint that reports that state directly) plus one router module per
domain — recommend.py, explanations.py, players.py, teams.py, matchup.py,
shot_archetypes.py, model_features.py, stat_engine_routes.py, media.py,
player_archetypes.py — each a few hundred lines at most, findable by name
instead of by scrolling.

THE SHARED-STATE PATTERN, AND WHY: `recommender`, `db_engine` and
`latest_season` start as None below and are only ever filled in once, at
startup, inside `lifespan()`. Every router module needs to read them at
request time. The tempting way — `from src.inference.api import
recommender` inside a router file — is wrong: that copies the `None` that
was live at IMPORT time into the router module's own namespace, and never
sees the real value `lifespan()` assigns later, because Python name
imports bind a value, not a live reference to the origin module's
attribute slot. Every router module instead does `from src.inference
import api as _state` and reads `_state.recommender` at CALL time —
attribute access on the module object, which always reflects whatever
`lifespan()` most recently assigned. `tests/test_api.py` relies on this
too (it pokes `api_mod.recommender.category_priors` directly after
constructing a TestClient), which is also why this file keeps `app`,
`lifespan` and the three state variables here rather than moving them to
some inner `state.py` the tests would need to learn about instead.

Usage:
    uvicorn src.inference.api:app --reload --port 8000
"""
import json
import math
import sys
import traceback
from contextlib import asynccontextmanager
from pathlib import Path

import requests  # noqa: F401  (re-exported: tests monkeypatch api_mod.requests.get)
from fastapi import FastAPI, Request
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse
from sqlalchemy import text

# Load-bearing for `uvicorn src.inference.api:app` invoked directly (not via
# `python -m uvicorn`, which would add the repo root to sys.path itself) —
# see scripts/dev.sh. One `.parent` deeper than when this was a flat
# api.py, since this file now lives at src/inference/api/__init__.py.
sys.path.insert(0, str(Path(__file__).resolve().parents[3]))
import config
from src.inference.recommender import ShotRecommender
from src.db.database import get_engine

# ── Shared app state ─────────────────────────────────────────────────────────
# See the shared-state pattern note in this file's docstring before reading
# or writing these from a router module.
recommender: ShotRecommender = None
db_engine = None
latest_season: str = None


@asynccontextmanager
async def lifespan(app: FastAPI):
    global recommender, db_engine, latest_season
    db_engine = get_engine()
    # Exactly one model, named in config. No fallback to an older version: a
    # model trained against an earlier feature set can load cleanly and then
    # score wrongly, so a failure here should be visible, not papered over.
    # The API still starts, because the stats endpoints don't need a model.
    try:
        recommender = ShotRecommender()
    except Exception as e:
        print(f"⚠ Could not load model {config.SHOT_QUALITY_MODEL}: {e}")
        print("  API will start but /recommend endpoints won't work until it loads.")

    # The most recent season with ingested player data. Clients (the UI) should
    # use this instead of hardcoding a season string, which silently goes stale
    # every year and hides that season's rookies/trades from search results.
    with db_engine.connect() as conn:
        row = conn.execute(text("SELECT MAX(season) FROM players")).fetchone()
        latest_season = row[0] if row else None
    print(f"  ✓ Latest ingested season: {latest_season}")

    # League shot-map baselines take a second or two each to compute; doing
    # it now, off the request path, keeps the first profile anyone opens fast.
    import threading

    from src.inference.shot_maps import warm_league_cache

    def warm_caches():
        warm_league_cache(db_engine)
        try:  # the Stat Engine's league table and archetypes (~2 s and ~4 s)
            from src.inference.archetypes import compute_archetypes
            compute_archetypes(db_engine)
        except Exception as e:  # optional: the first request computes them
            print(f"  ⚠ Stat Engine warm-up skipped: {e}")
        try:  # the archetype court sample (~1-2 s): same reasoning
            from src.inference.api.shot_archetypes import archetypes_court
            archetypes_court(points_per_cluster=300, season=None)
        except Exception as e:  # optional: the model page computes it on demand
            print(f"  ⚠ Archetype court warm-up skipped: {e}")

    warm = threading.Thread(target=warm_caches, daemon=True)
    warm.start()

    yield

    # Never let the engine be torn down under a query still in flight: closing
    # a SQLite connection another thread is using crashes the process (the
    # test suite's fixtures dispose the engine right after shutdown).
    warm.join(timeout=60)


# ── App setup ────────────────────────────────────────────────────────────────
def _finite(value):
    """NaN and infinity -> None, all the way down."""
    if isinstance(value, float) and not math.isfinite(value):
        return None
    if isinstance(value, dict):
        return {k: _finite(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [_finite(v) for v in value]
    return value


class SafeJSONResponse(JSONResponse):
    """JSON in which a missing number that slipped through as NaN is null,
    rather than a failed response: JSON has no NaN, so one in any field
    failed the whole page (a released player's NaN team took down 101
    player profiles). The NaN is still reported, so the bug behind it
    isn't hidden."""

    def render(self, content) -> bytes:
        try:
            return json.dumps(content, ensure_ascii=False, allow_nan=False,
                              separators=(",", ":")).encode("utf-8")
        except ValueError:
            print("  ⚠ NaN/inf in a response, sent as null")
            return json.dumps(_finite(content), ensure_ascii=False, allow_nan=False,
                              separators=(",", ":")).encode("utf-8")


app = FastAPI(
    title="NBA Shot Quality Engine",
    description="Predicts make probability and recommends optimal shot locations based on player + defender + game state.",
    version="1.0.0",
    lifespan=lifespan,
    default_response_class=SafeJSONResponse,
)


# An unhandled error inside a route becomes a JSON 500 HERE, inside the
# CORS middleware (added below, so it wraps this one), and so carries the
# CORS headers. Left to the server's own last-resort handler, outside CORS,
# the browser couldn't read the 500 and reported "Failed to fetch", which
# reads as "the server is down".
@app.middleware("http")
async def errors_as_json(request: Request, call_next):
    try:
        return await call_next(request)
    except Exception as e:
        traceback.print_exc()
        return JSONResponse({"detail": f"Internal error ({type(e).__name__}) on {request.url.path}"},
                            status_code=500)


# CORS — allow the frontend to call the API
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


@app.get("/health")
def health():
    return {
        "status": "healthy",
        "model_loaded": recommender is not None,
        "model_name": recommender.model_name if recommender else None,
        # Alias for the existing React client, which reads `model_version`.
        "model_version": recommender.model_name if recommender else None,
        "features": len(recommender.feature_cols) if recommender else 0,
        "latest_season": latest_season,
        # Whether a calibration mapping was adopted at training time. It is
        # deliberately not always on: the trainer adopts it only when it
        # improves held-out log-loss, and on the current data it does not.
        "calibrated": recommender.calibration_adopted if recommender else None,
        "attainability_model": (
            recommender.attainability is not None if recommender else None
        ),
    }


# ── Routers ──────────────────────────────────────────────────────────────────
# Imported down here, after `app`/`recommender`/`db_engine`/`latest_season`
# exist: each router module does `from src.inference import api as _state`
# at its own import time, which — because this __init__.py is mid-execution
# and already registered in sys.modules — resolves to this very module
# object rather than re-entering it. That's safe specifically because no
# router module reads `_state.recommender` etc. at IMPORT time, only from
# inside its request-handler functions, by which point this file has long
# finished running.
from .recommend import router as _recommend_router
from .explanations import router as _explanations_router
from .players import router as _players_router
from .teams import router as _teams_router
from .matchup import router as _matchup_router
from .shot_archetypes import router as _shot_archetypes_router
from .model_features import router as _model_features_router
from .stat_engine_routes import router as _stat_engine_router
from .media import router as _media_router
from .player_archetypes import router as _player_archetypes_router

for _router in (
    _recommend_router,
    _explanations_router,
    _players_router,
    _teams_router,
    _matchup_router,
    _shot_archetypes_router,
    _model_features_router,
    _stat_engine_router,
    _media_router,
    _player_archetypes_router,
):
    app.include_router(_router)
