import io
import json
import os
import time
from contextlib import asynccontextmanager
from pathlib import Path

import pandas as pd
from fastapi import (
    FastAPI,
    File,
    Form,
    HTTPException,
    Query,
    UploadFile,
)
from pydantic import BaseModel, Field

from bookloop.data.feedback import FeedbackStore
from bookloop.data.monitoring import MonitoringStore
from bookloop.data.reading_history import ReadingHistoryStore
from bookloop.data.storygraph import match_storygraph_data
from bookloop.data.storygraph_store import StoryGraphStore
from bookloop.recommenders import HybridRecommender
from bookloop.recommenders.goodbooks_v2 import GoodbooksV2Recommender
from bookloop.recommenders.storygraph import StoryGraphProfile


@asynccontextmanager
async def lifespan(app: FastAPI):
    """Load recommenders and feedback storage when the API starts."""

    artifact_dir = os.getenv(
        "BOOKLOOP_HYBRID_ARTIFACT_DIR",
        "artifacts/production/hybrid",
    )

    config_path = Path(artifact_dir) / "model_config.json"

    model_config = {
        "cf_weight": 0.6,
        "content_weight": 0.4,
        "feedback_weight": 0.0,
    }

    if config_path.is_file():
        try:
            model_config = json.loads(config_path.read_text())
        except (OSError, json.JSONDecodeError) as exc:
            raise ValueError(
                f"Could not load model configuration: {config_path}"
            ) from exc

    required_keys = {
        "cf_weight",
        "content_weight",
        "feedback_weight",
    }

    if not isinstance(model_config, dict) or not required_keys.issubset(model_config):
        raise ValueError(f"Invalid model configuration: {config_path}")

    cf_weight = float(os.getenv("BOOKLOOP_CF_WEIGHT", model_config["cf_weight"]))
    content_weight = float(
        os.getenv(
            "BOOKLOOP_CONTENT_WEIGHT",
            model_config["content_weight"],
        )
    )
    feedback_weight = float(
        os.getenv(
            "BOOKLOOP_FEEDBACK_WEIGHT",
            model_config["feedback_weight"],
        )
    )

    feedback_scores_path = os.getenv("BOOKLOOP_FEEDBACK_SCORES_PATH")
    app.state.recommender = HybridRecommender(
        artifact_dir=artifact_dir,
        cf_weight=cf_weight,
        content_weight=content_weight,
        feedback_scores_path=feedback_scores_path,
        feedback_weight=feedback_weight,
    )
    app.state.goodbooks_v2 = GoodbooksV2Recommender()
    app.state.feedback_store = FeedbackStore(
        Path("artifacts/feedback/feedback.sqlite3")
    )

    app.state.monitoring_store = MonitoringStore(
        Path("artifacts/monitoring/monitoring.sqlite3")
    )

    app.state.reading_history_store = ReadingHistoryStore(
        Path("artifacts/reading_history/reading_history.sqlite3")
    )
    app.state.storygraph_store = StoryGraphStore(
        Path("artifacts/storygraph/storygraph.sqlite3")
    )
    yield

    app.state.recommender = None
    app.state.goodbooks_v2 = None
    app.state.feedback_store = None
    app.state.storygraph_store = None
    app.state.monitoring_store = None
    app.state.reading_history_store = None


app = FastAPI(
    title="BookLoop API",
    description="A hybrid book recommendation system with cold-start support.",
    version="0.2.0",
    lifespan=lifespan,
)


@app.middleware("http")
async def monitor_requests(request, call_next):
    started_at = time.perf_counter()
    status_code = 500

    try:
        response = await call_next(request)
        status_code = response.status_code
        return response

    finally:
        monitoring_store = getattr(
            request.app.state,
            "monitoring_store",
            None,
        )

        if monitoring_store is not None:
            route = request.scope.get("route")
            endpoint = getattr(
                route,
                "path",
                request.url.path,
            )

            duration_ms = (time.perf_counter() - started_at) * 1000

            try:
                monitoring_store.record_request(
                    method=request.method,
                    endpoint=endpoint,
                    status_code=status_code,
                    duration_ms=duration_ms,
                )
            except Exception:
                # Monitoring must never break API requests.
                pass


class ColdStartRequest(BaseModel):
    preferences: list[str] = Field(min_length=1)
    top_n: int = Field(default=10, ge=1, le=100)


class FeedbackRequest(BaseModel):
    recommendation_id: str = Field(min_length=1)
    book_id: str = Field(min_length=1)
    feedback_type: str
    rating: int | None = Field(default=None, ge=1, le=5)
    session_id: str | None = None


class StoryGraphRequest(BaseModel):
    user_id: str = Field(min_length=1)
    top_n: int = Field(default=10, ge=1, le=100)


class ReadingHistoryRequest(BaseModel):
    book_id: str = Field(min_length=1)
    status: str
    started_at: str | None = None
    finished_at: str | None = None


@app.get("/root")
def root():
    return {
        "name": "BookLoop API",
        "version": "0.2.0",
        "status": "running",
    }


@app.get("/health")
def health():
    recommender = getattr(app.state, "recommender", None)
    goodbooks_v2 = getattr(app.state, "goodbooks_v2", None)
    feedback_enabled = (
        recommender is not None
        and recommender.feedback_scores is not None
        and recommender.feedback_weight > 0
    )
    return {
        "status": (
            "healthy"
            if recommender is not None and goodbooks_v2 is not None
            else "degraded"
        ),
        "recommender_loaded": recommender is not None,
        "goodbooks_v2_loaded": goodbooks_v2 is not None,
        "storygraph_store_loaded": (
            getattr(app.state, "storygraph_store", None) is not None
        ),
        "feedback_scoring_enabled": feedback_enabled,
        "feedback_weight": (
            recommender.feedback_weight if recommender is not None else None
        ),
    }


@app.get("/recommendations/{user_id}")
def get_recommendations(
    user_id: int,
    top_n: int = Query(default=10, ge=1, le=100),
):
    recommender = getattr(app.state, "recommender", None)
    feedback_store = getattr(app.state, "feedback_store", None)
    reading_history_store = getattr(
        app.state,
        "reading_history_store",
        None,
    )

    if recommender is None or feedback_store is None or reading_history_store is None:
        raise HTTPException(
            status_code=503,
            detail="Recommender or required storage is not available.",
        )
    try:
        excluded_book_ids = reading_history_store.get_excluded_book_ids(user_id)
        feedback_events = feedback_store.get_user_feedback_events(user_id)
        results = recommender.recommend(
            user_id=user_id,
            top_n=top_n,
            exclude_book_ids=excluded_book_ids,
            feedback_events=feedback_events,
        )

        batch = None

        if not results.empty:
            batch = feedback_store.create_recommendation_batch(
                book_ids=results["id"].astype(str).tolist(),
                source="hybrid",
                model_version="hybrid-v1+feedback"
                if recommender.feedback_weight > 0
                else "hybrid-v1",
                user_id=user_id,
            )

        return {
            "user_id": user_id,
            "recommendation_id": (batch["recommendation_id"] if batch else None),
            "count": len(results),
            "recommendations": results.astype(object)
            .where(results.notna(), None)
            .to_dict(orient="records"),
        }

    except ValueError as exc:
        raise HTTPException(
            status_code=404,
            detail=str(exc),
        ) from exc


@app.post("/recommendations/cold-start")
def get_cold_start_recommendations(request: ColdStartRequest):
    recommender = getattr(app.state, "goodbooks_v2", None)
    feedback_store = getattr(app.state, "feedback_store", None)

    if recommender is None or feedback_store is None:
        raise HTTPException(
            status_code=503,
            detail="Cold-start recommender or feedback storage is not available.",
        )

    try:
        results = recommender.recommend_from_preferences(
            selected_preferences=request.preferences,
            top_n=request.top_n,
        )

        batch = None

        if not results.empty and "book_id" in results.columns:
            book_ids = results["book_id"].dropna().astype(str).tolist()

            if book_ids:
                batch = feedback_store.create_recommendation_batch(
                    book_ids=book_ids,
                    source="cold_start",
                    model_version="goodbooks-v2-v1",
                )

        return {
            "preferences": request.preferences,
            "recommendation_id": (batch["recommendation_id"] if batch else None),
            "count": len(results),
            "recommendations": results.astype(object)
            .where(results.notna(), None)
            .to_dict(orient="records"),
        }

    except ValueError as exc:
        raise HTTPException(
            status_code=422,
            detail=str(exc),
        ) from exc


@app.post("/feedback", status_code=201)
def submit_feedback(request: FeedbackRequest):
    feedback_store = getattr(app.state, "feedback_store", None)

    if feedback_store is None:
        raise HTTPException(
            status_code=503,
            detail="Feedback storage is not available.",
        )

    batch = feedback_store.get_recommendation_batch(request.recommendation_id)

    if batch is None:
        raise HTTPException(
            status_code=404,
            detail="Unknown recommendation ID.",
        )

    try:
        event = feedback_store.add_feedback(
            recommendation_id=request.recommendation_id,
            book_id=request.book_id,
            feedback_type=request.feedback_type,
            source=batch["source"],
            model_version=batch["model_version"],
            rating=request.rating,
            session_id=request.session_id,
        )
    except ValueError as exc:
        raise HTTPException(
            status_code=422,
            detail=str(exc),
        ) from exc

    return {
        "status": "accepted",
        "feedback": event,
    }


@app.post("/reading-history/{user_id}", status_code=201)
def add_reading_history(
    user_id: int,
    request: ReadingHistoryRequest,
):
    store = getattr(app.state, "reading_history_store", None)

    if store is None:
        raise HTTPException(
            status_code=503,
            detail="Reading history storage is not available.",
        )

    try:
        entry = store.add_or_update(
            user_id=user_id,
            book_id=request.book_id,
            status=request.status,
            started_at=request.started_at,
            finished_at=request.finished_at,
        )
    except ValueError as exc:
        raise HTTPException(
            status_code=422,
            detail=str(exc),
        ) from exc

    return {
        "status": "accepted",
        "entry": entry,
    }


@app.get("/reading-history/{user_id}")
def get_reading_history(
    user_id: int,
    status: str | None = Query(default=None),
):
    store = getattr(app.state, "reading_history_store", None)

    if store is None:
        raise HTTPException(
            status_code=503,
            detail="Reading history storage is not available.",
        )

    try:
        history = store.get_history(
            user_id=user_id,
            status=status,
        )
    except ValueError as exc:
        raise HTTPException(
            status_code=422,
            detail=str(exc),
        ) from exc

    return {
        "count": len(history),
        "history": history,
    }


@app.delete("/reading-history/{user_id}/{book_id}")
def delete_reading_history(
    user_id: int,
    book_id: str,
):
    store = getattr(app.state, "reading_history_store", None)

    if store is None:
        raise HTTPException(
            status_code=503,
            detail="Reading history storage is not available.",
        )

    try:
        deleted = store.delete_entry(
            user_id=user_id,
            book_id=book_id,
        )
    except ValueError as exc:
        raise HTTPException(
            status_code=422,
            detail=str(exc),
        ) from exc

    if not deleted:
        raise HTTPException(
            status_code=404,
            detail="Reading history entry not found.",
        )

    return {"status": "deleted"}


@app.post("/recommendations/storygraph")
def get_storygraph_recommendations(request: StoryGraphRequest):
    recommender = getattr(app.state, "goodbooks_v2", None)
    store = getattr(app.state, "storygraph_store", None)
    feedback_store = getattr(app.state, "feedback_store", None)

    if recommender is None or store is None or feedback_store is None:
        raise HTTPException(
            status_code=503,
            detail="StoryGraph recommendation storage is not available.",
        )

    mapping = store.get_user_mapping(request.user_id)

    if mapping.empty:
        raise HTTPException(
            status_code=404,
            detail="No StoryGraph import found for this user.",
        )

    try:
        feedback_events = feedback_store.get_user_storygraph_feedback_events(
            request.user_id
        )
        profile = StoryGraphProfile(
            recommender,
            mapping,
            feedback_events=feedback_events,
        )
        results = profile.recommend(top_n=request.top_n)

        batch = None

        if not results.empty:
            book_ids = [
                str(row["private_book_id"])
                if row["source"] == "storygraph"
                else str(int(row["book_id"]))
                for _, row in results.iterrows()
            ]

            batch = feedback_store.create_recommendation_batch(
                book_ids=book_ids,
                source="storygraph",
                model_version="storygraph-profile-v1",
                user_id=request.user_id,
            )

        return {
            "user_id": request.user_id,
            "count": len(results),
            "recommendations": results.astype(object)
            .where(results.notna(), None)
            .to_dict(orient="records"),
            "recommendation_id": (batch["recommendation_id"] if batch else None),
        }

    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc))


MAX_STORYGRAPH_UPLOAD_SIZE = 5 * 1024 * 1024


@app.post("/recommendations/storygraph/upload")
async def upload_storygraph_recommendations(
    user_id: str = Form(..., min_length=1),
    file: UploadFile = File(...),
    top_n: int = Query(default=10, ge=1, le=100),
):
    recommender = getattr(app.state, "goodbooks_v2", None)
    feedback_store = getattr(app.state, "feedback_store", None)
    store = getattr(app.state, "storygraph_store", None)

    if recommender is None or store is None or feedback_store is None:
        raise HTTPException(
            status_code=503,
            detail="StoryGraph recommendation storage is not available.",
        )

    try:
        contents = await file.read(MAX_STORYGRAPH_UPLOAD_SIZE + 1)

        if not contents:
            raise HTTPException(
                status_code=422,
                detail="The uploaded CSV is empty.",
            )

        if len(contents) > MAX_STORYGRAPH_UPLOAD_SIZE:
            raise HTTPException(
                status_code=413,
                detail="CSV upload exceeds the 5 MB limit.",
            )

        storygraph = pd.read_csv(io.BytesIO(contents))

        if storygraph.empty:
            raise HTTPException(
                status_code=422,
                detail="The uploaded CSV contains no book records.",
            )

        mapping = match_storygraph_data(
            storygraph=storygraph,
            goodbooks=recommender.books,
        )

        feedback_events = feedback_store.get_user_storygraph_feedback_events(user_id)

        profile = StoryGraphProfile(
            recommender,
            mapping,
            feedback_events=feedback_events,
        )
        results = profile.recommend(top_n=top_n)

        results = profile.recommend(top_n=top_n)

        batch = None

        if not results.empty:
            batch = feedback_store.create_recommendation_batch(
                book_ids=results["book_id"].astype(str).tolist(),
                source="storygraph",
                model_version="storygraph-v1+feedback",
                user_id=user_id,
            )

        stored_count = store.replace_user_import(
            user_id=user_id,
            mapping=mapping,
            )

        stored_count = store.replace_user_import(
            user_id=user_id,
            mapping=mapping,
        )

        matched_count = int(mapping["goodbooks_book_id"].notna().sum())

        match_status_counts = {
            str(key): int(value)
            for key, value in mapping["match_status"]
            .fillna("unmatched")
            .value_counts()
            .items()
        }

        match_method_counts = {
            str(key): int(value)
            for key, value in mapping.loc[
                mapping["goodbooks_book_id"].notna(),
                "match_method",
            ]
            .fillna("unknown")
            .value_counts()
            .items()
        }

        return {
            "user_id": user_id,
            "upload": {
                "filename": file.filename,
                "total_books": stored_count,
                "matched_books": matched_count,
                "unmatched_books": len(mapping) - matched_count,
                "match_status_counts": match_status_counts,
                "match_method_counts": match_method_counts,
            },
            "count": len(results),
            "recommendations": results.astype(object)
            .where(results.notna(), None)
            .to_dict(orient="records"),
            "recommendation_id": (
            batch["recommendation_id"] if batch else None
        ),
        }

    except HTTPException:
        raise

    except (
        pd.errors.ParserError,
        pd.errors.EmptyDataError,
        UnicodeDecodeError,
        ValueError,
    ) as exc:
        raise HTTPException(
            status_code=422,
            detail=str(exc),
        ) from exc

    finally:
        await file.close()
