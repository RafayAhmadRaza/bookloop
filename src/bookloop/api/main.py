
from contextlib import asynccontextmanager
import io
from pathlib import Path

import pandas as pd

from fastapi import FastAPI, HTTPException, Query, UploadFile, File
from pydantic import BaseModel, Field

from bookloop.recommenders import HybridRecommender
from bookloop.recommenders.goodbooks_v2 import GoodbooksV2Recommender
from bookloop.recommenders.storygraph import StoryGraphProfile
from bookloop.data.storygraph import match_storygraph_data




@asynccontextmanager
async def lifespan(app: FastAPI):
    """Load both recommenders once when the API starts."""
    app.state.recommender = HybridRecommender()
    app.state.goodbooks_v2 = GoodbooksV2Recommender()
    app.state.storygraph_profile = None

    mapping_path = Path("artifacts/storygraph/book_mapping.csv")

    if mapping_path.is_file():
        try:
            mapping = pd.read_csv(mapping_path)
            app.state.storygraph_profile = StoryGraphProfile(
                app.state.goodbooks_v2,
                mapping,
            )
        except (OSError, ValueError, pd.errors.ParserError):
            app.state.storygraph_profile = None

    yield

    app.state.recommender = None
    app.state.goodbooks_v2 = None
    app.state.storygraph_profile = None


app = FastAPI(
    title="BookLoop API",
    description="A hybrid book recommendation system with cold-start support.",
    version="0.2.0",
    lifespan=lifespan
)


class ColdStartRequest(BaseModel):
    preferences: list[str] = Field(min_length=1)
    top_n: int = Field(default=10, ge=1, le=100)



class StoryGraphRequest(BaseModel):
    top_n: int = Field(default=10, ge=1, le=100)


@app.get("/")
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
    storygraph_profile = getattr(app.state, "storygraph_profile", None)

    return {
        "status": (
            "healthy"
            if recommender is not None and goodbooks_v2 is not None
            else "degraded"
        ),
        "recommender_loaded": recommender is not None,
        "goodbooks_v2_loaded": goodbooks_v2 is not None,
        "storygraph_profile_loaded": storygraph_profile is not None,
    }


@app.get("/recommendations/{user_id}")
def get_recommendations(
    user_id: int,
    top_n: int = Query(default=10, ge=1, le=100),
):
    recommender = getattr(app.state, "recommender", None)

    if recommender is None:
        raise HTTPException(
            status_code=503,
            detail="Recommender is not available.",
        )

    try:
        results = recommender.recommend(
            user_id=user_id,
            top_n=top_n,
        )

        return {
            "user_id": user_id,
            "count": len(results),
            "recommendations": results.to_dict(orient="records"),
        }

    except ValueError as exc:
        raise HTTPException(
            status_code=404,
            detail=str(exc),
        ) from exc


@app.post("/recommendations/cold-start")
def get_cold_start_recommendations(request: ColdStartRequest):
    recommender = getattr(app.state, "goodbooks_v2", None)

    if recommender is None:
        raise HTTPException(
            status_code=503,
            detail="Cold-start recommender is not available.",
        )

    try:
        results = recommender.recommend_from_preferences(
            selected_preferences=request.preferences,
            top_n=request.top_n,
        )

        return {
            "preferences": request.preferences,
            "count": len(results),
            "recommendations": results.astype(object).where(
    results.notna(), None
).to_dict(orient="records"),
        }

    except ValueError as exc:
        raise HTTPException(
            status_code=422,
            detail=str(exc),
        ) from exc



@app.post("/recommendations/storygraph")
def get_storygraph_recommendations(request: StoryGraphRequest):
    profile = getattr(app.state, "storygraph_profile", None)

    if profile is None:
        raise HTTPException(
            status_code=503,
            detail="StoryGraph profile is not available.",
        )

    try:
        results = profile.recommend(top_n=request.top_n)

        return {
            "count": len(results),
            "recommendations": results.astype(object).where(
                results.notna(), None
            ).to_dict(orient="records"),
        }

    except ValueError as exc:
        raise HTTPException(
            status_code=422,
            detail=str(exc),
        ) from exc

MAX_STORYGRAPH_UPLOAD_SIZE = 5 * 1024 * 1024


@app.post("/recommendations/storygraph/upload")
async def upload_storygraph_recommendations(
    file: UploadFile = File(...),
    top_n: int = Query(default=10, ge=1, le=100),
):
    recommender = getattr(app.state, "goodbooks_v2", None)

    if recommender is None:
        raise HTTPException(
            status_code=503,
            detail="Cold-start recommender is not available.",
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

        profile = StoryGraphProfile(recommender, mapping)
        results = profile.recommend(top_n=top_n)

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
            ].fillna("unknown").value_counts().items()
        }

        return {
            "upload": {
                "filename": file.filename,
                "total_books": len(mapping),
                "matched_books": matched_count,
                "unmatched_books": len(mapping) - matched_count,
                "match_status_counts": match_status_counts,
                "match_method_counts": match_method_counts,
            },
            "count": len(results),
            "recommendations": results.astype(object).where(
                results.notna(), None
            ).to_dict(orient="records"),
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
