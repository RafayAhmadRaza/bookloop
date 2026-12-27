
from contextlib import asynccontextmanager

from fastapi import FastAPI, HTTPException, Query
from pydantic import BaseModel, Field

from bookloop.recommenders import HybridRecommender
from bookloop.recommenders.goodbooks_v2 import GoodbooksV2Recommender


@asynccontextmanager
async def lifespan(app: FastAPI):
    """Load both recommenders once when the API starts."""
    app.state.recommender = HybridRecommender()
    app.state.goodbooks_v2 = GoodbooksV2Recommender()

    yield

    app.state.recommender = None
    app.state.goodbooks_v2 = None


app = FastAPI(
    title="BookLoop API",
    description="A hybrid book recommendation system with cold-start support.",
    version="0.2.0",
    lifespan=lifespan
)


class ColdStartRequest(BaseModel):
    preferences: list[str] = Field(min_length=1)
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

    return {
        "status": (
            "healthy"
            if recommender is not None and goodbooks_v2 is not None
            else "degraded"
        ),
        "recommender_loaded": recommender is not None,
        "goodbooks_v2_loaded": goodbooks_v2 is not None,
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
