
from contextlib import asynccontextmanager

from fastapi import FastAPI, HTTPException, Query

from bookloop.recommenders import HybridRecommender


@asynccontextmanager
async def lifespan(app: FastAPI):
    """Load the recommender once when the API starts."""
    app.state.recommender = HybridRecommender()
    yield
    app.state.recommender = None


app = FastAPI(
    title="BookLoop API",
    description="A hybrid book recommendation system.",
    version="0.1.0",
    lifespan=lifespan,
)


@app.get("/")
def root():
    return {
        "name": "BookLoop API",
        "version": "0.1.0",
        "status": "running",
    }


@app.get("/health")
def health():
    recommender = getattr(app.state, "recommender", None)

    return {
        "status": "healthy" if recommender is not None else "unavailable",
        "recommender_loaded": recommender is not None,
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
