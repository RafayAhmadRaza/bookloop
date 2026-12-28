

# BookLoop

**A hybrid book recommendation system with collaborative filtering, content-based recommendation, cold-start support, and an ML training pipeline.**

BookLoop combines user-item interaction patterns with book content features to generate personalized recommendations. It also supports preference-based recommendations for users without interaction history, StoryGraph integration, and recommendation feedback collection.

## Architecture

### System overview

```mermaid
flowchart TB
    User([User / Client])

    subgraph API["FastAPI — Recommendation API"]
        Routes["API Routes"]
        Hybrid["Hybrid Recommender"]
        ColdStart["Cold-Start Recommender"]
        StoryGraph["StoryGraph Integration"]
        Feedback["Feedback Collection"]
    end

    subgraph Models["Recommendation Models"]
        CF["Item-Based Collaborative Filtering"]
        Content["TF-IDF Content-Based Filtering"]
        Weighted["Weighted Hybrid Scoring"]
    end

    subgraph Storage["Local Storage"]
        Production["Production Model Artifacts"]
        Candidate["Candidate Model Artifacts"]
        SGData["StoryGraph Mapping"]
        SQLite[("SQLite Feedback Database")]
    end

    User --> Routes

    Routes --> Hybrid
    Routes --> ColdStart
    Routes --> StoryGraph
    Routes --> Feedback

    Hybrid --> CF
    Hybrid --> Content
    CF --> Weighted
    Content --> Weighted

    Production --> Hybrid
    Candidate --> ColdStart
    SGData --> StoryGraph
    Feedback --> SQLite

    Hybrid --> Routes
    ColdStart --> Routes
    StoryGraph --> Routes
    Feedback --> Routes

    Routes --> User
```

### ML training pipeline

The training workflow is orchestrated with ZenML, while MLflow tracks experiments and evaluation metrics.

```mermaid
flowchart TD
    A["Goodbooks Dataset"] --> B["Data Preparation"]
    B --> C["Interaction Preparation"]
    B --> D["Tag Feature Engineering"]
    C --> E["User-Item Matrix"]
    D --> F["Content Feature Matrix"]
    C --> G["Item Similarity Model"]
    E --> G

    E --> H["Validation Data"]
    F --> I["Model Evaluation"]
    G --> I
    H --> I

    I --> J["Evaluate Baselines and Models"]
    J --> K["Hybrid Weight Tuning"]
    K --> L["Independent Test Evaluation"]
    L --> M["Save Candidate Artifacts"]

    N["ZenML Orchestration"] -.-> B
    N -.-> C
    N -.-> D
    N -.-> G
    N -.-> I
    N -.-> K
    N -.-> L
    N -.-> M

    O["MLflow Experiment Tracking"] -.-> I
    O -.-> K
    O -.-> L
```

The pipeline separates validation-based model selection from independent test evaluation. It saves candidate artifacts rather than automatically replacing the production model.

## Recommendation approaches

### 1. Hybrid recommendations

For users with known interaction histories, BookLoop combines:

- **Item-based collaborative filtering:** Uses user-item interactions and item-item similarity to identify books related to previously interacted-with books.
- **Content-based filtering:** Uses TF-IDF book representations and user content profiles to identify books with relevant features.
- **Weighted hybrid scoring:** Normalizes both score sets and combines them using configurable weights.

The default serving weights are:

| Component | Weight |
|---|---:|
| Collaborative filtering | 0.60 |
| Content-based filtering | 0.40 |

The training pipeline evaluates alternative hybrid weights using validation data.

Previously interacted-with books are excluded from recommendations.

### 2. Cold-start recommendations

Users without an existing interaction history can receive recommendations by selecting content preferences.

BookLoop maps questionnaire preference categories to available content features and constructs a preference vector. Books are ranked using their TF-IDF similarity to that vector.

### 3. StoryGraph integration

BookLoop supports importing StoryGraph reading exports.

The integration:
- Matches imported book records against the Goodbooks catalogue.
- Builds a user-specific profile from matched records.
- Generates recommendations using the content-based recommender.
- Supports direct CSV uploads through the API.

StoryGraph uploads are processed separately from the shared recommendation feedback workflow.

## Feedback collection

BookLoop records feedback against recommendation batches.

Supported feedback types:

| Feedback | Meaning |
|---|---|
| `like` | User liked the recommendation |
| `dislike` | User disliked the recommendation |
| `read` | User has already read the book |
| `not_interested` | User is not interested in the book |

Each recommendation batch records:
- Recommendation ID
- Recommended book IDs
- Recommendation source
- Model version
- Creation timestamp

Feedback events are stored in a local SQLite database.

The API verifies that feedback references a real recommendation batch and that the submitted book belongs to that batch. The source and model version are retrieved from the stored batch rather than trusted from the client.

**Important:** Feedback collection is implemented, but automatic feedback-driven retraining is not yet implemented. Reading a book is also not automatically interpreted as a positive preference.

## Training and experiment tracking

The training pipeline uses:

- **ZenML** for pipeline orchestration.
- **MLflow** for experiment tracking.
- **scikit-learn** for TF-IDF and feature processing.
- **SciPy** for sparse matrix operations.
- **NumPy and pandas** for data preparation and evaluation.

The pipeline includes:

1. Goodbooks data preparation.
2. User-item interaction preparation.
3. Tag feature engineering.
4. Item similarity model training.
5. Validation dataset preparation.
6. Evaluation of recommendation approaches.
7. Hybrid weight tuning.
8. Independent test evaluation.
9. Candidate artifact generation.

## API

The API is built with FastAPI.

| Method | Endpoint | Description |
|---|---|---|
| GET | `/` | API information |
| GET | `/health` | Service health |
| GET | `/recommendations/{user_id}` | Personalized hybrid recommendations |
| POST | `/recommendations/cold-start` | Preference-based recommendations |
| POST | `/feedback` | Submit recommendation feedback |
| POST | `/recommendations/storygraph` | StoryGraph profile recommendations |
| POST | `/recommendations/storygraph/upload` | Upload a StoryGraph CSV and generate recommendations |

Interactive API documentation is available at `/docs` when the server is running.

### Example requests

**Personalized recommendations**

```http
GET /recommendations/123?top_n=10
```

**Cold-start recommendations**

```json
{
  "preferences": ["fantasy", "mystery"],
  "top_n": 10
}
```

The preference values must correspond to supported questionnaire categories.

**Submit feedback**

```json
{
  "recommendation_id": "your-recommendation-id",
  "book_id": "your-book-id",
  "feedback_type": "like",
  "rating": 5,
  "session_id": "optional-session-id"
}
```

## Technology stack

| Area | Technologies |
|---|---|
| Language | Python |
| API | FastAPI, Uvicorn, Pydantic |
| Data processing | pandas, NumPy |
| Machine learning | scikit-learn |
| Sparse computation | SciPy |
| Pipeline orchestration | ZenML |
| Experiment tracking | MLflow |
| Feedback persistence | SQLite |
| Testing | pytest, HTTPX |
| Dependency management | uv |

## Getting started

### Prerequisites

- Python 3.11 or newer
- [uv](https://docs.astral.sh/uv/)
- Access to the required Goodbooks datasets
- Generated model artifacts for serving recommendations

### Installation

Clone the repository:

```bash
git clone https://github.com/RafayAhmadRaza/bookloop.git
cd bookloop
```

Install dependencies:

```bash
uv sync
```

### Run the training pipeline

Configure the required ZenML stack and MLflow experiment tracker, then run:

```bash
uv run python runner.py
```

The pipeline prepares the datasets, trains and evaluates recommendation models, tunes hybrid weights, and saves candidate artifacts.

### Run the API

After the required production and cold-start model artifacts are available:

```bash
uv run uvicorn bookloop.api.main:app --reload
```

The API will be available at:

```text
http://127.0.0.1:8000
```

API documentation:

```text
http://127.0.0.1:8000/docs
```

### Run tests

```bash
uv run pytest -q
```

## Project structure

```text
bookloop/
├── notebooks/                 # Exploration and experimentation
├── reports/                   # Research and evaluation reports
├── src/
│   └── bookloop/
│       ├── api/               # FastAPI application and endpoints
│       ├── data/              # Feedback storage and StoryGraph processing
│       ├── pipelines/         # ZenML training pipelines
│       ├── recommenders/      # Recommendation algorithms
│       └── training/          # Data preparation, features and evaluation
├── tests/                     # Automated tests
├── runner.py                  # Training pipeline entry point
├── pyproject.toml             # Project configuration
└── uv.lock                    # Locked dependencies
```

Generated artifacts, local datasets, experiment tracking state, and private user data are kept outside version control.

## Current development status

**Implemented**
- Hybrid collaborative and content-based recommendation.
- Preference-based cold-start recommendation.
- Goodbooks data preparation and feature engineering.
- ZenML training pipeline.
- MLflow experiment tracking.
- Validation-based hybrid weight tuning.
- Independent test evaluation.
- Candidate model artifact generation.
- FastAPI recommendation endpoints.
- StoryGraph matching and recommendation integration.
- SQLite recommendation feedback collection.
- Automated tests for API, recommenders, StoryGraph, and feedback storage.

**Planned**
- Feedback-driven training dataset preparation.
- Feedback eligibility and preference-label processing.
- Automated retraining based on accumulated eligible feedback.
- Candidate-versus-production model evaluation.
- Model promotion and rollback workflow.
- Separate reading-history support, without automatically treating reading as a positive rating.

## Privacy and data handling

StoryGraph exports and user-specific reading data should remain separate from shared training datasets unless explicit consent is provided.

Recommendation feedback and independent reading history are treated as different data sources.

---

**BookLoop** — an evolving recommendation system and MLOps engineering project.

