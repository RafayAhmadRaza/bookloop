# BookLoop

**A hybrid book recommendation system with collaborative filtering, content-based recommendation, cold-start support, personalization, and an end-to-end MLOps pipeline.**

BookLoop combines user-item interaction patterns with book content features to generate personalized recommendations. It supports preference-based recommendations for new users, StoryGraph imports, recommendation feedback, independent reading history, and feedback-driven candidate training.

The project focuses on reproducible model training, independent evaluation, artifact integrity, controlled model promotion and rollback, and production monitoring.

## Features

- **Hybrid recommendations:** Combines item-based collaborative filtering and TF-IDF content-based recommendations.
- **Cold-start recommendations:** Generates recommendations from user-selected content preferences.
- **StoryGraph integration:** Imports reading exports and builds personalized recommendations, including eligible private catalogue books.
- **Recommendation feedback:** Collects likes, dislikes, and expressions of disinterest.
- **Independent reading history:** Tracks completed and currently-reading books separately from recommendation feedback.
- **Feedback-driven training:** Trains and evaluates aggregate book-level preference classifiers.
- **MLOps pipeline:** Uses ZenML for orchestration and MLflow for experiment tracking.
- **Model lifecycle management:** Supports candidate evaluation, explicit promotion, versioning, and rollback.
- **Production monitoring:** Tracks API performance, errors, and feedback activity.
- **Interactive frontend:** Provides a Gradio interface integrated with the FastAPI application.
- **Containerization:** Supports Docker and Docker Compose deployment.

## Architecture

### Application architecture

The application uses FastAPI for its backend and mounts a Gradio frontend for interactive recommendation discovery.

```mermaid
flowchart TB
    User([User])

    subgraph Application["BookLoop Application"]
        UI["Gradio Frontend"]
        API["FastAPI"]
        Hybrid["Hybrid Recommender"]
        ColdStart["Cold-Start Recommender"]
        StoryGraph["StoryGraph Integration"]
        Feedback["Feedback Collection"]
        History["Reading History"]
    end

    subgraph Models["Recommendation Models"]
        CF["Collaborative Filtering"]
        Content["TF-IDF Content Filtering"]
        Weighted["Weighted Hybrid Scoring"]
        FeedbackScores["Optional Feedback Scores"]
    end

    subgraph Storage["Persistent Storage"]
        Production["Versioned Production Artifacts"]
        Candidates["Candidate Artifacts"]
        StoryGraphDB[("StoryGraph SQLite")]
        FeedbackDB[("Feedback SQLite")]
        HistoryDB[("Reading History SQLite")]
        MonitoringDB[("Monitoring SQLite")]
    end

    User --> UI
    UI --> API
    API --> Hybrid
    API --> ColdStart
    API --> StoryGraph
    API --> Feedback
    API --> History

    Hybrid --> CF
    Hybrid --> Content
    CF --> Weighted
    Content --> Weighted
    FeedbackScores --> Weighted

    Production --> Hybrid
    Candidates --> ColdStart
    StoryGraph --> StoryGraphDB
    Feedback --> FeedbackDB
    History --> HistoryDB
    API --> MonitoringDB
```

### ML training architecture

ZenML orchestrates the training workflow, while MLflow records experiments, parameters, and evaluation metrics.

```mermaid
flowchart TD
    A["Goodbooks Dataset"] --> B["Data Preparation"]
    B --> C["Interaction Preparation"]
    B --> D["Tag Feature Engineering"]

    C --> E["User-Item Matrix"]
    C --> F["Item Similarity Model"]
    D --> G["Content Features"]

    E --> H["Validation Evaluation"]
    F --> H
    G --> H

    H --> I["Hybrid Weight Tuning"]
    I --> J["Feedback Weight Tuning"]
    J --> K["Independent Test Evaluation"]
    K --> L["Candidate Artifact Generation"]
    L --> M["Manifest and Integrity Validation"]

    N["Stored Feedback"] --> O["Feedback Dataset Preparation"]
    O --> P["Eligibility Checks"]
    P --> Q["Train Feedback Classifier"]
    Q --> R["Evaluate Candidate"]
    R --> S["Save Accepted Candidate"]

    T["ZenML"] -.-> B
    T -.-> H
    T -.-> O
    U["MLflow"] -.-> H
    U -.-> I
    U -.-> R
```

## Recommendation approaches

### 1. Hybrid recommendations

For users with interaction histories, BookLoop combines:

- **Item-based collaborative filtering:** Uses user-item interactions and item-item similarity to find related books.
- **Content-based filtering:** Uses TF-IDF book representations and user content profiles.
- **Weighted hybrid scoring:** Combines collaborative and content-based scores using configurable weights.
- **Optional feedback scoring:** Incorporates aggregate preference scores from a separately trained classifier.
- **Reading-history exclusions:** Excludes books already read or currently being read by the requesting user.

Default serving weights:

| Component | Default weight |
|---|---:|
| Collaborative filtering | 0.60 |
| Content-based filtering | 0.40 |
| Feedback scoring | 0.00 |

The training pipeline tunes collaborative and content weights using validation data. It also evaluates the contribution of feedback scores independently.

In the latest Goodbooks evaluation, validation selected:

| Component | Selected weight |
|---|---:|
| Collaborative filtering | 0.20 |
| Content-based filtering | 0.80 |
| Feedback scoring | 0.00 |

Feedback scoring remained disabled because nonzero weights did not improve validation NDCG@10.

These validation-selected weights are not automatically applied to production.

### 2. Cold-start recommendations

New users can receive recommendations without an existing interaction history.

BookLoop maps questionnaire preference categories to available content features and constructs a preference vector. Books are ranked according to their TF-IDF similarity to that vector.

### 3. StoryGraph recommendations

BookLoop supports importing StoryGraph reading exports and generating recommendations using individual users' reading preferences.

The integration:

- Matches imported books against the shared Goodbooks catalogue using ISBN, title, and author information.
- Preserves matched, ambiguous, and unmatched records.
- Stores user-specific imports persistently in SQLite.
- Builds personalized profiles using available catalogue features and title/author text.
- Uses eligible unmatched and ambiguous To-Read books as private recommendation candidates.
- Incorporates available StoryGraph ratings and user-specific feedback signals.
- Uses stable private book identifiers to preserve feedback associations across CSV imports.
- Supports direct CSV uploads through the API.

Private StoryGraph books are not automatically added to the shared catalogue or shared training datasets. User-specific imports and preference profiles remain logically isolated.

Title/author representations provide a fallback for books without shared catalogue features. These recommendations are consequently more limited than recommendations using richer metadata.

## Recommendation feedback

BookLoop records feedback against recommendation batches.

### Supported feedback types

| Feedback | Meaning |
|---|---|
| `like` | User liked the recommendation |
| `dislike` | User disliked the recommendation |
| `read` | User has already read the book |
| `not_interested` | User is not interested in the book |

Each recommendation batch records its recommendation ID, recommended book IDs, source, model version, and creation timestamp.

The API verifies that feedback references an existing recommendation batch and that the submitted book belongs to that batch. Source and model version are retrieved from the stored batch rather than trusted from the client.

### Feedback-driven training

BookLoop includes a feedback-driven candidate training workflow:

1. Retrieves previously unprocessed feedback events.
2. Separates preference feedback from reading-history events.
3. Converts `like` into a positive preference label.
4. Converts `dislike` and `not_interested` into negative preference labels.
5. Aggregates feedback at the book level.
6. Trains a weighted logistic regression classifier using Goodbooks v2 TF-IDF features.
7. Evaluates the classifier using a held-out book-level split.
8. Saves accepted classifiers as candidate artifacts.
9. Checkpoints processed feedback events to avoid repeated processing.

Default eligibility thresholds are:

- At least 100 preference events.
- At least 20 positive events.
- At least 20 negative events.

The classifier generates aggregate book preference scores. These are not individual user preference models or personalized user embeddings.

The feedback classifier uses a separate Goodbooks v2 feature space. Scores are aligned with the hybrid recommender catalogue through book IDs.

Feedback scoring is optional and disabled by default. Candidate feedback models do not automatically become production models.

### Feedback evaluation

The evaluation workflow compares baseline and feedback-enhanced recommendations using validation data.

It evaluates:

- NDCG@10
- Precision@10
- Recall@10
- Hit Rate
- Recommendation diversity
- Novelty
- Catalogue coverage

Independent test data is reserved for final evaluation.

**Reading a book is not automatically interpreted as a positive preference.** Reading history and recommendation feedback remain separate data sources.

## Independent reading history

BookLoop provides a separate reading-history system for tracking books associated with individual users.

Reading history is persisted in its own SQLite database, independently of recommendation feedback.

Supported statuses:

| Status | Meaning |
|---|---|
| `read` | The user has completed the book |
| `currently_reading` | The user is currently reading the book |

Entries can also contain optional start and completion dates.

The reading-history system supports:

- Adding entries.
- Updating existing entries.
- Retrieving a user's history.
- Filtering entries by status.
- Deleting entries.
- Isolating records between users.

Completed and currently-reading books are excluded from that user's hybrid recommendations.

Reading-history events do not create feedback events, generate positive training labels, or automatically enter shared training datasets.

## MLOps pipeline

### Training and experiment tracking

The training pipeline uses:

| Technology | Purpose |
|---|---|
| ZenML | Pipeline orchestration |
| MLflow | Experiment tracking |
| scikit-learn | Recommendation features and classifier training |
| SciPy | Sparse matrix operations |
| NumPy and pandas | Data preparation and evaluation |

The pipeline includes:

1. Goodbooks data preparation.
2. User-item interaction preparation.
3. Tag feature engineering.
4. Item similarity model training.
5. Validation dataset preparation.
6. Recommendation model evaluation.
7. Hybrid weight tuning.
8. Feedback weight tuning.
9. Independent test evaluation.
10. Feedback eligibility checks and conditional classifier training.
11. Candidate artifact generation.
12. Artifact manifest generation and integrity validation.

### Evaluation metrics

Recommendation quality is evaluated using:

- Precision@K
- Recall@K
- NDCG@K
- Hit Rate

Additional recommendation metrics include:

- Unique author ratio
- Author concentration (Herfindahl-Hirschman Index)
- Intra-list similarity
- Popularity novelty
- Catalogue coverage

Feedback classifier evaluation includes accuracy, precision, recall, F1, ROC-AUC, and comparison against a majority-class baseline.

### Candidate artifacts and integrity

Training outputs are saved as candidate artifacts rather than automatically overwriting production models.

Candidate validation includes:

- Metadata and catalogue alignment checks.
- Matrix shape and feature consistency checks.
- Recommendation output validation.
- SHA-256 file checksums.
- Missing, corrupted, and unexpected file detection.
- Candidate/production directory separation.

Each validated candidate receives an `artifact_manifest.json` containing file paths, sizes, and SHA-256 checksums.

The manifest verifies artifact integrity after saving or transferring a candidate. It is not a digital signature or proof of artifact authenticity.

### Model lifecycle

BookLoop separates candidate evaluation from production deployment.

The lifecycle supports:

- Candidate-versus-production evaluation.
- Versioned production model storage.
- Explicit candidate promotion.
- Production model rollback.
- Artifact integrity validation during lifecycle operations.
- Inspection of available production versions.

Promotion is explicit rather than an automatic consequence of training. Previous production versions are retained for rollback.

Model lifecycle CLI commands:

```bash
# Inspect the current production model
uv run bookloop model status

# List available production versions
uv run bookloop model versions

# Promote a candidate
uv run bookloop model promote

# Roll back to a previous version
uv run bookloop model rollback
```

Consult the CLI command options for candidate-specific arguments.

### Production monitoring

BookLoop includes operational monitoring for API requests and recommendation feedback.

Request metrics include:

- Request counts.
- Successful and unsuccessful responses.
- Client and server error rates.
- Average, median, and p95 latency.
- Endpoint, HTTP method, and status-code breakdowns.
- Daily request metrics.

Feedback monitoring includes aggregate counts and breakdowns by feedback type, source, model version, and date.

A heuristic behaviour-change detector compares recent activity with an earlier observation period. It can flag changes in request volume, feedback volume, error rate, latency, and feedback-type distribution.

Monitoring data is stored in a separate SQLite database. Raw request payloads and user identifiers are not used as monitoring dimensions.

Monitoring failures are designed not to interrupt normal API request handling.

Generate a monitoring report:

```bash
uv run bookloop monitoring report
```

Monitoring indicators are operational and feedback-based proxies. They are not direct measurements of recommendation ranking quality or statistically calibrated drift detection. Offline recommendation evaluation remains the primary measure of model quality.

## API

The backend is built with FastAPI.

| Method | Endpoint | Description |
|---|---|---|
| GET | `/` | API information |
| GET | `/health` | Service health |
| GET | `/recommendations/{user_id}` | Personalized hybrid recommendations |
| POST | `/recommendations/cold-start` | Preference-based recommendations |
| POST | `/feedback` | Submit recommendation feedback |
| POST | `/recommendations/storygraph` | StoryGraph profile recommendations |
| POST | `/recommendations/storygraph/upload` | Upload a StoryGraph CSV and generate recommendations |
| POST | `/reading-history/{user_id}` | Add or update a reading-history entry |
| GET | `/reading-history/{user_id}` | Retrieve reading history |
| DELETE | `/reading-history/{user_id}/{book_id}` | Delete a reading-history entry |

Interactive API documentation is available at `/docs`.

### Example requests

**Personalized recommendations**

```http
GET /recommendations/123?top_n=10
```

**Cold-start recommendations**

```http
POST /recommendations/cold-start
Content-Type: application/json
```

```json
{
  "preferences": ["fantasy", "mystery"],
  "top_n": 10
}
```

Preference values must correspond to supported questionnaire categories.

**Submit feedback**

```http
POST /feedback
Content-Type: application/json
```

```json
{
  "recommendation_id": "your-recommendation-id",
  "book_id": "your-book-id",
  "feedback_type": "like",
  "rating": 5,
  "session_id": "optional-session-id"
}
```

**Add a reading-history entry**

```http
POST /reading-history/123
Content-Type: application/json
```

```json
{
  "book_id": "your-book-id",
  "status": "currently_reading",
  "started_at": "2026-12-01",
  "finished_at": null
}
```

**Retrieve reading history**

```http
GET /reading-history/123
```

Filter by status:

```http
GET /reading-history/123?status=read
```

**Delete a reading-history entry**

```http
DELETE /reading-history/123/your-book-id
```

## Technology stack

| Area | Technologies |
|---|---|
| Language | Python |
| API | FastAPI, Uvicorn, Pydantic |
| Frontend | Gradio |
| Data processing | pandas, NumPy |
| Machine learning | scikit-learn |
| Sparse computation | SciPy |
| Pipeline orchestration | ZenML |
| Experiment tracking | MLflow |
| Persistence | SQLite |
| Testing | pytest, HTTPX |
| Dependency management | uv |
| Containerization | Docker, Docker Compose |

## Getting started

### Prerequisites

- Python 3.11 or newer.
- [uv](https://docs.astral.sh/uv/).
- Access to the required Goodbooks datasets.
- Generated model artifacts for recommendation serving.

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

The pipeline prepares datasets, trains and evaluates recommendation models, tunes hybrid and feedback weights, and generates candidate artifacts.

### Run the application

After the required model artifacts are available:

```bash
uv run uvicorn bookloop.frontend.app:app --reload
```

The application, including its Gradio frontend, will be available at:

```text
http://127.0.0.1:8000
```

FastAPI documentation:

```text
http://127.0.0.1:8000/docs
```

### Run tests

```bash
uv run pytest -q
```

## Docker deployment

BookLoop includes a Dockerfile and Docker Compose configuration.

Build the image:

```bash
docker compose build
```

Start the application:

```bash
docker compose up -d
```

Check container status:

```bash
docker compose ps
```

View application logs:

```bash
docker compose logs -f bookloop
```

The application is exposed on port `8000`.

Open the frontend:

```text
http://localhost:8000
```

Open the API documentation:

```text
http://localhost:8000/docs
```

The Compose configuration mounts the local `artifacts` directory into the container. This preserves production model artifacts and persistent SQLite data outside the container.

Stop the application:

```bash
docker compose down
```

## Configuration

The API supports environment-based configuration for model artifacts and recommendation weights.

| Variable | Default | Description |
|---|---|---|
| `BOOKLOOP_HYBRID_ARTIFACT_DIR` | `artifacts/production/hybrid` | Hybrid recommender artifact directory |
| `BOOKLOOP_CF_WEIGHT` | `0.6` | Collaborative filtering weight |
| `BOOKLOOP_CONTENT_WEIGHT` | `0.4` | Content-based filtering weight |
| `BOOKLOOP_FEEDBACK_SCORES_PATH` | Unset | Optional feedback preference scores CSV |
| `BOOKLOOP_FEEDBACK_WEIGHT` | `0.0` | Feedback contribution weight |

For example, to test a candidate hybrid artifact using validation-selected weights:

```bash
BOOKLOOP_HYBRID_ARTIFACT_DIR=artifacts/candidates/hybrid_serving_test/adapter \
BOOKLOOP_CF_WEIGHT=0.2 \
BOOKLOOP_CONTENT_WEIGHT=0.8 \
uv run uvicorn bookloop.api.main:app --host 127.0.0.1 --port 8000
```

The API defaults to production artifacts unless explicitly configured otherwise. Candidate testing does not require modifying production model files.

## Project structure

```text
bookloop/
├── notebooks/                 # Exploration and experimentation
├── reports/                   # Research and evaluation reports
├── src/
│   └── bookloop/
│       ├── api/               # FastAPI application and endpoints
│       ├── data/              # Feedback, history, monitoring and StoryGraph
│       ├── frontend/           # Gradio frontend and application integration
│       ├── pipelines/          # ZenML training pipelines
│       ├── recommenders/       # Recommendation algorithms
│       └── training/           # Data preparation, evaluation and lifecycle
├── tests/                     # Automated tests
├── artifacts/                 # Generated models and persistent data
├── Dockerfile
├── compose.yaml
├── .dockerignore
├── runner.py                  # Training pipeline entry point
├── pyproject.toml             # Project configuration
└── uv.lock                    # Locked dependencies
```

Generated artifacts, local datasets, experiment tracking state, and private user data are kept outside version control.

## Current development status

Implemented functionality includes:

- Hybrid collaborative and content-based recommendation.
- Preference-based cold-start recommendations.
- Goodbooks data preparation and feature engineering.
- ZenML training pipeline and MLflow experiment tracking.
- Validation-based hybrid weight tuning.
- Independent test evaluation.
- Recommendation ranking, diversity, novelty, and coverage metrics.
- Candidate artifact generation and SHA-256 integrity manifests.
- Goodbooks v2 candidate recommender and artifact-loading validation.
- FastAPI recommendation endpoints.
- Configurable API model paths and recommendation weights.
- StoryGraph matching and recommendation integration.
- Private user-specific StoryGraph catalogue expansion.
- SQLite recommendation feedback collection.
- Feedback dataset preparation and label processing.
- Feedback evaluation and retraining eligibility checks.
- Conditional feedback classifier training and evaluation.
- Feedback candidate artifact generation and event checkpointing.
- Optional feedback-score integration into hybrid recommendations.
- Candidate-versus-production evaluation.
- Versioned production model storage, explicit promotion, and rollback.
- Production request and feedback monitoring with CLI reporting.
- Independent per-user reading history with separate SQLite persistence.
- Reading-history CRUD API endpoints and recommendation exclusions.
- User isolation for reading-history records and recommendations.
- Gradio frontend integrated with FastAPI.
- Docker image and Docker Compose deployment.
- Automated tests covering API, recommenders, training, feedback, reading history, monitoring, and artifact validation.

### Known limitations

- Feedback personalization currently uses aggregate book-level preference scores rather than individualized user-level feedback models.
- Feedback scoring is optional and disabled by default because it did not improve validation NDCG@10 in the latest evaluation.
- StoryGraph books without shared catalogue features rely on title/author representations, which provide more limited recommendations.
- Monitoring behaviour-change indicators are heuristic operational signals, not statistically calibrated model-drift detection.

## Privacy and data handling

- StoryGraph exports and user-specific reading data remain separate from shared training datasets.
- Private StoryGraph books are not automatically added to the shared catalogue.
- Recommendation feedback and independent reading history are separate data sources.
- Reading events are not automatically converted into positive training labels.
- Feedback classifier training uses aggregate book-level preference information.
- Reading-history records are stored separately and scoped to individual users.
- Monitoring avoids storing raw request payloads or user identifiers as monitoring dimensions.
- Local datasets, generated artifacts, and private user information are excluded from version control.

---

**BookLoop** — a personalized book recommendation system built with an end-to-end MLOps workflow.