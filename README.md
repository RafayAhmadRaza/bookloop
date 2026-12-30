# BookLoop

**A hybrid book recommendation system with collaborative filtering, content-based recommendation, cold-start support, and an end-to-end MLOps training and model lifecycle pipeline.**

BookLoop combines user-item interaction patterns with book content features to generate personalized recommendations. It also supports preference-based recommendations for new users, StoryGraph integration, recommendation feedback collection, independent reading history, feedback-driven candidate training, and experiment tracking.

The project emphasizes reproducible training, independent evaluation, artifact integrity, controlled model promotion and rollback, production monitoring, and separation between candidate and production models.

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
        ReadingHistory["Reading History"]
    end

    subgraph Models["Recommendation Models"]
        CF["Item-Based Collaborative Filtering"]
        Content["TF-IDF Content-Based Filtering"]
        Weighted["Weighted Hybrid Scoring"]
        FeedbackScores["Optional Feedback Preference Scores"]
    end

    subgraph Storage["Local Storage"]
        Production["Versioned Production Models"]
        Candidate["Candidate Model Artifacts"]
        SGData["StoryGraph Mapping"]
        FeedbackDB[("SQLite Feedback Database")]
        HistoryDB[("SQLite Reading History Database")]
        MonitoringDB[("SQLite Monitoring Database")]
    end

    User --> Routes
    Routes --> Hybrid
    Routes --> ColdStart
    Routes --> StoryGraph
    Routes --> Feedback
    Routes --> ReadingHistory

    Hybrid --> CF
    Hybrid --> Content
    CF --> Weighted
    Content --> Weighted
    FeedbackScores --> Weighted

    Production --> Hybrid
    Candidate --> ColdStart
    SGData --> StoryGraph
    Feedback --> FeedbackDB
    ReadingHistory --> HistoryDB
    Routes -.-> MonitoringDB

    Hybrid --> Routes
    ColdStart --> Routes
    StoryGraph --> Routes
    Feedback --> Routes
    ReadingHistory --> Routes
    Routes --> User
```

### ML training pipeline

The training workflow is orchestrated with ZenML, while MLflow tracks experiments, parameters, and evaluation metrics.

```mermaid
flowchart TD
    A["Goodbooks Dataset"] --> B["Data Preparation"]
    B --> C["Interaction Preparation"]
    B --> D["Tag Feature Engineering"]

    C --> E["User-Item Matrix"]
    D --> F["Content Features"]
    C --> G["Item Similarity Model"]
    E --> G

    E --> H["Validation Data"]
    F --> I["Model Evaluation"]
    G --> I
    H --> I

    I --> J["Baseline and Model Evaluation"]
    J --> K["Hybrid Weight Tuning"]
    K --> L["Feedback Weight Tuning"]
    L --> M["Independent Test Evaluation"]
    M --> N["Candidate Artifact Generation"]
    N --> O["Artifact Manifest and Integrity Validation"]

    P["Stored User Feedback"] --> Q["Feedback Dataset Preparation"]
    Q --> R["Feedback Evaluation"]
    R --> S{"Eligible Feedback?"}
    S -->|Yes| T["Train Feedback Classifier"]
    T --> U["Evaluate Classifier"]
    U --> V{"Candidate Accepted?"}
    V -->|Yes| W["Save Feedback Candidate"]
    V -->|No| X["Reject Candidate"]
    W --> Y["Checkpoint Processed Events"]

    S -->|No| Z["Continue Without Feedback Candidate"]

    AA["ZenML Orchestration"] -.-> B
    AA -.-> J
    AA -.-> N
    AA -.-> Q
    AA -.-> T

    AB["MLflow Tracking"] -.-> J
    AB -.-> K
    AB -.-> L
    AB -.-> M
    AB -.-> U
```

The pipeline separates validation-based model selection from independent test evaluation. It saves candidate artifacts rather than automatically replacing the production model.

## Recommendation approaches

### 1. Hybrid recommendations

For users with known interaction histories, BookLoop combines:

- **Item-based collaborative filtering:** Uses user-item interactions and item-item similarity to identify books related to previously interacted-with books.
- **Content-based filtering:** Uses TF-IDF book representations and user content profiles to identify books with relevant features.
- **Weighted hybrid scoring:** Combines collaborative and content-based scores using configurable weights.
- **Optional feedback scoring:** Incorporates aggregate preference scores from a separately trained feedback classifier.
- **Reading-history exclusions:** Excludes books recorded as read or currently being read by the requesting user.

The default serving weights are:

| Component | Default weight |
|---|---:|
| Collaborative filtering | 0.60 |
| Content-based filtering | 0.40 |
| Feedback scoring | 0.00 |

The training pipeline evaluates alternative collaborative/content weights using validation data. It also tunes the feedback contribution independently.

In the latest Goodbooks evaluation, validation selected collaborative filtering at 0.20, content-based filtering at 0.80, and feedback scoring at 0.00. The feedback contribution was disabled because nonzero weights did not improve validation NDCG@10.

These validation-selected values are configurable and are not automatically applied to production.

Previously interacted-with books and books in the user's independent reading history are excluded from recommendations.

### 2. Cold-start recommendations

Users without an existing interaction history can receive recommendations by selecting content preferences.

BookLoop maps questionnaire preference categories to available content features and constructs a preference vector. Books are ranked using their TF-IDF similarity to that vector.
### 3. StoryGraph integration

BookLoop supports importing StoryGraph reading exports and generating recommendations from individual users' reading preferences.

The integration:

- Matches imported books against the shared Goodbooks catalogue using ISBN, title, and author information.
- Preserves matched, ambiguous, and unmatched records.
- Maintains persistent, user-specific StoryGraph imports in SQLite.
- Builds personalized profiles using available Goodbooks content features and title/author text features.
- Uses unmatched and ambiguous books from a user's To-Read list as private recommendation candidates.
- Supports preference signals from StoryGraph ratings and user-specific recommendation feedback.
- Generates recommendations from both shared Goodbooks books and eligible private StoryGraph books.
- Uses stable private book identifiers so feedback remains associated with books even when CSV row ordering changes.
- Supports direct CSV uploads through the API.

Private StoryGraph books are not automatically added to the shared catalogue or shared training datasets. Each user's imported catalogue and preference profile remain logically isolated.

Title/author-based representations provide a fallback for books without shared catalogue features. Their recommendations are consequently more limited than recommendations based on richer metadata.
## Feedback collection and learning

BookLoop records feedback against recommendation batches.

### Supported feedback types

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

### Feedback-driven training

BookLoop includes a feedback-driven candidate training workflow.

The workflow:

1. Retrieves previously unprocessed feedback events.
2. Separates preference feedback from reading-history events.
3. Converts `like` into a positive preference label.
4. Converts `dislike` and `not_interested` into negative preference labels.
5. Aggregates feedback at the book level.
6. Trains a weighted logistic regression classifier using Goodbooks v2 TF-IDF features.
7. Evaluates the classifier against a held-out book-level split.
8. Saves an accepted classifier as a candidate artifact.
9. Checkpoints processed feedback events to prevent repeated processing.

The feedback eligibility checks require sufficient positive and negative feedback before training. The default thresholds are 100 preference events in total, at least 20 positive events, and at least 20 negative events.

The classifier generates aggregate book preference scores. These are not individual user preference models or personalized user embeddings.

The feedback classifier uses a separate Goodbooks v2 feature space. Its scores are aligned with the hybrid recommender catalogue through book IDs rather than mixing incompatible TF-IDF matrices.

### Feedback recommendation evaluation

BookLoop also evaluates whether feedback scores improve recommendation quality.

The evaluation workflow:

- Trains feedback classifiers using training data only.
- Uses validation data to select the feedback contribution.
- Compares baseline and feedback-enhanced hybrid recommendations.
- Evaluates ranking metrics, including NDCG@10, Recall@10, Precision@10, and Hit Rate.
- Measures recommendation diversity, novelty, and catalogue coverage.
- Uses independent test data for final evaluation.

Feedback scoring is optional and disabled by default. Candidate feedback models do not automatically become production models.

**Important:** Reading a book is not automatically interpreted as a positive preference. Reading history and recommendation feedback remain separate data sources.

## Independent reading history

BookLoop provides a separate reading-history system for tracking books associated with individual users.

Reading history is persisted in its own SQLite database, independently of recommendation feedback.

Supported statuses:

| Status | Meaning |
|---|---|
| `read` | The user has completed the book |
| `currently_reading` | The user is currently reading the book |

Each entry can also store optional start and completion dates, along with creation and update timestamps.

The reading-history functionality supports:

- Adding reading-history entries.
- Updating an existing entry.
- Retrieving a user's history.
- Filtering entries by status.
- Deleting entries.
- Keeping records isolated between users.

Both completed and currently-reading books are excluded from that user's hybrid recommendations.

Reading history does not create feedback events, generate positive training labels, or automatically contribute to shared training datasets.

The separation between reading history and feedback prevents the system from interpreting the act of reading a book as an endorsement.

## Training and experiment tracking

The training pipeline uses:

- **ZenML** for pipeline orchestration.
- **MLflow** for experiment tracking.
- **scikit-learn** for TF-IDF, feature processing, and classifier training.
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
8. Feedback weight tuning.
9. Independent test evaluation.
10. Feedback eligibility checks and conditional classifier training.
11. Candidate artifact generation.
12. Artifact manifest generation and integrity validation.

### Evaluation metrics

BookLoop evaluates recommendation quality using ranking metrics such as:

- Precision@K
- Recall@K
- NDCG@K
- Hit Rate

It also evaluates recommendation diversity and catalogue exposure using:

- Unique author ratio
- Author concentration (Herfindahl-Hirschman Index)
- Intra-list similarity
- Popularity novelty
- Catalogue coverage

Feedback classifier evaluation includes accuracy, precision, recall, F1, ROC-AUC, and comparison against a majority-class baseline.

## Candidate artifacts and reproducibility

Training outputs are saved as candidate artifacts rather than automatically overwriting production models.

Candidate artifact validation includes:

- Metadata and catalogue alignment checks.
- Matrix shape and feature consistency checks.
- Recommendation output validation.
- SHA-256 file checksums.
- Missing, corrupted, and unexpected file detection.
- Candidate/production directory separation.

Each validated candidate receives an `artifact_manifest.json` containing file paths, sizes, and SHA-256 checksums.

The manifest allows artifact integrity to be checked after saving or transferring a candidate.

The manifest is an integrity check, not a digital signature or proof of artifact authenticity.

## Model lifecycle

BookLoop separates candidate model evaluation from production deployment.

The model lifecycle supports:

- Candidate-versus-production evaluation.
- Versioned production model storage.
- Explicit candidate promotion.
- Production model rollback.
- Artifact integrity validation during lifecycle operations.
- Inspection of available production model versions.

Promotion is an explicit operation rather than an automatic consequence of training. Previous production versions are retained so that a model can be rolled back.

### Model lifecycle CLI

Inspect the current production model:

```bash
uv run bookloop model status
```

List available production versions:

```bash
uv run bookloop model versions
```

Promote a candidate:

```bash
uv run bookloop model promote
```

Roll back to a previous production version:

```bash
uv run bookloop model rollback
```

The promotion and rollback commands use the project's model lifecycle configuration and validation logic. Consult the CLI command options for candidate-specific arguments.

## Production monitoring

BookLoop includes operational monitoring for API requests and recommendation feedback.

Request metrics include:

- Request counts.
- Successful and unsuccessful responses.
- Client and server error rates.
- Average, median, and p95 request latency.
- Endpoint, HTTP method, and status-code breakdowns.
- Daily request metrics.

Feedback monitoring includes aggregate feedback counts and breakdowns by feedback type, source, model version, and date.

A heuristic behaviour-change detector compares recent activity with an earlier observation period. It can flag notable changes in request volume, feedback volume, error rate, latency, and feedback-type distribution.

Monitoring is stored in a separate SQLite database. It does not use raw request payloads or user identifiers as monitoring dimensions.

Monitoring failures are designed not to interrupt normal API request handling.

The monitoring report is available through the CLI:

```bash
uv run bookloop monitoring report
```

Monitoring indicators are operational and feedback-based proxies. They should not be interpreted as direct measurements of recommendation ranking quality or statistically calibrated drift detection. Offline recommendation evaluation remains the primary method for assessing model quality.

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
| POST | `/reading-history/{user_id}` | Add or update a reading-history entry |
| GET | `/reading-history/{user_id}` | Retrieve reading history, optionally filtered by status |
| DELETE | `/reading-history/{user_id}/{book_id}` | Delete a reading-history entry |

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

**Add a reading-history entry**

```http
POST /reading-history/123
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

### API configuration

The API supports environment-based configuration for model artifacts and recommendation weights.

| Variable | Default | Description |
|---|---|---|
| `BOOKLOOP_HYBRID_ARTIFACT_DIR` | `artifacts/production/hybrid` | Hybrid recommender artifact directory |
| `BOOKLOOP_CF_WEIGHT` | `0.6` | Collaborative filtering weight |
| `BOOKLOOP_CONTENT_WEIGHT` | `0.4` | Content-based filtering weight |
| `BOOKLOOP_FEEDBACK_SCORES_PATH` | Unset | Optional feedback preference scores CSV |
| `BOOKLOOP_FEEDBACK_WEIGHT` | `0.0` | Feedback contribution weight |

For example, to serve a candidate hybrid artifact using validation-selected weights:

```bash
BOOKLOOP_HYBRID_ARTIFACT_DIR=artifacts/candidates/hybrid_serving_test/adapter \
BOOKLOOP_CF_WEIGHT=0.2 \
BOOKLOOP_CONTENT_WEIGHT=0.8 \
uv run uvicorn bookloop.api.main:app --host 127.0.0.1 --port 8000
```

The API defaults to production artifacts unless explicitly configured otherwise. Candidate testing does not require modifying production model files.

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
| Persistence | SQLite |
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

The pipeline prepares the datasets, trains and evaluates recommendation models, tunes hybrid and feedback weights, and saves candidate artifacts.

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
│       ├── data/              # Feedback, reading history, monitoring and StoryGraph data
│       ├── pipelines/         # ZenML training pipelines
│       ├── recommenders/      # Recommendation algorithms
│       └── training/          # Data preparation, evaluation and model lifecycle
├── tests/                     # Automated tests
├── runner.py                  # Training pipeline entry point
├── pyproject.toml             # Project configuration
└── uv.lock                    # Locked dependencies
```

Generated artifacts, local datasets, experiment tracking state, and private user data are kept outside version control.

## Current development status

### Implemented

- Hybrid collaborative and content-based recommendation.
- Preference-based cold-start recommendation.
- Goodbooks data preparation and feature engineering.
- ZenML training pipeline.
- MLflow experiment tracking.
- Validation-based hybrid weight tuning.
- Independent test evaluation.
- Recommendation ranking, diversity, novelty, and coverage metrics.
- Candidate model artifact generation.
- SHA-256 artifact manifests and integrity verification.
- Goodbooks v2 candidate recommender and artifact-loading validation.
- FastAPI recommendation endpoints.
- Configurable API model artifact paths and recommendation weights.
- StoryGraph matching and recommendation integration.
- SQLite recommendation feedback collection.
- Feedback dataset preparation and label processing.
- Feedback evaluation and retraining eligibility checks.
- Conditional feedback classifier training and evaluation.
- Feedback candidate artifact generation and event checkpointing.
- Optional feedback-score integration into hybrid recommendations.
- Feedback-weight validation and recommendation evaluation.
- Candidate-versus-production evaluation.
- Versioned production model storage, explicit model promotion, and rollback.
- Production request and feedback monitoring with CLI reporting.
- Independent per-user reading history with separate SQLite persistence.
- Reading-history CRUD API endpoints.
- Reading-history-based recommendation exclusions.
- User isolation for reading-history records and recommendations.
- Automated tests covering API, recommenders, training, feedback, reading history, monitoring, and artifact validation.

### Planned

- Individualized user-level feedback personalization rather than aggregate book-level preference scores.
- Private user-specific StoryGraph catalogue expansion for books missing from the shared catalogue.
- Gradio frontend for recommendation discovery and user interaction.
- Demo-specific functionality and Gradio/FastAPI integration.
- Free hosting and public demo deployment.
- Portfolio presentation and final project polish.
- Dockerization and final release packaging.

## Privacy and data handling

StoryGraph exports and user-specific reading data remain separate from shared training datasets unless explicit consent is provided.

Recommendation feedback and independent reading history are treated as different data sources.

Feedback classifier training uses aggregate book-level preference information. It does not turn reading events into positive ratings automatically.

Reading-history records are stored separately and scoped to individual users. They are used to improve recommendation exclusions without automatically entering shared model-training datasets.

Monitoring stores aggregate operational information and avoids using raw request payloads or user identifiers as monitoring dimensions.

Local datasets, generated artifacts, and private user information are excluded from version control.

---

**BookLoop** — an evolving recommendation system and MLOps engineering project.