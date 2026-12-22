# Dataset Comparison and Selection

**Project:** BookLoop – Personal Book Recommendation System  
**Stage:** Data Collection and Preparation  
**Status:** Goodbooks-10k selected

---

## 1. Objective

The purpose of this investigation was to evaluate publicly available book recommendation datasets and select a suitable dataset for developing BookLoop.

Two datasets were considered:

1. Book-Crossing Recommendation Dataset
2. Goodbooks-10k Dataset

The evaluation focused on dataset size, interaction volume, data quality, user activity, sparsity, metadata availability, and suitability for different recommendation algorithms.

The goal was not necessarily to select the largest dataset, but to identify the dataset that offered the best balance between data availability, quality, and development practicality.

## 2. Datasets Investigated

### 2.1 Book-Crossing

**Source:** https://www.kaggle.com/datasets/arashnic/book-recommendation-dataset

The dataset consists of three primary CSV files:

| File | Description |
|---|---|
| Books.csv | Book metadata, including ISBN, title, author, publisher, and publication year |
| Users.csv | User identifiers, location, and age |
| Ratings.csv | User-book interactions and numerical ratings |

An important characteristic of Book-Crossing is its distinction between explicit and implicit feedback.

- Ratings from 1–10 represent explicit user ratings.
- A rating of 0 represents an interaction without an explicit numerical rating.

### 2.2 Goodbooks-10k

**Source:** https://www.kaggle.com/datasets/zygmunt/goodbooks-10k

The dataset contains several files:

| File | Description |
|---|---|
| books.csv | Book metadata and aggregate rating information |
| ratings.csv | Individual user-book ratings |
| book_tags.csv | Relationships between books and tags |
| tags.csv | Tag identifiers and names |
| to_read.csv | User reading-list interactions |
| sample_book.xml | Example book metadata in XML format |

Goodbooks provides both individual ratings and additional information that can support content-based and hybrid recommendation approaches.

## 3. Dataset Statistics

### 3.1 Initial Dataset Comparison

| Metric | Book-Crossing | Goodbooks-10k |
|---|---:|---:|
| Users | 105,283 | 53,424 |
| Books | 340,556 | 10,000 |
| Interactions | 1,149,780 | 981,756 |
| Explicit ratings | 433,671 | 981,756 |
| Implicit interactions | 716,109 | Available through reading-list data |
| Original matrix sparsity | 99.9968% | 99.8162% |

**Observation:**

Although Book-Crossing contains a considerably larger catalogue, its interaction matrix is substantially sparser.

Goodbooks provides a more concentrated collection of ratings across a smaller catalogue, making it more practical for initial recommender development.

Note: Goodbooks' `to_read.csv` contains separate reading-list interactions and should not be interpreted as part of the numerical rating count.

## 4. Rating Distribution

### 4.1 Book-Crossing

Book-Crossing uses ratings from 1–10, with 0 representing an interaction without an explicit rating.

| Rating | Interactions |
|---:|---:|
| 0 | 716,109 |
| 1 | 1,770 |
| 2 | 2,759 |
| 3 | 5,996 |
| 4 | 8,904 |
| 5 | 50,974 |
| 6 | 36,924 |
| 7 | 76,457 |
| 8 | 103,736 |
| 9 | 67,541 |
| 10 | 78,610 |

Zero-rated interactions account for approximately 62.28% of all records.

These records cannot be interpreted as negative ratings. They represent implicit feedback and need to be handled separately from explicit ratings.

### 4.2 Goodbooks-10k

Goodbooks uses a 1–5 rating scale.

The dataset contains 981,756 individual rating records, with no zero-valued ratings in the investigated interaction data.

This provides a more straightforward starting point for explicit-rating collaborative filtering.

## 5. User and Book Activity Analysis

Interaction distributions were examined to understand how frequently users rate books and how popular individual books are.

### 5.1 Book-Crossing Activity

| Metric | All interactions | Explicit only |
|---|---:|---:|
| Mean user interactions | 10.92 | 5.57 |
| Median user interactions | 1 | 1 |
| Mean book interactions | 3.38 | 2.33 |
| Median book interactions | 1 | 1 |

The median indicates that at least half of the users have only one interaction. Similarly, at least half of the books have only one recorded interaction.

This indicates a highly uneven interaction distribution.

### 5.2 Goodbooks Activity

Goodbooks contains substantially more concentrated user-book interactions.

Its initial rating dataset has:
- 53,424 unique users.
- 10,000 books.
- 981,756 ratings.

The average number of ratings per book is approximately 98.18, with a median of 100.

This provides a more suitable foundation for collaborative filtering experiments.

## 6. Interaction Filtering Experiments

To investigate how interaction thresholds affect the datasets, iterative filtering was performed.

The filtering process repeatedly removes users and books that do not satisfy the specified minimum interaction thresholds.

### 6.1 Book-Crossing

| Minimum interactions | Remaining interactions |
|---:|---:|
| 2 | 259,904 |
| 5 | 118,668 |
| 10 | 42,137 |

### 6.2 Goodbooks-10k

| Minimum interactions | Remaining interactions |
|---:|---:|
| 2 | 981,756 |
| 5 | 932,940 |
| 10 | 857,286 |

### 6.3 Findings

Book-Crossing loses a significant proportion of its interactions during iterative filtering.

At a minimum threshold of 10, only approximately 9.7% of its original explicit interactions remain.

Goodbooks retains approximately 87.3% of its original interactions under the same threshold.

This demonstrates that Goodbooks is less sensitive to interaction filtering and provides a larger retained interaction dataset for experimentation.

Filtering thresholds will ultimately be selected through recommendation performance experiments rather than assumed to improve the model automatically.

## 7. Data Quality Considerations

### Book-Crossing

Identified considerations:

- A large proportion of zero-valued interactions.
- Highly sparse user-item interactions.
- Missing book metadata.
- Potential inconsistencies in publication years and identifiers.
- Significant interaction loss during iterative filtering.

### Goodbooks-10k

Identified considerations:

- Missing ISBN and ISBN13 values.
- Missing original titles and language information.
- Repeated book titles that may represent different editions or translations.
- Duplicate user-book interaction pairs.

The initial investigation identified 2,278 duplicate user-book pairs in the ratings dataset.

These records require further investigation before removal or aggregation.

Duplicate book titles should not automatically be treated as duplicate books.

## 8. Comparative Evaluation

| Evaluation criterion | Book-Crossing | Goodbooks-10k |
|---|---|---|
| Interaction volume | High | High |
| Catalogue size | Very large | Manageable |
| Explicit rating availability | Mixed with implicit interactions | Direct numerical ratings |
| Interaction sparsity | Very high | Lower |
| Filtering data retention | Low | High |
| Additional metadata | Limited | Tags and reading lists |
| Initial preprocessing complexity | Higher | More manageable |
| Suitability for collaborative filtering experiments | Challenging | Strong |
| Suitability for hybrid recommendations | Yes | Yes |

## 9. Final Dataset Selection

**Selected dataset: Goodbooks-10k**

Goodbooks-10k was selected as the primary dataset for BookLoop.

The decision was based on the following findings:

1. It provides approximately 981,756 numerical user-book ratings.
2. Its interaction matrix is less sparse than Book-Crossing's.
3. It retains a substantially larger proportion of interactions after iterative filtering.
4. It provides additional book tags and reading-list information.
5. Its smaller catalogue makes experimentation and model development more manageable.

Book-Crossing was not selected for the initial implementation because its high sparsity, mixed feedback representation, and substantial interaction loss during filtering would introduce additional preprocessing complexity without providing a clear advantage for the project's current objectives.

It remains a potential alternative dataset for future robustness testing.

## 10. Future Considerations

The selected dataset will be used to develop and compare:

- Popularity-based recommendations.
- Content-based filtering.
- User-based collaborative filtering.
- Item-based collaborative filtering.
- Matrix factorization.
- Tag-based recommendations.
- Hybrid recommendation approaches.

The initial dataset will eventually be supplemented with personal reading interactions and book metadata imported from the user's Calibre/BookOrbit library.

This will allow BookLoop to transition from a dataset-trained recommendation model into a personalized recommendation application.

---

**Conclusion:** Goodbooks-10k provides the most practical starting point for BookLoop because it offers sufficient interaction volume, useful metadata, and better data retention during preprocessing. The selection is based on exploratory data analysis rather than dataset size alone.