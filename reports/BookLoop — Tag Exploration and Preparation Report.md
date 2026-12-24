# BookLoop — Tag Exploration and Preparation Report

**Date:** December 22, 2026  
**Dataset:** Goodbooks-10k  
**Stage:** Data exploration and preprocessing

## 1. Objective

The objective of this stage was to investigate the Goodbooks-10k tag data and determine whether it could provide useful book metadata for BookLoop's content-based recommendation system.

Goodreads tags contain potentially valuable information about genres, themes, audiences, subjects, and book characteristics. However, they also include reading statuses, personal shelves, ratings, ownership labels, and other information that should not automatically become recommendation features.

The goal was therefore to inspect, clean, and narrow the tag data without prematurely discarding useful information.

## 2. Dataset Overview

The Goodbooks dataset contains the following relevant files:

| File | Purpose | Shape |
|---|---|---:|
| `books.csv` | Book metadata | 10,000 × 23 |
| `ratings.csv` | User-book ratings | 981,756 × 3 |
| `book_tags.csv` | Book-tag relationships | 999,912 × 3 |
| `tags.csv` | Tag ID-to-name mapping | 34,252 × 2 |
| `to_read.csv` | User reading lists | 912,705 × 2 |

Two different book identifiers are important:

- `books.id` joins with `ratings.book_id` and `to_read.book_id`.
- `books.book_id` joins with `book_tags.goodreads_book_id`.

These identifiers must not be mixed when joining the datasets.

## 3. Tag Data Inspection

Initial inspection established:

- 34,252 unique tags.
- 999,912 original book-tag rows.
- 10,000 books represented.
- 999,904 unique book-tag relationships.
- No unmatched tag IDs.
- No unmatched Goodreads book IDs.
- No duplicate IDs in the tag lookup table.

Each book had between 56 and 100 distinct tags. The median was 100, suggesting that the dataset likely contains a limited selection of the most prominent tags per book.

The `count` column represents the number of users associated with a particular tag-book relationship. Its distribution was heavily right-skewed:

| Statistic | Count |
|---|---:|
| Mean | 208.87 |
| Median | 15 |
| 75th percentile | 40 |
| 90th percentile | 124 |
| 95th percentile | 282 |
| 99th percentile | 2,165 |
| Maximum | 596,234 |

This demonstrated why the mean alone would be a poor representation of typical tag frequency.

## 4. Cleaning Book-Tag Relationships

The original data contained eight duplicated book-tag pairs, producing eight excess rows.

There were also six relationships with negative counts:

- Five associated with Goodreads book ID `18607805`.
- One associated with Goodreads book ID `22931009`.

The following cleaning procedure was applied:

1. Remove relationships with negative counts.
2. Group by `goodreads_book_id` and `tag_id`.
3. Retain the maximum count for repeated relationships.

The maximum was retained rather than summing duplicate counts, since summation could artificially inflate the number of users associated with a tag.

**Cleaning results:**

| Metric | Result |
|---|---:|
| Original rows | 999,912 |
| Cleaned rows | 999,898 |
| Rows removed | 14 |
| Remaining duplicate pairs | 0 |
| Remaining negative counts | 0 |

The resulting dataframe is named `clean_book_tags`.

## 5. Identifying Non-Descriptive Tags

The tag vocabulary contains several types of information that should not all be treated as book content.

An initial exclusion list was created for:

- Reading statuses: `to-read`, `currently-reading`, `abandoned`, `dnf`.
- Personal ratings and favorites.
- Ownership and library shelves.
- Purchase and wish lists.
- E-book and audiobook platform or format labels.
- Generic and non-descriptive labels.
- Reading-year and reading-challenge labels.

A targeted activity-tag detection function was also introduced to catch patterns such as:

- `read-2015`
- `read2014`
- `read_2016`

Additional patterns were identified during inspection, including `2015-reads`, `2016-books`, `2015-reading-challenge`, and `to-reread`.

The filtering deliberately avoids excluding every tag containing the word `read`. Some tags, such as `read-in-english`, may describe language or reading context rather than a user's reading status.

The resulting candidate vocabulary was stored in `feature_tags`.

## 6. Frequency Filtering

After semantic exclusions, the candidate vocabulary contained 34,168 tags.

The distribution showed that many tags were used very infrequently:

| Metric | Result |
|---|---:|
| Candidate tags | 34,168 |
| Tags with fewer than 10 assignments | 16,830 |
| Tags with fewer than 50 assignments | 25,441 |
| Tags with fewer than 100 assignments | 27,813 |
| Tags with at least 100 assignments | 6,355 |

A threshold of 100 assignments was selected for an initial experiment.

This reduced the vocabulary from 34,168 to 6,355 tags.

This threshold is experimental, not a permanent rule. It may be adjusted after evaluating recommendation quality.

## 7. Book Coverage After Frequency Filtering

After filtering the relationships using the retained tag IDs, all 10,000 books remained represented.

The retained tags per book were:

| Statistic | Tags per book |
|---|---:|
| Mean | 66.30 |
| Standard deviation | 7.34 |
| Minimum | 12 |
| 10th percentile | 58 |
| 25th percentile | 62 |
| Median | 66 |
| 75th percentile | 71 |
| 90th percentile | 75 |
| Maximum | 91 |

The minimum coverage of 12 showed that some books have substantially fewer commonly used tags than others.

An inspection of the least-tagged books revealed that some were niche or instructional publications. For example, *Kindle User's Guide* had only 12 retained tags.

This demonstrated that frequency filtering alone does not guarantee meaningful metadata. A tag can be popular but irrelevant to book content, while a useful niche descriptor can be relatively uncommon.

**Decision:** Keep the books in the dataset. Do not remove books solely because they have fewer retained tags.

## 8. Manual Tag Vocabulary Exploration

The 500 most frequently assigned candidate tags were inspected in batches of 100.

This revealed several broad categories:

- Genres and subgenres.
- Themes and narrative elements.
- Historical periods and settings.
- Intended audiences.
- Subjects and academic topics.
- Literary forms and formats.
- Representation-related descriptors.
- Awards and publication characteristics.
- Author, series, and franchise metadata.
- Reading statuses, personal shelves, and user reactions.

Examples of potentially useful descriptive tags included:

- Genres: `fantasy`, `mystery`, `horror`, `romance`, `thriller`.
- Subgenres: `urban-fantasy`, `space-opera`, `cyberpunk`, `magical-realism`.
- Themes: `time-travel`, `dragons`, `friendship`, `mythology`.
- Subjects: `history`, `psychology`, `science`, `economics`.
- Audiences: `young-adult`, `middle-grade`, `children`.
- Literary forms: `poetry`, `plays`, `short-stories`, `graphic-novels`.

The inspection also exposed inconsistencies and synonyms:

- `sci-fi`, `scifi`, and `science-fiction`.
- `ya` and `young-adult`.
- `nonfiction` and `non-fiction`.
- `vampire` and `vampires`.
- `chicklit` and `chick-lit`.

However, not every similar-looking tag should automatically be merged. For example, `post-apocalyptic` and `dystopian` can describe different concepts, while `fairy-tale` and `fairies` are not interchangeable.

Ambiguous tags such as `sf`, `pnr`, `epic`, `general`, and `realistic` require further review before classification.

## 9. Decisions Made

The following decisions were made during this stage:

1. Use Goodbooks-10k as the primary dataset for BookLoop.
2. Preserve the original dataframes and create cleaned copies.
3. Aggregate duplicate user-book ratings using their arithmetic mean.
4. Remove negative tag counts and consolidate duplicate book-tag relationships.
5. Exclude obvious reading-status, personal-shelf, and rating tags from general book-content features.
6. Apply a provisional minimum tag frequency of 100 assignments.
7. Retain all 10,000 books despite differences in tag coverage.
8. Manually classify and normalize tags before using them as model features.
9. Preserve original tag names so that normalization decisions remain reversible.

## 10. Current Data Preparation State

| Data component | Status |
|---|---|
| Goodbooks dataset selection | Complete |
| Book metadata inspection | Complete |
| Rating duplicate investigation | Complete |
| Rating duplicate aggregation | Complete |
| Tag relationship inspection | Complete |
| Negative tag count removal | Complete |
| Duplicate book-tag cleanup | Complete |
| Initial semantic exclusions | Complete |
| Frequency filtering experiment | Complete |
| Per-book tag coverage inspection | Complete |
| Top 500 tag vocabulary review | Complete |
| Manual classification mapping | Pending |
| Canonical tag normalization | Pending |
| Final content-feature dataset | Pending |

## 11. Next Steps

The next stage is to create a first-pass tag classification mapping.

The mapping will contain:

| Column | Purpose |
|---|---|
| `original_tag` | Original Goodreads tag name |
| `canonical_tag` | Normalized tag name, where applicable |
| `category` | Genre, theme, subject, audience, etc. |
| `exclude` | Whether the tag is excluded from initial content features |

The mapping should preserve the original vocabulary and make normalization reversible.

Unknown tags will remain unmapped or pending review rather than being assigned arbitrary meanings.

Once the initial mapping is ready, it can be applied to the cleaned book-tag relationships to construct the book content-feature dataset.

Afterward, the project can proceed to popularity-based recommendations, content-based filtering, collaborative filtering, hybrid recommendations, and evaluation.

---

**Stage conclusion**

This stage established that Goodbooks-10k provides a useful tag-based metadata source for BookLoop, but its raw tag vocabulary is noisy and inconsistent. Cleaning and frequency filtering reduced the data, while manual semantic classification was identified as the next necessary step.

The project has not yet trained a recommendation model. The work so far has focused on understanding and preparing the data that those models will use.