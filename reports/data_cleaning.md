### Rating Data Cleaning

The original Goodbooks-10k ratings dataset contained 981,756 records.

An investigation identified 2,278 excess records belonging to repeated user-book pairs. Of the 2,209 duplicated pairs, 633 contained conflicting ratings.

Since the dataset does not provide interaction timestamps, it was not possible to determine which conflicting rating was the most recent.

Repeated ratings were therefore aggregated using their arithmetic mean, producing one rating per user-book pair.

**Results:**

| Metric | Before | After |
|---|---:|---:|
| Rating records | 981,756 | 979,478 |
| Duplicate user-book pairs | 2,209 | 0 |
| Rating range | 1–5 | 1–5 |

The cleaned dataset contains 979,478 unique user-book interactions. Aggregation also introduces fractional ratings where repeated ratings differ.

The original ratings dataframe was retained to preserve the source data.