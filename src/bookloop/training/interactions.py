
import numpy as np
from scipy.sparse import csr_matrix


def prepare_interactions(books_model, ratings_model, train_ratings):
    # Use explicit maps rather than assuming IDs are zero-based or contiguous.
    book_ids = np.sort(books_model.book_id.unique())
    user_ids = np.sort(ratings_model.user_id.unique())

    book_to_idx = {
        int(value): i for i, value in enumerate(book_ids)
    }
    user_to_idx = {
        int(value): i for i, value in enumerate(user_ids)
    }

    def encode_interactions(frame, value_column="rating"):
        rows = frame["user_id"].map(user_to_idx).to_numpy(dtype=np.int32)
        cols = frame["book_id"].map(book_to_idx).to_numpy(dtype=np.int32)
        values = frame[value_column].to_numpy(dtype=np.float32)

        return csr_matrix(
            (values, (rows, cols)),
            shape=(len(user_ids), len(book_ids)),
            dtype=np.float32,
        )

    # Positive preference strength: ratings above 3 contribute.
    # Ratings 1–3 do not create positive recommendation evidence.
    train_positive = train_ratings.copy()
    train_positive["preference"] = np.maximum(
        train_positive["rating"].to_numpy() - 3.0,
        0.0,
    ).astype("float32")

    positive_train = train_positive[
        train_positive.preference > 0
    ].copy()

    user_item = encode_interactions(
        positive_train,
        "preference",
    )

    return {
        "book_ids": book_ids,
        "user_ids": user_ids,
        "book_to_idx": book_to_idx,
        "user_to_idx": user_to_idx,
        "train_positive": train_positive,
        "positive_train": positive_train,
        "user_item": user_item,
    }
