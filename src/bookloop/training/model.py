
import time

import numpy as np
from scipy.sparse import csr_matrix
from sklearn.metrics.pairwise import cosine_similarity
from sklearn.preprocessing import normalize


def build_item_similarity(
    user_item: csr_matrix,
    item_cf_neighbors: int = 100,
    block_size: int = 128,
) -> csr_matrix:
    """Build top-K item-item cosine similarity from training interactions."""

    item_user = normalize(
        user_item.T.tocsr(),
        norm="l2",
        axis=1,
        copy=True,
    )

    n_items = item_user.shape[0]
    sim_rows, sim_cols, sim_values = [], [], []

    started = time.time()

    for start in range(0, n_items, block_size):
        stop = min(start + block_size, n_items)

        similarity_block = cosine_similarity(
            item_user[start:stop],
            item_user,
            dense_output=False,
        ).tocsr()

        for local_row in range(stop - start):
            global_row = start + local_row

            row_start, row_end = (
                similarity_block.indptr[
                    local_row:local_row + 2
                ]
            )

            cols = similarity_block.indices[row_start:row_end]
            vals = similarity_block.data[row_start:row_end]

            keep = cols != global_row
            cols, vals = cols[keep], vals[keep]

            if len(vals) == 0:
                continue

            if len(vals) > item_cf_neighbors:
                chosen = np.argpartition(
                    vals,
                    -item_cf_neighbors,
                )[-item_cf_neighbors:]

                cols, vals = cols[chosen], vals[chosen]

            order = np.argsort(vals)[::-1]
            cols, vals = cols[order], vals[order]

            sim_rows.extend([global_row] * len(cols))
            sim_cols.extend(cols.tolist())
            sim_values.extend(
                vals.astype(np.float32).tolist()
            )

        if start == 0 or stop == n_items or stop % 1024 == 0:
            print(f"Processed items {stop:,}/{n_items:,}")

    item_similarity = csr_matrix(
        (
            np.asarray(sim_values, dtype=np.float32),
            (
                np.asarray(sim_rows, dtype=np.int32),
                np.asarray(sim_cols, dtype=np.int32),
            ),
        ),
        shape=(n_items, n_items),
        dtype=np.float32,
    )

    print(
        "Item similarity:",
        item_similarity.shape,
        "nnz:",
        item_similarity.nnz,
    )
    print(f"Training time: {(time.time() - started) / 60:.2f} minutes")

    return item_similarity
