
from zenml import pipeline, step

import pandas as pd

from bookloop.training.data import prepare_hybrid_splits


@step(experiment_tracker="bookloop_mlflow")
def prepare_data() -> dict[str, pd.DataFrame]:
    """Prepare BookLoop hybrid training and validation datasets."""

    splits = prepare_hybrid_splits(
        "data/processed/bookloop_data/clean_ratings.parquet"
    )

    for name, df in splits.items():
        print(f"{name}: {df.shape}")

    return splits


@pipeline(name="bookloop_hybrid_training")
def hybrid_training_pipeline():
    prepare_data()
