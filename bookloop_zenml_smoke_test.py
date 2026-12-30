from zenml import pipeline, step


@step(experiment_tracker="bookloop_mlflow", enable_cache=False)
def smoke_step() -> str:
    message = "BookLoop ZenML + MLflow integration works!"
    print(message)
    return message


@pipeline(name="bookloop_zenml_smoke_test")
def smoke_pipeline():
    smoke_step()


if __name__ == "__main__":
    smoke_pipeline()
