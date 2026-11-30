from pathlib import Path

import joblib
import mlflow
import mlflow.sklearn
from mlflow.models import infer_signature
from sklearn.metrics import adjusted_rand_score, mean_absolute_error, r2_score
from sklearn.metrics import root_mean_squared_error, silhouette_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler


def save_fitted_model(name, model):
    run_id = mlflow.active_run().info.run_id
    directory = Path(__file__).resolve().parent / "artifacts" / name / run_id
    directory.mkdir(parents=True, exist_ok=True)
    path = directory / "model.joblib"
    joblib.dump(model, path)
    print(f"  Saved fitted model: {path}")


def log_predictor(model, example):
    info = mlflow.sklearn.log_model(
        model,
        name="model",
        serialization_format="cloudpickle",
        input_example=example,
        signature=infer_signature(example, model.predict(example)),
    )
    print(f"  Model URI: {info.model_uri}")


def run_clustering(name, estimator, iris):
    mlflow.set_experiment("Iris Clustering")
    with mlflow.start_run(run_name=name):
        mlflow.set_tag("dataset", "iris")
        mlflow.log_params(estimator.get_params())
        pipeline = make_pipeline(StandardScaler(), estimator)
        labels = pipeline.fit_predict(iris.data)
        assigned = labels != -1
        cluster_count = len(set(labels[assigned]))
        metrics = {
            "cluster_count": cluster_count,
            "noise_fraction": float((~assigned).mean()),
            "adjusted_rand_index": adjusted_rand_score(iris.target, labels),
        }
        if 2 <= cluster_count < assigned.sum():
            scaled = pipeline[0].transform(iris.data)
            metrics["silhouette_assigned"] = silhouette_score(scaled[assigned], labels[assigned])
        mlflow.log_metrics(metrics)
        mlflow.log_table(
            iris.data.assign(species_id=iris.target, cluster_id=labels),
            "cluster_assignments.json",
        )
        print(f"{name}: {metrics}")
        save_fitted_model(name, pipeline)
        if name == "kmeans":
            log_predictor(pipeline, iris.data.head(3))


def run_regression(name, model, iris, seed):
    target = "petal length (cm)"
    x_train, x_test, y_train, y_test = train_test_split(
        iris.data.drop(columns=target), iris.data[target], test_size=0.2, random_state=seed
    )
    mlflow.set_experiment("Iris Regression")
    with mlflow.start_run(run_name=name):
        mlflow.set_tag("dataset", "iris")
        mlflow.log_params({"target": target, "split_seed": seed, "test_size": 0.2})
        mlflow.log_params(model.get_params())
        model.fit(x_train, y_train)
        predictions = model.predict(x_test)
        metrics = {
            "test_mae": mean_absolute_error(y_test, predictions),
            "test_rmse": root_mean_squared_error(y_test, predictions),
            "test_r2": r2_score(y_test, predictions),
        }
        mlflow.log_metrics(metrics)
        print(f"{name}: {metrics}")
        save_fitted_model(name, model)
        log_predictor(model, x_train.head(3))
