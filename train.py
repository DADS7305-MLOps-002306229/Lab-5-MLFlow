import argparse
from importlib.util import find_spec

import mlflow
import mlflow.sklearn
from sklearn.datasets import load_iris
from sklearn.metrics import accuracy_score, confusion_matrix, f1_score
from sklearn.model_selection import train_test_split

from additional_tasks import (
    log_predictor,
    run_clustering,
    run_regression,
    save_fitted_model,
)
from models import clustering_models, make_models, regression_models


def main():
    seed = 42
    models = make_models(seed)
    clustering = clustering_models(seed)
    regression = regression_models()
    parser = argparse.ArgumentParser(description="Track Iris models in MLflow.")
    selection = parser.add_mutually_exclusive_group()
    selection.add_argument("--model", choices=[*models, *clustering, *regression, "cnn"])
    selection.add_argument("--task", choices=["classification", "clustering", "regression", "all"])
    args = parser.parse_args()

    iris = load_iris(as_frame=True)
    if args.task in ("clustering", "all") or args.model in clustering:
        for name in ([args.model] if args.model else clustering):
            run_clustering(name, clustering[name], iris)
    if args.task in ("regression", "all") or args.model in regression:
        for name in ([args.model] if args.model else regression):
            run_regression(name, regression[name], iris, seed)
    if args.task in ("clustering", "regression") or args.model in {**clustering, **regression}:
        return

    if find_spec("torch") and find_spec("skorch"):
        from models.cnn import make_cnn

        models["cnn"] = make_cnn(seed)
    elif args.model == "cnn":
        parser.error("Install CNN dependencies with python -m pip install -r requirements-cnn.txt")

    x_train, x_test, y_train, y_test = train_test_split(
        iris.data, iris.target, test_size=0.2, random_state=seed, stratify=iris.target
    )

    mlflow.set_experiment("Iris Classification")
    # Autolog estimator parameters and training metrics. Log the model once below.
    mlflow.sklearn.autolog(log_models=False, log_post_training_metrics=False)

    for name, model in models.items():
        if args.model and args.model != name:
            continue
        with mlflow.start_run(run_name=name):
            mlflow.set_tag("dataset", "iris")
            mlflow.log_params({"split_seed": seed, "test_size": 0.2})
            model.fit(x_train, y_train.to_numpy())
            if name == "cnn":
                net = model[-1]
                mlflow.log_params({"epochs": net.max_epochs, "learning_rate": net.lr})
                for epoch in net.history:
                    mlflow.log_metric("train_loss", epoch["train_loss"], step=epoch["epoch"])
            predictions = model.predict(x_test)
            accuracy = accuracy_score(y_test, predictions)
            macro_f1 = f1_score(y_test, predictions, average="macro")
            mlflow.log_metrics({"test_accuracy": accuracy, "test_f1_macro": macro_f1})
            mlflow.log_dict(
                {
                    "labels": iris.target_names.tolist(),
                    "matrix": confusion_matrix(y_test, predictions, labels=[0, 1, 2]).tolist(),
                },
                "confusion_matrix.json",
            )

            print(f"{name}: accuracy={accuracy:.3f}, macro F1={macro_f1:.3f}")
            save_fitted_model(name, model)
            log_predictor(model, x_train.head(3))


if __name__ == "__main__":
    main()
