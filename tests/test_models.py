"""Tests for model construction, metrics and selection."""

from __future__ import annotations

import numpy as np
import pytest

from molprop.models import (
    EvaluationResult,
    build_model,
    classification_metrics,
    evaluate_on_holdout,
    cross_validate_model,
    feature_importances,
    load_model,
    regression_metrics,
    save_model,
    select_best_model,
)
from molprop.splits import cv_splitter, make_split


class TestBuildModel:
    @pytest.mark.parametrize("name", ["ridge", "random_forest", "gradient_boosting", "baseline"])
    def test_regression_models_build(self, name: str) -> None:
        model = build_model(name, task="regression")
        assert "scaler" in model.named_steps and "estimator" in model.named_steps

    @pytest.mark.parametrize("name", ["random_forest", "gradient_boosting", "baseline"])
    def test_classification_models_build(self, name: str) -> None:
        model = build_model(name, task="classification")
        assert hasattr(model.named_steps["estimator"], "predict_proba")

    def test_unknown_model_raises(self) -> None:
        with pytest.raises(ValueError, match="Unknown model"):
            build_model("neural-net-of-the-future")

    def test_unknown_task_raises(self) -> None:
        with pytest.raises(ValueError, match="Unknown task"):
            build_model("ridge", task="clustering")

    def test_same_seed_gives_identical_predictions(self, modelling_frame) -> None:
        X = modelling_frame[["mol_weight", "clogp", "tpsa"]].to_numpy(dtype=float)
        y = modelling_frame["p_activity"].to_numpy(dtype=float)
        first = build_model("random_forest", seed=11).fit(X, y).predict(X)
        second = build_model("random_forest", seed=11).fit(X, y).predict(X)
        np.testing.assert_allclose(first, second)


class TestMetrics:
    def test_perfect_regression_predictions(self) -> None:
        y = np.array([5.0, 6.0, 7.0, 8.0])
        metrics = regression_metrics(y, y)
        assert metrics["rmse"] == pytest.approx(0.0)
        assert metrics["mae"] == pytest.approx(0.0)
        assert metrics["r2"] == pytest.approx(1.0)
        assert metrics["spearman"] == pytest.approx(1.0)

    def test_rmse_matches_hand_calculation(self) -> None:
        y_true = np.array([1.0, 2.0, 3.0])
        y_pred = np.array([2.0, 2.0, 2.0])
        # Errors: -1, 0, +1 -> RMSE = sqrt(2/3)
        assert regression_metrics(y_true, y_pred)["rmse"] == pytest.approx(
            np.sqrt(2.0 / 3.0)
        )

    def test_spearman_detects_monotonic_ranking(self) -> None:
        y_true = np.array([1.0, 2.0, 3.0, 4.0])
        # Wrong scale, right order: R2 is poor but the ranking is perfect.
        y_pred = np.array([10.0, 20.0, 30.0, 40.0])
        metrics = regression_metrics(y_true, y_pred)
        assert metrics["spearman"] == pytest.approx(1.0)
        assert metrics["rmse"] > 1.0

    def test_perfect_classification(self) -> None:
        y = np.array([0, 0, 1, 1])
        metrics = classification_metrics(y, y, y.astype(float))
        assert metrics["accuracy"] == pytest.approx(1.0)
        assert metrics["f1"] == pytest.approx(1.0)
        assert metrics["roc_auc"] == pytest.approx(1.0)

    def test_single_class_omits_roc_auc(self) -> None:
        y = np.array([1, 1, 1])
        metrics = classification_metrics(y, y, np.array([0.9, 0.8, 0.7]))
        assert "roc_auc" not in metrics


class TestModelSelection:
    def test_lower_rmse_wins(self) -> None:
        results = [
            EvaluationResult("a", "regression", {"rmse": 0.9}),
            EvaluationResult("b", "regression", {"rmse": 0.4}),
            EvaluationResult("c", "regression", {"rmse": 1.2}),
        ]
        assert select_best_model(results, "rmse").model_name == "b"

    def test_higher_r2_wins(self) -> None:
        results = [
            EvaluationResult("a", "regression", {"r2": 0.3}),
            EvaluationResult("b", "regression", {"r2": 0.8}),
        ]
        assert select_best_model(results, "r2").model_name == "b"

    def test_higher_roc_auc_wins(self) -> None:
        results = [
            EvaluationResult("a", "classification", {"roc_auc": 0.6}),
            EvaluationResult("b", "classification", {"roc_auc": 0.91}),
        ]
        assert select_best_model(results, "roc_auc").model_name == "b"

    def test_missing_metric_raises(self) -> None:
        results = [EvaluationResult("a", "regression", {"mae": 0.5})]
        with pytest.raises(ValueError, match="usable"):
            select_best_model(results, "rmse")


class TestTrainingLoop:
    def test_model_with_signal_beats_the_mean_baseline(self, modelling_frame) -> None:
        columns = ["mol_weight", "clogp", "tpsa", "qed"]
        X = modelling_frame[columns]
        y = modelling_frame["p_activity"]
        splitter, groups = cv_splitter(modelling_frame, n_folds=4, strategy="scaffold")

        model_result = cross_validate_model(
            build_model("ridge"), X, y, splitter, groups, model_name="ridge"
        )
        baseline_result = cross_validate_model(
            build_model("baseline"), X, y, splitter, groups, model_name="baseline"
        )
        assert model_result.metrics["rmse"] < baseline_result.metrics["rmse"]

    def test_holdout_evaluation_reports_all_metrics(self, modelling_frame) -> None:
        columns = ["mol_weight", "clogp", "tpsa"]
        train_index, test_index = make_split(modelling_frame, test_size=0.3)
        model = build_model("ridge")
        model.fit(
            modelling_frame.loc[train_index, columns].to_numpy(dtype=float),
            modelling_frame.loc[train_index, "p_activity"].to_numpy(dtype=float),
        )
        result = evaluate_on_holdout(
            model,
            modelling_frame.loc[test_index, columns],
            modelling_frame.loc[test_index, "p_activity"],
        )
        assert {"rmse", "mae", "r2", "spearman"} <= set(result.metrics)
        assert result.n_samples == len(test_index)

    def test_importances_are_ranked_and_named(self, modelling_frame) -> None:
        columns = ["mol_weight", "clogp", "tpsa", "qed"]
        model = build_model("random_forest")
        model.fit(
            modelling_frame[columns].to_numpy(dtype=float),
            modelling_frame["p_activity"].to_numpy(dtype=float),
        )
        importances = feature_importances(model, columns)
        assert list(importances.columns) == ["feature", "importance"]
        assert set(importances["feature"]) <= set(columns)
        assert importances["importance"].is_monotonic_decreasing

    def test_model_roundtrips_through_disk(self, modelling_frame, tmp_path) -> None:
        columns = ["mol_weight", "clogp"]
        X = modelling_frame[columns].to_numpy(dtype=float)
        y = modelling_frame["p_activity"].to_numpy(dtype=float)
        model = build_model("ridge").fit(X, y)

        path = save_model(model, tmp_path / "model.joblib", metadata={"note": "test"})
        assert path.exists()
        assert path.with_suffix(".meta.json").exists()
        np.testing.assert_allclose(load_model(path).predict(X), model.predict(X))

    def test_loading_a_missing_model_raises(self, tmp_path) -> None:
        with pytest.raises(FileNotFoundError, match="train stage"):
            load_model(tmp_path / "nope.joblib")
