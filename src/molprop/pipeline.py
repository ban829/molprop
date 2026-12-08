"""Stage orchestration.

Each function here is one pipeline stage: it reads its inputs from disk, writes
its outputs to disk, and records what it did in the run manifest. Stages are
independent, so a slow stage (fetching, featurising) is run once and the later
ones iterated on freely.
"""

from __future__ import annotations

import logging
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from . import descriptors as desc
from . import models as mdl
from . import plots
from . import splits as spl
from . import standardize as std
from .config import Config
from .fetch import fetch_activities
from .prioritize import prioritisation_summary, prioritise
from .provenance import RunManifest

LOGGER = logging.getLogger(__name__)


def _read_table(path: str | Path) -> pd.DataFrame:
    """Read a CSV or Parquet file by extension."""
    file_path = Path(path)
    if not file_path.is_file():
        raise FileNotFoundError(
            f"Expected input {file_path} not found. Run the earlier stage first."
        )
    if file_path.suffix in {".parquet", ".pq"}:
        return pd.read_parquet(file_path)
    return pd.read_csv(file_path)


def _write_table(frame: pd.DataFrame, path: str | Path) -> Path:
    """Write a CSV or Parquet file by extension, falling back to CSV."""
    out_path = Path(path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    if out_path.suffix in {".parquet", ".pq"}:
        try:
            frame.to_parquet(out_path, index=False)
            return out_path
        except (ImportError, ValueError) as error:
            LOGGER.warning("Parquet unavailable (%s); writing CSV instead.", error)
            out_path = out_path.with_suffix(".csv")
    frame.to_csv(out_path, index=False)
    return out_path


def stage_fetch(config: Config, manifest: RunManifest) -> Path:
    """Download raw bioactivity records from ChEMBL."""
    data = config.section("data")
    output_path = Path(data.get("raw_path", "data/raw/chembl_activities.csv"))

    frame = fetch_activities(
        target_chembl_id=data["target_chembl_id"],
        output_path=output_path,
        activity_types=data.get("activity_types", ["IC50"]),
        standard_relation=data.get("standard_relation", "="),
        standard_units=data.get("standard_units", "nM"),
        max_records=data.get("max_records"),
    )
    manifest.record_stage(
        "fetch",
        outputs=[output_path],
        metrics={"n_raw_records": len(frame), "target": data["target_chembl_id"]},
        notes=f"ChEMBL REST API, endpoints {data.get('activity_types')}",
    )
    return output_path


def stage_prepare(config: Config, manifest: RunManifest) -> tuple[Path, Path]:
    """Standardise structures, curate labels, then featurise."""
    data = config.section("data")
    raw_path = Path(data.get("raw_path", "data/raw/chembl_activities.csv"))
    raw = _read_table(raw_path)

    curated, report = std.curate_from_config(raw, config.section("standardise"))
    curated_path = Path(
        config.get("standardise.processed_path", "data/processed/standardised.csv")
    )
    std.write_curated(curated, curated_path)

    manifest.record_stage(
        "standardise",
        inputs=[raw_path],
        outputs=[curated_path],
        metrics=report.as_dict(),
        notes="RDKit: largest fragment, uncharge, normalise, InChIKey dedup",
    )

    features = desc.featurise_from_config(curated, config.section("features"))
    features_path = Path(
        config.get("features.features_path", "data/processed/features.parquet")
    )
    features_path = _write_table(features, features_path)

    manifest.record_stage(
        "featurise",
        inputs=[curated_path],
        outputs=[features_path],
        metrics={
            "n_compounds": len(features),
            "n_features": len(desc.feature_columns(features)),
            "n_scaffolds": int(features["scaffold"].nunique())
            if "scaffold" in features.columns
            else None,
        },
        notes="RDKit descriptors + Morgan fingerprint",
    )

    figures_dir = Path(config.get("report.figures_dir", "results/figures"))
    plots.plot_label_distribution(features, figures_dir / "activity_distribution.png")
    plots.plot_descriptor_panel(features, figures_dir / "descriptor_panel.png")

    return curated_path, features_path


def stage_train(config: Config, manifest: RunManifest) -> dict[str, Any]:
    """Compare candidate models by CV, fit the winner, score the hold-out set."""
    seed = int(config.get("seed", 42))
    task = config.get("model.task", "regression")
    target_column = config.get("model.target_column", "p_activity")
    primary_metric = config.get("model.primary_metric", "rmse")
    candidates = config.get("model.candidates", ["ridge", "random_forest"])

    features_path = Path(
        config.get("features.features_path", "data/processed/features.parquet")
    )
    if not features_path.is_file() and features_path.with_suffix(".csv").is_file():
        features_path = features_path.with_suffix(".csv")
    frame = _read_table(features_path)

    if target_column not in frame.columns:
        raise KeyError(f"Target column '{target_column}' missing from {features_path}.")
    frame = frame.loc[frame[target_column].notna()].reset_index(drop=True)
    if len(frame) < 20:
        raise ValueError(
            f"Only {len(frame)} labelled compounds; too few to train and evaluate."
        )

    # Build the label.
    if task == "classification":
        cutoff = float(config.get("model.active_cutoff", 6.0))
        y = (frame[target_column] >= cutoff).astype(int)
        if y.nunique() < 2:
            raise ValueError(
                f"All compounds fall on one side of active_cutoff={cutoff}; "
                "adjust it in the config."
            )
    else:
        y = frame[target_column].astype(float)

    columns = desc.feature_columns(frame)
    if not columns:
        raise ValueError("No numeric feature columns found. Re-run the prepare stage.")
    X = frame[columns]

    # Hold out a test set before anything is fitted.
    strategy = config.get("split.strategy", "scaffold")
    train_index, test_index = spl.make_split(
        frame,
        strategy=strategy,
        test_size=float(config.get("split.test_size", 0.2)),
        seed=seed,
    )
    X_train, y_train = X.loc[train_index], y.loc[train_index]
    X_test, y_test = X.loc[test_index], y.loc[test_index]

    splitter, groups = spl.cv_splitter(
        frame.loc[train_index],
        n_folds=int(config.get("split.n_cv_folds", 5)),
        strategy=strategy,
        seed=seed,
    )

    # Compare candidates on the training set only, with a baseline for scale.
    cv_results: list[mdl.EvaluationResult] = []
    for name in list(candidates) + ["baseline"]:
        model = mdl.build_model(name, task=task, seed=seed)
        try:
            result = mdl.cross_validate_model(
                model, X_train, y_train, splitter, groups, task=task, model_name=name
            )
        except Exception as error:  # noqa: BLE001 - one bad candidate must not stop the run
            LOGGER.warning("Candidate '%s' failed during CV: %s", name, error)
            continue
        cv_results.append(result)
        LOGGER.info("CV %s: %s", name, {k: round(v, 3) for k, v in result.metrics.items()})

    if not cv_results:
        raise RuntimeError("Every candidate model failed cross-validation.")

    comparable = [r for r in cv_results if r.model_name != "baseline"] or cv_results
    best = mdl.select_best_model(comparable, primary_metric=primary_metric)
    LOGGER.info("Selected '%s' by CV %s", best.model_name, primary_metric)

    # Fit the winner on all training data, then score the hold-out set once.
    final_model = mdl.build_model(best.model_name, task=task, seed=seed)
    final_model.fit(np.asarray(X_train, dtype=float), np.asarray(y_train))
    holdout = mdl.evaluate_on_holdout(
        final_model, X_test, y_test, task=task, model_name=best.model_name
    )
    LOGGER.info(
        "Hold-out %s: %s", best.model_name, {k: round(v, 3) for k, v in holdout.metrics.items()}
    )

    # Persist model, predictions and figures.
    model_dir = Path(config.get("model.model_dir", "models"))
    model_path = mdl.save_model(
        final_model,
        model_dir / "best_model.joblib",
        metadata={
            "model_name": best.model_name,
            "task": task,
            "feature_columns": columns,
            "target_column": target_column,
            "split_strategy": strategy,
            "seed": seed,
            "cv_metrics": best.metrics,
            "holdout_metrics": holdout.metrics,
            "n_train": int(len(train_index)),
            "n_test": int(len(test_index)),
        },
    )

    results_dir = Path(config.get("report.results_dir", "results"))
    results_dir.mkdir(parents=True, exist_ok=True)

    comparison = pd.DataFrame(
        [{"model_name": r.model_name, **r.metrics} for r in cv_results]
    )
    comparison.to_csv(results_dir / "model_comparison.csv", index=False)

    importances = mdl.feature_importances(final_model, columns)
    if not importances.empty:
        importances.to_csv(results_dir / "feature_importances.csv", index=False)

    annotated = spl.annotate_split(frame, train_index, test_index)
    predictions = final_model.predict(np.asarray(X, dtype=float))
    annotated["predicted_p_activity"] = predictions
    prediction_columns = [
        c
        for c in ("smiles", "molecule_chembl_id", target_column, "predicted_p_activity", "split", "scaffold")
        if c in annotated.columns
    ]
    annotated[prediction_columns].to_csv(results_dir / "predictions.csv", index=False)

    figures_dir = Path(config.get("report.figures_dir", "results/figures"))
    if task == "regression":
        plots.plot_predicted_vs_observed(
            np.asarray(y_test, dtype=float),
            final_model.predict(np.asarray(X_test, dtype=float)),
            figures_dir / "predicted_vs_observed.png",
            title=f"Held-out set, {strategy} split ({best.model_name})",
            metrics=holdout.metrics,
        )
    plots.plot_feature_importances(importances, figures_dir / "feature_importances.png")
    plots.plot_model_comparison(comparison, figures_dir / "model_comparison.png", metric=primary_metric)

    manifest.record_stage(
        "train",
        inputs=[features_path],
        outputs=[model_path, results_dir / "model_comparison.csv", results_dir / "predictions.csv"],
        metrics={
            "selected_model": best.model_name,
            "primary_metric": primary_metric,
            "cv": best.as_dict()["metrics"],
            "holdout": holdout.as_dict()["metrics"],
            "n_train": int(len(train_index)),
            "n_test": int(len(test_index)),
            "n_features": len(columns),
            "split_strategy": strategy,
        },
        notes="candidates compared by grouped CV on train; hold-out scored once",
    )

    return {
        "model_path": model_path,
        "selected_model": best.model_name,
        "cv_metrics": best.metrics,
        "holdout_metrics": holdout.metrics,
        "comparison": comparison,
    }


def stage_prioritise(config: Config, manifest: RunManifest) -> Path:
    """Rank compounds by predicted property with drug-likeness gates."""
    results_dir = Path(config.get("report.results_dir", "results"))
    predictions_path = results_dir / "predictions.csv"
    predictions = _read_table(predictions_path)

    features_path = Path(
        config.get("features.features_path", "data/processed/features.parquet")
    )
    if not features_path.is_file() and features_path.with_suffix(".csv").is_file():
        features_path = features_path.with_suffix(".csv")
    features = _read_table(features_path)

    # Bring the descriptor columns the gates need alongside the predictions.
    gate_columns = [
        c
        for c in (
            "smiles",
            "qed",
            "mol_weight",
            "clogp",
            "tpsa",
            "h_bond_donors",
            "h_bond_acceptors",
            "rotatable_bonds",
            "lipinski_violations",
            "veber_violations",
            "pains_alert",
        )
        if c in features.columns
    ]
    merged = predictions.merge(features[gate_columns], on="smiles", how="left")

    training_smiles = (
        merged.loc[merged["split"] == "train", "smiles"].dropna().tolist()
        if "split" in merged.columns
        else []
    )
    # Rank the held-out compounds: ranking the training set would just be
    # recalling labels the model has already seen.
    candidates = (
        merged.loc[merged["split"] == "test"].copy()
        if "split" in merged.columns and (merged["split"] == "test").any()
        else merged.copy()
    )

    ranked = prioritise(
        candidates,
        prediction_column="predicted_p_activity",
        training_smiles=training_smiles,
        max_lipinski_violations=int(config.get("prioritise.max_lipinski_violations", 1)),
        min_qed=float(config.get("prioritise.min_qed", 0.4)),
        require_no_pains=bool(config.get("prioritise.require_no_pains", True)),
        top_n=config.get("prioritise.top_n", 50),
    )

    output_path = Path(
        config.get("prioritise.output_path", "results/prioritised_compounds.csv")
    )
    output_path.parent.mkdir(parents=True, exist_ok=True)
    ranked.to_csv(output_path, index=False)
    LOGGER.info("Wrote %d prioritised compounds to %s", len(ranked), output_path)

    manifest.record_stage(
        "prioritise",
        inputs=[predictions_path, features_path],
        outputs=[output_path],
        metrics=prioritisation_summary(ranked),
        notes="gates: Lipinski, QED, PAINS; Tanimoto applicability domain",
    )
    return output_path


def run_all(config: Config, skip_fetch: bool = False) -> RunManifest:
    """Run every stage in order and write the manifest."""
    manifest = RunManifest(config=config.as_dict())

    raw_path = Path(config.get("data.raw_path", "data/raw/chembl_activities.csv"))
    if skip_fetch or raw_path.is_file():
        if raw_path.is_file():
            LOGGER.info("Using existing raw data at %s", raw_path)
        else:
            raise FileNotFoundError(
                f"--skip-fetch was given but {raw_path} does not exist."
            )
    else:
        stage_fetch(config, manifest)

    stage_prepare(config, manifest)
    stage_train(config, manifest)
    stage_prioritise(config, manifest)

    manifest_path = Path(config.get("report.manifest_path", "results/run_manifest.json"))
    RunManifest.append_to(manifest_path, manifest)
    LOGGER.info("Run manifest appended to %s", manifest_path)
    return manifest
