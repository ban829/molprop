"""Compound prioritisation.

A potency prediction on its own is not a shortlist. This stage combines the
predicted property with drug-likeness gates and a novelty term, and reports why
each compound ranks where it does.

Two rules shape the output:

* A compound that fails a gate is flagged, not deleted. A chemist can see what
  was excluded and overrule it.
* Compounds too far from the training chemistry get an applicability-domain
  warning, because a model's prediction there is extrapolation.
"""

from __future__ import annotations

import logging
from typing import Any

import numpy as np
import pandas as pd
from rdkit import Chem, DataStructs
from rdkit.Chem import rdFingerprintGenerator

LOGGER = logging.getLogger(__name__)


def _fingerprints(smiles: list[str], radius: int = 2, n_bits: int = 2048) -> list[Any]:
    """Morgan fingerprints as RDKit bit vectors, skipping unparseable SMILES."""
    generator = rdFingerprintGenerator.GetMorganGenerator(radius=radius, fpSize=n_bits)
    vectors = []
    for item in smiles:
        mol = Chem.MolFromSmiles(item) if isinstance(item, str) and item else None
        vectors.append(generator.GetFingerprint(mol) if mol is not None else None)
    return vectors


def nearest_training_similarity(
    query_smiles: list[str],
    training_smiles: list[str],
    radius: int = 2,
    n_bits: int = 2048,
) -> np.ndarray:
    """Tanimoto similarity of each query to its nearest training compound.

    This is the applicability-domain check: a low value means the model has
    seen nothing like this molecule, so its prediction is extrapolation.
    """
    query_fps = _fingerprints(query_smiles, radius, n_bits)
    train_fps = [fp for fp in _fingerprints(training_smiles, radius, n_bits) if fp is not None]

    if not train_fps:
        LOGGER.warning("No valid training fingerprints; similarity unavailable.")
        return np.full(len(query_smiles), np.nan)

    similarities = np.full(len(query_fps), np.nan)
    for i, fp in enumerate(query_fps):
        if fp is None:
            continue
        similarities[i] = max(DataStructs.BulkTanimotoSimilarity(fp, train_fps))
    return similarities


def apply_drug_likeness_gates(
    frame: pd.DataFrame,
    max_lipinski_violations: int = 1,
    min_qed: float = 0.4,
    require_no_pains: bool = True,
) -> pd.DataFrame:
    """Flag which gates each compound passes, and why it fails.

    Expects the descriptor columns produced by :mod:`molprop.descriptors`.
    """
    result = frame.copy()
    failures: list[list[str]] = [[] for _ in range(len(result))]

    if "lipinski_violations" in result.columns:
        over = result["lipinski_violations"] > max_lipinski_violations
        for position in np.flatnonzero(over.to_numpy()):
            failures[position].append(
                f"lipinski>{max_lipinski_violations}"
            )
    else:
        LOGGER.warning("No 'lipinski_violations' column; skipping that gate.")

    if "qed" in result.columns:
        low = result["qed"] < min_qed
        for position in np.flatnonzero(low.to_numpy()):
            failures[position].append(f"qed<{min_qed}")
    else:
        LOGGER.warning("No 'qed' column; skipping that gate.")

    if require_no_pains and "pains_alert" in result.columns:
        alerted = result["pains_alert"] > 0
        for position in np.flatnonzero(alerted.to_numpy()):
            failures[position].append("pains_alert")

    result["gate_failures"] = ["; ".join(f) if f else "" for f in failures]
    result["passes_gates"] = [len(f) == 0 for f in failures]
    return result


def prioritise(
    frame: pd.DataFrame,
    prediction_column: str = "predicted_p_activity",
    training_smiles: list[str] | None = None,
    max_lipinski_violations: int = 1,
    min_qed: float = 0.4,
    require_no_pains: bool = True,
    min_similarity_warn: float = 0.3,
    top_n: int | None = 50,
) -> pd.DataFrame:
    """Rank compounds and explain the ranking.

    Sorting is: compounds that pass the gates first, then by predicted
    property, descending. Nothing is dropped, so the full ranked set stays
    auditable; ``top_n`` only truncates the returned table.
    """
    if prediction_column not in frame.columns:
        raise KeyError(
            f"Column '{prediction_column}' not found. Run the predict stage first."
        )

    gated = apply_drug_likeness_gates(
        frame,
        max_lipinski_violations=max_lipinski_violations,
        min_qed=min_qed,
        require_no_pains=require_no_pains,
    )

    if training_smiles and "smiles" in gated.columns:
        gated["nearest_train_similarity"] = nearest_training_similarity(
            gated["smiles"].tolist(), training_smiles
        )
        gated["in_applicability_domain"] = (
            gated["nearest_train_similarity"] >= min_similarity_warn
        )
    else:
        gated["nearest_train_similarity"] = np.nan
        gated["in_applicability_domain"] = True

    ranked = gated.sort_values(
        ["passes_gates", prediction_column],
        ascending=[False, False],
        kind="mergesort",  # stable, so equal scores keep their input order
    ).reset_index(drop=True)
    ranked.insert(0, "rank", np.arange(1, len(ranked) + 1))

    report_columns = [
        column
        for column in (
            "rank",
            "smiles",
            "molecule_chembl_id",
            prediction_column,
            "p_activity",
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
            "passes_gates",
            "gate_failures",
            "nearest_train_similarity",
            "in_applicability_domain",
            "scaffold",
        )
        if column in ranked.columns
    ]
    output = ranked[report_columns]

    n_passing = int(ranked["passes_gates"].sum())
    n_outside = int((~ranked["in_applicability_domain"]).sum())
    LOGGER.info(
        "Prioritised %d compounds: %d pass all gates, %d outside the applicability domain",
        len(ranked),
        n_passing,
        n_outside,
    )
    return output.head(top_n) if top_n else output


def prioritisation_summary(frame: pd.DataFrame) -> dict[str, Any]:
    """Headline counts for the run manifest and the README."""
    summary: dict[str, Any] = {"n_compounds": len(frame)}
    if "passes_gates" in frame.columns:
        summary["n_passing_gates"] = int(frame["passes_gates"].sum())
    if "in_applicability_domain" in frame.columns:
        summary["n_outside_domain"] = int((~frame["in_applicability_domain"]).sum())
    if "predicted_p_activity" in frame.columns:
        predictions = pd.to_numeric(frame["predicted_p_activity"], errors="coerce")
        summary["predicted_p_activity_max"] = round(float(predictions.max()), 3)
        summary["predicted_p_activity_median"] = round(float(predictions.median()), 3)
    if "gate_failures" in frame.columns:
        reasons: dict[str, int] = {}
        for entry in frame["gate_failures"]:
            if not entry:
                continue
            for reason in str(entry).split("; "):
                reasons[reason] = reasons.get(reason, 0) + 1
        summary["gate_failure_counts"] = reasons
    return summary
