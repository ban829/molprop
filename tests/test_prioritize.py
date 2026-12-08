"""Tests for prioritisation: gates, ranking and the applicability domain."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from molprop.prioritize import (
    apply_drug_likeness_gates,
    nearest_training_similarity,
    prioritisation_summary,
    prioritise,
)


@pytest.fixture
def candidate_frame() -> pd.DataFrame:
    """Four candidates: one clean, one failing each gate."""
    return pd.DataFrame(
        {
            "smiles": [
                "CC(=O)Oc1ccccc1C(=O)O",            # clean
                "CCCCCCCCCCCCCCCCCCCC(=O)O",        # greasy, Lipinski/Veber risk
                "CN1C=NC2=C1C(=O)N(C)C(=O)N2C",     # low QED
                "CC(C)Cc1ccc(cc1)C(C)C(=O)O",       # clean
            ],
            "predicted_p_activity": [7.5, 8.9, 6.2, 7.0],
            "qed": [0.55, 0.30, 0.25, 0.70],
            "lipinski_violations": [0.0, 2.0, 0.0, 0.0],
            "veber_violations": [0.0, 1.0, 0.0, 0.0],
            "pains_alert": [0.0, 0.0, 1.0, 0.0],
            "mol_weight": [180.2, 312.5, 194.2, 206.3],
            "clogp": [1.2, 7.8, -0.1, 3.8],
        }
    )


class TestGates:
    def test_failures_are_recorded_with_reasons(self, candidate_frame) -> None:
        gated = apply_drug_likeness_gates(candidate_frame, max_lipinski_violations=1, min_qed=0.4)
        assert gated.loc[0, "passes_gates"]
        assert not gated.loc[1, "passes_gates"]
        assert "lipinski>1" in gated.loc[1, "gate_failures"]
        assert "qed<0.4" in gated.loc[2, "gate_failures"]
        assert "pains_alert" in gated.loc[2, "gate_failures"]

    def test_nothing_is_dropped_by_the_gates(self, candidate_frame) -> None:
        gated = apply_drug_likeness_gates(candidate_frame)
        assert len(gated) == len(candidate_frame)

    def test_pains_gate_can_be_disabled(self, candidate_frame) -> None:
        strict = apply_drug_likeness_gates(candidate_frame, require_no_pains=True)
        relaxed = apply_drug_likeness_gates(candidate_frame, require_no_pains=False)
        assert "pains_alert" in strict.loc[2, "gate_failures"]
        assert "pains_alert" not in relaxed.loc[2, "gate_failures"]

    def test_missing_descriptor_columns_do_not_crash(self) -> None:
        frame = pd.DataFrame({"smiles": ["CCO"], "predicted_p_activity": [5.0]})
        gated = apply_drug_likeness_gates(frame)
        assert gated.loc[0, "passes_gates"]

    def test_original_frame_is_not_mutated(self, candidate_frame) -> None:
        apply_drug_likeness_gates(candidate_frame)
        assert "passes_gates" not in candidate_frame.columns


class TestApplicabilityDomain:
    def test_identical_molecule_scores_one(self) -> None:
        similarity = nearest_training_similarity(
            ["CC(=O)Oc1ccccc1C(=O)O"], ["CC(=O)Oc1ccccc1C(=O)O"]
        )
        assert similarity[0] == pytest.approx(1.0)

    def test_close_analogue_scores_higher_than_unrelated(self) -> None:
        training = ["Oc1ccc(CC)cc1"]
        analogue = nearest_training_similarity(["Oc1ccc(CCC)cc1"], training)[0]
        unrelated = nearest_training_similarity(["CN1C=NC2=C1C(=O)N(C)C(=O)N2C"], training)[0]
        assert analogue > unrelated

    def test_similarity_is_bounded(self, candidate_frame) -> None:
        similarity = nearest_training_similarity(
            candidate_frame["smiles"].tolist(), ["CC(=O)Oc1ccccc1C(=O)O", "CCO"]
        )
        assert np.all((similarity >= 0) & (similarity <= 1))

    def test_invalid_query_gives_nan(self) -> None:
        similarity = nearest_training_similarity(["not-a-molecule"], ["CCO"])
        assert np.isnan(similarity[0])

    def test_no_training_data_gives_all_nan(self) -> None:
        similarity = nearest_training_similarity(["CCO"], [])
        assert np.all(np.isnan(similarity))


class TestPrioritise:
    def test_passing_compounds_rank_above_failing_ones(self, candidate_frame) -> None:
        ranked = prioritise(candidate_frame)
        # The greasy compound has the highest prediction but fails the gates,
        # so it must not take the top rank.
        assert ranked.loc[0, "passes_gates"]
        assert ranked.loc[0, "predicted_p_activity"] == pytest.approx(7.5)

    def test_ranks_are_contiguous_from_one(self, candidate_frame) -> None:
        ranked = prioritise(candidate_frame)
        assert ranked["rank"].tolist() == list(range(1, len(ranked) + 1))

    def test_within_passing_group_sorts_by_prediction(self, candidate_frame) -> None:
        ranked = prioritise(candidate_frame)
        passing = ranked.loc[ranked["passes_gates"], "predicted_p_activity"]
        assert passing.is_monotonic_decreasing

    def test_top_n_truncates(self, candidate_frame) -> None:
        assert len(prioritise(candidate_frame, top_n=2)) == 2

    def test_applicability_domain_is_reported(self, candidate_frame) -> None:
        ranked = prioritise(
            candidate_frame, training_smiles=["CC(=O)Oc1ccccc1C(=O)O"], min_similarity_warn=0.5
        )
        assert "nearest_train_similarity" in ranked.columns
        assert "in_applicability_domain" in ranked.columns
        assert not ranked["in_applicability_domain"].all()

    def test_missing_prediction_column_raises(self, candidate_frame) -> None:
        with pytest.raises(KeyError, match="predict stage"):
            prioritise(candidate_frame.drop(columns=["predicted_p_activity"]))

    def test_summary_counts_match_the_table(self, candidate_frame) -> None:
        ranked = prioritise(candidate_frame)
        summary = prioritisation_summary(ranked)
        assert summary["n_compounds"] == len(ranked)
        assert summary["n_passing_gates"] == int(ranked["passes_gates"].sum())
        assert summary["gate_failure_counts"]
