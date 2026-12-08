"""Tests for structure standardisation and label curation."""

from __future__ import annotations

import math

import pandas as pd
import pytest
from rdkit import Chem

from molprop.standardize import (
    MoleculeStandardiser,
    curate_activities,
    nm_to_p_activity,
)


class TestPActivityConversion:
    @pytest.mark.parametrize(
        ("value_nm", "expected"),
        [(1.0, 9.0), (1000.0, 6.0), (10_000.0, 5.0), (100.0, 7.0)],
    )
    def test_known_conversions(self, value_nm: float, expected: float) -> None:
        assert nm_to_p_activity(value_nm) == pytest.approx(expected, abs=1e-9)

    @pytest.mark.parametrize("bad_value", [0.0, -5.0, None, float("nan")])
    def test_non_positive_values_give_nan(self, bad_value) -> None:
        assert math.isnan(nm_to_p_activity(bad_value))

    def test_conversion_is_monotonic(self) -> None:
        # More potent (lower nM) must give a higher pActivity.
        assert nm_to_p_activity(1.0) > nm_to_p_activity(10.0) > nm_to_p_activity(100.0)


class TestMoleculeStandardiser:
    def test_salt_is_stripped_to_parent(self) -> None:
        standardiser = MoleculeStandardiser()
        salt, _ = standardiser.standardise_smiles("CC(=O)Oc1ccccc1C(=O)[O-].[Na+]")
        parent, _ = standardiser.standardise_smiles("CC(=O)Oc1ccccc1C(=O)O")
        assert salt == parent, "salt and free acid must standardise to one structure"

    def test_charges_are_neutralised(self) -> None:
        standardiser = MoleculeStandardiser(neutralise=True)
        smiles, _ = standardiser.standardise_smiles("CC(=O)[O-]")
        assert smiles is not None
        assert "-" not in smiles

    def test_inchikey_is_stable_across_input_forms(self) -> None:
        standardiser = MoleculeStandardiser()
        _, key_a = standardiser.standardise_smiles("c1ccccc1C(=O)O")
        _, key_b = standardiser.standardise_smiles("OC(=O)c1ccccc1")
        assert key_a is not None and key_a == key_b

    def test_invalid_smiles_returns_none(self) -> None:
        standardiser = MoleculeStandardiser()
        assert standardiser.standardise_smiles("not-a-molecule") == (None, None)
        assert standardiser.standardise_smiles("") == (None, None)
        assert standardiser.standardise_smiles(None) == (None, None)

    def test_element_whitelist_rejects_metals(self) -> None:
        standardiser = MoleculeStandardiser()
        mol = Chem.MolFromSmiles("[Pt](Cl)(Cl)(N)N")
        assert mol is not None
        ok, reason = standardiser.passes_filters(mol)
        assert not ok
        assert reason is not None and reason.startswith("disallowed_elements")

    def test_size_bounds_are_enforced(self) -> None:
        standardiser = MoleculeStandardiser(min_heavy_atoms=8, max_heavy_atoms=20)
        too_small = Chem.MolFromSmiles("CCO")
        assert standardiser.passes_filters(too_small) == (False, "too_small")
        too_large = Chem.MolFromSmiles("C" * 40)
        assert standardiser.passes_filters(too_large) == (False, "too_large")

    def test_molecule_in_range_passes(self) -> None:
        standardiser = MoleculeStandardiser()
        mol = Chem.MolFromSmiles("CC(=O)Oc1ccccc1C(=O)O")
        assert standardiser.passes_filters(mol) == (True, None)


class TestCuration:
    def test_curation_collapses_salt_duplicate(self, raw_activity_frame) -> None:
        curated, report = curate_activities(raw_activity_frame)
        # The aspirin salt and free acid must appear as a single row.
        assert (curated["n_measurements"] >= 2).any()
        assert curated["smiles"].duplicated().sum() == 0

    def test_curation_report_counts_each_rejection(self, raw_activity_frame) -> None:
        _, report = curate_activities(raw_activity_frame)
        assert report.n_input == len(raw_activity_frame)
        assert report.n_unparseable >= 1
        assert report.n_disallowed_elements >= 1
        assert report.n_suspect_value >= 1
        assert report.n_missing_label >= 1
        assert report.n_size_filtered >= 1

    def test_no_nan_labels_survive(self, raw_activity_frame) -> None:
        curated, _ = curate_activities(raw_activity_frame)
        assert curated["p_activity"].notna().all()

    def test_duplicate_policy_changes_the_label(self) -> None:
        frame = pd.DataFrame(
            {
                "molecule_chembl_id": ["A", "A"],
                "canonical_smiles": ["CC(=O)Oc1ccccc1C(=O)O"] * 2,
                "standard_value": [100.0, 1000.0],
                "pchembl_value": [7.0, 6.0],
                "standard_type": ["IC50"] * 2,
                "standard_units": ["nM"] * 2,
                "data_validity_comment": [None, None],
            }
        )
        median, _ = curate_activities(frame, duplicate_policy="median", max_duplicate_spread=None)
        maximum, _ = curate_activities(frame, duplicate_policy="max", max_duplicate_spread=None)
        assert median["p_activity"].iloc[0] == pytest.approx(6.5)
        assert maximum["p_activity"].iloc[0] == pytest.approx(7.0)

    def test_inconsistent_duplicates_are_dropped(self) -> None:
        frame = pd.DataFrame(
            {
                "molecule_chembl_id": ["A", "A"],
                "canonical_smiles": ["CC(=O)Oc1ccccc1C(=O)O"] * 2,
                # Four log units apart: these cannot both be right.
                "standard_value": [1.0, 10_000.0],
                "pchembl_value": [9.0, 5.0],
                "standard_type": ["IC50"] * 2,
                "standard_units": ["nM"] * 2,
                "data_validity_comment": [None, None],
            }
        )
        with pytest.raises(ValueError, match="filtered out"):
            curate_activities(frame, max_duplicate_spread=1.0)

    def test_unknown_duplicate_policy_raises(self, raw_activity_frame) -> None:
        with pytest.raises(ValueError, match="duplicate_policy"):
            curate_activities(raw_activity_frame, duplicate_policy="mode")

    def test_empty_input_raises(self) -> None:
        with pytest.raises(ValueError, match="No input rows"):
            curate_activities(pd.DataFrame())
