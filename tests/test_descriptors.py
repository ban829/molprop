"""Tests for RDKit featurisation."""

from __future__ import annotations

import numpy as np
import pytest
from rdkit import Chem

from molprop.descriptors import (
    DESCRIPTOR_FUNCTIONS,
    compute_descriptors,
    feature_columns,
    featurise_smiles,
    has_pains_alert,
    lipinski_violations,
    morgan_fingerprint,
    murcko_scaffold,
    veber_violations,
)


class TestDescriptors:
    def test_known_values_for_aspirin(self) -> None:
        mol = Chem.MolFromSmiles("CC(=O)Oc1ccccc1C(=O)O")
        values = compute_descriptors(mol)
        # Aspirin: MW 180.16, 13 heavy atoms, one aromatic ring.
        assert values["mol_weight"] == pytest.approx(180.16, abs=0.1)
        assert values["heavy_atoms"] == pytest.approx(13)
        assert values["aromatic_rings"] == pytest.approx(1)
        assert values["h_bond_donors"] == pytest.approx(1)

    def test_every_descriptor_is_finite_for_a_normal_molecule(self) -> None:
        mol = Chem.MolFromSmiles("CC(C)Cc1ccc(cc1)C(C)C(=O)O")
        values = compute_descriptors(mol)
        assert set(DESCRIPTOR_FUNCTIONS).issubset(values)
        for name, value in values.items():
            assert np.isfinite(value), f"{name} is not finite"

    def test_qed_is_bounded(self, valid_smiles) -> None:
        for smiles in valid_smiles:
            mol = Chem.MolFromSmiles(smiles)
            assert 0.0 <= compute_descriptors(mol)["qed"] <= 1.0


class TestDrugLikenessRules:
    def test_small_drug_passes_lipinski(self) -> None:
        mol = Chem.MolFromSmiles("CC(=O)Oc1ccccc1C(=O)O")
        assert lipinski_violations(mol) == 0

    def test_very_greasy_large_molecule_violates_lipinski(self) -> None:
        # A long lipid chain: high MW and high LogP.
        mol = Chem.MolFromSmiles("CCCCCCCCCCCCCCCCCCCCCCCCCCCCCCCCCC(=O)O")
        assert lipinski_violations(mol) >= 1

    def test_veber_flags_many_rotatable_bonds(self) -> None:
        flexible = Chem.MolFromSmiles("CCCCCCCCCCCCCCCC")
        rigid = Chem.MolFromSmiles("c1ccc2c(c1)[nH]c1ccccc12")
        assert veber_violations(flexible) >= 1
        assert veber_violations(rigid) == 0

    def test_pains_check_returns_a_bool(self, valid_smiles) -> None:
        mol = Chem.MolFromSmiles(valid_smiles[0])
        assert isinstance(has_pains_alert(mol), bool)


class TestFingerprint:
    def test_shape_and_dtype(self) -> None:
        mol = Chem.MolFromSmiles("CC(=O)Oc1ccccc1C(=O)O")
        fingerprint = morgan_fingerprint(mol, radius=2, n_bits=1024)
        assert fingerprint.shape == (1024,)
        assert set(np.unique(fingerprint)).issubset({0, 1})

    def test_identical_molecules_give_identical_fingerprints(self) -> None:
        a = morgan_fingerprint(Chem.MolFromSmiles("c1ccccc1C(=O)O"))
        b = morgan_fingerprint(Chem.MolFromSmiles("OC(=O)c1ccccc1"))
        assert np.array_equal(a, b)

    def test_different_molecules_give_different_fingerprints(self) -> None:
        a = morgan_fingerprint(Chem.MolFromSmiles("CC(=O)Oc1ccccc1C(=O)O"))
        b = morgan_fingerprint(Chem.MolFromSmiles("CN1C=NC2=C1C(=O)N(C)C(=O)N2C"))
        assert not np.array_equal(a, b)

    def test_bit_count_grows_with_radius(self) -> None:
        mol = Chem.MolFromSmiles("CC(C)Cc1ccc(cc1)C(C)C(=O)O")
        assert morgan_fingerprint(mol, radius=3).sum() >= morgan_fingerprint(mol, radius=1).sum()


class TestScaffold:
    def test_analogues_share_a_scaffold(self) -> None:
        a = murcko_scaffold(Chem.MolFromSmiles("Oc1ccc(CC)cc1"))
        b = murcko_scaffold(Chem.MolFromSmiles("Oc1ccc(CCC)cc1"))
        assert a == b, "two para-substituted phenols must share a Murcko scaffold"

    def test_unrelated_molecules_differ(self) -> None:
        a = murcko_scaffold(Chem.MolFromSmiles("c1ccc2c(c1)[nH]c1ccccc12"))
        b = murcko_scaffold(Chem.MolFromSmiles("CN1C=NC2=C1C(=O)N(C)C(=O)N2C"))
        assert a != b

    def test_acyclic_molecule_returns_a_string(self) -> None:
        assert isinstance(murcko_scaffold(Chem.MolFromSmiles("CCCCCC")), str)


class TestFeaturisation:
    def test_row_order_and_count_are_preserved(self, valid_smiles) -> None:
        features = featurise_smiles(valid_smiles, use_fingerprint=False)
        assert len(features) == len(valid_smiles)
        assert features["smiles"].tolist() == valid_smiles

    def test_invalid_smiles_are_flagged_not_dropped(self, valid_smiles, invalid_smiles) -> None:
        mixed = valid_smiles[:3] + invalid_smiles
        features = featurise_smiles(mixed, use_fingerprint=False)
        assert len(features) == len(mixed)
        assert features["valid"].sum() == 3

    def test_both_blocks_are_present_when_requested(self, valid_smiles) -> None:
        features = featurise_smiles(
            valid_smiles, use_descriptors=True, use_fingerprint=True, fingerprint_bits=256
        )
        assert "mol_weight" in features.columns
        assert "fp_0" in features.columns and "fp_255" in features.columns

    def test_requires_at_least_one_feature_block(self, valid_smiles) -> None:
        with pytest.raises(ValueError, match="at least one"):
            featurise_smiles(valid_smiles, use_descriptors=False, use_fingerprint=False)

    def test_empty_input_raises(self) -> None:
        with pytest.raises(ValueError, match="No SMILES"):
            featurise_smiles([])

    def test_feature_columns_excludes_labels_and_identifiers(self, valid_smiles) -> None:
        features = featurise_smiles(valid_smiles, use_fingerprint=False)
        features["p_activity"] = 6.0
        columns = feature_columns(features)
        assert "p_activity" not in columns
        assert "smiles" not in columns
        assert "scaffold" not in columns
        assert "mol_weight" in columns
