"""Shared test fixtures.

The SMILES below are real, well-known structures chosen to exercise specific
code paths: salts and charged forms for standardisation, a shared scaffold for
the split tests, and one deliberately invalid string.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

# Approved antivirals and common drugs - real structures, varied chemistry.
VALID_SMILES = [
    "CC(=O)Oc1ccccc1C(=O)O",                                  # aspirin
    "CN1C=NC2=C1C(=O)N(C)C(=O)N2C",                           # caffeine
    "CC(C)Cc1ccc(cc1)C(C)C(=O)O",                             # ibuprofen
    "CC(=O)Nc1ccc(O)cc1",                                     # paracetamol
    "Clc1ccccc1C1=NCC(=O)Nc2ccc(Cl)cc21",                     # a benzodiazepine
    "CN1CCC[C@H]1c1cccnc1",                                   # nicotine
    "OC(=O)c1ccccc1O",                                        # salicylic acid
    "c1ccc2c(c1)[nH]c1ccccc12",                               # carbazole
    "CCOC(=O)c1ccccc1N",                                      # benzocaine
    "Nc1ccc(cc1)S(=O)(=O)N",                                  # sulfanilamide
    "CC(C)(C)NCC(O)c1ccc(O)c(CO)c1",                          # salbutamol
    "COc1cc2c(cc1OC)C(=O)C(CC2)c1ccccc1",                     # a tetralone
]

# Two molecules that share a phenol scaffold, for scaffold-grouping tests.
SCAFFOLD_PAIR = ["Oc1ccc(CC)cc1", "Oc1ccc(CCC)cc1"]

INVALID_SMILES = ["this-is-not-a-molecule", "C(C(C", ""]


@pytest.fixture
def valid_smiles() -> list[str]:
    return list(VALID_SMILES)


@pytest.fixture
def invalid_smiles() -> list[str]:
    return list(INVALID_SMILES)


@pytest.fixture
def raw_activity_frame() -> pd.DataFrame:
    """A raw ChEMBL-shaped frame with the messiness the curator must handle.

    Contains: a sodium salt, a duplicate measurement of the same structure,
    an unparseable SMILES, a flagged record, a metal-containing compound and
    a non-positive activity value.
    """
    rows = [
        # Clean records.
        {"molecule_chembl_id": "CHEMBL1", "canonical_smiles": VALID_SMILES[0],
         "standard_value": 100.0, "pchembl_value": 7.0},
        {"molecule_chembl_id": "CHEMBL2", "canonical_smiles": VALID_SMILES[1],
         "standard_value": 1000.0, "pchembl_value": 6.0},
        {"molecule_chembl_id": "CHEMBL3", "canonical_smiles": VALID_SMILES[2],
         "standard_value": 50.0, "pchembl_value": 7.3},
        # Same structure as CHEMBL1 but written as the sodium salt: after
        # fragment selection these must collapse into one row.
        {"molecule_chembl_id": "CHEMBL1b", "canonical_smiles": "CC(=O)Oc1ccccc1C(=O)[O-].[Na+]",
         "standard_value": 120.0, "pchembl_value": 6.92},
        # Unparseable.
        {"molecule_chembl_id": "CHEMBL4", "canonical_smiles": "not-a-molecule",
         "standard_value": 10.0, "pchembl_value": 8.0},
        # Curator-flagged.
        {"molecule_chembl_id": "CHEMBL5", "canonical_smiles": VALID_SMILES[3],
         "standard_value": 5.0, "pchembl_value": 8.3,
         "data_validity_comment": "Outside typical range"},
        # Contains a metal: outside the element whitelist.
        {"molecule_chembl_id": "CHEMBL6", "canonical_smiles": "[Pt](Cl)(Cl)(N)N",
         "standard_value": 200.0, "pchembl_value": 6.7},
        # No usable label.
        {"molecule_chembl_id": "CHEMBL7", "canonical_smiles": VALID_SMILES[4],
         "standard_value": None, "pchembl_value": None},
        # Too small after fragment selection.
        {"molecule_chembl_id": "CHEMBL8", "canonical_smiles": "CCO",
         "standard_value": 900.0, "pchembl_value": 6.05},
    ]
    frame = pd.DataFrame(rows)
    for column in ("data_validity_comment", "standard_type", "standard_units"):
        if column not in frame.columns:
            frame[column] = None
    frame["standard_type"] = "IC50"
    frame["standard_units"] = "nM"
    return frame


@pytest.fixture
def modelling_frame() -> pd.DataFrame:
    """A featurised-shaped frame big enough to train and split on."""
    rng = np.random.default_rng(7)
    n = 60
    scaffolds = [f"scaffold_{i % 12}" for i in range(n)]
    x1 = rng.normal(350, 60, n)
    x2 = rng.normal(3.0, 1.2, n)
    # A label with real signal, so a fitted model must beat the mean baseline.
    y = 4.0 + 0.004 * x1 + 0.35 * x2 + rng.normal(0, 0.25, n)
    return pd.DataFrame(
        {
            "smiles": [VALID_SMILES[i % len(VALID_SMILES)] for i in range(n)],
            "scaffold": scaffolds,
            "mol_weight": x1,
            "clogp": x2,
            "tpsa": rng.normal(70, 20, n),
            "qed": rng.uniform(0.2, 0.9, n),
            "lipinski_violations": rng.integers(0, 3, n).astype(float),
            "veber_violations": rng.integers(0, 2, n).astype(float),
            "pains_alert": rng.integers(0, 2, n).astype(float),
            "p_activity": y,
        }
    )
