"""Molecular featurisation with RDKit.

Two feature blocks, usable together or alone:

* **Descriptors** - interpretable physicochemical and ADMET-relevant properties
  (molecular weight, cLogP, TPSA, H-bond counts, rotatable bonds, QED, ...).
  These are what a medicinal chemist can argue with.
* **Morgan fingerprint** - a hashed circular substructure fingerprint that
  captures local chemistry the descriptors miss.

The descriptor block also carries the drug-likeness rule counts used later for
prioritisation, so the rules are computed once from one definition.
"""

from __future__ import annotations

import logging
from typing import Any, Callable, Iterable

import numpy as np
import pandas as pd
from rdkit import Chem, DataStructs
from rdkit.Chem import (
    Crippen,
    Descriptors,
    Lipinski,
    QED,
    rdFingerprintGenerator,
    rdMolDescriptors,
)
from rdkit.Chem.FilterCatalog import FilterCatalog, FilterCatalogParams
from rdkit.Chem.Scaffolds import MurckoScaffold

LOGGER = logging.getLogger(__name__)

# Interpretable descriptors. Keeping this list explicit (rather than using all
# ~210 RDKit descriptors) keeps the feature matrix readable and stable across
# RDKit versions.
DESCRIPTOR_FUNCTIONS: dict[str, Callable[[Chem.Mol], float]] = {
    "mol_weight": Descriptors.MolWt,
    "heavy_atoms": lambda m: float(m.GetNumHeavyAtoms()),
    "clogp": Crippen.MolLogP,
    "molar_refractivity": Crippen.MolMR,
    "tpsa": rdMolDescriptors.CalcTPSA,
    "h_bond_donors": Lipinski.NumHDonors,
    "h_bond_acceptors": Lipinski.NumHAcceptors,
    "rotatable_bonds": Lipinski.NumRotatableBonds,
    "rings": lambda m: float(rdMolDescriptors.CalcNumRings(m)),
    "aromatic_rings": lambda m: float(rdMolDescriptors.CalcNumAromaticRings(m)),
    "aliphatic_rings": lambda m: float(rdMolDescriptors.CalcNumAliphaticRings(m)),
    "heteroatoms": lambda m: float(rdMolDescriptors.CalcNumHeteroatoms(m)),
    "fraction_csp3": rdMolDescriptors.CalcFractionCSP3,
    "stereocentres": lambda m: float(
        rdMolDescriptors.CalcNumAtomStereoCenters(Chem.AddHs(m))
        if m.GetNumAtoms() else 0.0
    ),
    "formal_charge": lambda m: float(Chem.GetFormalCharge(m)),
    "qed": QED.qed,
    "balaban_j": Descriptors.BalabanJ,
    "bertz_complexity": Descriptors.BertzCT,
    "heavy_atom_mol_weight": Descriptors.HeavyAtomMolWt,
    "valence_electrons": Descriptors.NumValenceElectrons,
    "radical_electrons": Descriptors.NumRadicalElectrons,
}


def _pains_catalog() -> FilterCatalog:
    """PAINS A/B/C filters: substructures that assay-interfere promiscuously."""
    params = FilterCatalogParams()
    params.AddCatalog(FilterCatalogParams.FilterCatalogs.PAINS_A)
    params.AddCatalog(FilterCatalogParams.FilterCatalogs.PAINS_B)
    params.AddCatalog(FilterCatalogParams.FilterCatalogs.PAINS_C)
    return FilterCatalog(params)


_PAINS = _pains_catalog()


def lipinski_violations(mol: Chem.Mol) -> int:
    """Count Lipinski rule-of-five violations (0-4). 0-1 is conventionally fine."""
    violations = 0
    if Descriptors.MolWt(mol) > 500:
        violations += 1
    if Crippen.MolLogP(mol) > 5:
        violations += 1
    if Lipinski.NumHDonors(mol) > 5:
        violations += 1
    if Lipinski.NumHAcceptors(mol) > 10:
        violations += 1
    return violations


def veber_violations(mol: Chem.Mol) -> int:
    """Veber oral-bioavailability rules: rotatable bonds <= 10 and TPSA <= 140."""
    violations = 0
    if Lipinski.NumRotatableBonds(mol) > 10:
        violations += 1
    if rdMolDescriptors.CalcTPSA(mol) > 140:
        violations += 1
    return violations


def has_pains_alert(mol: Chem.Mol) -> bool:
    """True if the molecule matches a PAINS substructure."""
    try:
        return bool(_PAINS.HasMatch(mol))
    except Exception:  # noqa: BLE001 - catalog matching can fail on odd molecules
        return False


def murcko_scaffold(mol: Chem.Mol, generic: bool = False) -> str:
    """Bemis-Murcko scaffold as SMILES. Used for scaffold-aware splitting.

    ``generic=True`` collapses atom types and bond orders to a carbon skeleton,
    grouping more molecules per scaffold.
    """
    try:
        scaffold = MurckoScaffold.GetScaffoldForMol(mol)
        if generic:
            scaffold = MurckoScaffold.MakeScaffoldGeneric(scaffold)
        return Chem.MolToSmiles(scaffold, canonical=True)
    except Exception:  # noqa: BLE001
        # An acyclic molecule has an empty scaffold; treat it as its own group.
        return Chem.MolToSmiles(mol, canonical=True)


def compute_descriptors(mol: Chem.Mol) -> dict[str, float]:
    """All descriptors plus the rule counts, for one molecule."""
    values: dict[str, float] = {}
    for name, function in DESCRIPTOR_FUNCTIONS.items():
        try:
            values[name] = float(function(mol))
        except Exception:  # noqa: BLE001 - a single descriptor must not kill the row
            values[name] = float("nan")
    values["lipinski_violations"] = float(lipinski_violations(mol))
    values["veber_violations"] = float(veber_violations(mol))
    values["pains_alert"] = float(has_pains_alert(mol))
    return values


def morgan_fingerprint(
    mol: Chem.Mol, radius: int = 2, n_bits: int = 2048
) -> np.ndarray:
    """Morgan fingerprint as a dense 0/1 array of length ``n_bits``."""
    generator = rdFingerprintGenerator.GetMorganGenerator(radius=radius, fpSize=n_bits)
    bit_vector = generator.GetFingerprint(mol)
    array = np.zeros((n_bits,), dtype=np.uint8)
    DataStructs.ConvertToNumpyArray(bit_vector, array)
    return array


def featurise_smiles(
    smiles: Iterable[str],
    use_descriptors: bool = True,
    use_fingerprint: bool = True,
    fingerprint_radius: int = 2,
    fingerprint_bits: int = 2048,
    add_scaffold: bool = True,
) -> pd.DataFrame:
    """Featurise a list of SMILES.

    Returns one row per input in input order. Rows whose SMILES cannot be
    parsed are kept with NaN features and ``valid=False``, so the caller can
    decide whether to drop them and the row count never silently changes.
    """
    smiles_list = list(smiles)
    if not smiles_list:
        raise ValueError("No SMILES provided to featurise.")
    if not (use_descriptors or use_fingerprint):
        raise ValueError("Enable at least one of use_descriptors / use_fingerprint.")

    descriptor_rows: list[dict[str, float]] = []
    fingerprint_rows: list[np.ndarray] = []
    scaffolds: list[str | None] = []
    valid_flags: list[bool] = []

    descriptor_names = list(DESCRIPTOR_FUNCTIONS) + [
        "lipinski_violations",
        "veber_violations",
        "pains_alert",
    ]
    nan_descriptors = {name: float("nan") for name in descriptor_names}

    for item in smiles_list:
        mol = Chem.MolFromSmiles(item) if isinstance(item, str) and item else None
        if mol is None:
            valid_flags.append(False)
            if use_descriptors:
                descriptor_rows.append(dict(nan_descriptors))
            if use_fingerprint:
                fingerprint_rows.append(np.zeros((fingerprint_bits,), dtype=np.uint8))
            scaffolds.append(None)
            continue

        valid_flags.append(True)
        if use_descriptors:
            descriptor_rows.append(compute_descriptors(mol))
        if use_fingerprint:
            fingerprint_rows.append(
                morgan_fingerprint(mol, fingerprint_radius, fingerprint_bits)
            )
        scaffolds.append(murcko_scaffold(mol) if add_scaffold else None)

    blocks: list[pd.DataFrame] = []
    if use_descriptors:
        blocks.append(pd.DataFrame(descriptor_rows))
    if use_fingerprint:
        blocks.append(
            pd.DataFrame(
                np.vstack(fingerprint_rows),
                columns=[f"fp_{i}" for i in range(fingerprint_bits)],
            )
        )

    features = pd.concat(blocks, axis=1)
    features.insert(0, "smiles", smiles_list)
    features["valid"] = valid_flags
    if add_scaffold:
        features["scaffold"] = scaffolds

    n_invalid = valid_flags.count(False)
    if n_invalid:
        LOGGER.warning("%d of %d SMILES could not be parsed", n_invalid, len(smiles_list))
    return features


def featurise_from_config(
    frame: pd.DataFrame, config_section: dict[str, Any], smiles_column: str = "smiles"
) -> pd.DataFrame:
    """Featurise a curated frame, carrying its label columns through."""
    if smiles_column not in frame.columns:
        raise KeyError(f"Column '{smiles_column}' not found in input frame.")

    features = featurise_smiles(
        frame[smiles_column].tolist(),
        use_descriptors=config_section.get("use_descriptors", True),
        use_fingerprint=config_section.get("use_fingerprint", True),
        fingerprint_radius=config_section.get("fingerprint_radius", 2),
        fingerprint_bits=config_section.get("fingerprint_bits", 2048),
    )

    carry = [
        column
        for column in ("molecule_chembl_id", "inchikey", "p_activity", "n_measurements")
        if column in frame.columns
    ]
    if carry:
        features = pd.concat(
            [frame[carry].reset_index(drop=True), features.drop(columns=["smiles"])],
            axis=1,
        )
        features.insert(0, "smiles", frame[smiles_column].reset_index(drop=True))

    before = len(features)
    features = features.loc[features["valid"]].drop(columns=["valid"]).reset_index(drop=True)
    if len(features) < before:
        LOGGER.info("Dropped %d unparseable rows during featurisation", before - len(features))
    return features


def feature_columns(frame: pd.DataFrame) -> list[str]:
    """Numeric model inputs: everything but identifiers, labels and metadata."""
    excluded = {
        "smiles",
        "scaffold",
        "inchikey",
        "group_key",
        "molecule_chembl_id",
        "p_activity",
        "p_activity_std",
        "p_activity_spread",
        "n_measurements",
        "is_active",
        "valid",
        "split",
    }
    return [
        column
        for column in frame.columns
        if column not in excluded and pd.api.types.is_numeric_dtype(frame[column])
    ]
