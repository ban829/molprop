"""Structure standardisation and label curation with RDKit.

Raw ChEMBL records cannot go straight into a model. The same compound appears
as several salts, charge states and duplicate measurements, and some records
are unparseable or out of scope. This module turns them into one row per
distinct structure with one aggregated label, and reports what it dropped and
why, so the attrition is auditable rather than silent.

Order matters: fragment choice, then neutralisation, then normalisation, then
the canonical InChIKey used for deduplication.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from rdkit import Chem, RDLogger
from rdkit.Chem import inchi
from rdkit.Chem.MolStandardize import rdMolStandardize

LOGGER = logging.getLogger(__name__)

# RDKit is loud about every parse failure; we count them ourselves instead.
RDLogger.DisableLog("rdApp.*")

DEFAULT_ALLOWED_ELEMENTS = frozenset(
    {"H", "B", "C", "N", "O", "F", "P", "S", "Cl", "Br", "I", "Se"}
)

# ChEMBL curator flags that mark a value as untrustworthy.
SUSPECT_VALIDITY_COMMENTS = {
    "Outside typical range",
    "Potential author error",
    "Potential missing data",
    "Potential transcription error",
    "Non standard unit for type",
}


@dataclass
class StandardisationReport:
    """Counts of what happened to the input rows."""

    n_input: int = 0
    n_unparseable: int = 0
    n_disallowed_elements: int = 0
    n_size_filtered: int = 0
    n_suspect_value: int = 0
    n_missing_label: int = 0
    n_inconsistent_duplicates: int = 0
    n_unique_structures: int = 0
    notes: list[str] = field(default_factory=list)

    def as_dict(self) -> dict[str, Any]:
        return {
            "n_input": self.n_input,
            "n_unparseable": self.n_unparseable,
            "n_disallowed_elements": self.n_disallowed_elements,
            "n_size_filtered": self.n_size_filtered,
            "n_suspect_value": self.n_suspect_value,
            "n_missing_label": self.n_missing_label,
            "n_inconsistent_duplicates": self.n_inconsistent_duplicates,
            "n_unique_structures": self.n_unique_structures,
            "notes": self.notes,
        }


class MoleculeStandardiser:
    """Applies a fixed, documented sequence of RDKit cleanup steps."""

    def __init__(
        self,
        keep_largest_fragment: bool = True,
        neutralise: bool = True,
        canonical_tautomer: bool = False,
        min_heavy_atoms: int = 8,
        max_heavy_atoms: int = 70,
        allowed_elements: set[str] | frozenset[str] | list[str] | None = None,
    ) -> None:
        self.keep_largest_fragment = keep_largest_fragment
        self.neutralise = neutralise
        self.canonical_tautomer = canonical_tautomer
        self.min_heavy_atoms = min_heavy_atoms
        self.max_heavy_atoms = max_heavy_atoms
        self.allowed_elements = (
            frozenset(allowed_elements) if allowed_elements else DEFAULT_ALLOWED_ELEMENTS
        )

        # Build the RDKit helpers once; they are not cheap to construct.
        self._normaliser = rdMolStandardize.Normalizer()
        self._fragment_chooser = rdMolStandardize.LargestFragmentChooser()
        self._uncharger = rdMolStandardize.Uncharger()
        self._tautomer_enumerator = (
            rdMolStandardize.TautomerEnumerator() if canonical_tautomer else None
        )

    def standardise_mol(self, mol: Chem.Mol | None) -> Chem.Mol | None:
        """Clean one molecule. Returns ``None`` if it cannot be standardised."""
        if mol is None:
            return None
        try:
            work = Chem.Mol(mol)
            if self.keep_largest_fragment:
                work = self._fragment_chooser.choose(work)
            if work is None:
                return None
            if self.neutralise:
                work = self._uncharger.uncharge(work)
            work = self._normaliser.normalize(work)
            if self._tautomer_enumerator is not None:
                work = self._tautomer_enumerator.Canonicalize(work)
            Chem.SanitizeMol(work)
            return work
        except (Chem.AtomValenceException, Chem.KekulizeException, ValueError, RuntimeError):
            return None

    def standardise_smiles(self, smiles: str | None) -> tuple[str | None, str | None]:
        """Return ``(canonical_smiles, inchikey)``, or ``(None, None)`` on failure."""
        if not smiles or not isinstance(smiles, str):
            return None, None
        mol = Chem.MolFromSmiles(smiles)
        clean = self.standardise_mol(mol)
        if clean is None:
            return None, None
        try:
            key = inchi.MolToInchiKey(clean)
        except Exception:  # noqa: BLE001 - InChI generation can fail on odd valences
            key = None
        return Chem.MolToSmiles(clean, canonical=True), key

    def passes_filters(self, mol: Chem.Mol) -> tuple[bool, str | None]:
        """Check element whitelist and heavy-atom bounds."""
        elements = {atom.GetSymbol() for atom in mol.GetAtoms()}
        disallowed = elements - self.allowed_elements
        if disallowed:
            return False, f"disallowed_elements:{','.join(sorted(disallowed))}"
        n_heavy = mol.GetNumHeavyAtoms()
        if n_heavy < self.min_heavy_atoms:
            return False, "too_small"
        if n_heavy > self.max_heavy_atoms:
            return False, "too_large"
        return True, None


def nm_to_p_activity(value_nm: float) -> float:
    """Convert an activity in nM to pActivity = -log10(molar value).

    1 nM -> 9.0, 1 uM -> 6.0, 10 uM -> 5.0. Non-positive values have no
    logarithm and return NaN rather than raising, so one bad row cannot stop
    a whole run.
    """
    if value_nm is None or not np.isfinite(value_nm) or value_nm <= 0:
        return float("nan")
    return float(-np.log10(value_nm * 1e-9))


def curate_activities(
    frame: pd.DataFrame,
    standardiser: MoleculeStandardiser | None = None,
    duplicate_policy: str = "median",
    max_duplicate_spread: float | None = 1.0,
    drop_suspect_values: bool = True,
) -> tuple[pd.DataFrame, StandardisationReport]:
    """Turn raw activity rows into one curated row per unique structure."""
    standardiser = standardiser or MoleculeStandardiser()
    report = StandardisationReport(n_input=len(frame))

    if frame.empty:
        raise ValueError("No input rows to curate.")

    work = frame.copy()

    # 1. Drop records the ChEMBL curators flagged as suspect.
    if drop_suspect_values and "data_validity_comment" in work.columns:
        suspect = work["data_validity_comment"].isin(SUSPECT_VALIDITY_COMMENTS)
        report.n_suspect_value = int(suspect.sum())
        work = work.loc[~suspect]

    # 2. Build the regression label. Prefer ChEMBL's own pchembl_value, which is
    #    already unit-checked; fall back to converting standard_value in nM.
    if "pchembl_value" in work.columns:
        label = pd.to_numeric(work["pchembl_value"], errors="coerce")
    else:
        label = pd.Series(np.nan, index=work.index, dtype=float)
    if "standard_value" in work.columns:
        fallback = pd.to_numeric(work["standard_value"], errors="coerce").map(
            nm_to_p_activity
        )
        label = label.fillna(fallback)
    work = work.assign(p_activity=label)

    missing_label = work["p_activity"].isna()
    report.n_missing_label = int(missing_label.sum())
    work = work.loc[~missing_label]

    # 3. Standardise structures and apply the structural filters.
    canonical_smiles: list[str | None] = []
    inchikeys: list[str | None] = []
    reasons: list[str | None] = []

    for smiles in work.get("canonical_smiles", pd.Series(dtype=object)):
        mol = Chem.MolFromSmiles(smiles) if isinstance(smiles, str) and smiles else None
        clean = standardiser.standardise_mol(mol)
        if clean is None:
            canonical_smiles.append(None)
            inchikeys.append(None)
            reasons.append("unparseable")
            continue
        ok, reason = standardiser.passes_filters(clean)
        if not ok:
            canonical_smiles.append(None)
            inchikeys.append(None)
            reasons.append(reason)
            continue
        try:
            key = inchi.MolToInchiKey(clean)
        except Exception:  # noqa: BLE001
            key = None
        canonical_smiles.append(Chem.MolToSmiles(clean, canonical=True))
        inchikeys.append(key)
        reasons.append(None)

    work = work.assign(
        std_smiles=canonical_smiles, inchikey=inchikeys, drop_reason=reasons
    )

    report.n_unparseable = int((work["drop_reason"] == "unparseable").sum())
    report.n_disallowed_elements = int(
        work["drop_reason"].fillna("").str.startswith("disallowed_elements").sum()
    )
    report.n_size_filtered = int(
        work["drop_reason"].isin(["too_small", "too_large"]).sum()
    )
    work = work.loc[work["drop_reason"].isna()].drop(columns=["drop_reason"])

    if work.empty:
        raise ValueError(
            "Every row was filtered out during standardisation. "
            "Loosen standardise.* in the config or check the input SMILES."
        )

    # 4. Aggregate replicate measurements of the same structure.
    group_key = "inchikey" if work["inchikey"].notna().all() else "std_smiles"
    grouped = work.groupby(group_key, sort=False)

    aggregated = grouped.agg(
        std_smiles=("std_smiles", "first"),
        molecule_chembl_id=("molecule_chembl_id", "first"),
        p_activity_median=("p_activity", "median"),
        p_activity_mean=("p_activity", "mean"),
        p_activity_max=("p_activity", "max"),
        p_activity_first=("p_activity", "first"),
        p_activity_std=("p_activity", "std"),
        p_activity_spread=("p_activity", lambda s: float(s.max() - s.min())),
        n_measurements=("p_activity", "size"),
    ).reset_index()

    policy_column = {
        "median": "p_activity_median",
        "mean": "p_activity_mean",
        "max": "p_activity_max",
        "first": "p_activity_first",
    }.get(duplicate_policy)
    if policy_column is None:
        raise ValueError(
            f"Unknown duplicate_policy '{duplicate_policy}'. "
            "Use median, mean, max or first."
        )
    aggregated["p_activity"] = aggregated[policy_column]

    # 5. Drop structures whose replicates disagree too much to trust.
    if max_duplicate_spread is not None:
        inconsistent = (aggregated["n_measurements"] > 1) & (
            aggregated["p_activity_spread"] > max_duplicate_spread
        )
        report.n_inconsistent_duplicates = int(inconsistent.sum())
        aggregated = aggregated.loc[~inconsistent]

    if aggregated.empty:
        raise ValueError(
            "Every structure was filtered out while aggregating replicates: all of them "
            f"had replicate pActivity values spread by more than {max_duplicate_spread} "
            "log units. Raise standardise.max_duplicate_spread or set it to null."
        )

    keep_columns = [
        group_key,
        "std_smiles",
        "molecule_chembl_id",
        "p_activity",
        "p_activity_std",
        "p_activity_spread",
        "n_measurements",
    ]
    result = (
        aggregated[keep_columns]
        .rename(columns={"std_smiles": "smiles"})
        .sort_values("p_activity", ascending=False)
        .reset_index(drop=True)
    )
    if group_key != "inchikey":
        result = result.rename(columns={group_key: "group_key"})

    report.n_unique_structures = len(result)
    report.notes.append(f"deduplicated on {group_key} with policy '{duplicate_policy}'")
    LOGGER.info(
        "Curation: %d raw rows -> %d unique structures", report.n_input, len(result)
    )
    return result, report


def curate_from_config(
    raw_frame: pd.DataFrame, config_section: dict[str, Any]
) -> tuple[pd.DataFrame, StandardisationReport]:
    """Build a standardiser from a config section and run curation."""
    standardiser = MoleculeStandardiser(
        keep_largest_fragment=config_section.get("keep_largest_fragment", True),
        neutralise=config_section.get("neutralise", True),
        canonical_tautomer=config_section.get("canonical_tautomer", False),
        min_heavy_atoms=config_section.get("min_heavy_atoms", 8),
        max_heavy_atoms=config_section.get("max_heavy_atoms", 70),
        allowed_elements=config_section.get("allowed_elements"),
    )
    return curate_activities(
        raw_frame,
        standardiser=standardiser,
        duplicate_policy=config_section.get("duplicate_policy", "median"),
        max_duplicate_spread=config_section.get("max_duplicate_spread", 1.0),
    )


def write_curated(frame: pd.DataFrame, path: str | Path) -> Path:
    out_path = Path(path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    frame.to_csv(out_path, index=False)
    LOGGER.info("Wrote %d curated structures to %s", len(frame), out_path)
    return out_path
