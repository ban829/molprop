"""Train/test splitting for chemical data.

A random split leaks chemistry: close analogues of a test compound sit in the
training set, and the reported error is far better than what the model achieves
on a new series. A scaffold split assigns whole Bemis-Murcko scaffolds to one
side, which is the harder and more honest estimate. Both are offered so the gap
between them can be measured and reported.
"""

from __future__ import annotations

import logging
from collections import defaultdict

import numpy as np
import pandas as pd
from sklearn.model_selection import GroupKFold, KFold, train_test_split

LOGGER = logging.getLogger(__name__)


def scaffold_split(
    frame: pd.DataFrame,
    test_size: float = 0.2,
    scaffold_column: str = "scaffold",
    seed: int = 42,
) -> tuple[pd.Index, pd.Index]:
    """Split so that no scaffold appears on both sides.

    Scaffolds are sorted largest-first and filled into the test set until it
    reaches ``test_size``; the rest go to training. Largest-first keeps the
    common series in training, where a deployed model would have them.
    """
    if scaffold_column not in frame.columns:
        raise KeyError(
            f"Column '{scaffold_column}' not found. Featurise with add_scaffold=True."
        )
    if not 0.0 < test_size < 1.0:
        raise ValueError(f"test_size must be between 0 and 1, got {test_size}")

    groups: dict[str, list] = defaultdict(list)
    for index, scaffold in frame[scaffold_column].items():
        groups[scaffold if isinstance(scaffold, str) else f"__none_{index}"].append(index)

    # Deterministic order: by group size, then by scaffold string.
    ordered = sorted(groups.items(), key=lambda kv: (-len(kv[1]), kv[0]))

    n_target_test = int(round(len(frame) * test_size))
    test_indices: list = []
    train_indices: list = []

    rng = np.random.default_rng(seed)
    # Put the single largest scaffolds in train, then alternate filling test to
    # the target size. The shuffle below only breaks ties among equal-size groups.
    sizes = [len(members) for _, members in ordered]
    tie_noise = rng.permutation(len(ordered))
    ordered = [
        ordered[i]
        for i in sorted(range(len(ordered)), key=lambda i: (-sizes[i], tie_noise[i]))
    ]

    for _, members in ordered:
        if len(test_indices) + len(members) <= n_target_test:
            test_indices.extend(members)
        else:
            train_indices.extend(members)

    # Guard against a degenerate split when one scaffold dominates.
    if not test_indices or not train_indices:
        LOGGER.warning(
            "Scaffold split produced an empty side (%d train / %d test); "
            "falling back to a random split.",
            len(train_indices),
            len(test_indices),
        )
        return random_split(frame, test_size=test_size, seed=seed)

    LOGGER.info(
        "Scaffold split: %d train / %d test across %d scaffolds",
        len(train_indices),
        len(test_indices),
        len(groups),
    )
    return pd.Index(train_indices), pd.Index(test_indices)


def random_split(
    frame: pd.DataFrame, test_size: float = 0.2, seed: int = 42
) -> tuple[pd.Index, pd.Index]:
    """Plain random split. Optimistic on chemical data; use for comparison."""
    train_index, test_index = train_test_split(
        frame.index, test_size=test_size, random_state=seed, shuffle=True
    )
    return pd.Index(train_index), pd.Index(test_index)


def make_split(
    frame: pd.DataFrame,
    strategy: str = "scaffold",
    test_size: float = 0.2,
    seed: int = 42,
) -> tuple[pd.Index, pd.Index]:
    """Dispatch to the configured split strategy."""
    if strategy == "scaffold":
        return scaffold_split(frame, test_size=test_size, seed=seed)
    if strategy == "random":
        return random_split(frame, test_size=test_size, seed=seed)
    raise ValueError(f"Unknown split strategy '{strategy}'. Use 'scaffold' or 'random'.")


def cv_splitter(
    frame: pd.DataFrame,
    n_folds: int = 5,
    strategy: str = "scaffold",
    scaffold_column: str = "scaffold",
    seed: int = 42,
):
    """Cross-validation splitter matching the hold-out strategy.

    Returns ``(splitter, groups)``. For the scaffold strategy this is a
    ``GroupKFold`` keyed on scaffold, so cross-validation scores are comparable
    with the hold-out score instead of being systematically better.
    """
    if strategy == "scaffold":
        if scaffold_column not in frame.columns:
            raise KeyError(f"Column '{scaffold_column}' not found for grouped CV.")
        groups = frame[scaffold_column].fillna("__none__").to_numpy()
        n_groups = len(np.unique(groups))
        folds = min(n_folds, n_groups)
        if folds < 2:
            LOGGER.warning("Only %d scaffold group(s); using plain KFold.", n_groups)
            return KFold(n_splits=min(n_folds, len(frame)), shuffle=True, random_state=seed), None
        if folds < n_folds:
            LOGGER.warning("Reduced CV folds from %d to %d (scaffold count).", n_folds, folds)
        return GroupKFold(n_splits=folds), groups
    return KFold(n_splits=n_folds, shuffle=True, random_state=seed), None


def annotate_split(
    frame: pd.DataFrame, train_index: pd.Index, test_index: pd.Index
) -> pd.DataFrame:
    """Add a ``split`` column so the assignment is saved with the features."""
    annotated = frame.copy()
    annotated["split"] = "unassigned"
    annotated.loc[train_index, "split"] = "train"
    annotated.loc[test_index, "split"] = "test"
    return annotated
