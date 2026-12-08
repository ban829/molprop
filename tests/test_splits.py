"""Tests for the splitting strategies.

The property that matters: a scaffold must never appear on both sides of the
split. Everything else about the split is a detail; this one is what makes the
reported error honest.
"""

from __future__ import annotations

import pandas as pd
import pytest

from molprop.splits import (
    annotate_split,
    cv_splitter,
    make_split,
    random_split,
    scaffold_split,
)


class TestScaffoldSplit:
    def test_no_scaffold_appears_on_both_sides(self, modelling_frame) -> None:
        train_index, test_index = scaffold_split(modelling_frame, test_size=0.3)
        train_scaffolds = set(modelling_frame.loc[train_index, "scaffold"])
        test_scaffolds = set(modelling_frame.loc[test_index, "scaffold"])
        assert train_scaffolds.isdisjoint(test_scaffolds)

    def test_split_covers_every_row_exactly_once(self, modelling_frame) -> None:
        train_index, test_index = scaffold_split(modelling_frame, test_size=0.2)
        assert len(train_index) + len(test_index) == len(modelling_frame)
        assert set(train_index).isdisjoint(set(test_index))

    def test_test_size_is_approximately_respected(self, modelling_frame) -> None:
        _, test_index = scaffold_split(modelling_frame, test_size=0.25)
        fraction = len(test_index) / len(modelling_frame)
        # Whole scaffolds move together, so the split is only approximate.
        assert 0.1 <= fraction <= 0.4

    def test_is_deterministic_for_a_given_seed(self, modelling_frame) -> None:
        first = scaffold_split(modelling_frame, test_size=0.2, seed=1)
        second = scaffold_split(modelling_frame, test_size=0.2, seed=1)
        assert list(first[0]) == list(second[0])
        assert list(first[1]) == list(second[1])

    def test_missing_scaffold_column_raises(self) -> None:
        frame = pd.DataFrame({"x": [1, 2, 3]})
        with pytest.raises(KeyError, match="scaffold"):
            scaffold_split(frame)

    def test_invalid_test_size_raises(self, modelling_frame) -> None:
        with pytest.raises(ValueError, match="between 0 and 1"):
            scaffold_split(modelling_frame, test_size=1.5)

    def test_single_scaffold_falls_back_without_raising(self) -> None:
        frame = pd.DataFrame({"scaffold": ["only_one"] * 20, "p_activity": range(20)})
        train_index, test_index = scaffold_split(frame, test_size=0.2)
        assert len(train_index) > 0 and len(test_index) > 0


class TestRandomSplit:
    def test_sizes_are_correct(self, modelling_frame) -> None:
        train_index, test_index = random_split(modelling_frame, test_size=0.2)
        assert len(test_index) == pytest.approx(len(modelling_frame) * 0.2, abs=1)
        assert len(train_index) + len(test_index) == len(modelling_frame)

    def test_random_split_usually_leaks_scaffolds(self, modelling_frame) -> None:
        # This is the behaviour the scaffold split exists to avoid.
        train_index, test_index = random_split(modelling_frame, test_size=0.3, seed=0)
        train_scaffolds = set(modelling_frame.loc[train_index, "scaffold"])
        test_scaffolds = set(modelling_frame.loc[test_index, "scaffold"])
        assert train_scaffolds & test_scaffolds


class TestDispatchAndCV:
    def test_make_split_dispatches_both_strategies(self, modelling_frame) -> None:
        for strategy in ("scaffold", "random"):
            train_index, test_index = make_split(modelling_frame, strategy=strategy)
            assert len(train_index) > 0 and len(test_index) > 0

    def test_unknown_strategy_raises(self, modelling_frame) -> None:
        with pytest.raises(ValueError, match="Unknown split strategy"):
            make_split(modelling_frame, strategy="stratified-by-vibes")

    def test_scaffold_cv_returns_groups(self, modelling_frame) -> None:
        splitter, groups = cv_splitter(modelling_frame, n_folds=4, strategy="scaffold")
        assert groups is not None
        assert len(groups) == len(modelling_frame)
        assert splitter.get_n_splits() <= 4

    def test_cv_folds_never_split_a_scaffold(self, modelling_frame) -> None:
        splitter, groups = cv_splitter(modelling_frame, n_folds=4, strategy="scaffold")
        for train_positions, test_positions in splitter.split(modelling_frame, groups=groups):
            assert set(groups[train_positions]).isdisjoint(set(groups[test_positions]))

    def test_random_cv_returns_no_groups(self, modelling_frame) -> None:
        splitter, groups = cv_splitter(modelling_frame, n_folds=5, strategy="random")
        assert groups is None
        assert splitter.get_n_splits() == 5


class TestAnnotateSplit:
    def test_every_row_is_labelled(self, modelling_frame) -> None:
        train_index, test_index = make_split(modelling_frame)
        annotated = annotate_split(modelling_frame, train_index, test_index)
        assert set(annotated["split"].unique()) <= {"train", "test"}
        assert "unassigned" not in annotated["split"].values

    def test_original_frame_is_not_mutated(self, modelling_frame) -> None:
        train_index, test_index = make_split(modelling_frame)
        annotate_split(modelling_frame, train_index, test_index)
        assert "split" not in modelling_frame.columns
