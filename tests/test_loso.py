import numpy as np
import pytest

from examples.run_synthetic_demo import make_fake_studies
from loso_example import make_loso_folds, run_loso
from loso_example.model import MLPRegressor, fit


@pytest.fixture
def small_data():
    return make_fake_studies(n_studies=4, n_people=40, n_features=10)


def test_every_row_is_used_exactly_once_per_fold(small_data):
    _, _, studies, subjects = small_data
    for fold in make_loso_folds(studies, subjects):
        rows = np.concatenate([fold.train_idx, fold.val_idx, fold.test_idx])
        assert len(rows) == len(studies)
        assert len(np.unique(rows)) == len(studies)


def test_test_rows_come_only_from_the_held_out_study(small_data):
    _, _, studies, subjects = small_data
    studies = np.asarray(studies)
    for fold in make_loso_folds(studies, subjects):
        assert set(studies[fold.test_idx]) == {fold.test_study}
        assert fold.test_study not in set(studies[fold.train_idx])
        assert fold.test_study not in set(studies[fold.val_idx])


def test_repeat_sessions_stay_on_one_side():
    # Two sessions per person: ids are repeated within each study.
    studies = np.repeat(["a", "b", "c"], 40)
    subjects = np.tile(np.repeat(np.arange(20), 2), 3).astype(str)
    for fold in make_loso_folds(studies, subjects):
        train = {(studies[i], subjects[i]) for i in fold.train_idx}
        val = {(studies[i], subjects[i]) for i in fold.val_idx}
        assert not train & val


def test_same_id_in_two_studies_is_two_people():
    # Ids 0-29 appear in every study. If people were keyed on the id alone,
    # a validation id would take its twin from the other study with it, and
    # no validation id would also show up in training. Keyed properly, some
    # of them do.
    studies = np.repeat(["a", "b", "c"], 30)
    subjects = np.tile(np.arange(30), 3).astype(str)
    fold = make_loso_folds(studies, subjects, val_fraction=0.1)[0]
    train_ids = {subjects[i] for i in fold.train_idx}
    assert any(subjects[i] in train_ids for i in fold.val_idx)


def test_mismatched_lengths_are_rejected():
    with pytest.raises(ValueError):
        make_loso_folds(["a", "b"], ["1"])


def test_same_seed_gives_the_same_scores(small_data):
    X, age, studies, subjects = small_data
    first = run_loso(X, age, studies, subjects, seed=3, max_epochs=5)
    second = run_loso(X, age, studies, subjects, seed=3, max_epochs=5)
    assert [r["mae"] for r in first] == [r["mae"] for r in second]


def test_one_result_per_study(small_data):
    X, age, studies, subjects = small_data
    results = run_loso(X, age, studies, subjects, max_epochs=3)
    assert [r["test_study"] for r in results] == sorted(set(studies))


def test_a_single_study_cannot_be_held_out():
    with pytest.raises(ValueError):
        make_loso_folds(["a"] * 10, [str(i) for i in range(10)])


def test_training_for_zero_epochs_is_rejected():
    X = np.zeros((8, 3), dtype=np.float32)
    y = np.zeros(8, dtype=np.float32)
    with pytest.raises(ValueError):
        fit(MLPRegressor(3), X, y, X, y, max_epochs=0)


def test_nan_features_give_a_readable_error():
    X = np.full((8, 3), np.nan, dtype=np.float32)
    y = np.zeros(8, dtype=np.float32)
    with pytest.raises(RuntimeError):
        fit(MLPRegressor(3), X, y, X, y, max_epochs=2)


def test_network_size_can_be_changed(small_data):
    X, age, studies, subjects = small_data
    results = run_loso(X, age, studies, subjects, max_epochs=2,
                       model_kwargs={"hidden": 8, "n_layers": 1})
    assert len(results) == len(set(studies))
