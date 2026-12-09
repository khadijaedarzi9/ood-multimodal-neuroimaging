"""Leave-one-study-out splits.

Each study takes a turn as the test set. From the studies that remain we
set aside a slice of *people* for validation, not a slice of rows. Someone
who was scanned in more than one session should never end up on both sides
of a split, otherwise the validation score looks better than it should.
"""
from dataclasses import dataclass

import numpy as np
from sklearn.model_selection import train_test_split


@dataclass(frozen=True)
class Fold:
    """Row indices for one held-out study."""

    test_study: str
    train_idx: np.ndarray
    val_idx: np.ndarray
    test_idx: np.ndarray


def make_loso_folds(studies, subjects, val_fraction=0.1, seed=0):
    """Return one Fold per study, in alphabetical order of study name.

    `studies` and `subjects` hold one entry per row. A subject id only has
    to be unique within its own study.
    """
    studies = np.asarray(studies)
    subjects = np.asarray(subjects)
    if studies.shape != subjects.shape:
        raise ValueError("studies and subjects must have the same length")
    if len(np.unique(studies)) < 2:
        raise ValueError("need at least two studies to hold one out")

    # One key per person. Joining on the study stops two different people
    # from different studies being merged just because their ids match.
    person = np.char.add(
        np.char.add(studies.astype(str), "|"), subjects.astype(str)
    )

    folds = []
    for held_out in sorted(np.unique(studies)):
        is_test = studies == held_out
        pool = np.flatnonzero(~is_test)

        people, first_row = np.unique(person[pool], return_index=True)
        people_study = studies[pool][first_row]
        try:
            _, val_people = train_test_split(
                people,
                test_size=val_fraction,
                stratify=people_study,
                random_state=seed,
            )
        except ValueError:
            # Happens when a study is too small to stratify on.
            _, val_people = train_test_split(
                people, test_size=val_fraction, random_state=seed
            )

        in_val = np.isin(person[pool], val_people)
        folds.append(
            Fold(
                test_study=str(held_out),
                train_idx=pool[~in_val],
                val_idx=pool[in_val],
                test_idx=np.flatnonzero(is_test),
            )
        )
    return folds
