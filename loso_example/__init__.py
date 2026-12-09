"""A small, self-contained example of leave-one-study-out evaluation."""
from .evaluate import run_loso
from .splits import Fold, make_loso_folds

__all__ = ["Fold", "make_loso_folds", "run_loso"]
