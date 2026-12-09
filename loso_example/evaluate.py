"""Run a model across every leave-one-study-out fold and score it."""
import numpy as np
from sklearn.preprocessing import StandardScaler

from .model import MLPRegressor, fit, predict, seed_everything
from .splits import make_loso_folds


def mae(y_true, y_pred):
    """Mean absolute error, in whatever units the inputs are in (years)."""
    return float(np.mean(np.abs(np.asarray(y_true) - np.asarray(y_pred))))


def correlation(y_true, y_pred):
    """Pearson r, or NaN when either side is constant."""
    if np.std(y_true) == 0 or np.std(y_pred) == 0:
        return float("nan")
    return float(np.corrcoef(y_true, y_pred)[0, 1])


def run_loso(X, age, studies, subjects, *, seed=0, device="cpu",
             model_kwargs=None, **fit_kwargs):
    """Train on four studies, test on the fifth, for every study in turn.

    Anything learned from the data (feature scaling, the age mean and
    spread) comes from the training rows only. `model_kwargs` sets the
    network size (see `MLPRegressor`); any other keyword arguments go to
    `model.fit`, so learning rate, patience and so on can be changed too.

    The same seed is used for every fold. Returns a list of dicts, one per
    held-out study.
    """
    X = np.asarray(X, dtype=np.float32)
    age = np.asarray(age, dtype=np.float32)
    results = []

    for fold in make_loso_folds(studies, subjects, seed=seed):
        scaler = StandardScaler().fit(X[fold.train_idx])
        X_tr, X_va, X_te = (
            scaler.transform(X[idx]).astype(np.float32)
            for idx in (fold.train_idx, fold.val_idx, fold.test_idx)
        )

        age_mean = age[fold.train_idx].mean()
        age_std = age[fold.train_idx].std() or 1.0
        z_tr = ((age[fold.train_idx] - age_mean) / age_std).astype(np.float32)
        z_va = ((age[fold.val_idx] - age_mean) / age_std).astype(np.float32)

        seed_everything(seed)
        model = MLPRegressor(X.shape[1], **(model_kwargs or {}))
        model, best_epoch = fit(
            model, X_tr, z_tr, X_va, z_va, device=device, seed=seed,
            **fit_kwargs
        )

        pred = predict(model, X_te, device) * age_std + age_mean
        truth = age[fold.test_idx]
        results.append({
            "test_study": fold.test_study,
            "n_test": len(fold.test_idx),
            "best_epoch": best_epoch,
            "mae": mae(truth, pred),
            "r": correlation(truth, pred),
        })
    return results
