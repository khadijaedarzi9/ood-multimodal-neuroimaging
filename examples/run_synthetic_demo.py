"""Try the evaluation loop on made-up data (no real data needed).

Each fake study has the same age signal in its features, plus a shift of
its own. That mimics scanner or site differences and gives the held-out
error something to react to. Run it from the repository root:

    python -m examples.run_synthetic_demo
"""
import argparse

import numpy as np

from loso_example import run_loso


def make_fake_studies(n_studies=5, n_people=120, n_features=30, seed=0):
    """Return features, ages, study labels and subject ids for fake data.

    Subject ids restart in every study on purpose, as they do in real
    cohorts, so the split code has to cope with the same id appearing twice.
    """
    rng = np.random.default_rng(seed)
    weights = rng.normal(size=n_features)

    X, age, studies, subjects = [], [], [], []
    for s in range(n_studies):
        shift = rng.normal(scale=0.5, size=n_features)
        years = rng.uniform(6, 22, size=n_people)
        signal = np.outer(years - 14, weights) / 8
        noise = rng.normal(scale=1.0, size=(n_people, n_features))
        X.append(signal + shift + noise)
        age.append(years)
        studies += [f"study_{s}"] * n_people
        subjects += [f"sub-{i:03d}" for i in range(n_people)]

    return np.vstack(X), np.concatenate(age), studies, subjects


def main():
    """Parse the options, run the evaluation and print a small table."""
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--epochs", type=int, default=60)
    args = parser.parse_args()

    X, age, studies, subjects = make_fake_studies(seed=args.seed)
    results = run_loso(
        X, age, studies, subjects, seed=args.seed, max_epochs=args.epochs
    )

    print(f"{'held-out':<10}{'n':>5}{'epoch':>7}{'MAE (y)':>10}{'r':>7}")
    for r in results:
        print(f"{r['test_study']:<10}{r['n_test']:>5}{r['best_epoch']:>7}"
              f"{r['mae']:>10.2f}{r['r']:>7.2f}")
    print(f"mean MAE over studies: "
          f"{np.mean([r['mae'] for r in results]):.2f} years")


if __name__ == "__main__":
    main()
