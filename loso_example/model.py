"""A small MLP regressor and a training loop with early stopping."""
import random

import numpy as np
import torch
from torch import nn


def seed_everything(seed):
    """Seed the Python, NumPy and PyTorch generators.

    This makes CPU runs repeatable. On a GPU, some operations are still
    non-deterministic, so two runs (or two different cards) can differ a
    little even with the same seed.
    """
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


class MLPRegressor(nn.Module):
    """Fully connected network with a single output (the age)."""

    def __init__(self, in_dim, hidden=64, n_layers=2, dropout=0.1):
        """Build `n_layers` hidden layers of width `hidden`."""
        super().__init__()
        layers = []
        width = in_dim
        for _ in range(n_layers):
            layers += [nn.Linear(width, hidden), nn.ELU(), nn.Dropout(dropout)]
            width = hidden
        layers.append(nn.Linear(hidden, 1))
        self.net = nn.Sequential(*layers)

    def forward(self, x):
        """Map a batch of feature rows to one predicted value each."""
        return self.net(x).squeeze(-1)


@torch.no_grad()
def predict(model, X, device="cpu", batch_size=512):
    """Predictions for a numpy array, in the units the model was trained on."""
    model.eval()
    out = []
    for start in range(0, len(X), batch_size):
        batch = torch.as_tensor(X[start:start + batch_size], device=device)
        out.append(model(batch).cpu().numpy())
    return np.concatenate(out)


def fit(model, X_train, y_train, X_val, y_val, *, lr=1e-3,
        weight_decay=1e-4, batch_size=64, max_epochs=100, patience=10,
        device="cpu", seed=0):
    """Train with AdamW and keep the weights from the best validation epoch.

    Targets are expected to be standardised already. The validation error
    is therefore in standard-deviation units, which is fine for choosing an
    epoch because we only ever compare it with itself.

    Returns the model (restored to its best state) and that best epoch.
    """
    if max_epochs < 1:
        raise ValueError("max_epochs must be at least 1")

    model.to(device)
    optimiser = torch.optim.AdamW(
        model.parameters(), lr=lr, weight_decay=weight_decay
    )
    loss_fn = nn.MSELoss()

    X_train = torch.as_tensor(X_train, device=device)
    y_train = torch.as_tensor(y_train, device=device)
    # A private generator, so shuffling does not depend on whatever else
    # has touched the global random state.
    shuffler = torch.Generator().manual_seed(seed)

    best_err, best_state, best_epoch, stale = float("inf"), None, 0, 0
    for epoch in range(1, max_epochs + 1):
        model.train()
        order = torch.randperm(len(X_train), generator=shuffler)
        for start in range(0, len(order), batch_size):
            rows = order[start:start + batch_size].to(device)
            optimiser.zero_grad(set_to_none=True)
            loss = loss_fn(model(X_train[rows]), y_train[rows])
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
            optimiser.step()

        val_err = np.mean(np.abs(predict(model, X_val, device) - y_val))
        if val_err < best_err:
            best_err, best_epoch, stale = val_err, epoch, 0
            best_state = {k: v.detach().cpu().clone()
                          for k, v in model.state_dict().items()}
        else:
            stale += 1
            if stale >= patience:
                break

    if best_state is None:
        # The validation error never beat infinity, which means it was NaN.
        raise RuntimeError(
            "validation error was never a finite number; "
            "check the data for NaNs"
        )
    model.load_state_dict(best_state)
    return model, best_epoch
