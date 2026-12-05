# LSTM that reads the last `seq_len` months of macro features and predicts
# next-month returns for all sectors at once. Wrapped as an sklearn-style
# estimator so it plugs into the same walk-forward loop as the other models.
# AI attribution: initial version generated with Claude, reviewed by Josie.

import matplotlib.pyplot as plt
import numpy as np
import torch
from sklearn.base import BaseEstimator
from torch import nn


class LSTMNet(nn.Module):
    def __init__(self, n_features, n_outputs, hidden=32, dropout=0.2):
        super().__init__()
        self.lstm = nn.LSTM(n_features, hidden, batch_first=True)
        self.norm = nn.LayerNorm(hidden)
        self.drop = nn.Dropout(dropout)
        self.head = nn.Linear(hidden, n_outputs)

    def forward(self, x):                 # x: (batch, seq_len, n_features)
        out, _ = self.lstm(x)
        last = out[:, -1]                 # hidden state at the most recent month
        return self.head(self.drop(self.norm(last)))


def make_sequences(X, seq_len):
    """Stack rolling windows: row i -> X[i-seq_len+1 : i+1]."""
    return np.stack([X[i - seq_len + 1:i + 1] for i in range(seq_len - 1, len(X))])


class LSTMRegressor(BaseEstimator):
    multi_output = True  # walk_forward fits one model for all sectors

    def __init__(self, seq_len=12, hidden=32, dropout=0.2, lr=1e-3, weight_decay=1e-4,
                 batch_size=32, max_epochs=200, patience=20, val_frac=0.2, seed=0):
        self.seq_len = seq_len
        self.hidden = hidden
        self.dropout = dropout
        self.lr = lr
        self.weight_decay = weight_decay
        self.batch_size = batch_size
        self.max_epochs = max_epochs
        self.patience = patience
        self.val_frac = val_frac
        self.seed = seed

    def fit(self, X, Y):
        torch.manual_seed(self.seed)
        X, Y = np.asarray(X, dtype=np.float32), np.asarray(Y, dtype=np.float32)

        # scale using training data only
        self.x_mean_, self.x_std_ = X.mean(0), X.std(0) + 1e-8
        self.y_mean_, self.y_std_ = Y.mean(0), Y.std(0) + 1e-8
        Xs = (X - self.x_mean_) / self.x_std_
        Ys = (Y - self.y_mean_) / self.y_std_
        self.history_X_ = Xs[len(Xs) - (self.seq_len - 1):]  # context needed to predict the next months

        seqs = torch.tensor(make_sequences(Xs, self.seq_len))
        targets = torch.tensor(Ys[self.seq_len - 1:])

        # chronological train/validation split for early stopping
        n_val = max(1, int(len(seqs) * self.val_frac))
        Xtr, Ytr, Xval, Yval = seqs[:-n_val], targets[:-n_val], seqs[-n_val:], targets[-n_val:]

        self.net_ = LSTMNet(X.shape[1], Y.shape[1], self.hidden, self.dropout)
        opt = torch.optim.AdamW(self.net_.parameters(), lr=self.lr, weight_decay=self.weight_decay)
        sched = torch.optim.lr_scheduler.ReduceLROnPlateau(opt, factor=0.5, patience=5)
        loss_fn = nn.MSELoss()
        loader = torch.utils.data.DataLoader(
            torch.utils.data.TensorDataset(Xtr, Ytr), batch_size=self.batch_size, shuffle=True)

        self.train_curve_, self.val_curve_ = [], []
        best, best_state, bad_epochs = np.inf, None, 0
        for _ in range(self.max_epochs):
            self.net_.train()
            total = 0.0
            for xb, yb in loader:
                opt.zero_grad()
                loss = loss_fn(self.net_(xb), yb)
                loss.backward()
                nn.utils.clip_grad_norm_(self.net_.parameters(), 1.0)
                opt.step()
                total += loss.item() * len(xb)
            self.net_.eval()
            with torch.no_grad():
                val_loss = loss_fn(self.net_(Xval), Yval).item()
            sched.step(val_loss)
            self.train_curve_.append(total / len(Xtr))
            self.val_curve_.append(val_loss)

            if val_loss < best:
                best, bad_epochs = val_loss, 0
                best_state = {k: v.clone() for k, v in self.net_.state_dict().items()}
            else:
                bad_epochs += 1
                if bad_epochs >= self.patience:
                    break

        self.net_.load_state_dict(best_state)
        return self

    def predict(self, X):
        """X must be the months right after the training data (true in walk_forward)."""
        Xs = (np.asarray(X, dtype=np.float32) - self.x_mean_) / self.x_std_
        full = np.concatenate([self.history_X_, Xs])
        self.net_.eval()
        with torch.no_grad():
            out = self.net_(torch.tensor(make_sequences(full, self.seq_len))).numpy()
        return out * self.y_std_ + self.y_mean_


def plot_curves(model, path):
    plt.figure(figsize=(7, 4))
    plt.plot(model.train_curve_, label="train")
    plt.plot(model.val_curve_, label="validation")
    plt.axvline(int(np.argmin(model.val_curve_)), color="gray", ls="--", label="best epoch")
    plt.xlabel("epoch")
    plt.ylabel("MSE (standardized returns)")
    plt.title("LSTM training curve")
    plt.legend()
    plt.tight_layout()
    plt.savefig(path, dpi=120)
    plt.close()
