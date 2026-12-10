"""Deep sequence models for next-day rainfall: LSTM, Bi-LSTM, GRU, CNN-LSTM, Transformer (needs torch)."""
import numpy as np
import pandas as pd
import torch
from torch import nn
import config as C
from src.data import load

SEQ = 14


class Seq(nn.Module):
    def __init__(self, kind, n, hidden=48):
        super().__init__()
        self.kind = kind
        if kind == "cnn_lstm":
            self.conv = nn.Conv1d(n, 32, 3, padding=1)
            self.rnn = nn.LSTM(32, hidden, batch_first=True)
        elif kind == "transformer":
            self.proj = nn.Linear(n, hidden)
            self.pos = nn.Parameter(torch.zeros(1, SEQ, hidden))
            self.rnn = nn.TransformerEncoder(nn.TransformerEncoderLayer(hidden, 4, 96, 0.1, batch_first=True), 2)
        else:
            cls = nn.GRU if kind == "gru" else nn.LSTM
            self.rnn = cls(n, hidden, batch_first=True, bidirectional=kind == "bilstm")
        self.head = nn.Linear(hidden * (2 if kind == "bilstm" else 1), 1)

    def forward(self, x):
        if self.kind == "cnn_lstm":
            x = torch.relu(self.conv(x.transpose(1, 2))).transpose(1, 2)
        if self.kind == "transformer":
            out = self.rnn(self.proj(x) + self.pos)
        else:
            out = self.rnn(x)[0]
        return self.head(out[:, -1]).squeeze(-1)


def windows(df):
    X, y, d = [], [], []
    train = df[df.date <= C.TRAIN_END]
    mu, sd = train[C.VARS].mean(), train[C.VARS].std()
    for _, g in df.groupby("city"):
        g = g.sort_values("date")
        a = ((g[C.VARS] - mu) / sd).ffill().fillna(0).to_numpy("float32")
        rain, dates = g.precipitation_sum.to_numpy("float32"), g.date.to_numpy()
        for i in range(SEQ - 1, len(g) - 1):
            if np.isfinite(rain[i + 1]):
                X.append(a[i - SEQ + 1:i + 1]); y.append(rain[i + 1]); d.append(dates[i + 1])
    return np.stack(X), np.array(y), pd.to_datetime(d)


def main(epochs=30):
    torch.manual_seed(0)
    X, y, d = windows(load())
    tr, va, te = d <= C.TRAIN_END, (d > C.TRAIN_END) & (d <= C.VAL_END), d > C.VAL_END
    ly = np.log1p(y)                           # rainfall is very skewed
    T = lambda a: torch.from_numpy(a)
    rows = []
    for kind in ["lstm", "bilstm", "gru", "cnn_lstm", "transformer"]:
        m = Seq(kind, len(C.VARS))
        opt = torch.optim.Adam(m.parameters(), 1e-3)
        dl = torch.utils.data.DataLoader(torch.utils.data.TensorDataset(T(X[tr]), T(ly[tr])), 128, shuffle=True)
        best, state, wait = 1e9, None, 0
        for _ in range(epochs):
            m.train()
            for xb, yb in dl:
                opt.zero_grad(); nn.functional.mse_loss(m(xb), yb).backward(); opt.step()
            m.eval()
            with torch.no_grad():
                v = nn.functional.mse_loss(m(T(X[va])), T(ly[va])).item()
            if v < best:
                best, state, wait = v, {k: t.clone() for k, t in m.state_dict().items()}, 0
            else:
                wait += 1
                if wait == 5:
                    break
        m.load_state_dict(state); m.eval()
        with torch.no_grad():
            p = np.expm1(m(T(X[te])).numpy()).clip(0)
        e = y[te] - p
        rows.append({"model": kind, "MAE": np.abs(e).mean(), "RMSE": np.sqrt((e ** 2).mean()),
                     "R2": 1 - (e ** 2).sum() / ((y[te] - y[te].mean()) ** 2).sum()})
        C.MODELS.mkdir(exist_ok=True)
        torch.save(state, C.MODELS / f"{kind}.pt")
        print(rows[-1])
    C.OUT.mkdir(exist_ok=True)
    pd.DataFrame(rows).round(3).to_csv(C.OUT / "metrics_deep.csv", index=False)


if __name__ == "__main__":
    main()
