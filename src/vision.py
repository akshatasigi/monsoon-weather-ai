"""CNN on satellite images (transfer learning): does today's image signal heavy rain tomorrow
anywhere in the chosen cities? Needs torch + torchvision and images from src.satellite.
Download several monsoon seasons first (at least 3 recommended)."""
import numpy as np
import pandas as pd
import torch
from PIL import Image
from sklearn.metrics import average_precision_score, roc_auc_score
from torch import nn
from torchvision import models, transforms
import config as C
from src.data import load

NETS = {"resnet18": (models.resnet18, models.ResNet18_Weights.DEFAULT),
        "mobilenet_v3_small": (models.mobilenet_v3_small, models.MobileNet_V3_Small_Weights.DEFAULT),
        "efficientnet_b0": (models.efficientnet_b0, models.EfficientNet_B0_Weights.DEFAULT)}


def embed(name, files):
    ctor, w = NETS[name]
    net = ctor(weights=w)
    if hasattr(net, "fc"):
        net.fc = nn.Identity()
    else:
        net.classifier = nn.Identity()
    net.eval()
    tf = w.transforms()
    with torch.no_grad():
        return np.stack([net(tf(Image.open(f).convert("RGB"))[None])[0].numpy() for f in files])


def main():
    from sklearn.linear_model import LogisticRegression
    daily = load().groupby("date").precipitation_sum.max()
    files, y, years = [], [], []
    for f in sorted((C.DATA / "satellite").glob("*.jpg")):
        nxt = pd.Timestamp(f.stem) + pd.Timedelta(days=1)
        if nxt in daily.index:
            files.append(f); y.append(int(daily[nxt] >= C.HEAVY_RAIN_MM)); years.append(nxt.year)
    y, years = np.array(y), np.array(years)
    if len(np.unique(years)) < 2:
        raise SystemExit("Need images from at least two years (train on earlier, test on latest).")
    te = years == years.max()
    if len(np.unique(y[te])) < 2 or len(np.unique(y[~te])) < 2:
        raise SystemExit("Need both heavy-rain and normal days in train and test; download more seasons.")
    rows = []
    for name in NETS:
        E = embed(name, files)
        clf = LogisticRegression(C=0.01, max_iter=3000, class_weight="balanced").fit(E[~te], y[~te])
        p = clf.predict_proba(E[te])[:, 1]
        rows.append({"backbone": name, "ROC_AUC": roc_auc_score(y[te], p), "PR_AUC": average_precision_score(y[te], p),
                     "test_days": int(te.sum()), "events": int(y[te].sum())})
        print(rows[-1])
    C.OUT.mkdir(exist_ok=True)
    pd.DataFrame(rows).round(3).to_csv(C.OUT / "metrics_vision.csv", index=False)


if __name__ == "__main__":
    main()
