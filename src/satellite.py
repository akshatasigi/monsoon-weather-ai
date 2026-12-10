"""Satellite imagery: download (NASA GIBS, free, no key), image statistics, cloud motion.

    python -m src.satellite --start 2022-06-01 --end 2022-09-30
"""
import argparse, time
import cv2
import numpy as np
import pandas as pd
import requests
import config as C

WMS = "https://gibs.earthdata.nasa.gov/wms/epsg4326/best/wms.cgi"
SAT = C.DATA / "satellite"


def download(start, end, size=224):
    SAT.mkdir(parents=True, exist_ok=True)
    for day in pd.date_range(start, end):
        f = SAT / f"{day.date()}.jpg"
        if f.exists():
            continue
        r = requests.get(WMS, timeout=60, params={
            "SERVICE": "WMS", "REQUEST": "GetMap", "VERSION": "1.3.0",
            "LAYERS": "MODIS_Terra_CorrectedReflectance_TrueColor", "CRS": "EPSG:4326",
            "BBOX": ",".join(map(str, C.SAT_BBOX)), "WIDTH": size, "HEIGHT": size,
            "FORMAT": "image/jpeg", "TIME": str(day.date())})
        if r.ok and r.headers.get("content-type", "").startswith("image"):
            f.write_bytes(r.content)
        else:
            print("skipped", day.date())
        time.sleep(0.2)


def cloud_mask(img_bgr):
    """Bright and weakly saturated pixels = cloud (simple threshold segmentation)."""
    hsv = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2HSV)
    return (hsv[..., 2] > 170) & (hsv[..., 1] < 60)


def analyse(img_bgr):
    valid = img_bgr.sum(axis=2) > 30            # black = satellite swath gap
    frac = float(cloud_mask(img_bgr)[valid].mean()) if valid.any() else float("nan")
    return {"cloud_fraction": round(frac, 3), "no_data_fraction": round(float(1 - valid.mean()), 3)}


def motion(prev_bgr, next_bgr):
    """Mean optical-flow vector (pixels) between two images. Daily images are far apart in time,
    so treat as a rough pattern shift; use half-hourly INSAT (MOSDAC) for real cloud tracking."""
    a, b = (cv2.cvtColor(i, cv2.COLOR_BGR2GRAY) for i in (prev_bgr, next_bgr))
    flow = cv2.calcOpticalFlowFarneback(a, b, None, 0.5, 3, 21, 3, 5, 1.2, 0)
    return {"dx_east": float(flow[..., 0].mean()), "dy_south": float(flow[..., 1].mean())}


if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("--start", required=True); ap.add_argument("--end", required=True)
    a = ap.parse_args()
    download(a.start, a.end)
    rows = [{"date": f.stem, **analyse(cv2.imread(str(f)))} for f in sorted(SAT.glob("*.jpg"))]
    C.OUT.mkdir(exist_ok=True)
    pd.DataFrame(rows).to_csv(C.OUT / "satellite_cloud.csv", index=False)
    print(len(rows), "images analysed")
