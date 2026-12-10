"""Streamlit UI. Run: streamlit run app.py"""
import cv2
import numpy as np
import pandas as pd
import streamlit as st
import config as C
from genai.agent import ask, report
from src.data import load, is_synthetic
from src.predict import forecast
from src.satellite import analyse, cloud_mask

st.set_page_config(page_title="Monsoon Weather Intelligence", layout="wide")
st.title("Monsoon Weather Intelligence Platform")
if is_synthetic():
    st.error("DEMO MODE: synthetic data, not real weather.")
city = st.sidebar.selectbox("City", list(C.CITIES))
t1, t2, t3, t4, t5 = st.tabs(["Forecast", "History & map", "Satellite", "Assistant", "Model results"])

with t1:
    f = forecast(city)
    st.caption(f"Based on observations up to {f['observations_up_to']}")
    for day in f["forecast"]:
        st.subheader(day["date"])
        cols = st.columns(len(C.TARGETS))
        for col, t in zip(cols, C.TARGETS):
            col.metric(t.split("_")[0].title(), day[t]["value"])
            col.caption(f"90% range {day[t]['range90']}")
    if f.get("heavy_rain_next_day", {}).get("alert"):
        st.warning(f"Heavy rain signal: probability {f['heavy_rain_next_day']['probability']}")
    st.download_button("Download report", report(city), f"report_{city}.md")

with t2:
    var = st.selectbox("Variable", C.VARS)
    g = load().query("city == @city").set_index("date")
    st.line_chart(g[var].tail(730))
    st.map(pd.DataFrame([{"lat": a, "lon": b} for a, b in C.CITIES.values()]))

with t3:
    up = st.file_uploader("Satellite image", type=["jpg", "jpeg", "png"])
    if up:
        img = cv2.imdecode(np.frombuffer(up.getvalue(), np.uint8), cv2.IMREAD_COLOR)
        if img is None:
            st.error("Could not read image")
        else:
            a, b = st.columns(2)
            a.image(img[..., ::-1], caption="Input")
            b.image((cloud_mask(img) * 255).astype("uint8"), caption="Cloud mask")
            st.json(analyse(img))

with t4:
    st.session_state.setdefault("history", [])
    for m in st.session_state.history:
        st.chat_message(m["role"]).markdown(m["content"])
    if q := st.chat_input("e.g. Will it rain in Mumbai tomorrow?"):
        st.chat_message("user").markdown(q)
        r = ask(q, st.session_state.history)
        st.chat_message("assistant").markdown(r["answer"])
        st.caption("Tools used: " + ", ".join(r["tools"]))

with t5:
    for name in ["metrics.csv", "metrics_deep.csv", "metrics_vision.csv", "timeseries_monthly.csv"]:
        if (C.OUT / name).exists():
            st.write(name)
            st.dataframe(pd.read_csv(C.OUT / name))
    for img in sorted(C.OUT.glob("*.png")):
        st.image(str(img))
