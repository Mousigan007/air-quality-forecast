import joblib
import pandas as pd
import streamlit as st
from project import load_data, make_features

st.title("Air Quality Forecast (PM2.5, Beijing)")
saved = joblib.load("model.joblib")
X, y = make_features(load_data())
X = X[X.index >= saved["test_start"]]   # only days the model never trained on

day = st.date_input("Today's date", X.index.max(),
                    min_value=X.index.min(), max_value=X.index.max())
ts = pd.Timestamp(day)
if ts not in X.index:
    st.warning("Data is missing for that day. Pick another.")
else:
    pred = saved["model"].predict(X.loc[[ts]])[0]
    a, b = st.columns(2)
    a.metric("Forecast for next day", f"{pred:.0f} µg/m³")
    b.metric("Actual next day", f"{y[ts]:.0f} µg/m³")
    st.line_chart(X.loc[:ts, "pm2.5"].tail(30))
