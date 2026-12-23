"""Interactive AI experiment on the bundled synthetic sales series."""
import pandas as pd
import streamlit as st
from ai_forecast import run
from model import load_data

st.set_page_config(page_title="DemandIQ AI Model Lab", layout="wide")
st.title("AI Model Lab")
st.caption("Synthetic demo data. Results do not establish real-world forecasting performance.")

@st.cache_data
def experiment(data):
    return run(data)

data = load_data()
sku = st.selectbox("Product", sorted(data.sku.unique()))
history = data[data.sku == sku]
report, future = experiment(history)
st.subheader("Model selection: three rolling validation windows")
st.bar_chart(pd.Series(report["mean_validation_MAE"], name="MAE"))
st.metric("Selected model", report["selected_model"])
st.caption("Lower validation MAE is better. The final 28 days were excluded from model selection.")
st.subheader("Untouched holdout performance")
st.dataframe(pd.DataFrame(report["test_metrics"]).T)
st.subheader("Next 28 days — fitted after evaluation")
chart = pd.concat([history.set_index("date")["units"].rename("Observed"),
                   future.set_index("date")["forecast"].rename("Forecast")], axis=1)
st.line_chart(chart)
st.download_button("Download evaluation", pd.Series(report).to_json(indent=2),
                   file_name="evaluation.json", mime="application/json")
