import pandas as pd
import plotly.graph_objects as go
import streamlit as st
from model import load_data, forecast, inventory
from ai_forecast import run as run_experiment

st.set_page_config(page_title="DemandIQ AI", page_icon="📦", layout="wide")
st.markdown("""
<style>
.block-container {max-width: 1250px; padding-top: 2.4rem;}
div[data-testid="stMetric"] {padding: 1rem 1.2rem; border: 1px solid #a3b5c455; border-radius: 12px;}
h1 {letter-spacing: -0.04em;}
</style>
""", unsafe_allow_html=True)

COLORS = {"actual": "#64748b", "forecast": "#0f9c93", "baseline": "#d49a41"}
NAMES = {"random_forest": "Random forest", "gradient_boosting": "Gradient boosting", "seasonal_naive": "Weekly seasonal baseline",
         "model": "Random forest", "seasonal baseline": "Weekly seasonal baseline"}

@st.cache_data
def planning_forecast(history, horizon):
    return forecast(history, horizon)

@st.cache_data
def experiment(history):
    return run_experiment(history)

def chart_layout(fig, height=360):
    fig.update_layout(height=height, margin=dict(l=12, r=12, t=24, b=14), hovermode="x unified",
                      legend=dict(orientation="h", y=1.12, x=0))
    return fig

def forecast_chart(history, future):
    fig = go.Figure()
    recent = history.tail(90)
    fig.add_scatter(x=recent.date, y=recent.units, name="Recorded sales", mode="lines",
                    line=dict(color=COLORS["actual"], width=2))
    endpoint = pd.concat([recent.tail(1)[["date", "units"]].rename(columns={"units": "forecast"}), future])
    fig.add_scatter(x=endpoint.date, y=endpoint.forecast, name="Predicted sales", mode="lines",
                    line=dict(color=COLORS["forecast"], width=3, dash="dash"))
    fig.add_vrect(x0=recent.date.iloc[-1], x1=future.date.iloc[-1], fillcolor=COLORS["forecast"], opacity=.08, line_width=0)
    fig.update_yaxes(title="Units per day", rangemode="tozero")
    fig.update_xaxes(title=None)
    st.plotly_chart(chart_layout(fig), use_container_width=True)
    st.caption("The last 90 recorded days are shown in gray. The dashed line estimates future sales; those days have not happened in the simulation.")

def comparison(scores, heading="How accurate were the forecasts?"):
    st.subheader(heading)
    st.write("Both forecasts are evaluated over the same 28 days that were kept out of training. A smaller error means the forecast was closer to recorded sales.")
    fig = go.Figure(go.Bar(x=[v["MAE"] for v in scores.values()], y=[NAMES.get(k,k) for k in scores],
                           orientation="h", marker_color=[COLORS["forecast"] if "baseline" not in NAMES.get(k,k).lower() else COLORS["baseline"] for k in scores],
                           text=[f'{v["MAE"]:.1f} units' for v in scores.values()], textposition="auto"))
    fig.update_xaxes(title="Mean absolute error (units per day)", rangemode="tozero")
    fig.update_yaxes(autorange="reversed")
    st.plotly_chart(chart_layout(fig, 250), use_container_width=True)
    table = pd.DataFrame(scores).T.rename(index=NAMES)
    if "WAPE" in table:
        table["WAPE"] = table["WAPE"].map(lambda value: "Not defined" if pd.isna(value) else f"{value:.1%}")
    st.dataframe(table.round(2), use_container_width=True)
    with st.expander("What do these measures mean?"):
        st.write("MAE is the average number of units the prediction misses by. RMSE gives extra weight to larger mistakes. WAPE compares total absolute error with total sales. RMSLE, when shown, measures differences on a logarithmic scale. None is a guarantee of future accuracy.")

data = load_data()
with st.sidebar:
    st.header("DemandIQ AI")
    page = st.radio("Workspace", ["Inventory planner", "AI Model Lab"])
    sku = st.selectbox("Product", sorted(data.sku.unique()), help="Each SKU is a fictional retail product.")
history = data[data.sku == sku].sort_values("date")

st.title("DemandIQ AI")
st.write("A retail planner needs to know what will sell before deciding how much to order. DemandIQ compares forecasts and turns expected sales into practical inventory decisions using a year of fictional daily sales.")
st.caption("Synthetic retail data • Research demonstration, not a commercial forecast")

if page == "Inventory planner":
    with st.sidebar:
        st.subheader("Planning assumptions")
        horizon = st.slider("Forecast days", 7, 60, 28, help="How far into the future to display predicted sales.")
        lead = st.slider("Supplier lead time (days)", 1, 30, 7, help="Time between placing an order and receiving it.")
        stock = st.number_input("Units on hand", min_value=0, value=100, step=10)
    with st.spinner("Estimating future sales and inventory needs..."):
        future, scores, uncertainty = planning_forecast(history, max(horizon, lead))
    upcoming = future.iloc[:horizon]
    daily = future.forecast.iloc[:lead].mean()
    plan = inventory(daily, uncertainty, lead, stock)
    st.subheader(f"Inventory decision · {sku}")
    st.write("The reorder point combines what you expect to sell while a supplier delivers new stock with a buffer for uncertain demand. Change the assumptions to see how the order recommendation responds.")
    a,b,c,d = st.columns(4)
    a.metric("Expected sales", f"{upcoming.forecast.sum():,.0f}", f"Over {horizon} days", delta_color="off")
    b.metric("Safety stock", f"{plan['safety_stock']:,} units")
    c.metric("Reorder point", f"{plan['reorder_point']:,} units")
    d.metric("Suggested order", f"{plan['suggested_order']:,} units")
    if plan["suggested_order"]:
        st.warning(f"Inventory is below the reorder point. The planner suggests ordering {plan['suggested_order']:,} units to restore stock to that level.")
    else:
        st.success("Available stock meets the modeled reorder point. No additional order is suggested under these assumptions.")
    fig = go.Figure(go.Bar(x=[stock, plan["reorder_point"]], y=["Stock available","Reorder point"],
                           orientation="h", marker_color=["#64748b","#0f9c93"], text=[f"{stock:,}",f"{plan['reorder_point']:,}"], textposition="auto"))
    fig.update_xaxes(title="Inventory units", rangemode="tozero")
    fig.update_yaxes(autorange="reversed")
    st.plotly_chart(chart_layout(fig, 215), use_container_width=True)
    st.caption(f"Expected daily sales during the {lead} day lead time: {daily:.1f} units. Safety stock is a modeled buffer using historical forecast error; it does not guarantee availability.")
    st.divider()
    st.subheader(f"How sales might change over the next {horizon} days")
    st.write("The random forest learns patterns in previous sales and calendar dates. Look for changes in daily demand before deciding how much inventory to carry.")
    forecast_chart(history, upcoming)
    comparison(scores)
    with st.expander("View and export daily forecast"):
        st.dataframe(upcoming, hide_index=True, use_container_width=True)
        st.download_button("Export forecast CSV", upcoming.to_csv(index=False), f"{sku}_forecast.csv", mime="text/csv")
else:
    st.subheader("AI Model Lab")
    st.write("Rather than assuming machine learning is always better, this experiment compares two trained models with a simple forecast that repeats the previous week. Three earlier time blocks choose the model, and a separate final block tests it.")
    with st.spinner("Running chronological model selection. This may take a moment."):
        report, future = experiment(history)
    selected = report["selected_model"]
    st.success(f"Selected model: {NAMES[selected]}. It had the lowest average validation error, not necessarily the lowest final test error.")
    validation = report["mean_validation_MAE"]
    fig = go.Figure(go.Bar(x=[NAMES[k] for k in validation], y=list(validation.values()),
                           marker_color=[COLORS["forecast"] if k==selected else "#94a3b8" for k in validation],
                           text=[f"{v:.1f}" for v in validation.values()], textposition="auto"))
    fig.update_yaxes(title="Average validation MAE (units)", rangemode="tozero")
    st.plotly_chart(chart_layout(fig, 300), use_container_width=True)
    st.caption("Model selection uses only the earlier validation blocks. The final 28 days remain separate from the selection process.")
    comparison(report["test_metrics"], "Final test performance")
    st.subheader("Forecast from the selected model")
    forecast_chart(history, future)
    with st.expander("Inspect validation folds and export research forecast"):
        fold_rows = [{"Validation start": fold["validation_start"], "Validation end": fold["validation_end"], "Model": NAMES[k], "MAE": v["MAE"]} for fold in report["validation_folds"] for k,v in fold["scores"].items()]
        st.dataframe(pd.DataFrame(fold_rows).round(2), hide_index=True, use_container_width=True)
        st.download_button("Export research forecast CSV", future.to_csv(index=False), f"{sku}_research_forecast.csv", mime="text/csv")
st.divider()
st.caption("DemandIQ AI • The synthetic data contains simulated seasonal patterns. Real inventory planning needs supplier variability, stockout records, costs and independent validation.")
