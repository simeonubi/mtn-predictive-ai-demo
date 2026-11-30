from pathlib import Path
import json, pandas as pd, streamlit as st
ROOT=Path(__file__).resolve().parent; OUT=ROOT/"outputs"
st.set_page_config(page_title="Network Capacity Risk Dashboard",layout="wide")
st.title("Network Capacity & Congestion Risk Dashboard")
st.caption("Synthetic training data only — not actual MTN network telemetry.")
needed=["node_congestion_watchlist.csv","capacity_risk_predictions.csv","link_capacity_screen.csv","model_metrics.json"]
if any(not (OUT/x).exists() for x in needed):
    st.warning("Outputs not found. Run: python src/train_capacity_model.py"); st.stop()
watch=pd.read_csv(OUT/"node_congestion_watchlist.csv"); pred=pd.read_csv(OUT/"capacity_risk_predictions.csv",parse_dates=["timestamp"]); links=pd.read_csv(OUT/"link_capacity_screen.csv"); m=json.loads((OUT/"model_metrics.json").read_text())
a,b,c,d,e=st.columns(5)
a.metric("Nodes monitored",watch.node_id.nunique())
b.metric("High-risk nodes",(watch.risk_band=="High").sum())
c.metric("Medium-risk nodes",(watch.risk_band=="Medium").sum())
d.metric("Low-risk nodes",(watch.risk_band=="Low").sum())
e.metric("Links screened",len(links))
st.caption(f"Test ROC-AUC: {m['roc_auc']:.3f}")
st.subheader("Model performance"); st.write(f"Chronological holdout: {m['test_start'][:10]} to {m['test_end'][:10]} | probability threshold {m['threshold']:.2f}")
st.dataframe(pd.DataFrame([{"Precision":m["precision"],"Recall":m["recall"],"F1":m["f1"],"ROC-AUC":m["roc_auc"],"PR-AUC":m["pr_auc"],"Test positive rate":m["test_positive_rate"]}]),use_container_width=True)
left,right=st.columns(2)
with left:
    st.subheader("Node risk watchlist")
    st.caption("Illustrative display bands: Low <5%, Medium 5–<15%, High ≥15%. These are training thresholds, not approved operational policy.")
    region=st.selectbox("Region",["All"]+sorted(watch.region.unique().tolist()))
    # Select all risk bands by default so the table initially shows every node.
    bands=st.multiselect("Risk band",["High","Medium","Low"],default=["High","Medium","Low"])
    view=watch.copy()
    if region!="All":
        view=view[view.region==region]
    if bands:
        view=view[view.risk_band.isin(bands)]
    if view.empty:
        st.info("No nodes match the selected region and risk-band filters. Select another risk band or clear the filters.")
    else:
        st.caption(f"Showing {len(view)} of {len(watch)} nodes")
        st.dataframe(view.sort_values("congestion_probability",ascending=False),use_container_width=True)
with right:
    st.subheader("Risk by technology")
    st.bar_chart(watch.groupby(["technology","risk_band"]).size().unstack(fill_value=0))
st.subheader("Average predicted congestion risk over time")
st.line_chart(pred.assign(date=pd.to_datetime(pred.timestamp).dt.date).groupby("date").congestion_probability.mean())
st.subheader("Latest node probability distribution")
st.caption("Each bar represents one node's predicted probability of crossing the illustrative 85% next-hour utilisation threshold.")
st.bar_chart(watch.set_index("node_id")["congestion_probability"].sort_values(ascending=False))
st.subheader("Link-level capacity screening")
st.caption("Screening rule, not a prediction: P95 utilisation >=85% in both months. Validate demand, QoE, headroom and commercial eligibility.")
st.dataframe(links[links.upgrade_screen==True].sort_values("monthly_recurring_charge_ngn",ascending=False),use_container_width=True)
st.download_button("Download node watchlist",watch.to_csv(index=False).encode(),file_name="node_congestion_watchlist.csv",mime="text/csv")
