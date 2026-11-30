from pathlib import Path
import json,pandas as pd,streamlit as st
ROOT=Path(__file__).resolve().parent; OUT=ROOT/"outputs"
st.set_page_config(page_title="Enterprise SLA Breach Risk",layout="wide")
st.title("Enterprise SLA Breach Prediction Dashboard")
st.caption("Synthetic training data only — not actual MTN customer or SLA records.")
required=["sla_breach_watchlist.csv","sla_test_predictions.csv","model_metrics.json"]
if any(not (OUT/x).exists() for x in required):
    st.warning("Run python src/train_sla_model.py first."); st.stop()
w=pd.read_csv(OUT/"sla_breach_watchlist.csv"); p=pd.read_csv(OUT/"sla_test_predictions.csv"); m=json.loads((OUT/"model_metrics.json").read_text())
a,b,c,d,e=st.columns(5)
a.metric("Services scored",len(w)); b.metric("High risk",(w.risk_band=="High").sum()); c.metric("Medium risk",(w.risk_band=="Medium").sum()); d.metric("Low risk",(w.risk_band=="Low").sum()); e.metric("Observed breach rate",f"{m['breach_rate']:.1%}")
st.subheader("Model performance")
st.caption(f"Test set: {m['test_rows']:,} services | Probability threshold: {m['threshold']:.2f}")
st.dataframe(pd.DataFrame([{"Precision":m["precision"],"Recall":m["recall"],"F1":m["f1"],"ROC-AUC":m["roc_auc"],"PR-AUC":m["pr_auc"]}]),use_container_width=True)
l,r=st.columns(2)
with l:
    st.subheader("SLA breach watchlist")
    regions=["All"]+sorted(w.region.unique().tolist()); region=st.selectbox("Region",regions)
    bands=st.multiselect("Risk band",["High","Medium","Low"],default=["High","Medium","Low"])
    v=w.copy()
    if region!="All": v=v[v.region==region]
    if bands: v=v[v.risk_band.isin(bands)]
    if v.empty: st.info("No services match these filters.")
    else: st.dataframe(v.sort_values("breach_probability",ascending=False),use_container_width=True)
with r:
    st.subheader("Risk by service type")
    st.bar_chart(w.groupby(["service_type","risk_band"]).size().unstack(fill_value=0))
st.subheader("Predicted SLA breach probability distribution")
st.bar_chart(w.set_index("service_id")["breach_probability"].sort_values(ascending=False))
st.download_button("Download SLA breach watchlist",w.to_csv(index=False).encode(),file_name="sla_breach_watchlist.csv",mime="text/csv")
