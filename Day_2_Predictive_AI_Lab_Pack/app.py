from pathlib import Path
import pandas as pd
import streamlit as st

ROOT = Path(__file__).resolve().parent
WATCH = ROOT / "outputs" / "enterprise_churn_watchlist.csv"
METRICS = ROOT / "outputs" / "model_comparison.csv"

st.set_page_config(page_title="Enterprise Churn Risk", layout="wide")
st.title("Enterprise Customer Churn Risk Dashboard")
st.caption("Synthetic training data — not actual MTN customer information.")
if not WATCH.exists() or not METRICS.exists():
    st.warning("Run the model first: python src/train_churn_model.py")
    st.stop()

df = pd.read_csv(WATCH)
metrics = pd.read_csv(METRICS)
c1,c2,c3,c4 = st.columns(4)
c1.metric("Customers scored", f"{len(df):,}")
c2.metric("High risk", f"{(df.Risk_Band=='High').sum():,}")
c3.metric("Medium risk", f"{(df.Risk_Band=='Medium').sum():,}")
c4.metric("Total monthly revenue", f"₦{df.Monthly_Revenue_NGN.sum()/1e9:,.2f}bn")

st.subheader("Model comparison")
st.dataframe(metrics.style.format({c:"{:.3f}" for c in ["Precision","Recall","F1","ROC_AUC","PR_AUC"]}), use_container_width=True)
st.subheader("Customer risk distribution")
st.bar_chart(df["Risk_Band"].value_counts().reindex(["Low","Medium","High"]).fillna(0))
risk = st.selectbox("Filter risk band", ["All","High","Medium","Low"])
industry = st.selectbox("Filter industry", ["All"] + sorted(df.Industry.dropna().unique().tolist()))
view = df.copy()
if risk != "All": view = view[view.Risk_Band == risk]
if industry != "All": view = view[view.Industry == industry]
st.subheader("Customer retention watchlist")
st.dataframe(view.head(500), use_container_width=True)
st.download_button("Download filtered watchlist", view.to_csv(index=False).encode("utf-8"),
                   "enterprise_churn_watchlist_filtered.csv", "text/csv")
st.info("Use the risk score to prioritise human review. Confirm account context before contacting customers or offering concessions.")
