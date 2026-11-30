from pathlib import Path
import json
import pandas as pd
import streamlit as st
import joblib
import numpy as np

ROOT = Path(__file__).resolve().parent
CHURN = ROOT / "Day_2_Predictive_AI_Lab_Pack"
CAP = ROOT / "Day_2B_Network_Capacity_Lab"
SLA = ROOT / "Day_2C_SLA_Breach_Lab"

st.set_page_config(page_title="Predictive AI & Business Decision Lab", page_icon="📊", layout="wide")
st.title("Predictive AI & Business Decision Lab")
st.caption("Integrated machine-learning demonstration and no-code business analysis | Synthetic training data only")

@st.cache_data
def load_csv(path):
    return pd.read_csv(path)

@st.cache_data
def load_json(path):
    return json.loads(path.read_text())

def metric_card(cols, label, value):
    cols.metric(label, value)

def filter_watchlist(df, probability_col, region_col="region", risk_col="risk_band", category_col=None):
    view = df.copy()
    controls = st.columns(3)
    if region_col in view.columns:
        regions = ["All"] + sorted(view[region_col].dropna().astype(str).unique().tolist())
        region = controls[0].selectbox("Region", regions, key=f"{probability_col}_region")
        if region != "All":
            view = view[view[region_col].astype(str) == region]
    if risk_col in view.columns:
        risks = ["High", "Medium", "Low"]
        available = [x for x in risks if x in view[risk_col].astype(str).unique()]
        selected = controls[1].multiselect("Risk band", available, default=available, key=f"{probability_col}_risk")
        view = view[view[risk_col].isin(selected)]
    if category_col and category_col in view.columns:
        categories = ["All"] + sorted(view[category_col].dropna().astype(str).unique().tolist())
        category = controls[2].selectbox(category_col.replace("_", " ").title(), categories, key=f"{probability_col}_category")
        if category != "All":
            view = view[view[category_col].astype(str) == category]
    else:
        controls[2].write("")
    return view.sort_values(probability_col, ascending=False)

def export_panel(df, name):
    csv = df.to_csv(index=False).encode("utf-8-sig")
    st.download_button("Download filtered results (CSV)", csv, f"{name}.csv", "text/csv", key=f"{name}_csv")
    try:
        from io import BytesIO
        buffer = BytesIO()
        with pd.ExcelWriter(buffer, engine="openpyxl") as writer:
            df.to_excel(writer, index=False, sheet_name="Prediction Results")
        st.download_button("Download filtered results (Excel)", buffer.getvalue(), f"{name}.xlsx",
                           "application/vnd.openxmlformats-officedocument.spreadsheetml.sheet", key=f"{name}_xlsx")
    except Exception as exc:
        st.info(f"Excel export unavailable in this environment: {exc}")

# Load existing model outputs. The original training scripts and saved models remain in each lab folder.
churn_path = CHURN / "outputs" / "enterprise_churn_watchlist.csv"
churn_metrics_path = CHURN / "outputs" / "model_comparison.csv"
cap_path = CAP / "outputs" / "node_congestion_watchlist.csv"
cap_pred_path = CAP / "outputs" / "capacity_risk_predictions.csv"
cap_link_path = CAP / "outputs" / "link_capacity_screen.csv"
sla_path = SLA / "outputs" / "sla_breach_watchlist.csv"
sla_metrics_path = SLA / "outputs" / "model_metrics.json"

missing = [str(p.relative_to(ROOT)) for p in [churn_path, churn_metrics_path, cap_path, cap_pred_path, cap_link_path, sla_path, sla_metrics_path] if not p.exists()]
if missing:
    st.error("Required prediction output(s) are missing. Check the extracted lab folders:\n\n" + "\n".join(missing))
    st.stop()

churn = load_csv(churn_path)
churn_metrics = load_csv(churn_metrics_path)
nodes = load_csv(cap_path)
capacity_ts = load_csv(cap_pred_path)
links = load_csv(cap_link_path)
sla = load_csv(sla_path)
sla_metrics = load_json(sla_metrics_path)
cap_metrics = load_json(CAP / "outputs" / "model_metrics.json")

tabs = st.tabs(["Overview", "Customer Churn", "Network Capacity", "SLA Breach", "Predict New Data", "No-Code Exercise", "Decision Log"])

with tabs[0]:
    st.subheader("Portfolio overview")
    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Customers scored", f"{len(churn):,}")
    c2.metric("High-risk customers", f"{(churn.Risk_Band == 'High').sum():,}")
    c3.metric("Network nodes screened", f"{nodes.node_id.nunique():,}")
    c4.metric("SLA services scored", f"{len(sla):,}")
    st.markdown("### What this application demonstrates")
    st.markdown("""
    1. **Predict:** trained models produce probabilities and risk bands.
    2. **Prioritise:** watchlists help teams focus investigation.
    3. **Analyse without code:** business users filter, sort, compare and ask questions.
    4. **Act responsibly:** a human validates evidence and approves operational or commercial action.
    """)
    st.info("A probability is a model estimate, not certainty. A high-risk flag is a prompt for investigation—not proof of churn, congestion or contractual breach.")
    st.markdown("### Model performance snapshots")
    left, right = st.columns(2)
    with left:
        st.write("**Customer churn model comparison**")
        st.dataframe(churn_metrics, use_container_width=True, hide_index=True)
    with right:
        st.write("**SLA breach model**")
        st.dataframe(pd.DataFrame([sla_metrics]), use_container_width=True, hide_index=True)
    st.write("**Network capacity model**")
    st.dataframe(pd.DataFrame([cap_metrics]), use_container_width=True, hide_index=True)

with tabs[1]:
    st.subheader("Enterprise customer churn prediction")
    a, b, c, d = st.columns(4)
    a.metric("Customers scored", f"{len(churn):,}")
    b.metric("High risk", f"{(churn.Risk_Band == 'High').sum():,}")
    c.metric("Medium risk", f"{(churn.Risk_Band == 'Medium').sum():,}")
    d.metric("Monthly revenue represented", f"₦{churn.Monthly_Revenue_NGN.sum()/1e9:,.2f}bn")
    st.caption("Predictions come from the saved churn-model output. Risk categories are for this synthetic training exercise.")
    view = churn.copy()
    risk = st.multiselect("Risk band", ["High", "Medium", "Low"], default=["High", "Medium", "Low"], key="churn_risk")
    industry = st.selectbox("Industry", ["All"] + sorted(churn.Industry.dropna().unique().tolist()), key="churn_industry")
    if risk: view = view[view.Risk_Band.isin(risk)]
    if industry != "All": view = view[view.Industry == industry]
    view = view.sort_values("Churn_Probability", ascending=False)
    st.write(f"Showing {len(view):,} records")
    st.dataframe(view, use_container_width=True, hide_index=True)
    st.bar_chart(churn.groupby("Risk_Band").size().reindex(["Low", "Medium", "High"]).fillna(0))
    export_panel(view, "enterprise_churn_watchlist_filtered")
    st.markdown("**Discussion:** Which accounts deserve human review first? What evidence should an account manager validate before making contact?")

with tabs[2]:
    st.subheader("Network capacity and congestion risk")
    a, b, c, d = st.columns(4)
    a.metric("Nodes", f"{nodes.node_id.nunique():,}")
    a1 = (nodes.risk_band == "High").sum()
    b.metric("High-risk nodes", f"{a1:,}")
    c.metric("Links screened", f"{len(links):,}")
    d.metric("Links meeting upgrade screen", f"{links.upgrade_screen.astype(bool).sum():,}")
    st.caption("Illustrative risk bands: Low <5%, Medium 5–<15%, High ≥15%. These are training thresholds, not approved operational policy.")
    view = filter_watchlist(nodes, "congestion_probability", category_col="technology")
    st.dataframe(view, use_container_width=True, hide_index=True)
    st.markdown("**Risk by technology**")
    st.bar_chart(nodes.groupby(["technology", "risk_band"]).size().unstack(fill_value=0))
    st.markdown("**Link-level capacity screening**")
    st.caption("The upgrade screen is a screening rule, not a model prediction or an approved investment decision.")
    link_view = links.copy()
    if "upgrade_screen" in link_view:
        choice = st.selectbox("Link screening result", ["All", "Upgrade screen", "Underutilised screen"], key="link_screen")
        if choice == "Upgrade screen": link_view = link_view[link_view.upgrade_screen.astype(bool)]
        elif choice == "Underutilised screen": link_view = link_view[link_view.underutilised_screen.astype(bool)]
    st.dataframe(link_view, use_container_width=True, hide_index=True)
    export_panel(view, "node_congestion_watchlist_filtered")
    export_panel(link_view, "link_capacity_screen_filtered")
    st.markdown("**Discussion:** Which nodes should the network team investigate first? What additional traffic and quality-of-experience evidence is required?")

with tabs[3]:
    st.subheader("Enterprise SLA breach risk")
    a, b, c, d, e = st.columns(5)
    a.metric("Services scored", f"{len(sla):,}")
    b.metric("High risk", f"{(sla.risk_band == 'High').sum():,}")
    c.metric("Medium risk", f"{(sla.risk_band == 'Medium').sum():,}")
    d.metric("Low risk", f"{(sla.risk_band == 'Low').sum():,}")
    e.metric("Observed breach rate in model data", f"{sla_metrics.get('breach_rate', 0):.1%}")
    st.caption(f"Model test set: {sla_metrics.get('test_rows', 'n/a')} services | Probability threshold: {sla_metrics.get('threshold', 0):.2f}")
    view = filter_watchlist(sla, "breach_probability", category_col="service_type")
    st.dataframe(view, use_container_width=True, hide_index=True)
    st.bar_chart(sla.groupby(["service_type", "risk_band"]).size().unstack(fill_value=0))
    export_panel(view, "sla_breach_watchlist_filtered")
    st.warning("Predicted SLA risk is not a contractual breach determination. Validate monitoring evidence, exclusions, incident records and contract terms before any credit or liability decision.")
    st.markdown("**Discussion:** Which services require proactive service assurance review? What evidence should be checked before escalation?")

with tabs[4]:
    st.subheader("Predict new data")
    st.write("Upload a CSV containing new records and use the saved trained model to generate predictions. The uploaded file is processed for this session and is not added to the historical training data.")
    st.warning("Use the supplied column structure and units. These are demonstration models trained on synthetic data; predictions are not operational decisions.")

    @st.cache_resource
    def load_model(path):
        return joblib.load(path)

    def csv_template_download(frame, filename, label):
        st.download_button(label, frame.to_csv(index=False).encode("utf-8-sig"), filename, "text/csv")

    scenario = st.selectbox("Select prediction type", ["Customer churn", "Network congestion", "SLA breach"], key="new_prediction_scenario")

    if scenario == "Customer churn":
        model_path = CHURN / "outputs" / "churn_model.joblib"
        source_path = CHURN / "data" / "enterprise_customer_churn.csv"
        if model_path.exists() and source_path.exists():
            model = load_model(model_path)
            source = load_csv(source_path)
            required = list(model.feature_names_in_)
            template_cols = (["Customer_ID"] if "Customer_ID" in source.columns else []) + required
            template = source[template_cols].head(5).copy()
            st.markdown("**Required input columns**")
            st.code(", ".join(required))
            csv_template_download(template, "customer_churn_input_template.csv", "Download churn input template")
            uploaded = st.file_uploader("Upload new customer records (CSV)", type=["csv"], key="new_churn_csv")
            if uploaded is not None:
                try:
                    incoming = pd.read_csv(uploaded)
                    missing_cols = [c for c in required if c not in incoming.columns]
                    if missing_cols:
                        st.error("Missing required columns: " + ", ".join(missing_cols))
                    elif incoming.empty:
                        st.error("The uploaded CSV contains no records.")
                    else:
                        scored = incoming.copy()
                        probability = model.predict_proba(incoming[required])[:, 1]
                        scored["Churn_Probability"] = probability
                        scored["Predicted_Churn"] = (probability >= 0.5).astype(int)
                        scored["Risk_Band"] = pd.cut(probability, [-0.001, 0.30, 0.60, 1.001], labels=["Low", "Medium", "High"]).astype(str)
                        scored["Suggested_Action"] = np.select([scored.Risk_Band.eq("High"), scored.Risk_Band.eq("Medium")], ["Urgent account review; investigate service and commercial issues", "Proactive check-in; review usage, billing and service experience"], default="Maintain service quality and routine account engagement")
                        st.success(f"Generated churn predictions for {len(scored):,} new record(s).")
                        m1, m2, m3 = st.columns(3)
                        m1.metric("Records scored", f"{len(scored):,}")
                        m2.metric("High risk", int((scored.Risk_Band == "High").sum()))
                        m3.metric("Average churn probability", f"{scored.Churn_Probability.mean():.1%}")
                        st.dataframe(scored.sort_values("Churn_Probability", ascending=False), use_container_width=True, hide_index=True)
                        export_panel(scored, "new_customer_churn_predictions")
                except Exception as exc:
                    st.error(f"Could not score this file: {exc}")
        else:
            st.error("The saved churn model or source data is missing from the repository.")

    elif scenario == "Network congestion":
        model_path = CAP / "outputs" / "capacity_risk_model.joblib"
        source_path = CAP / "data" / "network_telemetry_hourly.csv"
        if model_path.exists() and source_path.exists():
            bundle = load_model(model_path)
            model = bundle["model"]
            required = bundle["features"]
            raw = load_csv(source_path)
            raw["timestamp"] = pd.to_datetime(raw["timestamp"])
            raw = raw.sort_values(["node_id", "timestamp"]).copy()
            grouped = raw.groupby("node_id", group_keys=False)
            raw["util_lag_1h"] = grouped["utilisation_pct"].shift(1)
            raw["util_lag_2h"] = grouped["utilisation_pct"].shift(2)
            raw["util_rolling_3h"] = grouped["utilisation_pct"].transform(lambda x: x.shift(1).rolling(3, min_periods=1).mean())
            raw["packet_loss_lag_1h"] = grouped["packet_loss_pct"].shift(1)
            raw["latency_lag_1h"] = grouped["latency_ms"].shift(1)
            template_base = raw.dropna(subset=required).tail(5)
            template_cols = [c for c in ["timestamp", "node_id"] if c in template_base.columns] + required
            template = template_base[template_cols].copy()
            st.markdown("**Required input columns**")
            st.code(", ".join(required))
            st.caption("The capacity model requires engineered lag and rolling-average fields. Use the downloaded template to see the exact structure expected.")
            csv_template_download(template, "network_congestion_input_template.csv", "Download network input template")
            uploaded = st.file_uploader("Upload new network telemetry records (CSV)", type=["csv"], key="new_capacity_csv")
            if uploaded is not None:
                try:
                    incoming = pd.read_csv(uploaded)
                    missing_cols = [c for c in required if c not in incoming.columns]
                    if missing_cols:
                        st.error("Missing required columns: " + ", ".join(missing_cols))
                    elif incoming.empty:
                        st.error("The uploaded CSV contains no records.")
                    else:
                        scored = incoming.copy()
                        probability = model.predict_proba(incoming[required])[:, 1]
                        scored["congestion_probability"] = probability
                        scored["predicted_congestion"] = (probability >= float(bundle.get("threshold", 0.5))).astype(int)
                        scored["risk_band"] = pd.cut(probability, [-0.001, 0.05, 0.15, 1.001], labels=["Low", "Medium", "High"]).astype(str)
                        scored["recommended_action"] = np.select([scored.risk_band.eq("High"), scored.risk_band.eq("Medium")], ["Review capacity headroom and traffic engineering; validate before upgrade", "Monitor peak-hour trend and investigate packet loss/latency"], default="Continue routine monitoring")
                        st.success(f"Generated congestion predictions for {len(scored):,} new record(s).")
                        m1, m2, m3 = st.columns(3)
                        m1.metric("Records scored", f"{len(scored):,}")
                        m2.metric("High risk", int((scored.risk_band == "High").sum()))
                        m3.metric("Average congestion probability", f"{scored.congestion_probability.mean():.1%}")
                        st.dataframe(scored.sort_values("congestion_probability", ascending=False), use_container_width=True, hide_index=True)
                        export_panel(scored, "new_network_congestion_predictions")
                except Exception as exc:
                    st.error(f"Could not score this file: {exc}")
        else:
            st.error("The saved capacity model or source data is missing from the repository.")

    else:
        model_path = SLA / "outputs" / "sla_breach_model.joblib"
        source_path = SLA / "data" / "enterprise_sla_service_records.csv"
        if model_path.exists() and source_path.exists():
            bundle = load_model(model_path)
            model = bundle["model"]
            required = bundle["features"]
            source = load_csv(source_path)
            template_cols = [c for c in ["service_id", "account_id"] if c in source.columns] + required
            template = source[template_cols].head(5).copy()
            st.markdown("**Required input columns**")
            st.code(", ".join(required))
            csv_template_download(template, "sla_breach_input_template.csv", "Download SLA input template")
            uploaded = st.file_uploader("Upload new SLA service records (CSV)", type=["csv"], key="new_sla_csv")
            if uploaded is not None:
                try:
                    incoming = pd.read_csv(uploaded)
                    missing_cols = [c for c in required if c not in incoming.columns]
                    if missing_cols:
                        st.error("Missing required columns: " + ", ".join(missing_cols))
                    elif incoming.empty:
                        st.error("The uploaded CSV contains no records.")
                    else:
                        scored = incoming.copy()
                        probability = model.predict_proba(incoming[required])[:, 1]
                        threshold = float(bundle.get("threshold", 0.5))
                        scored["breach_probability"] = probability
                        scored["predicted_breach"] = (probability >= threshold).astype(int)
                        scored["risk_band"] = pd.cut(probability, [-0.001, 0.20, 0.50, 1.001], labels=["Low", "Medium", "High"]).astype(str)
                        scored["recommended_action"] = np.select([scored.risk_band.eq("High"), scored.risk_band.eq("Medium")], ["Immediate service assurance review; validate incident pattern and recovery plan", "Proactive account/service review; check latency, packet loss and open tickets"], default="Continue SLA monitoring and routine service review")
                        st.success(f"Generated SLA breach predictions for {len(scored):,} new record(s).")
                        m1, m2, m3 = st.columns(3)
                        m1.metric("Records scored", f"{len(scored):,}")
                        m2.metric("High risk", int((scored.risk_band == "High").sum()))
                        m3.metric("Average breach probability", f"{scored.breach_probability.mean():.1%}")
                        st.dataframe(scored.sort_values("breach_probability", ascending=False), use_container_width=True, hide_index=True)
                        export_panel(scored, "new_sla_breach_predictions")
                except Exception as exc:
                    st.error(f"Could not score this file: {exc}")
        else:
            st.error("The saved SLA model or source data is missing from the repository.")

with tabs[5]:
    st.subheader("No-code participant exercise")
    st.write("Use the prediction outputs to answer business questions. No Python, SQL or model training is required.")
    exercise = st.selectbox("Choose an exercise", ["Customer churn", "Network capacity", "SLA breach"])
    prompts = {
        "Customer churn": [
            "Identify the 10 customers with the highest churn probability.",
            "Compare the number of high-risk customers across industries.",
            "Compare monthly revenue represented by each risk band.",
            "Recommend three retention actions and explain what evidence should be validated."
        ],
        "Network capacity": [
            "Identify the five nodes with the highest congestion probability.",
            "Compare high-risk node counts across regions and technologies.",
            "Identify links meeting the upgrade screening rule.",
            "Recommend which sites should be investigated first and what further evidence is required."
        ],
        "SLA breach": [
            "Identify the 10 services with the highest breach probability.",
            "Compare high-risk services across regions and service types.",
            "Investigate whether downtime, latency, packet loss and incident counts show useful patterns.",
            "Recommend a service assurance action without treating a prediction as proof of breach."
        ]
    }
    st.markdown("### Questions to investigate")
    for i, prompt in enumerate(prompts[exercise], 1):
        st.markdown(f"{i}. {prompt}")
    st.markdown("### Suggested no-code workflow in Excel")
    st.markdown("""
    1. Download the relevant watchlist using the Excel export in its dashboard tab.
    2. Open the workbook and select the data range; use **Format as Table**.
    3. Sort the probability column from largest to smallest.
    4. Filter by risk band, region, industry, service type or technology.
    5. Apply conditional formatting to the probability column.
    6. Insert a PivotTable to count records by risk band and region/category.
    7. Use Copilot (if enabled by your organisation) to summarise patterns and draft recommendations.
    8. Validate the results against the source data before presenting.
    """)
    st.markdown("### Copilot prompts")
    copilot_prompt = st.selectbox("Choose a prompt to copy", [
        "Summarise the main patterns in this table. Compare risk bands by region and identify the largest concentrations. Do not assume correlation proves causation.",
        "Identify the 10 highest-risk records and explain which fields support further investigation. Distinguish model predictions from observed facts.",
        "Create a concise management summary of the risk distribution, key observations, limitations and recommended human follow-up actions.",
        "Compare the records by risk band using counts and relevant financial or operational measures. State any assumptions and avoid claiming that a prediction is certain."
    ])
    st.text_area("Copilot prompt", value=copilot_prompt, height=120)
    st.info("Copilot availability depends on the organisation's Microsoft 365 licence and tenant configuration. The exercise can be completed manually in Excel if Copilot is unavailable.")

with tabs[6]:
    st.subheader("Business decision log")
    st.write("Capture the team's interpretation. This is a training record, not an automated approval workflow.")
    with st.form("decision_form", clear_on_submit=True):
        c1, c2 = st.columns(2)
        scenario = c1.selectbox("Scenario", ["Customer churn", "Network capacity", "SLA breach"])
        record_id = c2.text_input("Customer / node / service ID")
        risk = c1.selectbox("Risk level", ["High", "Medium", "Low", "Needs review"])
        owner = c2.text_input("Proposed owner / team")
        evidence = st.text_area("Evidence to validate")
        action = st.text_area("Proposed action")
        approval = st.selectbox("Approval status", ["Not reviewed", "Pending human review", "Approved", "Rejected"])
        submitted = st.form_submit_button("Add decision")
    if "decision_log" not in st.session_state:
        st.session_state.decision_log = []
    if submitted:
        st.session_state.decision_log.append({
            "scenario": scenario, "record_id": record_id, "risk_level": risk,
            "owner": owner, "evidence_to_validate": evidence, "proposed_action": action,
            "approval_status": approval
        })
        st.success("Decision added to this session's log.")
    log_df = pd.DataFrame(st.session_state.decision_log)
    if not log_df.empty:
        st.dataframe(log_df, use_container_width=True, hide_index=True)
        export_panel(log_df, "business_decision_log")
    else:
        st.info("No decisions recorded yet.")

st.divider()
st.caption("Training environment: synthetic datasets and illustrative risk thresholds. Confirm source data, model performance, business rules and human approval requirements before any real-world use.")
