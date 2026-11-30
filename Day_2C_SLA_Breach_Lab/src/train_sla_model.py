from pathlib import Path
import json, joblib, numpy as np, pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import precision_score, recall_score, f1_score, roc_auc_score, average_precision_score, confusion_matrix, classification_report

ROOT=Path(__file__).resolve().parents[1]; OUT=ROOT/"outputs"; OUT.mkdir(exist_ok=True)
df=pd.read_csv(ROOT/"data/enterprise_sla_service_records.csv")
target="sla_breach_next_30d"
features=["region","industry","service_type","service_tenure_months","sla_availability_target_pct","monthly_sla_target_downtime_hours","measured_availability_pct","downtime_hours_30d","average_latency_ms","packet_loss_pct","incidents_30d","support_tickets_30d","mean_response_time_hours","mean_resolution_time_hours","peak_utilisation_pct","prior_sla_breach"]
cat=["region","industry","service_type"]; num=[c for c in features if c not in cat]
# Random stratified split is suitable for this cross-sectional synthetic service dataset.
from sklearn.model_selection import train_test_split
X_train,X_test,y_train,y_test=train_test_split(df[features],df[target],test_size=.25,random_state=42,stratify=df[target])
prep=ColumnTransformer([("num",Pipeline([("imp",SimpleImputer(strategy="median")),("scale",StandardScaler())]),num),("cat",Pipeline([("imp",SimpleImputer(strategy="most_frequent")),("ohe",OneHotEncoder(handle_unknown="ignore"))]),cat)])
model=Pipeline([("prep",prep),("clf",RandomForestClassifier(n_estimators=300,min_samples_leaf=3,class_weight="balanced",random_state=42,n_jobs=-1))])
model.fit(X_train,y_train); prob=model.predict_proba(X_test)[:,1]; threshold=.5; pred=(prob>=threshold).astype(int)
metrics={"records":len(df),"breach_rate":float(df[target].mean()),"train_rows":len(X_train),"test_rows":len(X_test),"threshold":threshold,"precision":float(precision_score(y_test,pred,zero_division=0)),"recall":float(recall_score(y_test,pred,zero_division=0)),"f1":float(f1_score(y_test,pred,zero_division=0)),"roc_auc":float(roc_auc_score(y_test,prob)),"pr_auc":float(average_precision_score(y_test,prob)),"confusion_matrix":confusion_matrix(y_test,pred).tolist()}
(OUT/"model_metrics.json").write_text(json.dumps(metrics,indent=2)); joblib.dump({"model":model,"features":features,"threshold":threshold},OUT/"sla_breach_model.joblib")
preds=X_test.copy(); preds["service_id"]=df.loc[X_test.index,"service_id"]; preds["account_id"]=df.loc[X_test.index,"account_id"]; preds["actual_sla_breach"]=y_test; preds["breach_probability"]=prob; preds["predicted_breach"] = pred
preds["risk_band"]=pd.cut(prob,[-.001,.20,.50,1.001],labels=["Low","Medium","High"]).astype(str)
preds.to_csv(OUT/"sla_test_predictions.csv",index=False)
latest=df.copy(); latest["breach_probability"]=model.predict_proba(latest[features])[:,1]
latest["risk_band"]=pd.cut(latest.breach_probability,[-.001,.20,.50,1.001],labels=["Low","Medium","High"]).astype(str)
latest["recommended_action"]=np.select([latest.risk_band.eq("High"),latest.risk_band.eq("Medium")],["Immediate service assurance review; validate incident pattern and recovery plan","Proactive account/service review; check latency, packet loss and open tickets"],default="Continue SLA monitoring and routine service review")
watch=latest.sort_values("breach_probability",ascending=False)[["service_id","account_id","region","industry","service_type","sla_availability_target_pct","measured_availability_pct","downtime_hours_30d","average_latency_ms","packet_loss_pct","incidents_30d","support_tickets_30d","breach_probability","risk_band","recommended_action"]]
watch.to_csv(OUT/"sla_breach_watchlist.csv",index=False)
print(json.dumps(metrics,indent=2)); print("\\nRisk bands:\\n",watch.risk_band.value_counts().to_string()); print("\\nOutputs:",OUT)
