from pathlib import Path
import json, joblib, numpy as np, pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.metrics import classification_report, confusion_matrix, roc_auc_score, average_precision_score, precision_score, recall_score, f1_score

ROOT=Path(__file__).resolve().parents[1]; OUT=ROOT/"outputs"; OUT.mkdir(exist_ok=True)
df=pd.read_csv(ROOT/"data/network_telemetry_hourly.csv",parse_dates=["timestamp"]).sort_values(["node_id","timestamp"])
g=df.groupby("node_id",group_keys=False)
df["util_lag_1h"]=g.utilisation_pct.shift(1); df["util_lag_2h"]=g.utilisation_pct.shift(2)
df["util_rolling_3h"]=g.utilisation_pct.transform(lambda s:s.shift(1).rolling(3,min_periods=1).mean())
df["packet_loss_lag_1h"]=g.packet_loss_pct.shift(1); df["latency_lag_1h"]=g.latency_ms.shift(1)
df=df.dropna(subset=["util_lag_2h"]).copy()
features=["region","technology","capacity_gbps","traffic_gbps","utilisation_pct","packet_loss_pct","latency_ms","active_circuits","hour","day_of_week","util_lag_1h","util_lag_2h","util_rolling_3h","packet_loss_lag_1h","latency_lag_1h"]
target="congested_next_hour"
cutoff=df.timestamp.quantile(.80); train=df[df.timestamp<cutoff]; test=df[df.timestamp>=cutoff]
cat=["region","technology"]; num=[c for c in features if c not in cat]
prep=ColumnTransformer([("num",Pipeline([("imp",SimpleImputer(strategy="median")),("scale",StandardScaler())]),num),("cat",Pipeline([("imp",SimpleImputer(strategy="most_frequent")),("ohe",OneHotEncoder(handle_unknown="ignore"))]),cat)])
model=Pipeline([("prep",prep),("clf",HistGradientBoostingClassifier(max_iter=120,learning_rate=.08,max_leaf_nodes=15,random_state=42))])
model.fit(train[features],train[target].astype(int)); prob=model.predict_proba(test[features])[:,1]; pred=(prob>=.5).astype(int)
metrics={"train_rows":len(train),"test_rows":len(test),"test_start":str(test.timestamp.min()),"test_end":str(test.timestamp.max()),"test_positive_rate":float(test[target].mean()),"threshold":.5,"precision":float(precision_score(test[target],pred,zero_division=0)),"recall":float(recall_score(test[target],pred,zero_division=0)),"f1":float(f1_score(test[target],pred,zero_division=0)),"roc_auc":float(roc_auc_score(test[target],prob)),"pr_auc":float(average_precision_score(test[target],prob)),"confusion_matrix":confusion_matrix(test[target],pred).tolist()}
(OUT/"model_metrics.json").write_text(json.dumps(metrics,indent=2)); joblib.dump({"model":model,"features":features,"threshold":.5},OUT/"capacity_risk_model.joblib")
preds=test[["timestamp","node_id","region","technology","capacity_gbps","traffic_gbps","utilisation_pct","packet_loss_pct","latency_ms","active_circuits","next_hour_utilisation_pct",target]].copy()
preds["congestion_probability"]=prob; preds["predicted_congestion"]=pred
preds["risk_band"]=pd.cut(prob,[-.001,.05,.15,1.001],labels=["Low","Medium","High"]).astype(str)
preds.to_csv(OUT/"capacity_risk_predictions.csv",index=False)
latest=df.sort_values("timestamp").groupby("node_id").tail(1).copy(); latest["congestion_probability"]=model.predict_proba(latest[features])[:,1]
latest["risk_band"]=pd.cut(latest.congestion_probability,[-.001,.05,.15,1.001],labels=["Low","Medium","High"]).astype(str)
latest["recommended_action"]=np.select([latest.risk_band.eq("High"),latest.risk_band.eq("Medium")],["Review capacity headroom and traffic engineering; validate before upgrade","Monitor peak-hour trend and investigate packet loss/latency"],default="Continue routine monitoring")
latest[["timestamp","node_id","region","technology","capacity_gbps","traffic_gbps","utilisation_pct","packet_loss_pct","latency_ms","congestion_probability","risk_band","recommended_action"]].to_csv(OUT/"node_congestion_watchlist.csv",index=False)
links=pd.read_csv(ROOT/"data/link_monthly_utilisation.csv")
links["upgrade_screen"]=(links.may_p95_utilisation_pct>=85)&(links.june_p95_utilisation_pct>=85)
links["underutilised_screen"]=(links.may_p95_utilisation_pct<15)&(links.june_p95_utilisation_pct<15)
links.sort_values(["upgrade_screen","monthly_recurring_charge_ngn"],ascending=[False,False]).to_csv(OUT/"link_capacity_screen.csv",index=False)
print(json.dumps(metrics,indent=2)); print("Outputs saved in",OUT)
