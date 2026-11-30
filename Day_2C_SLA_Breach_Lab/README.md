# Day 2C — Enterprise SLA Breach Prediction
All records are synthetic and for training only.

## Run
```bash
conda activate mtn-day2
python -m pip install -r requirements.txt
python src/train_sla_model.py
python -m streamlit run app.py
```
Run commands from this project directory. The script generates model metrics, test predictions, model artifact and service watchlist under outputs/.

## Business target
Predict whether an enterprise service will experience an SLA breach in the next 30 days (`sla_breach_next_30d`). Inputs represent service and operational observations from the preceding 30 days. IDs are excluded from model features.

## Governance
Risk bands are illustrative display categories: Low <20%, Medium 20–<50%, High >=50%. The model threshold and display bands are training assumptions, not approved operational policy. Predictions should trigger service assurance review, not automatic customer penalties or contract changes.
