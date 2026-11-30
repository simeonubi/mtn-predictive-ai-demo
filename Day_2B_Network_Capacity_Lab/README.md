# Day 2B — Network Capacity & Congestion Prediction
All data is synthetic and for training only.

## Setup
Reuse the working Day 2 environment:
```bash
conda activate mtn-day2
python -m pip install -r requirements.txt
```
Or create a separate Python 3.11 environment if preferred.

## Run
```bash
python src/train_capacity_model.py
python -m streamlit run app.py
```
Run commands from this project folder. The training script creates the `outputs/` files consumed by the dashboard.

## Contents
- `data/network_telemetry_hourly.csv`: 34,512 hourly observations across 48 synthetic nodes.
- `data/link_monthly_utilisation.csv`: 400 synthetic links with May/June P95 utilisation.
- `data/Data_Dictionary.xlsx`: field definitions.
- `notebooks/Day_2B_Network_Capacity.ipynb`: guided analysis and modelling.
- `src/train_capacity_model.py`: feature engineering, time-based split, model, evaluation and watchlists.
- `app.py`: Streamlit dashboard.
- `facilitator/` and `participant/`: teaching materials.

## Modelling notes
Target: next-hour utilisation >=85%. The next-hour utilisation field is used only to define the target and is excluded from model features. A chronological 80/20 holdout is used. Risk bands and the 85% threshold are illustrative training assumptions, not approved network policy. Predictions trigger investigation, not automatic upgrades.

## Training sequence
Lab 2B covers capacity/congestion prediction. The separate SLA-breach prediction exercise will follow as Lab 2C.
