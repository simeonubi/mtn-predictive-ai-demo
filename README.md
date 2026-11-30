# Day 2 Integrated Predictive AI & Business Decision Lab

This package combines the three supplied Day 2 machine-learning labs into one Streamlit application:
- Enterprise customer churn
- Network capacity and congestion
- Enterprise SLA breach risk

It preserves the original lab folders, prediction outputs, training scripts, notebooks, model files, participant workbooks, facilitator guides and answer keys.

## Run

1. Extract the ZIP file.
2. Open a terminal in the extracted `Day_2_Integrated_Predictive_AI_Lab` folder.
3. Create/activate a Python environment.
4. Install dependencies:

```bash
python -m pip install -r requirements.txt
```

5. Start the integrated application:

```bash
python -m streamlit run app.py
```

## What is new

- One dashboard with overview, churn, network capacity and SLA tabs.
- Search/filter/sort watchlists.
- CSV and Excel exports of filtered prediction results.
- Guided no-code exercise with business questions and Copilot prompts.
- Session-based business decision log.
- Clear distinction between model prediction, screening rule and confirmed business outcome.

## Important

All datasets are synthetic training data. The probability thresholds and recommended actions are illustrative, not approved operational policy. Predictions must be validated by accountable staff before customer contact, network investment, contractual breach determinations or financial credits.

The application uses the existing prediction CSVs. To regenerate predictions, run the appropriate training script from its original lab folder:

```bash
python Day_2_Predictive_AI_Lab_Pack/src/train_churn_model.py
python Day_2B_Network_Capacity_Lab/src/train_capacity_model.py
python Day_2C_SLA_Breach_Lab/src/train_sla_model.py
```

Run each command from the integrated package root. Training dependencies are consolidated below; individual lab requirements files are retained.

## Predicting new records

The integrated app includes a **Predict New Data** tab. Participants can select customer churn, network congestion, or SLA breach, download a CSV input template, upload new records, run the corresponding saved model, review risk scores/actions, and export the scored results as CSV or Excel. The uploaded records must contain the required model input columns shown in the tab. For network congestion, the template includes engineered lag and rolling-average features required by the trained model.

The saved models and sample data are synthetic training assets. Do not use these models for live MTN operational or customer decisions without proper data governance, validation, monitoring, and approval.
