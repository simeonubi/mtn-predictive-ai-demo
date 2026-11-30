# Day 2 Predictive AI Lab Pack
## Lab 2A: Enterprise Customer Churn Prediction

### Contents
- `Day_2_Facilitator_Guide.docx` — session plan and facilitation notes.
- `Day_2_Participant_Workbook.docx` — participant exercises and response spaces.
- `Day_2_Facilitator_Answer_Key.docx` — reference answers and debrief guidance.
- `Day_2_Data_Dictionary_and_Results_Template.xlsx` — field definitions and results template.
- `data/enterprise_customer_churn.csv` — 5,000 synthetic enterprise customer records.
- `notebooks/Day_2_Enterprise_Churn_Prediction.ipynb` — guided notebook.
- `src/train_churn_model.py` — reusable model-training script.
- `app.py` — Streamlit dashboard for the generated watchlist.
- `requirements.txt` — Python dependencies.
- `outputs/` — generated outputs are written here when the model is run.

### Setup
Use Python 3.10 or later. From the project root:

```bash
python -m venv .venv
source .venv/bin/activate       # macOS/Linux
# .venv\\Scripts\\activate  # Windows PowerShell
python -m pip install --upgrade pip
pip install -r requirements.txt
```

### Run the notebook
Open Jupyter:
```bash
jupyter notebook
```
Open `notebooks/Day_2_Enterprise_Churn_Prediction.ipynb` and run cells from top to bottom.

### Run the Python pipeline
From the project root:
```bash
python src/train_churn_model.py
```
The script creates:
- `outputs/model_comparison.csv`
- `outputs/test_predictions.csv`
- `outputs/enterprise_churn_watchlist.csv`
- `outputs/churn_model.joblib`

### Launch the dashboard
After running the pipeline:
```bash
streamlit run app.py
```
Open the local address displayed in the terminal by Streamlit.

### Dataset notes
- Records: 5,000
- Columns: 15
- Target: `Churn` (1 = churned, 0 = retained)
- Synthetic target prevalence in this generated sample: 12.2%
- Customer IDs are synthetic.
- The data is for training only and is not actual MTN customer information.

### Important modelling notes
- The pipeline excludes `Customer_ID` from features.
- It uses a stratified train/test split.
- Numerical and categorical preprocessing is fitted inside the training pipeline.
- The model comparison reports precision, recall, F1, ROC-AUC and PR-AUC.
- The script selects the demonstration model by recall, then PR-AUC. This is a teaching choice, not a universal production selection rule.
- Risk bands (below 30%, 30–60%, above 60%) are illustrative. They are not calibrated business thresholds.
- Model predictions must support human review, not trigger automatic customer treatment.
- Synthetic data cannot establish actual churn drivers or expected MTN model performance.

### Suggested training sequence
1. Discuss the business problem and target definition.
2. Inspect the data and churn balance.
3. Explore potential churn indicators.
4. Train and compare Logistic Regression and Random Forest.
5. Review the confusion matrix and evaluation metrics.
6. Produce and inspect the customer watchlist.
7. Discuss retention actions, operational capacity, privacy, fairness and monitoring.
