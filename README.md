# BevSight

**Predictive Cooler Maintenance for a Beverage Bottler using Machine Learning**

A Python + Machine Learning website, built with Streamlit, scikit-learn, pandas and Plotly:

| Problem | ML type | Chosen model | Test result |
|---|---|---|---|
| Which shop coolers will break down in the next 30 days? | Classification | Logistic Regression (beat Random Forest) | Catches 75% of breakdowns, 85% accuracy, ROC-AUC 0.86 |

> All data is **sample data** made by `generate_data.py` for this demo. With a company's real cooler service records, the same scripts would retrain the model.

## How to run

Run these one at a time in PowerShell, inside this folder:

```powershell
python -m pip install -r requirements.txt
```
```powershell
python generate_data.py
```
```powershell
python train_models.py
```
```powershell
python -m streamlit run app.py
```

The website opens at http://localhost:8501. After the first time, only the last command is needed.

## Files

| File | What it does |
|---|---|
| `generate_data.py` | Creates sample data: 2,000 past coolers (with "did it break?") and 500 coolers in shops today |
| `train_models.py` | Trains two models, tests them on unseen coolers, keeps the better one, and saves the model and scores |
| `app.py` | The website: Home · Cooler Risk · About the Model |
| `cooler_store.py` | The main cooler list: uploads add new coolers and update existing ones; nothing is deleted |
| `make_test_files.py` | Creates the files in `test_files/` for trying the cooler upload |
| `EXPLAINED.md` | Plain-language explanation and likely interview questions |
| `data/` | CSV files (created by `generate_data.py`) |
| `data/sample_upload.csv` | A 30-cooler list to try **Cooler Risk → Upload & update list** |
| `data/cooler_list.csv` | The main cooler list used by the website (back to the original by **Reset**) |
| `models/` | Saved models and `metrics.json` (created by `train_models.py`) |

## 3-minute demo script

1. **Home (20 s):** "A bottler has thousands of coolers in shops. When one breaks, the shop loses sales. My ML model predicts which coolers will break in the next 30 days."
2. **Cooler Risk → Coolers (20 s):** the risk cards, the full list and the map below it. "Each dot is a cooler in Ludhiana; red means likely to break in the next 30 days."
3. **Cooler Risk → Check one cooler (60 s):** move *Days since last service* to 0 and watch the chance drop. Move *Inside temperature* up and watch it rise. "The model learned these patterns from past breakdowns."
4. **Repair or replace, then Summer plan (30 s):** "It turns predictions into decisions: which coolers to replace, and which to service in March before the summer rush."
5. **Upload & update list (20 s):** upload `test_files/13_update_20_old_add_15_new.csv`. "New data from the field: the model checks every cooler and shows them on a map. Saving adds the 15 new coolers and updates the 20 that were just serviced, so their risk drops."
6. **About the Model (20 s):** "I compared a simple model with a Random Forest on data they never saw. The simpler one won, so I used it. Recall matters most here, because a missed breakdown costs more than a false alarm."
