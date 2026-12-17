# BevSight, explained simply

Read this on 15 Dec, with the website open beside it.

---

## 1. The project in two sentences

> "BevSight is a Python website with a machine learning model for a beverage bottler. It predicts which coolers in shops will break down in the next 30 days, so they can be fixed in advance, and shows how much shop sales each breakdown would put at risk."

## 2. Why this problem?

- **Coolers:** bottlers place thousands of branded visi-coolers in shops. A broken cooler means warm drinks, lost sales and an unhappy retailer, and it hurts most in April–June. Coca-Cola bottlers in India really do run cooler tracking systems (QR codes, repair tickets), so this is a real problem. My project adds **prediction** on top of tracking.

## 3. The data (be honest about this)

- The company's real data isn't public, so `generate_data.py` creates **realistic sample data**.
- It follows patterns from real life: old coolers break more, missed services and high inside temperatures raise the risk.
- **If asked "is the data real?":** "No, it's sample data I generated with realistic patterns. The point is the pipeline. With LBPL's real cooler service records, I would retrain the same model, and the results would reflect reality."

### Cooler data (2,000 past coolers)
Age, repairs in the last 12 months, inside temperature (ideal is about 4 °C), complaints, days since last service, power cuts in the area, door openings per day, cooler model, and the answer column: **did it break down in the next 30 days? (1 = yes, 0 = no)**. About 18% did.

---

## 4. The model: will the cooler break? (classification)

**Classification** means predicting a category, here *yes, it will break* or *no, it won't*.

**Steps:**
1. Split the 2,000 coolers: **80% to learn from, 20% to test** (the model never sees the test set while learning). "Stratified" means both parts keep the same share of breakdowns.
2. Train two models:
   - **Logistic Regression:** gives each factor a weight, adds them up, and turns the total into a probability between 0% and 100%.
   - **Random Forest:** 400 decision trees, each asking yes/no questions ("age > 7?", "temperature > 8 °C?"). They vote, and the share of votes is the probability.
3. Compare them on the test set. **Logistic Regression won slightly** (AUC 0.860 vs 0.856), so the site uses it.
4. Flag a cooler when its chance is **30% or more**.

**Results on the 400 test coolers (from the confusion matrix):**

| | Predicted OK | Predicted will break |
|---|---|---|
| **Actually OK** | 285 correct | 42 false alarms |
| **Actually broke** | 18 missed | 55 caught |

- **Accuracy 85%:** correct on 340 of 400.
- **Recall 75%:** of 73 real breakdowns, we caught 55. **This is the most important number**, because a missed breakdown in summer costs lost sales.
- **Precision 57%:** of 97 flagged coolers, 55 really broke. The other 42 were false alarms, but a false alarm only costs a check-up.
- **ROC-AUC 0.86:** how well it ranks risky coolers above safe ones (0.5 = guessing, 1.0 = perfect).

**Why a 30% threshold, not 50%?** "Missing a breakdown costs more than an extra check-up, so I lowered the threshold to catch more breakdowns and accepted a few more false alarms."

**What matters most?** Age, repairs, days since service and inside temperature. This is measured by **permutation importance**: shuffle one column and see how much worse the model gets.

### What the website does with it
- **Risk list and map:** every cooler with its breakdown chance.
- **Check one cooler (what-if):** move sliders and the model predicts again live, for example "service it today: 70% → 48%".
- **Repair or replace:** if the chance is at least 50% **and** (repair money in 12 months + expected next repair) is more than ₹18,000 (60% of a ₹30,000 new cooler), or the cooler is 9+ years old, **replace it**.
- **Summer plan:** priority = shop's monthly sales × 1.45 (summer boost) × breakdown chance = **sales at risk**. Service the top ones in March.
- **Upload & update list:** upload any cooler list as a CSV file (Excel → Save As → CSV). The model predicts every row and you can download the results. It checks the file first: missing columns give a clear message, rows with empty or wrong values are skipped and listed, and column names like `Age Years` still work. Try it with `data/sample_upload.csv`.

---

## 5. Tools used

| Tool | Used for |
|---|---|
| **Python** | everything |
| **pandas / NumPy** | data tables and calculations |
| **scikit-learn** | models, train/test split, metrics, pipelines |
| **Streamlit** | turning the Python script into a website |
| **Plotly** | charts and the map |
| **joblib** | saving trained models to files |

A **pipeline** (scikit-learn) bundles the preparation steps (scaling numbers, one-hot encoding the cooler model) with the model. The website then sends raw data in and gets predictions out, with no chance of preparing data differently at training time and prediction time.

---

## 6. Likely interview questions, with answers

**Q: Why did you choose this project?**
A: "I researched LBPL and learned that Coca-Cola bottlers manage thousands of coolers in shops, and that a broken cooler in Punjab's summer means lost sales. I wanted a project that solves a problem a bottler really has."

**Q: Is the data real?**
A: "No, it's generated sample data with realistic patterns, because company data isn't public. The pipeline is the real part: with real records I'd retrain it."

**Q: Why Logistic Regression and not something fancier?**
A: "I tested Random Forest too. On unseen data, Logistic Regression was slightly better and is easier to explain, so I chose it. I let the test results decide."

**Q: What is overfitting? How did you avoid it?**
A: "Overfitting is when a model memorises the training data but fails on new data. I tested on coolers the model never saw and limited the Random Forest's tree depth."

**Q: Why is recall more important than precision here?**
A: "A missed breakdown means a warm cooler and lost sales for weeks. A false alarm only costs one technician visit."

**Q: How would this work at LBPL for real?**
A: "Connect it to their service records (repairs and complaints) and their shop sales from the distributor system, retrain monthly, and add live cooler temperatures from IoT sensors, which Coca-Cola India has already tested with connected coolers."

**Q: Can it work with our own data?**
A: "Yes. The Upload tab takes a CSV of coolers, checks it, predicts every row and gives a downloadable result. For training on your history, I'd add your past breakdown records and rerun `train_models.py`."

**Q: What would you improve?**
A: "Use real data; try gradient boosting (XGBoost); add a QR code on each cooler so technicians can report problems; put it online with a login for technicians."

**Q: What is a confusion matrix?**
A: "A 2×2 table comparing predictions with reality: correct OKs, false alarms, missed breakdowns and caught breakdowns."

**Q: What does `random_state` / seed do?**
A: "It fixes the randomness so the same data and results come out every run, which makes the work reproducible."

---

## 7. Numbers to remember

- 2,000 past coolers, 500 in the fleet today, 18% breakdown rate
- Cooler model: **85% accuracy, 75% recall, AUC 0.86**, alert threshold 30%
- New cooler ₹30,000; replace if repair money is above ₹18,000 (60%)
- Summer sales are about 1.45× the yearly average

## The main cooler list (updated by uploads)
- The Cooler Risk page shows the company's **main cooler list**. It starts with 500 sample coolers.
- Uploading a cooler file and pressing **Save to the main list**:
  - a **new cooler_id** is **added**
  - an **existing cooler_id** gets its details **updated** and its risk re-predicted
  - coolers not in the file **stay** (nothing is deleted)
- **Layout:** the menu is at the top (Home · Cooler Risk · About the Model). Cooler Risk has its own sidebar with 5 sections: Coolers (list + map), Repair or replace, Summer service plan, Check one cooler, Upload & update list.
- **Spotting new coolers:** sort or look at the **Age** column; newly placed coolers have a low age.

**Q: Why not just upload a list every time?**
A: The saved list is what the whole app uses: the Dashboard, Map, Repair or Replace and Summer plan. Uploads keep it up to date, like a real company updating its records every month.
