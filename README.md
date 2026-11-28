<div align="center">

# Unfinished Homes, Ireland 2017

**Where are Ireland's 10,000 never-started homes concentrated,<br>and which unfinished estates should be reviewed first?**

An interactive Streamlit dashboard for council planning teams and the Department of Housing.

![Python](https://img.shields.io/badge/Python-3.12-3776AB?logo=python&logoColor=white)
![Streamlit](https://img.shields.io/badge/Streamlit-1.50+-FF4B4B?logo=streamlit&logoColor=white)
![scikit-learn](https://img.shields.io/badge/scikit--learn-models-F7931E?logo=scikitlearn&logoColor=white)
![pandas](https://img.shields.io/badge/pandas-data-150458?logo=pandas&logoColor=white)
![Data](https://img.shields.io/badge/data-CC%20BY--SA%204.0-2E7D32)

<!-- After deploying, replace the link below with your app's URL -->
**[▶ Open the live app](https://your-app-name.streamlit.app)**

</div>

---

## Key findings

| | |
|:---:|:---|
| **10,000** | planned homes on Ireland's 421 unfinished estates were never started |
| **63%** | of them are on just **67** large estates (100+ homes) |
| **87%** | of estates had no construction activity at the 2017 survey |
| **60** | estates to review first: they hold **5,584** never-started homes (56% of the national total), across 20 councils |

<p align="center">
  <img src="images/by_estate_size.png" width="49%" alt="Homes never started by estate size">
  <img src="images/by_province.png" width="49%" alt="Homes never started by province">
</p>

## Recommendation

| | |
|---|---|
| **Action** | Review each of the 60 estates (50+ homes, at least half never started, no activity) and decide: restart, enforce planning conditions, or let the permission lapse. |
| **Owner** | Department of Housing unfinished housing team, with the 20 councils concerned. |
| **Measure** | A decision recorded for every estate within 12 months; change in homes never started at the next survey. |

---

## What the dashboard does

| Section | What it shows |
|---|---|
| **Sidebar filters** | Area (whole of Ireland or one province), council, minimum estate size, minimum share never started, and only estates with no construction activity |
| **Headline numbers** | Estates, homes never started, average share never started, and construction activity, each compared with the national figure |
| **Overview** | The main finding, with homes never started by estate size and by province |
| **Councils and estates** | The top 10 councils and top 10 estates, with detail tables |
| **Prediction** | Enter an estate's details, and both models predict the share never started and whether construction is active |
| **Model performance** | Each model compared with a baseline, plus the decision tree's results on the test set |
| **Summary** | Context, question, evidence, insight, recommendation and limitations |

Empty selections show a warning instead of an empty chart, and the data and models are cached so the page stays fast.

---

## How the models perform

Both models were tested on 106 estates they never saw during training, and each is compared with a simple baseline.

<p align="center">
  <img src="images/regression_vs_baseline.png" width="49%" alt="Regression error compared with baseline">
  <img src="images/tree_vs_baseline.png" width="49%" alt="Decision tree compared with baseline">
</p>

| Model | Predicts | Result | Baseline |
|---|---|---|---|
| **Linear regression** | share of an estate's homes never started | average error **20.6 pts**; explains 22% of the variation (cross-validated R²) | always the mean: 24.5 pts |
| **Decision tree** (depth 3) | whether construction is active | finds **8 of 14** active estates (57 false alarms); cross-validated ROC-AUC 0.60 | always "no": finds 0 of 14 |

<p align="center">
  <img src="images/tree_results_grid.png" width="45%" alt="Decision tree results grid">
</p>

The models are modest. They confirm the pattern (larger, house-only estates have more homes never started) but are not reliable enough to judge individual estates on their own.

---

## How it works

```mermaid
flowchart LR
    A[(Survey CSV<br/>421 estates)] --> B[housing_analysis.py<br/>clean · features · models]
    B --> C[app.py<br/>filters · charts · prediction]
    B --> D[Supporting notebook<br/>checks every figure]
    C --> E((Dashboard))
```

- **`housing_analysis.py`** holds all the logic: cleaning, feature engineering, the two models, filters and metrics. It never imports Streamlit, so it can be tested on its own.
- **`app.py`** holds only the layout, widgets and charts. It filters the data once, and every number and chart is built from that one filtered table.
- **`CA3_Supporting_Notebook.ipynb`** recalculates every headline figure from the raw file, independently of the module, and stops with an error if anything does not match.

---

## Quick start

```bash
# 1. get the code
git clone https://github.com/your-username/unfinished-homes-dashboard.git
cd unfinished-homes-dashboard

# 2. install the libraries
pip install -r requirements.txt

# 3. run the dashboard (opens at http://localhost:8501)
streamlit run app.py
```

<details>
<summary><b>Windows: using Anaconda Prompt or a virtual environment</b></summary>

**Anaconda Prompt**
```
cd /d "D:\path\to\unfinished-homes-dashboard"
pip install streamlit
streamlit run app.py
```

**PowerShell with a virtual environment**
```
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
streamlit run app.py
```
If PowerShell says running scripts is disabled, run `Set-ExecutionPolicy -Scope CurrentUser RemoteSigned` once and try again.

If you replace the files while the app is running, stop it with Ctrl+C, delete the `__pycache__` folder, and start it again.
</details>

Check the analysis module without Streamlit:
```bash
python housing_analysis.py
```

Deploy it online: see **[DEPLOY.md](DEPLOY.md)**.

---

## Project structure

```
├── app.py                          # dashboard layout, widgets and charts
├── housing_analysis.py             # all analysis logic (no Streamlit)
├── CA3_Supporting_Notebook.ipynb   # analysis, leakage check and verification
├── data/
│   └── unfinished_housing_survey_2017.csv
├── images/                         # charts used in this README
├── .streamlit/
│   └── config.toml                 # dark green theme
├── requirements.txt
├── DEPLOY.md                       # how to put the app online
└── AI_DECLARATION.md
```

---

## Data

- **Source:** [Unfinished Housing Survey 2017](https://data.gov.ie/dataset/unfinished-housing-survey-2017), Department of Housing, Local Government and Heritage (data.gov.ie)
- **Licence:** CC BY-SA 4.0
- **Collected:** site visits by council staff, July to September 2017
- **Size:** 421 estates, 58 columns. Read with `cp1252` encoding (saved from Excel); do not re-save it in Excel.
- **Privacy:** the records describe estates, not people, so the app can be shared publicly.

## Method

- **Cleaning:** totals row removed, Yes/No answers standardised, dates parsed, impossible dates set to missing, blank counts set to 0.
- **Features:** shares of each estate's homes at each stage, log of estate size, years since planning permission, roads and lighting completion, one-hot encoded province.
- **Leakage check:** the "active unit" counts were left out of the decision tree. They record the same thing as the target, and adding them raises the score from 0.60 to 0.70 for the wrong reason.
- **Reproducibility:** `random_state=42` on every split and model; missing values filled with training-set medians only.

## Testing

| Test | Result |
|---|---|
| Filters that match nothing | warning shown, no empty charts |
| A single estate | all numbers, charts and tables draw correctly |
| A selection where every home was started | charts replaced by a message |
| Prediction inputs that add up to more than 100% | warning instead of a prediction |
| Fresh reload | opens on the whole of Ireland with no filters applied |
| Headline figures vs independent calculation | all match exactly |

## Limitations

- A single survey (2017): it shows where estates were, not whether they improved.
- Model accuracy is modest: suitable for confirming patterns, not for judging individual estates.
- No location, financial or demand data; the results show associations, not causes.

---

<div align="center">

**Sofiia Trofymova** · DATB08014 Big Data Mining and Analysis

Built on the regression and decision tree from my CA2 project. See [AI_DECLARATION.md](AI_DECLARATION.md) for how AI tools were used.

</div>
