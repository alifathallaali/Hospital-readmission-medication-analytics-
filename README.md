# Hospital Readmission & Medication Analytics

An end-to-end healthcare analytics and clinical commercial intelligence project: data cleaning and cohort validation, statistical analysis, 30-day readmission risk modeling evaluated on a sealed hold-out, advanced regimen complexity and gradient boosting modeling (Phases 2–3), multi-source healthcare/pharmaceutical exploration (Medicaid utilization, FDA FAERS safety, Synthea EHR/FHIR, CMS HRRP penalties), SQL exploration of EHR-structured data (MIMIC-IV demo), and a FastAPI + Streamlit deployment pipeline.

**Author:** Ali Aboelsaad | Pharmacist & MBA/CIM-trained healthcare commercial & data analytics professional | [LinkedIn](https://www.linkedin.com/in/ali-aboelsaad-acim) | [Live Dashboard](https://alifathallaali-hospital-readmission-medication-a-apphome-rjqfxi.streamlit.app) | [Live API](https://hospital-readmission-medication-analytics.onrender.com)

## Business question
Hospitals cannot follow up with every discharged patient. Which patients are most likely to return within 30 days, and how many readmissions could a limited follow-up team reach by focusing on the highest-risk patients?

## Skills demonstrated
Python (pandas, scikit-learn, FastAPI, Pydantic, modular `src/` pipelines), SQL (joins, CTEs, window functions), statistical testing, cohort design and leakage prevention, model evaluation on imbalanced data (cross-validation, calibration, precision-recall, capacity analysis), subgroup auditing, automated metrics serialization, cloud deployment (Render & Streamlit Community Cloud), and clinical/pharmaceutical data interpretation.

## Data & Repository Architecture
| Dataset / Source | Use | Source |
|---|---|---|
| Diabetes 130-US Hospitals (1999-2008), 101,766 encounters, 50 columns | Statistics, machine learning, Phase 2 medication modeling & Phase 3 tuned modeling | UCI / Kaggle (Strack et al., 2014) |
| MIMIC-IV Clinical Database Demo (100 patients, 275 admissions) | SQL exploration & order vs. administration validation | PhysioNet / Kaggle |
| Medicaid Pharma Market / Utilization & FDA FAERS / Synthea FHIR / CMS HRRP | Multi-phase commercial, pharmacovigilance, interoperability & penalty analytics | Public health & regulatory datasets / exported summaries |

Raw data is **not** included in this repository.

### Repository Structure
- `api/`: FastAPI backend (`main.py`, `schemas.py`) serving `/predict` and `/docs` with CORS configuration and optional `models/readmission_model.joblib` loading.
- `src/`: Modular Python scripts (`data_loader.py`, `medication_features.py`, `model_pipeline.py`, `advanced_model.py`, and service helpers) implementing the training pipeline and feature engineering.
- `notebooks/`: Exploratory data analysis, SQL queries, and advanced medication modeling (`03_advanced_medication_features.ipynb`).
- `app/`: Streamlit dashboard application (`Home.py`) with 11 interactive views including the live `/predict` integration tab.
- `app_data/`: Pre-computed aggregate metrics, KPIs, and serialized JSON/CSV exports (`kpis.json`, `mimic_kpis.json`, `model_metrics.json`, `advanced_model_metrics.json`, `medicaid_metrics.json`, `faers_metrics.json`, `synthea_metrics.json`, `hrrp_metrics.json`, and summary tables).
- `tests/`: Automated unit and API consistency tests (`test_api.py`, `test_consistency.py`, `medication_features_2.py`).

## Part 1: Readmission analysis and baseline model

### Cohort definition
| Item | Definition |
|---|---|
| Population | Inpatient encounters of diabetic patients (130 US hospitals, 1999-2008) |
| Unit | One encounter per patient (first encounter) |
| Prediction point | Moment of discharge (only information known at discharge is used) |
| Target | 1 if readmitted within 30 days (`readmitted = "<30"`), otherwise 0 |
| Exclusions | Patients who died or went to hospice; invalid gender; columns with one value |
| Final cohort | 69,970 patients (from 101,766 encounters), 9.0% readmitted within 30 days |

**Time-order assumption.** The dataset has no dates, so "first encounter" is the lowest `encounter_id`. Prior inpatient visits (`number_inpatient`) increased between consecutive `encounter_id`s of the same patient in 73.7% of 30,248 pairs, supporting the time-order assumption.

### Key findings
- **Prior inpatient stays** are the strongest signal: readmission rises from 8.1% (none) to 26.5% (3 or more).
- **Discharge destination:** transfers to rehabilitation or other care facilities carry 20-26% readmission rates versus 6.9% for discharge home.
- **Medications & Regimen Changes:** any dose change is associated with a 10.1% readmission rate vs 8.6% without. Sicker patients receive more drugs and more changes (observational association, not causal).

### Model selection & Evaluation (5-fold cross-validation)
All baseline models performed within noise of each other (ROC-AUC ~0.645), so the simplest interpretable model (**logistic regression**) was selected.
- **Sealed Hold-out Evaluation:** ROC-AUC of 0.640 (95% CI 0.626-0.659); PR-AUC of 0.166; Brier score: 0.0793.
- **Capacity Analysis:** Flagging the top 10% highest-risk patients captures **22.2%** of all 30-day readmissions with a precision of 19.9% (2.22x lift vs random).

#### Capacity Table Metrics:
| Flag Top % | Patients Flagged | Recall % | Lift |
|---|---|---|---|
| Top 1% | 699 | 13.8% | 2.76x |
| Top 2% | 1,399 | 20.5% | 2.05x |
| Top 4% | 2,798 | 31.2% | 1.56x |
| Top 10% | 6,997 | 37.4% | 1.87x |

---

## Part 2: Phases 2–3 — Advanced Medication, Regimen Complexity & Tuned Modeling
The expanded modeling workflow integrates pharmaceutical care indicators and hyperparameter-tuned gradient boosting:
- **Modular Pipeline (`src/`):** Encapsulated feature engineering and model training into reusable, testable scripts (`medication_features.py`, `model_pipeline.py`, `advanced_model.py`).
- **Regimen Volatility & Polypharmacy Indices:** Captures prescription changes, polypharmacy stratification, and high-risk glycemic transition patterns at discharge.
- **Automated Metrics Serialization:** Model performance and operational metadata are exported to `app_data/model_metrics.json` and `app_data/advanced_model_metrics.json` for dashboard integration.

---

## Part 3: MIMIC-IV SQL, Multi-Domain Extensions, API & Dashboard
- **SQL Validation:** Validated SQLite tables against source CSVs; uncovered that medication *orders* overstate actual administration (e.g., insulin orders vs. recorded eMAR administrations).
- **FastAPI Backend (`api/main.py`):** Exposes `/` and `/predict` endpoints with Pydantic request validation, CORS middleware, and automatic loading of `models/readmission_model.joblib` when present (with a fallback mode when the model artifact is not bundled).
- **Streamlit Dashboard (`app/Home.py`):** Interactive web application hosted live on Streamlit Community Cloud featuring 11 tabs:
  1. *Overview*
  2. *Risk factors*
  3. *Advanced Meds & Phase 3*
  4. *Model performance*
  5. *MIMIC-IV demo (SQL)*
  6. *Methodology and limits*
  7. *Pharma Market (Phase 4)*
  8. *FAERS Safety (Phase 5)*
  9. *EHR & FHIR (Synthea)*
  10. *CMS HRRP Penalties (Phase 7)*
  11. *Live Predictor (FastAPI)*

## How to Run

### 1. Local Setup
```bash
git clone [https://github.com/alifathallaali/Hospital-readmission-medication-analytics-.git](https://github.com/alifathallaali/Hospital-readmission-medication-analytics-.git)
cd Hospital-readmission-medication-analytics-
pip install -r requirements.txt
###2. Run FastAPI Locally
Bash
uvicorn api.main:app --reload
Interactive API documentation will be available at http://127.0.0.1:8000/docs.

###3. Run Streamlit Dashboard Locally
Bash
streamlit run app/Home.py
###4. Cloud Deployment (Render + Streamlit Community Cloud)
FastAPI on Render: Deployed as a Python 3 Web Service using pip install -r requirements.txt as the build command and uvicorn api.main:app --host 0.0.0.0 --port $PORT as the start command.

Streamlit Secrets: Configure API_URL = "https://hospital-readmission-medication-analytics.onrender.com/predict" in Streamlit Community Cloud Settings -> Secrets and reboot the app.

##Limitations
Historical data (1999-2008), administrative only, lacking detailed lab values or social determinants.

Modest discrimination (ROC-AUC ~0.64 on baseline cohort); observational associations only, not clinical decision support.

MIMIC demo represents a small exploratory sample (100 patients) and is not clinically representative.