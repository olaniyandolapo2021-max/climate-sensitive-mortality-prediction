# 🌍 Spatiotemporal Analysis & Machine Learning Prediction of Climate-Sensitive Mortality

An end-to-end **Data Science, Epidemiological Analysis, and Machine Learning** project analyzing **3,146 geocoded mortality records (2007–2022)** alongside daily weather logs (`avg_temperature`, `max_temperature`, `min_temperature`, `precipitation`) to uncover *who* is most vulnerable to weather-related deaths, *when* risk peaks, and *how* predictive models can power early-warning health interventions.

---

## 📌 Project Overview & Business Problem
Climate variability intensifies vector-borne diseases (such as malaria), waterborne infections, and acute thermal stress across rural and peri-urban communities. However, local health clinics often respond reactively—waiting until patient admissions surge before requesting extra antimalarials, rehydration salts, or clean-water supplies.

Using **15 years of mortality and daily meteorological data (October 2007 – December 2022)**, this project builds a complete analytical and predictive pipeline:
1. **Statistical Hypothesis Testing:** Validated demographic and environmental risk factors using non-parametric Mann-Whitney U and Chi-Square tests (`p < 0.05`).
2. **Domain Weather Feature Engineering:** Engineered diurnal temperature swing (`temp_range`), WHO life-stage cohorts (`age_group`), and location-grouped **3-day, 7-day, and 14-day rolling rainfall and temperature lags**.
3. **Leakage-Free Chronological Validation:** Split records strictly by date—training on **2,516 historical records (2007–2019)** and testing on **630 unseen future records (2019–2022)** using `TimeSeriesSplit` cross-validation.
4. **Model Comparison, Tuning & Explainability:** Benchmarked Logistic Regression, Random Forest, and Gradient Boosting, then analyzed Confusion Matrices and feature importance rankings to translate predictions into public health action.

---

## 🔍 Key Discoveries & Plain-English Insights
* **Two-Thirds of All Deaths Are Climate-Sensitive:** Out of **3,146 total deaths**, **2,047 (65.07%)** were linked to climate-sensitive illnesses, affecting both **Rural (`65.67%`)** and **Peri-urban (`64.05%`)** zones. Rural communities carry **63.26%** of the total climate-sensitive death volume (`1,295` vs. `752`).
* **Children Under Age 5 Bear the Overwhelming Burden:** `age` is the single strongest predictor (`p = 1.56 × 10⁻¹⁰⁸`, median age **1.0 year** for climate-sensitive deaths vs. **46.0 years** for other causes). Children aged **0–4 years** suffer an **83.6% climate-sensitive fatality share** and account for **70.8% (`1,449` of `2,047`)** of all climate-sensitive deaths across every zone.
* **Danger Peaks 14 Days After Heavy Rain—Not on the Same Day:** Same-day rainfall and temperature showed almost zero predictive signal on the exact day of death. However, **14-day cumulative rainfall (`rain_roll_14d`)** and **14-day rolling maximum temperature (`max_temp_roll_14d`)** ranked as the **#2 and #3 strongest predictors**—confirming that post-rainfall mosquito breeding and water contamination trigger fatal illnesses roughly two weeks later.
* **Year-Round Risk With Post-Rain Surges:** Climate-sensitive mortality stays above **60% in every calendar month**, peaking in **November** (immediately following the October rains) and **January**.

---

## 📊 Model Performance (630 Unseen Future Holdout Records: 2019–2022)

| Model | ROC-AUC | PR-AUC | F1-Score | Recall | Precision | Accuracy |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **Tuned Logistic Regression (Final)** | **0.6028** | **0.6049** | **72.04%** | **95.32%** | 57.90% | 59.84% |
| Tuned Gradient Boosting | 0.5916 | 0.5945 | 72.10% | 94.44% | 58.30% | 60.32% |
| Random Forest | 0.5883 | 0.5916 | 71.67% | 92.11% | 58.66% | 60.48% |

* **Why Tuned Logistic Regression Won:** Complex tree models overfit to daily weather noise in 2007–2019, whereas Tuned Logistic Regression captured the clean relationship between **age** and **14-day weather lags**, successfully catching **326 out of 342** climate-sensitive deaths (`95.32%` Recall) on unseen future years while missing only 16 cases.

---

## 💡 Actionable Public Health Recommendations
1. **Prioritize Under-5 Child Protection:** Concentrate bed nets, rapid malaria diagnostics, clean drinking water, and pediatric clinic readiness on children aged **0–4** in both Rural and Peri-urban communities.
2. **Adopt a "14-Day Post-Rainfall Clinic Alert":** Track 14-day cumulative rainfall totals (especially during **April** and **October**) to pre-position antimalarials, water purification tablets, and oral rehydration salts **two weeks ahead** of seasonal surges in **November** and **January**.
3. **Target High-Volume Rural Hotspots:** Deploy mobile health outreach to high-burden rural clusters identified in the dataset, where overall death volume (`63.3%`) and elderly vulnerability (`33.4%` for ages `60+`) are highest.

---

## 🗂️ Repository Contents
* `climate-sensitive-mortality-prediction.ipynb` — Complete documented Python notebook (EDA, statistical tests, rolling weather lag engineering, chronological modeling, tuning & explainability).
* `climate-sensitive-mortality-prediction.html` — Exported interactive HTML report viewable directly in any browser.

---

## 🚀 How to Run Locally
```bash
git clone https://github.com
cd climate-sensitive-mortality-prediction
pip install pandas numpy scipy scikit-learn matplotlib seaborn jupyter
jupyter notebook
```
