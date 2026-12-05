# End-to-End Machine Learning Project: Predicting Unhealthy Air Quality Days in India

**Devixo Solutions AI/ML Internship Program, Task 03: End-to-End Machine Learning Project**

Author: **Laiba Khalid**

## Project Objective
Build a complete machine learning project, from data preparation to a saved model and a prediction app: feature engineering, feature selection, model comparison, cross validation, hyperparameter tuning, feature importance analysis, and a reusable ML pipeline.

**Problem:** binary classification. Predict whether a day is **unhealthy** (AQI category Poor, Very Poor or Severe, i.e. AQI above 200) from the city, the date and the pollutant readings. `AQI` and `AQI_Bucket` are used only to build the target, never as input features (no data leakage).

## Dataset Description
Daily air-quality readings for 26 Indian cities (1 Jan 2015 to 1 Jul 2020): 11 pollutants plus AQI and AQI category.

| | Rows |
|---|---|
| Original (`city_day.csv`) | 29,531 |
| After cleaning | 24,307 (24.3% unhealthy days) |

## Dataset Source
Kaggle: [Air Quality Data in India (2015 - 2020)](https://www.kaggle.com/datasets/rohanrao/air-quality-data-in-india) by Rohan Rao (data from the Central Pollution Control Board, India). Only `city_day.csv` is used (same dataset as Task 01 and Task 02).

## Technologies and Libraries Used
Python 3, Jupyter Notebook / Google Colab, Pandas, NumPy, Matplotlib, Seaborn, Scikit-learn, XGBoost (optional), Joblib / Pickle, Streamlit (bonus)

## Project Workflow
1. **Data preparation:** removed duplicates (none), dropped Xylene and rows without AQI or with AQI above 500, stratified 80/20 train/test split before any fitting.
2. **Feature engineering:** Month, Season, IsWeekend, PM_ratio, PM_total, Nitrogen_total, VOC_total (custom `FeatureEngineer` in `ml_utils.py`).
3. **Pipeline:** median imputation + StandardScaler for numbers, one-hot encoding for City and Season, feature selection with `SelectFromModel` (47 to 24 features). All of it is inside one scikit-learn `Pipeline`, so nothing leaks from the test set.
4. **Models:** Decision Tree, Random Forest, Gradient Boosting, SVM (SVC), XGBoost.
5. **Optimization:** 5-fold stratified cross validation, RandomizedSearchCV for the two best models, feature importance (built-in and permutation).
6. **Save the best model** with Joblib and Pickle (both reloaded and verified).
7. **Streamlit app** for predictions.

## Model Selection and Results
Cross validation on the training set (5-fold):

| Model | CV F1 |
|---|---|
| Random Forest | 0.9045 |
| Gradient Boosting | 0.9020 |
| XGBoost | 0.9018 |
| SVM (SVC) | 0.9000 |
| Decision Tree | 0.8872 |

After tuning, **Random Forest** (300 trees, max depth 20, min samples split 10) had the best CV F1 (0.9085) and was chosen. The choice was made with cross validation, not with the test set.

**Final test results (4,862 rows):** Accuracy 0.956, Precision 0.927, Recall 0.891, F1 0.909, ROC-AUC 0.987. Tuning improved the test F1 only from 0.9085 to 0.9086, so the default settings were already close to optimal.

**Feature importance:** PM2.5, PM10 and CO are by far the most important inputs.

## Limitations
- AQI is calculated from pollutant levels, so high accuracy is expected. The model recognises unhealthy readings; it does not forecast the future.
- The split is random, not by time, so scores may be slightly optimistic.
- Many PM10, NH3, Benzene and Toluene values were missing and were imputed with medians.
- About 11% of unhealthy days are missed (recall 0.891).

## Future Improvements
Time-based validation, weather features, tuning the decision threshold for higher recall, SHAP explanations, a time-series model for forecasting, and online deployment of the app.

## Project Structure
```
Task_03_AI_ML/
  dataset/    city_day.csv
  notebook/   Task_03_End_to_End_ML.ipynb
  models/     best_model.joblib, best_model.pkl, model_info.json
  app/        app.py (Streamlit prediction app)
  images/     eda_overview.png, correlation_heatmap.png, cv_f1_boxplot.png,
              final_model_evaluation.png, feature_importance.png
  report/     Task_03_Report.pdf
  ml_utils.py custom FeatureEngineer + constants (needed to load the saved model)
  requirements.txt
  README.md
```

## How to Run the Project
```bash
pip install -r requirements.txt

# 1. Notebook (re-trains everything, takes a few minutes)
jupyter notebook notebook/Task_03_End_to_End_ML.ipynb

# 2. Streamlit prediction app (run from the project folder)
streamlit run app/app.py
```
The notebook also runs in Google Colab: upload `city_day.csv` **and `ml_utils.py`** next to the notebook and run all cells.

**Using the saved model in your own code** (keep `ml_utils.py` importable):
```python
import joblib, pandas as pd
model = joblib.load('models/best_model.joblib')
row = pd.DataFrame([{'City': 'Delhi', 'Date': '2019-12-15', 'PM2.5': 250, 'PM10': 400, 'NO': 40, 'NO2': 60,
                     'NOx': 80, 'NH3': 30, 'CO': 2.5, 'SO2': 15, 'O3': 30, 'Benzene': 5, 'Toluene': 10}])
print(model.predict(row), model.predict_proba(row))
```

## Student / Author
Laiba Khalid
