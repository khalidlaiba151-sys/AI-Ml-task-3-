"""Reusable helpers for Task 03 (Air Quality: unhealthy-day prediction).

The saved model is a scikit-learn Pipeline that contains the custom
FeatureEngineer below, so this file must be importable when the model is loaded
(keep it in the project root; the notebook and the Streamlit app add it to sys.path).
"""
import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin

POLLUTANTS = ['PM2.5', 'PM10', 'NO', 'NO2', 'NOx', 'NH3', 'CO', 'SO2', 'O3', 'Benzene', 'Toluene']
RAW_FEATURES = ['City', 'Date'] + POLLUTANTS
UNHEALTHY_BUCKETS = ['Poor', 'Very Poor', 'Severe']   # AQI above 200

NUMERIC_FEATURES = POLLUTANTS + ['Month', 'IsWeekend', 'PM_ratio', 'PM_total',
                                 'Nitrogen_total', 'VOC_total']
CATEGORICAL_FEATURES = ['City', 'Season']


def season_of(month):
    """Indian seasons: Winter (Dec-Feb), Summer (Mar-May), Monsoon (Jun-Sep), Post-monsoon (Oct-Nov)."""
    if month in (12, 1, 2):
        return 'Winter'
    if month in (3, 4, 5):
        return 'Summer'
    if month in (6, 7, 8, 9):
        return 'Monsoon'
    return 'Post-monsoon'


class FeatureEngineer(BaseEstimator, TransformerMixin):
    """Turns raw columns (City, Date, 11 pollutants) into model features.

    Adds: Month, Season, IsWeekend, PM_ratio (PM2.5/PM10), PM_total (PM2.5+PM10),
    Nitrogen_total (NO+NO2+NOx) and VOC_total (Benzene+Toluene).
    Stateless, so it cannot leak information from the test set.
    """

    def fit(self, X, y=None):
        return self

    def get_feature_names_out(self, input_features=None):
        return np.array(CATEGORICAL_FEATURES + NUMERIC_FEATURES, dtype=object)

    def transform(self, X):
        X = X.copy()
        date = pd.to_datetime(X['Date'])
        X['Month'] = date.dt.month
        X['Season'] = X['Month'].map(season_of)
        X['IsWeekend'] = (date.dt.dayofweek >= 5).astype(int)
        X['PM_ratio'] = (X['PM2.5'] / X['PM10']).replace([np.inf, -np.inf], np.nan)
        X['PM_total'] = X[['PM2.5', 'PM10']].sum(axis=1, min_count=1)
        X['Nitrogen_total'] = X[['NO', 'NO2', 'NOx']].sum(axis=1, min_count=1)
        X['VOC_total'] = X[['Benzene', 'Toluene']].sum(axis=1, min_count=1)
        return X[CATEGORICAL_FEATURES + NUMERIC_FEATURES]
