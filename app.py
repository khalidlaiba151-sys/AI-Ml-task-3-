"""Streamlit app: predict whether a day is unhealthy (AQI above 200) from pollutant readings.

Run from the project folder:  streamlit run app/app.py
"""
import json
import os
import sys
from datetime import date

import joblib
import pandas as pd
import streamlit as st

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), '..'))
sys.path.insert(0, ROOT)                      # the saved pipeline needs ml_utils.FeatureEngineer
from ml_utils import POLLUTANTS, RAW_FEATURES  # noqa: E402

st.set_page_config(page_title='Unhealthy Air Day Predictor', page_icon='🌫️', layout='centered')


@st.cache_resource
def load_model():
    model = joblib.load(os.path.join(ROOT, 'models', 'best_model.joblib'))
    with open(os.path.join(ROOT, 'models', 'model_info.json')) as f:
        info = json.load(f)
    return model, info


model, info = load_model()
stats = info['pollutant_stats']

st.title('🌫️ Unhealthy Air Day Predictor')
st.write('Enter the city, date and pollutant readings. The model predicts whether the day is **unhealthy** '
         '(AQI category *Poor*, *Very Poor* or *Severe*, i.e. AQI above 200).')

c1, c2 = st.columns(2)
city = c1.selectbox('City', info['cities'], index=info['cities'].index('Delhi') if 'Delhi' in info['cities'] else 0)
day = c2.date_input('Date', value=date(2019, 12, 15))

st.subheader('Pollutant readings (µg/m³, CO in mg/m³)')
st.caption('Defaults are the typical (median) values of the training data.')
values = {}
cols = st.columns(3)
for i, p in enumerate(POLLUTANTS):
    s = stats[p]
    values[p] = cols[i % 3].number_input(p, min_value=0.0, value=round(s['median'], 2),
                                         step=max(round(s['max'] / 200, 2), 0.01), help=f"Typical range in data: {s['min']:.1f} to {s['max']:.1f}")

if st.button('Predict', type='primary'):
    row = pd.DataFrame([{'City': city, 'Date': pd.Timestamp(day), **values}])[RAW_FEATURES]
    pred = int(model.predict(row)[0])
    prob = float(model.predict_proba(row)[0, 1]) if hasattr(model, 'predict_proba') else None
    if pred == 1:
        st.error('⚠️ **Unhealthy day** predicted (Poor, Very Poor or Severe air quality).')
    else:
        st.success('✅ **Not unhealthy** predicted (Good, Satisfactory or Moderate air quality).')
    if prob is not None:
        st.metric('Probability of an unhealthy day', f'{prob * 100:.1f}%')
        st.progress(min(max(prob, 0.0), 1.0))

with st.expander('About this model'):
    m = info['test_metrics']
    st.write(f"**Model:** {info['model_name']} (inside a full scikit-learn pipeline)  \n"
             f"**Test accuracy:** {m['Accuracy']:.3f} · **F1:** {m['F1']:.3f} · **ROC-AUC:** {m['ROC-AUC']:.3f}")
    st.write('Data: Air Quality Data in India (2015-2020), Kaggle. AQI is calculated from pollutant levels, '
             'so this tool recognises unhealthy readings; it does not forecast future air quality.')
