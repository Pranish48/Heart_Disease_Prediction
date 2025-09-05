import streamlit as st
import joblib
import pandas as pd

# Load trained model
model = joblib.load("best_model.pkl")

st.title("Bank Marketing Prediction App")
st.write("This app predicts the outcome for a client.")

# For Numerical Sliders
numerical_features = {
    'age': (0, 100, 30),
    'balance': (0, 102127, 5000),
    'day': (1, 31, 15),
    'duration': (0, 5000, 2500),
    'campaign': (0, 100, 1),
    'pdays': (-1, 1000, -1),   
    'previous': (0, 300, 0)
}

inputs = {}

st.header("Numerical Inputs")
for feature, (min_val, max_val, default) in numerical_features.items():
    inputs[feature] = st.slider(feature, min_value=min_val, max_value=max_val, value=default)

#For Categorical Ones

st.header("Categorical Inputs")

# Simple yes/no features
yes_no_features = ['default', 'housing', 'loan']
for feature in yes_no_features:
    val = st.selectbox(feature.capitalize(), ["yes", "no"])
    inputs[feature] = 1 if val == "yes" else 0

# Multi-category features
multi_features = {
    'job': ['blue-collar','management','technician','admin.','services','retired','self-employed','entrepreneur','unemployed',
            'housemaid','student','unknown' ],
    'marital': ['married','single','divorced'],
    'education': ['secondary','tertiary','primary','unknown'],
    'contact': ['cellular','telephone','unknown'],
    'month': ['jan','feb','mar','apr','may','jun','jul','aug','sep','oct','nov','dec'],
    'poutcome': ['failure','other','success','unknown']
}

for feature, options in multi_features.items():
    inputs[feature] = st.selectbox(feature.capitalize(), options)

#Now creating Model_dataFrame
model_columns =['age', 'balance', 'day', 'duration', 'campaign', 'pdays', 'previous','default', 'housing', 'loan', 'job_admin.', 'job_blue-collar','job_entrepreneur', 'job_housemaid', 'job_management', 'job_retired','job_self-employed', 'job_services', 'job_student', 'job_technician','job_unemployed', 'job_unknown', 'marital_divorced', 'marital_married','marital_single', 'education_primary', 'education_secondary','education_tertiary', 'education_unknown', 'contact_cellular','contact_telephone', 'contact_unknown', 'month_apr', 'month_aug','month_dec', 'month_feb', 'month_jan', 'month_jul', 'month_jun','month_mar', 'month_may', 'month_nov', 'month_oct', 'month_sep','poutcome_failure', 'poutcome_other', 'poutcome_success','poutcome_unknown']

# Create empty dataframe
input_df = pd.DataFrame(columns=model_columns)
input_df = input_df.fillna(0)  # initialize all zeros

# Fill numerical features
numerical_features = ['age', 'balance', 'day', 'duration', 'campaign', 'pdays', 'previous']
for f in numerical_features:
    input_df.at[0, f] = inputs[f]

# Fill yes/no features
for cat in ['default', 'housing', 'loan']:
    input_df.at[0, cat] = inputs[cat]

# Fill Multi Feature
for feature, categories in multi_features.items():
    selected = inputs[feature]
    for cat in categories:
        col_name = f"{feature}_{cat}"
        input_df.at[0, col_name] = 1 if selected == cat else 0


st.header("Prediction")

if st.button("Predict"):
    # Make prediction
    prediction = model.predict(input_df)[0]
    prediction_proba = model.predict_proba(input_df)[0][1]  

    # Display result
    if prediction == 1:
        st.success(f"The client is likely to subscribe. Probability: {prediction_proba:.2f}")
    else:
        st.warning(f"The client is unlikely to subscribe. Probability: {prediction_proba:.2f}")
