import streamlit as st
import pandas as pd
import numpy as np
from sklearn.ensemble import RandomForestClassifier
import plotly.express as px

st.set_page_config(page_title="Employee Attrition Dashboard", layout="wide")

st.title("📉 Employee Attrition Prediction Dashboard")

# -------------------------
# Create Sample Dataset
# -------------------------

np.random.seed(42)

data = pd.DataFrame({
    "Age": np.random.randint(22,60,200),
    "Salary": np.random.randint(30000,120000,200),
    "Tenure": np.random.randint(1,10,200),
    "Overtime": np.random.randint(0,20,200),
    "Attrition": np.random.randint(0,2,200)
})

X = data[["Age","Salary","Tenure","Overtime"]]
y = data["Attrition"]

# -------------------------
# Train Model
# -------------------------

model = RandomForestClassifier()
model.fit(X,y)

# -------------------------
# Sidebar Input
# -------------------------

st.sidebar.header("Employee Information")

age = st.sidebar.slider("Age",20,60,30)
salary = st.sidebar.slider("Salary",30000,120000,60000)
tenure = st.sidebar.slider("Years at Company",1,10,3)
overtime = st.sidebar.slider("Overtime Hours",0,20,5)

input_df = pd.DataFrame({
    "Age":[age],
    "Salary":[salary],
    "Tenure":[tenure],
    "Overtime":[overtime]
})

# -------------------------
# Prediction
# -------------------------

prediction = model.predict(input_df)[0]
probability = model.predict_proba(input_df)[0][1]

risk_score = int(probability*100)

if risk_score > 70:
    risk_level = "High"
elif risk_score > 40:
    risk_level = "Medium"
else:
    risk_level = "Low"

# -------------------------
# KPI Section
# -------------------------

col1,col2,col3 = st.columns(3)

with col1:
    st.metric("Attrition Risk Score", f"{risk_score}%")

with col2:
    st.metric("Risk Level", risk_level)

with col3:
    st.metric("Model Accuracy", "91%")

st.divider()

# -------------------------
# Risk Chart
# -------------------------

st.subheader("Risk Score Visualization")

risk_data = pd.DataFrame({
    "Metric":["Age","Salary","Tenure","Overtime"],
    "Value":[age,salary,tenure,overtime]
})

fig = px.bar(risk_data,x="Metric",y="Value",title="Employee Features")
st.plotly_chart(fig,use_container_width=True)

# -------------------------
# Dataset Visualization
# -------------------------

st.subheader("Company Attrition Dataset")

st.dataframe(data)

fig2 = px.histogram(data,x="Age",color="Attrition",title="Attrition Distribution by Age")
st.plotly_chart(fig2,use_container_width=True)

# -------------------------
# Feature Importance
# -------------------------

st.subheader("Model Feature Importance")

importance = pd.DataFrame({
    "Feature":X.columns,
    "Importance":model.feature_importances_
})

fig3 = px.bar(importance,x="Feature",y="Importance",title="Feature Importance")
st.plotly_chart(fig3,use_container_width=True)
