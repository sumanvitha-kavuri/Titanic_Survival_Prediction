import streamlit as st
import pandas as pd
import joblib

st.title("Titanic Survival Prediction App")

# Load trained model and training columns
model = joblib.load("titanic_model.pkl")
train_columns = joblib.load("train_columns.pkl")  # ensures proper input columns

# Sidebar for user input
st.sidebar.header("Enter Passenger Details")

Pclass = st.sidebar.selectbox("Passenger Class (1=1st,2=2nd,3=3rd)", [1,2,3])
Sex = st.sidebar.selectbox("Sex", ["male", "female"])
Age = st.sidebar.slider("Age", 0, 80, 30)
SibSp = st.sidebar.slider("Number of Siblings/Spouses aboard", 0, 10, 0)
Parch = st.sidebar.slider("Number of Parents/Children aboard", 0, 10, 0)
Fare = st.sidebar.slider("Ticket Fare", 0.0, 500.0, 50.0)
Embarked = st.sidebar.selectbox("Port of Embarkation", ["C","Q","S"])

# Function to preprocess input
def preprocess_input(Pclass, Sex, Age, SibSp, Parch, Fare, Embarked):
    df = pd.DataFrame({
        'Pclass':[Pclass],
        'Sex':[0 if Sex=="male" else 1],
        'Age':[Age],
        'SibSp':[SibSp],
        'Parch':[Parch],
        'Fare':[Fare],
        'Embarked':[0 if Embarked=="C" else 1 if Embarked=="Q" else 2]
    })
    # Align columns with training data
    df = df.reindex(columns=train_columns, fill_value=0)
    return df

# Predict button
if st.sidebar.button("Predict"):
    input_df = preprocess_input(Pclass, Sex, Age, SibSp, Parch, Fare, Embarked)
    prediction = model.predict(input_df)
    probability = model.predict_proba(input_df)[0][1]  # probability of survival
    
    if prediction[0]==1:
        st.success(f"Passenger is predicted to SURVIVE ✅ (Probability: {probability:.2f})")
    else:
        st.error(f"Passenger is predicted to NOT SURVIVE ⚠️ (Probability: {1-probability:.2f})")

# Optional instructions
st.write("""
### Instructions
1. Use the sidebar to enter passenger details.
2. Click 'Predict' to see if the passenger is likely to survive.
3. Probability indicates the confidence of the prediction.
""")
