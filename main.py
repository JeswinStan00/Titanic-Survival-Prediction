import streamlit as st
import pandas as pd
import pickle

# -------------------------------
# App Title & Config
# -------------------------------
st.set_page_config(page_title="Titanic Survival Prediction", page_icon="🚢", layout="centered")
st.title("🚢 Titanic Survival Prediction - Random Forest Classifier")

# -------------------------------
# Load Trained Model
# -------------------------------
MODEL_PATH = "C:/Users/HP/Desktop/Titanic-Survival-Prediction/RandomForestClassifier.pkl"
DATA_PATH = "C:/Users/HP/Desktop/Titanic-Survival-Prediction/Titanic-Dataset.csv"

try:
    # Load dataset (for column info & preprocessing)
    df = pd.read_csv(DATA_PATH)

    # Preprocessing
    drop_cols = ['Name', 'Ticket', 'Cabin']
    df = df.drop([col for col in drop_cols if col in df.columns], axis=1)
    df['Age'].fillna(df['Age'].median(), inplace=True)
    if 'Embarked' in df.columns:
        df['Embarked'].fillna(df['Embarked'].mode()[0], inplace=True)

    df = pd.get_dummies(df, columns=['Sex', 'Embarked'], drop_first=True)

    if 'Survived' in df.columns:
        X = df.drop('Survived', axis=1)
        feature_columns = X.columns.tolist()
    else:
        st.error("❌ 'Survived' column not found in dataset.")

except FileNotFoundError:
    st.error(f"❌ CSV file not found at path: {DATA_PATH}")

# Load trained model
try:
    with open(MODEL_PATH, "rb") as file:
        model = pickle.load(file)
    st.success("✅ Trained model loaded successfully!")
except FileNotFoundError:
    st.error(f"❌ Trained model not found at path: {MODEL_PATH}")

# -------------------------------
# Prediction Section
# -------------------------------
if 'model' in locals() and 'feature_columns' in locals():
    st.subheader("🔮 Predict Survival for a Passenger")

    pclass = st.selectbox("Passenger Class (Pclass)", [1, 2, 3])
    sex = st.selectbox("Sex", ["male", "female"])
    age = st.number_input("Age", min_value=0, max_value=100, value=30)
    sibsp = st.number_input("Siblings/Spouses Aboard (SibSp)", min_value=0, max_value=10, value=0)
    parch = st.number_input("Parents/Children Aboard (Parch)", min_value=0, max_value=10, value=0)
    fare = st.number_input("Fare", min_value=0.0, value=32.0)
    embarked = st.selectbox("Port of Embarkation", ["C", "Q", "S"])

    if st.button("Predict"):
        # Build input row
        input_data = {
            "Pclass": pclass,
            "Age": age,
            "SibSp": sibsp,
            "Parch": parch,
            "Fare": fare,
            "Sex_male": 1 if sex == "male" else 0,
            "Embarked_Q": 1 if embarked == "Q" else 0,
            "Embarked_S": 1 if embarked == "S" else 0
        }

        # Fill missing features
        for col in feature_columns:
            if col not in input_data:
                input_data[col] = 0

        input_df = pd.DataFrame([input_data])[feature_columns]
        prediction = model.predict(input_df)[0]
        result = "✅ Survived" if prediction == 1 else "❌ Did Not Survive"
        st.success(result)
