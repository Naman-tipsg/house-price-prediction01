import os
import joblib
import numpy as np
import pandas as pd
import streamlit as st
import matplotlib.pyplot as plt
from sklearn.datasets import fetch_california_housing
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestRegressor

# ===============================
# 1. Train model if not exists
# ===============================
MODEL_FILE = "house_price_model.pkl"

if not os.path.exists(MODEL_FILE):
    st.write("⏳ Training model for the first time... please wait!")

    # Load dataset
    data = fetch_california_housing()
    df = pd.DataFrame(data.data, columns=data.feature_names)
    df["Price"] = data.target

    # Features & target
    X = df.drop("Price", axis=1)
    y = df["Price"]

    # Train-test split
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42
    )

    # Train RandomForest model
    model = RandomForestRegressor(n_estimators=200, random_state=42)
    model.fit(X_train, y_train)

    # Save trained model
    joblib.dump(model, MODEL_FILE)
    st.success("✅ Model trained & saved!")

# Load model
model = joblib.load(MODEL_FILE)

# ===============================
# 2. Streamlit UI
# ===============================
st.title("🏡 California House Price Prediction App")
st.write("Enter details below to predict house price (in $100k units).")

# Feature names
feature_names = [
    "MedInc", "HouseAge", "AveRooms", "AveBedrms",
    "Population", "AveOccup", "Latitude", "Longitude"
]

# User input fields
MedInc = st.number_input("Median Income (10k USD units)", min_value=0.0, max_value=20.0, value=5.0, step=0.1)
HouseAge = st.number_input("House Age (years)", min_value=1, max_value=100, value=20)
AveRooms = st.number_input("Average Rooms per Household", min_value=1.0, max_value=15.0, value=6.0, step=0.1)
AveBedrms = st.number_input("Average Bedrooms per Household", min_value=0.5, max_value=5.0, value=1.0, step=0.1)
Population = st.number_input("Population of the area", min_value=100, max_value=50000, value=1000, step=100)
AveOccup = st.number_input("Average Occupancy (people per household)", min_value=1.0, max_value=10.0, value=3.0, step=0.1)
Latitude = st.number_input("Latitude", min_value=32.0, max_value=42.0, value=34.19, step=0.01)
Longitude = st.number_input("Longitude", min_value=-125.0, max_value=-114.0, value=-118.43, step=0.01)

# Predict button
if st.button("🔮 Predict Price"):
    user_input = np.array([[MedInc, HouseAge, AveRooms, AveBedrms,
                            Population, AveOccup, Latitude, Longitude]])
    predicted_price = model.predict(user_input)
    st.success(f"🏠 Predicted House Price: {round(predicted_price[0], 2)} ($100k units)")

# ===============================
# 3. Feature Importance Chart askppon asmfoin 
# ===============================
st.subheader("📊 Feature Importance")

importances = model.feature_importances_
importance_df = pd.DataFrame({ 
    "Feature": feature_names,
    "Importance": importances
}).sort_values(by="Importance", ascending=True)

# Plot bar chart
fig, ax = plt.subplots()
ax.barh(importance_df["Feature"], importance_df["Importance"], color="skyblue")
ax.set_xlabel("Importance") 
ax.set_title("Feature Importance in House Price Prediction")    
st.pyplot(fig)

 
