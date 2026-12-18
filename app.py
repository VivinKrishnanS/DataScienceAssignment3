
import streamlit as st
import pandas as pd

from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, confusion_matrix

# Page configuration
st.set_page_config(
    page_title="Salary Increment Prediction",
    page_icon="💰",
    layout="centered"
)

st.title("💰 Student Salary Increment Prediction")
st.write("Predict employee promotion using Logistic Regression.")

# Upload dataset
uploaded_file = st.file_uploader(
    "Upload Employee Dataset (CSV)",
    type=["csv"]
)

if uploaded_file is not None:

    df = pd.read_csv(uploaded_file)

    st.subheader("Dataset Preview")
    st.dataframe(df.head())

    st.write("Dataset Shape:", df.shape)

    # Check required columns
    required_columns = [
        "Experience_Years",
        "Performance_Score",
        "Promoted"
    ]

    if not all(col in df.columns for col in required_columns):
        st.error(
            "Dataset must contain: Experience_Years, "
            "Performance_Score and Promoted."
        )
        st.stop()

    # Prepare features and target
    X = df[["Experience_Years", "Performance_Score"]]
    y = df["Promoted"]

    # Handle missing values
    data = pd.concat([X, y], axis=1).dropna()

    X = data[["Experience_Years", "Performance_Score"]]
    y = data["Promoted"]

    if y.nunique() != 2:
        st.error("The target column must contain two classes.")
        st.stop()

    # Split dataset
    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=0.20,
        random_state=42,
        stratify=y
    )

    # Train Logistic Regression
    model = LogisticRegression()
    model.fit(X_train, y_train)

    st.success("Model trained successfully!")

    # Predictions
    y_pred = model.predict(X_test)

    st.subheader("Model Evaluation")

    accuracy = accuracy_score(y_test, y_pred)

    st.metric("Model Accuracy", f"{accuracy * 100:.2f}%")

    results = pd.DataFrame({
        "Actual": y_test.values,
        "Predicted": y_pred
    })

    st.subheader("Actual vs Predicted")
    st.dataframe(results)

    # Confusion matrix
    st.subheader("Confusion Matrix")

    cm = confusion_matrix(y_test, y_pred)

    st.write(pd.DataFrame(
        cm,
        index=["Actual No Increment", "Actual Increment"],
        columns=["Predicted No Increment", "Predicted Increment"]
    ))

    # New employee prediction
    st.divider()

    st.subheader("Predict for a New Employee")

    experience = st.number_input(
        "Experience (Years)",
        min_value=0.0,
        max_value=50.0,
        value=5.0
    )

    performance = st.number_input(
        "Performance Score",
        min_value=0.0,
        max_value=100.0,
        value=70.0
    )

    if st.button("Predict Increment", type="primary"):

        new_employee = pd.DataFrame({
            "Experience_Years": [experience],
            "Performance_Score": [performance]
        })

        prediction = model.predict(new_employee)[0]

        st.subheader("Prediction Result")

        # Assumes 1 = Increment and 0 = No Increment
        if str(prediction).lower() in ["1", "1.0", "yes", "true", "increment"]:
            st.success("Increment")
        else:
            st.warning("No Increment")

else:
    st.info("Upload your employee CSV dataset to begin.")
