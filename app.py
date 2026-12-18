
import streamlit as st
import pandas as pd
import numpy as np
import plotly.express as px
import plotly.graph_objects as go

from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    precision_score,
    recall_score,
    f1_score
)

# ==========================================
# PAGE CONFIGURATION
# ==========================================

st.set_page_config(
    page_title="Salary Prediction Pro",
    page_icon="💰",
    layout="wide",
    initial_sidebar_state="expanded"
)

# ==========================================
# CUSTOM CSS
# ==========================================

st.markdown("""
<style>

@import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700;800&display=swap');

html, body, [class*="css"] {
    font-family: 'Inter', sans-serif;
}

.stApp {
    background: linear-gradient(135deg, #0b1020, #111a32);
    color: white;
}

[data-testid="stSidebar"] {
    background: linear-gradient(180deg, #111a32, #171d3b);
    border-right: 1px solid rgba(255,255,255,0.08);
}

[data-testid="stSidebar"] * {
    color: white !important;
}

.main-title {
    font-size: 36px;
    font-weight: 800;
    color: white;
    letter-spacing: -1px;
}

.subtitle {
    color: #9ba9c9;
    font-size: 14px;
    margin-bottom: 25px;
}

.section-title {
    font-size: 22px;
    font-weight: 700;
    color: white;
    margin-top: 25px;
    margin-bottom: 15px;
}

.metric-card {
    background: linear-gradient(145deg, #1c2948, #17213b);
    border: 1px solid rgba(255,255,255,0.09);
    border-radius: 18px;
    padding: 22px;
    box-shadow: 0 8px 25px rgba(0,0,0,0.2);
    transition: all 0.3s ease;
}

.metric-card:hover {
    transform: translateY(-6px);
    border-color: #8b7cff;
    box-shadow: 0 12px 30px rgba(124,92,255,0.2);
}

.metric-icon {
    font-size: 25px;
}

.metric-label {
    color: #9ba9c9;
    font-size: 12px;
    font-weight: 600;
    margin-top: 10px;
}

.metric-value {
    color: white;
    font-size: 27px;
    font-weight: 800;
    margin-top: 8px;
}

.info-box {
    background: rgba(124,92,255,0.10);
    border: 1px solid rgba(124,92,255,0.25);
    padding: 18px;
    border-radius: 14px;
    color: #d5d9ff;
}

.stButton button {
    background: linear-gradient(90deg, #7657ff, #a16bff);
    color: white;
    border: none;
    border-radius: 10px;
    font-weight: 700;
    transition: 0.3s;
}

.stButton button:hover {
    transform: scale(1.02);
    box-shadow: 0 5px 20px rgba(124,92,255,0.4);
}

div[data-testid="stDataFrame"] {
    border: 1px solid rgba(255,255,255,0.1);
    border-radius: 12px;
}

#MainMenu, footer {
    visibility: hidden;
}

header[data-testid="stHeader"] {
    background: transparent;
}

</style>
""", unsafe_allow_html=True)


# ==========================================
# SIDEBAR
# ==========================================

st.sidebar.markdown("## 💰 SALARY AI PRO")
st.sidebar.caption("EMPLOYEE PROMOTION PREDICTION")

st.sidebar.markdown("---")

page = st.sidebar.radio(
    "NAVIGATION",
    [
        "🏠 Dashboard",
        "🤖 Employee Prediction",
        "📊 Model Analytics",
        "📋 Dataset Explorer",
        "ℹ️ About Project"
    ]
)

st.sidebar.markdown("---")

st.sidebar.markdown("### ⚙️ MODEL INFORMATION")

st.sidebar.info("""
**Algorithm:** Logistic Regression

**Features:**
- Experience Years
- Performance Score

**Target:** Promoted

**Model Type:** Binary Classification
""")


# ==========================================
# CHART THEME
# ==========================================

def style_chart(fig, height=400):

    fig.update_layout(
        template="plotly_dark",
        height=height,
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)",
        font=dict(
            family="Inter",
            color="#dce3f5"
        ),
        margin=dict(l=20, r=20, t=55, b=20),
        hoverlabel=dict(
            bgcolor="#202c49",
            font_size=13
        )
    )

    return fig


# ==========================================
# DATA UPLOAD
# ==========================================

st.sidebar.markdown("### 📂 DATASET")

uploaded_file = st.sidebar.file_uploader(
    "Upload Employee CSV",
    type=["csv"]
)

if uploaded_file is None:

    st.markdown(
        '<div class="main-title">Salary Increment Prediction</div>',
        unsafe_allow_html=True
    )

    st.markdown(
        '<div class="subtitle">AI-powered employee promotion prediction platform.</div>',
        unsafe_allow_html=True
    )

    st.markdown("""
    <div class="info-box">
        <h3>👋 Welcome to Salary AI Pro!</h3>
        Upload your employee dataset using the sidebar
        to train the machine learning model and predict
        employee promotions.
    </div>
    """, unsafe_allow_html=True)

    st.markdown('<div class="section-title">✨ Platform Features</div>',
                unsafe_allow_html=True)

    cols = st.columns(3)

    features = [
        ("🤖", "Machine Learning", "Logistic Regression prediction"),
        ("📊", "Model Analytics", "Accuracy and confusion matrix"),
        ("💰", "Salary Prediction", "Predict employee promotion")
    ]

    for col, (icon, title, description) in zip(cols, features):

        col.markdown(f"""
        <div class="metric-card">
            <div class="metric-icon">{icon}</div>
            <h3>{title}</h3>
            <p style="color:#9ba9c9">{description}</p>
        </div>
        """, unsafe_allow_html=True)

    st.stop()


# ==========================================
# READ DATASET
# ==========================================

try:
    df = pd.read_csv(uploaded_file)

except Exception as e:
    st.error(f"Unable to read CSV: {e}")
    st.stop()


required_columns = [
    "Experience_Years",
    "Performance_Score",
    "Promoted"
]

if not all(col in df.columns for col in required_columns):

    st.error(
        "Dataset must contain Experience_Years, "
        "Performance_Score and Promoted columns."
    )
    st.stop()


# ==========================================
# DATA PREPROCESSING
# ==========================================

data = df[required_columns].copy()

data["Experience_Years"] = pd.to_numeric(
    data["Experience_Years"], errors="coerce"
)

data["Performance_Score"] = pd.to_numeric(
    data["Performance_Score"], errors="coerce"
)

data = data.replace([np.inf, -np.inf], np.nan).dropna()

if len(data) < 4:
    st.error("Dataset needs at least 4 valid records.")
    st.stop()

X = data[
    ["Experience_Years", "Performance_Score"]
]

y = data["Promoted"]

if y.nunique() != 2:
    st.error("Promoted must contain exactly two classes.")
    st.stop()

if y.value_counts().min() < 2:
    st.error(
        "Each promotion class must have at least 2 records."
    )
    st.stop()


# Identify the positive class
positive_class = next(
    (
        value for value in y.unique()
        if str(value).strip().lower()
        in ["1", "1.0", "yes", "true", "increment", "promoted"]
    ),
    y.unique()[-1]
)


# ==========================================
# TRAIN MODEL
# ==========================================

try:

    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=0.20,
        random_state=42,
        stratify=y
    )

    model = LogisticRegression(max_iter=1000)

    model.fit(X_train, y_train)

    y_pred = model.predict(X_test)

except ValueError as e:
    st.error(f"Model training failed: {e}")
    st.stop()


# ==========================================
# MODEL EVALUATION
# ==========================================

accuracy = accuracy_score(y_test, y_pred)

precision = precision_score(
    y_test,
    y_pred,
    pos_label=positive_class,
    zero_division=0
)

recall = recall_score(
    y_test,
    y_pred,
    pos_label=positive_class,
    zero_division=0
)

f1 = f1_score(
    y_test,
    y_pred,
    pos_label=positive_class,
    zero_division=0
)

results = pd.DataFrame({
    "Actual": y_test.values,
    "Predicted": y_pred
})

# Confusion matrix
classes = model.classes_

cm = confusion_matrix(
    y_test,
    y_pred,
    labels=classes
)


# ==========================================
# DASHBOARD PAGE
# ==========================================

if page == "🏠 Dashboard":

    st.markdown(
        '<div class="main-title">Salary Prediction Dashboard</div>',
        unsafe_allow_html=True
    )

    st.markdown(
        '<div class="subtitle">AI-powered employee promotion analytics.</div>',
        unsafe_allow_html=True
    )

    # KPI CARDS

    cols = st.columns(4)

    metrics = [
        ("👥", "TOTAL EMPLOYEES", f"{len(data):,}"),
        ("🎯", "MODEL ACCURACY", f"{accuracy*100:.2f}%"),
        ("📈", "PRECISION SCORE", f"{precision*100:.2f}%"),
        ("⚡", "F1 SCORE", f"{f1*100:.2f}%")
    ]

    for col, (icon, label, value) in zip(cols, metrics):

        col.markdown(f"""
        <div class="metric-card">
            <div class="metric-icon">{icon}</div>
            <div class="metric-label">{label}</div>
            <div class="metric-value">{value}</div>
        </div>
        """, unsafe_allow_html=True)

    # CHART SECTION

    st.markdown(
        '<div class="section-title">📊 Employee Performance Overview</div>',
        unsafe_allow_html=True
    )

    left, right = st.columns(2)

    with left:

        fig = px.scatter(
            data,
            x="Experience_Years",
            y="Performance_Score",
            color="Promoted",
            size_max=15,
            title="Experience vs Performance",
            color_discrete_sequence=[
                "#9875ff",
                "#00d4ff"
            ],
            hover_data=["Promoted"]
        )

        fig = style_chart(fig)

        st.plotly_chart(
            fig,
            use_container_width=True
        )

    with right:

        counts = data["Promoted"].value_counts().reset_index()
        counts.columns = ["Promotion Status", "Employees"]

        fig2 = px.pie(
            counts,
            names="Promotion Status",
            values="Employees",
            hole=0.55,
            title="Employee Promotion Distribution",
            color_discrete_sequence=[
                "#9875ff",
                "#00d4ff"
            ]
        )

        fig2.update_traces(
            textinfo="percent+label"
        )

        fig2 = style_chart(fig2)

        st.plotly_chart(
            fig2,
            use_container_width=True
        )

    st.markdown(
        '<div class="section-title">🤖 Model Performance</div>',
        unsafe_allow_html=True
    )

    performance_df = pd.DataFrame({
        "Metric": [
            "Accuracy",
            "Precision",
            "Recall",
            "F1 Score"
        ],
        "Score": [
            accuracy,
            precision,
            recall,
            f1
        ]
    })

    fig3 = px.bar(
        performance_df,
        x="Metric",
        y="Score",
        title="Machine Learning Evaluation",
        color="Score",
        color_continuous_scale=[
            "#536dfe",
            "#a16bff",
            "#00d4ff"
        ]
    )

    fig3.update_yaxes(range=[0, 1])

    fig3 = style_chart(fig3)

    st.plotly_chart(
        fig3,
        use_container_width=True
    )

    st.success("Machine learning model trained successfully!")


# ==========================================
# EMPLOYEE PREDICTION PAGE
# ==========================================

elif page == "🤖 Employee Prediction":

    st.markdown(
        '<div class="main-title">Employee Prediction</div>',
        unsafe_allow_html=True
    )

    st.markdown(
        '<div class="subtitle">Predict employee promotion using Artificial Intelligence.</div>',
        unsafe_allow_html=True
    )

    st.markdown(
        '<div class="section-title">👤 Employee Information</div>',
        unsafe_allow_html=True
    )

    col1, col2 = st.columns(2)

    with col1:

        experience = st.number_input(
            "💼 Experience (Years)",
            min_value=0.0,
            max_value=50.0,
            value=5.0,
            step=0.5
        )

    with col2:

        performance = st.number_input(
            "⭐ Performance Score",
            min_value=0.0,
            max_value=100.0,
            value=70.0,
            step=1.0
        )

    st.markdown("---")

    if st.button(
        "🚀 Predict Employee Promotion",
        type="primary",
        use_container_width=True
    ):

        new_employee = pd.DataFrame({
            "Experience_Years": [experience],
            "Performance_Score": [performance]
        })

        prediction = model.predict(new_employee)[0]

        probabilities = model.predict_proba(new_employee)[0]

        positive_index = list(classes).index(positive_class)

        probability = probabilities[positive_index] * 100

        st.markdown(
            '<div class="section-title">🎯 Prediction Result</div>',
            unsafe_allow_html=True
        )

        if prediction == positive_class:

            st.markdown(f"""
            <div class="metric-card">
                <div class="metric-icon">🎉</div>
                <h2 style="color:#42e8a5">PROMOTION LIKELY</h2>
                <div class="metric-label">MODEL ESTIMATED PROBABILITY</div>
                <div class="metric-value">{probability:.2f}%</div>
            </div>
            """, unsafe_allow_html=True)

            st.success(
                f"Predicted class: {prediction}"
            )

        else:

            st.markdown(f"""
            <div class="metric-card">
                <div class="metric-icon">📋</div>
                <h2 style="color:#ffbd69">NO PROMOTION PREDICTED</h2>
                <div class="metric-label">PROMOTION PROBABILITY</div>
                <div class="metric-value">{probability:.2f}%</div>
            </div>
            """, unsafe_allow_html=True)

            st.warning(
                f"Predicted class: {prediction}"
            )

        st.progress(
            int(round(probability))
        )

        st.caption(
            "Probability is the model's estimated likelihood, "
            "not a guarantee of an actual promotion."
        )


# ==========================================
# MODEL ANALYTICS PAGE
# ==========================================

elif page == "📊 Model Analytics":

    st.markdown(
        '<div class="main-title">Model Analytics</div>',
        unsafe_allow_html=True
    )

    st.markdown(
        '<div class="subtitle">Detailed machine learning evaluation.</div>',
        unsafe_allow_html=True
    )

    cols = st.columns(4)

    metrics = [
        ("🎯", "Accuracy", accuracy),
        ("📈", "Precision", precision),
        ("🔍", "Recall", recall),
        ("⚡", "F1 Score", f1)
    ]

    for col, (icon, name, value) in zip(cols, metrics):

        col.markdown(f"""
        <div class="metric-card">
            <div class="metric-icon">{icon}</div>
            <div class="metric-label">{name.upper()}</div>
            <div class="metric-value">{value*100:.2f}%</div>
        </div>
        """, unsafe_allow_html=True)

    st.markdown(
        '<div class="section-title">🔥 Confusion Matrix</div>',
        unsafe_allow_html=True
    )

    fig = go.Figure(
        data=go.Heatmap(
            z=cm,
            x=[str(c) for c in classes],
            y=[str(c) for c in classes],
            colorscale=[
                [0, "#202c49"],
                [0.5, "#7657ff"],
                [1, "#00d4ff"]
            ],
            text=cm,
            texttemplate="%{text}",
            showscale=True
        )
    )

    fig.update_layout(
        xaxis_title="Predicted Class",
        yaxis_title="Actual Class",
        title="Actual vs Predicted Classes"
    )

    fig = style_chart(fig)

    st.plotly_chart(
        fig,
        use_container_width=True
    )

    st.markdown(
        '<div class="section-title">📋 Actual vs Predicted</div>',
        unsafe_allow_html=True
    )

    st.dataframe(
        results,
        use_container_width=True,
        hide_index=True
    )

    csv = results.to_csv(index=False).encode("utf-8")

    st.download_button(
        "⬇️ Download Prediction Results",
        data=csv,
        file_name="employee_predictions.csv",
        mime="text/csv"
    )


# ==========================================
# DATASET EXPLORER PAGE
# ==========================================

elif page == "📋 Dataset Explorer":

    st.markdown(
        '<div class="main-title">Dataset Explorer</div>',
        unsafe_allow_html=True
    )

    st.markdown(
        '<div class="subtitle">Explore employee information and dataset statistics.</div>',
        unsafe_allow_html=True
    )

    col1, col2, col3 = st.columns(3)

    col1.metric("Total Records", len(df))
    col2.metric("Valid Records", len(data))
    col3.metric("Removed Records", len(df) - len(data))

    st.markdown(
        '<div class="section-title">📁 Dataset Preview</div>',
        unsafe_allow_html=True
    )

    st.dataframe(
        df,
        use_container_width=True,
        hide_index=True
    )

    st.markdown(
        '<div class="section-title">📊 Statistical Summary</div>',
        unsafe_allow_html=True
    )

    st.dataframe(
        data.describe(),
        use_container_width=True
    )

    st.download_button(
        "⬇️ Download Clean Dataset",
        data=data.to_csv(index=False).encode("utf-8"),
        file_name="clean_employee_dataset.csv",
        mime="text/csv"
    )


# ==========================================
# ABOUT PROJECT PAGE
# ==========================================

elif page == "ℹ️ About Project":

    st.markdown(
        '<div class="main-title">About Salary AI Pro</div>',
        unsafe_allow_html=True
    )

    st.markdown(
        '<div class="subtitle">Intelligent employee promotion prediction system.</div>',
        unsafe_allow_html=True
    )

    st.markdown("""
    <div class="metric-card">
        <h2>💰 Salary Increment Prediction</h2>
        <p style="color:#9ba9c9">
        This project uses machine learning to predict
        employee promotion based on experience and
        performance score.
        </p>
        <hr>
        <h3>🧠 Machine Learning Algorithm</h3>
        <p>Logistic Regression</p>
        <h3>📊 Input Features</h3>
        <ul>
            <li>Experience Years</li>
            <li>Performance Score</li>
        </ul>
        <h3>🎯 Prediction Target</h3>
        <p>Promoted / Not Promoted</p>
        <h3>🛠️ Technologies Used</h3>
        <ul>
            <li>Python</li>
            <li>Streamlit</li>
            <li>Pandas</li>
            <li>Scikit-learn</li>
            <li>Plotly</li>
        </ul>
    </div>
    """, unsafe_allow_html=True)

    st.success("Salary AI Pro is running successfully!")
