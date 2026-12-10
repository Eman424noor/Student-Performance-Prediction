# Import Libraries
import streamlit as st
import pandas as pd
import joblib
# Professional Dashboard Styling

st.markdown("""
<style>

.stApp {
    background-color: #0E1117;
}

h1 {
    color: #58A6FF;
    font-weight: bold;
}

h2, h3 {
    color: #E6EDF3;
}

[data-testid="stSidebar"] {
    background-color: #161B22;
}

.stButton > button {
    background-color: #238636;
    color: white;
    border-radius: 8px;
    border: none;
    padding: 10px 20px;
    font-weight: bold;
}

.stButton > button:hover {
    background-color: #2EA043;
    color: white;
}

[data-testid="stMetric"] {
    background-color: #1C2633;
    padding: 18px;
    border-radius: 10px;
    border: 1px solid #30363D;
}

</style>
""", unsafe_allow_html=True)

# Page Configuration
st.set_page_config(
    page_title="AI Student Performance Dashboard",
    page_icon="🎓",
    layout="wide"
)

# Load Model and Dataset
model = joblib.load("model/student_model.pkl")
data = pd.read_csv("dataset/student_data.csv")

# Dashboard Title
st.title("🎓 AI Student Performance Prediction System")

st.write(
    "An interactive Machine Learning application "
    "for student academic performance analysis."
)

st.divider()

# Sidebar
st.sidebar.title("Navigation")

page = st.sidebar.radio(
    "Select Section",
    [
        "Overview",
        "Performance Analysis",
        "AI Prediction",
        "Model Evaluation"
    ]
)

# --------------------------------
# PAGE 1: OVERVIEW
# --------------------------------

if page == "Overview":

    st.header("Dashboard Overview")

    col1, col2, col3 = st.columns(3)

    col1.metric("Total Students", len(data))

    col2.metric(
        "Average Final Marks",
        round(data["final_marks"].mean(), 2)
    )

    col3.metric(
        "Average Attendance",
        f"{data['attendance'].mean():.1f}%"
    )

    st.subheader("Student Dataset")

    st.dataframe(data, use_container_width=True)

    st.subheader("Dataset Information")

    st.write("Total Records:", data.shape[0])

    st.write("Total Columns:", data.shape[1])

    st.write("Missing Values:", int(data.isnull().sum().sum()))


# --------------------------------
# PAGE 2: PERFORMANCE ANALYSIS
# --------------------------------

elif page == "Performance Analysis":

    st.header("Student Performance Analysis")

    st.subheader("Study Hours vs Final Marks")

    st.scatter_chart(
        data,
        x="study_hours",
        y="final_marks"
    )

    st.subheader("Attendance vs Final Marks")

    st.scatter_chart(
        data,
        x="attendance",
        y="final_marks"
    )

    st.subheader("Average Academic Performance")

    chart_data = data[
        [
            "previous_marks",
            "assignment_score",
            "final_marks"
        ]
    ].mean()

    st.bar_chart(chart_data)

    st.subheader("Study Hours Distribution")

    st.bar_chart(
        data["study_hours"].value_counts().sort_index()
    )


# --------------------------------
# PAGE 3: AI PREDICTION
# --------------------------------

elif page == "AI Prediction":

    st.header("Predict Student Performance")

    st.write("Enter the student's academic information.")

    study_hours = st.number_input(
        "Daily Study Hours",
        0.0, 24.0, 5.0
    )

    attendance = st.number_input(
        "Attendance Percentage",
        0, 100, 80
    )

    previous_marks = st.number_input(
        "Previous Marks",
        0, 100, 70
    )

    assignment_score = st.number_input(
        "Assignment Score",
        0, 100, 75
    )

    sleep_hours = st.number_input(
        "Daily Sleep Hours",
        0.0, 24.0, 7.0
    )

    if st.button("Predict Performance"):

        input_data = pd.DataFrame([{
            "study_hours": study_hours,
            "attendance": attendance,
            "previous_marks": previous_marks,
            "assignment_score": assignment_score,
            "sleep_hours": sleep_hours
        }])

        prediction = model.predict(input_data)[0]

        prediction = max(0, min(100, prediction))

        st.success("Prediction Completed!")

        st.metric(
            "Estimated Final Marks",
            f"{prediction:.2f}/100"
        )

        if prediction >= 80:
            st.success("Performance Category: Excellent")

        elif prediction >= 70:
            st.info("Performance Category: Good")

        elif prediction >= 60:
            st.warning("Performance Category: Average")

        else:
            st.error("Performance Category: Needs Improvement")

        st.info(
            "This is an educational estimate, "
            "not a guaranteed examination result."
        )


# --------------------------------
# PAGE 4: MODEL EVALUATION
# --------------------------------

elif page == "Model Evaluation":

    st.header("Machine Learning Model Evaluation")

    st.write("Algorithm Used: Linear Regression")

    st.write("Training Records: 16")

    st.write("Testing Records: 4")

    st.write("Model Type: Supervised Machine Learning")

    st.write("Prediction Type: Regression")

    st.subheader("Model Evaluation Metrics")

    st.info(
        "The current training experiment produced "
        "the following results:"
    )

    from sklearn.model_selection import train_test_split
    from sklearn.linear_model import LinearRegression
    from sklearn.metrics import mean_absolute_error, r2_score

    X = data.drop("final_marks", axis=1)

    y = data["final_marks"]

    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=0.2,
        random_state=42
    )

    evaluation_model = LinearRegression()

    evaluation_model.fit(X_train, y_train)

    predictions = evaluation_model.predict(X_test)

    mae = mean_absolute_error(y_test, predictions)

    r2 = r2_score(y_test, predictions)

    col1, col2 = st.columns(2)

    col1.metric("Mean Absolute Error", round(mae, 2))

    col2.metric("R² Score", round(r2, 2))

    st.warning(
        "These results come from a very small synthetic dataset. "
        "They should not be interpreted as evidence of "
        "real-world prediction accuracy."
    )

# Footer
st.divider()

st.caption(
    "AI Student Performance Prediction System | "
    "Developed using Python, Pandas, Scikit-learn and Streamlit."
)