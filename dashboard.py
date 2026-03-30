import streamlit as st
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
from sklearn.linear_model import LinearRegression
from fpdf import FPDF
import numpy as np

# ------------------- PAGE CONFIG -------------------
st.set_page_config(
    page_title="MindScope AI Dashboard",
    page_icon="🧠",
    layout="wide",
    initial_sidebar_state="expanded"
)

# ------------------- DARK BLUE PROFESSIONAL THEME -------------------
st.markdown("""
<style>

/* Main background */
[data-testid="stAppViewContainer"]{
background: linear-gradient(135deg,#001f3f,#002b5c,#003566);
color:white;
}

/* Sidebar */
[data-testid="stSidebar"]{
background:#001a33;
color:white;
}

/* Headers */
h1,h2,h3{
color:#4cc9f0;
font-weight:700;
}

/* Metric cards */
[data-testid="stMetric"]{
background:rgba(255,255,255,0.12);
backdrop-filter:blur(15px);
padding:15px;
border-radius:14px;
box-shadow:0px 4px 15px rgba(0,0,0,0.3);
}

/* Inputs */
input{
background:rgba(255,255,255,0.08) !important;
color:white !important;
border-radius:8px !important;
}

/* Buttons */
button{
background:#0077b6 !important;
color:white !important;
border-radius:8px !important;
border:none !important;
}

/* Dataframe */
[data-testid="stDataFrame"]{
background:rgba(255,255,255,0.05);
border-radius:10px;
}

</style>
""", unsafe_allow_html=True)

st.title("🧠 MindScope AI Dashboard")
st.subheader("AI-Based Human Behavior & Cognitive Pattern Analysis")

# ------------------- SIDEBAR -------------------
page = st.sidebar.radio("Navigation", ["Dashboard","Student Insights","AI Chat Assistant","Leaderboard"])

# ------------------- CSV UPLOAD -------------------
file = st.file_uploader("Upload CSV File", type=["csv"])
if not file:
    st.warning("Please upload your dataset CSV file to continue.")
    st.stop()

df = pd.read_csv(file)
df.columns = df.columns.str.strip()
st.success("Dataset Loaded Successfully!")

# ------------------- COLUMN MAPPING -------------------
def find_col(keyword):
    for c in df.columns:
        if keyword.lower() in c.lower():
            return c
    return None

name_col = find_col("name")
focus_col = find_col("focus")
decision_col = find_col("decision")
problem_col = find_col("problem")
stress_col = find_col("stress")
sleep_col = find_col("sleep")
study_col = find_col("study")
field_col = find_col("field")

# ------------------- CLEAN NUMERIC -------------------
for c in [focus_col,decision_col,problem_col,stress_col]:
    df[c] = pd.to_numeric(df[c], errors="coerce")

df["Average Score"] = df[[focus_col,decision_col,problem_col,stress_col]].mean(axis=1)

# ------------------- AI STRESS MODEL -------------------
X = df[[focus_col,decision_col,problem_col]]
y = df[stress_col]
model = LinearRegression()
model.fit(X,y)

# ==================== DASHBOARD PAGE ====================
if page=="Dashboard":

    st.header("📊 Dataset Summary")

    c1,c2,c3 = st.columns(3)

    c1.metric("Total Students",len(df))
    c2.metric("Average Score",round(df["Average Score"].mean(),2))
    c3.metric("Average Stress",round(df[stress_col].mean(),2))

    st.divider()

    # Stress Distribution
    st.subheader("Stress Distribution")

    fig1 = px.histogram(
        df,
        x=stress_col,
        color=stress_col,
        template="plotly_dark",
        color_discrete_sequence=px.colors.qualitative.Plotly
    )

    st.plotly_chart(fig1,use_container_width=True)

    # Study vs Sleep
    st.subheader("Study Hours vs Sleep Hours")

    fig2 = px.scatter(
        df,
        x=study_col,
        y=sleep_col,
        size="Average Score",
        color=stress_col,
        template="plotly_dark",
        color_continuous_scale=px.colors.sequential.Viridis
    )

    st.plotly_chart(fig2,use_container_width=True)

    # Field Distribution
    st.subheader("Field Distribution")

    field_counts = df[field_col].value_counts().reset_index()
    field_counts.columns=["Field","Count"]

    fig3 = px.pie(
        field_counts,
        names="Field",
        values="Count",
        hole=0.4,
        template="plotly_dark",
        color_discrete_sequence=px.colors.qualitative.Set3
    )

    st.plotly_chart(fig3,use_container_width=True)

    # Cognitive Radar Map
    st.subheader("🧠 Cognitive Radar Map")

    avg_scores = df[[focus_col,decision_col,problem_col,stress_col]].mean()

    fig4 = go.Figure()

    fig4.add_trace(
        go.Scatterpolar(
            r=avg_scores.values,
            theta=avg_scores.index,
            fill='toself',
            line=dict(color='#00ffff')
        )
    )

    fig4.update_layout(
        template="plotly_dark",
        polar=dict(bgcolor='#001f3f')
    )

    st.plotly_chart(fig4,use_container_width=True)

    # 3D Cognitive Brain Map
    st.subheader("🧠 3D Cognitive Brain Map")

    fig5 = px.scatter_3d(
        df,
        x=focus_col,
        y=decision_col,
        z=problem_col,
        color=stress_col,
        size="Average Score",
        template="plotly_dark",
        color_continuous_scale=px.colors.sequential.Plasma,
        opacity=0.8
    )

    fig5.update_layout(
        scene=dict(
            xaxis=dict(backgroundcolor="#001f3f"),
            yaxis=dict(backgroundcolor="#001f3f"),
            zaxis=dict(backgroundcolor="#001f3f"),
            bgcolor="#001f3f"
        )
    )

    st.plotly_chart(fig5,use_container_width=True)

    # Correlation Heatmap
    st.subheader("Correlation Heatmap")

    corr = df[[focus_col,decision_col,problem_col,stress_col]].corr()

    fig6 = px.imshow(
        corr,
        text_auto=True,
        template="plotly_dark",
        color_continuous_scale=px.colors.sequential.Viridis
    )

    st.plotly_chart(fig6,use_container_width=True)

# ==================== STUDENT INSIGHTS ====================
if page=="Student Insights":

    st.header("🔎 Student Insights")

    student = st.text_input("Enter Student Name")

    if student:

        student_data = df[df[name_col].str.lower().str.contains(student.lower())]

        if student_data.empty:

            st.warning("Student not found")

        else:

            st.success("Student Found")

            st.write(student_data)

            focus = float(student_data[focus_col].values[0])
            decision = float(student_data[decision_col].values[0])
            problem = float(student_data[problem_col].values[0])
            stress = float(student_data[stress_col].values[0])

            predicted_stress = model.predict([[focus,decision,problem]])[0]

            st.subheader("AI Stress Prediction")
            st.write(round(predicted_stress,2))

            st.subheader("AI Personality Type")

            if focus>3.5 and decision>3.5:
                personality="Strategic Thinker"
            elif stress>3.5:
                personality="High Pressure Performer"
            elif problem>3.5:
                personality="Analytical Mind"
            else:
                personality="Balanced Learner"

            st.success(personality)

            score = student_data["Average Score"].values[0]

            meter = go.Figure(
                go.Indicator(
                    mode="gauge+number",
                    value=score,
                    gauge={'axis':{'range':[0,5]}},
                    title={'text':"Cognitive Score"}
                )
            )

            st.plotly_chart(meter,use_container_width=True)

            if st.button("Download AI Report"):

                pdf = FPDF()

                pdf.add_page()

                pdf.set_font("Arial",size=12)

                pdf.cell(200,10,"MindScope AI Report",ln=True)

                pdf.cell(200,10,f"Student: {student}",ln=True)

                pdf.cell(200,10,f"Predicted Stress: {round(predicted_stress,2)}",ln=True)

                pdf.cell(200,10,f"Personality: {personality}",ln=True)

                pdf.output("report.pdf")

                with open("report.pdf","rb") as f:

                    st.download_button("Download PDF", f, file_name="MindScope_Report.pdf")

# ==================== AI CHAT ====================
if page=="AI Chat Assistant":

    st.header("💬 AI Chat Assistant")

    user_input = st.text_input("Ask about student performance, stress, or study tips")

    if user_input:

        q = user_input.lower()

        if "highest score" in q:

            top_student = df.loc[df["Average Score"].idxmax()]

            st.success(
                f"🏆 {top_student[name_col]} has the highest Average Score: {round(top_student['Average Score'],2)}"
            )

        elif "average score" in q:

            avg = df["Average Score"].mean()

            st.success(f"📊 Average Score: {round(avg,2)}")

        elif "stress" in q:

            high_stress = df[df[stress_col]>3.5][[name_col, stress_col]]

            st.dataframe(high_stress)

        elif "tips" in q:

            st.info(
                "💡 Study Tips: Maintain sleep, reduce stress, and practice problem-solving regularly."
            )

# ==================== LEADERBOARD ====================
if page=="Leaderboard":

    st.header("🏆 Student Leaderboard")

    top_student = df.loc[df["Average Score"].idxmax()]

    st.success(
        f"🥇 Top Performer: {top_student[name_col]} with score {round(top_student['Average Score'],2)}"
    )

    leaderboard = df.sort_values("Average Score",ascending=False)[[name_col,"Average Score"]]

    st.dataframe(leaderboard)