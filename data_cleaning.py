import pandas as pd
import numpy as np

# ------------------- CSV LOAD -------------------
file_path = "dataset.csv"  # apni CSV ka path yahan likho
df = pd.read_csv(file_path)

# ------------------- COLUMNS CLEANING -------------------
df.columns = df.columns.str.strip()  # column names se extra spaces remove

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

# ------------------- NUMERIC CONVERSION -------------------
for c in [focus_col, decision_col, problem_col, stress_col, sleep_col, study_col]:
    df[c] = pd.to_numeric(df[c], errors="coerce")  # non-numeric values ko NaN banado

# ------------------- MISSING VALUES HANDLE -------------------
df.fillna(0, inplace=True)  # missing values ko 0 se replace

# ------------------- AVERAGE SCORE CALCULATION -------------------
df["Average Score"] = df[[focus_col, decision_col, problem_col, stress_col]].mean(axis=1)

# ------------------- SAVE CLEANED DATA -------------------
df.to_csv("cleaned_dataset.csv", index=False)
print("✅ Dataset cleaned and saved as cleaned_dataset.csv")