import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import os

# CSV load karo
data = pd.read_csv("data/responses.csv")

# Column names clean karna
data.columns = [
    "Timestamp", "Participant_Name", "Age", "Field",
    "Focus", "Decision", "Problem_Solving", "Stress",
    "Sleep_Hours", "Study_Hours"
]

# Numeric columns convert karo
numeric_cols = ["Age", "Focus", "Decision", "Problem_Solving", "Stress"]
for col in numeric_cols:
    data[col] = pd.to_numeric(data[col], errors='coerce')

# Sleep/Study Hours clean karo
def extract_number(value):
    if pd.isna(value): return None
    s = str(value).strip()
    if "to" in s:
        parts = s.split("to")
        try:
            nums = [float(p.split()[0]) for p in parts]
            return sum(nums)/len(nums)
        except: return None
    for ch in ["hours", "hrs", "hr", "'s"]:
        s = s.replace(ch, "")
    try: return float(s)
    except: return None

data["Sleep_Hours"] = data["Sleep_Hours"].apply(extract_number)
data["Study_Hours"] = data["Study_Hours"].apply(extract_number)

# Visuals folder create karo agar na ho
if not os.path.exists("visuals"):
    os.makedirs("visuals")

# 1️⃣ Average scores by Field
avg_scores = data.groupby("Field")[["Focus", "Decision", "Problem_Solving"]].mean()
print("Average scores by Field:")
print(avg_scores)

# 2️⃣ Stress Handling Distribution
plt.figure(figsize=(10,6))
sns.histplot(data["Stress"].dropna(), bins=10, kde=True, color="#1f77b4")
plt.title("Stress Handling Ability Distribution", fontsize=16)
plt.xlabel("Stress Score", fontsize=12)
plt.ylabel("Count", fontsize=12)
plt.grid(alpha=0.3)
plt.tight_layout()
plt.savefig("visuals/stress_distribution.png")
plt.close()

# 3️⃣ Sleep vs Study scatter plot
plt.figure(figsize=(10,6))
sns.scatterplot(data=data, x="Sleep_Hours", y="Study_Hours", hue="Field", palette="tab20", s=100)
plt.title("Sleep Hours vs Study Hours", fontsize=16)
plt.xlabel("Sleep Hours", fontsize=12)
plt.ylabel("Study Hours", fontsize=12)
plt.legend(bbox_to_anchor=(1.05, 1), loc='upper left')
plt.grid(alpha=0.3)
plt.tight_layout()
plt.savefig("visuals/sleep_vs_study.png")
plt.close()

print("\nProfessional figures saved in 'visuals/' folder")
# 4️⃣ Bar chart: Average Focus, Decision, Problem-Solving by Field
plt.figure(figsize=(12,6))
avg_scores_plot = avg_scores.sort_values("Focus", ascending=False)
avg_scores_plot.plot(kind="bar", rot=45, figsize=(12,6))
plt.title("Average Focus, Decision & Problem-Solving Scores by Field")
plt.xlabel("Field of Study")
plt.ylabel("Average Score")
plt.xticks(rotation=45, ha='right')
plt.tight_layout()
plt.savefig("visuals/avg_scores_by_field.png")
plt.close()

print("Bar chart saved as 'visuals/avg_scores_by_field.png'")
# 5️⃣ Field Distribution Chart
plt.figure(figsize=(8,5))
data["Field"].value_counts().plot(kind="bar")
plt.title("Field Distribution of Participants")
plt.xlabel("Field")
plt.ylabel("Number of Participants")
plt.xticks(rotation=45)
plt.tight_layout()
plt.savefig("visuals/field_distribution.png")
plt.close()

print("Field distribution chart saved")


# 6️⃣ Correlation Heatmap
plt.figure(figsize=(8,6))
sns.heatmap(data.corr(numeric_only=True), annot=True, cmap="coolwarm")
plt.title("Cognitive Correlation Heatmap")
plt.tight_layout()
plt.savefig("visuals/correlation_heatmap.png")
plt.close()

print("Correlation heatmap saved")


# 7️⃣ Cognitive Radar Map
import numpy as np

categories = ["Focus", "Decision", "Problem_Solving", "Stress"]

values = [
    data["Focus"].mean(),
    data["Decision"].mean(),
    data["Problem_Solving"].mean(),
    data["Stress"].mean()
]

values += values[:1]

angles = np.linspace(0, 2*np.pi, len(categories), endpoint=False).tolist()
angles += angles[:1]

fig, ax = plt.subplots(figsize=(6,6), subplot_kw=dict(polar=True))
ax.plot(angles, values)
ax.fill(angles, values, alpha=0.25)

ax.set_xticks(angles[:-1])
ax.set_xticklabels(categories)

plt.title("Cognitive Radar Map")
plt.savefig("visuals/cognitive_radar_map.png")
plt.close()

print("Cognitive radar map saved")