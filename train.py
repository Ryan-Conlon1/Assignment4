#Import Functions/Libraries
import joblib
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

#Define columns from assignment
FEATURE_COLUMNS = [
    "Clump Thickness",
    "Uniformity of Cell Size",
    "Uniformity of Cell Shape",
    "Marginal Adhesion",
    "Single Epithelial Cell Size",
    "Bare Nuclei",
    "Bland Chromatin",
    "Normal Nucleoli",
    "Mitoses",
]


# Load  and read the breast cancer dataset
df = pd.read_csv("breast_cancer_bd.csv")

# USED AI TO HELP: Clean data across all of the columns
for col in FEATURE_COLUMNS:
    df[col] = pd.to_numeric(df[col], errors="coerce")

df = df.dropna(subset=FEATURE_COLUMNS + ["Class"])

# Defining the features x and target y
X = df[FEATURE_COLUMNS]
y = df["Class"]

#AI used to help me split the training and test sets
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)

# AI used to help me build and save pipeline
pipeline = Pipeline([
    ("scaler", StandardScaler()),
    ("model", RandomForestClassifier(n_estimators=100, random_state=42)),
])

pipeline.fit(X_train[FEATURE_COLUMNS], y_train)
joblib.dump(pipeline, "model.pkl")

print("Train accuracy:", pipeline.score(X_train, y_train))
print("Test accuracy:", pipeline.score(X_test, y_test))
print("Saved model.pkl successfully.")