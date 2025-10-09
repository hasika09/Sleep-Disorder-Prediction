import os
import random
import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler, OneHotEncoder, LabelEncoder
from sklearn.compose import ColumnTransformer
from sklearn.utils import class_weight
from sklearn.metrics import classification_report, accuracy_score
from imblearn.over_sampling import SMOTE
from xgboost import XGBClassifier, set_config


# === Set seeds for full reproducibility ===
SEED = 42
random.seed(SEED)
np.random.seed(SEED)
os.environ['PYTHONHASHSEED'] = str(SEED)
set_config(verbosity=0)

# === Load dataset ===
df = pd.read_csv(r"D:\mini project\Sleep_health_and_lifestyle_dataset.csv")

# Drop ID and handle missing target values
df = df.drop(columns=["Person ID"])
df["Sleep Disorder"] = df["Sleep Disorder"].fillna("None")

# Feature Engineering
df["Activity_Sleep_Ratio"] = df["Physical Activity Level"] / df["Sleep Duration"]
df["Stress_Sleep_Interaction"] = df["Stress Level"] * df["Sleep Duration"]

# Separate features and target
X = df.drop("Sleep Disorder", axis=1)
y_raw = df["Sleep Disorder"]

# Label encode the target
le_target = LabelEncoder()
y = le_target.fit_transform(y_raw)
print("✅ Label encoding order:", le_target.classes_)


# Define categorical and numerical columns
categorical_cols = ["Gender", "Occupation", "BMI Category", "Blood Pressure"]
numerical_cols = [col for col in X.columns if col not in categorical_cols]

# Preprocessing pipeline
preprocessor = ColumnTransformer([
    ("num", StandardScaler(), numerical_cols),
    ("cat", OneHotEncoder(handle_unknown="ignore"), categorical_cols)
])

# Transform features
X_processed = preprocessor.fit_transform(X)

# Apply SMOTE for class balancing
smote = SMOTE(random_state=SEED)
X_resampled, y_resampled = smote.fit_resample(X_processed, y)

# Train/Test split
X_train, X_test, y_train, y_test = train_test_split(
    X_resampled, y_resampled, test_size=0.2, random_state=SEED
)

# Compute class weights
weight_dict = {0: 1.5, 1: 1.0, 2: 1.0}
sample_weights = pd.Series(y_train).map(weight_dict)


# Train XGBoost model
model = XGBClassifier(eval_metric='mlogloss', random_state=SEED, use_label_encoder=False)
model.fit(X_train, y_train, sample_weight=sample_weights)

# Evaluate
y_pred = model.predict(X_test)
print("\n=== Classification Report ===")
print(classification_report(y_test, y_pred, target_names=[str(cls) for cls in le_target.classes_]))
print(f"✅ Accuracy: {accuracy_score(y_test, y_pred) * 100:.2f}%")


# === Save model and encoders ===
import joblib

joblib.dump(model, "model.pkl")               # Save the trained XGBoost model
joblib.dump(preprocessor, "preprocessor.pkl") # Save the preprocessing pipeline
joblib.dump(le_target, "label_encoder.pkl")   # Save the label encoder
print("✅ Model and preprocessing files saved.")