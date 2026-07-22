import pandas as pd
import pickle
from sklearn.preprocessing import LabelEncoder
from sklearn.model_selection import train_test_split
from sklearn.metrics import mean_absolute_error, r2_score
from xgboost import XGBRegressor

# -----------------------------
# Load Dataset
# -----------------------------
df = pd.read_csv("youtube_content_dataset.csv")

# -----------------------------
# Drop Video Title (Optional)
# -----------------------------
df = df.drop(columns=["Video_Title"])

# -----------------------------
# Encode Categorical Columns
# -----------------------------
categorical_cols = [
    "Category",
    "Upload_Day",
    "Upload_Time",
    "Thumbnail_Quality",
    "Has_Face",
    "AI_Generated"
]

encoders = {}

for col in categorical_cols:
    le = LabelEncoder()
    df[col] = le.fit_transform(df[col])
    encoders[col] = le

# -----------------------------
# Features & Target
# -----------------------------
X = df.drop(columns=["Views"])
y = df["Views"]

# -----------------------------
# Train Test Split
# -----------------------------
X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=42
)

# -----------------------------
# Model
# -----------------------------
model = XGBRegressor(
    n_estimators=300,
    learning_rate=0.05,
    max_depth=6,
    random_state=42
)

model.fit(X_train, y_train)

# -----------------------------
# Prediction
# -----------------------------
pred = model.predict(X_test)

print("=" * 50)
print("Model Performance")
print("=" * 50)
print("R2 Score :", round(r2_score(y_test, pred), 3))
print("MAE      :", round(mae := mean_absolute_error(y_test, pred), 2))

# -----------------------------
# Save Model
# -----------------------------
with open("youtube_model.pkl", "wb") as f:
    pickle.dump(model, f)

# -----------------------------
# Save Encoders
# -----------------------------
with open("label_encoders.pkl", "wb") as f:
    pickle.dump(encoders, f)

print("\nModel Saved Successfully!")
print("youtube_model.pkl")
print("label_encoders.pkl")