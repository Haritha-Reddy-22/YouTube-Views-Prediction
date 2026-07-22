import streamlit as st
import pandas as pd
import pickle
import os

st.set_page_config(
    page_title="YouTube Views Prediction",
    page_icon="🎥",
    layout="wide"
)

# -----------------------------
# Load Model
# -----------------------------
@st.cache_resource
def load_model():

    if not os.path.exists("youtube_model.pkl"):
        raise FileNotFoundError("youtube_model.pkl not found. Run train_model.py first.")

    if not os.path.exists("label_encoders.pkl"):
        raise FileNotFoundError("label_encoders.pkl not found. Run train_model.py first.")

    with open("youtube_model.pkl", "rb") as f:
        model = pickle.load(f)

    with open("label_encoders.pkl", "rb") as f:
        encoders = pickle.load(f)

    return model, encoders


@st.cache_data
def load_dataset():
    if os.path.exists("youtube_content_dataset.csv"):
        return pd.read_csv("youtube_content_dataset.csv")
    return pd.DataFrame()


try:
    model, encoders = load_model()
except Exception as e:
    st.error(str(e))
    st.stop()

df = load_dataset()

if "history" not in st.session_state:
    st.session_state.history = []

st.title("🎥 YouTube Views Prediction")
st.markdown("Predict the expected views of your next YouTube video.")

# -----------------------------
# Sidebar Inputs
# -----------------------------

st.sidebar.header("Video Details")

category = st.sidebar.selectbox(
    "Category",
    list(encoders["Category"].classes_)
)

video_length = st.sidebar.slider(
    "Video Length (Minutes)",
    1,
    120,
    10
)

upload_day = st.sidebar.selectbox(
    "Upload Day",
    list(encoders["Upload_Day"].classes_)
)

upload_time = st.sidebar.selectbox(
    "Upload Time",
    list(encoders["Upload_Time"].classes_)
)

thumbnail = st.sidebar.selectbox(
    "Thumbnail Quality",
    list(encoders["Thumbnail_Quality"].classes_)
)

tags = st.sidebar.slider(
    "Tags Count",
    0,
    30,
    10
)

face = st.sidebar.selectbox(
    "Has Face?",
    list(encoders["Has_Face"].classes_)
)

ai = st.sidebar.selectbox(
    "AI Generated?",
    list(encoders["AI_Generated"].classes_)
)

likes = st.sidebar.number_input(
    "Expected Likes",
    min_value=0,
    value=1000
)

comments = st.sidebar.number_input(
    "Expected Comments",
    min_value=0,
    value=100
)

watch_time = st.sidebar.number_input(
    "Watch Time (Hours)",
    min_value=0.0,
    value=100.0
)

ctr = st.sidebar.slider(
    "CTR (%)",
    1.0,
    20.0,
    8.0
)

avg_view = st.sidebar.slider(
    "Average View Duration (%)",
    10.0,
    100.0,
    60.0
)

subs = st.sidebar.number_input(
    "Subscribers Gained",
    min_value=0,
    value=50
)

# -----------------------------
# Prediction
# -----------------------------

if st.sidebar.button("Predict Views"):

    row = pd.DataFrame({

        "Category":[encoders["Category"].transform([category])[0]],

        "Video_Length_Minutes":[video_length],

        "Upload_Day":[encoders["Upload_Day"].transform([upload_day])[0]],

        "Upload_Time":[encoders["Upload_Time"].transform([upload_time])[0]],

        "Thumbnail_Quality":[encoders["Thumbnail_Quality"].transform([thumbnail])[0]],

        "Tags_Count":[tags],

        "Has_Face":[encoders["Has_Face"].transform([face])[0]],

        "AI_Generated":[encoders["AI_Generated"].transform([ai])[0]],

        "Likes":[likes],

        "Comments":[comments],

        "Watch_Time_Hours":[watch_time],

        "CTR_Percentage":[ctr],

        "Avg_View_Duration_Percentage":[avg_view],

        "Subscribers_Gained":[subs]

    })

    prediction = model.predict(row)[0]

    st.success(f"🎉 Estimated Views: **{int(prediction):,}**")

    st.session_state.history.append({
        "Category": category,
        "Estimated Views": int(prediction)
    })

# -----------------------------
# Tabs
# -----------------------------

tab1, tab2, tab3 = st.tabs([
    "Prediction History",
    "Dataset",
    "Batch Prediction"
])

# -----------------------------
# History
# -----------------------------

with tab1:

    if st.session_state.history:

        history = pd.DataFrame(st.session_state.history)

        st.dataframe(history, use_container_width=True)

        st.download_button(
            "Download History",
            history.to_csv(index=False),
            "history.csv",
            "text/csv"
        )

    else:

        st.info("No predictions yet.")

# -----------------------------
# Dataset
# -----------------------------

with tab2:

    if not df.empty:

        st.dataframe(df.head(), use_container_width=True)

        st.subheader("Average Views by Category")

        chart = df.groupby("Category")["Views"].mean()

        st.bar_chart(chart)

    else:

        st.warning("Dataset not found.")

# -----------------------------
# Batch Prediction
# -----------------------------

with tab3:

    uploaded = st.file_uploader("Upload CSV")

    if uploaded:

        batch = pd.read_csv(uploaded)

        required = [
            "Category",
            "Video_Length_Minutes",
            "Upload_Day",
            "Upload_Time",
            "Thumbnail_Quality",
            "Tags_Count",
            "Has_Face",
            "AI_Generated",
            "Likes",
            "Comments",
            "Watch_Time_Hours",
            "CTR_Percentage",
            "Avg_View_Duration_Percentage",
            "Subscribers_Gained"
        ]

        missing = [c for c in required if c not in batch.columns]

        if missing:

            st.error(f"Missing Columns: {missing}")

        else:

            for col in [
                "Category",
                "Upload_Day",
                "Upload_Time",
                "Thumbnail_Quality",
                "Has_Face",
                "AI_Generated"
            ]:
                batch[col] = encoders[col].transform(batch[col])

            batch["Predicted_Views"] = model.predict(batch[required])

            st.dataframe(batch)

            st.download_button(
                "Download Predictions",
                batch.to_csv(index=False),
                "predictions.csv",
                "text/csv"
            )