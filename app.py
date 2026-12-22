import numpy as np
import pandas as pd
import seaborn as sns
import streamlit as st
import matplotlib.pyplot as plt

from src.training import save_model, train_and_compare


st.set_page_config(
    page_title="Cybersecurity Threat Detection",
    page_icon=":shield:",
    layout="wide",
)

st.title("AI-Based Cybersecurity Threat Detection")
st.caption(
    "Academic prototype for prioritising suspicious network-traffic records."
)

uploaded_file = st.sidebar.file_uploader(
    "Upload a labelled CSV",
    type=["csv"],
)

if uploaded_file:
    data = pd.read_csv(uploaded_file)
else:
    st.info("Upload a CSV or generate a small demo dataset.")
    if st.button("Generate demo dataset"):
        rng = np.random.default_rng(42)
        size = 500
        suspicious = rng.integers(0, 2, size)
        data = pd.DataFrame(
            {
                "duration": rng.normal(
                    loc=20 + suspicious * 80,
                    scale=10,
                    size=size,
                ),
                "packet_count": rng.normal(
                    loc=100 + suspicious * 300,
                    scale=40,
                    size=size,
                ),
                "failed_login": rng.integers(
                    0,
                    2,
                    size=size,
                ),
                "protocol": rng.choice(
                    ["TCP", "UDP", "ICMP"],
                    size=size,
                ),
                "label": np.where(suspicious == 1, "Suspicious", "Benign"),
            }
        )
        st.session_state["demo_data"] = data
    data = st.session_state.get("demo_data")

if data is not None:
    st.subheader("Dataset preview")
    st.write(f"{data.shape[0]} rows, {data.shape[1]} columns")
    st.dataframe(data.head(), use_container_width=True)

    target_column = st.sidebar.selectbox(
        "Target/label column",
        options=data.columns,
        index=len(data.columns) - 1,
    )

    if st.sidebar.button("Train and compare models"):
        try:
            with st.spinner("Training Decision Tree and Random Forest..."):
                results, models, _ = train_and_compare(data, target_column)

            best_name = max(results, key=lambda name: results[name]["f1"])
            st.success(f"Selected model: {best_name}")

            metric_rows = [
                {
                    "Model": name,
                    "Accuracy": values["accuracy"],
                    "Precision": values["precision"],
                    "Recall": values["recall"],
                    "F1-score": values["f1"],
                }
                for name, values in results.items()
            ]
            st.subheader("Model comparison")
            st.dataframe(
                pd.DataFrame(metric_rows).set_index("Model").style.format("{:.3f}")
            )

            for name, values in results.items():
                st.subheader(f"{name} confusion matrix")
                fig, ax = plt.subplots(figsize=(5, 4))
                sns.heatmap(
                    values["confusion_matrix"],
                    annot=True,
                    fmt="d",
                    cmap="Blues",
                    xticklabels=values["labels"],
                    yticklabels=values["labels"],
                    ax=ax,
                )
                ax.set_xlabel("Predicted")
                ax.set_ylabel("Actual")
                st.pyplot(fig)

            if st.button("Save selected model"):
                save_model(models[best_name], "models/best_model.joblib")
                st.success("Saved to models/best_model.joblib")

        except Exception as exc:
            st.error(str(exc))
