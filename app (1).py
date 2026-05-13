from pathlib import Path
import json

import pandas as pd
from PIL import Image
import streamlit as st

from src.config import (
    DEFAULT_CLASSES,
    DEPARTMENT,
    DISEASE_DETAILS,
    FACULTY,
    MATRIC_NUMBER,
    MODELS_DIR,
    PROJECT_SUBTITLE,
    PROJECT_TITLE,
    SEQUENCE_LENGTH,
    SESSION,
    STUDENT_NAME,
    SUPERVISOR_NAME,
    UNIVERSITY,
)
from src.inference.predict import (
    load_cnn_model,
    load_cnn_rnn_model,
    predict_image,
    predict_video_sequence,
    sample_video_frames,
)


st.set_page_config(
    page_title="Tomato Leaf Pathology Detector",
    page_icon="🌿",
    layout="wide",
)


def load_styles():
    st.markdown(
        """
        <style>
        .hero {
            padding: 2rem;
            border-radius: 28px;
            background:
                radial-gradient(circle at top right, rgba(116, 198, 157, 0.35), transparent 32%),
                linear-gradient(135deg, #f7fbe8 0%, #dff3c4 46%, #b7e4c7 100%);
            color: #1b4332;
            border: 1px solid rgba(27, 67, 50, 0.12);
            margin-bottom: 1.25rem;
            box-shadow: 0 18px 50px rgba(27, 67, 50, 0.08);
        }
        .metric-card {
            padding: 1rem;
            border-radius: 18px;
            background: #f8fbf6;
            border: 1px solid #d8e2d0;
            min-height: 120px;
        }
        .identity-grid {
            display: grid;
            grid-template-columns: repeat(2, minmax(0, 1fr));
            gap: 1rem;
            margin-top: 1rem;
        }
        .identity-card {
            padding: 1rem 1.1rem;
            border-radius: 18px;
            background: rgba(255, 255, 255, 0.7);
            border: 1px solid rgba(27, 67, 50, 0.12);
        }
        .identity-card h4 {
            margin-bottom: 0.35rem;
            color: #2d6a4f;
        }
        </style>
        """,
        unsafe_allow_html=True,
    )


@st.cache_resource
def get_cnn_assets():
    checkpoint = MODELS_DIR / "best_cnn.pt"
    model, class_names = load_cnn_model(checkpoint_path=checkpoint if checkpoint.exists() else None)
    return model, class_names, checkpoint.exists()


@st.cache_resource
def get_cnn_rnn_assets():
    checkpoint = MODELS_DIR / "best_cnn_rnn.pt"
    model, class_names = load_cnn_rnn_model(checkpoint_path=checkpoint if checkpoint.exists() else None)
    return model, class_names, checkpoint.exists()


def render_model_warning(model_ready: bool, checkpoint_name: str):
    if model_ready:
        st.success(f"Loaded trained checkpoint: `{checkpoint_name}`")
        return

    st.warning(
        f"The model file `{checkpoint_name}` is not currently available. "
        "Please train and save the corresponding model before using this section for prediction."
    )


def confidence_message(confidence: float) -> str:
    if confidence >= 0.85:
        return "High confidence prediction"
    if confidence >= 0.6:
        return "Moderate confidence prediction"
    return "Low confidence prediction. The image may be ambiguous or the model may need more training data."


def render_prediction_details(prediction: dict):
    label = prediction["label"]
    details = DISEASE_DETAILS.get(label, {"display_name": label, "summary": "No description available."})
    top_classes = sorted(prediction["probabilities"].items(), key=lambda item: item[1], reverse=True)[:3]

    st.success(f"Detected condition: {details['display_name']}")
    st.write(f"Confidence: {prediction['confidence']:.2%}")
    st.caption(confidence_message(prediction["confidence"]))
    st.write(details["summary"])

    probability_table = pd.DataFrame(top_classes, columns=["Condition", "Probability"])
    probability_table["Probability"] = probability_table["Probability"].map(lambda value: f"{value:.2%}")
    st.dataframe(probability_table, use_container_width=True, hide_index=True)


def render_home():
    st.markdown(
        f"""
        <div class="hero">
            <p style="letter-spacing: 0.18rem; text-transform: uppercase; font-size: 0.82rem; margin-bottom: 0.6rem;">
                Final Year Project
            </p>
            <h1>{PROJECT_TITLE}</h1>
            <p>
                {PROJECT_SUBTITLE}
            </p>
            <div class="identity-grid">
                <div class="identity-card">
                    <h4>Student</h4>
                    <p>{STUDENT_NAME}<br>{MATRIC_NUMBER}</p>
                </div>
                <div class="identity-card">
                    <h4>Supervisor</h4>
                    <p>{SUPERVISOR_NAME}</p>
                </div>
                <div class="identity-card">
                    <h4>Department</h4>
                    <p>{DEPARTMENT}<br>{FACULTY}</p>
                </div>
                <div class="identity-card">
                    <h4>Institution</h4>
                    <p>{UNIVERSITY}<br>Session: {SESSION}</p>
                </div>
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )

    col1, col2, col3 = st.columns(3)
    with col1:
        st.markdown('<div class="metric-card"><h3>CNN</h3><p>ResNet18 backbone learns spatial disease features from leaf images.</p></div>', unsafe_allow_html=True)
    with col2:
        st.markdown('<div class="metric-card"><h3>RNN</h3><p>GRU processes short frame sequences to stabilize predictions in live or uploaded video.</p></div>', unsafe_allow_html=True)
    with col3:
        st.markdown('<div class="metric-card"><h3>System</h3><p>Supports image upload, sequence-based video inference, and result presentation.</p></div>', unsafe_allow_html=True)

    st.subheader("Recommended class labels")
    st.write(", ".join(DEFAULT_CLASSES))

    st.subheader("Model design")
    st.markdown(
        """
        - `CNN image branch`: ResNet18 learns tomato leaf texture, lesion shape, and discoloration patterns.
        - `CNN + GRU sequence branch`: frame-level CNN embeddings are passed into a GRU for temporal smoothing.
        - `Deployment idea`: use the CNN for still-image diagnosis and the CNN+RNN model for video or webcam streams.
        """
    )

    st.subheader("Suggested workflow")
    st.markdown(
        """
        1. Prepare your tomato dataset in `data/processed/images/<class_name>/`.
        2. Train the CNN baseline and save the checkpoint in `models/`.
        3. Prepare frame sequences in `data/processed/sequences/<class_name>/<sequence_id>/`.
        4. Train the CNN+GRU model for sequence prediction.
        5. Use the Inference page to test images and videos.
        """
    )


def render_image_inference():
    st.subheader("Image Prediction with CNN")
    model, class_names, model_ready = get_cnn_assets()
    render_model_warning(model_ready, "best_cnn.pt")

    uploaded_image = st.file_uploader("Upload a tomato leaf image", type=["jpg", "jpeg", "png"], key="image-upload")
    camera_image = st.camera_input("Or capture a fresh leaf image")

    source = uploaded_image or camera_image
    if not source:
        st.info("Upload or capture an image to run the CNN model.")
        return

    image = Image.open(source).convert("RGB")
    st.image(image, caption="Input leaf image", use_container_width=True)

    prediction = predict_image(model, image, class_names)
    render_prediction_details(prediction)


def render_video_inference():
    st.subheader("Video Prediction with CNN + GRU")
    model, class_names, model_ready = get_cnn_rnn_assets()
    render_model_warning(model_ready, "best_cnn_rnn.pt")

    uploaded_video = st.file_uploader("Upload a short tomato leaf video", type=["mp4", "avi", "mov"], key="video-upload")
    if not uploaded_video:
        st.info(f"Upload a short video. The app will sample up to {SEQUENCE_LENGTH} frames for temporal inference.")
        return

    temp_dir = Path("outputs/temp")
    temp_dir.mkdir(parents=True, exist_ok=True)
    temp_path = temp_dir / uploaded_video.name
    temp_path.write_bytes(uploaded_video.read())

    st.video(str(temp_path))
    frames = sample_video_frames(temp_path)
    if not frames:
        st.error("No frames were extracted from the uploaded video.")
        return

    prediction = predict_video_sequence(model, frames, class_names)
    render_prediction_details(prediction)


def render_project_notes():
    st.subheader("Why CNN + RNN?")
    st.markdown(
        """
        - `CNN baseline`: best for single-image classification of tomato leaf diseases.
        - `CNN + GRU`: adds temporal reasoning across frame sequences for real-time or video analysis.
        - `Academic justification`: the RNN is used where sequential context matters, not forced onto static images.
        """
    )

    st.subheader("Expected checkpoints")
    st.code(
        "models/best_cnn.pt\nmodels/best_cnn_rnn.pt",
        language="text",
    )

    st.subheader("Training commands")
    st.code("python scripts/prepare_tomato_dataset.py --source-dir <raw-plantvillage-folder>", language="bash")
    st.code("python scripts/train_cnn_baseline.py --epochs 15 --batch-size 16", language="bash")
    st.code("python scripts/train_cnn_gru.py --epochs 12 --batch-size 4", language="bash")


def render_results():
    st.subheader("Evaluation Results")
    metrics_path = Path("outputs/baseline_evaluation/metrics.json")
    if not metrics_path.exists():
        st.info("Train the CNN baseline first to generate test metrics and plots.")
        return

    report = json.loads(metrics_path.read_text())
    metrics = report["metrics"]
    col1, col2, col3, col4 = st.columns(4)
    col1.metric("Accuracy", f"{metrics['accuracy']:.2%}")
    col2.metric("Precision", f"{metrics['precision']:.2%}")
    col3.metric("Recall", f"{metrics['recall']:.2%}")
    col4.metric("F1-score", f"{metrics['f1_score']:.2%}")

    curves_path = Path("outputs/baseline_evaluation/training_curves.png")
    matrix_path = Path("outputs/baseline_evaluation/confusion_matrix.png")
    if curves_path.exists():
        st.image(str(curves_path), caption="Training Curves", use_container_width=True)
    if matrix_path.exists():
        st.image(str(matrix_path), caption="Confusion Matrix", use_container_width=True)

    st.subheader("Classification Report")
    st.code(metrics["classification_report"], language="text")


def main():
    load_styles()
    st.sidebar.title("Navigation")
    page = st.sidebar.radio("Choose a page", ["Overview", "Image Inference", "Video Inference", "Results", "Project Notes"])

    if page == "Overview":
        render_home()
    elif page == "Image Inference":
        render_image_inference()
    elif page == "Video Inference":
        render_video_inference()
    elif page == "Results":
        render_results()
    else:
        render_project_notes()


if __name__ == "__main__":
    main()
