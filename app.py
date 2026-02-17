import os
from io import BytesIO
from typing import Optional, Tuple

import numpy as np
import streamlit as st
import tensorflow as tf
from PIL import Image, ImageDraw, ImageOps, UnidentifiedImageError

try:
    import cv2
except ImportError:  # pragma: no cover
    cv2 = None


MODEL_PATH = "trained_cnn.keras"
CLASS_NAME_PRESETS = {
    
    "FER2013 Alphabetical": ["Angry", "Disgust", "Fear", "Happy", "Neutral", "Sad", "Surprise"],
}
IMAGE_SIZE = (48, 48)


def set_page_style() -> None:
    st.set_page_config(
        page_title="Facial Emotion Recognition",
        page_icon=":slightly_smiling_face:",
        layout="wide",
    )
    st.markdown(
        """
        <style>
            .stApp {
                background: radial-gradient(circle at 10% 20%, #f7fbff 0%, #eef3ff 45%, #e9f7f2 100%);
            }
            .block-container {
                padding-top: 1.6rem;
                padding-bottom: 1.2rem;
                max-width: 1100px;
            }
            .app-title {
                font-size: 2.2rem;
                font-weight: 700;
                color: #132238;
                margin-bottom: 0.3rem;
            }
            .app-subtitle {
                color: #38506e;
                font-size: 1rem;
                margin-bottom: 1.2rem;
            }
            .card {
                background: rgba(255, 255, 255, 0.88);
                border: 1px solid rgba(19, 34, 56, 0.12);
                border-radius: 16px;
                padding: 1rem 1.1rem;
                box-shadow: 0 10px 28px rgba(19, 34, 56, 0.08);
                margin-bottom: 1rem;
            }
            .result-badge {
                background: #132238;
                color: #ffffff;
                padding: 0.5rem 0.85rem;
                border-radius: 999px;
                display: inline-block;
                font-weight: 600;
            }
        </style>
        """,
        unsafe_allow_html=True,
    )


def init_session_state() -> None:
    if "model_ready" not in st.session_state:
        st.session_state.model_ready = False
    if "model_error" not in st.session_state:
        st.session_state.model_error = ""
    if "model_has_rescaling" not in st.session_state:
        st.session_state.model_has_rescaling = None


@st.cache_resource
def load_model(model_path: str) -> tf.keras.Model:
    if not os.path.exists(model_path):
        raise FileNotFoundError(f"Model not found: {model_path}")
    return tf.keras.models.load_model(model_path)


def model_has_internal_rescaling(model: tf.keras.Model) -> bool:
    for layer in model.layers[:6]:
        if isinstance(layer, tf.keras.layers.Rescaling):
            return True
    return False


@st.cache_resource
def load_face_detector():
    if cv2 is None:
        return None
    cascade_path = os.path.join(cv2.data.haarcascades, "haarcascade_frontalface_default.xml")
    detector = cv2.CascadeClassifier(cascade_path)
    if detector.empty():
        return None
    return detector


def read_pil_image(file_obj) -> Image.Image:
    image_bytes = file_obj.getvalue()
    if not image_bytes:
        raise ValueError("The provided file is empty.")
    image = Image.open(BytesIO(image_bytes))
    image = ImageOps.exif_transpose(image)
    return image.convert("RGB")


def center_square_crop(gray: np.ndarray) -> np.ndarray:
    h, w = gray.shape
    side = min(h, w)
    y0 = (h - side) // 2
    x0 = (w - side) // 2
    return gray[y0 : y0 + side, x0 : x0 + side]


def detect_largest_face(
    image_rgb: np.ndarray,
    allow_fallback_without_face: bool,
) -> Tuple[Optional[np.ndarray], Optional[Tuple[int, int, int, int]], bool, str]:
    gray = np.array(Image.fromarray(image_rgb).convert("L"))
    detector = load_face_detector()

    if detector is None or cv2 is None:
        if allow_fallback_without_face:
            return center_square_crop(gray), None, False, "OpenCV unavailable. Used center crop for prediction."
        return None, None, False, "OpenCV is not available. Install opencv-python for face detection."

    faces = detector.detectMultiScale(
        gray,
        scaleFactor=1.1,
        minNeighbors=5,
        minSize=(80, 80),
    )
    if len(faces) == 0:
        if allow_fallback_without_face:
            return center_square_crop(gray), None, False, "No face detected. Used center crop for prediction."
        return None, None, False, "No face detected. Use a closer, front-facing face photo."

    image_h, image_w = gray.shape
    valid_faces = []
    for x, y, w, h in faces:
        aspect = w / float(h)
        if 0.65 <= aspect <= 1.5:
            valid_faces.append((x, y, w, h))
    candidate_faces = valid_faces if valid_faces else faces
    x, y, w, h = max(candidate_faces, key=lambda box: box[2] * box[3])

    pad = int(0.18 * max(w, h))
    x1 = max(0, x - pad)
    y1 = max(0, y - pad)
    x2 = min(image_w, x + w + pad)
    y2 = min(image_h, y + h + pad)

    face_gray = gray[y1:y2, x1:x2]
    return face_gray, (x1, y1, x2 - x1, y2 - y1), True, ""


def enhance_grayscale_face(face_gray: np.ndarray) -> np.ndarray:
    face_uint8 = face_gray.astype(np.uint8)
    if cv2 is not None:
        clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
        return clahe.apply(face_uint8)
    return np.array(ImageOps.autocontrast(Image.fromarray(face_uint8)))


def resize_grayscale(face_gray: np.ndarray) -> np.ndarray:
    if cv2 is not None:
        return cv2.resize(face_gray, IMAGE_SIZE, interpolation=cv2.INTER_AREA)
    return np.array(Image.fromarray(face_gray).resize(IMAGE_SIZE, resample=Image.BILINEAR))


def preprocess_face(face_gray: np.ndarray, normalize_input: bool, apply_enhancement: bool):
    prepared = enhance_grayscale_face(face_gray) if apply_enhancement else face_gray
    resized = resize_grayscale(prepared)
    model_ready = resized.astype(np.float32)
    if normalize_input:
        model_ready /= 255.0
    with_channel = np.expand_dims(model_ready, axis=-1)
    with_batch = np.expand_dims(with_channel, axis=0)
    return with_batch, resized


def build_tta_faces(face_gray: np.ndarray) -> list:
    base = face_gray.astype(np.uint8)
    flip = np.fliplr(base)
    brighter = np.clip(base.astype(np.float32) * 1.08 + 6.0, 0, 255).astype(np.uint8)
    darker = np.clip(base.astype(np.float32) * 0.92 - 6.0, 0, 255).astype(np.uint8)
    return [base, flip, brighter, darker]


def run_prediction(
    model: tf.keras.Model,
    face_gray: np.ndarray,
    normalize_input: bool,
    class_names: list,
    use_tta: bool,
):
    variants = build_tta_faces(face_gray) if use_tta else [face_gray]
    probs_collection = []
    preview_resized = None

    for idx, variant in enumerate(variants):
        model_input, resized = preprocess_face(
            variant,
            normalize_input=normalize_input,
            apply_enhancement=use_tta,
        )
        probs = model.predict(model_input, verbose=0)[0]
        probs_collection.append(probs)
        if idx == 0:
            preview_resized = resized

    probs = np.mean(np.stack(probs_collection, axis=0), axis=0)
    if probs.shape[0] != len(class_names):
        raise ValueError(
            f"Model output has {probs.shape[0]} classes but class mapping has {len(class_names)} labels."
        )

    pred_idx = int(np.argmax(probs))
    pred_label = class_names[pred_idx]
    pred_conf = float(probs[pred_idx])
    return pred_label, pred_conf, probs, pred_idx, preview_resized


def annotate_image(image_rgb: np.ndarray, box: Optional[Tuple[int, int, int, int]]) -> np.ndarray:
    if box is None:
        return image_rgb
    x, y, w, h = box
    annotated = image_rgb.copy()
    if cv2 is not None:
        cv2.rectangle(annotated, (x, y), (x + w, y + h), (16, 185, 129), 2)
        return annotated
    pil_image = Image.fromarray(annotated)
    draw = ImageDraw.Draw(pil_image)
    draw.rectangle([(x, y), (x + w, y + h)], outline=(16, 185, 129), width=2)
    return np.array(pil_image)


def main() -> None:
    set_page_style()
    init_session_state()

    st.markdown('<div class="app-title">Facial Emotion Recognition</div>', unsafe_allow_html=True)
    st.markdown(
        '<div class="app-subtitle">Load model, then upload image or capture webcam snapshot for prediction.</div>',
        unsafe_allow_html=True,
    )

    preset_options = list(CLASS_NAME_PRESETS.keys())
    if not preset_options:
        st.error("No class label presets configured. Update CLASS_NAME_PRESETS in app.py.")
        st.stop()
    default_preset_index = 1 if len(preset_options) > 1 else 0
    class_preset_name = st.sidebar.selectbox(
        "Class Label Order",
        options=preset_options,
        index=default_preset_index,
        help="Pick the same label order used during training.",
    )
    class_names = CLASS_NAME_PRESETS[class_preset_name]
    show_debug = st.sidebar.checkbox("Show debug details", value=False)
    use_robust_inference = st.sidebar.checkbox(
        "Robust inference (TTA + contrast)",
        value=True,
        help="Averages multiple enhanced predictions to improve stability.",
    )
    allow_fallback_without_face = st.sidebar.checkbox(
        "Allow prediction without face detection",
        value=False,
        help="If disabled, app predicts only when a face is detected.",
    )

    st.sidebar.markdown("### Model Check")
    st.sidebar.write(f"Model path: `{MODEL_PATH}`")
    st.sidebar.write(f"Model loaded: {'Yes' if st.session_state.model_ready else 'No'}")
    if st.session_state.model_has_rescaling is not None:
        st.sidebar.write(
            f"Internal Rescaling layer: {'Yes' if st.session_state.model_has_rescaling else 'No'}"
        )

    source = st.radio(
        "Select input source",
        ["Upload Image", "Webcam Capture"],
        horizontal=True,
    )

    input_file = None
    if source == "Upload Image":
        input_file = st.file_uploader(
            "Upload a face image",
            type=["jpg", "jpeg", "png", "bmp", "webp"],
            help="Supported formats: jpg, jpeg, png, bmp, webp",
        )
    else:
        input_file = st.camera_input("Capture image")

    image_rgb = None
    left_col, right_col = st.columns([1.05, 1], gap="large")

    with left_col:
        st.markdown('<div class="card">', unsafe_allow_html=True)
        st.subheader("Model")
        st.write(f"Current model: `{MODEL_PATH}`")
        if st.button("Load Model", use_container_width=True):
            try:
                model = load_model(MODEL_PATH)
                st.session_state.model_ready = True
                st.session_state.model_error = ""
                st.session_state.model_has_rescaling = model_has_internal_rescaling(model)
                st.success("Model loaded successfully.")
            except Exception as exc:
                st.session_state.model_ready = False
                st.session_state.model_has_rescaling = None
                st.session_state.model_error = str(exc)
                st.error(f"Failed to load model: {exc}")
        if st.session_state.model_ready:
            st.info("Model is ready. Provide an image to run prediction.")
        elif st.session_state.model_error:
            st.error(f"Model error: {st.session_state.model_error}")
        else:
            st.warning("Click 'Load Model' first.")
        st.markdown("</div>", unsafe_allow_html=True)

        st.markdown('<div class="card">', unsafe_allow_html=True)
        st.subheader("Input Image")
        if input_file is None:
            st.info("Upload image or capture webcam snapshot.")
        else:
            try:
                pil_image = read_pil_image(input_file)
                image_rgb = np.array(pil_image)
                st.image(image_rgb, caption="Original Image", use_container_width=True)
            except UnidentifiedImageError:
                st.error("Invalid image file. Please provide a valid image.")
            except Exception as exc:
                st.error(f"Failed to read image: {exc}")
        st.markdown("</div>", unsafe_allow_html=True)

    with right_col:
        st.markdown('<div class="card">', unsafe_allow_html=True)
        st.subheader("Prediction")

        if not st.session_state.model_ready:
            st.warning("Load the model from the left panel.")
            st.markdown("</div>", unsafe_allow_html=True)
            return
        if image_rgb is None:
            st.info("Prediction will appear after image input.")
            st.markdown("</div>", unsafe_allow_html=True)
            return

        try:
            model = load_model(MODEL_PATH)
            normalize_input = not bool(st.session_state.model_has_rescaling)
            with st.spinner("Running inference..."):
                face_gray, face_box, used_face_detection, detection_note = detect_largest_face(
                    image_rgb,
                    allow_fallback_without_face=allow_fallback_without_face,
                )
                if face_gray is None:
                    st.error(detection_note)
                    st.markdown("</div>", unsafe_allow_html=True)
                    return
                pred_label, pred_conf, probs, pred_idx, resized_face = run_prediction(
                    model=model,
                    face_gray=face_gray,
                    normalize_input=normalize_input,
                    class_names=class_names,
                    use_tta=use_robust_inference,
                )

            if used_face_detection:
                annotated = annotate_image(image_rgb, face_box)
                st.image(annotated, caption="Detected Face", use_container_width=True)
            else:
                st.warning(detection_note)
                st.image(image_rgb, caption="Image Used for Prediction", use_container_width=True)

            st.markdown(f'<div class="result-badge">Predicted: {pred_label}</div>', unsafe_allow_html=True)
            st.write(f"Confidence: **{pred_conf * 100:.2f}%**")
            if pred_conf < 0.40:
                st.warning("Low confidence prediction. Use a close, front-facing face image with good light.")

            st.markdown("**Class Confidence Scores**")
            sorted_scores = sorted(zip(class_names, probs), key=lambda x: x[1], reverse=True)
            for emotion, score in sorted_scores:
                st.write(f"{emotion}: {score * 100:.2f}%")
                st.progress(float(score))

            if show_debug:
                st.markdown("**Debug**")
                st.write(f"Predicted class index: `{pred_idx}`")
                st.write(
                    f"Model input normalized by app: {'Yes' if normalize_input else 'No'} "
                    f"(model internal rescaling: {'No' if normalize_input else 'Yes'})"
                )
                st.image(resized_face, caption="48x48 grayscale model input", clamp=True)
                st.code(np.array2string(probs, precision=4, separator=", "), language="text")

        except Exception as exc:
            st.error(f"Prediction failed: {exc}")
        st.markdown("</div>", unsafe_allow_html=True)


if __name__ == "__main__":
    main()
