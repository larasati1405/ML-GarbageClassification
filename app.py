from __future__ import annotations

import base64
import io
import json
import os
import threading
import time
from collections import deque
from pathlib import Path
from typing import Any

import av
import numpy as np
import streamlit as st
from PIL import Image, ImageDraw, ImageOps
from streamlit_webrtc import (
    RTCConfiguration,
    VideoProcessorBase,
    WebRtcMode,
    webrtc_streamer,
)

try:
    import cv2
except ModuleNotFoundError:
    cv2 = None

try:
    from tensorflow.lite.python.interpreter import Interpreter
except ModuleNotFoundError:
    from tflite_runtime.interpreter import Interpreter


ROOT_DIR = Path(__file__).resolve().parent
MODEL_10_PATH = Path(
    os.environ.get(
        "MODEL_10_PATH",
        ROOT_DIR / "models" / "garbage_classifier_10_fp16.tflite",
    )
)
LABELS_10_PATH = Path(
    os.environ.get(
        "LABELS_10_PATH",
        ROOT_DIR / "models" / "labels_10.json",
    )
)
MAPPING_PATH = Path(
    os.environ.get(
        "MAPPING_10_TO_5_PATH",
        ROOT_DIR / "configs" / "class_mapping_10_to_5.json",
    )
)
SR_MODEL_DIR = ROOT_DIR / "models" / "sr"
INPUT_SIZE = (224, 224)
CHOSEN_SR = {2: "fsrcnn", 3: "fsrcnn", 4: "espcn"}
SR_CACHE: dict[tuple[str, int], Any] = {}

SUGGESTIONS = {
    "organik": "Masukkan ke tempat sampah organik atau kompos.",
    "B3": "Pisahkan dan serahkan ke titik pengumpulan limbah B3.",
    "anorganik_daur_ulang": (
        "Cuci ringkas, keringkan, lalu masukkan ke tempat sampah daur ulang."
    ),
    "anorganik_lainnya": (
        "Jika masih layak pakai, donasikan. Jika tidak, masukkan ke residu."
    ),
    "residu": "Masukkan ke tempat sampah residu.",
}


def load_json(path: Path) -> dict[str, Any]:
    with path.open("r", encoding="utf-8") as file:
        return json.load(file)


def load_labels(path: Path, expected_count: int) -> list[str]:
    labels = load_json(path).get("class_order")
    if not isinstance(labels, list) or len(labels) != expected_count:
        raise ValueError(
            f"{path} harus memiliki class_order dengan {expected_count} label."
        )
    return labels


def load_mapping() -> dict[str, Any]:
    mapping = load_json(MAPPING_PATH)
    required = {"class_mapping", "category_order", "category_display_names"}
    missing = required - set(mapping)
    if missing:
        raise ValueError(f"{MAPPING_PATH} tidak memiliki: {sorted(missing)}")
    category_order = mapping["category_order"]
    categories = set(mapping["class_mapping"].values())
    if set(category_order) != categories:
        raise ValueError("category_order tidak cocok dengan class_mapping.")
    if set(category_order) != set(mapping["category_display_names"]):
        raise ValueError(
            "category_display_names tidak mencakup seluruh category_order."
        )
    return mapping


@st.cache_resource(show_spinner=False)
def load_model_assets() -> tuple[
    Interpreter,
    list[str],
    dict[str, Any],
    dict[str, str],
    str,
]:
    if not MODEL_10_PATH.exists():
        raise FileNotFoundError(
            f"Model TFLite 10-kelas tidak ditemukan: {MODEL_10_PATH}"
        )

    labels = load_labels(LABELS_10_PATH, expected_count=10)
    mapping = load_mapping()
    class_mapping = mapping["class_mapping"]
    if set(class_mapping) != set(labels):
        raise ValueError("Pemetaan kelas tidak mencakup seluruh label model.")

    interpreter = Interpreter(model_path=str(MODEL_10_PATH))
    interpreter.allocate_tensors()
    return interpreter, labels, mapping, class_mapping, "10"


def get_sr(method: str, scale: int) -> Any:
    if cv2 is None:
        raise RuntimeError("opencv-contrib-python-headless belum tersedia.")
    cache_key = (method, scale)
    if cache_key not in SR_CACHE:
        model_path = SR_MODEL_DIR / f"{method.upper()}_x{scale}.pb"
        if not model_path.exists():
            raise FileNotFoundError(f"Model SR tidak ditemukan: {model_path}")
        sr = cv2.dnn_superres.DnnSuperResImpl_create()
        sr.readModel(str(model_path))
        sr.setModel(method, scale)
        SR_CACHE[cache_key] = sr
    return SR_CACHE[cache_key]


def enhance_image(image: Image.Image) -> tuple[Image.Image, bool]:
    short_side = min(image.size)
    if short_side >= INPUT_SIZE[0]:
        return image, False
    if cv2 is None:
        return image, False

    scale = next(
        (item for item in (2, 3, 4) if short_side * item >= INPUT_SIZE[0]),
        4,
    )
    method = CHOSEN_SR.get(scale)
    if method is None:
        return image, False

    rgb = np.asarray(image.convert("RGB"), dtype=np.uint8)
    bgr = cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)
    output = get_sr(method, scale).upsample(bgr)
    output_rgb = cv2.cvtColor(output, cv2.COLOR_BGR2RGB)
    return Image.fromarray(output_rgb), True


def prepare_image(
    image: Image.Image,
    use_sr: bool,
) -> tuple[np.ndarray, bool]:
    enhanced, sr_used = enhance_image(image) if use_sr else (image, False)
    padded = ImageOps.pad(
        enhanced.convert("RGB"),
        INPUT_SIZE,
        method=Image.Resampling.LANCZOS,
        color=(255, 255, 255),
    )
    return np.asarray(padded, dtype=np.float32), sr_used


def dequantize(array: np.ndarray, quantization: tuple[float, int]) -> np.ndarray:
    scale, zero_point = quantization
    return (array.astype(np.float32) - float(zero_point)) * float(scale)


def softmax(values: np.ndarray) -> np.ndarray:
    values = values.astype(np.float32)
    values -= np.max(values)
    exp_values = np.exp(values)
    return exp_values / np.sum(exp_values)


def predict_probabilities(
    interpreter: Interpreter,
    image_array: np.ndarray,
) -> np.ndarray:
    input_details = interpreter.get_input_details()[0]
    output_details = interpreter.get_output_details()[0]
    input_dtype = input_details["dtype"]

    if input_dtype == np.uint8:
        scale, zero_point = input_details["quantization"]
        input_tensor = np.clip(
            image_array / float(scale) + float(zero_point),
            0,
            255,
        ).astype(np.uint8)
    elif input_dtype == np.int8:
        scale, zero_point = input_details["quantization"]
        input_tensor = np.clip(
            image_array / float(scale) + float(zero_point),
            -128,
            127,
        ).astype(np.int8)
    else:
        input_tensor = image_array.astype(input_dtype)

    interpreter.set_tensor(input_details["index"], input_tensor[np.newaxis, ...])
    interpreter.invoke()
    output = interpreter.get_tensor(output_details["index"])[0]

    if output_details["dtype"] in (np.uint8, np.int8):
        output = dequantize(output, output_details["quantization"])
    output = output.astype(np.float32)
    if np.allclose(output.sum(), 1.0, atol=1e-3):
        return output
    return softmax(output)


def create_result(
    probabilities: np.ndarray,
    labels: list[str],
    class_mapping: dict[str, str],
) -> dict[str, Any]:
    if probabilities.shape[0] != len(labels):
        raise ValueError(
            "Jumlah output model tidak cocok dengan labels: "
            f"{probabilities.shape[0]} != {len(labels)}"
        )

    top_index = int(np.argmax(probabilities))
    source_label = labels[top_index]
    category = class_mapping.get(source_label)
    if category is None:
        raise ValueError(f"Label sumber tidak dipetakan: {source_label}")

    category_confidence = sum(
        float(probability)
        for label, probability in zip(labels, probabilities)
        if class_mapping.get(label) == category
    )
    return {
        "category": category,
        "source_label": source_label,
        "category_confidence": category_confidence,
        "source_confidence": float(probabilities[top_index]),
        "source_probabilities": probabilities,
        "source_labels": labels,
        "sr_used": False,
    }


def aggregate_category_probabilities(
    probabilities: np.ndarray,
    labels: list[str],
    class_mapping: dict[str, str],
    category_order: list[str],
) -> dict[str, float]:
    category_probabilities = {category: 0.0 for category in category_order}
    for label, probability in zip(labels, probabilities):
        category = class_mapping.get(label)
        if category is None:
            raise ValueError(f"Label sumber tidak dipetakan: {label}")
        category_probabilities[category] += float(probability)
    return category_probabilities


def classify_image(
    image: Image.Image,
    interpreter: Interpreter,
    labels: list[str],
    class_mapping: dict[str, str],
    use_sr: bool,
) -> dict[str, Any]:
    input_details = interpreter.get_input_details()[0]
    input_shape = input_details["shape"]
    if (
        len(input_shape) != 4
        or int(input_shape[1]) != 224
        or int(input_shape[2]) != 224
        or int(input_shape[3]) != 3
    ):
        raise ValueError("Model harus menerima input 224x224x3.")

    image_array, sr_used = prepare_image(image, use_sr)
    probabilities = predict_probabilities(interpreter, image_array)
    result = create_result(probabilities, labels, class_mapping)
    result["sr_used"] = sr_used
    return result


def format_percentage(probability: float) -> str:
    percentage = probability * 100
    if percentage >= 1:
        return f"{percentage:.2f}%"
    if percentage >= 0.1:
        return f"{percentage:.3f}%"
    return f"{percentage:.4f}%"


def render_image(image_bytes: bytes, mime_type: str) -> None:
    encoded = base64.b64encode(image_bytes).decode("ascii")
    st.markdown(
        (
            '<img src="data:{mime_type};base64,{encoded}" '
            'style="max-width:100%;height:auto;border-radius:8px;" '
            'alt="Foto sampah">'
        ).format(mime_type=mime_type, encoded=encoded),
        unsafe_allow_html=True,
    )


def render_result(
    result: dict[str, Any],
    threshold: float,
    mapping: dict[str, Any],
    fps: float | None = None,
) -> None:
    category = result["category"]
    source_label = result["source_label"]
    category_confidence = result["category_confidence"]
    display_name = mapping["category_display_names"][category]
    color = mapping.get("category_colors", {}).get(category, "#ffffff")

    if fps is not None:
        st.metric("FPS", f"{fps:.1f}")

    st.markdown(
        (
            '<div style="font-size:2.4rem;font-weight:800;color:{color};'
            'line-height:1.15;margin-top:0.5rem;">'
            "{name} ({category_confidence})"
            "</div>"
        ).format(
            color=color,
            name=display_name,
            category_confidence=format_percentage(category_confidence),
        ),
        unsafe_allow_html=True,
    )
    st.markdown(
        (
            '<div style="font-size:1.05rem;color:#9aa0a6;margin-top:0.35rem;">'
            "Terdeteksi sebagai: "
            f"<b>{source_label}</b>"
            "</div>"
        ),
        unsafe_allow_html=True,
    )

    if category_confidence < threshold:
        st.warning(
            "Hasil kurang yakin. Dekatkan objek, perbaiki pencahayaan, "
            "atau coba foto lain."
        )
    else:
        st.success(SUGGESTIONS[category])

    if result.get("sr_used"):
        st.caption("Super-resolution aktif untuk gambar berukuran kecil.")

    category_probabilities = aggregate_category_probabilities(
        result["source_probabilities"],
        result["source_labels"],
        mapping["class_mapping"],
        mapping["category_order"],
    )
    ordered_categories = sorted(
        category_probabilities,
        key=category_probabilities.get,
        reverse=True,
    )
    st.markdown("**5 kategori (probabilitas)**")
    rows = [
        {
            "Kategori": mapping["category_display_names"][category],
            "Probabilitas": format_percentage(
                category_probabilities[category]
            ),
        }
        for category in ordered_categories
    ]
    st.table(rows)


class ResultStore:
    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._result: dict[str, Any] | None = None
        self._fps = 0.0

    def update(self, result: dict[str, Any], fps: float) -> None:
        with self._lock:
            self._result = result
            self._fps = fps

    def get(self) -> tuple[dict[str, Any] | None, float]:
        with self._lock:
            return self._result, self._fps


class GarbageVideoProcessor(VideoProcessorBase):
    def __init__(
        self,
        interpreter: Interpreter,
        labels: list[str],
        class_mapping: dict[str, str],
        mapping: dict[str, Any],
        store: ResultStore,
        smoothing: float,
    ) -> None:
        self.interpreter = interpreter
        self.labels = labels
        self.class_mapping = class_mapping
        self.mapping = mapping
        self.store = store
        self.smoothing = smoothing
        self.probability_history: deque[np.ndarray] = deque(maxlen=5)
        self.last_time = time.perf_counter()

    def recv(self, frame: av.VideoFrame) -> av.VideoFrame:
        rgb = frame.to_ndarray(format="rgb24")
        image = Image.fromarray(rgb)
        result = classify_image(
            image,
            self.interpreter,
            self.labels,
            self.class_mapping,
            use_sr=False,
        )
        probabilities = result["source_probabilities"]
        self.probability_history.append(probabilities)
        smoothed = np.mean(np.stack(self.probability_history), axis=0)
        smoothed = (
            self.smoothing * smoothed
            + (1.0 - self.smoothing) * probabilities
        )
        smoothed /= np.sum(smoothed)
        result = create_result(
            smoothed,
            self.labels,
            self.class_mapping,
        )

        now = time.perf_counter()
        fps = 1.0 / max(now - self.last_time, 1e-6)
        self.last_time = now
        self.store.update(result, fps)

        display_name = self.mapping["category_display_names"][result["category"]]
        confidence = format_percentage(result["category_confidence"])
        overlay = Image.fromarray(rgb)
        draw = ImageDraw.Draw(overlay)
        draw.rectangle((10, 10, 410, 72), fill=(0, 0, 0))
        draw.text(
            (20, 20),
            f"{display_name} | {confidence}",
            fill=(255, 255, 255),
        )
        draw.text(
            (20, 44),
            f"FPS {fps:.1f}",
            fill=(255, 255, 255),
        )
        return av.VideoFrame.from_ndarray(
            np.asarray(overlay),
            format="rgb24",
        )


@st.fragment(run_every=0.5)
def render_live_result(
    store: ResultStore,
    threshold: float,
    mapping: dict[str, Any],
) -> None:
    result, fps = store.get()
    if result is None:
        st.info("Menunggu frame kamera...")
        return
    render_result(result, threshold, mapping, fps=fps)


def main() -> None:
    st.set_page_config(
        page_title="Klasifikasi Jenis Sampah",
        page_icon="♻",
        layout="wide",
    )
    st.title("Klasifikasi Jenis Sampah")

    try:
        interpreter, labels, mapping, class_mapping, mode = load_model_assets()
    except (FileNotFoundError, RuntimeError, ValueError) as error:
        st.error(str(error))
        return

    threshold = st.sidebar.slider(
        "Ambang keyakinan",
        min_value=0.50,
        max_value=0.95,
        value=0.60,
        step=0.05,
        help="Hasil dianggap kurang yakin jika confidence di bawah ambang.",
    )
    smoothing = st.sidebar.slider(
        "Smoothing real-time",
        min_value=0.10,
        max_value=0.90,
        value=0.70,
        step=0.05,
        help="Nilai lebih tinggi memberi bobot lebih besar pada frame lama.",
    )
    use_sr = st.sidebar.checkbox(
        "Gunakan SR untuk foto kecil",
        value=True,
    )
    if use_sr and cv2 is None:
        st.sidebar.warning(
            "opencv-contrib-python-headless belum terpasang; SR dinonaktifkan."
        )

    mode_source = st.radio(
        "Pilih sumber gambar",
        ["Unggah foto", "Kamera", "Kamera real-time"],
        horizontal=True,
    )

    if mode_source == "Kamera real-time":
        store = st.session_state.get("live_store")
        if not isinstance(store, ResultStore):
            store = ResultStore()
            st.session_state["live_store"] = store

        rtc_configuration = RTCConfiguration(
            {"iceServers": [{"urls": ["stun:stun.l.google.com:19302"]}]}
        )
        webrtc_streamer(
            key="garbage-live",
            mode=WebRtcMode.SENDRECV,
            rtc_configuration=rtc_configuration,
            media_stream_constraints={"video": True, "audio": False},
            video_processor_factory=lambda: GarbageVideoProcessor(
                interpreter,
                labels,
                class_mapping,
                mapping,
                store,
                smoothing,
            ),
            async_processing=True,
        )
        render_live_result(store, threshold, mapping)
        return

    image_bytes = None
    mime_type = "image/jpeg"
    if mode_source == "Unggah foto":
        uploaded = st.file_uploader(
            "Pilih foto sampah",
            type=["jpg", "jpeg", "png", "webp"],
        )
        if uploaded is not None:
            image_bytes = uploaded.getvalue()
            mime_type = uploaded.type or mime_type
    else:
        camera_image = st.camera_input("Ambil foto sampah")
        if camera_image is not None:
            image_bytes = camera_image.getvalue()

    if image_bytes is None:
        st.info("Pilih atau ambil foto untuk melihat hasil klasifikasi.")
        return

    render_image(image_bytes, mime_type)
    image = Image.open(io.BytesIO(image_bytes)).convert("RGB")
    image.load()

    with st.spinner("Menganalisis gambar..."):
        result = classify_image(
            image,
            interpreter,
            labels,
            class_mapping,
            use_sr=use_sr,
        )
    render_result(result, threshold, mapping)


if __name__ == "__main__":
    main()
