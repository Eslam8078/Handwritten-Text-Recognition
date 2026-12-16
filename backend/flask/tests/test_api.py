"""Tests for the handwriting-recognition Flask API.

Run from this folder (backend/flask):

    python -m pytest -q

The TensorFlow model itself is not exercised here: the checkpoint is a TF1
graph and loading it needs the full tensorflow wheel. Everything around the
model is real - the Flask routes, the OpenCV preprocessing, the SymSpell
post-correction and the error handling - with only HTRModel replaced by a
stub that returns a fixed prediction.
"""

import io
import sys
import types
from pathlib import Path

import numpy as np
import pytest

FLASK_DIR = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(FLASK_DIR))


# --- stub the heavy model before htr_module imports it ---------------------
fake_model_module = types.ModuleType("model.model")


class _StubHTRModel:
    """Stands in for the TF model: always 'reads' the same sentence."""

    last_instance = None

    def __init__(self, char_list, decoder_type=1, must_restore=True, dump=False):
        self.char_list = char_list
        _StubHTRModel.last_instance = self

    def infer_batch(self, batch, with_probabilities=True):
        return ["hello world"], [0.93]


fake_model_module.HTRModel = _StubHTRModel
sys.modules["model.model"] = fake_model_module

import htr_module  # noqa: E402  (must come after the stub is installed)
import app as api  # noqa: E402


@pytest.fixture()
def client():
    api.app.config.update(TESTING=True)
    with api.app.test_client() as test_client:
        yield test_client


@pytest.fixture(autouse=True)
def run_from_flask_dir(monkeypatch):
    """The app reads its char list with a path relative to this folder."""
    monkeypatch.chdir(FLASK_DIR)


def png_bytes(width=200, height=60):
    """A real PNG, encoded exactly as the browser would send one."""
    import cv2

    image = np.full((height, width), 255, dtype=np.uint8)
    cv2.putText(image, "hello", (10, 45), cv2.FONT_HERSHEY_SIMPLEX, 1.0, 0, 2)
    ok, buffer = cv2.imencode(".png", image)
    assert ok
    return buffer.tobytes()


# ---------------------------------------------------------------------------
# the /convert endpoint
# ---------------------------------------------------------------------------


def test_convert_returns_recognised_text_and_confidence(client):
    response = client.post(
        "/convert",
        data={"image": (io.BytesIO(png_bytes()), "handwriting.png")},
        content_type="multipart/form-data",
    )

    assert response.status_code == 200
    body = response.get_json()
    assert body["message"] == "Image processed successfully"
    assert body["text"] == "hello world", "the API must answer with text, not a list of lines"
    assert body["confidence"] == "0.93"
    assert isinstance(body["correction"], str)


def test_convert_rejects_a_request_with_no_file(client):
    response = client.post("/convert", data={}, content_type="multipart/form-data")

    assert response.status_code == 400
    assert "error" in response.get_json()


def test_convert_passes_the_character_list_to_the_model(client):
    client.post(
        "/convert",
        data={"image": (io.BytesIO(png_bytes()), "handwriting.png")},
        content_type="multipart/form-data",
    )

    char_list = _StubHTRModel.last_instance.char_list
    assert "A" in char_list and "z" in char_list and "7" in char_list


def test_convert_allows_the_configured_frontend_origin(client):
    response = client.post(
        "/convert",
        data={"image": (io.BytesIO(png_bytes()), "handwriting.png")},
        content_type="multipart/form-data",
        headers={"Origin": "http://localhost:3000"},
    )

    assert response.headers.get("Access-Control-Allow-Origin") == "http://localhost:3000"


# ---------------------------------------------------------------------------
# preprocessing
# ---------------------------------------------------------------------------


def test_preprocess_image_produces_the_height_the_model_expects():
    processed = htr_module.preprocess_image(io.BytesIO(png_bytes()))

    assert isinstance(processed, np.ndarray)
    assert processed.ndim == 2, "the model takes a single grayscale channel"
    # The preprocessor transposes, so the line height lands on axis 1.
    assert processed.shape[1] == 32, "the model is trained on 32px-high lines"
    assert processed.shape[0] > 0


def test_preprocess_image_keeps_a_wide_line_wider_than_a_narrow_one():
    narrow = htr_module.preprocess_image(io.BytesIO(png_bytes(width=120)))
    wide = htr_module.preprocess_image(io.BytesIO(png_bytes(width=600)))

    assert wide.shape[0] > narrow.shape[0], "dynamic width must follow the text length"


def test_preprocess_image_survives_bytes_that_are_not_an_image():
    processed = htr_module.preprocess_image(io.BytesIO(b"this is not an image"))

    assert isinstance(processed, np.ndarray)
    assert processed.shape[1] == 32, "a broken upload still reaches the model in the right shape"


# ---------------------------------------------------------------------------
# character list
# ---------------------------------------------------------------------------


def test_char_list_matches_the_trained_alphabet():
    chars = htr_module.char_list_from_file()

    assert " " in chars
    assert "a" in chars and "A" in chars
    assert "0" in chars and "9" in chars
    assert len(chars) == len(set(chars)), "the alphabet must not repeat a character"
