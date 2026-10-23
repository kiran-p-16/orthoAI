import pytest
from fastapi.testclient import TestClient
from app.main import app
import io
from PIL import Image
import numpy as np

@pytest.fixture(scope="module")
def client():
    """Module-scoped test client to avoid loading the model multiple times."""
    with TestClient(app) as c:
        yield c

@pytest.fixture()
def dummy_image_bytes():
    """Generate a dummy grayscale radiograph-like PNG image as bytes."""
    arr = np.zeros((224, 224), dtype=np.uint8)
    arr[40:180, 70:150] = 160
    arr[60:160, 90:130] = 230
    arr[20:200, 40:180] = np.clip(arr[20:200, 40:180] + 40, 0, 255)
    img = Image.fromarray(arr).convert('RGB')
    buf = io.BytesIO()
    img.save(buf, format='PNG')
    buf.seek(0)
    return buf

@pytest.fixture()
def large_dummy_image_bytes():
    """Generate a non-224x224 dummy grayscale radiograph-like PNG image."""
    arr = np.zeros((768, 512), dtype=np.uint8)
    arr[150:600, 180:330] = 160
    arr[200:550, 220:290] = 230
    arr[100:680, 100:410] = np.clip(arr[100:680, 100:410] + 40, 0, 255)
    img = Image.fromarray(arr).convert('RGB')
    buf = io.BytesIO()
    img.save(buf, format='PNG')
    buf.seek(0)
    return buf

def test_health_endpoint(client):
    response = client.get("/api/health")
    assert response.status_code == 200
    json_data = response.json()
    assert json_data["status"] == "healthy"
    assert json_data["model_loaded"] is True

def test_predict_endpoint(client, dummy_image_bytes):
    response = client.post("/api/predict", files={"file": ("test.png", dummy_image_bytes, "image/png")})
    assert response.status_code == 200
    json_data = response.json()
    assert "prediction" in json_data
    assert "confidence" in json_data
    assert "probabilities" in json_data
    assert "heatmap_base64" in json_data
    assert "original_base64" in json_data
    assert "clinical_insights" in json_data
    assert "observations" in json_data["clinical_insights"]
    assert "next_steps" in json_data["clinical_insights"]
    assert "doctor_questions" in json_data["clinical_insights"]

def test_predict_with_large_image(client, large_dummy_image_bytes):
    """Test prediction with non-224x224 image to verify heatmap resize fix."""
    response = client.post("/api/predict", files={"file": ("large.png", large_dummy_image_bytes, "image/png")})
    assert response.status_code == 200
    json_data = response.json()
    assert "prediction" in json_data
    assert "heatmap_base64" in json_data
    assert json_data["heatmap_base64"].startswith("data:image/png;base64,")

def test_predict_invalid_file(client):
    response = client.post("/api/predict", files={"file": ("test.txt", b"Hello", "text/plain")})
    assert response.status_code == 400

def test_report_endpoint(client, dummy_image_bytes):
    response = client.post(
        "/api/generate-report",
        data={"patient_id": "TEST-123"},
        files={"file": ("test.png", dummy_image_bytes, "image/png")}
    )
    assert response.status_code == 200
    assert response.headers["content-type"] == "application/pdf"

def test_report_with_large_image(client, large_dummy_image_bytes):
    """Test report generation with non-224x224 image."""
    response = client.post(
        "/api/generate-report",
        data={"patient_id": "LARGE-001"},
        files={"file": ("large.png", large_dummy_image_bytes, "image/png")}
    )
    assert response.status_code == 200
    assert response.headers["content-type"] == "application/pdf"

def test_frontend_endpoint(client):
    response = client.get("/")
    assert response.status_code == 200
    assert "OrthoAI" in response.text


def test_chat_endpoint_general(client):
    response = client.post("/api/chat", json={"message": "What is OrthoAI and how do I use it?"})
    assert response.status_code == 200
    data = response.json()
    assert "response" in data
    assert "suggestions" in data
    assert len(data["suggestions"]) > 0


def test_chat_endpoint_with_diagnostic_context(client):
    context = {
        "prediction": "Fracture",
        "confidence": 0.94,
        "probabilities": {"Normal": 0.02, "Fracture": 0.94, "Osteoporosis": 0.03, "Bone_Cancer": 0.01},
        "is_valid_xray": True
    }
    response = client.post("/api/chat", json={"message": "What does my diagnosis mean?", "context": context})
    assert response.status_code == 200
    data = response.json()
    assert "Fracture" in data["response"]
    assert "suggestions" in data


def test_guide_endpoint(client):
    response = client.get("/api/guide")
    assert response.status_code == 200
    data = response.json()
    assert "guide" in data
    assert "default_suggestions" in data


def test_predict_with_non_xray_color_image(client):
    """Test that colorful / non-Xray image triggers is_valid_xray=False warning."""
    # Create a high-saturation colorful image (definitely not an X-ray)
    color_img = Image.new('RGB', (224, 224), color=(255, 30, 30))
    buf = io.BytesIO()
    color_img.save(buf, format='PNG')
    buf.seek(0)

    response = client.post("/api/predict", files={"file": ("color_photo.png", buf, "image/png")})
    assert response.status_code == 200
    data = response.json()
    assert data["is_valid_xray"] is False
    assert data["xray_warning"] is not None
    assert "Non-Radiographic" in data["xray_warning"]
    assert data["prediction"] is None
    assert data["heatmap_base64"] is None
