import pytest
from fastapi.testclient import TestClient
from app.main import app
import io
from PIL import Image

@pytest.fixture(scope="module")
def client():
    """Module-scoped test client to avoid loading the model multiple times."""
    with TestClient(app) as c:
        yield c

@pytest.fixture()
def dummy_image_bytes():
    """Generate a dummy PNG image as bytes."""
    img = Image.new('RGB', (224, 224), color=(128, 128, 128))
    buf = io.BytesIO()
    img.save(buf, format='PNG')
    buf.seek(0)
    return buf

@pytest.fixture()
def large_dummy_image_bytes():
    """Generate a non-224x224 dummy PNG image to test resize handling."""
    img = Image.new('RGB', (512, 768), color=(100, 150, 200))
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
