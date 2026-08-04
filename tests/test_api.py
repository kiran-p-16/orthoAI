import pytest
from fastapi.testclient import TestClient
from app.main import app
import io
from PIL import Image

def test_health_endpoint():
    with TestClient(app) as client:
        response = client.get("/api/health")
        assert response.status_code == 200
        json_data = response.json()
        assert json_data["status"] == "healthy"
        assert json_data["model_loaded"] is True

def test_predict_endpoint():
    img = Image.new('RGB', (224, 224), color=(128, 128, 128))
    img_byte_arr = io.BytesIO()
    img.save(img_byte_arr, format='PNG')
    img_byte_arr.seek(0)
    
    with TestClient(app) as client:
        response = client.post("/api/predict", files={"file": ("test.png", img_byte_arr, "image/png")})
        assert response.status_code == 200
        json_data = response.json()
        assert "prediction" in json_data
        assert "confidence" in json_data
        assert "probabilities" in json_data
        assert "heatmap_base64" in json_data
        assert "original_base64" in json_data

def test_predict_invalid_file():
    with TestClient(app) as client:
        response = client.post("/api/predict", files={"file": ("test.txt", b"Hello", "text/plain")})
        assert response.status_code != 200

def test_report_endpoint():
    img = Image.new('RGB', (224, 224), color=(128, 128, 128))
    img_byte_arr = io.BytesIO()
    img.save(img_byte_arr, format='PNG')
    img_byte_arr.seek(0)
    
    with TestClient(app) as client:
        response = client.post(
            "/api/generate-report",
            data={"patient_id": "123"},
            files={"file": ("test.png", img_byte_arr, "image/png")}
        )
        assert response.status_code == 200
        assert response.headers["content-type"] == "application/pdf"
