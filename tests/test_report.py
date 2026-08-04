import pytest
import os
from PIL import Image
from src.report_generator import generate_report

def test_report_generation(tmp_path):
    img_path = tmp_path / "dummy.png"
    Image.new('RGB', (224, 224), color=(128, 128, 128)).save(img_path)
    heatmap_path = tmp_path / "heatmap.png"
    Image.new('RGB', (224, 224), color=(255, 0, 0)).save(heatmap_path)
    
    pdf_path = tmp_path / "report.pdf"
    
    probs = {"Normal": 0.1, "Fracture": 0.8, "Osteoporosis": 0.05, "Bone_Cancer": 0.05}
    
    out_path = generate_report(
        patient_id="12345",
        prediction="Fracture",
        confidence=0.8,
        probabilities=probs,
        original_image_path=str(img_path),
        heatmap_image_path=str(heatmap_path),
        output_path=str(pdf_path)
    )
    
    assert pdf_path.exists()
    assert os.path.getsize(pdf_path) > 0

def test_report_with_all_classes(tmp_path):
    classes = ["Normal", "Fracture", "Osteoporosis", "Bone_Cancer"]
    img_path = tmp_path / "dummy.png"
    Image.new('RGB', (224, 224), color=(128, 128, 128)).save(img_path)
    
    probs = {"Normal": 0.25, "Fracture": 0.25, "Osteoporosis": 0.25, "Bone_Cancer": 0.25}
    
    for cls in classes:
        pdf_path = tmp_path / f"report_{cls}.pdf"
        generate_report(
            patient_id="12345",
            prediction=cls,
            confidence=0.25,
            probabilities=probs,
            original_image_path=str(img_path),
            heatmap_image_path=str(img_path),
            output_path=str(pdf_path)
        )
        assert pdf_path.exists()

def test_report_contains_content(tmp_path):
    img_path = tmp_path / "dummy.png"
    Image.new('RGB', (224, 224), color=(128, 128, 128)).save(img_path)
    pdf_path = tmp_path / "report_check.pdf"
    
    probs = {"Normal": 1.0, "Fracture": 0.0, "Osteoporosis": 0.0, "Bone_Cancer": 0.0}
    
    generate_report(
        patient_id="TEST",
        prediction="Normal",
        confidence=1.0,
        probabilities=probs,
        original_image_path=str(img_path),
        heatmap_image_path=str(img_path),
        output_path=str(pdf_path)
    )
    
    with open(pdf_path, "rb") as f:
        header = f.read(4)
    assert header == b"%PDF"
