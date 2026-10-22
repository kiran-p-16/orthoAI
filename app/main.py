import os
os.environ["NO_ALBUMENTATIONS_UPDATE"] = "1"

from contextlib import asynccontextmanager
from fastapi import FastAPI, UploadFile, File, Form, HTTPException, Response
from fastapi.responses import FileResponse, HTMLResponse
from fastapi.middleware.cors import CORSMiddleware
from starlette.concurrency import run_in_threadpool
from starlette.background import BackgroundTasks
import base64
import io
import uuid
import tempfile
from PIL import Image
from pathlib import Path
from typing import Optional, Dict, Any
from pydantic import BaseModel
import cv2
import torch

from src.model import OrthoAIModel, load_model
from src.explainability import GradCAMExplainer
from src.report_generator import generate_report
from src.chatbot import chatbot, verify_xray_image
from src import CLASS_NAMES

def get_device() -> torch.device:
    """Detect and return the appropriate PyTorch device."""
    if torch.cuda.is_available():
        return torch.device("cuda")
    elif torch.backends.mps.is_available():
        return torch.device("mps")
    else:
        return torch.device("cpu")

@asynccontextmanager
async def lifespan(app: FastAPI):
    """
    Lifespan context manager to load the ML model and explainer at startup.
    """
    device = get_device()
    model_path = Path(__file__).resolve().parent.parent / 'models' / 'best_model.pth'
    
    print(f"Loading model on device: {device}...")
    try:
        if model_path.exists():
            model = load_model(str(model_path), device=device, num_classes=len(CLASS_NAMES))
            print("Loaded checkpoint from models/best_model.pth")
        else:
            model = OrthoAIModel(num_classes=len(CLASS_NAMES), pretrained=True)
            model.to(device)
            model.eval()
            print("Loaded base OrthoAIModel with ImageNet weights")
            
        explainer = GradCAMExplainer(model, device)
        
        app.state.model = model
        app.state.explainer = explainer
        app.state.device = device
        
    except Exception as e:
        print(f"Error loading model: {e}")
        app.state.model = None
        app.state.explainer = None
        app.state.device = device

    yield
    
    app.state.model = None
    app.state.explainer = None


app = FastAPI(title="OrthoAI API", lifespan=lifespan)

# Add CORS middleware
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

def encode_image_to_base64(img: Image.Image) -> str:
    """
    Convert a PIL Image to a base64 string for web display.
    """
    buffered = io.BytesIO()
    img.save(buffered, format="PNG")
    img_str = base64.b64encode(buffered.getvalue()).decode("utf-8")
    return f"data:image/png;base64,{img_str}"


@app.get("/api/health")
async def health_check():
    """Health check endpoint."""
    return {
        "status": "healthy",
        "model_loaded": app.state.model is not None,
        "device": str(app.state.device)
    }


@app.get("/favicon.ico", include_in_schema=False)
async def favicon():
    """Favicon endpoint to avoid 404 errors in browser."""
    return Response(status_code=204)


@app.get("/.well-known/appspecific/{filename:path}", include_in_schema=False)
async def devtools_noise(filename: str):
    """DevTools endpoint fallback."""
    return Response(status_code=204)


class ChatRequest(BaseModel):
    message: str
    context: Optional[Dict[str, Any]] = None


@app.post("/api/chat")
async def chat_endpoint(request: ChatRequest):
    """
    Handles clinical user inquiries, provides procedural guidance, and delivers
    customized feedback based on model predictions.
    """
    try:
        reply = await run_in_threadpool(chatbot.generate_response, request.message, request.context)
        return reply
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Error in chat processing: {str(e)}")


@app.get("/api/guide")
async def guide_endpoint():
    """Returns procedure guidance and initial suggested topics."""
    return {
        "guide": chatbot.PROCEDURAL_GUIDE,
        "default_suggestions": [
            "Show procedure guide",
            "What does my diagnosis mean?",
            "Explain the Grad-CAM heatmap",
            "What questions should I ask my doctor?"
        ]
    }


@app.post("/api/predict")
async def predict(file: UploadFile = File(...)):
    """
    Predicts the condition from an uploaded X-ray image and returns Grad-CAM visual explanations
    along with radiographic validation checks.
    """
    if not file.content_type or not file.content_type.startswith('image/'):
        raise HTTPException(status_code=400, detail="File uploaded is not an image")
        
    if app.state.explainer is None:
        raise HTTPException(status_code=500, detail="Model explainer not initialized")

    try:
        contents = await file.read()
        
        # Save temp file
        with tempfile.NamedTemporaryFile(delete=False, suffix=".png") as temp_img:
            temp_img.write(contents)
            temp_path = temp_img.name

        try:
            # Validate if the uploaded file has radiographic characteristics
            img_bgr = cv2.imread(temp_path)
            is_valid_xray, xray_warning, xray_metrics = verify_xray_image(img_bgr)

            results = await run_in_threadpool(
                app.state.explainer.generate_heatmap,
                temp_path
            )
            
            orig_b64 = encode_image_to_base64(results['original_image'])
            heatmap_b64 = encode_image_to_base64(results['overlay_image'])
            
            clinical_insights = chatbot.get_clinical_insights(results['predicted_class'])

            return {
                "prediction": results['predicted_class'],
                "confidence": results['confidence'],
                "probabilities": results['probabilities'],
                "heatmap_base64": heatmap_b64,
                "original_base64": orig_b64,
                "is_valid_xray": is_valid_xray,
                "xray_warning": xray_warning,
                "xray_metrics": xray_metrics,
                "clinical_insights": clinical_insights
            }
            
        finally:
            if os.path.exists(temp_path):
                os.remove(temp_path)
                
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Error during prediction: {str(e)}")


def cleanup_file(path: str):
    """Helper to delete a file after response is sent."""
    if os.path.exists(path):
        try:
            os.remove(path)
        except Exception:
            pass


def cleanup_dir(path: str):
    """Helper to delete a temporary directory after response is sent."""
    import shutil
    if os.path.exists(path):
        try:
            shutil.rmtree(path, ignore_errors=True)
        except Exception:
            pass


@app.post("/api/generate-report")
async def generate_report_endpoint(
    background_tasks: BackgroundTasks,
    file: UploadFile = File(...),
    patient_id: Optional[str] = Form(None)
):
    """
    Generates a full diagnostic PDF report for the uploaded X-ray image.
    """
    if not file.content_type or not file.content_type.startswith('image/'):
        raise HTTPException(status_code=400, detail="File uploaded is not an image")
        
    if app.state.explainer is None:
        raise HTTPException(status_code=500, detail="Model explainer not initialized")
        
    pid = patient_id if patient_id else str(uuid.uuid4())[:8].upper()

    try:
        contents = await file.read()
        
        temp_dir = tempfile.mkdtemp()
        orig_path = os.path.join(temp_dir, "original.png")
        heatmap_path = os.path.join(temp_dir, "heatmap.png")
        pdf_path = os.path.join(temp_dir, f"report_{pid}.pdf")
        
        with open(orig_path, "wb") as f:
            f.write(contents)

        results = await run_in_threadpool(
            app.state.explainer.generate_heatmap,
            orig_path
        )
        
        results['overlay_image'].save(heatmap_path)
        
        await run_in_threadpool(
            generate_report,
            patient_id=pid,
            prediction=results['predicted_class'],
            confidence=results['confidence'],
            probabilities=results['probabilities'],
            original_image_path=orig_path,
            heatmap_image_path=heatmap_path,
            output_path=pdf_path
        )
        
        if os.path.exists(orig_path):
            os.remove(orig_path)
        if os.path.exists(heatmap_path):
            os.remove(heatmap_path)
            
        background_tasks.add_task(cleanup_file, pdf_path)
        background_tasks.add_task(cleanup_dir, temp_dir)
        
        return FileResponse(
            path=pdf_path, 
            filename=f"OrthoAI_Report_{pid}.pdf", 
            media_type='application/pdf'
        )

    except Exception as e:
        # Clean up temp files on error
        _locals = locals()
        for varname in ['orig_path', 'heatmap_path', 'pdf_path']:
            p = _locals.get(varname)
            if p and os.path.exists(p):
                try:
                    os.remove(p)
                except Exception:
                    pass
        td = _locals.get('temp_dir')
        if td and os.path.exists(td):
            import shutil
            shutil.rmtree(td, ignore_errors=True)
        raise HTTPException(status_code=500, detail=f"Error generating report: {str(e)}")


@app.get("/", response_class=HTMLResponse)
async def serve_frontend():
    """Serves the frontend HTML page."""
    frontend_path = Path(__file__).parent.parent / 'frontend' / 'index.html'
    if not frontend_path.exists():
        raise HTTPException(status_code=404, detail="Frontend not found")
        
    try:
        with open(frontend_path, "r", encoding="utf-8") as f:
            html_content = f.read()
        return HTMLResponse(content=html_content)
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Error reading frontend file: {str(e)}")
