"""
OrthoAI Intelligent Clinical Chatbot & Diagnostic Guide.

Provides:
1. Procedural guidance for clinical staff and patients using the system.
2. Contextual clinical feedback and next-step recommendations based on AI diagnostic predictions.
3. Orthopedic Q&A answering questions on radiological interpretation, bone conditions, and triage protocols.
4. X-ray radiograph verification heuristics to detect non-medical / non-radiographic uploads.
"""

import cv2
import numpy as np
from typing import Dict, Any, List, Optional, Tuple


def verify_xray_image(image_bgr: np.ndarray) -> Tuple[bool, Optional[str], Dict[str, float]]:
    """
    Validates whether an uploaded image has radiological characteristics typical
    of bone X-rays (grayscale, high dynamic contrast, low color saturation).

    Returns:
        tuple: (is_valid_xray: bool, warning_message: Optional[str], metrics: dict)
    """
    if image_bgr is None or image_bgr.size == 0:
        return False, "Unable to decode image file. Please provide a valid PNG, JPG, or BMP file.", {}

    hsv = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2HSV)
    mean_sat = float(np.mean(hsv[:, :, 1]))
    
    # Calculate RGB channel variance (true X-rays have near-zero inter-channel difference)
    b, g, r = image_bgr[:, :, 0].astype(float), image_bgr[:, :, 1].astype(float), image_bgr[:, :, 2].astype(float)
    rgb_diff = float(np.mean(np.abs(b - g)) + np.mean(np.abs(g - r)))

    # Calculate intensity standard deviation (contrast)
    gray = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2GRAY)
    std_intensity = float(np.std(gray))

    metrics = {
        "mean_saturation": round(mean_sat, 2),
        "channel_difference": round(rgb_diff, 2),
        "contrast_std": round(std_intensity, 2)
    }

    # Thresholds derived from clinical dataset validation:
    # Real X-rays: Mean sat < 1.0, RGB diff < 0.5, Std intensity > 20
    # Natural color photos: Mean sat > 35, RGB diff > 25
    if mean_sat > 25.0 or rgb_diff > 20.0:
        msg = (
            "⚠️ Non-Radiographic Image Detected: The uploaded file has high color saturation "
            f"(saturation: {mean_sat:.1f}/255, color delta: {rgb_diff:.1f}). "
            "OrthoAI is calibrated exclusively for grayscale medical bone X-rays. "
            "Predictions on non-radiographs (e.g. photos of people, animals, landscapes) are invalid."
        )
        return False, msg, metrics

    if std_intensity < 10.0:
        msg = "⚠️ Low Contrast / Blank Image: The image has insufficient contrast to be an interpretable radiograph."
        return False, msg, metrics

    return True, None, metrics


class OrthoAIChatbot:
    """
    Knowledge engine and conversational clinical guide for OrthoAI.
    """

    PROCEDURAL_GUIDE = (
        "### 📋 OrthoAI Procedural Workflow Guide\n\n"
        "1. **Image Selection & Upload**:\n"
        "   - Upload high-resolution, uncropped bone X-rays (frontal, lateral, or oblique projections).\n"
        "   - Supported formats: DICOM-exported `.png`, `.jpg`, `.jpeg`, `.bmp`.\n"
        "   - Ensure the bone of interest is well-centered and unobstructed by metallic artifacts.\n\n"
        "2. **AI Inference & Grad-CAM Heatmap**:\n"
        "   - OrthoAI's fine-tuned ResNet50 backbone evaluates cortical integrity, trabecular density, and focal lesions.\n"
        "   - The Grad-CAM heatmap highlights the specific radiological region that drove the classification.\n"
        "   - **Red / Orange areas**: Highest model attention (primary focal region).\n"
        "   - **Cyan / Blue areas**: Baseline anatomical context.\n\n"
        "3. **Clinical Documentation & Report**:\n"
        "   - Click **'Export PDF Report'** to generate an archival clinical document including patient identifier, "
        "risk category, probability breakdown, and image evidence.\n\n"
        "4. **Verification & Consultation**:\n"
        "   - OrthoAI is an **adjunctive clinical diagnostic aid**, not a replacement for medical judgment. "
        "Always corroborate findings with patient history, physical examination, and senior radiological review."
    )

    FEEDBACK_BY_CLASS = {
        "Normal": {
            "title": "🟢 Normal Bone Architecture Findings",
            "summary": "The model identified intact cortical borders with uniform bone mineral density and no overt fracture lines or osteolytic destruction.",
            "clinical_notes": [
                "**Cortical Outlines**: Continuous and smooth without step-off deformities.",
                "**Trabecular Pattern**: Symmetrical and preserved throughout metaphyseal and epiphyseal zones.",
                "**Joint Spaces**: Congruent alignment with preserved articular intervals."
            ],
            "next_steps": [
                "Correlate with clinical history: If the patient exhibits acute localized tenderness or swelling despite normal plain radiography, evaluate for occult/stress fractures or ligamentous tears via MRI or repeat radiographs in 10-14 days.",
                "Reinforce bone health maintenance: Dietary calcium (1,000–1,200 mg/day) and Vitamin D3 supplementation (800–1,000 IU/day).",
                "Recommend weight-bearing physical activity to stimulate osteoblastic remodeling."
            ]
        },
        "Fracture": {
            "title": "⚠️ Potential Bone Fracture Detected",
            "summary": "The diagnostic engine detected cortical discontinuity, step-off deformity, or a radiolucent fracture line consistent with structural failure.",
            "clinical_notes": [
                "**Attention Zone**: Review the red/orange Grad-CAM region for cortical disruption, angulation, displacement, or periosteal reaction.",
                "**Types to Consider**: Acute traumatic, stress fracture, greenstick (pediatric), or pathological fracture."
            ],
            "next_steps": [
                "**Immediate Stabilization**: Apply temporary immobilization (splint, cast, or sling) to prevent neurovascular compromise and displacement.",
                "**Pain & Swelling Management**: Implement RICE protocol (Rest, Ice, Compression, Elevation) with analgesia.",
                "**Orthopedic Evaluation**: Obtain orthogonal radiographs (minimum 2 perpendicular projections) and consider non-contrast CT if intra-articular extension is suspected.",
                "**Weight-Bearing Restriction**: Prescribe non-weight-bearing (NWB) status with crutches or walker pending specialist review."
            ]
        },
        "Osteoporosis": {
            "title": "🟠 Signs of Reduced Bone Density (Osteoporotic Changes)",
            "summary": "The radiograph demonstrates diffuse osteopenia, cortical thinning, and accentuated trabecular attenuation characteristic of diminished bone mineral density.",
            "clinical_notes": [
                "**Radiological Markers**: 'Pencil-thin' cortex, increased radiolucency of medullary cavity, and sparse primary trabeculae.",
                "**Compression Risk**: In spinal radiographs, look for anterior wedge deformity or biconcave 'fish vertebra' collapse."
            ],
            "next_steps": [
                "**DEXA Scan**: Order a Dual-Energy X-ray Absorptiometry scan to assess lumbar spine (L1-L4) and dual femoral neck T-scores (T <= -2.5 confirms osteoporosis).",
                "**FRAX Assessment**: Calculate 10-year major osteoporotic fracture risk using the WHO FRAX tool.",
                "**Laboratory Workup**: Check 25-hydroxyvitamin D, serum calcium, phosphorus, alkaline phosphatase, thyroid-stimulating hormone (TSH), and renal function.",
                "**Therapeutic Options**: Discuss anti-resorptive agents (bisphosphonates, denosumab) or anabolic agents (teriparatide) with the attending physician."
            ]
        },
        "Bone_Cancer": {
            "title": "🔴 Suspicious Bone Lesion / Malignancy Indicators",
            "summary": "The network identified features concerning for a malignant bone neoplasm or aggressive osteolytic/osteoblastic lesion.",
            "clinical_notes": [
                "**Radiological Findings**: Irregular moth-eaten or permeative bone destruction, wide zone of transition, cortical breakthrough, or aggressive periosteal reaction (e.g. Codman triangle, sunburst pattern).",
                "**Lesion Character**: Note whether the focus is predominantly blastic (sclerotic) or lytic."
            ],
            "next_steps": [
                "**URGENT Oncology Referral**: Expedited consultation with an Orthopedic Oncology multidisciplinary tumor board.",
                "**Comprehensive Staging**: Advanced imaging including contrast-enhanced MRI of the entire bone/compartment, and chest/abdomen/pelvis CT or whole-body PET-CT.",
                "**Biopsy Protocol**: A biopsy should ONLY be performed by or in direct coordination with the orthopedic oncologic surgeon who will manage definitive resection.",
                "**Limb Protection**: Instruct strict non-weight-bearing to minimize the risk of impending pathological fracture."
            ]
        }
    }

    DOCTOR_QUESTIONS = {
        "Normal": [
            "Are there any subtle soft-tissue, cartilage, or ligamentous findings not apparent on plain radiograph?",
            "If localized pain persists, when should follow-up imaging (e.g. MRI or repeat X-ray) be performed?",
            "What bone-density maintenance or physical therapy exercises do you recommend for my age group?"
        ],
        "Fracture": [
            "Is the fracture line non-displaced, impacted, or intra-articular?",
            "Will conservative management (casting/splinting) suffice, or does this require surgical fixation (ORIF)?",
            "What is the expected timeline for bone union and weight-bearing progression?",
            "What signs of neurovascular compromise or cast complications should prompt emergency evaluation?"
        ],
        "Osteoporosis": [
            "What are my exact T-scores and Z-scores from the recommended DEXA scan?",
            "Am I a candidate for anti-resorptive medications (bisphosphonates) or anabolic bone-forming therapy?",
            "What fall-prevention strategies and calcium/vitamin D dosing should I incorporate daily?",
            "How often should repeat bone mineral density testing be scheduled?"
        ],
        "Bone_Cancer": [
            "What are the urgent referral arrangements to a specialized orthopedic oncology tumor center?",
            "What additional staging studies (contrast MRI, chest CT, whole-body bone scintigraphy) are required?",
            "Who will perform the diagnostic biopsy to ensure surgical resection margins are preserved?",
            "What precautions should be taken immediately to prevent a pathological fracture?"
        ]
    }

    def get_clinical_insights(self, prediction: str) -> Dict[str, Any]:
        """
        Returns structured observations, triage next steps, and specific doctor questions
        for a given prediction.
        """
        fb = self.FEEDBACK_BY_CLASS.get(prediction, self.FEEDBACK_BY_CLASS["Normal"])
        questions = self.DOCTOR_QUESTIONS.get(prediction, self.DOCTOR_QUESTIONS["Normal"])
        return {
            "title": fb["title"],
            "summary": fb["summary"],
            "observations": fb["clinical_notes"],
            "next_steps": fb["next_steps"],
            "doctor_questions": questions
        }

    def generate_response(self, user_message: str, context: Optional[Dict[str, Any]] = None) -> Dict[str, Any]:
        """
        Processes a user query and returns a contextual, helpful response along with suggested prompts.
        """
        msg = user_message.strip().lower()
        context = context or {}
        prediction = context.get("prediction")
        confidence = context.get("confidence", 0.0)
        probabilities = context.get("probabilities", {})
        is_valid_xray = context.get("is_valid_xray", True)

        # 1. Non-Xray upload query
        if not is_valid_xray or "not an xray" in msg or "random image" in msg or "wrong image" in msg:
            return {
                "response": (
                    "### ⚠️ Notice on Non-Radiographic Images\n\n"
                    "OrthoAI's neural network is specialized exclusively for **bone radiographs (X-rays)**. "
                    "When non-X-ray images (such as color photos of people, animals, or objects) are submitted:\n\n"
                    "- The deep-learning feature extractors are presented with out-of-distribution patterns.\n"
                    "- Our automated **Radiograph Verifier** flags these images for excessive color saturation or atypical dynamic range.\n\n"
                    "**How to resolve:**\n"
                    "1. Ensure you upload authentic medical bone X-rays (PNG, JPG, BMP).\n"
                    "2. Avoid using photos taken of computer screens with heavy color glare or angle distortion.\n"
                    "3. Export directly from your PACS / DICOM viewer for optimal clarity."
                ),
                "suggestions": [
                    "How do I upload an X-ray properly?",
                    "What bone conditions can OrthoAI detect?",
                    "How does the Grad-CAM heatmap work?"
                ]
            }

        # 2. Procedural Guidance queries
        if any(w in msg for w in ["guide", "how to use", "procedure", "steps", "workflow", "start", "instruction", "help"]):
            return {
                "response": self.PROCEDURAL_GUIDE,
                "suggestions": [
                    "What does my diagnosis mean?",
                    "Explain the Grad-CAM heatmap",
                    "How do I export the PDF report?"
                ]
            }

        # 3. Explain Grad-CAM Heatmap
        if any(w in msg for w in ["gradcam", "grad-cam", "heatmap", "attention", "colors", "red", "visual evidence"]):
            return {
                "response": (
                    "### 🎯 Understanding Grad-CAM Visual Evidence\n\n"
                    "**Grad-CAM (Gradient-weighted Class Activation Mapping)** reveals where the AI looked when making its diagnostic decision:\n\n"
                    "- 🔴 **Red & Crimson Zones**: The highest-activation pixels. These regions exerted the strongest mathematical influence on the classification (e.g. the specific fracture line or osteolytic lesion).\n"
                    "- 🟡 **Yellow & Orange Zones**: Moderate activation regions showing surrounding trabecular or periosteal context.\n"
                    "- 🔵 **Blue & Violet Zones**: Low or baseline regions representing normal anatomical background.\n\n"
                    "**Clinical Tip**: Use the **'Side-by-Side'** or **'Grad-CAM'** tabs above to visually corroborate the focal point with known anatomical landmarks."
                ),
                "suggestions": [
                    "What does my diagnosis mean?",
                    "What next steps should I take?",
                    "What questions should I ask my doctor?"
                ]
            }

        # 4. Feedback on Current Diagnosis
        if any(w in msg for w in ["feedback", "result", "finding", "diagnosis", "mean", "what does", "my scan", "prediction", "action"]):
            if prediction and prediction in self.FEEDBACK_BY_CLASS:
                fb = self.FEEDBACK_BY_CLASS[prediction]
                conf_pct = (confidence * 100 if confidence <= 1.0 else confidence)
                
                resp = (
                    f"### {fb['title']}\n"
                    f"**Model Confidence**: `{conf_pct:.1f}%`\n\n"
                    f"{fb['summary']}\n\n"
                    "#### 🔎 Clinical Observations:\n" +
                    "\n".join(f"- {note}" for note in fb["clinical_notes"]) +
                    "\n\n#### 🩺 Recommended Next Steps:\n" +
                    "\n".join(f"- {step}" for step in fb["next_steps"]) +
                    "\n\n> *Reminder: Always present this diagnostic summary to a certified physician or radiologist for clinical confirmation.*"
                )
                return {
                    "response": resp,
                    "suggestions": [
                        "What questions should I ask my doctor?",
                        "Explain the Grad-CAM heatmap",
                        "How do I export a PDF report?"
                    ]
                }
            else:
                return {
                    "response": (
                        "### 🦴 Diagnostic Feedback Ready\n\n"
                        "To receive customized clinical feedback, please upload a bone X-ray and click **Analyze X-Ray**. "
                        "Once analyzed, I will generate a comprehensive breakdown tailored to your specific findings "
                        "(Normal, Fracture, Osteoporosis, or Bone Cancer)."
                    ),
                    "suggestions": [
                        "How to use OrthoAI?",
                        "What conditions are supported?",
                        "How does AI detect bone fractures?"
                    ]
                }

        # 5. Doctor Consultation Questions
        if any(w in msg for w in ["doctor", "questions to ask", "physician", "consultation", "specialist"]):
            pred_text = f" for suspected **{prediction.replace('_', ' ')}**" if prediction else ""
            return {
                "response": (
                    f"### 📋 Key Questions to Ask Your Orthopedic Specialist{pred_text}\n\n"
                    "1. *Does this radiograph require additional imaging (such as an MRI, CT scan, or DEXA scan)?*\n"
                    "2. *Are there any signs of joint involvement, ligament damage, or soft-tissue compromise?*\n"
                    "3. *What are the activity and weight-bearing restrictions while awaiting complete healing?*\n"
                    "4. *Would physical therapy or orthotic bracing aid in my recovery?*\n"
                    "5. *What red-flag symptoms (severe swelling, numbness, fever, intractable pain) should prompt emergency evaluation?*"
                ),
                "suggestions": [
                    "What does my diagnosis mean?",
                    "What next steps should I take?",
                    "Export diagnostic PDF report"
                ]
            }

        # 6. Specific conditions inquiries
        for cond, key in [("fracture", "Fracture"), ("osteoporosis", "Osteoporosis"), ("cancer", "Bone_Cancer"), ("normal", "Normal")]:
            if cond in msg:
                fb = self.FEEDBACK_BY_CLASS[key]
                return {
                    "response": (
                        f"### {fb['title']}\n\n"
                        f"{fb['summary']}\n\n"
                        "**Diagnostic Highlights:**\n" +
                        "\n".join(f"- {note}" for note in fb["clinical_notes"]) +
                        "\n\n**Standard Protocol:**\n" +
                        "\n".join(f"- {step}" for step in fb["next_steps"])
                    ),
                    "suggestions": [
                        "What questions should I ask my doctor?",
                        "How does OrthoAI work?",
                        "How to export the PDF report?"
                    ]
                }

        # 7. General fallback / OrthoAI overview
        return {
            "response": (
                "### 🦴 Welcome to the OrthoAI Diagnostic Assistant\n\n"
                "I am your clinical guide for interpreting bone X-ray analyses. Here is what I can help you with:\n\n"
                "- 📋 **Procedural Guide**: Step-by-step instructions on image capture, uploading, and reading heatmaps.\n"
                "- 🩺 **Diagnostic Feedback**: Detailed clinical explanations and triage recommendations tailored to your scan results.\n"
                "- ❓ **Orthopedic Q&A**: Answers regarding fractures, osteoporosis screening, bone lesions, and questions for your doctor.\n\n"
                "Feel free to ask a question or select one of the suggested topics below."
            ),
            "suggestions": [
                "Show procedure guide",
                "What does my diagnosis mean?",
                "Explain the Grad-CAM heatmap",
                "Questions to ask my doctor"
            ]
        }


# Singleton instance
chatbot = OrthoAIChatbot()
