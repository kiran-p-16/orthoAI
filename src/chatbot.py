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
        if not is_valid_xray or any(phrase in msg for phrase in [
            "not an xray", "not an x-ray", "random image", "wrong image", "color image", 
            "photo of", "disclaimer", "dog", "cat", "car", "face", "meme", "selfie", "person"
        ]):
            return {
                "response": (
                    "### ⚠️ Radiograph Verification Policy & Safeguards\n\n"
                    "OrthoAI utilizes a deep convolutional neural network calibrated **strictly for monochromatic medical bone X-rays**.\n\n"
                    "- **Why upload was flagged:** Natural color photographs (faces, landscapes, animals, everyday objects) have high RGB color dispersion and saturation, whereas genuine bone radiographs are single-channel grayscale transmissions.\n"
                    "- **Algorithmic Guardrails:** If a non-radiograph is submitted, the system flags it immediately to prevent clinically meaningless hallucinations.\n\n"
                    "**Accepted Inputs:**\n"
                    "1. Plain radiographs (frontal, AP, lateral, oblique) of extremities, pelvis, spine, or ribs.\n"
                    "2. DICOM-exported formats (`.png`, `.jpg`, `.jpeg`, `.bmp`).\n"
                    "3. Ensure the focal bone is centered and unobstructed by jewelry or external metal."
                ),
                "suggestions": [
                    "How do I upload an X-ray properly?",
                    "What conditions can OrthoAI diagnose?",
                    "How does the Grad-CAM heatmap work?"
                ]
            }

        # 2. Procedural Guidance queries
        if any(w in msg for w in ["guide", "how to use", "how do i use", "procedure", "steps", "workflow", "start", "instruction", "manual", "help"]):
            return {
                "response": self.PROCEDURAL_GUIDE,
                "suggestions": [
                    "What does my diagnosis mean?",
                    "Explain the Grad-CAM heatmap",
                    "How do I export the PDF report?"
                ]
            }

        # 3. Explain Grad-CAM Heatmap
        if any(w in msg for w in ["gradcam", "grad-cam", "heatmap", "attention", "colors", "red", "activation", "explainability"]):
            return {
                "response": (
                    "### 🎯 Understanding Grad-CAM Visual Evidence\n\n"
                    "**Grad-CAM (Gradient-weighted Class Activation Mapping)** computes gradients from the final convolutional layer (`model.backbone.layer4[-1]`) flowing back to the predicted class:\n\n"
                    "- 🔴 **Crimson / Red (Peak Activation)**: The primary anatomical focal point driving the classification. In fractures, this aligns directly with cortical step-offs or radiolucent fracture lines.\n"
                    "- 🟡 **Yellow / Orange (Contextual Margin)**: Secondary regions of importance, such as surrounding trabecular compression or periosteal thickening.\n"
                    "- 🔵 **Blue / Cyan (Background)**: Anatomical baseline that the model considered normal or non-pathological.\n\n"
                    "**Clinical Verification**: Switch to the **'Side-by-Side'** or **'PACS Studio'** view above to verify that the AI's focal hotspot corresponds precisely to the patient's symptomatic area."
                ),
                "suggestions": [
                    "What does my diagnosis mean?",
                    "What next steps should I take?",
                    "How accurate is OrthoAI compared to baselines?"
                ]
            }

        # 4. Symptoms / Acute Trauma / "Is it Broken?" / Ottawa Rules
        if any(w in msg for w in ["fell", "fall", "injury", "swollen", "swelling", "pain", "broken", "bruis", "sprain", "twisted", "pop", "hurt", "accident"]):
            pred_ctx = f" Based on the active scan diagnosed as **{prediction.replace('_', ' ')}**, " if prediction else " "
            return {
                "response": (
                    "### 🚨 Acute Bone Trauma & Fracture Assessment\n\n"
                    f"{pred_ctx}Here are key clinical indicators used by orthopedic specialists to evaluate acute skeletal injuries:\n\n"
                    "**Signs of a Definite Fracture:**\n"
                    "- ⚡ **Inability to Bear Weight**: Inability to take 4 consecutive steps immediately after injury and during evaluation (Ottawa Rule criteria).\n"
                    "- ⚡ **Point Bone Tenderness**: Sharp, focal pain elicited by pressing directly on the bone (e.g. malleolus, navicular, metatarsal) rather than surrounding ligaments.\n"
                    "- ⚡ **Visible Deformity or Crepitus**: Angulation, abnormal rotation, or a palpable grinding sensation under the skin.\n"
                    "- ⚡ **Rapid Ecchymosis & Edema**: Deep bruising and intense swelling appearing within 1–2 hours.\n\n"
                    "**Immediate First-Aid (P.O.L.I.C.E. Protocol):**\n"
                    "1. **Protection**: Immobilize with a rigid splint or walking boot.\n"
                    "2. **Optimal Loading**: Strict non-weight-bearing (NWB) until formal X-ray review.\n"
                    "3. **Ice**: 15–20 minutes every 2–3 hours (wrapped in cloth, avoid direct skin contact).\n"
                    "4. **Compression & Elevation**: Wrap with an elastic bandage and elevate the injured limb above heart level.\n\n"
                    "⚠️ **Emergency Red Flags**: Puncture through skin (compound fracture), numbness/tingling in distal toes/fingers, cold/pale extremity, or severe intractable pain."
                ),
                "suggestions": [
                    "What is the difference between a fracture and a sprain?",
                    "How long does a broken bone take to heal?",
                    "Will I need surgery or just a cast?"
                ]
            }

        # 5. Healing Timelines & Recovery Stages
        if any(w in msg for w in ["healing", "heal", "how long", "timeline", "recovery", "union", "weeks", "months", "take to heal"]):
            return {
                "response": (
                    "### ⏱️ Bone Healing Timelines & Biological Stages\n\n"
                    "Bone possesses the unique biological capability to regenerate complete architecture without fibrous scar tissue. Expected recovery varies by anatomical location and patient age:\n\n"
                    "**Typical Healing Durations by Anatomical Site:**\n"
                    "- **Fingers / Toes / Metatarsals**: 3 to 6 weeks\n"
                    "- **Wrist / Distal Radius (Colles fracture)**: 6 to 8 weeks\n"
                    "- **Clavicle / Humerus (Arm)**: 6 to 10 weeks\n"
                    "- **Tibia / Fibula (Lower Leg)**: 10 to 16 weeks\n"
                    "- **Femur (Thigh bone)**: 12 to 24 weeks\n\n"
                    "**The Three Biological Stages of Bone Healing:**\n"
                    "1. **Inflammatory Phase (Days 1–7)**: Fracture hematoma forms, attracting osteoclasts and fibroblasts that release angiogenic growth factors.\n"
                    "2. **Reparative Phase (Weeks 2–8)**: Chondrocytes form a soft fibrocartilage callus, which osteoblasts gradually convert into a rigid mineralized bony callus (visible on follow-up X-rays).\n"
                    "3. **Remodeling Phase (Months to Years)**: Compact cortical bone is restored along lines of mechanical stress via Wolff's Law."
                ),
                "suggestions": [
                    "What can I eat or do to speed up bone healing?",
                    "Can you walk on a hairline fracture?",
                    "What does non-union or delayed union mean?"
                ]
            }

        # 6. Specific Fracture Types (Comminuted, Displaced, Compound, Hairline, Greenstick)
        if any(w in msg for w in ["comminuted", "displaced", "compound", "open fracture", "hairline", "stress fracture", "greenstick", "types of fracture"]):
            return {
                "response": (
                    "### 🦴 Classification of Bone Fractures\n\n"
                    "Orthopedic traumatologists classify fractures based on structural failure mechanics:\n\n"
                    "- **Comminuted Fracture**: The bone has shattered or broken into 3 or more distinct fragments. Common in high-velocity trauma (motor vehicle accidents, high falls). Most often requires open reduction and internal fixation (ORIF) with titanium anatomical contour plates and screws.\n"
                    "- **Displaced vs Non-Displaced**: In displaced fractures, bone ends have lost their anatomical axis and must be realigned (reduced). In non-displaced fractures, cortical continuity is disrupted but alignment is maintained.\n"
                    "- **Compound (Open) Fracture**: Bone penetrates through the dermal envelope. This is a **true orthopedic surgical emergency** requiring urgent IV cephalosporin/aminoglycoside antibiotics and formal surgical debridement within 6 hours to prevent chronic osteomyelitis.\n"
                    "- **Hairline / Stress Fracture**: Micro-fractures from chronic repetitive loading (frequent in runners and military recruits). Often radiographically occult initially, becoming visible at 2–3 weeks when periosteal callus forms.\n"
                    "- **Greenstick Fracture**: Incomplete fracture characteristic of pediatric bone; one cortex buckles while the opposite remains in continuity."
                ),
                "suggestions": [
                    "Will I need surgery or just a cast?",
                    "What questions should I ask my doctor?",
                    "What does my diagnosis mean?"
                ]
            }

        # 7. Surgery vs Conservative Management (Casts, Boots, ORIF)
        if any(w in msg for w in ["surgery", "operation", "cast", "splint", "boot", "orif", "screws", "plates", "pins", "fixation"]):
            return {
                "response": (
                    "### 🩺 Conservative vs. Surgical Orthopedic Management\n\n"
                    "The treatment algorithm depends strictly on mechanical stability, articular congruity, and displacement:\n\n"
                    "**Conservative Management (Non-Operative):**\n"
                    "- **Indications**: Non-displaced fractures, stable extra-articular injuries, or pediatric fractures with high remodeling potential.\n"
                    "- **Modality**: Rigid plaster/fiberglass casting, functional bracing, or pneumatic walking boots for 4–8 weeks.\n"
                    "- **Benefits**: Eliminates surgical infection, hardware protrusion, and anesthesia risks.\n\n"
                    "**Surgical Fixation (ORIF / Intramedullary Nailing):**\n"
                    "- **Indications**: Unstable, displaced, or multi-fragment comminuted fractures, articular surface incongruity (>2mm step-off), or polytrauma patients needing early mobilization.\n"
                    "- **ORIF (Open Reduction Internal Fixation)**: Direct surgical exposure to anatomically align bone fragments, secured with low-profile titanium plates and locking screws.\n"
                    "- **Intramedullary (IM) Nailing**: Inserting a load-sharing titanium rod into the central marrow canal of long bones (femur, tibia), preserving periosteal blood supply and enabling accelerated weight bearing."
                ),
                "suggestions": [
                    "What questions should I ask my surgeon?",
                    "How long does a broken bone take to heal?",
                    "What are the risks of bone surgery?"
                ]
            }

        # 8. DEXA Scans, T-Scores, & Bone Mineral Density
        if any(w in msg for w in ["dexa", "t-score", "t score", "z-score", "density", "bmd", "osteopenia"]):
            return {
                "response": (
                    "### 📊 DEXA Scans & Bone Mineral Density (BMD) Interpretation\n\n"
                    "A **Dual-Energy X-ray Absorptiometry (DEXA)** scan is the gold standard clinical test for measuring bone mineral density, typically evaluated at the femoral neck and lumbar spine (L1–L4):\n\n"
                    "**World Health Organization (WHO) T-Score Diagnostic Criteria:**\n"
                    "- 🟢 **Normal BMD**: `T >= -1.0 SD` (Bone density within 1 standard deviation of a young healthy adult reference).\n"
                    "- 🟡 **Osteopenia (Low Bone Mass)**: `-2.5 < T < -1.0 SD` (Elevated fracture risk; lifestyle modifications and serial monitoring recommended).\n"
                    "- 🟠 **Osteoporosis**: `T <= -2.5 SD` (Substantial micro-architectural deterioration; medical pharmacotherapy indicated).\n"
                    "- 🔴 **Severe / Established Osteoporosis**: `T <= -2.5 SD` accompanied by one or more fragility fractures (e.g. vertebral wedge collapse or hip fracture from standing height).\n\n"
                    "**T-Score vs Z-Score:**\n"
                    "- **T-Score**: Compares your bone density against a healthy young adult reference peak (age 30).\n"
                    "- **Z-Score**: Compares your bone density against an age- and sex-matched cohort. A Z-score below `-2.0` suggests secondary osteoporosis (e.g., hyperparathyroidism, glucocorticoid use, or malabsorption)."
                ),
                "suggestions": [
                    "What medications treat osteoporosis?",
                    "What is the difference between osteoporosis and osteoarthritis?",
                    "What questions should I ask my doctor about DEXA?"
                ]
            }

        # 9. Osteoporosis vs Osteoarthritis Differentiation
        if any(w in msg for w in ["osteoarthritis", "difference between", "arthritis vs osteoporosis", "wear and tear"]):
            return {
                "response": (
                    "### ⚖️ Osteoporosis vs. Osteoarthritis: Key Differences\n\n"
                    "Although both conditions commonly affect older adults, their biological mechanisms and clinical presentations are entirely distinct:\n\n"
                    "| Feature | Osteoporosis | Osteoarthritis |\n"
                    "| :--- | :--- | :--- |\n"
                    "| **Primary Pathology** | Loss of bone mass & micro-architecture | Degeneration of articular cartilage & joint margins |\n"
                    "| **Symptom Profile** | **Silent condition** (painless until a fracture occurs) | Joint pain, stiffness, crepitus, worse with movement |\n"
                    "| **Diagnostic Gold Standard** | DEXA scan (BMD T-Score <= -2.5) | Weight-bearing plain radiographs (joint space narrowing, osteophytes) |\n"
                    "| **Characteristic Locations** | Hip, vertebral bodies, distal radius | Knees, hips, DIP/PIP finger joints, cervical spine |\n"
                    "| **Primary Treatment** | Bisphosphonates, Denosumab, Calcium, Vitamin D | NSAIDs, physical therapy, joint injections, joint arthroplasty |\n"
                    "\n> *Note: A patient can simultaneously have osteoporosis and osteoarthritis in different or even adjacent skeletal regions.*"
                ),
                "suggestions": [
                    "What are the best exercises for osteoporosis?",
                    "What does my diagnosis mean?",
                    "Explain the Grad-CAM heatmap"
                ]
            }

        # 10. Bone Cancer & Neoplastic Lesions
        if any(w in msg for w in ["cancer", "tumor", "tumour", "malignan", "osteosarcoma", "ewing", "metastasis", "lesion", "lump", "codman"]):
            return {
                "response": (
                    "### 🔴 Bone Tumors & Neoplastic Lesion Indicators\n\n"
                    "Bone neoplasms are categorized as either **primary** (originating in bone cells) or **secondary / metastatic** (spreading from other organs):\n\n"
                    "**Primary Bone Malignancies:**\n"
                    "- **Osteosarcoma**: Most frequent in adolescents and young adults; predilection for the metaphyseal ends of long bones (distal femur, proximal tibia). Hallmark signs include sunburst periosteal reaction and Codman's triangle.\n"
                    "- **Ewing Sarcoma**: Predominantly affects pediatric and teenage diaphyses (femur, tibia, pelvis), presenting with characteristic 'onion-skin' laminated periosteal layering.\n"
                    "- **Chondrosarcoma**: Cartilage-forming tumor occurring in adults over 40; demonstrates 'popcorn' rings-and-arcs calcification.\n\n"
                    "**Metastatic Bone Disease:**\n"
                    "- Far more common than primary sarcoma. Most frequent primary sources include breast, prostate, lung, kidney, and thyroid.\n\n"
                    "⚠️ **Clinical Warning Signs Requiring Urgent Specialist Referral:**\n"
                    "1. Deep, unremitting bone ache that awakens the patient from sleep.\n"
                    "2. Rapidly enlarging, firm, deep-seated palpable mass.\n"
                    "3. Unexplained weight loss, drenching night sweats, or fatigue.\n"
                    "4. Pathological fracture occurring with minimal or zero antecedent trauma."
                ),
                "suggestions": [
                    "What staging tests are needed for bone tumors?",
                    "Who should perform a bone biopsy?",
                    "What questions should I ask an orthopedic oncologist?"
                ]
            }

        # 11. Soft Tissue & Imaging Modality Capabilities (MRI vs CT vs X-ray)
        if any(w in msg for w in ["mri", "ct scan", "soft tissue", "ligament", "tendon", "meniscus", "acl", "cartilage", "xray vs mri"]):
            return {
                "response": (
                    "### 🔬 Imaging Modality Comparison: X-ray vs. CT vs. MRI\n\n"
                    "Plain X-rays are the fundamental first-line screening tool, but have distinct physical limitations:\n\n"
                    "- **Plain Radiography (X-Ray)**:\n"
                    "  - *Strengths*: Fast, cost-effective, excellent for bony cortex, macroscopic fractures, dislocations, and alignment.\n"
                    "  - *Limitations*: Cannot visualize non-radiopaque soft tissues (ACL, meniscus, rotator cuff tendons, articular cartilage).\n\n"
                    "- **Computed Tomography (CT)**:\n"
                    "  - *Strengths*: Sub-millimeter 3D cross-sectional reconstruction of complex articular fractures (tibial plateau, acetabulum, spine).\n"
                    "  - *Role*: Pre-operative surgical planning and detection of occult fractures.\n\n"
                    "- **Magnetic Resonance Imaging (MRI)**:\n"
                    "  - *Strengths*: Unmatched soft-tissue contrast resolution. Visualizes marrow edema, stress fractures before X-ray changes occur, ligament tears (ACL/MCL), cartilage loss, and tumor extent.\n"
                    "  - *Radiation*: None (uses magnetic fields and radiofrequency pulses)."
                ),
                "suggestions": [
                    "Is X-ray radiation dangerous?",
                    "How does OrthoAI detect bone fractures?",
                    "What questions should I ask my doctor?"
                ]
            }

        # 12. Radiation Safety & Exposure
        if any(w in msg for w in ["radiation", "safe", "dose", "harmful", "danger", "pregnant"]):
            return {
                "response": (
                    "### 🛡️ Diagnostic Radiation Safety Facts\n\n"
                    "Medical X-rays use ionizing radiation, but modern digital radiography minimizes exposure to exceptionally low, controlled levels:\n\n"
                    "- **Extremity Radiograph (Arm, Leg, Ankle, Hand)**: ~`0.001 mSv` (equivalent to less than 3 hours of natural background cosmic/terrestrial radiation).\n"
                    "- **Chest Radiograph**: ~`0.1 mSv` (equivalent to ~10 days of natural environmental background radiation).\n"
                    "- **Pelvis / Spine Radiograph**: ~`0.6 to 1.5 mSv` (equivalent to 2–6 months of background).\n"
                    "- **Average Annual Natural Background**: ~`3.0 mSv` per year from radon, solar rays, and soil minerals.\n\n"
                    "**Safety Standard (ALARA)**: Radiologists adhere to *As Low As Reasonably Achievable*. For extremity injuries, the clinical benefit of identifying an unstable fracture overwhelmingly outweighs the negligible radiation risk.\n\n"
                    "⚠️ *Pregnancy Note*: Always inform the radiology technologist if you are or might be pregnant so lead pelvic shielding can be applied."
                ),
                "suggestions": [
                    "How does OrthoAI work?",
                    "What conditions can OrthoAI detect?",
                    "Show procedure guide"
                ]
            }

        # 13. Active Diagnostic Feedback (Triggered by user asking about scan/results)
        if any(w in msg for w in ["feedback", "result", "finding", "diagnosis", "mean", "what does", "my scan", "prediction", "action", "opinion"]):
            if prediction and prediction in self.FEEDBACK_BY_CLASS:
                fb = self.FEEDBACK_BY_CLASS[prediction]
                conf_pct = (confidence * 100 if confidence <= 1.0 else confidence)
                
                resp = (
                    f"### {fb['title']}\n"
                    f"**Algorithm Confidence**: `{conf_pct:.1f}%`\n\n"
                    f"{fb['summary']}\n\n"
                    "#### 🔎 Clinical Radiological Observations:\n" +
                    "\n".join(f"- {note}" for note in fb["clinical_notes"]) +
                    "\n\n#### 🩺 Recommended Next Clinical Steps:\n" +
                    "\n".join(f"- {step}" for step in fb["next_steps"]) +
                    "\n\n> *Adjunctive Decision Support Disclaimer: OrthoAI assists clinical workflow; final diagnosis must be established by a qualified healthcare professional.*"
                )
                return {
                    "response": resp,
                    "suggestions": [
                        "What questions should I ask my doctor?",
                        "Explain the Grad-CAM heatmap",
                        "How do I export the PDF report?"
                    ]
                }
            else:
                return {
                    "response": (
                        "### 🦴 Diagnostic Feedback Ready\n\n"
                        "To receive customized clinical feedback for your case:\n"
                        "1. Upload a bone radiograph using the upload card above.\n"
                        "2. Click **'Run Diagnostic Analysis'**.\n"
                        "3. I will automatically formulate a detailed radiological summary, clinical notes, and triage advice tailored to your specific findings (Normal, Fracture, Osteoporosis, or Bone Cancer)."
                    ),
                    "suggestions": [
                        "Show procedure guide",
                        "What conditions are supported?",
                        "How does AI detect bone fractures?"
                    ]
                }

        # 14. Doctor Consultation Inquiries
        if any(w in msg for w in ["doctor", "questions to ask", "physician", "consultation", "specialist", "ask my doctor", "surgeon"]):
            pred_key = prediction if prediction in self.DOCTOR_QUESTIONS else "Normal"
            q_list = self.DOCTOR_QUESTIONS[pred_key]
            pred_text = f" for suspected **{pred_key.replace('_', ' ')}**" if prediction else ""
            return {
                "response": (
                    f"### 📋 Key Questions to Ask Your Orthopedic Specialist{pred_text}\n\n"
                    + "\n".join(f"{i+1}. *{q}*" for i, q in enumerate(q_list)) +
                    "\n\n**Additional Clinical Tips:**\n"
                    "- Bring a printed copy of your **OrthoAI Diagnostic PDF Report** to your appointment.\n"
                    "- Note down exact timestamps of when the pain started and what positions alleviate or worsen it."
                ),
                "suggestions": [
                    "What does my diagnosis mean?",
                    "What next steps should I take?",
                    "Export diagnostic PDF report"
                ]
            }

        # 15. General Condition Specific Overviews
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

        # 16. Conversational Fallback & Natural Language Assistant
        return {
            "response": (
                "### 🦴 OrthoAI Interactive Clinical Assistant\n\n"
                "I am your conversational orthopedic assistant and diagnostic guide. Here is what I can assist you with:\n\n"
                "- 📋 **Procedural Navigation**: Step-by-step guidance on image ingestion, DICOM settings, and PACS manipulation.\n"
                "- 🩺 **Scan Interpretation**: Real-time anatomical insights, probability breakdowns, and triage urgency based on your active radiograph.\n"
                "- ❓ **Orthopedic Clinical Q&A**: In-depth explanations for fractures (comminuted, stress, greenstick), DEXA T-scores, healing durations, and surgery vs casts.\n"
                "- 📄 **Documentation**: Archival PDF report generation for physician review.\n\n"
                "Ask any question naturally or tap one of the suggested prompts below."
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
