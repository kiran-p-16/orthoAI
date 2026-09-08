import os
import datetime
from typing import Dict, Tuple
from reportlab.lib.pagesizes import A4
from reportlab.lib.units import inch
from reportlab.lib import colors
from reportlab.lib.styles import getSampleStyleSheet, ParagraphStyle
from reportlab.lib.enums import TA_CENTER, TA_LEFT, TA_RIGHT
from reportlab.platypus import SimpleDocTemplate, Paragraph, Spacer, Image, Table, TableStyle, KeepTogether

# Professional Color Palette
NAVY = colors.HexColor('#1A365D')
BLUE = colors.HexColor('#2B6CB0')
DARK_GREY = colors.HexColor('#2D3748')
LIGHT_BG = colors.HexColor('#F7FAFC')


def get_risk_level(confidence: float, prediction: str = '') -> Tuple[str, str]:
    """
    Returns risk text and hex color based on confidence and prediction class.
    For 'Normal' predictions, high confidence means LOW risk.
    For disease predictions, high confidence means HIGH risk.

    Args:
        confidence (float): Probability/confidence value between 0.0 and 1.0.
        prediction (str): The predicted class name.

    Returns:
        tuple[str, str]: (risk_text, color_hex)
    """
    is_normal = prediction.lower().replace('_', ' ').strip() in ('normal', '')
    
    if is_normal:
        # For Normal: high confidence = low risk
        if confidence >= 0.7:
            return "LOW", "#38A169"  # Green
        elif confidence >= 0.4:
            return "MODERATE", "#DD6B20"  # Orange
        else:
            return "ELEVATED", "#E53E3E"  # Red - low confidence in Normal is concerning
    else:
        # For disease classes: high confidence = high risk
        if confidence >= 0.7:
            return "HIGH", "#E53E3E"  # Red
        elif confidence >= 0.4:
            return "MODERATE", "#DD6B20"  # Orange
        elif confidence >= 0.1:
            return "LOW", "#38A169"  # Green
        else:
            return "MINIMAL", "#3182CE"  # Blue


def generate_report(
    patient_id: str,
    prediction: str,
    confidence: float,
    probabilities: Dict[str, float],
    original_image_path: str,
    heatmap_image_path: str,
    output_path: str
) -> str:
    """
    Generates a professional medical PDF report.

    Args:
        patient_id (str): Identifier for the patient.
        prediction (str): Primary diagnostic prediction.
        confidence (float): Confidence score for the primary prediction.
        probabilities (dict): Dictionary mapping class names to probabilities.
        original_image_path (str): Path to the original X-ray image.
        heatmap_image_path (str): Path to the Grad-CAM heatmap image.
        output_path (str): Destination path for the generated PDF.

    Returns:
        str: The path to the generated PDF.
    """
    doc = SimpleDocTemplate(
        output_path,
        pagesize=A4,
        rightMargin=36,
        leftMargin=36,
        topMargin=36,
        bottomMargin=36
    )

    styles = getSampleStyleSheet()
    
    # Custom Paragraph Styles
    title_style = ParagraphStyle(
        'Title',
        parent=styles['Heading1'],
        fontName='Helvetica-Bold',
        fontSize=24,
        textColor=NAVY,
        alignment=TA_CENTER,
        spaceAfter=6
    )
    
    subtitle_style = ParagraphStyle(
        'Subtitle',
        parent=styles['Normal'],
        fontName='Helvetica',
        fontSize=12,
        textColor=DARK_GREY,
        alignment=TA_CENTER,
        spaceAfter=24
    )
    
    section_heading = ParagraphStyle(
        'SectionHeading',
        parent=styles['Heading2'],
        fontName='Helvetica-Bold',
        fontSize=14,
        textColor=NAVY,
        spaceBefore=18,
        spaceAfter=12
    )
    
    body_style = ParagraphStyle(
        'Body',
        parent=styles['Normal'],
        fontName='Helvetica',
        fontSize=10,
        textColor=DARK_GREY,
        spaceAfter=10
    )
    
    caption_style = ParagraphStyle(
        'Caption',
        parent=styles['Normal'],
        fontName='Helvetica-Oblique',
        fontSize=9,
        textColor=DARK_GREY,
        alignment=TA_CENTER
    )

    story = []

    # 1. Header
    story.append(Paragraph("OrthoAI Clinical Report", title_style))
    story.append(Paragraph("AI-Powered Bone Disease Diagnostic System", subtitle_style))
    
    timestamp = datetime.datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    
    # 2. Patient Info Card
    patient_data = [
        ["Patient ID:", patient_id, "Report Date:", timestamp],
        ["Imaging Modality:", "Digital X-Ray", "AI Model:", "OrthoAI ResNet50-v1"]
    ]
    
    patient_table = Table(patient_data, colWidths=[1.5*inch, 2*inch, 1.5*inch, 2*inch])
    patient_table.setStyle(TableStyle([
        ('BACKGROUND', (0, 0), (-1, -1), LIGHT_BG),
        ('TEXTCOLOR', (0, 0), (-1, -1), DARK_GREY),
        ('FONTNAME', (0, 0), (0, -1), 'Helvetica-Bold'),
        ('FONTNAME', (2, 0), (2, -1), 'Helvetica-Bold'),
        ('FONTNAME', (1, 0), (1, -1), 'Helvetica'),
        ('FONTNAME', (3, 0), (3, -1), 'Helvetica'),
        ('FONTSIZE', (0, 0), (-1, -1), 10),
        ('ALIGN', (0, 0), (-1, -1), 'LEFT'),
        ('VALIGN', (0, 0), (-1, -1), 'MIDDLE'),
        ('BOX', (0, 0), (-1, -1), 1, colors.HexColor('#E2E8F0')),
        ('INNERGRID', (0, 0), (-1, -1), 0.5, colors.HexColor('#E2E8F0')),
        ('TOPPADDING', (0, 0), (-1, -1), 8),
        ('BOTTOMPADDING', (0, 0), (-1, -1), 8),
        ('LEFTPADDING', (0, 0), (-1, -1), 8),
        ('RIGHTPADDING', (0, 0), (-1, -1), 8),
    ]))
    
    story.append(patient_table)
    story.append(Spacer(1, 20))

    # 3. Diagnostic Result Banner
    risk_text, risk_color = get_risk_level(confidence, prediction)
    
    banner_data = [[f"Primary Diagnosis: {prediction.replace('_', ' ').title()}", f"Confidence: {confidence*100:.1f}%"]]
    banner_table = Table(banner_data, colWidths=[4*inch, 3*inch])
    banner_table.setStyle(TableStyle([
        ('BACKGROUND', (0, 0), (-1, -1), colors.HexColor(risk_color)),
        ('TEXTCOLOR', (0, 0), (-1, -1), colors.white),
        ('FONTNAME', (0, 0), (0, 0), 'Helvetica-Bold'),
        ('FONTNAME', (1, 0), (1, 0), 'Helvetica-Bold'),
        ('FONTSIZE', (0, 0), (-1, -1), 14),
        ('ALIGN', (0, 0), (0, 0), 'LEFT'),
        ('ALIGN', (1, 0), (1, 0), 'RIGHT'),
        ('VALIGN', (0, 0), (-1, -1), 'MIDDLE'),
        ('TOPPADDING', (0, 0), (-1, -1), 12),
        ('BOTTOMPADDING', (0, 0), (-1, -1), 12),
        ('LEFTPADDING', (0, 0), (-1, -1), 12),
        ('RIGHTPADDING', (0, 0), (-1, -1), 12),
    ]))
    
    story.append(banner_table)
    story.append(Spacer(1, 20))

    # 4. Radiological Images
    story.append(Paragraph("Radiological Images", section_heading))
    
    try:
        img_width = 2.4 * inch
        
        orig_img = Image(original_image_path, width=img_width, height=img_width, kind='proportional')
        heat_img = Image(heatmap_image_path, width=img_width, height=img_width, kind='proportional')
        
        img_data = [
            [orig_img, heat_img],
            [Paragraph("Original X-Ray", caption_style), Paragraph("Grad-CAM Heatmap", caption_style)]
        ]
        
        img_table = Table(img_data, colWidths=[3.5*inch, 3.5*inch])
        img_table.setStyle(TableStyle([
            ('ALIGN', (0, 0), (-1, -1), 'CENTER'),
            ('VALIGN', (0, 0), (-1, -1), 'MIDDLE'),
            ('TOPPADDING', (0, 0), (-1, -1), 6),
            ('BOTTOMPADDING', (0, 0), (-1, -1), 6),
        ]))
        
        story.append(KeepTogether([img_table]))
    except Exception as e:
        story.append(Paragraph(f"<i>Error loading images: {str(e)}</i>", body_style))
        
    story.append(Spacer(1, 20))

    # 5. Probability Breakdown Table
    story.append(Paragraph("AI Confidence Analysis", section_heading))
    
    prob_data = [["Condition", "Confidence %", "Risk Level"]]
    
    for cls_name, prob in sorted(probabilities.items(), key=lambda x: x[1], reverse=True):
        risk_lvl, risk_hex = get_risk_level(prob, cls_name)
        prob_data.append([
            cls_name.replace('_', ' ').title(),
            f"{prob*100:.1f}%",
            risk_lvl
        ])
        
    table_styles = [
        ('BACKGROUND', (0, 0), (-1, 0), BLUE),
        ('TEXTCOLOR', (0, 0), (-1, 0), colors.white),
        ('FONTNAME', (0, 0), (-1, 0), 'Helvetica-Bold'),
        ('FONTSIZE', (0, 0), (-1, 0), 11),
        ('ALIGN', (0, 0), (-1, 0), 'CENTER'),
        ('ALIGN', (0, 1), (0, -1), 'LEFT'),
        ('ALIGN', (1, 1), (-1, -1), 'CENTER'),
        ('FONTNAME', (0, 1), (-1, -1), 'Helvetica'),
        ('FONTSIZE', (0, 1), (-1, -1), 10),
        ('BOTTOMPADDING', (0, 0), (-1, -1), 8),
        ('TOPPADDING', (0, 0), (-1, -1), 8),
        ('GRID', (0, 0), (-1, -1), 0.5, colors.HexColor('#CBD5E0')),
    ]
    
    # Apply dynamic colors to the Risk Level column
    for row_idx in range(1, len(prob_data)):
        risk_text_val = prob_data[row_idx][2]
        # Map risk text to colors
        risk_color_map = {'HIGH': '#E53E3E', 'MODERATE': '#DD6B20', 'LOW': '#38A169', 'MINIMAL': '#3182CE', 'ELEVATED': '#E53E3E'}
        hex_col = risk_color_map.get(risk_text_val, '#3182CE')
        table_styles.append(('TEXTCOLOR', (2, row_idx), (2, row_idx), colors.HexColor(hex_col)))
        table_styles.append(('FONTNAME', (2, row_idx), (2, row_idx), 'Helvetica-Bold'))

    prob_table = Table(prob_data, colWidths=[3*inch, 2*inch, 2*inch])
    prob_table.setStyle(TableStyle(table_styles))

    story.append(KeepTogether([prob_table]))
    story.append(Spacer(1, 30))

    # 6. Clinical Notes (Disclaimer)
    disclaimer = "<b>Disclaimer:</b> This report was generated by an AI system. Results should be reviewed and validated by a qualified medical professional. The system is designed to assist, not replace, clinical judgment."
    story.append(Paragraph(disclaimer, body_style))

    # Build the PDF
    def add_page_number(canvas, doc):
        page_num = canvas.getPageNumber()
        text = f"Page {page_num}"
        canvas.saveState()
        canvas.setFont('Helvetica', 9)
        canvas.setFillColor(DARK_GREY)
        canvas.drawRightString(A4[0] - 36, 20, text)
        canvas.restoreState()

    doc.build(story, onFirstPage=add_page_number, onLaterPages=add_page_number)
    
    return output_path
