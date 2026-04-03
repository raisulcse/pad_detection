# PAD_Detector_APP.py

import streamlit as st
from ultralytics import YOLO
from PIL import Image
import numpy as np
import pandas as pd
import cv2
import os
import datetime
import tempfile
import qrcode

from reportlab.lib.pagesizes import A4
from reportlab.pdfgen import canvas
from reportlab.lib import colors
from reportlab.graphics.barcode import code128


# ==============================
# GLOBAL CONFIG
# ==============================
QR_TEXT = "PAD-Net: Towards intelligent diagnosis of peripheral artery disease with a deep learning framework"

FOOTER_TEXT = ("Research Work by: Joint Collaboration of NICVD.Gov.bd, BUET.ac.bd, BD, "
               "Marquette University, USA.")


# ==============================
# SEVERITY FUNCTION
# ==============================
def compute_severity(conf, area_ratio):
    area_score = min(area_ratio / 0.20, 1.0)
    severity_score = 0.6 * conf + 0.4 * area_score

    if severity_score < 0.40:
        grade = "Mild"
    elif severity_score < 0.70:
        grade = "Moderate"
    else:
        grade = "Severe"

    return severity_score, grade


# ==============================
# QR GENERATOR
# ==============================
def generate_qr_image(save_path, qr_text):
    qr = qrcode.QRCode(
        version=2,
        error_correction=qrcode.constants.ERROR_CORRECT_H,
        box_size=10,
        border=2
    )
    qr.add_data(qr_text)
    qr.make(fit=True)
    img = qr.make_image(fill_color="black", back_color="white")
    img.save(save_path)


# ==============================
# ASPECT-RATIO IMAGE DRAWING
# ==============================
def draw_image_preserve_aspect(c, img_path, x, y, max_w, max_h, title=None):
    img_pil = Image.open(img_path)
    orig_w, orig_h = img_pil.size

    aspect_ratio = orig_w / orig_h

    display_w = min(orig_w, max_w)
    display_h = display_w / aspect_ratio

    if display_h > max_h:
        display_h = max_h
        display_w = display_h * aspect_ratio

    if title is not None:
        c.setFont("Helvetica-Bold", 10)
        c.drawString(x, y + display_h + 8, title)

    c.drawImage(img_path, x, y, width=display_w, height=display_h)

    return display_w, display_h


# ==============================
# MULTI-PAGE PDF REPORT GENERATOR
# ==============================
def generate_pad_report_multi(pdf_path, patient_id, patient_name, age, gender,
                              image_reports, conf_thres, model_name, logo_path=None):

    c = canvas.Canvas(pdf_path, pagesize=A4)
    width, height = A4

    timestamp = datetime.datetime.now().strftime("%Y-%m-%d %H:%M:%S")

    # QR only for first page
    qr_path = os.path.join(os.path.dirname(pdf_path), "qr.png")
    generate_qr_image(qr_path, QR_TEXT)

    # ==============================
    # Helper to draw one "image-set"
    # ==============================
    def draw_one_case_block(report, top_y):
        """
        Draw one case block:
        - Detection summary
        - Original+Predicted images
        - Small bounding box table
        Returns the new y position after finishing.
        """

        image_name = report["image_name"]
        original_img_path = report["original_path"]
        annotated_img_path = report["annotated_path"]
        df = report["df"]

        total_boxes = len(df)
        mild_count = (df["Severity_Grade"] == "Mild").sum() if total_boxes > 0 else 0
        moderate_count = (df["Severity_Grade"] == "Moderate").sum() if total_boxes > 0 else 0
        severe_count = (df["Severity_Grade"] == "Severe").sum() if total_boxes > 0 else 0
        max_conf = df["Confidence"].max() if total_boxes > 0 else 0

               
        c.setFont("Helvetica-Bold", 9)
        c.drawString(50, top_y, "Detection Summary")
        c.line(50, top_y - 5, 450, top_y - 5)

        # ---- Detection summary ----
        c.setFont("Helvetica", 8)
        c.drawString(
            50, top_y - 14,
            f"Detections: {total_boxes}  [Mild: {mild_count}  Moderate: {moderate_count}  Severe: {severe_count}]"
            f"   Max Confidence: {max_conf:.3f}"
        )

        # ---- Images ----
        img_y = top_y - 240
        max_img_height = 200
        max_img_width = 250

        draw_image_preserve_aspect(
            c, original_img_path, 50, img_y,
            max_img_width, max_img_height, "Original"
        )

        draw_image_preserve_aspect(
            c, annotated_img_path, 320, img_y,
            max_img_width, max_img_height, "Predicted"
        )

        # ---- Table ----
        table_y = img_y - 20

        c.setFont("Helvetica-Bold", 8)
        c.drawString(50, table_y, "Bounding Box Info")
        table_y -= 10

        headers = ["ID", "Conf", "Grade", "x1", "y1", "x2", "y2"]
        x_positions = [50, 80, 140, 210, 260, 310, 360]

        c.setFont("Helvetica-Bold", 7)
        for h, x in zip(headers, x_positions):
            c.drawString(x, table_y, h)

        c.line(50, table_y - 3, 420, table_y - 3)

        c.setFont("Helvetica", 7)
        y = table_y - 12

        for _, row in df.iterrows():
            if y < (table_y - 80):  # keep table short
                break

            c.drawString(50, y, str(int(row["SL"])))
            c.drawString(80, y, f"{row['Confidence']:.3f}")
            c.drawString(140, y, str(row["Severity_Grade"]))
            c.drawString(210, y, str(int(row["x1"])))
            c.drawString(260, y, str(int(row["y1"])))
            c.drawString(310, y, str(int(row["x2"])))
            c.drawString(360, y, str(int(row["y2"])))
            y -= 10

        # return next y position
        return y - 30

    # ======================================================
    # PAGE 1 (FULL REPORT WITH HEADER)
    # ======================================================
    first_report = image_reports[0]

    # QR (only page 1)
    c.drawImage(qr_path, width - 140, height - 110, width=80, height=80)

    # Logo
    logo_size = 80
    if logo_path and os.path.exists(logo_path):
        c.drawImage(logo_path, 50, height - 110, width=logo_size, height=logo_size)

    # Title
    title_text = "Peripheral Artery Disease Report"
    c.setFont("Helvetica-Bold", 18)

    title_x = 50 + (logo_size + 10 if (logo_path and os.path.exists(logo_path)) else 0)
    c.drawString(title_x, height - 60, title_text)

    text_width = c.stringWidth(title_text, "Helvetica-Bold", 18)
    c.setStrokeColor(colors.black)
    c.setLineWidth(1)
    c.line(title_x, height - 65, title_x + text_width, height - 65)

    # Patient Info
    c.setFont("Helvetica", 8)
    meta_y = height - 75

    c.drawString(135, meta_y, f"Patient ID : {patient_id}")
    c.drawString(135, meta_y - 10, f"Patient Name: {patient_name}")
    c.drawString(135, meta_y - 20, f"AGE: {age}     Gender: {gender}")
    c.drawString(135, meta_y - 30, f"Report Generation Time: {timestamp} Threshold: {conf_thres}")

    # Barcode
    barcode = code128.Code128(patient_id, barHeight=15, barWidth=1.1)
    barcode_x = 120
    barcode_y = height - 125
    barcode.drawOn(c, barcode_x, barcode_y)

    c.setFont("Helvetica", 8)
    c.drawCentredString(barcode_x + barcode.width / 2, barcode_y - 12, patient_id)

    # Draw first case as full large block
    c.setFont("Helvetica-Bold", 10)
    summary_y = meta_y - 80
    c.drawString(50, summary_y, "Detection Summary")
    c.line(50, summary_y - 5, 450, summary_y - 5)

    # Large images for page 1
    df = first_report["df"]
    total_boxes = len(df)
    mild_count = (df["Severity_Grade"] == "Mild").sum() if total_boxes > 0 else 0
    moderate_count = (df["Severity_Grade"] == "Moderate").sum() if total_boxes > 0 else 0
    severe_count = (df["Severity_Grade"] == "Severe").sum() if total_boxes > 0 else 0
    max_conf = df["Confidence"].max() if total_boxes > 0 else 0

    c.setFont("Helvetica", 9)
    c.drawString(
        50, summary_y - 18,
        f"Total Detected Region : {total_boxes}  [Mild: {mild_count} Moderate: {moderate_count} Severe: {severe_count}] Max Conf: {max_conf:.3f}"
    )

    # Large images (page 1)
    images_y = summary_y - 370
    max_img_height = 350
    max_img_width = 260

    draw_image_preserve_aspect(c, first_report["original_path"], 40, images_y,
                               max_img_width, max_img_height, "Original Image")

    draw_image_preserve_aspect(c, first_report["annotated_path"], 310, images_y,
                               max_img_width, max_img_height, "PAD Predicted by PAD-Net")

    # Large table (page 1)
    table_y = images_y - 40
    c.setFont("Helvetica-Bold", 10)
    c.drawString(50, table_y, "Bounding Box Report (Sorted by Confidence)")
    table_y -= 15

    headers = ["ID", "Class", "Conf", "Area%", "Score", "Grade", "x1", "y1", "x2", "y2"]
    x_positions = [50, 80, 150, 200, 250, 300, 360, 400, 440, 480]

    c.setFont("Helvetica-Bold", 8)
    for h, x in zip(headers, x_positions):
        c.drawString(x, table_y, h)

    c.line(50, table_y - 4, width - 50, table_y - 4)

    c.setFont("Helvetica", 7)
    y = table_y - 14

    for _, row in df.iterrows():
        if y < 60:
            break
        c.drawString(50, y, str(int(row["SL"])))
        c.drawString(80, y, str(row["Class"]))
        c.drawString(150, y, f"{row['Confidence']:.3f}")
        c.drawString(200, y, f"{row['Area_Ratio']*100:.2f}")
        c.drawString(250, y, f"{row['Severity_Score']:.3f}")
        c.drawString(300, y, str(row["Severity_Grade"]))
        c.drawString(360, y, str(int(row["x1"])))
        c.drawString(400, y, str(int(row["y1"])))
        c.drawString(440, y, str(int(row["x2"])))
        c.drawString(480, y, str(int(row["y2"])))
        y -= 11

    # Footer page 1
    c.setFont("Helvetica", 8)
    c.setFillColor(colors.gray)
    c.drawRightString(width - 50, 35, FOOTER_TEXT)

    # ======================================================
    # PAGE 2+ (TWO IMAGE-SETS PER PAGE)
    # ======================================================
    remaining = image_reports[1:]

    for i in range(0, len(remaining), 2):
        c.showPage()

        # barcode only
        barcode = code128.Code128(patient_id, barHeight=20, barWidth=1.2)
        barcode_x = 50
        barcode_y = height - 60
        barcode.drawOn(c, barcode_x-15, barcode_y)

        c.setFont("Helvetica", 9)
        c.drawString(50, barcode_y - 15, f"Patient ID: {patient_id}")

        # start drawing blocks
        y_cursor = height - 100

        pair = remaining[i:i+2]

        for report in pair:
            y_cursor = draw_one_case_block(report, y_cursor)

        # footer
        c.setFont("Helvetica", 8)
        c.setFillColor(colors.gray)
        c.drawRightString(width - 50, 35, FOOTER_TEXT)

    c.save()

# ==============================
# MODEL LOADING
# ==============================
@st.cache_resource
def load_model():
    return YOLO("best.pt")  # change if needed


model = load_model()


# ==============================
# STREAMLIT UI
# ==============================
st.title("PAD-Net: PAD Detection Web App (beta)")

st.subheader("Patient Information")
st.markdown("---")  # underline / separator

col1, col2 = st.columns(2)
with col1:
    patient_id = st.text_input("Patient ID", "PT-123456")
with col2:
    patient_name = st.text_input("Patient Name", "MR. ..............")

col3, col4 = st.columns(2)
with col3:
    age = st.text_input("Age", "XX")
with col4:
    gender = st.selectbox("Gender", ["Male", "Female", "Other"])

st.subheader("Upload Images")
uploaded_files = st.file_uploader(
    "Upload multiple angiography images of a single patient",
    type=["jpg", "jpeg", "png"],
    accept_multiple_files=True
)

conf_thres = st.slider("Confidence Threshold", 0.0, 1.0, 0.25)


# ==============================
# PROCESS MULTIPLE IMAGES
# ==============================
if uploaded_files is not None and len(uploaded_files) > 0:

    with tempfile.TemporaryDirectory() as tmpdir:

        image_reports = []

        for idx, uploaded_file in enumerate(uploaded_files):

            img = Image.open(uploaded_file).convert("RGB")
            img_np = np.array(img)

            H, W = img_np.shape[:2]
            img_area = H * W

            results = model.predict(img_np, imgsz=640, conf=conf_thres)
            r = results[0]
            boxes = r.boxes

            annotated = img_np.copy()

            if boxes is not None and len(boxes) > 0:
                det_list = []

                for i in range(len(boxes)):
                    x1, y1, x2, y2 = boxes.xyxy[i].cpu().numpy()
                    conf = float(boxes.conf[i].cpu().numpy())
                    cls_id = int(boxes.cls[i].cpu().numpy())
                    cls_name = r.names[cls_id]

                    box_area = (x2 - x1) * (y2 - y1)
                    area_ratio = box_area / img_area

                    severity_score, grade = compute_severity(conf, area_ratio)

                    det_list.append([
                        cls_name, conf,
                        int(x1), int(y1), int(x2), int(y2),
                        float(area_ratio),
                        float(severity_score),
                        grade
                    ])

                df = pd.DataFrame(det_list, columns=[
                    "Class", "Confidence", "x1", "y1", "x2", "y2",
                    "Area_Ratio", "Severity_Score", "Severity_Grade"
                ])

                df = df.sort_values(by="Confidence", ascending=False).reset_index(drop=True)
                df["SL"] = df.index + 1

                df = df[[
                    "SL", "Class", "Confidence",
                    "Area_Ratio", "Severity_Score", "Severity_Grade",
                    "x1", "y1", "x2", "y2"
                ]]

                # Draw bounding boxes
                for _, row in df.iterrows():
                    box_id = int(row["SL"])
                    x1, y1, x2, y2 = int(row["x1"]), int(row["y1"]), int(row["x2"]), int(row["y2"])
                    conf = float(row["Confidence"])
                    cls_name = row["Class"]

                    cv2.rectangle(annotated, (x1, y1), (x2, y2), (0, 255, 0), 3)
                    label = f"#{box_id} {cls_name} {conf:.2f}"
                    cv2.putText(
                        annotated, label,
                        (x1, max(25, y1 - 10)),
                        cv2.FONT_HERSHEY_SIMPLEX, 1,
                        (255, 0, 0), 3
                    )

            else:
                df = pd.DataFrame(columns=[
                    "SL", "Class", "Confidence",
                    "Area_Ratio", "Severity_Score", "Severity_Grade",
                    "x1", "y1", "x2", "y2"
                ])

            # Display results for each image
            st.markdown(f"## Image {idx+1}: {uploaded_file.name}")

            col1, col2 = st.columns(2)
            with col1:
                st.image(img_np, caption="Original Image", use_column_width=True)
            with col2:
                st.image(annotated, caption="Predicted by PAD-Net", use_column_width=True)

            if len(df) > 0:
                st.subheader("Detection Table")
                st.dataframe(df)
            else:
                st.warning("No PAD detected in this image.")

            st.divider()

            # Save images into tmpdir for PDF
            original_path = os.path.join(tmpdir, f"original_{idx}.jpg")
            annotated_path = os.path.join(tmpdir, f"annotated_{idx}.jpg")

            cv2.imwrite(original_path, cv2.cvtColor(img_np, cv2.COLOR_RGB2BGR))
            cv2.imwrite(annotated_path, cv2.cvtColor(annotated, cv2.COLOR_RGB2BGR))

            image_reports.append({
                "image_name": uploaded_file.name,
                "original_path": original_path,
                "annotated_path": annotated_path,
                "df": df
            })

        # Generate ONE PDF for all images
        pdf_path = os.path.join(tmpdir, "PAD_Report_ALL.pdf")

        logo_path = "hospital_logo.jpg"  # Put your logo in same folder

        generate_pad_report_multi(
            pdf_path=pdf_path,
            patient_id=patient_id,
            patient_name=patient_name,
            age=age,
            gender=gender,
            image_reports=image_reports,
            conf_thres=conf_thres,
            model_name="PAD-Net",
            logo_path=logo_path
        )

        with open(pdf_path, "rb") as f:
            pdf_bytes = f.read()

        st.download_button(
            label="Download Full Patient PAD Report (PDF)",
            data=pdf_bytes,
            file_name=f"Peripheral_Artery_Disease_Report_{patient_id}.pdf",
            mime="application/pdf"
        )