import io
from datetime import datetime

import pandas as pd
from PIL import Image

TITLE = "Typhidot IgM/IgG Test Photograph Report"

DISCLAIMER = ("This report was produced by an AI-assisted image reading tool. It is intended to support, not replace, "
              "reading by trained laboratory staff. Every result must be confirmed by a person before it is used. "
              "It is not a clinical validation or an authorization for autonomous diagnostic use.")

RESULT_NOTE = ("A Positive or Negative is shown only when every check passes: the result window is found, one card is in the photograph, "
               "the image model is very sure of the line result (score 0.95 or above for Positive, 0.05 or below for Negative), and the specimen ID "
               "is verified. Anything else is marked Review with the reason. The tool never forces a Positive or Negative. "
               "It does not check whether the control (C) line is present, so confirm the control line is visible on every result.")

VALIDATION_TITLE = "How accurate is this?"
VALIDATION_ROWS = [
    ("Test set", "189 photographs (94 Positive, 95 Negative) that were never used for training, scored once with the settings fixed beforehand."),
    ("Sent to Review", "13.8% of photographs (26 of 189)."),
    ("Called Positive", "77 photographs: 74 were Positive and 3 were Negative. Correct 96.1% (95% CI 89.2 to 98.7)."),
    ("Called Negative", "86 photographs: 81 were Negative and 5 were Positive. Correct 94.2% (95% CI 87.1 to 97.5)."),
    ("Positives missed", "5 of 94 Positives (5.3%, 95% CI 2.3 to 11.9) were called Negative. These were faint lines."),
]
VALIDATION_NOTE = ("Results are against the laboratory's own labels. Some labels may be wrong, and in the fresh set the Positive label was taken from the "
                   "folder name. The sample is small, so the true rates could be better or worse. A Negative result is not a standalone result: "
                   "a person must confirm it. This is a research prototype and not a clinical validation.")


def lines_text(x):
    if x["call"] == "No window found":
        return "result window not found"
    return x["pattern"] or "not read"


def id_text(x):
    if not x["specimen_id"]:
        return "not verified"
    return f"{x['specimen_id']} ({x['specimen_id_source']})"


def summary_counts(results):
    f = [r["row"]["final_result"] for r in results]
    return {"photos": len(f), "positive": f.count("Positive"), "negative": f.count("Negative"), "invalid": f.count("Invalid"), "review": f.count("Review")}


def results_frame(results):
    rows = []
    for r in results:
        x = r["row"]
        rows.append({
            "File": r["name"],
            "Result": x["final_result"].upper(),
            "Lines seen": lines_text(x),
            "Specimen ID": id_text(x),
            "Barcode": x["barcode_id"] or "not read",
            "Handwritten ID": x["handwritten_id"] or "none read",
            "Needs review": "Yes" if x["final_result"] in ("Review", "Invalid") else "No",
            "Reason": x["final_reason"],
            "Photo quality": x.get("quality_note") or "ok",
        })
    return pd.DataFrame(rows)


def annotated_jpeg(img_rgb, max_w=1400, quality=85):
    im = Image.fromarray(img_rgb)
    if im.width > max_w:
        im = im.resize((max_w, int(im.height * max_w / im.width)))
    buf = io.BytesIO()
    im.save(buf, "JPEG", quality=quality)
    return buf.getvalue()


def facts_for(x):
    return [("Result", x["final_result"].upper()),
            ("Lines seen", lines_text(x)),
            ("Specimen ID", id_text(x)),
            ("Barcode", x["barcode_id"] or "not read"),
            ("Handwritten ID", x["handwritten_id"] or "none read"),
            ("Why", x["final_reason"])]


def build_docx(results, title=TITLE, operator=""):
    from docx import Document
    from docx.enum.text import WD_ALIGN_PARAGRAPH
    from docx.shared import Inches, Pt, RGBColor

    doc = Document()
    st = doc.styles["Normal"]
    st.font.name = "Times New Roman"
    st.font.size = Pt(12)
    for s in doc.sections:
        s.left_margin = s.right_margin = Inches(0.9)
        s.top_margin = s.bottom_margin = Inches(0.8)

    def heading(text):
        p = doc.add_paragraph()
        r = p.add_run(text)
        r.bold = True
        r.font.size = Pt(14)
        r.font.color.rgb = RGBColor(0x2E, 0x75, 0xB6)
        r.font.name = "Times New Roman"

    p = doc.add_paragraph()
    p.alignment = WD_ALIGN_PARAGRAPH.CENTER
    r = p.add_run(title)
    r.bold = True
    r.font.size = Pt(18)
    r.font.color.rgb = RGBColor(0x0B, 0x4F, 0x4A)
    p = doc.add_paragraph()
    p.alignment = WD_ALIGN_PARAGRAPH.CENTER
    p.add_run(datetime.now().strftime("%d %B %Y, %H:%M")).italic = True
    if operator:
        p = doc.add_paragraph()
        p.alignment = WD_ALIGN_PARAGRAPH.CENTER
        p.add_run(f"Prepared by: {operator}")

    c = summary_counts(results)
    heading("1. Summary")
    doc.add_paragraph(f"{c['photos']} photograph(s) were analysed: {c['positive']} positive, {c['negative']} negative and "
                      f"{c['review']} marked for review. Photographs marked review need a person to check them before a result is used.")
    doc.add_paragraph(RESULT_NOTE)
    t = doc.add_table(rows=1, cols=5)
    t.style = "Table Grid"
    for i, h in enumerate(["File", "Result", "Lines seen", "Specimen ID", "Reason"]):
        t.rows[0].cells[i].text = h
        t.rows[0].cells[i].paragraphs[0].runs[0].bold = True
    for r in results:
        x = r["row"]
        cells = t.add_row().cells
        for i, v in enumerate([r["name"], x["final_result"].upper(), lines_text(x), id_text(x), x["final_reason"]]):
            cells[i].text = v
    doc.add_paragraph()

    heading("2. Photograph Details")
    for k, r in enumerate(results, 1):
        x = r["row"]
        p = doc.add_paragraph()
        p.add_run(f"2.{k} {r['name']}: {x['final_result'].upper()}").bold = True
        p.paragraph_format.keep_with_next = True
        im = Image.open(io.BytesIO(r["jpeg"]))
        scale = min(5.6 / im.width, 4.6 / im.height)
        doc.add_picture(io.BytesIO(r["jpeg"]), width=Inches(im.width * scale), height=Inches(im.height * scale))
        doc.paragraphs[-1].alignment = WD_ALIGN_PARAGRAPH.CENTER
        doc.paragraphs[-1].paragraph_format.keep_with_next = True
        if r.get("window_jpeg"):
            wim = Image.open(io.BytesIO(r["window_jpeg"]))
            ws = min(5.0 / wim.width, 1.4 / wim.height)
            doc.add_picture(io.BytesIO(r["window_jpeg"]), width=Inches(wim.width * ws), height=Inches(wim.height * ws))
            doc.paragraphs[-1].alignment = WD_ALIGN_PARAGRAPH.CENTER
            doc.paragraphs[-1].paragraph_format.keep_with_next = True
        t = doc.add_table(rows=0, cols=2)
        t.style = "Table Grid"
        for a, b in facts_for(x):
            cells = t.add_row().cells
            cells[0].text, cells[1].text = a, b
            cells[0].paragraphs[0].runs[0].bold = True
        doc.add_paragraph()

    heading("3. Important Notice")
    doc.add_paragraph(DISCLAIMER)
    buf = io.BytesIO()
    doc.save(buf)
    return buf.getvalue()


def build_pdf(results, title=TITLE, operator=""):
    from reportlab.lib import colors
    from reportlab.lib.pagesizes import letter
    from reportlab.lib.styles import ParagraphStyle, getSampleStyleSheet
    from reportlab.lib.units import inch
    from reportlab.platypus import Image as RLImage, KeepTogether, Paragraph, SimpleDocTemplate, Spacer, Table, TableStyle

    ss = getSampleStyleSheet()
    body = ParagraphStyle("b", parent=ss["Normal"], fontName="Times-Roman", fontSize=11, leading=14)
    small = ParagraphStyle("s", parent=body, fontSize=9.5, leading=12)
    h1 = ParagraphStyle("h1", parent=body, fontName="Times-Bold", fontSize=14, textColor=colors.HexColor("#0F766E"), spaceBefore=10, spaceAfter=6)
    ttl = ParagraphStyle("t", parent=body, fontName="Times-Bold", fontSize=18, leading=24, alignment=1, textColor=colors.HexColor("#0B4F4A"), spaceAfter=6)
    cen = ParagraphStyle("c", parent=body, alignment=1, textColor=colors.HexColor("#555555"))
    buf = io.BytesIO()
    doc = SimpleDocTemplate(buf, pagesize=letter, leftMargin=0.8 * inch, rightMargin=0.8 * inch, topMargin=0.7 * inch, bottomMargin=0.7 * inch)
    story = [Paragraph(title, ttl), Paragraph(datetime.now().strftime("%d %B %Y, %H:%M"), cen)]
    if operator:
        story.append(Paragraph(f"Prepared by: {operator}", cen))
    c = summary_counts(results)
    story += [Paragraph("1. Summary", h1),
              Paragraph(f"{c['photos']} photograph(s) were analysed: {c['positive']} positive, {c['negative']} negative and "
                        f"{c['review']} marked for review. Photographs marked review need a person to check them before a result is used.", body),
              Spacer(1, 4), Paragraph(RESULT_NOTE, small), Spacer(1, 8)]
    data = [["File", "Result", "Lines seen", "Specimen ID", "Reason"]]
    for r in results:
        x = r["row"]
        data.append([Paragraph(r["name"], small), x["final_result"].upper(), Paragraph(lines_text(x), small), Paragraph(id_text(x), small), Paragraph(x["final_reason"], small)])
    t = Table(data, colWidths=[1.4 * inch, 0.75 * inch, 1.1 * inch, 1.4 * inch, 2.2 * inch], repeatRows=1)
    t.setStyle(TableStyle([("GRID", (0, 0), (-1, -1), 0.5, colors.HexColor("#999999")), ("FONTNAME", (0, 0), (-1, 0), "Times-Bold"),
                           ("FONTNAME", (0, 1), (-1, -1), "Times-Roman"), ("FONTSIZE", (0, 0), (-1, -1), 9.5), ("VALIGN", (0, 0), (-1, -1), "TOP")]))
    story += [t, Paragraph("2. Photograph Details", h1)]
    for k, r in enumerate(results, 1):
        x = r["row"]
        im = Image.open(io.BytesIO(r["jpeg"]))
        scale = min(5.6 * inch / im.width, 4.2 * inch / im.height)
        block = [Paragraph(f"<b>2.{k} {r['name']}: {x['final_result'].upper()}</b>", body), Spacer(1, 4),
                 RLImage(io.BytesIO(r["jpeg"]), width=im.width * scale, height=im.height * scale), Spacer(1, 4)]
        if r.get("window_jpeg"):
            wim = Image.open(io.BytesIO(r["window_jpeg"]))
            ws = min(5.0 * inch / wim.width, 1.3 * inch / wim.height)
            block += [RLImage(io.BytesIO(r["window_jpeg"]), width=wim.width * ws, height=wim.height * ws), Spacer(1, 4)]
        ft = Table([[a, Paragraph(b, small)] for a, b in facts_for(x)], colWidths=[1.6 * inch, 4.6 * inch])
        ft.setStyle(TableStyle([("GRID", (0, 0), (-1, -1), 0.5, colors.HexColor("#999999")), ("FONTNAME", (0, 0), (0, -1), "Times-Bold"),
                                ("FONTSIZE", (0, 0), (-1, -1), 9.5), ("VALIGN", (0, 0), (-1, -1), "TOP")]))
        block += [ft, Spacer(1, 12)]
        story.append(KeepTogether(block))
    story += [Paragraph("3. Important Notice", h1), Paragraph(DISCLAIMER, body)]
    doc.build(story)
    return buf.getvalue()
