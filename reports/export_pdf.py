from __future__ import annotations

import io
from pathlib import Path

from reportlab.lib import colors
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import ParagraphStyle, getSampleStyleSheet
from reportlab.lib.units import cm
from reportlab.platypus import Image, Paragraph, SimpleDocTemplate, Spacer, Table, TableStyle

from analytics.statistics import fmt_ts

GREEN, RED = colors.HexColor("#0f3d2e"), colors.HexColor("#e5484d")


def _table(data, col_widths=None, header=True):
    t = Table(data, colWidths=col_widths, repeatRows=1 if header else 0)
    style = [("GRID", (0, 0), (-1, -1), 0.4, colors.HexColor("#c8d3cc")),
             ("FONTSIZE", (0, 0), (-1, -1), 9), ("VALIGN", (0, 0), (-1, -1), "MIDDLE"),
             ("ROWBACKGROUNDS", (0, 1), (-1, -1), [colors.white, colors.HexColor("#f2f6f3")])]
    if header:
        style += [("BACKGROUND", (0, 0), (-1, 0), GREEN), ("TEXTCOLOR", (0, 0), (-1, 0), colors.white),
                  ("FONTNAME", (0, 0), (-1, 0), "Helvetica-Bold")]
    t.setStyle(TableStyle(style))
    return t


def to_pdf_bytes(s: dict, annotated_jpg: bytes | None = None, max_rows: int = 150) -> bytes:
    buf = io.BytesIO()
    doc = SimpleDocTemplate(buf, pagesize=A4, leftMargin=1.8 * cm, rightMargin=1.8 * cm,
                            topMargin=1.6 * cm, bottomMargin=1.6 * cm, title="Animal Detection Report")
    ss = getSampleStyleSheet()
    h1 = ParagraphStyle("h1", parent=ss["Title"], textColor=GREEN, fontSize=20)
    h2 = ParagraphStyle("h2", parent=ss["Heading2"], textColor=GREEN)
    story = [Paragraph(s["project_name"], h1), Paragraph("Detection Report", ss["Heading3"]), Spacer(1, 8)]
    meta = [["Analysis date", s["analysis_date"]], ["Detection mode", s["mode"]],
            ["Source", str(s.get("source_name", ""))], ["Model", str(s.get("model_label", ""))],
            ["Processing time", f"{s.get('processing_seconds', 0):.1f} s"]]
    story += [_table(meta, [4 * cm, 13 * cm], header=False), Spacer(1, 12), Paragraph("Summary", h2)]
    counts = [["Total animals", "Unique species", "Carnivores", "Herbivores", "Omnivores", "Avg. confidence"],
              [s["total_animals"], s["unique_species"], s["carnivores"], s["herbivores"], s["omnivores"],
               f"{s['avg_confidence'] * 100:.1f}%"]]
    story.append(_table(counts))
    if s["carnivores"]:
        story += [Spacer(1, 6), Paragraph(f"<font color='#e5484d'><b>CARNIVORES DETECTED: {s['carnivores']}</b></font>",
                                         ss["Normal"])]
    else:
        story += [Spacer(1, 6), Paragraph("NO CARNIVORES DETECTED", ss["Normal"])]
    if annotated_jpg:
        story += [Spacer(1, 10), Image(io.BytesIO(annotated_jpg), width=14 * cm, height=9 * cm, kind="proportional")]
    story += [Spacer(1, 10), Paragraph("Species-wise statistics", h2)]
    sp = [["Species", "Count"]] + [[k, v] for k, v in s.get("species_counts", {}).items()] or [["-", 0]]
    story.append(_table(sp, [10 * cm, 4 * cm]))
    if s.get("carnivore_timestamps"):
        story += [Spacer(1, 10), Paragraph("Carnivore appearance timestamps", h2)]
        ct = [["Species", "Track ID", "First seen"]] + [[c["species"], c.get("track_id", "-"), fmt_ts(c["first_seen_s"])]
                                                        for c in s["carnivore_timestamps"][:max_rows]]
        story.append(_table(ct, [7 * cm, 3 * cm, 4 * cm]))
    animals = s.get("animals", [])
    if animals:
        story += [Spacer(1, 10), Paragraph("Detections", h2)]
        rows = [["Species", "Diet", "Confidence", "ID", "First seen", "Last seen"]]
        for a in animals[:max_rows]:
            rows.append([a["species"], a["diet"], f"{a['confidence'] * 100:.1f}%", a.get("track_id") or "-",
                         fmt_ts(a.get("first_ts")), fmt_ts(a.get("last_ts"))])
        story.append(_table(rows))
        if len(animals) > max_rows:
            story.append(Paragraph(f"... {len(animals) - max_rows} more rows (see CSV/JSON export).", ss["Italic"]))
    doc.build(story)
    return buf.getvalue()


def save_pdf(s: dict, path: Path, annotated_jpg: bytes | None = None) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(to_pdf_bytes(s, annotated_jpg))
    return path
