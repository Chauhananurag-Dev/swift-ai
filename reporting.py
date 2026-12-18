"""Generate downloadable PDF summaries for predictions and analytics."""

from io import BytesIO

from reportlab.lib import colors
from reportlab.lib.enums import TA_LEFT
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import getSampleStyleSheet, ParagraphStyle
from reportlab.lib.units import mm
from reportlab.platypus import (
    PageBreak,
    Paragraph,
    SimpleDocTemplate,
    Spacer,
    Table,
    TableStyle,
)
from reportlab.graphics.charts.barcharts import HorizontalBarChart, VerticalBarChart
from reportlab.graphics.shapes import Drawing


NAVY = colors.HexColor("#101a31")
BLUE = colors.HexColor("#5f68f2")
MUTED = colors.HexColor("#667085")


def _importance_chart(importance):
    rows = sorted(importance, key=lambda row: row["importance"])
    drawing = Drawing(490, max(125, 31 * len(rows) + 35))
    chart = HorizontalBarChart()
    chart.x = 155
    chart.y = 18
    chart.width = 315
    chart.height = max(90, 31 * len(rows))
    chart.data = [[max(0.0, row["importance"]) for row in rows]]
    chart.categoryAxis.categoryNames = [row["label"] for row in rows]
    chart.categoryAxis.labels.fontName = "Helvetica"
    chart.categoryAxis.labels.fontSize = 8
    chart.valueAxis.labels.fontName = "Helvetica"
    chart.valueAxis.labels.fontSize = 7
    chart.valueAxis.valueMin = 0
    chart.valueAxis.labelTextFormat = "%.1f"
    chart.bars[0].fillColor = BLUE
    chart.bars[0].strokeColor = BLUE
    drawing.add(chart)
    return drawing


def _distribution_chart(distribution):
    drawing = Drawing(490, 190)
    chart = VerticalBarChart()
    chart.x = 36
    chart.y = 34
    chart.width = 435
    chart.height = 135
    chart.data = [distribution["counts"]]
    chart.categoryAxis.categoryNames = distribution["labels"]
    chart.categoryAxis.labels.fontName = "Helvetica"
    chart.categoryAxis.labels.fontSize = 7
    chart.categoryAxis.labels.angle = 25
    chart.valueAxis.labels.fontName = "Helvetica"
    chart.valueAxis.labels.fontSize = 7
    chart.valueAxis.valueMin = 0
    chart.bars[0].fillColor = colors.HexColor("#11b9c9")
    chart.bars[0].strokeColor = colors.HexColor("#11b9c9")
    drawing.add(chart)
    return drawing


def create_pdf_report(
    stats: dict,
    metrics: dict,
    comparison: list[dict],
    importance: list[dict],
    distribution: dict,
    prediction: float,
    inputs: dict,
) -> bytes:
    styles = getSampleStyleSheet()
    styles.add(
        ParagraphStyle(
            name="SwiftTitle",
            parent=styles["Title"],
            fontName="Helvetica-Bold",
            textColor=NAVY,
            fontSize=24,
            alignment=TA_LEFT,
            spaceAfter=8,
        )
    )
    styles.add(
        ParagraphStyle(
            name="SwiftMuted",
            parent=styles["BodyText"],
            textColor=MUTED,
            fontSize=9,
            leading=13,
        )
    )
    output = BytesIO()
    document = SimpleDocTemplate(
        output,
        pagesize=A4,
        rightMargin=18 * mm,
        leftMargin=18 * mm,
        topMargin=17 * mm,
        bottomMargin=17 * mm,
        title="SwiftShip AI Delivery Intelligence Report",
        author="SwiftShip AI",
    )
    story = [
        Paragraph("SwiftShip AI", styles["SwiftTitle"]),
        Paragraph("Delivery intelligence report · dataset-backed analysis", styles["SwiftMuted"]),
        Spacer(1, 8 * mm),
        Paragraph("Prediction summary", styles["Heading2"]),
    ]
    input_rows = [["Estimated delivery", f"{prediction:.1f} minutes"]]
    input_rows.extend(
        [[str(key).replace("_", " ").title(), str(value)] for key, value in inputs.items()]
    )
    input_table = Table(input_rows, colWidths=[72 * mm, 90 * mm])
    input_table.setStyle(
        TableStyle(
            [
                ("BACKGROUND", (0, 0), (-1, 0), NAVY),
                ("TEXTCOLOR", (0, 0), (-1, 0), colors.white),
                ("FONTNAME", (0, 0), (-1, 0), "Helvetica-Bold"),
                ("BACKGROUND", (0, 1), (-1, -1), colors.HexColor("#f4f6fb")),
                ("TEXTCOLOR", (0, 1), (0, -1), MUTED),
                ("GRID", (0, 0), (-1, -1), 0.4, colors.HexColor("#dce2ed")),
                ("PADDING", (0, 0), (-1, -1), 7),
            ]
        )
    )
    story.extend(
        [
            input_table,
            Spacer(1, 7 * mm),
            Paragraph("Dataset and model performance", styles["Heading2"]),
        ]
    )
    metric_rows = [
        ["Deliveries analyzed", str(stats["total_deliveries"])],
        ["Average observed delivery", f"{stats['average_delivery_min']:.1f} min"],
        ["Holdout MAE", f"{metrics['mae']:.2f} min"],
        ["Holdout MSE", f"{metrics['mse']:.2f} min²"],
        ["Holdout RMSE", f"{metrics['rmse']:.2f} min"],
        ["Holdout R²", f"{metrics['r2']:.3f}"],
    ]
    metric_table = Table(
        [["Measure", "Value"]] + metric_rows,
        colWidths=[72 * mm, 90 * mm],
        repeatRows=1,
    )
    metric_table.setStyle(
        TableStyle(
            [
                ("BACKGROUND", (0, 0), (-1, 0), BLUE),
                ("TEXTCOLOR", (0, 0), (-1, 0), colors.white),
                ("ROWBACKGROUNDS", (0, 1), (-1, -1), [colors.white, colors.HexColor("#f4f6fb")]),
                ("GRID", (0, 0), (-1, -1), 0.4, colors.HexColor("#dce2ed")),
                ("PADDING", (0, 0), (-1, -1), 7),
            ]
        )
    )
    story.extend([metric_table, Spacer(1, 5 * mm)])

    story.extend(
        [
            Paragraph("Delay intelligence", styles["Heading2"]),
            _importance_chart(importance),
        ]
    )
    story.extend(
        [
            Paragraph("Delivery-time distribution", styles["Heading2"]),
            _distribution_chart(distribution),
            Spacer(1, 4 * mm),
        ]
    )

    comparison_rows = [["Model", "MAE", "RMSE", "R²"]]
    comparison_rows.extend(
        [
            [
                row["model"],
                f"{row['mae']:.2f}",
                f"{row['rmse']:.2f}",
                f"{row['r2']:.3f}",
            ]
            for row in comparison
        ]
    )
    comparison_table = Table(comparison_rows, colWidths=[57 * mm, 35 * mm, 35 * mm, 35 * mm])
    comparison_table.setStyle(
        TableStyle(
            [
                ("BACKGROUND", (0, 0), (-1, 0), NAVY),
                ("TEXTCOLOR", (0, 0), (-1, 0), colors.white),
                ("GRID", (0, 0), (-1, -1), 0.4, colors.HexColor("#dce2ed")),
                ("PADDING", (0, 0), (-1, -1), 6),
            ]
        )
    )
    story.extend(
        [
            PageBreak(),
            Paragraph("Model comparison", styles["Heading2"]),
            comparison_table,
            Spacer(1, 8 * mm),
            Paragraph(
                "Interpretation: holdout metrics describe this dataset split. "
                "Permutation importance and grouped statistics show predictive "
                "association, not causal effects. Shipment statuses and route "
                "scenarios in the app are simulated; no live GPS or traffic feed is connected.",
                styles["SwiftMuted"],
            ),
        ]
    )

    def draw_page(canvas, doc):
        canvas.saveState()
        canvas.setStrokeColor(colors.HexColor("#e4e8f0"))
        canvas.line(18 * mm, 13 * mm, A4[0] - 18 * mm, 13 * mm)
        canvas.setFont("Helvetica", 8)
        canvas.setFillColor(MUTED)
        canvas.drawString(18 * mm, 8 * mm, "SwiftShip AI · Generated from the bundled delivery dataset")
        canvas.drawRightString(A4[0] - 18 * mm, 8 * mm, f"Page {doc.page}")
        canvas.restoreState()

    document.build(story, onFirstPage=draw_page, onLaterPages=draw_page)
    return output.getvalue()
