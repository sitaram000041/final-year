"""Build the 9-slide project-review deck.

Outputs:
    docs/Tomato_Leaf_Project_Review.pptx
    docs/ppt_assets/segmentation_panels.png
"""
from pathlib import Path

from PIL import Image, ImageDraw, ImageFont
from pptx import Presentation
from pptx.chart.data import CategoryChartData
from pptx.dml.color import RGBColor
from pptx.enum.chart import XL_CHART_TYPE, XL_LABEL_POSITION
from pptx.enum.shapes import MSO_SHAPE
from pptx.enum.text import MSO_ANCHOR, PP_ALIGN
from pptx.oxml.ns import qn
from pptx.util import Inches, Pt
from lxml import etree

# ---------------------------------------------------------------- palette
INK = RGBColor(0x1E, 0x23, 0x28)
SLATE = RGBColor(0x3F, 0x4A, 0x56)
MUTED = RGBColor(0x6B, 0x72, 0x80)
RED = RGBColor(0xC0, 0x39, 0x2B)
RED_DARK = RGBColor(0x8E, 0x2A, 0x20)
RED_SOFT = RGBColor(0xFB, 0xEA, 0xE7)
GREEN = RGBColor(0x2E, 0x7D, 0x32)
GREEN_SOFT = RGBColor(0xE9, 0xF5, 0xEC)
AMBER = RGBColor(0xB4, 0x53, 0x09)
AMBER_SOFT = RGBColor(0xFD, 0xF3, 0xE3)
BLUE = RGBColor(0x1D, 0x4E, 0xD8)
BLUE_SOFT = RGBColor(0xE8, 0xEF, 0xFC)
WHITE = RGBColor(0xFF, 0xFF, 0xFF)
SOFT = RGBColor(0xF7, 0xF4, 0xF0)
LINE = RGBColor(0xE4, 0xDE, 0xD6)
FONT = "Segoe UI"

ROOT = Path(__file__).resolve().parent.parent
ASSETS = ROOT / "docs" / "ppt_assets"
ASSETS.mkdir(parents=True, exist_ok=True)


# ---------------------------------------------------------------- helpers
def _rgb_hex(color):
    return "%02X%02X%02X" % (color[0], color[1], color[2])


def card(slide, x, y, w, h, fill=WHITE, line=LINE, radius=0.09, line_w=0.75):
    shape = slide.shapes.add_shape(
        MSO_SHAPE.ROUNDED_RECTANGLE, Inches(x), Inches(y), Inches(w), Inches(h)
    )
    shape.adjustments[0] = radius
    shape.fill.solid()
    shape.fill.fore_color.rgb = fill
    if line is None:
        shape.line.fill.background()
    else:
        shape.line.color.rgb = line
        shape.line.width = Pt(line_w)
    shape.shadow.inherit = False
    shape.text_frame.text = ""
    return shape


def set_bullet(p, char="\u2022", color=RED, font="Arial", indent=0.22):
    pPr = p._p.get_or_add_pPr()
    emu = int(indent * 914400)
    pPr.set("marL", str(emu))
    pPr.set("indent", "-%d" % emu)
    buClr = etree.SubElement(pPr, qn("a:buClr"))
    srgb = etree.SubElement(buClr, qn("a:srgbClr"))
    srgb.set("val", _rgb_hex(color))
    buFont = etree.SubElement(pPr, qn("a:buFont"))
    buFont.set("typeface", font)
    buChar = etree.SubElement(pPr, qn("a:buChar"))
    buChar.set("char", char)


def add_paras(slide, x, y, w, h, paras, anchor=MSO_ANCHOR.TOP, wrap=True):
    tb = slide.shapes.add_textbox(Inches(x), Inches(y), Inches(w), Inches(h))
    tf = tb.text_frame
    tf.word_wrap = wrap
    tf.vertical_anchor = anchor
    tf.margin_left = 0
    tf.margin_right = 0
    tf.margin_top = 0
    tf.margin_bottom = 0
    for i, spec in enumerate(paras):
        p = tf.paragraphs[0] if i == 0 else tf.add_paragraph()
        p.alignment = spec.get("align", PP_ALIGN.LEFT)
        if spec.get("space_before") is not None:
            p.space_before = Pt(spec["space_before"])
        if spec.get("space_after") is not None:
            p.space_after = Pt(spec["space_after"])
        if spec.get("line_spacing") is not None:
            p.line_spacing = spec["line_spacing"]
        if spec.get("bullet"):
            set_bullet(
                p,
                char=spec.get("bullet_char", "\u2022"),
                color=spec.get("bullet_color", RED),
                font=spec.get("bullet_font", "Arial"),
            )
        runs = spec.get("runs")
        if runs is None:
            runs = [(spec.get("text", ""), spec.get("bold", False),
                     spec.get("color", INK), spec.get("size", 13))]
        for text, bold, color, size in runs:
            r = p.add_run()
            r.text = text
            r.font.size = Pt(size)
            r.font.bold = bold
            r.font.color.rgb = color
            r.font.name = spec.get("font", FONT)
    return tb


def add_text(slide, x, y, w, h, text, size=13, bold=False, color=INK,
             align=PP_ALIGN.LEFT, anchor=MSO_ANCHOR.TOP, spacing=None,
             font=FONT):
    lines = str(text).split("\n")
    paras = [dict(text=ln, size=size, bold=bold, color=color, align=align,
                  line_spacing=spacing, font=font, space_after=0)
             for ln in lines]
    return add_paras(slide, x, y, w, h, paras, anchor=anchor)


def header(slide, kicker, title, num, footer=None, title_size=27):
    card(slide, 0.7, 0.44, 0.085, 0.86, fill=RED, line=None, radius=0.5)
    add_text(slide, 0.95, 0.38, 11.4, 0.3, kicker.upper(), size=10, bold=True,
             color=RED)
    add_text(slide, 0.95, 0.65, 11.5, 0.62, title, size=title_size, bold=True,
             color=INK)
    bar = slide.shapes.add_shape(MSO_SHAPE.RECTANGLE, Inches(0.7), Inches(7.0),
                                 Inches(11.93), Inches(0.008))
    bar.fill.solid()
    bar.fill.fore_color.rgb = LINE
    bar.line.fill.background()
    bar.shadow.inherit = False
    add_text(slide, 0.7, 7.1, 10.05, 0.24,
             footer or "Disease-Region-Aware Tomato Leaf Framework  \u00b7  Final Year Project Review",
             size=8, color=MUTED)
    add_text(slide, 12.1, 7.1, 0.55, 0.24, "%02d" % num, size=8.5, bold=True,
             color=RED, align=PP_ALIGN.RIGHT)


def chip(slide, x, y, w, h, title, sub, fill=WHITE, line=LINE, tcolor=INK,
         title_size=11, sub_size=8.2, radius=0.12):
    card(slide, x, y, w, h, fill=fill, line=line, radius=radius)
    add_text(slide, x + 0.12, y + h * 0.24, w - 0.24, 0.5, title,
             size=title_size, bold=True, color=tcolor, spacing=0.95)
    if sub:
        add_text(slide, x + 0.12, y + h * 0.56, w - 0.24, 0.32, sub,
                 size=sub_size, color=MUTED, spacing=0.95)


def arrow(slide, x, y, w=0.3, h=0.2, color=RED):
    a = slide.shapes.add_shape(MSO_SHAPE.RIGHT_ARROW, Inches(x), Inches(y),
                               Inches(w), Inches(h))
    a.fill.solid()
    a.fill.fore_color.rgb = color
    a.line.fill.background()
    a.shadow.inherit = False
    return a


def set_cell_border(cell, color=LINE, width=0.75):
    """Thin, light border so the table does not fall back to heavy black lines."""
    tcPr = cell._tc.get_or_add_tcPr()
    for tag in ("a:lnL", "a:lnR", "a:lnT", "a:lnB"):
        for el in tcPr.findall(qn(tag)):
            tcPr.remove(el)
    # insert in reverse so the final child order is lnL, lnR, lnT, lnB
    for tag in ("a:lnB", "a:lnT", "a:lnR", "a:lnL"):
        ln = etree.Element(qn(tag))
        ln.set("w", str(int(width * 12700)))
        ln.set("cap", "flat")
        ln.set("cmpd", "sng")
        ln.set("algn", "ctr")
        fill = etree.SubElement(ln, qn("a:solidFill"))
        clr = etree.SubElement(fill, qn("a:srgbClr"))
        clr.set("val", _rgb_hex(color))
        dash = etree.SubElement(ln, qn("a:prstDash"))
        dash.set("val", "solid")
        tcPr.insert(0, ln)


def make_table(slide, x, y, rows, col_widths, row_h=0.42, font_size=10.2,
               header_fill=RED, highlight=(), aligns=None):
    nrows, ncols = len(rows), len(rows[0])
    width = sum(col_widths)
    gframe = slide.shapes.add_table(nrows, ncols, Inches(x), Inches(y),
                                    Inches(width), Inches(row_h * nrows))
    table = gframe.table
    # remove the default blue table style so our fills are the only styling
    tblPr = table._tbl.tblPr
    for el in tblPr.findall(qn("a:tableStyleId")):
        tblPr.remove(el)
    table.first_row = False
    table.horz_banding = False
    for i, wd in enumerate(col_widths):
        table.columns[i].width = Inches(wd)
    for r in range(nrows):
        table.rows[r].height = Inches(row_h)
        for c in range(ncols):
            cell = table.cell(r, c)
            cell.margin_left = Inches(0.1)
            cell.margin_right = Inches(0.08)
            cell.margin_top = Inches(0.02)
            cell.margin_bottom = Inches(0.02)
            cell.vertical_anchor = MSO_ANCHOR.MIDDLE
            cell.fill.solid()
            if r == 0:
                cell.fill.fore_color.rgb = header_fill
            elif r in highlight:
                cell.fill.fore_color.rgb = GREEN_SOFT
            elif r % 2 == 0:
                cell.fill.fore_color.rgb = SOFT
            else:
                cell.fill.fore_color.rgb = WHITE
            set_cell_border(cell)
            tf = cell.text_frame
            tf.word_wrap = True
            p = tf.paragraphs[0]
            align = PP_ALIGN.LEFT
            if aligns:
                align = aligns[c]
            p.alignment = align
            run = p.add_run()
            run.text = str(rows[r][c])
            run.font.size = Pt(font_size)
            run.font.name = FONT
            if r == 0:
                run.font.bold = True
                run.font.color.rgb = WHITE
            elif r in highlight:
                run.font.bold = True
                run.font.color.rgb = GREEN
            else:
                run.font.color.rgb = SLATE
    return table


def num_badge(slide, x, y, d, label, fill=RED, color=WHITE, size=12):
    o = slide.shapes.add_shape(MSO_SHAPE.OVAL, Inches(x), Inches(y),
                               Inches(d), Inches(d))
    o.fill.solid()
    o.fill.fore_color.rgb = fill
    o.line.fill.background()
    o.shadow.inherit = False
    tf = o.text_frame
    tf.margin_left = 0
    tf.margin_right = 0
    tf.margin_top = 0
    tf.margin_bottom = 0
    tf.vertical_anchor = MSO_ANCHOR.MIDDLE
    p = tf.paragraphs[0]
    p.alignment = PP_ALIGN.CENTER
    r = p.add_run()
    r.text = label
    r.font.size = Pt(size)
    r.font.bold = True
    r.font.color.rgb = color
    r.font.name = FONT


# ---------------------------------------------------------------- figure
def build_segmentation_figure():
    src_img = ROOT / "data/TLID_split/test/4-PowderyMildew_Miner/IMG_09_4.jpg"
    src_cam = ROOT / "outputs/gradcam_resnet18/correct_class4_pred4_IMG_09_4.jpg"
    src_mask = ROOT / "outputs/pseudo_masks/test/4-PowderyMildew_Miner/IMG_09_4.png"

    W = 448
    orig = Image.open(src_img).convert("RGB").resize((W, W), Image.LANCZOS)
    cam = Image.open(src_cam).convert("RGB").resize((W, W), Image.LANCZOS)
    mask = Image.open(src_mask).convert("L").resize((W, W), Image.NEAREST)
    overlay = orig.copy()
    red_layer = Image.new("RGB", (W, W), (192, 57, 43))
    overlay.paste(red_layer, (0, 0), mask.point(lambda v: int(v * 0.55)))
    panels = [(orig, "Input leaf"), (cam, "Grad-CAM heatmap"),
              (mask.convert("RGB"), "Pseudo-mask"), (overlay, "Region overlay")]

    margin, gap, label_h = 10, 22, 46
    canvas_w = margin * 2 + W * 4 + gap * 3
    canvas_h = margin * 2 + label_h + W
    canvas = Image.new("RGB", (canvas_w, canvas_h), (255, 255, 255))
    draw = ImageDraw.Draw(canvas)

    font_path = Path("C:/Windows/Fonts/segoeuib.ttf")
    if not font_path.exists():
        font_path = Path("C:/Windows/Fonts/arialbd.ttf")
    font = ImageFont.truetype(str(font_path), 23)

    for i, (img, label) in enumerate(panels):
        x = margin + i * (W + gap)
        y = margin + label_h
        canvas.paste(img, (x, y))
        draw.rectangle([x, y, x + W - 1, y + W - 1], outline=(220, 214, 206), width=3)
        tw = draw.textlength(label, font=font)
        draw.text((x + (W - tw) / 2, margin + 8), label, font=font, fill=(30, 35, 40))

    out = ASSETS / "segmentation_panels.png"
    canvas.save(out)
    return out


# ---------------------------------------------------------------- slides
def slide_title(prs):
    s = prs.slides.add_slide(prs.slide_layouts[6])
    panel = s.shapes.add_shape(MSO_SHAPE.RECTANGLE, Inches(8.55), Inches(0),
                               Inches(4.783), Inches(7.5))
    panel.fill.solid()
    panel.fill.fore_color.rgb = RED
    panel.line.fill.background()
    panel.shadow.inherit = False

    add_text(s, 0.9, 0.95, 7.2, 0.3, "FINAL YEAR PROJECT  \u00b7  PROJECT REVIEW",
             size=10.5, bold=True, color=RED)
    add_text(s, 0.88, 1.28, 7.25, 2.25,
             "Disease-Region-Aware Deep Learning Framework for Tomato Leaf Disease Recognition and Unknown Image Detection",
             size=31, bold=True, color=INK, spacing=0.92)
    rule = s.shapes.add_shape(MSO_SHAPE.RECTANGLE, Inches(0.9), Inches(3.72),
                              Inches(1.5), Inches(0.045))
    rule.fill.solid()
    rule.fill.fore_color.rgb = RED
    rule.line.fill.background()
    rule.shadow.inherit = False
    add_text(s, 0.9, 3.92, 7.0, 0.75,
             "One strong CNN, disease-region segmentation, region-aware fusion, and unknown-image rejection \u2014 in one working demo.",
             size=13.5, color=SLATE, spacing=1.1)

    card(s, 0.85, 5.15, 7.0, 1.52, fill=SOFT, line=None)
    rows = [("PRESENTED BY", "Your Name  \u00b7  Roll No."),
            ("GUIDE", "Prof. <Guide Name>"),
            ("DEPARTMENT", "Computer Science & Engineering"),
            ("DATE", "10 December 2026")]
    for i, (k, v) in enumerate(rows):
        yy = 5.28 + i * 0.34
        add_text(s, 1.05, yy, 1.45, 0.25, k, size=8, bold=True, color=MUTED)
        add_text(s, 2.5, yy - 0.02, 5.1, 0.28, v, size=10.5, bold=(i == 0), color=INK)

    add_text(s, 9.05, 1.05, 3.8, 0.3, "AT A GLANCE", size=10, bold=True,
             color=RGBColor(0xFF, 0xD9, 0xD2))
    stats = [("15,254", "leaf images  \u00b7  7 classes"),
             ("77.43%", "test accuracy  \u00b7  baseline 75.52%"),
             ("0.9999", "AUROC  \u00b7  unknown detection"),
             ("11.44M", "parameters  \u00b7  33.9 ms on CPU")]
    for i, (big, small) in enumerate(stats):
        yy = 1.62 + i * 1.33
        add_text(s, 9.05, yy, 3.75, 0.55, big, size=27, bold=True, color=WHITE)
        add_text(s, 9.05, yy + 0.58, 3.6, 0.3, small, size=9.2,
                 color=RGBColor(0xFB, 0xE2, 0xDE))
        if i < 3:
            ln = s.shapes.add_shape(MSO_SHAPE.RECTANGLE, Inches(9.05),
                                    Inches(yy + 1.13), Inches(3.45), Inches(0.01))
            ln.fill.solid()
            ln.fill.fore_color.rgb = RGBColor(0xDD, 0x71, 0x63)
            ln.line.fill.background()
            ln.shadow.inherit = False
    add_text(s, 9.05, 6.62, 3.7, 0.35, "Review \u00b7 December 2026",
             size=8.5, color=RGBColor(0xFB, 0xE2, 0xDE))


def slide_problem(prs):
    s = prs.slides.add_slide(prs.slide_layouts[6])
    header(s, "01 \u00b7 Problem", "A classifier that only gives a name is not enough", 2)

    problems = [
        ("Guesses anyway",
         "Softmax must return one of 7 classes. A flower or potato leaf becomes \u201cBacterial Spot\u201d with high confidence."),
        ("No \u201cwhere\u201d",
         "A class name does not show the farmer which part of the leaf is diseased. There is no visual evidence."),
        ("No pixel labels",
         "TLID provides image-level labels only, so a supervised segmentation network cannot be trained directly."),
        ("Weak classes stay weak",
         "WhiteFly has 87 test images (F1 0.31). Flat classes also hide that classes 4\u20135 are disease combinations."),
    ]
    for i, (t, b) in enumerate(problems):
        col, row = i % 2, i // 2
        x = 0.7 + col * 3.78
        y = 1.62 + row * 2.13
        card(s, x, y, 3.56, 1.95)
        num_badge(s, x + 0.22, y + 0.22, 0.36, "!", fill=RED_SOFT,
                  color=RED, size=12)
        add_text(s, x + 0.7, y + 0.23, 2.65, 0.35, t, size=13.5, bold=True,
                 color=INK)
        add_text(s, x + 0.22, y + 0.72, 3.12, 1.1, b, size=11, color=SLATE,
                 spacing=1.05)

    card(s, 8.45, 1.62, 4.2, 2.6)
    add_text(s, 8.68, 1.78, 3.7, 0.3, "THE BASE PAPER", size=9.5, bold=True,
             color=MUTED)
    rows = [("Models", "5 CNNs compared \u2014 best ResNet18, 71.80%"),
            ("Output", "one label, nothing else"),
            ("Localisation", "not provided"),
            ("Unknown images", "not handled")]
    for i, (k, v) in enumerate(rows):
        yy = 2.13 + i * 0.5
        add_text(s, 8.68, yy, 1.15, 0.25, k, size=8.5, bold=True, color=MUTED)
        add_text(s, 9.85, yy - 0.01, 2.6, 0.4, v, size=9.8, bold=True,
                 color=SLATE, spacing=0.95)
        if i < 3:
            ln = s.shapes.add_shape(MSO_SHAPE.RECTANGLE, Inches(8.68),
                                    Inches(yy + 0.42), Inches(3.75), Inches(0.008))
            ln.fill.solid()
            ln.fill.fore_color.rgb = LINE
            ln.line.fill.background()
            ln.shadow.inherit = False

    card(s, 8.45, 4.45, 4.2, 2.22, fill=RED, line=None)
    add_text(s, 8.7, 4.63, 3.7, 0.3, "OUR GOAL", size=9.5, bold=True,
             color=RGBColor(0xFF, 0xD9, 0xD2))
    add_text(s, 8.7, 4.98, 3.7, 1.5,
             "Turn a classifier into a region-aware system that shows where the disease is \u2014 and says \u201cI don\u2019t know\u201d when the image does not belong.",
             size=12.5, bold=True, color=WHITE, spacing=1.12)


def slide_objectives(prs):
    s = prs.slides.add_slide(prs.slide_layouts[6])
    header(s, "02 \u00b7 Objectives & contributions", "What this project adds", 3)

    items = [
        ("01", "One best CNN",
         "Replace the five-model comparison with a single, evidence-based ResNet18 baseline.",
         "75.52% baseline"),
        ("02", "Weakly-supervised masks",
         "Grad-CAM turns the trained classifier into 15,254 segmentation masks \u2014 no manual pixel labels.",
         "15,254 masks"),
        ("03", "Region-aware fusion",
         "Whole-leaf and disease-region features are combined before the final classification.",
         "+1.91 pp accuracy"),
        ("04", "Unknown rejection + app",
         "Mahalanobis distance rejects non-tomato images; a Streamlit app shows the result.",
         "AUROC 0.9999"),
    ]
    for i, (num, title, body, tag) in enumerate(items):
        x = 0.7 + i * 3.04
        card(s, x, 1.62, 2.83, 3.62)
        add_text(s, x + 0.22, 1.8, 1.2, 0.45, num, size=21, bold=True, color=RED)
        add_text(s, x + 0.22, 2.32, 2.4, 0.62, title, size=14.5, bold=True,
                 color=INK, spacing=0.98)
        add_text(s, x + 0.22, 3.12, 2.42, 1.3, body, size=10.4, color=SLATE,
                 spacing=1.08)
        card(s, x + 0.22, 4.5, 1.85, 0.42, fill=RED_SOFT, line=None, radius=0.25)
        add_text(s, x + 0.22, 4.58, 1.85, 0.26, tag, size=8.6, bold=True,
                 color=RED, align=PP_ALIGN.CENTER)

    card(s, 0.7, 5.55, 11.93, 1.02, fill=RED, line=None)
    add_text(s, 0.98, 5.72, 1.2, 0.3, "NOVELTY", size=9.5, bold=True,
             color=RGBColor(0xFF, 0xD9, 0xD2))
    add_text(s, 0.98, 5.98, 9.7, 0.45,
             "The segmented region is not only drawn on the image \u2014 it is used as an input to the classifier and evaluated.",
             size=12.5, bold=True, color=WHITE)
    add_text(s, 10.75, 5.86, 1.7, 0.35, "1 CNN  \u00b7  3 modules", size=9,
             bold=True, color=WHITE, align=PP_ALIGN.RIGHT)


def slide_dataset(prs):
    s = prs.slides.add_slide(prs.slide_layouts[6])
    header(s, "03 \u00b7 Data", "TLID: 15,254 images, 7 classes, no pixel masks", 4)

    card(s, 0.7, 1.6, 7.35, 4.05)
    add_text(s, 0.95, 1.76, 5.8, 0.3, "Images per class (all splits)", size=11,
             bold=True, color=SLATE)
    chart_data = CategoryChartData()
    chart_data.categories = ["Healthy", "Miner", "Bact. spot", "Powd. mild.",
                             "PM+Miner", "BS+Miner", "WhiteFly"]
    chart_data.add_series("Images", (2688, 2255, 2395, 2181, 2361, 2502, 872))
    gf = s.shapes.add_chart(XL_CHART_TYPE.COLUMN_CLUSTERED, Inches(0.9),
                            Inches(2.1), Inches(6.95), Inches(3.3), chart_data)
    ch = gf.chart
    ch.has_title = False
    ch.has_legend = False
    ch.font.size = Pt(9)
    ch.font.name = FONT
    ch.font.color.rgb = SLATE
    plot = ch.plots[0]
    plot.gap_width = 55
    plot.has_data_labels = True
    dl = plot.data_labels
    dl.font.size = Pt(8)
    dl.font.color.rgb = MUTED
    dl.position = XL_LABEL_POSITION.OUTSIDE_END
    ser = plot.series[0]
    ser.format.fill.solid()
    ser.format.fill.fore_color.rgb = RED
    ser.format.line.fill.background()
    va = ch.value_axis
    va.minimum_scale = 0
    va.maximum_scale = 3200
    va.major_unit = 500
    va.has_major_gridlines = True
    va.major_gridlines.format.line.color.rgb = LINE
    va.major_gridlines.format.line.width = Pt(0.6)
    va.format.line.fill.background()
    va.tick_labels.font.size = Pt(8)
    ch.category_axis.tick_labels.font.size = Pt(8.2)
    ch.category_axis.format.line.color.rgb = LINE

    card(s, 8.25, 1.6, 4.38, 1.9)
    add_text(s, 8.48, 1.75, 3.7, 0.3, "DATASET", size=9.5, bold=True, color=MUTED)
    facts = [("15,254", "images in total"), ("7", "disease classes"),
             ("80 / 10 / 10", "12,204  \u00b7  1,526  \u00b7  1,524")]
    for i, (big, small) in enumerate(facts):
        yy = 2.08 + i * 0.45
        add_text(s, 8.48, yy, 1.55, 0.35, big, size=14, bold=True, color=RED)
        add_text(s, 10.15, yy + 0.06, 2.3, 0.28, small, size=9, color=SLATE)

    card(s, 8.25, 3.7, 4.38, 1.95)
    add_text(s, 8.48, 3.85, 3.7, 0.3, "PREPROCESSING", size=9.5, bold=True,
             color=MUTED)
    pre = [("Resize 224\u00d7224", " + ImageNet normalisation"),
           ("Augmentation", ": flip, \u00b110\u00b0 rotation, colour jitter"),
           ("Test / validation", ": resize + normalise only")]
    paras = []
    for i, (b, rest) in enumerate(pre):
        paras.append(dict(runs=[(b, True, SLATE, 10), (rest, False, SLATE, 10)],
                          bullet=True, bullet_color=RED, space_after=5,
                          line_spacing=1.05))
    add_paras(s, 8.48, 4.18, 3.95, 1.25, paras)

    card(s, 0.7, 5.85, 11.93, 0.78, fill=AMBER_SOFT, line=None)
    add_text(s, 0.95, 5.99, 11.4, 0.55,
             "Only image-level labels exist \u2014 so the segmentation module must learn from weak (Grad-CAM) supervision.",
             size=11, bold=True, color=AMBER)


def slide_architecture(prs):
    s = prs.slides.add_slide(prs.slide_layouts[6])
    header(s, "04 \u00b7 Proposed pipeline", "Five modules, one end-to-end system", 5)

    # training lane
    card(s, 0.7, 1.55, 11.93, 2.22, fill=SOFT, line=None)
    add_text(s, 0.92, 1.68, 5.2, 0.28, "TRAINING  \u00b7  OFFLINE ON COLAB T4",
             size=9, bold=True, color=RED)
    train = [("TLID images", "15,254  \u00b7  7 classes"),
             ("ResNet18", "baseline  \u00b7  75.52%"),
             ("Grad-CAM", "15,254 pseudo-masks"),
             ("U-Net", "IoU 0.27  \u00b7  Dice 0.63"),
             ("Fused model", "77.43%")]
    for i, (t, sub) in enumerate(train):
        x = 0.92 + i * 2.3
        chip(s, x, 2.02, 1.98, 1.2, t, sub, fill=WHITE, line=LINE)
        if i < 4:
            arrow(s, x + 2.0, 2.52)

    # inference lane
    card(s, 0.7, 3.95, 11.93, 2.15, fill=WHITE, line=LINE)
    add_text(s, 0.92, 4.08, 5.2, 0.28, "INFERENCE  \u00b7  STREAMLIT DEMO",
             size=9, bold=True, color=GREEN)
    infer = [("Leaf photo", "upload or camera"),
             ("Preprocess", "224  \u00b7  normalise"),
             ("U-Net", "disease region"),
             ("Fusion", "7 classes + confidence"),
             ("OOD gate", "Mahalanobis"),
             ("Output", "name  \u00b7  region  \u00b7  warning")]
    for i, (t, sub) in enumerate(infer):
        x = 0.86 + i * 1.94
        chip(s, x, 4.42, 1.7, 1.18, t, sub, fill=WHITE,
             line=LINE, tcolor=INK, title_size=10.2, sub_size=8)
        if i < 5:
            arrow(s, x + 1.72, 4.9, w=0.2, h=0.16, color=GREEN)

    add_text(s, 0.7, 6.3, 11.93, 0.5,
             "Saved artefacts: 3 model checkpoints  \u00b7  OOD statistics (class means, shared precision, threshold).",
             size=9.5, color=MUTED)
    add_text(s, 8.2, 6.3, 4.42, 0.5,
             "Every inference runs all five modules in under a second.",
             size=9.5, color=MUTED, align=PP_ALIGN.RIGHT)


def slide_segmentation(prs, figure):
    s = prs.slides.add_slide(prs.slide_layouts[6])
    header(s, "05 \u00b7 Module 1 \u2014 segmentation",
           "Teaching a U-Net without pixel labels", 6)

    steps = [
        ("Grad-CAM on the trained baseline",
         "Highlights the pixels that pushed ResNet18 toward its predicted class."),
        ("Automatic pseudo-masks",
         "15,254 masks generated for train / validation / test \u2014 no manual annotation."),
        ("U-Net reproduces them",
         "Encoder\u2013decoder with skip connections; loss = BCE + Dice."),
    ]
    for i, (t, b) in enumerate(steps):
        y = 1.64 + i * 1.03
        num_badge(s, 0.7, y + 0.02, 0.4, str(i + 1), fill=RED, color=WHITE,
                  size=11.5)
        add_text(s, 1.24, y, 4.35, 0.32, t, size=12, bold=True, color=INK)
        add_text(s, 1.24, y + 0.34, 4.35, 0.6, b, size=9.8, color=SLATE,
                 spacing=1.02)

    met = [("IoU", "0.2716"), ("Dice", "0.6310"), ("U-Net size", "1.93 M")]
    for i, (k, v) in enumerate(met):
        x = 0.7 + i * 1.62
        card(s, x, 4.85, 1.48, 0.86, fill=SOFT, line=None)
        add_text(s, x + 0.12, 4.95, 1.24, 0.24, k, size=8.2, bold=True,
                 color=MUTED)
        add_text(s, x + 0.12, 5.2, 1.24, 0.36, v, size=14, bold=True,
                 color=RED)

    img_w = 6.55
    img_h = img_w / (1846 / 514)
    s.shapes.add_picture(str(figure), Inches(5.8), Inches(1.64),
                         Inches(img_w), Inches(img_h))
    add_text(s, 5.8, 1.68 + img_h + 0.05, img_w, 0.5,
             "Real output: Powdery Mildew + Miner. Grad-CAM and the pseudo-mask both concentrate on the diseased tip.",
             size=8.6, color=MUTED, spacing=1.0)

    card(s, 0.7, 6.02, 11.93, 0.72, fill=AMBER_SOFT, line=None)
    add_text(s, 0.95, 6.14, 11.4, 0.5,
             "Honest limitation: weak labels + thin disease spots \u2192 IoU 0.27. Dice 0.63 still shows useful overlap; this is reported, not hidden.",
             size=10.2, bold=True, color=AMBER)


def slide_fusion(prs):
    s = prs.slides.add_slide(prs.slide_layouts[6])
    header(s, "06 \u00b7 Module 2 \u2014 proposed method",
           "Disease-region-aware feature fusion", 7)

    # global branch
    card(s, 0.75, 1.6, 3.95, 1.02, fill=WHITE, line=LINE)
    add_text(s, 0.95, 1.71, 3.5, 0.24, "GLOBAL BRANCH", size=8.2, bold=True,
             color=RED)
    add_text(s, 0.95, 1.95, 3.5, 0.3, "ResNet18 on the full leaf", size=12.5,
             bold=True, color=INK)
    add_text(s, 0.95, 2.26, 3.5, 0.25, "\u2192  512-d feature vector", size=9.2,
             color=MUTED)

    # local branch
    card(s, 0.75, 2.92, 3.95, 1.02, fill=WHITE, line=LINE)
    add_text(s, 0.95, 3.03, 3.5, 0.24, "LOCAL BRANCH", size=8.2, bold=True,
             color=GREEN)
    add_text(s, 0.95, 3.27, 3.5, 0.3, "RegionEncoder on the mask", size=12.5,
             bold=True, color=INK)
    add_text(s, 0.95, 3.58, 3.5, 0.25,
             "\u2192  128-d feature vector", size=9.2, color=MUTED)

    arrow(s, 4.78, 1.98, w=0.6, h=0.25)
    arrow(s, 4.78, 3.3, w=0.6, h=0.25)

    # concat
    card(s, 5.5, 1.6, 1.95, 2.34, fill=RED, line=None)
    add_text(s, 5.62, 2.02, 1.7, 0.3, "CONCAT", size=8.5, bold=True,
             color=RGBColor(0xFF, 0xD9, 0xD2), align=PP_ALIGN.CENTER)
    add_text(s, 5.62, 2.55, 1.7, 0.45, "640-d", size=24, bold=True,
             color=WHITE, align=PP_ALIGN.CENTER)
    add_text(s, 5.62, 3.1, 1.7, 0.28, "512 + 128", size=9, color=WHITE,
             align=PP_ALIGN.CENTER)

    arrow(s, 7.52, 2.65, w=0.38, h=0.22)
    card(s, 7.98, 1.98, 2.25, 1.55, fill=SOFT, line=None)
    add_text(s, 8.15, 2.18, 1.95, 0.3, "CLASSIFIER", size=8.2, bold=True,
             color=MUTED)
    add_text(s, 8.15, 2.52, 1.95, 0.42, "FC 256", size=17, bold=True, color=INK)
    add_text(s, 8.15, 2.98, 1.95, 0.3, "\u2192  7 classes", size=10, color=SLATE)

    arrow(s, 10.3, 2.65, w=0.38, h=0.22)
    card(s, 10.76, 1.98, 1.87, 1.55, fill=GREEN_SOFT, line=None)
    add_text(s, 10.9, 2.18, 1.6, 0.3, "OUTPUT", size=8.2, bold=True,
             color=GREEN)
    add_text(s, 10.9, 2.5, 1.6, 0.75, "Disease\n+ confidence", size=12.5,
             bold=True, color=INK, spacing=1.0)

    add_text(s, 0.75, 4.05, 3.95, 0.45,
             "Input = 4 channels: mask + (image \u00d7 mask) \u2192 background removed.",
             size=8.6, color=MUTED, spacing=1.0)
    add_text(s, 5.5, 4.05, 4.7, 0.45,
             "Backbone initialised from the trained baseline: epoch 1 starts at 72.8%, not ~50%.",
             size=8.6, color=MUTED, spacing=1.0)

    stats = [("75.52% \u2192 77.43%", "test accuracy  \u00b7  +1.91 pp"),
             ("0.7103 \u2192 0.7242", "macro-F1  \u00b7  +0.0139"),
             ("+0.26 M", "parameters  \u00b7  +2.3%  \u00b7  33.9 ms CPU")]
    for i, (big, small) in enumerate(stats):
        x = 0.7 + i * 4.01
        card(s, x, 4.72, 3.82, 1.12, fill=SOFT, line=None)
        add_text(s, x + 0.2, 4.86, 3.45, 0.4, big, size=16.5, bold=True,
                 color=RED)
        add_text(s, x + 0.2, 5.32, 3.45, 0.3, small, size=9, color=SLATE)

    card(s, 0.7, 6.02, 11.93, 0.73, fill=BLUE_SOFT, line=None)
    add_text(s, 0.95, 6.14, 11.4, 0.5,
             "Proof study (ready to run): fused_zero with a blank mask vs fused_real with the true mask \u2014 same architecture and weights; only the mask changes.",
             size=10, bold=True, color=BLUE)


def slide_ood(prs):
    s = prs.slides.add_slide(prs.slide_layouts[6])
    header(s, "07 \u00b7 Module 3 \u2014 trust",
           "Saying \u201cI don\u2019t know\u201d \u2014 and showing the result", 8)

    rows = [["Method", "AUROC", "FPR@95"],
            ["Energy", "0.1581", "1.0000"],
            ["MSP", "0.3377", "0.9423"],
            ["Mahalanobis  (selected)", "0.9999", "0.0000"],
            ["KNN", "0.9366", "0.2474"]]
    make_table(s, 0.7, 1.6, rows, [2.95, 1.55, 1.55], row_h=0.42,
               font_size=10.5, highlight=(3,),
               aligns=[PP_ALIGN.LEFT, PP_ALIGN.CENTER, PP_ALIGN.CENTER])
    add_text(s, 0.7, 3.88, 6.2, 0.3,
             "300 Oxford Flowers images used as the unknown set.", size=8.6,
             color=MUTED)

    card(s, 0.7, 4.25, 6.25, 1.1, fill=SOFT, line=None)
    add_text(s, 0.92, 4.38, 5.85, 0.3,
             "score(x) = min  (f \u2212 \u03bc\u1d9c)\u1d40 \u03a3\u207b\u00b9 (f \u2212 \u03bc\u1d9c)",
             size=12.5, bold=True, color=INK)
    add_text(s, 0.92, 4.74, 5.85, 0.45,
             "Threshold = 95th percentile of known validation scores \u2192 about 5% false alarms by design.",
             size=8.6, color=MUTED, spacing=1.0)

    card(s, 0.7, 5.55, 6.25, 1.2, fill=AMBER_SOFT, line=None)
    add_text(s, 0.92, 5.67, 5.85, 0.95,
             "Finding: softmax scores fail on flowers (AUROC 0.16 / 0.34) because the model is overconfident. Feature-space distance is not fooled.",
             size=9.5, bold=True, color=AMBER, spacing=1.05)

    card(s, 7.3, 1.6, 5.33, 2.55)
    add_text(s, 7.53, 1.76, 4.9, 0.3, "HOW IT WORKS", size=9.5, bold=True,
             color=MUTED)
    steps = [("1", "Extract the 512-d ResNet18 feature for the input image."),
             ("2", "Measure Mahalanobis distance to the nearest class centre."),
             ("3", "If the score is above the threshold, label the image \u201cUnknown\u201d.")]
    for i, (n, b) in enumerate(steps):
        y = 2.12 + i * 0.62
        num_badge(s, 7.53, y, 0.3, n, fill=RED, color=WHITE, size=9)
        add_text(s, 7.95, y - 0.02, 4.45, 0.55, b, size=10, color=SLATE,
                 spacing=1.02)

    card(s, 7.3, 4.35, 5.33, 2.4)
    add_text(s, 7.53, 4.5, 4.9, 0.3, "STREAMLIT DEMO", size=9.5, bold=True,
             color=MUTED)
    demo = ["Red overlay on the segmented disease region",
            "Disease name + confidence (top prediction)",
            "Region percentage as a simple severity signal",
            "Clear warning when the image is unknown"]
    paras = []
    for d in demo:
        paras.append(dict(text=d, size=10, color=SLATE, bullet=True,
                          bullet_char="\u2713", bullet_color=GREEN,
                          bullet_font="Segoe UI Symbol", space_after=6,
                          line_spacing=1.0))
    add_paras(s, 7.53, 4.88, 4.85, 1.7, paras)


def slide_results(prs):
    s = prs.slides.add_slide(prs.slide_layouts[6])
    header(s, "08 \u00b7 Results & conclusion",
           "What we achieved \u2014 and what comes next", 9,
           footer="Thank you  \u00b7  questions welcome")

    rows = [["Component", "Metric", "Result"],
            ["Baseline ResNet18", "Accuracy / macro-F1", "75.52%  /  0.7103"],
            ["Fused model (proposed)", "Accuracy / macro-F1", "77.43%  /  0.7242"],
            ["U-Net segmentation", "IoU / Dice", "0.2716  /  0.6310"],
            ["Unknown detection", "AUROC / FPR@95", "0.9999  /  0.0000"],
            ["Efficiency", "Parameters / CPU latency", "11.44 M  /  33.9 ms"]]
    make_table(s, 0.7, 1.6, rows, [2.75, 2.4, 2.55], row_h=0.44,
               font_size=10.2, highlight=(2,))

    card(s, 8.55, 1.6, 4.08, 2.64, fill=RED, line=None)
    add_text(s, 8.8, 1.76, 3.6, 0.3, "BOTTOM LINE", size=9.5, bold=True,
             color=RGBColor(0xFF, 0xD9, 0xD2))
    lines = [("+1.91 pp", " accuracy for only +2.3% parameters"),
             ("0.9999", " AUROC \u2014 unknown images rejected"),
             ("5 modules", " working together in one app")]
    for i, (big, rest) in enumerate(lines):
        y = 2.16 + i * 0.66
        add_paras(s, 8.8, y, 3.55, 0.55,
                  [dict(runs=[(big, True, WHITE, 15), (rest, False, WHITE, 9.5)],
                        line_spacing=1.0)])

    blocks = [
        ("DELIVERED", GREEN, GREEN_SOFT,
         [("Baseline and fused model trained, evaluated and compared.", "\u2713"),
          ("15,254 masks + U-Net with IoU / Dice reported.", "\u2713"),
          ("Four OOD methods compared; best one deployed.", "\u2713"),
          ("Working Streamlit demo with region and warning.", "\u2713")]),
        ("LIMITATIONS", AMBER, AMBER_SOFT,
         [("Weak supervision: IoU 0.27, no true pixel labels.", "!"),
          ("One OOD set (flowers); WhiteFly has 87 test images.", "!"),
          ("Single 80/10/10 split \u2014 5-fold CV still pending.", "!")]),
        ("NEXT STEPS", BLUE, BLUE_SOFT,
         [("Ablation: fused_zero vs fused_real (proof).", "\u2192"),
          ("Multi-label: 4 heads; Miner 2,255 \u2192 7,118 samples.", "\u2192"),
          ("Pretrained backbone + TTA; SAM masks; 5-fold CV.", "\u2192")]),
    ]
    for i, (title, color, fill, items) in enumerate(blocks):
        x = 0.7 + i * 4.01
        card(s, x, 4.5, 3.82, 2.32, fill=fill, line=None)
        add_text(s, x + 0.2, 4.63, 3.4, 0.3, title, size=9, bold=True,
                 color=color)
        paras = []
        for text, mark in items:
            paras.append(dict(text=text, size=8.9, color=SLATE, bullet=True,
                              bullet_char=mark, bullet_color=color,
                              bullet_font="Segoe UI Symbol", space_after=4.5,
                              line_spacing=0.98))
        add_paras(s, x + 0.2, 4.98, 3.45, 1.72, paras)


def main():
    figure = build_segmentation_figure()
    prs = Presentation()
    prs.slide_width = Inches(13.333)
    prs.slide_height = Inches(7.5)
    slide_title(prs)
    slide_problem(prs)
    slide_objectives(prs)
    slide_dataset(prs)
    slide_architecture(prs)
    slide_segmentation(prs, figure)
    slide_fusion(prs)
    slide_ood(prs)
    slide_results(prs)
    out = ROOT / "docs" / "Tomato_Leaf_Project_Review.pptx"
    prs.save(out)
    print("saved", out, out.stat().st_size // 1024, "KB")


if __name__ == "__main__":
    main()
