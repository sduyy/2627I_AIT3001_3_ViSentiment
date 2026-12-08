from pathlib import Path
from PIL import Image
from pptx import Presentation
from pptx.dml.color import RGBColor
from pptx.enum.shapes import MSO_CONNECTOR, MSO_SHAPE
from pptx.enum.text import MSO_ANCHOR, PP_ALIGN
from pptx.oxml import parse_xml
from pptx.oxml.ns import nsdecls
from pptx.util import Inches, Pt

# ==============================================================================
# CẤU HÌNH ĐƯỜNG DẪN & BẢNG MÀU (TỐI GIẢN HỌC THUẬT: MONOCHROME SLATE + 1 MÀU NHẤN NAVY)
# ==============================================================================
ROOT = Path(__file__).resolve().parent.parent
FIG_DIR = ROOT / "outputs" / "figures"
OUT_PPTX = ROOT / "outputs" / "ViSentiment_PhoBERT_ABSA_Slides.pptx"

FONT_NAME = "Segoe UI"  # Hỗ trợ tiếng Việt chuẩn trên Windows; đổi sang "Arial" nếu dùng macOS

C_NAVY = RGBColor(0x1E, 0x29, 0x3B)       # Xám than đậm (Tiêu đề, header bảng)
C_BLUE = RGBColor(0x1E, 0x3A, 0x5F)       # 1 màu nhấn duy nhất: Xanh Navy học thuật
C_TEAL = RGBColor(0x33, 0x41, 0x55)       # Slate đậm (Khối thứ cấp / card nổi bật)
C_PURPLE = RGBColor(0x47, 0x55, 0x69)     # Slate trung (Card phân tích)
C_ORANGE = RGBColor(0x64, 0x74, 0x8B)     # Slate nhạt (Mũi tên / Backup / ghi chú)
C_TEXT = RGBColor(0x1E, 0x29, 0x3B)       # Chữ nội dung (Slate-800)
C_MUTED = RGBColor(0x64, 0x74, 0x8B)      # Số trang / chú thích phụ (Slate-500)
C_BG = RGBColor(0xFF, 0xFF, 0xFF)         # Nền slide trắng tinh (hòa liền với ảnh PNG)
C_CARD = RGBColor(0xF8, 0xFA, 0xFC)       # Nền card xám lạnh cực nhạt (Slate-50)
C_BORDER = RGBColor(0xE2, 0xE8, 0xF0)     # Viền mảnh tinh tế (Slate-200)
C_DIVIDER = RGBColor(0x33, 0x41, 0x55)    # Đường kẻ phân cách dưới tiêu đề (Slate-700)
C_HIGHLIGHT = RGBColor(0xEC, 0xF2, 0xF8)  # Highlight dòng best trong bảng (xanh băng nhạt)
C_WHITE = RGBColor(0xFF, 0xFF, 0xFF)


# ==============================================================================
# CÁC HÀM TIỆN ÍCH DỰNG SLIDE
# ==============================================================================
def set_subtle_shadow(shape, subtle=True):
    """Tắt shading nặng mặc định của theme PowerPoint; tùy chọn thêm bóng đổ rất nhẹ (10% opacity)."""
    shape.shadow.inherit = False
    if not subtle:
        return
    sp_pr = shape._element.spPr
    effect_lst = sp_pr.find("{http://schemas.openxmlformats.org/drawingml/2006/main}effectLst")
    if effect_lst is None:
        effect_lst = parse_xml(f'<a:effectLst {nsdecls("a")}/>')
        sp_pr.append(effect_lst)
    shadow_el = parse_xml(
        f'<a:outerShdw {nsdecls("a")} blurRad="38100" dist="12700" dir="5400000" algn="ctr" rotWithShape="0">'
        '  <a:srgbClr val="000000"><a:alpha val="10000"/></a:srgbClr>'
        '</a:outerShdw>'
    )
    effect_lst.append(shadow_el)


def new_slide(prs, title, slide_num, total_slides, is_backup=False):
    slide = prs.slides.add_slide(prs.slide_layouts[6])  # Blank layout
    bg = slide.background.fill
    bg.solid()
    bg.fore_color.rgb = C_BG

    # Tiêu đề chính (bỏ thanh màu trên đỉnh, dịch tiêu đề xuống thoáng mắt)
    tb = slide.shapes.add_textbox(Inches(0.55), Inches(0.30), Inches(12.23), Inches(0.48))
    tf = tb.text_frame
    tf.word_wrap = True
    tf.margin_left = tf.margin_top = tf.margin_right = tf.margin_bottom = 0
    p = tf.paragraphs[0]
    p.text = title
    p.font.name = FONT_NAME
    p.font.size = Pt(24)
    p.font.bold = True
    p.font.color.rgb = C_NAVY

    # Đường kẻ phân cách solid đậm và rõ hơn một chút, không đổ bóng/shading
    line = slide.shapes.add_connector(
        MSO_CONNECTOR.STRAIGHT,
        Inches(0.55), Inches(0.84),
        Inches(12.78), Inches(0.84),
    )
    line.line.fill.solid()
    line.line.color.rgb = C_ORANGE if is_backup else C_DIVIDER
    line.line.width = Pt(1.75)
    set_subtle_shadow(line, subtle=False)

    # Chỉ giữ số trang gọn ở góc phải dưới để tiện theo dõi khi hỏi đáp
    ft_r = slide.shapes.add_textbox(Inches(10.8), Inches(7.14), Inches(1.98), Inches(0.26))
    frp = ft_r.text_frame.paragraphs[0]
    frp.alignment = PP_ALIGN.RIGHT
    frp.text = f"Backup {slide_num}" if is_backup else f"{slide_num} / {total_slides}"
    frp.font.name = FONT_NAME
    frp.font.size = Pt(9.5)
    frp.font.bold = True
    frp.font.color.rgb = C_MUTED

    return slide


def set_notes(slide, text):
    notes_slide = slide.notes_slide
    notes_slide.notes_text_frame.text = text


def add_card(slide, x, y, w, h, title=None, accent_color=C_NAVY, bg_color=C_CARD):
    card = slide.shapes.add_shape(MSO_SHAPE.RECTANGLE, Inches(x), Inches(y), Inches(w), Inches(h))
    card.fill.solid()
    card.fill.fore_color.rgb = bg_color
    card.line.color.rgb = C_BORDER
    card.line.width = Pt(1)
    set_subtle_shadow(card, subtle=True)

    # Thanh nhấn mảnh trên cùng khớp khít với viền card phẳng (không đổ bóng)
    stripe = slide.shapes.add_shape(MSO_SHAPE.RECTANGLE, Inches(x), Inches(y), Inches(w), Inches(0.04))
    stripe.fill.solid()
    stripe.fill.fore_color.rgb = accent_color
    stripe.line.fill.background()
    set_subtle_shadow(stripe, subtle=False)

    if title:
        tb = slide.shapes.add_textbox(Inches(x + 0.16), Inches(y + 0.12), Inches(w - 0.32), Inches(0.36))
        tf = tb.text_frame
        tf.word_wrap = True
        tf.margin_left = tf.margin_top = tf.margin_right = tf.margin_bottom = 0
        p = tf.paragraphs[0]
        p.text = title
        p.font.name = FONT_NAME
        p.font.size = Pt(13)
        p.font.bold = True
        p.font.color.rgb = accent_color
    return card


def add_bullets(slide, x, y, w, h, items, font_size=11.5, space_after=6):
    """items: list of (bold_prefix, regular_text)"""
    tb = slide.shapes.add_textbox(Inches(x), Inches(y), Inches(w), Inches(h))
    tf = tb.text_frame
    tf.word_wrap = True
    tf.margin_left = tf.margin_top = tf.margin_right = tf.margin_bottom = 0

    for idx, (prefix, body) in enumerate(items):
        p = tf.paragraphs[0] if idx == 0 else tf.add_paragraph()
        p.space_after = Pt(space_after)
        p.line_spacing = 1.15

        r_bullet = p.add_run()
        r_bullet.text = "• "
        r_bullet.font.name = FONT_NAME
        r_bullet.font.size = Pt(font_size)
        r_bullet.font.bold = True
        r_bullet.font.color.rgb = C_BLUE

        if prefix:
            r_pre = p.add_run()
            r_pre.text = prefix + " "
            r_pre.font.name = FONT_NAME
            r_pre.font.size = Pt(font_size)
            r_pre.font.bold = True
            r_pre.font.color.rgb = C_TEXT

        r_body = p.add_run()
        r_body.text = body
        r_body.font.name = FONT_NAME
        r_body.font.size = Pt(font_size)
        r_body.font.color.rgb = C_TEXT


def add_caption(slide, x, y, w, h, text, font_size=8.8):
    """Chú thích nhỏ nghiêng màu xám đặt dưới bảng/biểu đồ để tránh hiểu nhầm số liệu."""
    tb = slide.shapes.add_textbox(Inches(x), Inches(y), Inches(w), Inches(h))
    tf = tb.text_frame
    tf.word_wrap = True
    tf.margin_left = tf.margin_top = tf.margin_right = tf.margin_bottom = 0
    p = tf.paragraphs[0]
    p.line_spacing = 1.15
    p.text = text
    p.font.name = FONT_NAME
    p.font.size = Pt(font_size)
    p.font.italic = True
    p.font.color.rgb = C_MUTED


def add_box(slide, x, y, w, h, text, fill_color, text_color=C_WHITE, font_size=11.5, bold=True, border_color=None):
    box = slide.shapes.add_shape(MSO_SHAPE.ROUNDED_RECTANGLE, Inches(x), Inches(y), Inches(w), Inches(h))
    box.adjustments[0] = 0.08
    box.fill.solid()
    box.fill.fore_color.rgb = fill_color
    if border_color:
        box.line.color.rgb = border_color
        box.line.width = Pt(1.25)
    else:
        box.line.fill.background()
    set_subtle_shadow(box, subtle=True)

    tf = box.text_frame
    tf.word_wrap = True
    tf.vertical_anchor = MSO_ANCHOR.MIDDLE
    tf.margin_left = Inches(0.08)
    tf.margin_right = Inches(0.08)
    tf.margin_top = Inches(0.04)
    tf.margin_bottom = Inches(0.04)
    for idx, line in enumerate(str(text).split("\n")):
        p = tf.paragraphs[0] if idx == 0 else tf.add_paragraph()
        p.alignment = PP_ALIGN.CENTER
        p.line_spacing = 1.15
        p.text = line
        p.font.name = FONT_NAME
        p.font.size = Pt(font_size)
        p.font.bold = bold
        p.font.color.rgb = text_color
    return box


def add_arrow(slide, direction, x, y, w, h, color=C_NAVY):
    shape_type = MSO_SHAPE.RIGHT_ARROW if direction == "right" else MSO_SHAPE.DOWN_ARROW
    arr = slide.shapes.add_shape(shape_type, Inches(x), Inches(y), Inches(w), Inches(h))
    arr.fill.solid()
    arr.fill.fore_color.rgb = color
    arr.line.fill.background()
    set_subtle_shadow(arr, subtle=False)
    return arr


def add_image_fit(slide, img_name, x, y, w, h, border=True):
    path = FIG_DIR / img_name
    if not path.exists():
        add_box(slide, x, y, w, h, f"[Thiếu file ảnh:\n{img_name}]", C_CARD, C_ORANGE, font_size=12, border_color=C_ORANGE)
        return

    with Image.open(path) as im:
        iw, ih = im.size
    aspect = iw / ih
    box_aspect = w / h

    if aspect > box_aspect:
        draw_w = w
        draw_h = w / aspect
    else:
        draw_h = h
        draw_w = h * aspect

    draw_x = x + (w - draw_w) / 2
    draw_y = y + (h - draw_h) / 2

    if border:
        frame = slide.shapes.add_shape(
            MSO_SHAPE.RECTANGLE,
            Inches(draw_x - 0.03), Inches(draw_y - 0.03),
            Inches(draw_w + 0.06), Inches(draw_h + 0.06),
        )
        frame.fill.solid()
        frame.fill.fore_color.rgb = C_WHITE
        frame.line.color.rgb = C_BORDER
        frame.line.width = Pt(0.75)
        set_subtle_shadow(frame, subtle=True)

    slide.shapes.add_picture(str(path), Inches(draw_x), Inches(draw_y), width=Inches(draw_w), height=Inches(draw_h))


def add_table(slide, x, y, w, h, headers, rows, col_widths=None, highlight_row=None, font_size=10.5):
    n_rows = len(rows) + 1
    n_cols = len(headers)
    table_shape = slide.shapes.add_table(n_rows, n_cols, Inches(x), Inches(y), Inches(w), Inches(h))
    table = table_shape.table

    if col_widths:
        for i, cw in enumerate(col_widths):
            table.columns[i].width = Inches(cw)

    # Header
    for c_idx, text in enumerate(headers):
        cell = table.cell(0, c_idx)
        cell.fill.solid()
        cell.fill.fore_color.rgb = C_NAVY
        cell.vertical_anchor = MSO_ANCHOR.MIDDLE
        cell.text_frame.word_wrap = True
        cell.margin_left = cell.margin_right = Inches(0.06)
        cell.margin_top = cell.margin_bottom = Inches(0.04)
        p = cell.text_frame.paragraphs[0]
        p.text = text
        p.alignment = PP_ALIGN.LEFT if c_idx == 0 else PP_ALIGN.CENTER
        p.font.name = FONT_NAME
        p.font.size = Pt(font_size)
        p.font.bold = True
        p.font.color.rgb = C_WHITE

    # Body
    for r_idx, row in enumerate(rows):
        is_hl = (highlight_row is not None and r_idx == highlight_row)
        bg = C_HIGHLIGHT if is_hl else (C_WHITE if r_idx % 2 == 0 else C_CARD)
        for c_idx, val in enumerate(row):
            cell = table.cell(r_idx + 1, c_idx)
            cell.fill.solid()
            cell.fill.fore_color.rgb = bg
            cell.vertical_anchor = MSO_ANCHOR.MIDDLE
            cell.text_frame.word_wrap = True
            cell.margin_left = cell.margin_right = Inches(0.06)
            cell.margin_top = cell.margin_bottom = Inches(0.03)
            p = cell.text_frame.paragraphs[0]
            p.text = str(val)
            p.alignment = PP_ALIGN.LEFT if c_idx == 0 else PP_ALIGN.CENTER
            p.font.name = FONT_NAME
            p.font.size = Pt(font_size)
            p.font.bold = is_hl
            p.font.color.rgb = C_BLUE if is_hl else C_TEXT


# ==============================================================================
# DỰNG 9 SLIDE CHÍNH + 3 BACKUP SLIDES
# ==============================================================================
def build_presentation():
    prs = Presentation()
    prs.slide_width = Inches(13.333)
    prs.slide_height = Inches(7.5)
    total_main = 9

    # ------------------------------------------------------------------
    # SLIDE 1: MÔ HÌNH CHÍNH — PHOBERT-BASE-V2 (UIT-VSFC)
    # ------------------------------------------------------------------
    s1 = new_slide(
        prs,
        "Fine-tuning PhoBERT-base-v2 trên UIT-VSFC",
        1, total_main,
    )
    add_card(s1, 0.55, 1.00, 5.95, 5.96, "Kiến trúc & Cấu hình huấn luyện", C_NAVY)

    # Sơ đồ khối dọc bên trái
    add_box(s1, 1.05, 1.56, 4.95, 0.62, "Văn bản tiếng Việt (Word via VnCoreNLP / Syllable)", C_WHITE, C_TEXT, 11, True, C_ORANGE)
    add_arrow(s1, "down", 3.38, 2.24, 0.28, 0.24, C_ORANGE)
    add_box(s1, 1.05, 2.54, 4.95, 0.74, "PhoBERT-base-v2 Encoder\nRoBERTa-base tiếng Việt (135M tham số)", C_BLUE, C_WHITE, 11.2, True)
    add_arrow(s1, "down", 3.38, 3.34, 0.28, 0.24, C_ORANGE)
    add_box(s1, 1.05, 3.64, 4.95, 0.60, "Vector <s> ([CLS], 768 chiều) + Dropout (0.2)", C_TEAL, C_WHITE, 11, True)
    add_arrow(s1, "down", 3.38, 4.30, 0.28, 0.24, C_ORANGE)
    add_box(s1, 1.05, 4.60, 4.95, 0.60, "Linear Classifier (768 → 3 lớp: Neg / Neu / Pos)", C_HIGHLIGHT, C_BLUE, 11, True, C_BLUE)

    # Hộp siêu tham số
    add_box(
        s1, 0.80, 5.42, 5.45, 1.32,
        "AdamW: lr = 2e-5  |  weight_decay = 0.01  |  warmup = 10%\n"
        "Batch size = 32  |  Max len = 128  |  5 epochs (patience = 2)\n"
        "AMP FP16 (CUDA)  |  Seed = 42  |  Best theo Val Macro-F1",
        C_WHITE, C_TEXT, 10.5, False, C_BORDER,
    )

    # Bên phải: Chiến lược Loss
    add_card(s1, 6.75, 1.00, 6.03, 5.96, "Hàm mất mát xử lý lớp Neutral thiểu số (~5%)", C_PURPLE)

    add_card(s1, 6.98, 1.56, 5.57, 1.24, "1. Standard Cross-Entropy", C_BLUE, C_WHITE)
    add_bullets(s1, 7.14, 2.04, 5.25, 0.68, [
        ("Cơ bản:", "Không trọng số lớp — tối ưu Accuracy nhưng dễ bỏ sót lớp Neutral."),
    ], font_size=10.8, space_after=2)

    add_card(s1, 6.98, 2.96, 5.57, 1.34, "2. Weighted Cross-Entropy (sqrt)", C_PURPLE, C_WHITE)
    add_bullets(s1, 7.14, 3.44, 5.25, 0.78, [
        ("Trọng số [0.557, 1.901, 0.542]:", "Tăng phạt lớp Neutral mà không làm tụt Precision như inverse weight."),
    ], font_size=10.8, space_after=2)

    add_card(s1, 6.98, 4.46, 5.57, 1.34, "3. Focal Loss (γ = 2.0 + sqrt)", C_TEAL, C_WHITE)
    add_bullets(s1, 7.14, 4.94, 5.25, 0.78, [
        ("Hệ số (1 - p_t)^γ:", "Giảm đóng góp mẫu dễ (Neg/Pos), dồn gradient vào mẫu ranh giới khó."),
    ], font_size=10.8, space_after=2)

    add_box(
        s1, 6.98, 5.98, 5.57, 0.76,
        "Fine-tuning chỉ cần 5 epochs (lr = 2e-5) để tránh overfit,\nkhác BiLSTM phải học từ đầu trong 20 epochs.",
        C_HIGHLIGHT, C_BLUE, 10.6, True, C_BLUE,
    )
    set_notes(s1, "Nhấn mạnh 2 ý: (1) Vì sao dùng sqrt weight thay vì inverse weight quá gắt; (2) Vì sao fine-tuning chỉ cần 5 epoch trong khi BiLSTM cần 20 epoch.")

    # ------------------------------------------------------------------
    # SLIDE 2: KIẾN TRÚC MULTI-TASK ABSA (UIT-ViSFD)
    # ------------------------------------------------------------------
    s2 = new_slide(
        prs,
        "Mở rộng: Kiến trúc Multi-task ABSA (UIT-ViSFD)",
        2, total_main,
    )

    # Sơ đồ 2 nhánh song song ở nửa trên
    add_card(s2, 0.55, 1.00, 12.23, 3.38, "Shared Encoder — Dự đoán đồng thời 11 khía cạnh & 3 cực tính trong 1 lần forward", C_NAVY)

    add_box(s2, 0.82, 2.16, 2.05, 1.08, "Review điện thoại\n(UIT-ViSFD)\nword / teencode_word", C_WHITE, C_TEXT, 10.6, True, C_ORANGE)
    add_arrow(s2, "right", 2.95, 2.57, 0.34, 0.25, C_ORANGE)
    add_box(s2, 3.38, 2.04, 2.45, 1.32, "Shared Encoder\nPhoBERT-base-v2\n<s> ([CLS]) + Dropout (0.2)", C_BLUE, C_WHITE, 11, True)

    # Mũi tên rẽ 2 nhánh
    add_arrow(s2, "right", 5.95, 1.94, 0.36, 0.24, C_ORANGE)
    add_arrow(s2, "right", 5.95, 3.24, 0.36, 0.24, C_ORANGE)

    # Nhánh 1 (Trên)
    add_box(s2, 6.42, 1.60, 2.65, 0.92, "Nhánh 1: Aspect Head\nLinear(768 → 11)", C_NAVY, C_WHITE, 11, True)
    add_arrow(s2, "right", 9.15, 1.94, 0.32, 0.24, C_ORANGE)
    add_box(s2, 9.55, 1.60, 2.95, 0.92, "Sigmoid (Multi-label, τ = 0.5)\n→ Khía cạnh xuất hiện", C_WHITE, C_NAVY, 10.5, True, C_NAVY)

    # Nhánh 2 (Dưới)
    add_box(s2, 6.42, 2.90, 2.65, 0.92, "Nhánh 2: Sentiment Head\nLinear(768 → 10 × 3)", C_TEAL, C_WHITE, 11, True)
    add_arrow(s2, "right", 9.15, 3.24, 0.32, 0.24, C_ORANGE)
    add_box(s2, 9.55, 2.90, 2.95, 0.92, "Softmax (Neg / Neu / Pos)\n→ Lọc theo khía cạnh xuất hiện", C_HIGHLIGHT, C_BLUE, 10.5, True, C_BLUE)

    # Hai card mô tả hàm loss ở nửa dưới
    add_card(s2, 0.55, 4.58, 5.95, 2.38, "Nhánh 1: Aspect Detection (AD)", C_BLUE)
    add_bullets(s2, 0.75, 5.10, 5.55, 1.72, [
        ("Đa nhãn 11 khía cạnh:", "SCREEN, CAMERA, BATTERY, PRICE, STORAGE, ..., OTHERS."),
        ("Hàm loss:", "BCEWithLogitsLoss + pos_weight (≤ 5.0) cân bằng khía cạnh hiếm."),
    ], font_size=11.5, space_after=10)

    add_card(s2, 6.83, 4.58, 5.95, 2.38, "Nhánh 2: Aspect Sentiment & Huấn luyện", C_TEAL)
    add_bullets(s2, 7.03, 5.10, 5.55, 1.72, [
        ("Masked Cross-Entropy:", "Chỉ tính loss trên khía cạnh xuất hiện; loại OTHERS (không có cực tính)."),
        ("Tổng loss & tốc độ:", "L = L_AD + L_Sent  |  6 epochs  |  1.56 ms/mẫu trên GPU."),
    ], font_size=11.5, space_after=10)
    set_notes(s2, "Giải thích tại sao dùng Multi-task shared encoder thay vì 11 model riêng: tiết kiệm tài nguyên và chia sẻ ngữ cảnh chung giữa các khía cạnh trong cùng review.")

    # ------------------------------------------------------------------
    # SLIDE 3: ĐỐI SÁNH TỔNG THỂ 3 THẾ HỆ MÔ HÌNH (UIT-VSFC)
    # ------------------------------------------------------------------
    s3 = new_slide(
        prs,
        "Đối sánh 3 thế hệ mô hình trên UIT-VSFC Test",
        3, total_main,
    )
    add_image_fit(s3, "acl_model_comparison.png", 0.55, 1.04, 6.85, 5.88)

    add_table(
        s3, 7.60, 1.10, 5.18, 2.28,
        headers=["Mô hình (Tốt nhất)", "Acc (%)", "Macro-F1", "Neu-F1"],
        rows=[
            ["TF-IDF + LR (syllable)", "87.68", "72.84", "36.96"],
            ["BiLSTM + PhoW2V (syllable)", "90.27", "77.03", "46.67"],
            ["PhoBERT-v2 (word, Focal)", "94.35", "83.85", "59.52"],
        ],
        col_widths=[2.48, 0.88, 0.94, 0.88],
        highlight_row=2,
        font_size=10.8,
    )

    add_card(s3, 7.60, 3.62, 5.18, 3.30, "Điểm nổi bật (3,166 mẫu Test)", C_TEAL)
    add_bullets(s3, 7.78, 4.14, 4.82, 2.60, [
        ("Tăng trưởng rõ rệt:", "Macro-F1: 72.84% (TF-IDF) → 77.03% (BiLSTM) → 83.85% (PhoBERT-v2)."),
        ("Đột phá lớp Neutral:", "+22.56% so với TF-IDF và +12.85% so với BiLSTM nhờ ngữ cảnh sâu."),
        ("Tốc độ suy luận:", "2.97s cho toàn bộ tập Test trên GPU (~0.94 ms/mẫu)."),
    ], font_size=11.4, space_after=10)
    set_notes(s3, "Cột Inference không đặt trong bảng so sánh để tránh ô N/A của 2 baseline. Nhấn mạnh bước nhảy +22.56% ở lớp Neutral — lớp khó nhất của UIT-VSFC.")

    # ------------------------------------------------------------------
    # SLIDE 4: ABLATION 1 — HÀM MẤT MÁT & ĐỘNG HỌC HỘI TỤ
    # ------------------------------------------------------------------
    s4 = new_slide(
        prs,
        "Ablation 1: Hàm mất mát & Động học hội tụ",
        4, total_main,
    )
    add_image_fit(s4, "lc_phobert_uit_vsfc_word_focal_sqrt_s42.png", 0.55, 0.98, 12.23, 3.62)

    add_table(
        s4, 0.55, 4.78, 5.60, 2.18,
        headers=["Hàm Loss (PhoBERT word)", "Acc (%)", "Macro-F1", "Neu-F1"],
        rows=[
            ["Standard CE", "94.09", "82.89", "57.14"],
            ["Weighted CE (sqrt)", "94.13", "83.71", "59.71"],
            ["Focal Loss (γ=2.0, sqrt)", "94.35", "83.85", "59.52"],
        ],
        col_widths=[2.62, 0.96, 1.04, 0.98],
        highlight_row=2,
        font_size=10.8,
    )

    add_card(s4, 6.35, 4.78, 6.43, 2.18, "Nhận xét động học huấn luyện", C_PURPLE)
    add_bullets(s4, 6.53, 5.24, 6.07, 1.62, [
        ("Cải thiện lớp Neutral:", "Weighted CE & Focal tăng Neutral F1 +2.4–2.6%, giữ vững Accuracy."),
        ("Hiệu quả tương đương:", "Focal (83.85%) vs. Weighted CE (83.71%) chênh rất nhỏ trên 1 seed."),
        ("Hội tụ nhanh (5 epochs):", "Val Loss đáy tại epoch 2 rồi tăng nhẹ; chọn best Val Macro-F1 ở epoch 4."),
    ], font_size=10.6, space_after=5)
    set_notes(s4, "Nếu bị hỏi 'Val Loss tăng từ epoch 2 (~0.063) lên epoch 4 (~0.096) là overfit rồi, sao vẫn lấy epoch 4?': ở các epoch sau mô hình tự tin quá mức trên một vài mẫu khó/nhiễu nhãn nên đẩy loss tăng (overconfidence), nhưng ranh giới phân loại lớp thiểu số Neutral vẫn cải thiện rõ (Val Neutral F1 tăng từ ~64.6% lên ~69.2%), và tiêu chí chọn mô hình là Val Macro-F1.")

    # ------------------------------------------------------------------
    # SLIDE 5: ABLATION 2 — ĐỘ BỀN VỮNG (TEENCODE, MẤT DẤU & TÁCH TỪ)
    # ------------------------------------------------------------------
    s5 = new_slide(
        prs,
        "Ablation 2: Độ bền vững nhiễu & Tác động tách từ",
        5, total_main,
    )
    add_image_fit(s5, "acl_ablation_robustness.png", 0.55, 1.04, 6.75, 5.88)

    add_table(
        s5, 7.50, 1.10, 5.28, 1.68,
        headers=["PhoBERT-v2 (CE)", "Test chuẩn", "Không dấu", "Mức tụt"],
        rows=[
            ["word (VnCoreNLP)", "82.89%", "64.98%", "-17.91%"],
            ["syllable (không tách)", "82.51%", "68.66%", "-13.85%"],
        ],
        col_widths=[2.12, 1.05, 1.08, 1.03],
        highlight_row=1,
        font_size=10.8,
    )
    add_caption(
        s5, 7.50, 2.84, 5.28, 0.36,
        "* Biểu đồ trái: biến thể tốt nhất (word, Focal); Bảng trên: so sánh công bằng cùng hàm CE.",
        font_size=8.8,
    )

    add_card(s5, 7.50, 3.28, 5.28, 3.64, "Phát hiện chính về độ bền vững", C_ORANGE)
    add_bullets(s5, 7.68, 3.76, 4.92, 3.02, [
        ("Bền vững nhất khi mất dấu:", "PhoBERT giữ 65.0–68.7% Macro-F1, vượt xa BiLSTM (42.3%) và TF-IDF (37.9%)."),
        ("Đảo chiều Word vs. Syllable:", "Test chuẩn word thắng (82.89% > 82.51%), nhưng mất dấu syllable thắng ngược +3.68%."),
        ("Nguyên nhân:", "Mất dấu làm VnCoreNLP hỏng tách từ ghép → lệch phân phối đầu vào bản word."),
        ("Teencode (VSFC):", "Điểm giữ nguyên do văn phong sinh viên ít từ lóng."),
    ], font_size=10.9, space_after=8)
    set_notes(s5, "Biểu đồ bên trái hiển thị biến thể có Test chuẩn cao nhất mỗi họ mô hình (nên cột PhoBERT là word focal_sqrt = 66.4% trên không dấu); bảng bên phải so sánh công bằng word vs. syllable cùng dùng CE (64.98% vs. 68.66%). Nhấn mạnh: tách từ ghép có thể phản tác dụng khi văn bản thực tế bị mất dấu mà chưa khôi phục dấu.")

    # ------------------------------------------------------------------
    # SLIDE 6: KẾT QUẢ MỞ RỘNG ABSA (UIT-ViSFD)
    # ------------------------------------------------------------------
    s6 = new_slide(
        prs,
        "Kết quả Multi-task ABSA trên UIT-ViSFD",
        6, total_main,
    )
    add_image_fit(s6, "absa_f1_absa_phobert_uit_visfd_word_s42.png", 0.55, 0.98, 12.23, 3.64)

    add_table(
        s6, 0.55, 4.80, 6.45, 1.62,
        headers=["Cấu hình ABSA", "AD Micro", "AD Macro", "Joint Micro", "Joint Macro", "Oracle F1"],
        rows=[
            ["word (VnCoreNLP)", "85.94%", "83.49%", "78.33%", "56.63%", "81.24%"],
            ["teencode_word", "85.67%", "83.14%", "77.98%", "56.32%", "81.00%"],
        ],
        col_widths=[1.85, 0.92, 0.94, 0.96, 0.94, 0.84],
        highlight_row=0,
        font_size=10.2,
    )
    add_caption(
        s6, 0.55, 6.48, 6.45, 0.48,
        "* Joint Macro: trung bình trên 31 tổ hợp (10 khía cạnh × 3 cực tính + OTHERS); cột xanh ngọc trên biểu đồ là Joint F1 gộp theo từng khía cạnh.",
        font_size=8.6,
    )

    add_card(s6, 7.18, 4.80, 5.60, 2.12, "Phân tích khía cạnh & Teencode", C_TEAL)
    add_bullets(s6, 7.36, 5.24, 5.24, 1.60, [
        ("Khía cạnh phổ biến:", "CAMERA, BATTERY, PRICE đạt AD F1 > 93%, Joint F1 ~79–85%."),
        ("Khía cạnh đặc thù:", "STORAGE thấp (27 mẫu); OTHERS chỉ nhận diện (55.9%), không có cực tính."),
        ("Teencode:", "Từ điển cứng giảm nhẹ ~0.3% vì PhoBERT-v2 đã quen ngôn ngữ web."),
    ], font_size=10.2, space_after=4)
    set_notes(s6, "Giải thích sự chênh lệch Joint Macro (56.63%) vs trung bình 11 cột trên hình (~74.1%): Joint Macro trong bảng là macro-average trên toàn bộ 31 tổ hợp (10 khía cạnh x 3 cực tính + OTHERS), nơi các tổ hợp siêu hiếm như STORAGE#Neutral bị 0% kéo tụt trung bình; còn cột xanh ngọc trên biểu đồ là micro-F1 gộp 3 cực tính cho riêng từng khía cạnh. Ngoài ra nhấn mạnh từ điển teencode cứng không giúp PhoBERT-v2.")

    # ------------------------------------------------------------------
    # SLIDE 7: PHÂN TÍCH NHẦM LẪN (CONFUSION MATRIX)
    # ------------------------------------------------------------------
    s7 = new_slide(
        prs,
        "Phân tích lỗi: Ma trận nhầm lẫn 3 mô hình",
        7, total_main,
    )
    add_image_fit(s7, "acl_cm_comparison.png", 0.55, 1.00, 12.23, 3.96)

    # 3 hộp nhận xét ngang phía dưới
    add_card(s7, 0.55, 5.14, 3.92, 1.80, "1. Hai lớp chính (Neg / Pos)", C_BLUE)
    add_bullets(s7, 0.72, 5.62, 3.58, 1.22, [
        ("Recall cao:", "Đạt 97.1% (Neg) và 96.4% (Pos); giảm mạnh lỗi đảo cực tính Neg ↔ Pos."),
    ], font_size=10.8, space_after=3)

    add_card(s7, 4.70, 5.14, 3.92, 1.80, "2. Lớp thiểu số Neutral", C_PURPLE)
    add_bullets(s7, 4.87, 5.62, 3.58, 1.22, [
        ("Tăng mạnh:", "Neutral Recall đạt 51.5% (vượt 2 baseline), nhưng 29.9% vẫn lệch sang Positive."),
    ], font_size=10.8, space_after=3)

    add_card(s7, 8.86, 5.14, 3.92, 1.80, "3. Lỗi còn lại", C_TEAL)
    add_bullets(s7, 9.03, 5.62, 3.58, 1.22, [
        ("Câu khó:", "Chủ yếu là nhận xét quá ngắn, thiếu ngữ cảnh hoặc ranh giới cảm xúc mơ hồ."),
    ], font_size=10.8, space_after=3)
    set_notes(s7, "Các con số trên 3 hộp tóm tắt đã đối chiếu khớp 100% với acl_cm_comparison.png: PhoBERT đạt 97.1% Neg Recall, 96.4% Pos Recall, 51.5% Neutral Recall (29.9% Neutral bị lệch sang Positive).")

    # ------------------------------------------------------------------
    # SLIDE 8: KHẢ NĂNG GIẢI THÍCH (ATTENTION MAP)
    # ------------------------------------------------------------------
    s8 = new_slide(
        prs,
        "Khả năng giải thích & Chẩn đoán lỗi (Attention Map)",
        8, total_main,
    )
    add_image_fit(s8, "acl_phobert_attention.png", 0.55, 1.00, 6.45, 5.94)

    add_card(s8, 7.20, 1.00, 5.58, 1.54, "Cách trích xuất Attention", C_NAVY)
    add_bullets(s8, 7.38, 1.48, 5.22, 0.98, [
        ("Nguồn:", "Trung bình đa đầu từ <s> ([CLS]) lớp cuối (word, Focal, epoch 4)."),
        ("Xử lý:", "Lọc dấu câu thuần túy (attention sink), chuẩn hóa lại trọng số từ."),
    ], font_size=10.6, space_after=4)

    add_card(s8, 7.20, 2.72, 5.58, 2.12, "Nhóm 1: Nhiễu nhãn gốc (Sample 1 & 2)", C_ORANGE)
    add_bullets(s8, 7.38, 3.20, 5.22, 1.54, [
        ("Quan sát:", "Sample 1 ('dạy', 'dễ', 'hiểu' → Pos 0.94, nhãn Neg) & Sample 2 ('buồn ngủ' → Neg 0.93, nhãn Pos)."),
        ("Kết luận:", "Mô hình hiểu đúng ngữ nghĩa — sai lệch do nhiễu nhãn gốc UIT-VSFC."),
    ], font_size=10.5, space_after=5)

    add_card(s8, 7.20, 5.02, 5.58, 1.92, "Nhóm 2: Ranh giới Neutral – Positive (Sample 3 & 4)", C_PURPLE)
    add_bullets(s8, 7.38, 5.50, 5.22, 1.34, [
        ("Quan sát:", "Câu khen nhẹ/mô tả ('nói dễ nghe', 'giảng dạy thực tế') bị đoán Positive (0.94)."),
        ("Kết luận:", "Phản ánh tính chủ quan giữa trung tính và tích cực nhẹ."),
    ], font_size=10.5, space_after=5)
    set_notes(s8, "Nhấn mạnh cặp ví dụ nhiễu nhãn gốc 2 chiều rất thuyết phục: Sample 1 khen rõ ràng ('dạy liên hệ thực tế, giảng dễ hiểu' -> tập trung 'dạy', 'dễ', 'hiểu', đoán Pos 0.94) nhưng nhãn gốc là Negative; ngược lại Sample 2 chê rõ ràng ('em thấy thầy giảng hơi bị buồn ngủ' -> trọng số dồn mạnh nhất vào 'buồn ngủ', đoán Neg 0.93) nhưng nhãn gốc lại là Positive. Sample 3-4 minh họa ranh giới mờ Neutral-Positive.")

    # ------------------------------------------------------------------
    # SLIDE 9: KẾT LUẬN, HẠN CHẾ & HƯỚNG PHÁT TRIỂN
    # ------------------------------------------------------------------
    s9 = new_slide(
        prs,
        "Kết luận, Hạn chế & Hướng phát triển",
        9, total_main,
    )

    add_card(s9, 0.55, 1.04, 3.92, 5.90, "Đóng góp chính", C_TEAL)
    add_bullets(s9, 0.75, 1.60, 3.52, 5.15, [
        ("Benchmark 3 thế hệ:", "PhoBERT-v2 đạt 94.35% Acc / 83.85% Macro-F1 trên UIT-VSFC."),
        ("Lớp thiểu số:", "Weighted CE & Focal tăng ~2.5% Neutral F1, giữ nguyên Accuracy."),
        ("Multi-task ABSA:", "85.94% AD Micro-F1 và 78.33% Joint Micro-F1 trên UIT-ViSFD (1 encoder)."),
        ("Insight tiếng Việt:", "Phát hiện đảo chiều word vs. syllable khi văn bản mất dấu."),
    ], font_size=11.4, space_after=12)

    add_card(s9, 4.70, 1.04, 3.92, 5.90, "Hạn chế", C_ORANGE)
    add_bullets(s9, 4.90, 1.60, 3.52, 5.15, [
        ("Đơn hạt giống (seed=42):", "Chưa đo phương sai và kiểm định thống kê cho chênh lệch nhỏ (~0.2–0.3%)."),
        ("Nhiễu nhãn dữ liệu:", "Một số mẫu mâu thuẫn trong UIT-VSFC giới hạn trần hiệu năng."),
        ("Khía cạnh hiếm (ABSA):", "STORAGE chỉ có 27 mẫu test nên Joint F1 còn thấp (35.6%)."),
    ], font_size=11.4, space_after=12)

    add_card(s9, 8.86, 1.04, 3.92, 5.90, "Hướng phát triển", C_BLUE)
    add_bullets(s9, 9.06, 1.60, 3.52, 5.15, [
        ("Đánh giá đa seed:", "Chạy lặp 3–5 seeds kèm kiểm định bootstrap / McNemar."),
        ("Khôi phục dấu tự động:", "Tích hợp diacritic restoration trước bước tách từ VnCoreNLP."),
        ("Tối ưu khía cạnh hiếm:", "Tăng cường dữ liệu (LLM paraphrasing) và tinh chỉnh ngưỡng τ riêng."),
    ], font_size=11.4, space_after=12)
    set_notes(s9, "Nếu Hào là người chốt slide cuối thì bỏ slide này hoặc gộp phần của Hào vào cột Đóng góp chính.")

    # ------------------------------------------------------------------
    # BACKUP SLIDES (ĐẶT SAU PHẦN CHÍNH ĐỂ PHÒNG HỎI VẶN)
    # ------------------------------------------------------------------
    b1 = new_slide(
        prs,
        "[Backup] Động học hội tụ Multi-task ABSA (6 Epochs)",
        1, 3, is_backup=True,
    )
    add_image_fit(b1, "lc_absa_phobert_uit_visfd_word_s42.png", 0.65, 1.04, 12.03, 5.86)
    set_notes(b1, "Mở slide này nếu giảng viên hỏi ABSA 6 epoch đã hội tụ chưa: chỉ vào đường Val Total Loss (~0.75) và Joint (Aspect+Sent) Macro-F1 (~54.5% -> 54.8%) đã đi ngang hoàn toàn từ epoch 5 sang 6 (Aspect Detection Macro-F1 cũng bão hòa quanh ~82%).")

    b2 = new_slide(
        prs,
        "[Backup] Learning Curve: Word CE vs. Syllable CE",
        2, 3, is_backup=True,
    )
    add_image_fit(b2, "lc_phobert_uit_vsfc_word_ce_s42.png", 0.55, 1.08, 6.00, 5.78)
    add_image_fit(b2, "lc_phobert_uit_vsfc_syllable_ce_s42.png", 6.78, 1.08, 6.00, 5.78)
    set_notes(b2, "Mở slide này khi giảng viên hỏi về tốc độ hội tụ và overfitting giữa tách từ (word) và không tách từ (syllable) cùng dùng CE.")

    b3 = new_slide(
        prs,
        "[Backup] Confusion Matrix: PhoBERT-v2 (Word, Focal)",
        3, 3, is_backup=True,
    )
    add_image_fit(b3, "cm_phobert_uit_vsfc_word_focal_sqrt_s42.png", 1.80, 1.02, 9.73, 5.90)
    set_notes(b3, "Phóng to riêng Confusion Matrix của mô hình tốt nhất (PhoBERT-v2 word, Focal Loss) trên tập UIT-VSFC Test.")

    OUT_PPTX.parent.mkdir(parents=True, exist_ok=True)
    prs.save(str(OUT_PPTX))
    print(f"Đã tạo thành công file slide: {OUT_PPTX}")


if __name__ == "__main__":
    build_presentation()
