"""Color tokens and global stylesheet for SnapType."""

from __future__ import annotations

from PyQt6.QtGui import QColor, QFont

# Palette
CANVAS = "#F3F1FA"
CARD = "#FFFFFF"
CARD_BORDER = "#EAE6F5"
INK = "#1F1B33"
INK_SOFT = "#3B3654"
MUTED = "#8A85A0"
FAINT = "#A7A2BD"
PRIMARY = "#6A4BFF"
PRIMARY_DARK = "#5637E3"
PRIMARY_SOFT = "#EFEAFF"
PRIMARY_BORDER = "#CFC2FF"
SUCCESS = "#12A66A"
AMBER = "#E8961A"
DANGER = "#E5484D"
STAGE = "#FAF8FF"
TILE = "#FAF9FE"

FONT_UI = "Microsoft YaHei UI"
FONT_LATIN = "Segoe UI"

GLOBAL_QSS = f"""
* {{
    outline: 0;
}}
QWidget#root {{
    background-color: {CANVAS};
}}
QFrame#card {{
    background-color: {CARD};
    border: 1px solid {CARD_BORDER};
    border-radius: 18px;
}}
QLabel {{
    color: {INK};
    background: transparent;
    border: none;
}}
QLabel#appTitle {{
    font-family: "{FONT_LATIN}", "{FONT_UI}";
    font-size: 23px;
    font-weight: 700;
    color: {INK};
}}
QLabel#appSubtitle {{
    font-size: 12px;
    color: {MUTED};
}}
QLabel#sectionTitle {{
    font-size: 15px;
    font-weight: 700;
    color: {INK};
}}
QLabel#sectionSub {{
    font-size: 12px;
    color: {MUTED};
}}
QLabel#fieldLabel {{
    font-size: 13px;
    font-weight: 600;
    color: {INK_SOFT};
}}
QLabel#fieldHint {{
    font-size: 12px;
    color: {MUTED};
}}
QLabel#meta {{
    font-size: 12px;
    color: #77718F;
    font-weight: 600;
}}
QLabel#rangeLabel {{
    font-size: 11px;
    color: {FAINT};
}}
QLabel#wordValue {{
    font-family: "{FONT_LATIN}", "{FONT_UI}";
    font-weight: 700;
    color: #241E3D;
    background: transparent;
}}
QLabel#placeholderWord {{
    font-family: "{FONT_UI}";
    font-size: 19px;
    font-weight: 600;
    color: {FAINT};
}}
QLabel#intervalValue {{
    font-family: "{FONT_LATIN}", "{FONT_UI}";
    font-size: 27px;
    font-weight: 700;
    color: #5B3CEB;
}}
QLabel#intervalUnit {{
    font-family: "{FONT_LATIN}", "{FONT_UI}";
    font-size: 13px;
    font-weight: 600;
    color: #917FEA;
}}
QLabel#footerHint {{
    font-size: 12px;
    color: {MUTED};
}}
QLabel#inlineStatus {{
    font-size: 12px;
    font-weight: 600;
    color: #77718F;
}}
QLabel#inlineStatus[level="error"] {{
    color: {DANGER};
}}
QLabel#inlineStatus[level="warn"] {{
    color: #C27A0A;
}}
QLabel#inlineStatus[level="ok"] {{
    color: {SUCCESS};
}}
QFrame#wordStage {{
    background-color: {STAGE};
    border: 1px solid #EEE9FA;
    border-radius: 14px;
}}
QFrame#statTile {{
    background-color: {TILE};
    border: 1px solid #EFEBF8;
    border-radius: 12px;
}}
QLabel#statValue {{
    font-family: "{FONT_LATIN}", "{FONT_UI}";
    font-size: 22px;
    font-weight: 700;
    color: #241E3D;
}}
QLabel#statCaption {{
    font-size: 11px;
    font-weight: 600;
    color: {MUTED};
}}
QFrame#stepper {{
    background-color: #FBFAFF;
    border: 1px solid #E2DCF3;
    border-radius: 10px;
}}
QPushButton#stepBtn {{
    border: none;
    border-radius: 8px;
    background: transparent;
    color: #5B3CEB;
    font-family: "{FONT_LATIN}";
    font-size: 16px;
    font-weight: 700;
    padding: 0;
    min-width: 26px;
    min-height: 26px;
}}
QPushButton#stepBtn:hover {{
    background: {PRIMARY_SOFT};
}}
QPushButton#stepBtn:pressed {{
    background: #E1D8FF;
}}
QPushButton#stepBtn:disabled {{
    color: #C9C3DC;
}}
QLabel#stepValue {{
    font-family: "{FONT_LATIN}", "{FONT_UI}";
    font-size: 13px;
    font-weight: 700;
    color: #2D2846;
}}
QPushButton#primaryBtn {{
    color: #FFFFFF;
    font-family: "{FONT_UI}";
    font-size: 16px;
    font-weight: 700;
    border: none;
    border-radius: 14px;
    background: qlineargradient(x1:0, y1:0, x2:1, y2:0, stop:0 #7B5DFF, stop:1 #5A3BE8);
    padding: 0 22px;
}}
QPushButton#primaryBtn:hover {{
    background: qlineargradient(x1:0, y1:0, x2:1, y2:0, stop:0 #866BFF, stop:1 #6445F0);
}}
QPushButton#primaryBtn:pressed {{
    background: #5234D6;
}}
QPushButton#primaryBtn[running="true"] {{
    background: qlineargradient(x1:0, y1:0, x2:1, y2:0, stop:0 #FF7B61, stop:1 #E64A4F);
}}
QPushButton#primaryBtn[running="true"]:hover {{
    background: qlineargradient(x1:0, y1:0, x2:1, y2:0, stop:0 #FF8A72, stop:1 #EC5A5F);
}}
QPushButton#primaryBtn:disabled {{
    background: #D9D2F3;
    color: #FFFFFF;
}}
QPushButton#ghostBtn {{
    color: #4B4567;
    font-family: "{FONT_UI}";
    font-size: 13px;
    font-weight: 600;
    border: 1px solid #E1DBF2;
    border-radius: 12px;
    background: #FBFAFF;
    padding: 0 14px;
}}
QPushButton#ghostBtn:hover {{
    background: #F4F1FF;
    border-color: #CDBFFF;
    color: #5B3CEB;
}}
QPushButton#ghostBtn:pressed {{
    background: #EAE4FF;
}}
QPushButton#ghostBtn:disabled {{
    color: #B8B2CC;
    background: #F7F5FC;
    border-color: #ECE8F7;
}}
QPushButton#chipBtn {{
    color: #6F6A88;
    font-family: "{FONT_LATIN}", "{FONT_UI}";
    font-size: 12px;
    font-weight: 600;
    border: 1px solid #E6E1F4;
    border-radius: 10px;
    background: #FFFFFF;
    padding: 4px 10px;
}}
QPushButton#chipBtn:hover {{
    color: #5B3CEB;
    border-color: #C9BAFF;
    background: #F6F3FF;
}}
QPushButton#toggleChip {{
    color: #7A7592;
    font-family: "{FONT_UI}";
    font-size: 12px;
    font-weight: 600;
    border: 1px solid #E6E1F4;
    border-radius: 11px;
    background: #FBFAFF;
    padding: 6px 11px;
    text-align: left;
}}
QPushButton#toggleChip:hover {{
    border-color: #CDBFFF;
    color: #5B3CEB;
}}
QPushButton#toggleChip:checked {{
    color: #5B3CEB;
    background: {PRIMARY_SOFT};
    border-color: #C7B8FF;
}}
QLabel#pill {{
    font-size: 11px;
    font-weight: 700;
    border-radius: 10px;
    padding: 4px 10px;
}}
QLabel#pill[variant="neutral"] {{
    background: #EAE6F5;
    color: #6D6789;
}}
QLabel#pill[variant="primary"] {{
    background: {PRIMARY_SOFT};
    color: #5B3CEB;
}}
QLabel#pill[variant="success"] {{
    background: #E5F7EF;
    color: #0E9A61;
}}
QLabel#pill[variant="amber"] {{
    background: #FFF3DC;
    color: #C27A0A;
}}
QLabel#pill[variant="danger"] {{
    background: #FDEBEC;
    color: #D63C43;
}}
QLabel#pill[variant="dark"] {{
    background: #2A2444;
    color: #FFFFFF;
}}
QSlider::groove:horizontal {{
    height: 6px;
    background: #E9E4F7;
    border-radius: 3px;
}}
QSlider::sub-page:horizontal {{
    background: qlineargradient(x1:0, y1:0, x2:1, y2:0, stop:0 #8B6CFF, stop:1 #6A4BFF);
    border-radius: 3px;
}}
QSlider::handle:horizontal {{
    width: 18px;
    height: 18px;
    margin: -7px 0;
    border-radius: 9px;
    background: #FFFFFF;
    border: 2px solid {PRIMARY};
}}
QSlider::handle:horizontal:hover {{
    background: #F4F1FF;
}}
QToolTip {{
    background-color: #2A2444;
    color: #FFFFFF;
    border: none;
    padding: 6px 9px;
    font-size: 12px;
}}
"""


def qcolor(hex_value: str, alpha: int | None = None) -> QColor:
    color = QColor(hex_value)
    if alpha is not None:
        color.setAlpha(alpha)
    return color


def ui_font(size: float, weight: QFont.Weight = QFont.Weight.Normal, pixel: bool = True) -> QFont:
    font = QFont(FONT_UI)
    if pixel:
        font.setPixelSize(int(round(size)))
    else:
        font.setPointSizeF(size)
    font.setWeight(weight)
    return font
