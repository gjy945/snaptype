import asyncio
import unittest
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFont

from snaptype.ocr import (
    OcrUnavailableError,
    WindowsOcrEngine,
    clean_letters,
    contains_dash,
    extract_candidates,
    extract_preprocessed_word,
    extract_word_from_lines,
    is_word_line,
    pick_candidate,
    reconcile_words,
)
from snaptype.preprocess import (
    collapse_letter_gaps,
    collapse_letter_gaps_with_info,
    count_progress,
    normalize_word_image,
)

FONT_DIR = Path(r"C:\Windows\Fonts")
ASSETS = Path(__file__).resolve().parent / "assets"


@dataclass
class FakeRect:
    x: float
    y: float
    width: float
    height: float


@dataclass
class FakeWord:
    text: str
    bounding_rect: FakeRect


@dataclass
class FakeLine:
    text: str
    words: list


def make_line(text: str, y: float, height: float, letter_boxes: bool = False) -> FakeLine:
    words = []
    x = 10.0
    if letter_boxes:
        for ch in text.replace(" ", ""):
            words.append(FakeWord(ch, FakeRect(x, y, 26, height)))
            x += 52
    else:
        for part in text.split():
            words.append(FakeWord(part, FakeRect(x, y, max(12, 12 * len(part)), height)))
            x += 14 * len(part) + 10
    return FakeLine(text, words)


def render_spaced(
    word: str,
    font_name: str,
    size: int = 44,
    gap: int = 24,
    pad: int = 26,
    bg=(250, 248, 255),
    fg=(45, 42, 80),
    per_letter: bool = True,
) -> np.ndarray:
    font = ImageFont.truetype(str(FONT_DIR / font_name), size)
    boxes = [font.getbbox(ch) for ch in word]
    widths = [b[2] - b[0] for b in boxes]
    ascent, descent = font.getmetrics()
    line_h = ascent + descent
    width = pad * 2 + sum(widths) + gap * (len(word) - 1)
    img = Image.new("RGB", (max(width, 80), line_h + pad * 2), bg)
    draw = ImageDraw.Draw(img)
    x = pad
    if per_letter:
        for ch, box, glyph_w in zip(word, boxes, widths):
            draw.text((x - box[0], pad), ch, font=font, fill=fg)
            x += glyph_w + gap
    else:
        draw.text((pad, pad), word, font=font, fill=fg)
    return np.array(img)[:, :, ::-1].copy()  # BGR


def bgr_to_bgra(img: np.ndarray) -> np.ndarray:
    h, w = img.shape[:2]
    return np.ascontiguousarray(np.dstack([img, np.full((h, w), 255, np.uint8)]))


class CleanLettersTests(unittest.TestCase):
    def test_plain_word(self):
        self.assertEqual(clean_letters("accommodate"), "accommodate")

    def test_digit_confusions_repaired_only_with_letters(self):
        self.assertEqual(clean_letters("c0mpany"), "company")
        self.assertEqual(clean_letters("1ife"), "life")
        self.assertEqual(clean_letters("34"), "")
        self.assertEqual(clean_letters("2026"), "")

    def test_accents_and_punctuation(self):
        self.assertEqual(clean_letters("café"), "cafe")
        self.assertEqual(clean_letters("word,"), "word")
        self.assertEqual(clean_letters("..."), "")
        self.assertEqual(clean_letters(""), "")

    def test_case_is_preserved(self):
        self.assertEqual(clean_letters("Extraordinary"), "Extraordinary")

    def test_stray_capital_l_capital_i_becomes_lowercase_l(self):
        self.assertEqual(clean_letters("airIine"), "airline")
        self.assertEqual(clean_letters("airLine"), "airline")
        self.assertEqual(clean_letters("AirIine"), "Airline")
        self.assertEqual(clean_letters("pIay"), "play")
        self.assertEqual(clean_letters("controL"), "control")
        self.assertEqual(clean_letters("air1ine"), "airline")

    def test_genuine_capitals_are_not_mangled(self):
        self.assertEqual(clean_letters("Airline"), "Airline")
        self.assertEqual(clean_letters("Extraordinary"), "Extraordinary")
        self.assertEqual(clean_letters("ILove"), "ILove")  # CamelCase: leave alone
        self.assertEqual(clean_letters("iPhone"), "iPhone")


class ExtractWordTests(unittest.TestCase):
    def test_plain_line(self):
        lines = [make_line("accommodate", y=45, height=45)]
        self.assertEqual(extract_word_from_lines(lines, 640, 115), "accommodate")

    def test_spaced_letters_split_into_words_are_joined(self):
        lines = [make_line("rhyth m", y=45, height=45)]
        self.assertEqual(extract_word_from_lines(lines, 330, 115), "rhythm")

        lines = [make_line("m ai n ten ance", y=38, height=33)]
        self.assertEqual(extract_word_from_lines(lines, 530, 110), "maintenance")

    def test_big_word_beats_tag_and_description(self):
        lines = [
            make_line("到期复习·第 34 词", y=0, height=15),
            make_line("本局首词", y=0, height=15),
            make_line("accommodate", y=44, height=52, letter_boxes=True),
            make_line("v. 容纳，为......提供住宿，适应", y=120, height=15),
            make_line("h.....jRfkG,", y=150, height=12),
        ]
        self.assertEqual(extract_word_from_lines(lines, 1040, 220), "accommodate")

    def test_ocr_digit_confusion_in_answer_line(self):
        lines = [make_line("c0mpany", y=30, height=48)]
        self.assertEqual(extract_word_from_lines(lines, 500, 110), "company")

    def test_empty_or_non_latin_returns_none(self):
        self.assertIsNone(extract_word_from_lines([], 640, 110))
        lines = [make_line("开始追捕 →", y=20, height=40), make_line("第 34 词", y=0, height=14)]
        self.assertIsNone(extract_word_from_lines(lines, 500, 110))

    def test_word_in_mixed_description_line(self):
        lines = [make_line("v. accommodate 容纳", y=20, height=44)]
        self.assertEqual(extract_word_from_lines(lines, 500, 110), "accommodate")

    def test_pick_candidate_prefers_clean_latin_line_on_equal_height(self):
        # A pure-Latin line is the most trustworthy signal at the same size;
        # real descriptions are smaller and lose by height anyway.
        cands = extract_candidates(
            [make_line("v. accommodate", y=20, height=40), make_line("set", y=24, height=40)],
            500,
            110,
        )
        self.assertEqual(pick_candidate(cands, 500, 110), "set")

    def test_pick_candidate_prefers_taller_text_even_if_other_is_longer(self):
        cands = extract_candidates(
            [make_line("accommodate", y=20, height=44), make_line("set", y=20, height=30)],
            500,
            110,
        )
        self.assertEqual(pick_candidate(cands, 500, 110), "accommodate")

    def test_preprocessed_fragments_are_joined_into_one_word(self):
        # The highlighted "l" can make OCR split the single word across lines.
        lines = [
            make_line("air", y=40, height=45),
            make_line("1", y=38, height=50),
            make_line("ine", y=40, height=45),
        ]
        self.assertEqual(extract_preprocessed_word(lines, 400, 100), "airline")

    def test_preprocessed_capital_l_confusion_is_fixed(self):
        self.assertEqual(
            extract_preprocessed_word([make_line("airIine", y=40, height=45)], 400, 100),
            "airline",
        )

    def test_preprocessed_word_with_non_latin_falls_back(self):
        lines = [make_line("accommodate", y=44, height=52, letter_boxes=True),
                 make_line("第 34 词", y=0, height=14)]
        self.assertEqual(extract_preprocessed_word(lines, 600, 120), "accommodate")

    def test_hyphenated_line_is_joined_into_the_whole_word(self):
        lines = [make_line("air-conditioner", y=20, height=44)]
        self.assertEqual(extract_word_from_lines(lines, 600, 90), "airconditioner")
        self.assertEqual(extract_preprocessed_word(lines, 600, 90), "airconditioner")

    def test_spaced_hyphen_fragments_are_joined(self):
        lines = [
            make_line("air", y=20, height=44),
            make_line("-", y=30, height=12),
            make_line("conditioner", y=20, height=44),
        ]
        self.assertEqual(extract_preprocessed_word(lines, 600, 90), "airconditioner")

    def test_dash_and_word_line_helpers(self):
        self.assertTrue(contains_dash("air-conditioner"))
        self.assertTrue(contains_dash("well–known"))
        self.assertFalse(contains_dash("airline"))
        self.assertFalse(contains_dash(""))
        self.assertTrue(is_word_line("air-conditioner"))
        self.assertTrue(is_word_line("air conditioner"))
        self.assertTrue(is_word_line("-"))
        self.assertFalse(is_word_line("v. accommodate"))
        self.assertFalse(is_word_line("开始追捕 →"))


class ReconcileWordTests(unittest.TestCase):
    def test_shorter_prefix_loses_to_complete_raw_word(self):
        self.assertEqual(reconcile_words("air", "airline"), ("airline", "raw"))

    def test_shorter_suffix_piece_loses_to_complete_raw_word(self):
        self.assertEqual(reconcile_words("ine", "airline"), ("airline", "raw"))

    def test_complete_preprocessed_word_beats_partial_raw(self):
        self.assertEqual(reconcile_words("airline", "air"), ("airline", "preprocess"))

    def test_case_disagreement_prefers_lowercase(self):
        self.assertEqual(reconcile_words("Airline", "airline"), ("airline", "raw"))
        self.assertEqual(reconcile_words("airline", "Airline"), ("airline", "preprocess"))

    def test_missing_reading_falls_back_to_the_other(self):
        self.assertEqual(reconcile_words(None, "queue"), ("queue", "raw"))
        self.assertEqual(reconcile_words("queue", None), ("queue", "preprocess"))
        self.assertEqual(reconcile_words(None, None), (None, "preprocess"))

    def test_unrelated_readings_keep_preprocessed_result(self):
        self.assertEqual(reconcile_words("airline", "queue"), ("airline", "preprocess"))


class PreprocessTests(unittest.TestCase):
    def test_spaced_word_is_compacted(self):
        img = render_spaced("queue", "segoeuib.ttf", 44, 24)
        out = collapse_letter_gaps(img)
        self.assertLess(out.shape[1], img.shape[1] * 0.6)
        self.assertEqual(out.shape[2], img.shape[2])
        self.assertGreater(out.shape[0], 20)

    def test_continuous_word_is_untouched_in_width(self):
        img = render_spaced("bureaucracy", "segoeuib.ttf", 44, 0, per_letter=False)
        out = collapse_letter_gaps(img)
        # Normal spacing is already below the cap, so the glyphs are not squeezed.
        self.assertGreaterEqual(out.shape[1], img.shape[1] * 0.9)

    def test_dark_background_light_text(self):
        img = render_spaced("rhythm", "segoeuib.ttf", 44, 24, bg=(22, 22, 34), fg=(240, 240, 250))
        out = collapse_letter_gaps(img)
        self.assertLess(out.shape[1], img.shape[1] * 0.75)
        # Output is normalized to black text on a white background.
        self.assertGreater(int(out[:4, :4].mean()), 200)
        self.assertLess(int(out.min()), 60)

    def test_bgra_input_preserved(self):
        img = bgr_to_bgra(render_spaced("queue", "segoeuib.ttf", 44, 24))
        out = collapse_letter_gaps(img)
        self.assertEqual(out.shape[2], 4)
        self.assertTrue((out[..., 3] == 255).all())

    def test_tiny_and_empty_inputs_are_safe(self):
        tiny = np.zeros((3, 3, 4), dtype=np.uint8)
        self.assertEqual(collapse_letter_gaps(tiny).shape, tiny.shape)
        blank = np.full((60, 200, 4), 255, dtype=np.uint8)
        self.assertEqual(collapse_letter_gaps(blank).shape, blank.shape)

    def test_panel_with_solid_button_picks_word_band(self):
        # Tallest band is the word, not the solid button below it.
        canvas = np.full((220, 1040, 3), 248, dtype=np.uint8)
        word = render_spaced("accommodate", "segoeuib.ttf", 44, 24, bg=(248, 248, 252), fg=(45, 42, 80))
        wh, ww = word.shape[:2]
        canvas[30 : 30 + wh, 200 : 200 + ww] = word
        canvas[150:206, 380:700] = (108, 76, 232)  # solid purple button
        out = collapse_letter_gaps(canvas)
        self.assertLess(out.shape[1], 800)
        self.assertNotIn((108, 76, 232), out.reshape(-1, 3)[::500].tolist())
        # Normalized output contains only black ink and white background.
        self.assertTrue(set(np.unique(out)).issubset({0, 255}))

    def test_highlighted_letter_underline_is_stripped(self):
        # Mimic the game: "both" with the current letter "b" in a lavender box,
        # purple glyph and a purple underline below the glyph body.
        canvas = Image.new("RGB", (420, 120), (255, 255, 255))
        draw = ImageDraw.Draw(canvas)
        font = ImageFont.truetype(str(FONT_DIR / "consolab.ttf"), 48)
        draw.rounded_rectangle((30, 20, 68, 82), radius=8, fill=(240, 235, 255))
        draw.rectangle((32, 76, 66, 82), fill=(129, 82, 231))
        draw.text((40, 24), "b", font=font, fill=(84, 49, 198))
        x = 76
        for ch in "oth":
            draw.text((x, 24), ch, font=font, fill=(39, 33, 65))
            x += 38
        bgr = np.array(canvas)[:, :, ::-1].copy()
        bgra = bgr_to_bgra(bgr)
        normalized, _ = normalize_word_image(bgra)
        repacked, _ = collapse_letter_gaps_with_info(bgra)
        # The underline rows under the "b" must be gone (white) in both outputs.
        norm_gray = normalized[..., 0]
        self.assertTrue((norm_gray[74:84, 30:70] == 255).all())
        self.assertGreater(int((repacked[..., 0] < 128).sum()), 50)

    def test_progress_counts_only_leading_green_letters(self):
        # Real live-page capture: "coh" typed (green), "e" current (purple).
        path = ASSETS / "coherence_progress3.png"
        if not path.exists():
            self.skipTest("progress regression asset missing")
        img = np.array(Image.open(path).convert("RGB"))[:, :, ::-1].copy()
        self.assertEqual(count_progress(bgr_to_bgra(img)), 3)
        # Nothing typed yet: the current first letter is purple, not green.
        path = ASSETS / "both_highlight.png"
        if not path.exists():
            self.skipTest("highlight regression asset missing")
        img = np.array(Image.open(path).convert("RGB"))[:, :, ::-1].copy()
        self.assertEqual(count_progress(bgr_to_bgra(img)), 0)
        # Plain dark-on-white word: no progress.
        plain = render_spaced("queue", "segoeuib.ttf", 44, 24)
        self.assertEqual(count_progress(bgr_to_bgra(plain)), 0)

    def test_hyphenated_word_reports_dash_glyph(self):
        img = render_spaced("air-conditioner", "segoeuib.ttf", 44, 20)
        _, has_dash = collapse_letter_gaps_with_info(img)
        self.assertTrue(has_dash)

    def test_normal_words_report_no_dash_glyph(self):
        for word in ("airline", "accommodate", "rhythm", "queue", "ill"):
            with self.subTest(word=word):
                img = render_spaced(word, "segoeuib.ttf", 44, 24)
                _, has_dash = collapse_letter_gaps_with_info(img)
                self.assertFalse(has_dash)


class WindowsOcrIntegrationTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        try:
            cls.engine = WindowsOcrEngine()
        except OcrUnavailableError as exc:
            raise unittest.SkipTest(f"Windows OCR unavailable: {exc}")

    def run_ocr(self, bgr: np.ndarray):
        return asyncio.run(self.engine.recognize(bgr_to_bgra(bgr)))

    def test_spaced_words_from_several_fonts_and_gaps(self):
        words = ["queue", "rhythm", "accommodate", "maintenance", "bureaucracy",
                 "entrepreneur", "Extraordinary", "phenomenon", "sophisticated",
                 "acknowledgement"]
        fonts = ["segoeuib.ttf", "arialbd.ttf", "georgiab.ttf", "consolab.ttf"]
        if not all((FONT_DIR / f).exists() for f in fonts):
            self.skipTest("test fonts missing")
        for font in fonts:
            for word in words:
                for gap in (0, 16, 28):
                    with self.subTest(word=word, font=font, gap=gap):
                        img = render_spaced(word, font, 44, gap, per_letter=(gap > 0))
                        out = self.run_ocr(img)
                        self.assertEqual((out.word or "").lower(), word.lower(),
                                         f"raw OCR text was {out.raw_text!r}")
                        self.assertFalse(out.has_dash, f"raw OCR text was {out.raw_text!r}")

    def test_mixed_panel_style_image(self):
        # Approximate the game panel: tag + big letter-spaced word + description.
        font_big = ImageFont.truetype(str(FONT_DIR / "segoeuib.ttf"), 44)
        font_small = ImageFont.truetype(str(FONT_DIR / "msyh.ttc"), 16)
        canvas = Image.new("RGB", (1040, 210), (252, 251, 255))
        draw = ImageDraw.Draw(canvas)
        draw.text((380, 4), "到期复习·第 34 词   本局首词", font=font_small, fill=(180, 120, 30))
        word = "entrepreneur"
        x = 230
        for ch in word:
            draw.text((x, 40), ch, font=font_big, fill=(45, 42, 80))
            x += 44
        draw.text((390, 116), "n. 企业家，创业者", font=font_small, fill=(90, 90, 110))
        bgr = np.array(canvas)[:, :, ::-1].copy()
        out = self.run_ocr(bgr)
        self.assertEqual(out.word, word, f"raw OCR text was {out.raw_text!r}")

    def test_one_letter_and_empty_regions(self):
        blank = np.full((80, 300, 3), 250, dtype=np.uint8)
        out = self.run_ocr(blank)
        self.assertIsNone(out.word)

    def test_highlighted_lowercase_l_screenshot(self):
        # Real screenshot from a game: "airline" with the current "l"
        # highlighted; Windows OCR reads the highlighted l as "1"/capital I.
        path = ASSETS / "airline_highlight.png"
        if not path.exists():
            self.skipTest("airline regression asset missing")
        img = np.array(Image.open(path).convert("RGB"))[:, :, ::-1].copy()
        out = self.run_ocr(img)
        self.assertEqual((out.word or "").lower(), "airline")
        self.assertEqual(out.word, out.word.lower())
        self.assertFalse(out.has_dash)

    def test_hyphenated_word_screenshot_is_flagged(self):
        # Real screenshot from a game: "air-conditioner".  It must be reported
        # as hyphenated (so the worker can skip it) and still yield the full
        # letters-only word for when the skip switch is turned off.
        path = ASSETS / "air_conditioner.png"
        if not path.exists():
            self.skipTest("air-conditioner regression asset missing")
        img = np.array(Image.open(path).convert("RGB"))[:, :, ::-1].copy()
        out = self.run_ocr(img)
        self.assertTrue(out.has_dash, f"raw OCR text was {out.raw_text!r}")
        self.assertEqual(out.word, "airconditioner")

    def test_highlighted_first_letter_is_read_correctly(self):
        # Real live-page capture: "both" with the current letter "b" shown
        # purple in a lavender box with an underline.  It used to be read as
        # "0th" (-> "oth"), which made the automator type a wrong first letter
        # and stall on the word forever.
        path = ASSETS / "both_highlight.png"
        if not path.exists():
            self.skipTest("highlight regression asset missing")
        img = np.array(Image.open(path).convert("RGB"))[:, :, ::-1].copy()
        out = self.run_ocr(img)
        self.assertEqual(out.word, "both", f"raw OCR text was {out.raw_text!r}")
        self.assertFalse(out.has_dash)

    def test_progress_frame_is_read_correctly(self):
        path = ASSETS / "coherence_progress3.png"
        if not path.exists():
            self.skipTest("progress regression asset missing")
        img = np.array(Image.open(path).convert("RGB"))[:, :, ::-1].copy()
        out = self.run_ocr(img)
        self.assertEqual(out.word, "coherence", f"raw OCR text was {out.raw_text!r}")
        self.assertFalse(out.has_dash)

    def test_synthetic_hyphenated_words_are_flagged(self):
        for word in ("well-known", "self-made", "long-term"):
            with self.subTest(word=word):
                img = render_spaced(word, "segoeuib.ttf", 44, 20)
                out = self.run_ocr(img)
                self.assertTrue(out.has_dash, f"raw OCR text was {out.raw_text!r}")
                self.assertEqual(out.word, word.replace("-", ""))


class UniversalTextTests(unittest.TestCase):
    def test_normalize_fullwidth_latin_keeps_punctuation(self):
        from snaptype.ocr import normalize_ocr_text

        self.assertEqual(normalize_ocr_text("ａｉｒ-ｃｏｎｄｉｔｉｏｎｅｒ"), "air-conditioner")
        self.assertEqual(normalize_ocr_text("２０２４－１２"), "2024－12")
        self.assertEqual(normalize_ocr_text("中 文 识 别 ， 你 好 ！"), "中文识别，你好！")
        self.assertEqual(normalize_ocr_text("don't"), "don't")

    def test_digit_letter_repair_only_inside_words(self):
        from snaptype.ocr import _repair_digit_letters

        self.assertEqual(_repair_digit_letters("c0mpany"), "company")
        self.assertEqual(_repair_digit_letters("air1ine"), "airline")
        self.assertEqual(_repair_digit_letters("2024-12-29"), "2024-12-29")
        self.assertEqual(_repair_digit_letters("3.14"), "3.14")
        self.assertEqual(_repair_digit_letters("café"), "café")
        # Chinese text is never rewritten by the letter repair.
        self.assertEqual(_repair_digit_letters("我是中国人0"), "我是中国人0")

    def test_cjk_punctuation_repair(self):
        from snaptype.ocr import fix_cjk_punctuation

        self.assertEqual(fix_cjk_punctuation("我是中国人0"), "我是中国人。")
        self.assertEqual(fix_cjk_punctuation("我是中国人o"), "我是中国人。")
        self.assertEqual(fix_cjk_punctuation("你好0 世界"), "你好。 世界")
        self.assertEqual(fix_cjk_punctuation("你好,世界!"), "你好，世界！")
        self.assertEqual(fix_cjk_punctuation("苹果，香蕉!"), "苹果，香蕉！")
        self.assertEqual(fix_cjk_punctuation("第0章"), "第0章")
        # English-only text is left untouched.
        self.assertEqual(fix_cjk_punctuation("Hello, world! 2024."), "Hello, world! 2024.")
        self.assertEqual(fix_cjk_punctuation("don't"), "don't")


class UniversalOcrTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        try:
            from snaptype.ocr import RapidOcrEngine

            cls.engine = RapidOcrEngine()
        except Exception as exc:  # pragma: no cover - depends on host packages
            raise unittest.SkipTest(f"RapidOCR unavailable: {exc}")

    def run_ocr(self, bgr: np.ndarray, mode: str = "word"):
        return asyncio.run(self.engine.recognize(bgr_to_bgra(bgr), mode=mode))

    @staticmethod
    def render(text: str, font_file: str = "arial.ttf", size: int = 52) -> np.ndarray:
        font = ImageFont.truetype(str(FONT_DIR / font_file), size)
        img = Image.new("RGB", (900, 150), "white")
        ImageDraw.Draw(img).text((30, 30), text, fill="black", font=font)
        return np.array(img)[:, :, ::-1].copy()

    def test_english_punctuation_is_preserved(self):
        cases = {"don't": "don't", "e-mail": "e-mail", "well-known": "well-known", "café": "café"}
        for text, expected in cases.items():
            with self.subTest(text=text):
                out = self.run_ocr(self.render(text))
                self.assertEqual((out.word or "").lower(), expected.lower(), out.raw_text)

    def test_digits_and_hyphenated_numbers(self):
        out = self.run_ocr(self.render("2024-12-29"))
        self.assertEqual(out.word, "2024-12-29")
        self.assertTrue(out.has_dash)

    def test_line_mode_keeps_spaces_and_punctuation(self):
        text = "The quick brown fox jumps over the lazy dog."
        out = self.run_ocr(self.render(text, "arial.ttf", 30), mode="line")
        self.assertEqual(out.word, text, out.raw_text)
        out = self.run_ocr(self.render("Hello, world!"), mode="line")
        self.assertEqual(out.word, "Hello, world!", out.raw_text)

    def test_chinese_word_and_line(self):
        for text in ("中文识别测试，你好！", "今天天气很好。"):
            with self.subTest(text=text):
                out = self.run_ocr(self.render(text, "msyh.ttc", 48))
                self.assertEqual(out.word, text, out.raw_text)
        out = self.run_ocr(self.render("中文识别测试，你好！", "msyh.ttc", 48), mode="line")
        self.assertEqual(out.word, "中文识别测试，你好！", out.raw_text)

    def test_tight_chinese_line_keeps_trailing_full_stop(self):
        # A tight crop around "今天天气很好。" used to lose the trailing "。"
        # in line mode; the white margin keeps it.
        font = ImageFont.truetype(str(FONT_DIR / "msyh.ttc"), 48)
        text = "今天天气很好。"
        tmp = Image.new("RGB", (10, 10))
        bbox = ImageDraw.Draw(tmp).textbbox((0, 0), text, font=font)
        img = Image.new("RGB", (bbox[2] - bbox[0] + 4, bbox[3] - bbox[1] + 4), "white")
        ImageDraw.Draw(img).text((2 - bbox[0], 2 - bbox[1]), text, fill="black", font=font)
        bgr = np.array(img)[:, :, ::-1].copy()
        out = self.run_ocr(bgr, mode="line")
        self.assertEqual(out.word, text, out.raw_text)

    def test_chinese_period_screenshot(self):
        path = ASSETS / "chinese_period.png"
        if not path.exists():
            self.skipTest("chinese period asset missing")
        img = np.array(Image.open(path).convert("RGB"))[:, :, ::-1].copy()
        for mode in ("word", "line"):
            with self.subTest(mode=mode):
                out = self.run_ocr(img, mode=mode)
                self.assertEqual(out.word, "我是中国人。", out.raw_text)
        # OCR reading the "。" as "0" is corrected to the full stop as well.
        from snaptype.ocr import fix_cjk_punctuation

        self.assertEqual(fix_cjk_punctuation("我是中国人0"), "我是中国人。")

    def test_spaced_game_words_across_fonts(self):
        fonts = ["segoeuib.ttf", "arialbd.ttf", "georgiab.ttf", "consolab.ttf"]
        if not all((FONT_DIR / f).exists() for f in fonts):
            self.skipTest("test fonts missing")
        for font in fonts:
            for word in ("queue", "rhythm", "accommodate"):
                with self.subTest(word=word, font=font):
                    out = self.run_ocr(render_spaced(word, font, 44, 24))
                    self.assertEqual((out.word or "").lower(), word, out.raw_text)

    def test_game_assets_still_recognized(self):
        for name, expected, dash in (
            ("airline_highlight.png", "airline", False),
            ("both_highlight.png", "both", False),
            ("coherence_progress3.png", "coherence", False),
            ("air_conditioner.png", "air-conditioner", True),
        ):
            path = ASSETS / name
            if not path.exists():
                continue
            with self.subTest(name=name):
                img = np.array(Image.open(path).convert("RGB"))[:, :, ::-1].copy()
                out = self.run_ocr(img)
                self.assertEqual((out.word or "").lower(), expected, out.raw_text)
                self.assertEqual(out.has_dash, dash)


if __name__ == "__main__":
    unittest.main()
