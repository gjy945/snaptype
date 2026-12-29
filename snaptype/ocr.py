"""OCR for small screen regions: universal engine (中文/英文/数字/标点) + legacy Windows OCR."""

from __future__ import annotations

import asyncio
import os
import re
import time
import unicodedata
from dataclasses import dataclass
from typing import Any, Iterable

import numpy as np

from .preprocess import collapse_letter_gaps_with_info, normalize_word_image


class OcrUnavailableError(RuntimeError):
    """Raised when Windows OCR or an OCR language pack is unavailable."""


@dataclass(frozen=True)
class OcrOutcome:
    word: str | None
    raw_text: str
    ocr_ms: float
    used_preprocess: bool = False
    source: str = ""
    has_dash: bool = False


@dataclass(frozen=True)
class _Candidate:
    text: str
    height: float
    latin_only: bool
    cx: float


_TOKEN_RE = re.compile(r"[A-Za-z0-9]+")
# Hyphen/minus/dash-like separators, including Unicode variants and underscore.
_DASH_CHARS = "-‐‑‒–—−﹣－_"
_DASH_RE = re.compile("[" + re.escape(_DASH_CHARS) + "]")
# A single word-like line: letters/digits separated only by spaces or dashes
# (a lone dash is allowed too: it can be one OCR fragment of a hyphenated word).
_WORD_LINE_RE = re.compile(
    r"[A-Za-z0-9\s" + re.escape(_DASH_CHARS) + r"]+"
)


def contains_dash(text: str | None) -> bool:
    """True when text contains a hyphen/dash-like character."""
    return bool(text) and _DASH_RE.search(text) is not None


def is_word_line(text: str) -> bool:
    """True for a line made only of letters/digits with spaces or dashes."""
    stripped = (text or "").strip()
    return bool(stripped) and _WORD_LINE_RE.fullmatch(stripped) is not None


def _repair_l_confusions(word: str) -> str:
    """Repair the classic OCR l/I/L confusion inside an otherwise lowercase word.

    Game fonts often draw a lowercase "l" like a "1" (or a capital "I"/"L").
    When exactly one capital I/L remains after the first letter of a mostly
    lowercase word, it is almost always that lowercase l.  Example:
    ``airIine`` -> ``airline``, ``AirLine`` -> ``Airline``.
    """
    if len(word) < 3:
        return word
    if sum(1 for ch in word[1:] if ch.islower()) < 2:
        return word
    stray = [i for i, ch in enumerate(word) if i > 0 and ch in ("I", "L")]
    uppercase = [i for i, ch in enumerate(word) if ch.isupper()]
    if len(stray) == 1 and len(uppercase) <= 2:
        i = stray[0]
        # A capital preceded directly by another capital is likely CamelCase
        # (ILove, CLI), not a lowercase l misread.
        if word[i - 1].isupper():
            return word
        left_lower = word[i - 1].islower()
        right_lower = i + 1 < len(word) and word[i + 1].islower()
        if left_lower or right_lower:
            return word[:i] + "l" + word[i + 1:]
    return word


def clean_letters(token: str) -> str:
    """Normalize an OCR token into ASCII letters.

    Accents are stripped, and characters commonly confused with letters
    (0 -> o, 1 -> l, stray capital I/L -> lowercase l) are repaired when they
    appear inside a word.  Tokens with no letters at all (labels such as
    "34") are discarded.
    """
    if not token:
        return ""
    normalized = unicodedata.normalize("NFKD", token).encode("ascii", "ignore").decode("ascii")
    normalized = re.sub(r"[^A-Za-z0-9]", "", normalized)
    if not normalized or not any(ch.isalpha() for ch in normalized):
        return ""
    normalized = normalized.replace("0", "o").replace("1", "l")
    normalized = "".join(ch for ch in normalized if ch.isalpha())
    return _repair_l_confusions(normalized)


def _line_geometry(line: Any, default_height: float) -> tuple[float, float, float]:
    """Return (height, center_x, bottom) of an OCR line from its word boxes."""
    words = list(getattr(line, "words", None) or [])
    rects = []
    for word in words:
        rect = getattr(word, "bounding_rect", None)
        if rect is None:
            continue
        try:
            rects.append((float(rect.x), float(rect.y), float(rect.width), float(rect.height)))
        except (AttributeError, TypeError, ValueError):
            continue
    if not rects:
        return default_height, 0.0, 0.0
    top = min(r[1] for r in rects)
    bottom = max(r[1] + r[3] for r in rects)
    left = min(r[0] for r in rects)
    right = max(r[0] + r[2] for r in rects)
    height = max(1.0, bottom - top)
    return height, (left + right) / 2.0, bottom


def extract_candidates(
    lines: Iterable[Any], region_width: float = 0.0, region_height: float = 0.0
) -> list[_Candidate]:
    """Turn OCR lines into word candidates with geometry-based scores."""
    default_height = max(8.0, region_height * 0.25) if region_height else 24.0
    candidates: list[_Candidate] = []
    for line in lines or []:
        text = (getattr(line, "text", "") or "").strip()
        if not text:
            continue
        height, cx, _bottom = _line_geometry(line, default_height)
        tokens = _TOKEN_RE.findall(text)
        if not tokens:
            continue
        latin_only = is_word_line(text)
        if latin_only:
            # A word-like line inside a one-word region is the word itself.
            # Joining also repairs OCR splitting spaced letters ("rhyth m")
            # and hyphenated words ("air-conditioner" -> "airconditioner").
            letters = clean_letters("".join(tokens))
            if letters:
                candidates.append(_Candidate(letters, height, True, cx))
        else:
            for token in tokens:
                letters = clean_letters(token)
                if letters:
                    candidates.append(_Candidate(letters, height, False, cx))
    return candidates


def pick_candidate(
    candidates: list[_Candidate], region_width: float = 0.0, region_height: float = 0.0
) -> str | None:
    """Choose the most word-like candidate: biggest text first, then longest."""
    if not candidates:
        return None
    max_height = max(c.height for c in candidates) or 1.0
    center_x = region_width / 2.0 if region_width else 0.0

    def key(c: _Candidate):
        # Quantise height into 25% buckets so words on the same line tie and
        # the longer / cleaner token wins, while clearly taller text dominates.
        bucket = int(round(4.0 * c.height / max_height))
        closer = -abs(c.cx - center_x) if region_width else 0.0
        return (bucket, 1 if c.latin_only else 0, len(c.text), round(c.height, 2), closer)

    return max(candidates, key=key).text


def extract_word_from_lines(
    lines: Iterable[Any], region_width: float = 0.0, region_height: float = 0.0
) -> str | None:
    return pick_candidate(
        extract_candidates(lines, region_width, region_height), region_width, region_height
    )


def extract_preprocessed_word(
    lines: Iterable[Any], region_width: float = 0.0, region_height: float = 0.0
) -> str | None:
    """Extract the word from the gap-compressed image.

    That image already contains just one text band, so if OCR splits it into
    several lines (often around a highlighted/selected letter), all Latin
    fragments belong together.  Joining them avoids typing a partial word such
    as "air" for "airline".
    """
    line_texts = [
        (getattr(line, "text", "") or "").strip()
        for line in (lines or [])
    ]
    line_texts = [text for text in line_texts if text]
    if line_texts and all(is_word_line(text) for text in line_texts):
        tokens = _TOKEN_RE.findall(" ".join(line_texts))
        joined = clean_letters("".join(tokens))
        if joined:
            return joined
    return extract_word_from_lines(lines, region_width, region_height)


def reconcile_words(
    compressed_word: str | None, raw_word: str | None
) -> tuple[str | None, str]:
    """Combine the preprocessing OCR and raw OCR readings.

    Returns (word, source).  If one reading is a shortened piece of the other
    (common when the current letter is highlighted or the word is split into
    OCR fragments), the longer, complete reading wins.  Otherwise the
    preprocessing reading stays authoritative.  If both agree except for case,
    the all-lowercase reading is preferred, which keeps game input consistent.
    """
    compressed_word = compressed_word or None
    raw_word = raw_word or None
    if compressed_word is None and raw_word is None:
        return None, "preprocess"
    if compressed_word is None:
        return raw_word, "raw"
    if raw_word is None:
        return compressed_word, "preprocess"

    c_key = compressed_word.lower()
    r_key = raw_word.lower()
    if c_key == r_key:
        if compressed_word.islower() and not raw_word.islower():
            return compressed_word, "preprocess"
        if raw_word.islower() and not compressed_word.islower():
            return raw_word, "raw"
        return compressed_word, "preprocess"

    if len(c_key) != len(r_key):
        longer_word, longer_key = (
            (compressed_word, c_key) if len(c_key) > len(r_key) else (raw_word, r_key)
        )
        shorter_key = r_key if longer_word is compressed_word else c_key
        if shorter_key and shorter_key in longer_key:
            source = "preprocess" if longer_word is compressed_word else "raw"
            return longer_word, source

    return compressed_word, "preprocess"


class WindowsOcrEngine:
    """Thin async wrapper around Windows.Media.Ocr (English, in-memory images)."""

    def __init__(self) -> None:
        try:
            from winsdk.windows.globalization import Language
            from winsdk.windows.graphics.imaging import BitmapPixelFormat, SoftwareBitmap
            from winsdk.windows.media.ocr import OcrEngine
            from winsdk.windows.security.cryptography import CryptographicBuffer
        except Exception as exc:  # pragma: no cover - depends on host packages
            raise OcrUnavailableError(
                "未找到 Windows OCR 组件（winsdk）。请先运行：pip install winsdk"
            ) from exc

        self._SoftwareBitmap = SoftwareBitmap
        self._BitmapPixelFormat = BitmapPixelFormat
        self._CryptographicBuffer = CryptographicBuffer
        self._engine = self._create_engine(OcrEngine, Language)
        if self._engine is None:
            raise OcrUnavailableError(
                "Windows 没有可用的 OCR 语言包。请在「设置 → 时间和语言 → 语言」中安装“英语(美国)”后重试。"
            )
        try:
            self.max_dimension = int(OcrEngine.max_image_dimension)
        except Exception:
            self.max_dimension = 10000
        self.language = getattr(getattr(self._engine, "recognizer_language", None), "language_tag", "") or ""

    @staticmethod
    def _create_engine(OcrEngine, Language):
        for tag in ("en-US", "en-GB"):
            try:
                language = Language(tag)
                if OcrEngine.is_language_supported(language):
                    engine = OcrEngine.try_create_from_language(language)
                    if engine is not None:
                        return engine
            except Exception:
                continue
        try:
            engine = OcrEngine.try_create_from_user_profile_languages()
            if engine is not None:
                return engine
        except Exception:
            pass
        try:
            languages = list(OcrEngine.available_recognizer_languages)
        except Exception:
            languages = []
        # Prefer any English recognizer, then fall back to the first available one.
        languages.sort(key=lambda lang: 0 if str(lang.language_tag).lower().startswith("en") else 1)
        for language in languages:
            try:
                engine = OcrEngine.try_create_from_language(language)
                if engine is not None:
                    return engine
            except Exception:
                continue
        return None

    async def _recognize_bgra(self, bgra: np.ndarray) -> Any:
        array = np.ascontiguousarray(bgra, dtype=np.uint8)
        if array.ndim != 3 or array.shape[2] < 4:
            raise ValueError("OCR 需要 BGRA 图像")
        height, width = array.shape[:2]
        buffer = self._CryptographicBuffer.create_from_byte_array(array.tobytes())
        bitmap = self._SoftwareBitmap.create_copy_from_buffer(
            buffer, self._BitmapPixelFormat.BGRA8, width, height
        )
        return await self._engine.recognize_async(bitmap)

    @staticmethod
    def _pad_for_ocr(image: np.ndarray, min_width: int = 640, min_height: int = 200) -> np.ndarray:
        """Center the image on a white canvas of at least min_width x min_height.

        Windows OCR sometimes returns nothing at all for very small crops
        (short words such as "bay" in a tight box); a normal-sized white
        canvas makes recognition reliable without any upscaling cost.
        """
        array = np.ascontiguousarray(image)
        h, w = array.shape[:2]
        out_w = max(w, min_width)
        out_h = max(h, min_height)
        if out_w == w and out_h == h:
            return array
        if array.ndim == 2:
            canvas = np.full((out_h, out_w), 255, dtype=np.uint8)
        else:
            canvas = np.full((out_h, out_w, array.shape[2]), 255, dtype=np.uint8)
            if array.shape[2] >= 4:
                canvas[..., 3] = 255
        y = (out_h - h) // 2
        x = (out_w - w) // 2
        canvas[y : y + h, x : x + w] = array
        return canvas

    @staticmethod
    def _as_bgra(image: np.ndarray) -> np.ndarray:
        array = np.ascontiguousarray(image, dtype=np.uint8)
        if array.ndim == 2:
            gray = array
            return np.ascontiguousarray(
                np.dstack([gray, gray, gray, np.full(gray.shape, 255, dtype=np.uint8)])
            )
        if array.ndim == 3 and array.shape[2] == 3:
            return np.ascontiguousarray(
                np.dstack([array, np.full(array.shape[:2], 255, dtype=np.uint8)])
            )
        return array

    async def recognize(self, bgra: np.ndarray, mode: str = "word") -> OcrOutcome:
        """Recognize the single word in a BGRA frame (as captured by mss)."""
        started = time.perf_counter()
        frame = self._as_bgra(bgra)
        height, width = frame.shape[:2]
        if width < 4 or height < 4:
            return OcrOutcome(None, "", 0.0, False, "empty")

        raw_texts: list[str] = []
        compressed_word: str | None = None
        compressed_text = ""
        has_dash = False

        # 1) Primary: collapse wide letter gaps, then OCR the repacked word.
        processed_raw, preprocess_has_dash = collapse_letter_gaps_with_info(frame)
        has_dash = preprocess_has_dash
        processed = self._pad_for_ocr(self._as_bgra(processed_raw))
        ph, pw = processed.shape[:2]
        if max(ph, pw) <= self.max_dimension:
            result = await self._recognize_bgra(processed)
            compressed_text = result.text or ""
            raw_texts.append(compressed_text)
            compressed_word = extract_preprocessed_word(result.lines, pw, ph)
            has_dash = has_dash or contains_dash(compressed_text)

        # 2) Original layout, but normalized to plain black-on-white text with
        #    the game's highlight box/underline removed.  Running both readings
        #    lets us recover the full word when one engine returns only a piece
        #    of it or misreads the highlighted current letter (e.g. the purple
        #    "b" in "both" being read as "0th").
        normalized_raw, normalize_has_dash = normalize_word_image(frame)
        has_dash = has_dash or normalize_has_dash
        normalized = self._pad_for_ocr(self._as_bgra(normalized_raw))
        nh, nw = normalized.shape[:2]
        raw_text = ""
        raw_word: str | None = None
        if max(nh, nw) <= self.max_dimension:
            result_raw = await self._recognize_bgra(normalized)
            raw_text = result_raw.text or ""
            raw_texts.append(raw_text)
            raw_word = extract_word_from_lines(result_raw.lines, nw, nh)
        else:
            result_raw = await self._recognize_bgra(frame)
            raw_text = result_raw.text or ""
            raw_texts.append(raw_text)
            raw_word = extract_word_from_lines(result_raw.lines, width, height)

        word, source = reconcile_words(compressed_word, raw_word)
        if source == "raw" or compressed_word is None:
            has_dash = has_dash or contains_dash(raw_text)
        else:
            has_dash = has_dash or contains_dash(compressed_text)

        elapsed_ms = (time.perf_counter() - started) * 1000.0
        return OcrOutcome(
            word=word,
            raw_text=" | ".join(t for t in raw_texts if t),
            ocr_ms=elapsed_ms,
            used_preprocess=source == "preprocess",
            source=source,
            has_dash=has_dash,
        )


# --------------------------------------------------------------------------
# Universal engine (RapidOCR / PP-OCRv4): bundled models, 中文 + 英文 + 数字 +
# 标点, no dependency on OS OCR language packs.
# --------------------------------------------------------------------------

_FULLWIDTH_LATIN = str.maketrans(
    "ＡＢＣＤＥＦＧＨＩＪＫＬＭＮＯＰＱＲＳＴＵＶＷＸＹＺ"
    "ａｂｃｄｅｆｇｈｉｊｋｌｍｎｏｐｑｒｓｔｕｖｗｘｙｚ"
    "０１２３４５６７８９",
    "ABCDEFGHIJKLMNOPQRSTUVWXYZ"
    "abcdefghijklmnopqrstuvwxyz"
    "0123456789",
)
_CJK_CHARS = r"\u2e80-\u9fff\uf900-\ufaff"
_CJK_PUNCT = r"\u3000-\u303f\uff00-\uffef"
_CJK_GAP_RE = re.compile(
    rf"(?<=[{_CJK_CHARS}{_CJK_PUNCT}])\s+(?=[{_CJK_CHARS}{_CJK_PUNCT}])"
)


def normalize_ocr_text(text: str) -> str:
    """Normalize OCR output without dropping punctuation or CJK characters.

    Full-width Latin letters/digits are folded to ASCII (OCR often returns
    ``aｉrlinｅ``), non-breaking/ideographic spaces become plain spaces, and the
    spaces Windows OCR inserts between CJK characters are removed.
    """
    if not text:
        return ""
    text = text.translate(_FULLWIDTH_LATIN)
    text = text.replace("\u3000", " ").replace("\xa0", " ")
    text = _CJK_GAP_RE.sub("", text)
    return text


def _repair_digit_letters(word: str) -> str:
    """Fix OCR 0/1 -> o/l confusions inside words, without touching real numbers.

    ``c0mpany`` -> ``company`` and ``air1ine`` -> ``airline``, while ``2024``
    and ``3.14`` stay untouched because their digits are not next to letters.
    Only pure-ASCII words are repaired, so Chinese text such as ``我是中国人0``
    is left for :func:`fix_cjk_punctuation` to turn into ``我是中国人。``.
    """
    if len(word) < 3 or not word.isascii():
        return word
    if sum(1 for ch in word if ch.isalpha()) < 2:
        return word
    chars = list(word)
    changed = False
    for i, ch in enumerate(chars):
        if ch not in ("0", "1"):
            continue
        left = i > 0 and chars[i - 1].isalpha()
        right = i + 1 < len(chars) and chars[i + 1].isalpha()
        if left or right:
            chars[i] = "o" if ch == "0" else "l"
            changed = True
    out = "".join(chars)
    if changed and out.isascii():
        out = _repair_l_confusions(out)
    return out


_CJK_CHAR_RE = re.compile(rf"[{_CJK_CHARS}]")
_CJK_ASCII_PUNCT_RE = re.compile(rf"(?<=[{_CJK_CHARS}])([,.!?:;()])")
_CJK_STOP_RE = re.compile(rf"(?<=[{_CJK_CHARS}])[0oO](?=$|[\s{_CJK_PUNCT}])")
_FULLWIDTH_PUNCT = {
    ",": "，",
    ".": "。",
    "!": "！",
    "?": "？",
    ":": "：",
    ";": "；",
    "(": "（",
    ")": "）",
}


def fix_cjk_punctuation(text: str) -> str:
    """Repair Chinese punctuation that OCR tends to read as ASCII look-alikes.

    The full stop ``。`` is a small circle and is frequently recognized as
    ``0`` / ``o`` / ``O`` (or dropped in favour of half-width ``.``); half-width
    ``, ! ? : ;`` right after Chinese characters are also folded to full-width.
    English text without CJK characters is returned unchanged.
    """
    if not text or not _CJK_CHAR_RE.search(text):
        return text
    text = _CJK_STOP_RE.sub("。", text)
    text = _CJK_ASCII_PUNCT_RE.sub(lambda m: _FULLWIDTH_PUNCT[m.group(1)], text)
    return text


@dataclass(frozen=True)
class _BoxItem:
    text: str
    x0: float
    y0: float
    x1: float
    y1: float
    score: float

    @property
    def height(self) -> float:
        return max(1.0, self.y1 - self.y0)

    @property
    def cx(self) -> float:
        return (self.x0 + self.x1) / 2.0

    @property
    def cy(self) -> float:
        return (self.y0 + self.y1) / 2.0


def _group_lines(items: list[_BoxItem]) -> list[list[_BoxItem]]:
    """Group OCR boxes into visual lines by vertical overlap."""
    lines: list[list[_BoxItem]] = []
    for item in sorted(items, key=lambda it: (it.cy, it.x0)):
        placed = False
        for line in lines:
            top = min(i.y0 for i in line)
            bottom = max(i.y1 for i in line)
            overlap = min(bottom, item.y1) - max(top, item.y0)
            if overlap > 0.4 * min(max(1.0, bottom - top), item.height):
                line.append(item)
                placed = True
                break
        if not placed:
            lines.append([item])
    return lines


def _all_text_from_items(items: list[_BoxItem], keep_spaces: bool) -> str:
    """Join every OCR box in reading order (top-to-bottom, left-to-right)."""
    lines = _group_lines(items)
    lines.sort(key=lambda line: min(i.y0 for i in line))
    parts: list[str] = []
    for line in lines:
        ordered = sorted(line, key=lambda it: it.x0)
        parts.append(" ".join(it.text for it in ordered))
    text = normalize_ocr_text(" ".join(parts))
    if keep_spaces:
        return re.sub(r"\s+", " ", text).strip()
    return re.sub(r"\s+", "", text)


def _pick_word_from_items(
    items: list[_BoxItem], region_width: float = 0.0, region_height: float = 0.0
) -> tuple[str | None, float]:
    """Choose the most word-like line/box: tallest text first, then confidence."""
    lines = _group_lines(items)
    infos: list[tuple[str, float, float, float]] = []
    for line in lines:
        ordered = sorted(line, key=lambda it: it.x0)
        text = normalize_ocr_text(" ".join(it.text for it in ordered)).strip()
        if not text:
            continue
        height = max(it.height for it in ordered)
        weights = sum(it.height for it in ordered) or 1.0
        score = sum(it.score * it.height for it in ordered) / weights
        cx = sum(it.cx for it in ordered) / len(ordered)
        infos.append((text, height, score, cx))
    if not infos:
        return None, 0.0
    max_height = max(i[1] for i in infos) or 1.0
    center_x = region_width / 2.0 if region_width else 0.0

    def key(info: tuple[str, float, float, float]):
        text, height, score, cx = info
        bucket = int(round(4.0 * height / max_height))
        closer = -abs(cx - center_x) if region_width else 0.0
        return (bucket, round(score, 2), len(text), round(height, 2), closer)

    text, _height, score, _cx = max(infos, key=key)
    tokens = text.split()
    if len(tokens) > 1:
        if all(len(tok) == 1 for tok in tokens):
            text = "".join(tokens)
        else:
            def token_key(tok: str):
                return (1 if any(ch.isalnum() for ch in tok) else 0, len(tok))

            text = max(tokens, key=token_key)
    else:
        text = tokens[0] if tokens else ""
    return (text or None), score


def _merge_readings(
    first: tuple[str, float, str] | None, second: tuple[str, float, str] | None
) -> tuple[str, float, str] | None:
    """Combine two readings of the same word: complete reading wins, else confidence."""
    if first is None:
        return second
    if second is None:
        return first
    wa, sa, _srca = first
    wb, sb, _srcb = second
    ka, kb = wa.lower(), wb.lower()
    if ka == kb:
        if wa.islower() and not wb.islower():
            return first
        if wb.islower() and not wa.islower():
            return second
        return first if sa >= sb else second
    if ka in kb:
        return second
    if kb in ka:
        return first
    return first if sa >= sb else second


class RapidOcrEngine:
    """Universal OCR engine backed by RapidOCR (PP-OCRv4, models bundled).

    Reads Chinese, English, digits and punctuation on any Windows/Linux PC
    without relying on the operating system's OCR language packs.
    """

    def __init__(self) -> None:
        try:
            from rapidocr_onnxruntime import RapidOCR
        except Exception as exc:  # pragma: no cover - depends on host packages
            raise OcrUnavailableError(
                "未找到内置 OCR 引擎（rapidocr-onnxruntime）。请先运行：pip install rapidocr-onnxruntime"
            ) from exc
        threads = max(1, min(4, os.cpu_count() or 2))
        try:
            self._ocr = RapidOCR(
                use_cls=False,
                det_limit_type="max",
                det_limit_side_len=960,
                intra_op_num_threads=threads,
                inter_op_num_threads=1,
            )
        except Exception as exc:  # pragma: no cover - depends on host packages
            raise OcrUnavailableError(f"内置 OCR 引擎初始化失败：{exc}") from exc
        self.language = "multi"
        self.max_dimension = 100000

    @staticmethod
    def _as_bgra(image: np.ndarray) -> np.ndarray:
        return WindowsOcrEngine._as_bgra(image)

    @staticmethod
    def _to_bgr(image: np.ndarray) -> np.ndarray:
        array = np.ascontiguousarray(image)
        if array.ndim == 3 and array.shape[2] >= 3:
            return np.ascontiguousarray(array[..., :3])
        return array

    @staticmethod
    def _pad_image(
        bgr: np.ndarray, min_width: int = 640, min_height: int = 200, margin: int = 16
    ) -> np.ndarray:
        """Center the image on a white canvas with a margin.

        RapidOCR's detector drops small punctuation sitting right at the crop
        edge (e.g. a trailing ``。`` or ``!`` in a tight screenshot); a white
        margin and a normal-sized canvas make it recognize the whole line.
        """
        array = np.ascontiguousarray(bgr)
        height, width = array.shape[:2]
        out_w = max(width + 2 * margin, min_width)
        out_h = max(height + 2 * margin, min_height)
        if array.ndim == 2:
            canvas = np.full((out_h, out_w), 255, dtype=np.uint8)
        else:
            canvas = np.full((out_h, out_w, array.shape[2]), 255, dtype=np.uint8)
        y = (out_h - height) // 2
        x = (out_w - width) // 2
        canvas[y : y + height, x : x + width] = array
        return canvas

    def _detect(self, image: np.ndarray) -> list[_BoxItem]:
        try:
            result, _ = self._ocr(self._to_bgr(image))
        except Exception:
            return []
        items: list[_BoxItem] = []
        for entry in result or []:
            try:
                box, text, score = entry[0], entry[1], float(entry[2])
            except Exception:
                continue
            text = normalize_ocr_text(str(text or "")).strip()
            if not text:
                continue
            try:
                xs = [float(p[0]) for p in box]
                ys = [float(p[1]) for p in box]
            except Exception:
                continue
            items.append(_BoxItem(text, min(xs), min(ys), max(xs), max(ys), score))
        return items

    async def recognize(self, bgra: np.ndarray, mode: str = "word") -> OcrOutcome:
        started = time.perf_counter()
        frame = self._as_bgra(bgra)
        height, width = frame.shape[:2]
        if width < 4 or height < 4:
            return OcrOutcome(None, "", 0.0, False, "empty")
        if str(mode).lower() == "line":
            return self._recognize_line(frame, started)
        return self._recognize_word(frame, started)

    def _recognize_line(self, frame: np.ndarray, started: float) -> OcrOutcome:
        raw_texts: list[str] = []
        items = self._detect(self._pad_image(self._to_bgr(frame)))
        text = _all_text_from_items(items, keep_spaces=True)
        raw_texts.append(text)
        if not text:
            normalized, _ = normalize_word_image(frame)
            items = self._detect(self._pad_image(self._to_bgr(normalized)))
            text = _all_text_from_items(items, keep_spaces=True)
            raw_texts.append(text)
        text = fix_cjk_punctuation(text)
        elapsed_ms = (time.perf_counter() - started) * 1000.0
        return OcrOutcome(
            word=text or None,
            raw_text=" | ".join(t for t in raw_texts if t),
            ocr_ms=elapsed_ms,
            used_preprocess=False,
            source="rapid",
            has_dash=contains_dash(text),
        )

    def _recognize_word(self, frame: np.ndarray, started: float) -> OcrOutcome:
        raw_texts: list[str] = []
        readings: list[tuple[str, float, str]] = []
        has_dash = False

        repacked, rep_dash = collapse_letter_gaps_with_info(frame)
        normalized, norm_dash = normalize_word_image(frame)
        has_dash = rep_dash or norm_dash
        preprocessed = repacked is not frame

        if preprocessed:
            items = self._detect(repacked)
            rep_raw = _all_text_from_items(items, keep_spaces=True)
            raw_texts.append(rep_raw)
            rep_word = _all_text_from_items(items, keep_spaces=False)
            if rep_word:
                rep_score = (
                    sum(it.score * it.height for it in items) / sum(it.height for it in items)
                    if items
                    else 0.0
                )
                readings.append((rep_word, rep_score, "preprocess"))

            items = self._detect(normalized)
            norm_raw = _all_text_from_items(items, keep_spaces=True)
            raw_texts.append(norm_raw)
            norm_word, norm_score = _pick_word_from_items(items, normalized.shape[1], normalized.shape[0])
            if norm_word:
                readings.append((norm_word, norm_score, "layout"))

        if not readings:
            items = self._detect(self._pad_image(self._to_bgr(frame)))
            raw_raw = _all_text_from_items(items, keep_spaces=True)
            raw_texts.append(raw_raw)
            raw_word, raw_score = _pick_word_from_items(items, frame.shape[1], frame.shape[0])
            if raw_word:
                readings.append((raw_word, raw_score, "raw"))

        chosen: tuple[str, float, str] | None = None
        for reading in readings:
            chosen = _merge_readings(chosen, reading)
        word = fix_cjk_punctuation(_repair_digit_letters(chosen[0])) if chosen else None
        source = chosen[2] if chosen else "rapid"
        elapsed_ms = (time.perf_counter() - started) * 1000.0
        return OcrOutcome(
            word=word,
            raw_text=" | ".join(t for t in raw_texts if t),
            ocr_ms=elapsed_ms,
            used_preprocess=source == "preprocess",
            source=source,
            has_dash=has_dash or contains_dash(word or ""),
        )


def create_ocr_engine() -> Any:
    """Create the best available OCR engine.

    The bundled universal engine (RapidOCR) is preferred so SnapType works on
    any PC and reads Chinese as well as English; Windows OCR is the fallback
    when RapidOCR is not installed (e.g. running from source without it).
    """
    try:
        return RapidOcrEngine()
    except OcrUnavailableError:
        return WindowsOcrEngine()


def recognize_bgra_once(bgra: np.ndarray, mode: str = "word") -> OcrOutcome:
    """Synchronous one-shot helper for probes and tests."""

    async def _run() -> OcrOutcome:
        engine = create_ocr_engine()
        return await engine.recognize(bgra, mode=mode)

    return asyncio.run(_run())
