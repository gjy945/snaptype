"""OCR preprocessing for letter-spaced text (common in typing games).

Typing games often render a word as ``a c c o m m o d a t e`` with wide gaps
between letters, and highlight the current letter with a coloured box and an
underline.  Windows OCR reads that reliably for long words, but short words
such as ``queue`` or ``rhythm`` can come back empty or split, and the
highlight often makes the current letter (usually the first one) unreadable.

This module finds the tallest text line, strips the highlight underline,
repacks the glyph columns with normal letter spacing, and renders the result
as clean black-on-white text.  It also reports whether the line contains a
dash/hyphen glyph, and can measure how many leading letters have turned green
(typing progress).
"""

from __future__ import annotations

import numpy as np


def _runs(mask: np.ndarray) -> list[tuple[int, int]]:
    """Return [start, end) runs of True values in a 1-D boolean array."""
    if mask.size == 0:
        return []
    padded = np.zeros(mask.size + 2, dtype=np.int8)
    padded[1:-1] = mask.astype(np.int8)
    diff = np.diff(padded)
    starts = np.flatnonzero(diff == 1)
    ends = np.flatnonzero(diff == -1)
    return list(zip(starts.tolist(), ends.tolist()))


def _otsu_threshold(gray: np.ndarray) -> int:
    """Otsu threshold on a float grayscale image with values in [0, 255]."""
    clipped = np.clip(gray, 0, 255).astype(np.uint8)
    hist = np.bincount(clipped.ravel(), minlength=256).astype(np.float64)
    total = hist.sum()
    if total <= 0:
        return 127
    bins = np.arange(256, dtype=np.float64)
    weight_bg = np.cumsum(hist)
    weight_fg = total - weight_bg
    sum_all = float((hist * bins).sum())
    sum_bg = np.cumsum(hist * bins)
    valid = (weight_bg > 0) & (weight_fg > 0)
    if not valid.any():
        return 127
    mean_bg = np.divide(sum_bg, weight_bg, out=np.zeros_like(sum_bg), where=weight_bg > 0)
    mean_fg = np.divide(
        sum_all - sum_bg, weight_fg, out=np.zeros_like(sum_bg), where=weight_fg > 0
    )
    variance = np.where(valid, weight_bg * weight_fg * (mean_bg - mean_fg) ** 2, -1.0)
    return int(np.argmax(variance))


def _to_gray_and_rgb(img: np.ndarray):
    """Return (gray float32, rgb float32 or None, channel count) or None."""
    if img is None or getattr(img, "size", 0) == 0:
        return None
    if img.dtype != np.uint8:
        img = np.clip(img, 0, 255).astype(np.uint8)
    if img.ndim == 3:
        if img.shape[2] < 3:
            return None
        # Channel order is BGR(A): channel 0 = blue, 1 = green, 2 = red.
        rgb = img[..., :3].astype(np.float32)
        gray = rgb[..., 0] * 0.114 + rgb[..., 1] * 0.587 + rgb[..., 2] * 0.299
        return gray, rgb, img.shape[2]
    if img.ndim == 2:
        return img.astype(np.float32), None, 1
    return None


def _run_is_dash(band_ink: np.ndarray, a: int, b: int, band_height: int) -> bool:
    """True when a glyph column run is a short mid-height horizontal bar."""
    if band_height <= 0:
        return False
    rows = np.flatnonzero(band_ink[:, a:b].any(axis=1))
    if rows.size == 0:
        return False
    top, bottom = int(rows[0]), int(rows[-1])
    run_h = bottom - top + 1
    run_w = b - a
    if run_h > max(2.0, band_height * 0.28):
        return False
    if run_w < max(4.0, band_height * 0.16):
        return False
    if run_w < 1.4 * run_h:
        return False
    center = (top + bottom) / 2.0
    return 0.20 * band_height <= center <= 0.82 * band_height


def _detect_dash_glyph(band_ink: np.ndarray, col_runs: list[tuple[int, int]], band_height: int) -> bool:
    """Detect a short horizontal bar sitting around mid-height (a hyphen/dash)."""
    return any(_run_is_dash(band_ink, a, b, band_height) for a, b in col_runs)


def _strip_underline(band_ink: np.ndarray, band_rgb: np.ndarray | None) -> None:
    """Clear the wide horizontal bar drawn under the highlighted current letter.

    Typing games mark the current letter with a coloured box and an inset
    underline that spans the whole letter cell and sits at the very bottom of
    the band (possibly touching a descender such as the tail of ``y``).  Left
    in place, it makes OCR read the highlighted letter as ``0``/``o`` or drop
    it.  The bar is drawn in the highlight accent colour, which differs from
    the colour of the glyph above it, while a wide bottom stroke of a normal
    letter (the bottom of an ``e`` or ``b``) has exactly the glyph's colour.
    """
    if band_rgb is None:
        return
    bh = band_ink.shape[0]
    if bh < 8:
        return
    start_row = int(bh * 0.70)
    min_w = max(16, int(0.50 * bh))
    look = max(6, int(0.35 * bh))
    bars: list[tuple[int, int, int]] = []
    for r in range(bh - 1, start_row - 1, -1):
        for a, b in _runs(band_ink[r]):
            if (b - a) < min_w:
                continue
            bar_color = np.median(band_rgb[r, a:b], axis=0)
            above_start = max(0, r - look)
            above_end = r - 4  # rows just above the bar belong to the glyph
            if above_end <= above_start:
                continue
            above_ink = band_ink[above_start:above_end, a:b]
            if int(above_ink.sum()) < 8:
                continue
            glyph_pixels = band_rgb[above_start:above_end, a:b][above_ink]
            glyph_color = np.median(glyph_pixels, axis=0)
            if float(np.abs(bar_color - glyph_color).max()) >= 35.0:
                bars.append((r, a, b))
    if not bars:
        return
    top = min(r for r, _, _ in bars)
    left = min(a for _, a, _ in bars)
    right = max(b for _, _, b in bars)
    bottom = max(r for r, _, _ in bars)
    while bottom + 1 < bh and band_ink[bottom + 1, left:right].any():
        bottom += 1
    band_ink[top : bottom + 1, left:right] = False
    # Rounded bottom corners of the highlight underline reach a few rows up
    # and slightly past the widest bar row on both sides.
    corner_top = max(0, top - 8)
    band_ink[corner_top:top, max(0, left - 4) : left + 8] = False
    band_ink[corner_top:top, max(0, right - 8) : min(band_ink.shape[1], right + 4)] = False


def _analyze(img: np.ndarray):
    """Locate the tallest text band and clean highlight artifacts from it.

    Returns a dict with the ink mask, cleaned band, glyph column runs, the
    dash flag and colour data, or ``None`` when no usable band exists.
    """
    prepared = _to_gray_and_rgb(img)
    if prepared is None:
        return None
    gray, rgb, channels = prepared
    h, w = gray.shape
    if h < 6 or w < 6:
        return None

    threshold = _otsu_threshold(gray)
    dark = gray <= threshold
    dark_ratio = float(dark.mean())
    if dark_ratio < 0.002 or dark_ratio > 0.998:
        return None
    # Text is normally the minority colour, regardless of light/dark theme.
    ink = dark if dark_ratio <= 0.5 else ~dark
    if int(ink.sum()) < 12:
        return None

    # Group row runs into text lines.  The dot of an "i" and the underline of
    # the highlighted letter sit close to the glyph body and are merged; a
    # neighbouring line (e.g. the clipped description text) stays separate.
    row_runs = _runs(ink.any(axis=1))
    if not row_runs:
        return None
    bands: list[list[int]] = [[row_runs[0][0], row_runs[0][1]]]
    for start, end in row_runs[1:]:
        prev = bands[-1]
        gap = start - prev[1]
        reference = max(prev[1] - prev[0], end - start)
        if gap <= max(4, int(0.20 * reference)):
            prev[1] = end
        else:
            bands.append([start, end])

    scored = []
    for y0, y1 in bands:
        band_mask = ink[y0:y1]
        count = int(band_mask.sum())
        if count < 4:
            continue
        cols = np.flatnonzero(band_mask.any(axis=0))
        if cols.size == 0:
            continue
        band_width = int(cols[-1] - cols[0] + 1)
        band_height = y1 - y0
        fill = count / float(max(1, band_height * band_width))
        scored.append((y0, y1, count, fill))
    if not scored:
        return None

    tallest = max(b[1] - b[0] for b in scored)
    min_height = max(4, int(tallest * 0.35))
    # Solid blocks (buttons, banners) have a high fill ratio; ignore them when
    # at least one text-like band exists.
    text_like = [b for b in scored if b[3] <= 0.62 and (b[1] - b[0]) >= min_height]
    pool = text_like if text_like else scored
    y0, y1, _, _ = max(pool, key=lambda b: ((b[1] - b[0]), b[2]))

    band_ink = ink[y0:y1].copy()
    band_height = y1 - y0
    _strip_underline(band_ink, rgb[y0:y1] if rgb is not None else None)
    col_ink = band_ink.sum(axis=0)
    col_runs = [
        (a, b) for a, b in _runs(col_ink > 0) if int(col_ink[a:b].sum()) >= 2
    ]
    if not col_runs:
        return None
    has_dash = _detect_dash_glyph(band_ink, col_runs, band_height)
    return {
        "gray": gray,
        "rgb": rgb,
        "channels": channels,
        "ink": ink,
        "y0": y0,
        "y1": y1,
        "band_ink": band_ink,
        "band_height": band_height,
        "col_runs": col_runs,
        "has_dash": has_dash,
    }


def _black_on_white(ink_mask: np.ndarray, channels: int) -> np.ndarray:
    """Render an ink mask as black text on white, keeping the channel layout."""
    gray = np.where(ink_mask, 0, 255).astype(np.uint8)
    if channels == 1:
        return gray
    out = np.empty(ink_mask.shape + (channels,), dtype=np.uint8)
    for c in range(min(3, channels)):
        out[..., c] = gray
    for c in range(3, channels):
        out[..., c] = 255
    return out


def collapse_letter_gaps_with_info(img: np.ndarray) -> tuple[np.ndarray, bool]:
    """Repack the tallest text line and report whether it contains a dash glyph.

    Accepts a grayscale (H, W), BGR (H, W, 3) or BGRA (H, W, 4) uint8 array.
    The result is clean black-on-white text (highlight colours and underline
    removed), so OCR is not distracted by the game's current-letter styling.
    If no useful text band can be found the original image is returned
    unchanged, so callers can safely fall back to OCR on the raw capture.
    """
    info = _analyze(img)
    if info is None:
        return img, False
    band_ink = info["band_ink"]
    band_height = info["band_height"]
    col_runs = info["col_runs"]
    cap_gap = max(2, int(round(band_height * 0.09)))
    pad = max(6, int(round(band_height * 0.25)))
    glyph_width = sum(b - a for a, b in col_runs)
    out_w = glyph_width + cap_gap * (len(col_runs) - 1) + pad * 2
    out_h = band_height + pad * 2
    if out_w < 4 or out_h < 4:
        return img, False

    packed = np.zeros((out_h, out_w), dtype=bool)
    x = pad
    for a, b in col_runs:
        packed[pad : pad + band_height, x : x + (b - a)] = band_ink[:, a:b]
        x += (b - a) + cap_gap
    return _black_on_white(packed, info["channels"]), info["has_dash"]


def normalize_word_image(img: np.ndarray) -> tuple[np.ndarray, bool]:
    """Return the word band as black-on-white text with the original layout.

    Highlight colours (the current letter's box/underline, green "hit" and red
    "wrong" letters) are reduced to plain black text, and everything outside
    the word band (e.g. a clipped description line below) is cleared, which
    makes this OCR pass a reliable companion to the repacked one.
    """
    info = _analyze(img)
    if info is None:
        return img, False
    cleaned = np.zeros(info["ink"].shape, dtype=bool)
    cleaned[info["y0"] : info["y1"]] = info["band_ink"]
    return _black_on_white(cleaned, info["channels"]), info["has_dash"]


def count_progress(img: np.ndarray) -> int:
    """Count how many leading letters are green ("hit") in the frame.

    Typing games colour correctly typed letters green and keep the current
    letter highlighted in purple (or red after a wrong key).  The number of
    leading green letters tells how far typing got, which lets the automator
    send only the remaining letters when repairing a stalled word.
    """
    info = _analyze(img)
    if info is None or info["rgb"] is None:
        return 0
    rgb = info["rgb"]
    band_rgb = rgb[info["y0"] : info["y1"]]
    # Channel order is BGR: 0 = blue, 1 = green, 2 = red.
    blue, green_ch, red = band_rgb[..., 0], band_rgb[..., 1], band_rgb[..., 2]
    is_green = (green_ch - red > 40) & (green_ch - blue > 10)
    band_ink = info["band_ink"]
    band_height = info["band_height"]
    progress = 0
    for a, b in info["col_runs"]:
        if _run_is_dash(band_ink, a, b, band_height):
            continue
        piece_ink = band_ink[:, a:b]
        total = int(piece_ink.sum())
        if total <= 0:
            continue
        green_ink = int((is_green[:, a:b] & piece_ink).sum())
        if green_ink * 2 >= total:
            progress += 1
        else:
            break
    return progress


def collapse_letter_gaps(img: np.ndarray) -> np.ndarray:
    """Repack the tallest text line with normal letter spacing (image only)."""
    return collapse_letter_gaps_with_info(img)[0]
