"""
Render the Cluster Scanner Telegram message as ONE image (PNG) and send it
with sendPhoto, instead of several text messages.

It takes the exact same `body` string scanner.py already builds (HTML-mode
text: header roll-up, summary counts, detail sections) and lays it out as:

    ┌──────────── title bar (time) ────────────┐
    │ 10 stat tiles (count per signal)          │
    │ ALL TICKERS box                           │
    │ section cards in 2 columns (masonry)      │
    └───────────────────────────────────────────┘

Underlined (<u>…</u>) industries — those in more than one cluster type —
are drawn bold + underlined in gold.

The ticker roll-up is also sent as the photo caption, so tickers stay
copy-pasteable (text inside an image can't be copied).
"""

import io
import os
import re
import html

import requests
from PIL import Image, ImageDraw, ImageFont

# ------------------------------------------------------------------------
# LOOK
# ------------------------------------------------------------------------
WIDTH = 1600
PAD = 28
GAP = 20
COLS = 2

BG = (17, 20, 27)
CARD = (27, 31, 41)
CARD_BORDER = (44, 50, 64)
TEXT = (226, 230, 238)
MUTED = (140, 148, 165)
GOLD = (255, 200, 87)

# Section key -> (short title shown on stat tile, accent colour)
SECTIONS = {
    "ENGULFING":        ("Engulfing",        (64, 156, 255)),
    "BOTAK":            ("Botak",            (176, 132, 255)),
    "LONG BOTTOM WICK": ("Long Bottom Wick", (52, 199, 120)),
    "LONG UPPER WICK":  ("Long Upper Wick",  (255, 99, 99)),
    "VOLUME":           ("Volume",           (0, 200, 210)),
    "UNFILLED GAP UP":  ("Unfilled Gap Up",  (255, 159, 64)),
    "52W ATH":          ("52W ATH",          (255, 214, 10)),
    "UP RECORDS":       ("New Up Records",   (46, 204, 113)),
    "DROP RECORDS":     ("New Down Records", (231, 76, 60)),
    "VOLATILITY":       ("Volatility Z",     (241, 196, 15)),
}
# Summary line label -> section key
SUMMARY_KEYS = {
    "Engulfing": "ENGULFING",
    "Botak": "BOTAK",
    "Long Bottom Wick": "LONG BOTTOM WICK",
    "Long Upper Wick": "LONG UPPER WICK",
    "Volume": "VOLUME",
    "Unfilled Gap Up": "UNFILLED GAP UP",
    "52W ATH": "52W ATH",
    "New Up Records": "UP RECORDS",
    "New Down Records": "DROP RECORDS",
    "Volatility Z-Score": "VOLATILITY",
}

TELEGRAM_CAPTION_MAX = 1024

# ------------------------------------------------------------------------
# FONTS (DejaVu ships on ubuntu-latest; Arial on Windows for local tests)
# ------------------------------------------------------------------------
_FONT_DIRS = [
    "/usr/share/fonts/truetype/dejavu",
    "/usr/share/fonts/dejavu",
    "C:/Windows/Fonts",
    "/Library/Fonts",
]
_REGULAR = ["DejaVuSans.ttf", "arial.ttf", "Arial.ttf"]
_BOLD = ["DejaVuSans-Bold.ttf", "arialbd.ttf", "Arial Bold.ttf"]


def _font(size, bold=False):
    for d in _FONT_DIRS:
        for name in (_BOLD if bold else _REGULAR):
            p = os.path.join(d, name)
            if os.path.exists(p):
                return ImageFont.truetype(p, size)
    return ImageFont.load_default(size=size)  # Pillow >= 10.1


F_TITLE = _font(40, bold=True)
F_SUB = _font(22)
F_TILE_NUM = _font(40, bold=True)
F_TILE_LBL = _font(19)
F_HEAD = _font(25, bold=True)
F_LABEL = _font(22, bold=True)
F_BODY = _font(22)


# ------------------------------------------------------------------------
# PARSE the existing HTML-mode message body
# ------------------------------------------------------------------------
def _clean(s):
    return html.unescape(re.sub(r"</?[a-z]+>", "", s))


def _strip_emoji(s):
    """Drop the leading emoji token ("🐳 ENGULFING ..." -> "ENGULFING ...")."""
    parts = s.strip().split(" ", 1)
    if len(parts) == 2 and not parts[0][:1].isascii():
        return parts[1]
    return s.strip()


def _section_key(title):
    t = title.upper()
    for key in ("UP RECORDS", "DROP RECORDS", "VOLATILITY", "UNFILLED GAP UP",
                "LONG BOTTOM WICK", "LONG UPPER WICK", "52W ATH", "ENGULFING",
                "BOTAK", "VOLUME"):
        if key in t:
            return key
    return None


def parse_body(body):
    """Returns (all_tickers_title, all_tickers_text, counts, sections) where
    sections = [{key, title, rows:[(label, value, underlined)]}]."""
    blocks, cur = [], []
    for line in body.split("\n"):
        if line.strip() in ("", "————————————"):
            if cur:
                blocks.append(cur)
                cur = []
        else:
            cur.append(line)
    if cur:
        blocks.append(cur)

    all_title, all_text, counts, sections = "", "", {}, []
    for b in blocks:
        first = _strip_emoji(_clean(b[0]))
        if first.startswith("ALL TICKERS"):
            all_title = first.rstrip(":")
            all_text = _clean(" ".join(b[1:]))
            continue
        m = re.match(r"^(\d+) (.+)$", first)
        if m and not b[0].startswith("  ") and all(
            re.match(r"^\d+ ", _strip_emoji(_clean(x))) for x in b
        ):
            for x in b:
                n, lbl = _strip_emoji(_clean(x)).split(" ", 1)
                counts[SUMMARY_KEYS.get(lbl, lbl)] = int(n)
            continue
        rows = []
        for raw in b[1:]:
            underlined = "<u>" in raw
            text = _clean(raw).strip()
            m2 = re.match(r"^(.*?)(?::| =) (.*)$", text)
            label, value = (m2.group(1), m2.group(2)) if m2 else ("", text)
            rows.append((label, value, underlined))
        sections.append({"key": _section_key(first), "title": first.rstrip(":"), "rows": rows})
    return all_title, all_text, counts, sections


# ------------------------------------------------------------------------
# DRAW
# ------------------------------------------------------------------------
_measure = ImageDraw.Draw(Image.new("RGB", (1, 1)))


def _w(text, font):
    return _measure.textlength(text, font=font)


def _wrap(text, font, width):
    """Word-wrap on spaces (ticker lists break after commas)."""
    lines, cur = [], ""
    for word in text.split(" "):
        trial = f"{cur} {word}" if cur else word
        if _w(trial, font) <= width or not cur:
            cur = trial
        else:
            lines.append(cur)
            cur = word
    if cur:
        lines.append(cur)
    return lines or [""]


LINE_H = 30
CARD_PAD = 18
HEAD_H = 52


def _card_layout(sec, width):
    """Pre-compute row lines for a section card and return its height."""
    inner = width - 2 * CARD_PAD
    laid = []
    h = HEAD_H + 10
    for label, value, underlined in sec["rows"]:
        if label:
            lbl = label + ":"
            lw = _w(lbl, F_LABEL) + 10
            if lw > inner * 0.45:  # long industry name -> own line
                vlines = _wrap(value, F_BODY, inner - 20)
                laid.append((lbl, underlined, None, vlines, True))
                h += LINE_H * (1 + len(vlines))
            else:
                vlines = _wrap(value, F_BODY, inner - lw)
                laid.append((lbl, underlined, lw, vlines, False))
                h += LINE_H * len(vlines)
        else:
            vlines = _wrap(value, F_BODY, inner)
            laid.append(("", False, 0, vlines, False))
            h += LINE_H * len(vlines)
        h += 8
    return laid, h + CARD_PAD - 8


def _draw_card(d, x, y, width, sec, laid, h):
    _, color = SECTIONS.get(sec["key"], (sec["title"], MUTED))
    d.rounded_rectangle([x, y, x + width, y + h], radius=14, fill=CARD, outline=CARD_BORDER)
    d.rounded_rectangle([x, y, x + width, y + HEAD_H], radius=14, fill=color)
    d.rectangle([x, y + HEAD_H - 14, x + width, y + HEAD_H], fill=color)
    d.text((x + CARD_PAD, y + HEAD_H / 2), sec["title"], font=F_HEAD, fill=(15, 15, 20), anchor="lm")

    cy = y + HEAD_H + 10
    for lbl, underlined, lw, vlines, own_line in laid:
        lcol = GOLD if underlined else TEXT
        if lbl:
            d.text((x + CARD_PAD, cy), lbl, font=F_LABEL, fill=lcol)
            if underlined:
                uw = _w(lbl[:-1], F_LABEL)
                d.line([x + CARD_PAD, cy + 27, x + CARD_PAD + uw, cy + 27], fill=GOLD, width=2)
        if own_line:
            cy += LINE_H
            vx = x + CARD_PAD + 20
        else:
            vx = x + CARD_PAD + (lw or 0)
        vcol = {"UP RECORDS": (120, 230, 160), "DROP RECORDS": (255, 130, 130)}.get(sec["key"], TEXT)
        for vl in vlines:
            d.text((vx, cy), vl, font=F_BODY, fill=vcol)
            cy += LINE_H
        cy += 8


def render_card(body, title="Cluster Scanner", subtitle=""):
    """Render the scanner message body to PNG bytes."""
    all_title, all_text, counts, sections = parse_body(body)

    # --- measure everything first so the canvas is exactly the right height
    tiles_per_row = 5
    tile_w = (WIDTH - 2 * PAD - (tiles_per_row - 1) * 12) / tiles_per_row
    tile_h = 92
    tile_rows = -(-len(SECTIONS) // tiles_per_row)
    tiles_h = tile_rows * tile_h + (tile_rows - 1) * 12

    all_lines = _wrap(all_text, F_BODY, WIDTH - 2 * PAD - 2 * CARD_PAD) if all_text else []
    all_h = (HEAD_H + 10 + LINE_H * len(all_lines) + CARD_PAD) if all_text else 0

    col_w = (WIDTH - 2 * PAD - (COLS - 1) * GAP) / COLS
    # Masonry: place each card in whichever column is currently shortest.
    col_y = [0] * COLS
    placed = []
    for sec in sections:
        laid, h = _card_layout(sec, col_w)
        c = col_y.index(min(col_y))
        placed.append((c, col_y[c], sec, laid, h))
        col_y[c] += h + GAP

    top = PAD + 90
    grid_top = top + tiles_h + GAP + (all_h + GAP if all_h else 0)
    height = int(grid_top + max(col_y) + PAD - (GAP if sections else 0))

    img = Image.new("RGB", (WIDTH, height), BG)
    d = ImageDraw.Draw(img)

    # --- title bar
    d.text((PAD, PAD), title, font=F_TITLE, fill=TEXT)
    if subtitle:
        d.text((WIDTH - PAD, PAD + 12), subtitle, font=F_SUB, fill=MUTED, anchor="ra")
    d.line([PAD, PAD + 66, WIDTH - PAD, PAD + 66], fill=CARD_BORDER, width=2)

    # --- stat tiles
    for i, (key, (label, color)) in enumerate(SECTIONS.items()):
        r, c = divmod(i, tiles_per_row)
        tx = PAD + c * (tile_w + 12)
        ty = top + r * (tile_h + 12)
        n = counts.get(key, 0)
        active = n > 0
        d.rounded_rectangle([tx, ty, tx + tile_w, ty + tile_h], radius=12,
                            fill=CARD, outline=color if active else CARD_BORDER, width=2)
        d.rectangle([tx + 2, ty + 14, tx + 8, ty + tile_h - 14], fill=color if active else CARD_BORDER)
        d.text((tx + 22, ty + 10), str(n), font=F_TILE_NUM, fill=color if active else MUTED)
        d.text((tx + 22, ty + 60), label, font=F_TILE_LBL, fill=TEXT if active else MUTED)

    # --- all tickers
    y = top + tiles_h + GAP
    if all_text:
        x0, x1 = PAD, WIDTH - PAD
        d.rounded_rectangle([x0, y, x1, y + all_h], radius=14, fill=CARD, outline=CARD_BORDER)
        d.text((x0 + CARD_PAD, y + HEAD_H / 2), all_title, font=F_HEAD, fill=GOLD, anchor="lm")
        d.line([x0 + CARD_PAD, y + HEAD_H, x1 - CARD_PAD, y + HEAD_H], fill=CARD_BORDER, width=1)
        ly = y + HEAD_H + 10
        for ln in all_lines:
            d.text((x0 + CARD_PAD, ly), ln, font=F_BODY, fill=TEXT)
            ly += LINE_H
        y += all_h + GAP

    # --- section cards
    for c, cy, sec, laid, h in placed:
        cx = PAD + c * (col_w + GAP)
        _draw_card(d, cx, grid_top + cy, col_w, sec, laid, h)

    buf = io.BytesIO()
    img.save(buf, format="PNG", optimize=True)
    return buf.getvalue(), (WIDTH, height), all_text


# ------------------------------------------------------------------------
# SEND
# ------------------------------------------------------------------------
def send_telegram_image(token, chat_id, body, title="Cluster Scanner", subtitle=""):
    """Render `body` and send it as one photo. Very tall images get
    squashed by Telegram's photo compression, so those go as a document
    (full resolution, tap to open) instead."""
    png, (w, h), all_text = render_card(body, title=title, subtitle=subtitle)

    caption = all_text
    if len(caption) > TELEGRAM_CAPTION_MAX:
        caption = caption[: TELEGRAM_CAPTION_MAX - 1].rsplit(", ", 1)[0] + "…"

    as_document = h > w * 2.5  # Telegram photos max out at 2560px on the long side
    method, field = ("sendDocument", "document") if as_document else ("sendPhoto", "photo")
    resp = requests.post(
        f"https://api.telegram.org/bot{token}/{method}",
        data={"chat_id": chat_id, "caption": caption},
        files={field: ("cluster_scan.png", png, "image/png")},
        timeout=30,
    )
    if not resp.ok:
        raise RuntimeError(f"Telegram {method} failed: {resp.status_code} {resp.text}")
    return method
