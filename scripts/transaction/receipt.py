"""
Virtual Mart - Receipt Generator

Draws a simple black-on-white receipt (easy to read and to print) and saves it
as JPG and PDF in <project>/Receipt/.

Usage:
    from transaction.receipt import generate_receipt
    jpg_path, pdf_path = generate_receipt(items, total)

    items = {"Coca Cola": {"qty": 2, "price": 0.50}, ...}
"""

import re
from datetime import datetime
from pathlib import Path

from PIL import Image, ImageDraw, ImageFont

# ── Settings ──────────────────────────────────────────────────────────────────
STORE_NAME     = "VIRTUAL MART"
STORE_SUBTITLE = "Smart Checkout System"
FOOTER_TEXT    = "Thank you for shopping with us!"
CURRENCY       = "$"

WIDTH  = 480        # receipt width in pixels
MARGIN = 32         # space on the left and right
ROW    = 32         # height of one item row
GREY   = "#666666"

RECEIPT_DIR = Path(__file__).resolve().parent.parent.parent / "Receipt"
FILE_NAME   = re.compile(r"Receipt_CUST_(\d+)\.jpg")

FONT_FILES = {
    False: ["/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf",
            "/usr/share/fonts/truetype/liberation/LiberationSans-Regular.ttf"],
    True:  ["/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf",
            "/usr/share/fonts/truetype/liberation/LiberationSans-Bold.ttf"],
}


def _font(size: int, bold: bool = False):
    for path in FONT_FILES[bold]:
        try:
            return ImageFont.truetype(path, size)
        except OSError:
            pass
    return ImageFont.load_default(size)      # built-in font (Pillow >= 10.1)


def _next_number() -> int:
    """Highest existing receipt number + 1, so an old receipt is never overwritten."""
    numbers = [int(m.group(1)) for p in RECEIPT_DIR.glob("Receipt_CUST_*.jpg")
               if (m := FILE_NAME.fullmatch(p.name))]
    return max(numbers, default=0) + 1


def _money(value: float) -> str:
    return f"{CURRENCY}{value:.2f}"


def generate_receipt(items: dict, total: float) -> tuple:
    RECEIPT_DIR.mkdir(parents=True, exist_ok=True)
    num = _next_number()
    now = datetime.now()

    title, bold, normal, small = _font(30, True), _font(17, True), _font(17), _font(14)
    left, right, middle = MARGIN, WIDTH - MARGIN, WIDTH // 2
    col_qty, col_price = left + 230, left + 320      # Qty centre, Price right edge

    # Tall enough for everything; cropped to the real height at the end
    img = Image.new("RGB", (WIDTH, 420 + ROW * len(items)), "white")
    draw = ImageDraw.Draw(img)

    def dashed_line(y):
        for x in range(left, right, 10):
            draw.line([(x, y), (min(x + 5, right), y)], fill=GREY, width=1)

    # Header
    y = MARGIN
    draw.text((middle, y), STORE_NAME, font=title, fill="black", anchor="ma")
    y += 42
    draw.text((middle, y), STORE_SUBTITLE, font=small, fill=GREY, anchor="ma")
    y += 34
    draw.text((left, y), f"Receipt #{num:03d}", font=normal, fill="black")
    draw.text((right, y), now.strftime("%d %b %Y  %H:%M"), font=normal, fill="black", anchor="ra")
    y += 34
    dashed_line(y)
    y += 14

    # Items
    draw.text((left, y), "Item", font=small, fill=GREY)
    draw.text((col_qty, y), "Qty", font=small, fill=GREY, anchor="ma")
    draw.text((col_price, y), "Price", font=small, fill=GREY, anchor="ra")
    draw.text((right, y), "Amount", font=small, fill=GREY, anchor="ra")
    y += 28
    for name, info in items.items():
        qty, price = info["qty"], info["price"]
        draw.text((left, y), name, font=normal, fill="black")
        draw.text((col_qty, y), str(qty), font=normal, fill="black", anchor="ma")
        draw.text((col_price, y), _money(price), font=normal, fill="black", anchor="ra")
        draw.text((right, y), _money(qty * price), font=normal, fill="black", anchor="ra")
        y += ROW
    dashed_line(y + 4)
    y += 20

    # Total + paid stamp
    draw.text((left, y + 6), "TOTAL", font=bold, fill="black")
    draw.text((right, y), _money(total), font=title, fill="black", anchor="ra")
    y += 54
    draw.rounded_rectangle([middle - 60, y, middle + 60, y + 36], radius=8,
                           outline="black", width=2)
    draw.text((middle, y + 18), "PAID", font=bold, fill="black", anchor="mm")
    y += 56

    # Footer
    draw.text((middle, y), FOOTER_TEXT, font=small, fill=GREY, anchor="ma")
    img = img.crop((0, 0, WIDTH, y + 20 + MARGIN))

    # Save
    jpg_path = RECEIPT_DIR / f"Receipt_CUST_{num:03d}.jpg"
    pdf_path = RECEIPT_DIR / f"Receipt_CUST_{num:03d}.pdf"
    img.save(jpg_path, "JPEG", quality=95)
    img.save(pdf_path, "PDF", resolution=150.0)
    print(f"[Receipt] Saved -> {jpg_path.name} and {pdf_path.name}")
    return str(jpg_path), str(pdf_path)


if __name__ == "__main__":
    jpg, pdf = generate_receipt({
        "Coca Cola":    {"qty": 2, "price": 0.50},
        "V Water":      {"qty": 1, "price": 0.25},
        "CH Peach Tea": {"qty": 1, "price": 0.75},
    }, 2.00)
    print(f"JPG: {jpg}\nPDF: {pdf}")
