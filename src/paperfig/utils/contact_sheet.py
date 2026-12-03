"""Build a numbered overview of candidate renders."""

from math import ceil, sqrt
from pathlib import Path
from typing import Sequence

from PIL import Image, ImageDraw, ImageFont


def write_contact_sheet(candidates: Sequence[Path], output: Path) -> Path:
    if not candidates:
        raise ValueError("A contact sheet needs at least one candidate")
    columns = min(3, ceil(sqrt(len(candidates))))
    rows = ceil(len(candidates) / columns)
    width, height, label_height, margin = 500, 320, 40, 16
    cell_width, cell_height = width + margin, height + label_height + margin
    sheet = Image.new("RGB", (columns * cell_width + margin, rows * cell_height + margin), "#e7ebf1")
    draw = ImageDraw.Draw(sheet)
    font = ImageFont.load_default(size=20)

    for index, candidate in enumerate(candidates):
        x = margin + (index % columns) * cell_width
        y = margin + (index // columns) * cell_height
        draw.rectangle((x, y, x + width - 1, y + height + label_height - 1), fill="white")
        draw.text((x + 12, y + height + 8), f"{index + 1:02d}", fill="#172337", font=font)
        with Image.open(candidate) as source:
            preview = source.convert("RGBA")
            preview.thumbnail((width - 24, height - 24), Image.Resampling.LANCZOS)
        position = (x + (width - preview.width) // 2, y + (height - preview.height) // 2)
        sheet.paste(preview, position, preview)

    sheet.save(output, format="PNG")
    return output
