"""Compare an SVG against the source image in the original canvas coordinates."""

from dataclasses import dataclass
from pathlib import Path

from PIL import Image, ImageChops, ImageFilter, ImageStat
import pymupdf
import svg2pdf_py

from .stage3_export import validate_svg


_PREVIEW_EDGE = 640
_MAX_ASPECT_ERROR = 0.01
_MAX_COLOR_ERROR = 0.05
_MAX_TILE_ERROR = 0.16
_MIN_EDGE_AGREEMENT = 0.72


@dataclass(frozen=True)
class Fidelity:
    aspect_error: float
    color_error: float | None = None
    tile_error: float | None = None
    edge_agreement: float | None = None

    @property
    def accepted(self) -> bool:
        return (
            self.aspect_error <= _MAX_ASPECT_ERROR
            and self.color_error is not None
            and self.color_error <= _MAX_COLOR_ERROR
            and self.tile_error is not None
            and self.tile_error <= _MAX_TILE_ERROR
            and self.edge_agreement is not None
            and self.edge_agreement >= _MIN_EDGE_AGREEMENT
        )

    def __str__(self) -> str:
        metrics = (
            ("aspect error", self.aspect_error),
            ("mean color error", self.color_error),
            ("worst tile error", self.tile_error),
            ("edge agreement", self.edge_agreement),
        )
        return ", ".join(f"{name} {score:.1%}" for name, score in metrics if score is not None)


def _color_error(image: Image.Image) -> float:
    return sum(ImageStat.Stat(image).mean) / (3 * 255)


def _worst_tile_error(difference: Image.Image) -> float:
    width, height = difference.size
    tile_width, tile_height = max(1, width // 8), max(1, height // 4)
    return max(
        _color_error(difference.crop((x, y, min(x + tile_width, width), min(y + tile_height, height))))
        for y in range(0, height, tile_height)
        for x in range(0, width, tile_width)
    )


def _edge_mask(image: Image.Image) -> Image.Image:
    width, height = image.size
    mask = Image.new("L", image.size)
    if width > 2 and height > 2:
        edges = image.convert("L").filter(ImageFilter.FIND_EDGES).point(lambda value: 255 if value >= 16 else 0)
        mask.paste(edges.crop((1, 1, width - 1, height - 1)), (1, 1))
    return mask


def _edge_agreement(reference: Image.Image, rendered: Image.Image) -> float:
    first, second = _edge_mask(reference), _edge_mask(rendered)
    total = first.histogram()[255] + second.histogram()[255]
    if total == 0:
        return 1.0

    # Allow three thumbnail pixels for font metrics, outlines and antialiasing.
    tolerance = ImageFilter.MaxFilter(7)
    matched_first = ImageChops.multiply(first, second.filter(tolerance)).histogram()[255]
    matched_second = ImageChops.multiply(second, first.filter(tolerance)).histogram()[255]
    return (matched_first + matched_second) / total


def assess_fidelity(image: Path, svg: Path) -> Fidelity:
    """Render without cropping or aligning the two canvases so drift stays visible."""
    markup = validate_svg(svg)
    try:
        pdf_bytes = svg2pdf_py.svg_to_pdf(markup, svg2pdf_py.FontDatabase.system())
    except (ValueError, RuntimeError) as error:
        raise ValueError(f"Could not render SVG for fidelity assessment: {error}") from error

    with Image.open(image) as source, pymupdf.open(stream=pdf_bytes, filetype="pdf") as document:
        if len(document) != 1:
            raise ValueError("SVG fidelity assessment requires a single rendered page")
        page = document[0]
        width, height = page.rect.width, page.rect.height
        if width <= 0 or height <= 0:
            raise ValueError("SVG fidelity assessment requires a nonempty canvas")
        aspect_error = abs(width * source.height - height * source.width) / (height * source.width)
        if aspect_error > _MAX_ASPECT_ERROR:
            return Fidelity(aspect_error)

        scale = _PREVIEW_EDGE / max(width, height)
        pixmap = page.get_pixmap(matrix=pymupdf.Matrix(scale, scale), colorspace=pymupdf.csRGB, alpha=False)
        rendered = Image.frombytes("RGB", (pixmap.width, pixmap.height), pixmap.samples)
        if rendered.getextrema() == ((255, 255),) * 3:
            raise ValueError("SVG fidelity assessment cannot compare a blank rendering")
        reference = source.convert("RGBA").resize(rendered.size, Image.Resampling.LANCZOS)
        background = Image.new("RGB", rendered.size, "white")
        background.paste(reference, mask=reference.getchannel("A"))

    blur = ImageFilter.GaussianBlur(1.0)
    reference, rendered = background.filter(blur), rendered.filter(blur)
    difference = ImageChops.difference(reference, rendered)
    return Fidelity(aspect_error, _color_error(difference), _worst_tile_error(difference), _edge_agreement(reference, rendered))
