"""Validate editable SVG and export a cropped PDF without flattening it."""

import base64
import binascii
from io import BytesIO
from math import sqrt
from pathlib import Path
import re
from tempfile import TemporaryDirectory
import xml.etree.ElementTree as ET

from PIL import Image, ImageChops
import pymupdf
import svg2pdf_py


_SVG = "{http://www.w3.org/2000/svg}"
_DRAWABLE_TAGS = {
    "circle", "ellipse", "line", "path", "polygon", "polyline", "rect", "text", "use",
}
_VECTOR_OPERATIONS = {"fill-path", "stroke-path", "fill-text", "stroke-text", "fill-shade"}
_CSS_URL = re.compile(r"url\(\s*([\s\S]*?)\s*\)", re.IGNORECASE)
_CSS_FILTER = re.compile(r"\b(?:backdrop-)?filter\s*:\s*([^;}]+)", re.IGNORECASE)
_CSS_COMMENT = re.compile(r"/\*.*?\*/", re.DOTALL)
_IMAGE_PREFIXES = {"data:image/png;base64": "PNG", "data:image/jpeg;base64": "JPEG"}
_MARGIN_PT = 6


class _SvgTreeBuilder(ET.TreeBuilder):
    def doctype(self, name: str, pubid: str | None, system: str | None) -> None:
        raise ValueError("SVG must not contain a document type declaration")

    def pi(self, target: str, text: str | None) -> None:
        raise ValueError(f"SVG contains an unsupported processing instruction: {target}")


def _validate_image(href: str) -> None:
    header, _, data = href.partition(",")
    expected_format = _IMAGE_PREFIXES.get(header.lower())
    if expected_format is None:
        raise ValueError("SVG images must be embedded as base64 PNG or JPEG")
    try:
        raw = base64.b64decode("".join(data.split()), validate=True)
        with Image.open(BytesIO(raw)) as image:
            if image.format != expected_format:
                raise ValueError("Embedded SVG image does not match its media type")
            image.verify()
    except (binascii.Error, OSError, SyntaxError, Image.DecompressionBombError) as error:
        raise ValueError("SVG contains a malformed embedded image") from error


def _validate_local_reference(target: str, ids: set[str]) -> None:
    if not target.startswith("#"):
        raise ValueError("SVG references must point to local IDs or embedded PNG/JPEG images")
    if target[1:] not in ids:
        raise ValueError(f"SVG references an undefined ID: {target}")


def _validate_css(css: str, ids: set[str]) -> None:
    css = _CSS_COMMENT.sub("", css)
    if re.search(r"@import\b", css, re.IGNORECASE):
        raise ValueError("SVG stylesheets must be embedded")
    for declaration in _CSS_FILTER.findall(css):
        if declaration.strip().lower() not in {"none", "none !important"}:
            raise ValueError("SVG filters can rasterize vector objects. Remove the filter before export.")
    for target in _CSS_URL.findall(css):
        _validate_local_reference(target.strip().strip("'").strip('"'), ids)


def validate_svg(svg: Path) -> str:
    """Return the SVG source after checking its structure and embedded assets."""
    source = svg.read_text(encoding="utf-8-sig")
    try:
        root = ET.fromstring(source, parser=ET.XMLParser(target=_SvgTreeBuilder()))
    except ET.ParseError as error:
        raise ValueError(f"Malformed SVG {svg.name}: {error}") from error

    if root.tag != f"{_SVG}svg":
        raise ValueError("Expected an <svg> root with the SVG namespace")

    elements = [element for element in root.iter() if element.tag.startswith(_SVG)]
    ids = [element.attrib["id"] for element in elements if "id" in element.attrib]
    known_ids = set(ids)
    if len(known_ids) != len(ids):
        raise ValueError("SVG contains duplicate IDs")

    if not any(element.tag.removeprefix(_SVG) in _DRAWABLE_TAGS for element in elements):
        raise ValueError("SVG does not contain editable vector geometry or text")

    for element in elements:
        tag = element.tag.removeprefix(_SVG)
        if tag in {"script", "foreignObject"}:
            raise ValueError(f"Unsupported SVG element for vector export: <{tag}>")
        if tag == "style":
            _validate_css(element.text or "", known_ids)
        href_count = 0
        for name, value in element.attrib.items():
            attribute = name.rsplit("}", maxsplit=1)[-1]
            if attribute.lower().startswith("on"):
                raise ValueError("SVG event handlers are unsupported")
            if attribute == "href":
                href_count += 1
                if tag == "image":
                    _validate_image(value)
                else:
                    _validate_local_reference(value.strip(), known_ids)
            elif attribute == "filter" and value.strip().lower() != "none":
                raise ValueError("SVG filters can rasterize vector objects. Remove the filter before export.")
            elif attribute == "spreadMethod" and value != "pad":
                raise ValueError("Repeating or reflected SVG gradients are unsupported in vector PDF export")
            elif attribute == "style" or "url(" in value.lower():
                _validate_css(value, known_ids)
        if tag == "image" and not href_count:
            raise ValueError("SVG <image> is missing its embedded image data")
    return source


def _painted_bounds(page: pymupdf.Page) -> pymupdf.Rect:
    # Measure the visible ink so clips and strokes are accounted for when trimming.
    scale = min(4, sqrt(36_000_000 / (page.rect.width * page.rect.height)))
    pixmap = page.get_pixmap(matrix=pymupdf.Matrix(scale, scale), alpha=True)
    samples = Image.frombytes("RGBA", (pixmap.width, pixmap.height), pixmap.samples)
    alpha = samples.getchannel("A")
    if alpha.getextrema() == (255, 255):
        bbox = ImageChops.invert(samples.convert("RGB")).getbbox()
    else:
        bbox = alpha.getbbox()
    if bbox is None:
        raise ValueError("SVG rendered as a blank page")
    x0, y0, x1, y1 = bbox
    return pymupdf.Rect(
        (pixmap.x + x0) / scale, (pixmap.y + y0) / scale,
        (pixmap.x + x1) / scale, (pixmap.y + y1) / scale,
    ) & page.rect


def export_pdf(svg: Path, output_pdf: Path) -> Path:
    if svg.resolve() == output_pdf.resolve():
        raise ValueError("The source SVG and destination PDF must use different paths")

    source = validate_svg(svg)
    try:
        pdf_bytes = svg2pdf_py.svg_to_pdf(source, svg2pdf_py.FontDatabase.system())
    except (ValueError, RuntimeError) as error:
        raise ValueError(f"Could not convert {svg.name} to vector PDF: {error}") from error

    with pymupdf.open(stream=pdf_bytes, filetype="pdf") as original, pymupdf.open() as output:
        if len(original) != 1:
            raise ValueError("SVG conversion must produce exactly one PDF page")
        page = original[0]
        if not any(operation in _VECTOR_OPERATIONS for operation, _ in page.get_bboxlog()):
            raise ValueError("The converted PDF contains no vector objects")
        bounds = _painted_bounds(page)
        trim = bounds + (-_MARGIN_PT, -_MARGIN_PT, _MARGIN_PT, _MARGIN_PT)
        clip = trim & page.rect
        pasted = clip - (trim.x0, trim.y0, trim.x0, trim.y0)
        cropped = output.new_page(width=trim.width, height=trim.height)
        # Copy the source content as a Form XObject to preserve paths, fonts and image streams.
        cropped.show_pdf_page(pasted, original, clip=clip, keep_proportion=False)
        output_pdf.parent.mkdir(parents=True, exist_ok=True)
        with TemporaryDirectory(prefix=".paperfig-pdf-", dir=output_pdf.parent) as directory:
            pending = Path(directory) / output_pdf.name
            output.save(pending, garbage=3)
            pending.replace(output_pdf)
    return output_pdf
