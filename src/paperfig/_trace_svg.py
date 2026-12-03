"""Trace a source image into bounded, source-aligned SVG geometry."""

from __future__ import annotations

import base64
from io import BytesIO
from math import sqrt
from pathlib import Path
import re
from tempfile import TemporaryDirectory
from xml.etree import ElementTree as ET

from PIL import Image, ImageDraw


Box = tuple[int, int, int, int]
_PALETTE_SIZES = (160, 96, 48, 24)
_MAX_TRACE_PIXELS = 4_500_000
_MAX_RECTANGLES = 350_000
_RECTANGLES_PER_PATH = 512
_RUN = re.compile(rb"(.)\1*", re.DOTALL)


def _color_mode(image: Image.Image) -> str:
    palette = image.palette
    has_alpha = "A" in image.getbands() or "transparency" in image.info or (
        palette is not None and palette.mode == "RGBA"
    )
    return "RGBA" if has_alpha else "RGB"


def _bounded_boxes(image: Image.Image, asset_boxes: tuple[Box, ...]) -> tuple[Box, ...]:
    boxes = []
    image_width, image_height = image.size
    raster_area = 0
    for x0, y0, x1, y1 in asset_boxes:
        box = (max(0, x0), max(0, y0), min(image_width, x1), min(image_height, y1))
        width, height = box[2] - box[0], box[3] - box[1]
        if width > 0 and height > 0:
            boxes.append(box)
            raster_area += width * height
    if 2 * raster_area >= image_width * image_height:
        raise ValueError("Embedded source crops must cover less than half the SVG canvas")
    return tuple(boxes)


def append_source_images(root: ET.Element, image: Image.Image, asset_boxes: tuple[Box, ...]) -> None:
    """Embed independent original PNG crops at their image-pixel coordinates."""
    tag = root.tag.removesuffix("svg") + "image"
    mode = _color_mode(image)
    for x0, y0, x1, y1 in _bounded_boxes(image, asset_boxes):
        with BytesIO() as buffer:
            image.crop((x0, y0, x1, y1)).convert(mode).save(buffer, format="PNG")
            href = "data:image/png;base64," + base64.b64encode(buffer.getvalue()).decode("ascii")
        ET.SubElement(
            root, tag, x=str(x0), y=str(y0), width=str(x1 - x0), height=str(y1 - y0), href=href,
        )


def _merge_runs(indexed: Image.Image, palette: list[int]) -> list[list[Box]] | None:
    width, height = indexed.size
    pixels = indexed.tobytes()
    visible_colors = {index for index, alpha in enumerate(palette[3::4]) if alpha}
    by_color: list[list[Box]] = [[] for _ in palette[3::4]]
    active: dict[tuple[int, int, int], int] = {}
    rectangle_count = 0
    for y in range(height):
        row = pixels[y * width : (y + 1) * width]
        next_active = {}
        for run in _RUN.finditer(row):
            start, end = run.span()
            color = row[start]
            if color in visible_colors:
                key = color, start, end
                next_active[key] = active.pop(key, y)
        rectangle_count += len(active)
        if rectangle_count + len(next_active) > _MAX_RECTANGLES:
            return None
        for (color, x0, x1), y0 in active.items():
            by_color[color].append((x0, y0, x1, y))
        active = next_active
    for (color, x0, x1), y0 in active.items():
        by_color[color].append((x0, y0, x1, height))
    return by_color


def _trace_pixels(image: Image.Image) -> tuple[tuple[int, int], list[int], list[list[Box]]]:
    width, height = image.size
    initial_scale = min(1, sqrt(_MAX_TRACE_PIXELS / (width * height)))
    if initial_scale < 1:
        image = image.resize(
            (max(1, round(width * initial_scale)), max(1, round(height * initial_scale))),
            Image.Resampling.LANCZOS,
        )
    while True:
        for colors in _PALETTE_SIZES:
            indexed = image.quantize(colors=colors, dither=Image.Dither.NONE)
            palette = indexed.getpalette("RGBA")
            if palette is None:
                raise RuntimeError("Image quantization produced no palette")
            rectangles = _merge_runs(indexed, palette)
            if rectangles is not None:
                return image.size, palette, rectangles
        width, height = image.size
        image = image.resize(
            (max(1, int(width * 0.8)), max(1, int(height * 0.8))), Image.Resampling.LANCZOS,
        )


def _add_paths(root: ET.Element, palette: list[int], rectangles: list[list[Box]]) -> None:
    for index, boxes in enumerate(rectangles):
        red, green, blue, alpha = palette[4 * index : 4 * index + 4]
        attributes = {"fill": f"#{red:02x}{green:02x}{blue:02x}"}
        if alpha < 255:
            attributes["fill-opacity"] = f"{alpha / 255:.4f}"
        for offset in range(0, len(boxes), _RECTANGLES_PER_PATH):
            path = "".join(
                f"M{x0} {y0}h{x1 - x0}v{y1 - y0}h{x0 - x1}z"
                for x0, y0, x1, y1 in boxes[offset : offset + _RECTANGLES_PER_PATH]
            )
            ET.SubElement(root, "path", d=path, **attributes)


def trace_svg(image: Path, output_svg: Path, asset_boxes: tuple[Box, ...] = ()) -> Path:
    """Reconstruct the source layout as vector paths with optional original asset crops."""
    if image.resolve() == output_svg.resolve():
        raise ValueError("The source image and destination SVG must use different paths")
    with Image.open(image) as source:
        source.load()
        width, height = source.size
        boxes = _bounded_boxes(source, asset_boxes)
        pixels = source.convert(_color_mode(source))
        if pixels.mode == "RGBA" and pixels.getchannel("A").getextrema() == (255, 255):
            pixels = pixels.convert("RGB")
        if boxes:
            draw = ImageDraw.Draw(pixels)
            cover = (255, 255, 255, 0) if pixels.mode == "RGBA" else "white"
            for x0, y0, x1, y1 in boxes:
                draw.rectangle((x0, y0, x1 - 1, y1 - 1), fill=cover)
        (traced_width, traced_height), palette, rectangles = _trace_pixels(pixels)
        root = ET.Element(
            "svg",
            xmlns="http://www.w3.org/2000/svg",
            width=str(width),
            height=str(height),
            viewBox=f"0 0 {width} {height}",
            attrib={"shape-rendering": "crispEdges"},
        )
        paths = ET.SubElement(root, "g", id="traced-geometry")
        if (traced_width, traced_height) != source.size:
            paths.set("transform", f"scale({width / traced_width:.10g} {height / traced_height:.10g})")
        _add_paths(paths, palette, rectangles)
        append_source_images(root, source, boxes)

    output_svg.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(prefix=".paperfig-trace-", dir=output_svg.parent) as directory:
        pending = Path(directory) / output_svg.name
        ET.ElementTree(root).write(pending, encoding="utf-8")
        pending.replace(output_svg)
    return output_svg
