from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
from collections.abc import Callable
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import TYPE_CHECKING
from urllib.parse import quote, quote_plus
from xml.etree import ElementTree as ET

if TYPE_CHECKING:
    from .config import Routing


SAM_BACKEND = "roboflow"
SVG_NS = "http://www.w3.org/2000/svg"
_ASSET_PROMPTS = ("photograph", "heatmap")
UPSTREAM_PROVIDER_NAMES = {
    "qwen": "custom",
    "gemini": "gemini",
    "openai": "openai_response",
}


def _source_asset_boxes(boxlib: Path, size: tuple[int, int]) -> tuple[tuple[int, int, int, int], ...]:
    metadata = json.loads(boxlib.read_text(encoding="utf-8"))
    width, height = size
    if metadata["image_size"] != {"width": width, "height": height}:
        raise ValueError("Roboflow boxes do not use the source image dimensions")
    canvas_area = width * height
    selected: list[tuple[int, int, int, int]] = []
    selected_area = 0
    for detection in sorted(metadata["boxes"], key=lambda box: box["score"], reverse=True):
        if detection["prompt"] not in _ASSET_PROMPTS or detection["score"] < 0.5:
            continue
        x0, y0 = max(0, detection["x1"]), max(0, detection["y1"])
        x1, y1 = min(width, detection["x2"]), min(height, detection["y2"])
        area = (x1 - x0) * (y1 - y0)
        if (
            not 0 < x1 - x0 <= width * 0.85 or not 0 < y1 - y0 <= height * 0.85
            or area > canvas_area * 0.2 or selected_area + area > canvas_area * 0.3
            or any(x0 < right and x1 > left and y0 < bottom and y1 > top
                   for left, top, right, bottom in selected)
        ):
            continue
        selected.append((x0, y0, x1, y1))
        selected_area += area
    return tuple(selected)


def _select_reconstruction(work_dir: Path) -> Path:
    from PIL import Image

    from ._svg_fidelity import assess_fidelity
    from ._trace_svg import append_source_images, trace_svg
    from .stage3_export import validate_svg

    source = work_dir / "figure.png"
    candidate = work_dir / "final.svg"
    if not candidate.is_file():
        raise RuntimeError("AutoFigure-Edit did not write final.svg")
    with Image.open(source) as image:
        width, height = image.size
        assets = _source_asset_boxes(work_dir / "boxlib.json", image.size)
        try:
            root = ET.fromstring(validate_svg(candidate))
            if any(element.tag == f"{{{SVG_NS}}}image" for element in root.iter()):
                raise ValueError("the model SVG contains raster images")
            if assets:
                view_box = root.get("viewBox", "").replace(",", " ").split()
                if tuple(map(float, view_box)) != (0, 0, width, height):
                    raise ValueError("the model SVG does not use the source pixel coordinates")
                append_source_images(root, image, assets)
                candidate.write_bytes(ET.tostring(root, encoding="utf-8"))
            fidelity = assess_fidelity(source, candidate)
        except ValueError as exc:
            rejection = str(exc)
        else:
            if fidelity.accepted:
                return candidate
            rejection = str(fidelity)

    traced = trace_svg(source, work_dir / "traced.svg", assets)
    fidelity = assess_fidelity(source, traced)
    if not fidelity.accepted:
        raise RuntimeError(
            f"Stage 2 could not preserve the source layout. Model draft: {rejection}. Source trace: {fidelity}."
        )
    print(
        f"Stage 2 rejected the model SVG ({rejection}). "
        "Using a source-coordinate vector trace. Labels in the trace are paths.",
        file=sys.stderr,
    )
    return traced


def vectorize(
    image: Path,
    routing: Routing,
    vendor: Path,
    output_svg: Path,
    *,
    caption: str | None = None,
    on_reconstruction: Callable[[bool], None] | None = None,
) -> Path:
    from .setup import venv_python

    image = image.resolve()
    if not image.is_file():
        raise FileNotFoundError(f"Stage 2 source image does not exist: {image}")
    routing.require_keys(("svg",), roboflow=True)
    vendor = vendor.resolve()
    interpreter = venv_python(vendor)
    if not interpreter.is_file() or not (vendor / "autofigure2.py").is_file():
        raise RuntimeError("AutoFigure-Edit is not installed. Run `paperfig setup` first.")

    output_svg = output_svg.resolve()
    if image == output_svg:
        raise ValueError("The source PNG and destination SVG must use different paths")
    output_svg.parent.mkdir(parents=True, exist_ok=True)
    route = routing.svg
    secrets = (route.api_key, routing.roboflow_api_key)
    env = {
        **{
            key: value for key, value in os.environ.items()
            if not key.upper().endswith("_API_KEY") and key.upper() not in {"PYTHONPATH", "PYTHONHOME"}
        },
        "PAPERFIG_SVG_API_KEY": route.api_key,
        "ROBOFLOW_API_KEY": routing.roboflow_api_key,
        "PYTHONIOENCODING": "utf-8",
    }
    with TemporaryDirectory(prefix=".paperfig-autofigure-", dir=output_svg.parent) as temporary:
        work_dir = Path(temporary)
        result = subprocess.run(
            [
                str(interpreter), str(Path(__file__).resolve()),
                "--input_figure_path", str(image),
                "--output_dir", str(work_dir),
                "--provider", UPSTREAM_PROVIDER_NAMES[route.provider],
                "--base_url", route.base_url,
                "--svg_model", route.model,
                "--sam_backend", SAM_BACKEND,
            ],
            cwd=vendor,
            env=env,
            input=json.dumps({"caption": caption}),
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            encoding="utf-8",
            errors="replace",
            check=False,
        )
        if result.returncode:
            details = result.stdout
            for secret in secrets:
                for value in {secret, quote(secret, safe=""), quote_plus(secret)}:
                    details = details.replace(value, "[redacted]")
            excerpt = "\n".join(details.strip().splitlines()[-12:])[-2400:]
            raise RuntimeError(f"AutoFigure-Edit exited with status {result.returncode}.\n{excerpt}")

        reconstruction = _select_reconstruction(work_dir)
        reconstruction.replace(output_svg)
    if on_reconstruction is not None:
        on_reconstruction(reconstruction.name == "traced.svg")
    return output_svg


def _run_upstream() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--input_figure_path", required=True)
    parser.add_argument("--output_dir", required=True, type=Path)
    parser.add_argument("--provider", required=True, choices=tuple(UPSTREAM_PROVIDER_NAMES.values()))
    parser.add_argument("--base_url", required=True)
    parser.add_argument("--svg_model", required=True)
    parser.add_argument("--sam_backend", required=True, choices=(SAM_BACKEND,))
    args = parser.parse_args()
    caption = json.load(sys.stdin)["caption"]

    sys.path.insert(0, str(Path.cwd()))
    import autofigure2 as upstream
    from PIL import Image

    svg_options = {
        "api_key": os.environ["PAPERFIG_SVG_API_KEY"],
        "provider": args.provider,
        "base_url": args.base_url,
    }
    # The upstream icon reinsertion stage requires gated RMBG-2.0 weights and inserts PNGs.
    segments = upstream.method_to_svg(
        input_figure_path=args.input_figure_path,
        output_dir=str(args.output_dir),
        svg_gen_model=args.svg_model,
        sam_backend=args.sam_backend,
        sam_prompts=",".join(("diagram", "arrow", *_ASSET_PROMPTS)),
        merge_threshold=0.0,
        stop_after=2,
        enable_upscale=False,
        **svg_options,
    )
    boxes = Path(segments["boxlib_path"]).read_text(encoding="utf-8")
    with Image.open(segments["figure_path"]) as source:
        width, height = source.size
        prompt = (
            "Reconstruct the first academic architecture figure as an editable SVG. "
            "Use the source pixel coordinates throughout. Preserve every module position, boundary, "
            "connector endpoint, label, color and empty frame. Avoid arranging or resizing the layout. "
            "The SAM3 regions identify positions in the source canvas. Leave photograph and heatmap "
            "regions clear for the original image crops. Use native SVG paths, shapes, text and groups. "
            "Keep text editable. Omit SAM3 annotations, raster images, filters, and external resources. "
            f'Use xmlns="{SVG_NS}", width="{width}", height="{height}" and viewBox="0 0 {width} {height}". '
            "Return only the complete SVG. The caption is context for interpreting the image. "
            f"\nCaption: {caption or ''}\nSAM3 regions: {boxes}"
        )
        result = upstream.call_llm_multimodal(
            [prompt, source], model=args.svg_model, **svg_options,
        )
    svg = upstream.extract_svg_code(result) if result else None
    if not svg:
        raise RuntimeError("SVG provider returned no SVG markup")
    svg = upstream.check_and_fix_svg(svg, model=args.svg_model, **svg_options)
    (args.output_dir / "final.svg").write_text(svg, encoding="utf-8")


if __name__ == "__main__":
    _run_upstream()
