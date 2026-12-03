"""Command line interface for the three paperfig stages."""

from __future__ import annotations

import argparse
import json
import subprocess
from pathlib import Path
from typing import Sequence

from .config import DASHSCOPE_URLS, PRESETS, PROVIDERS, ROLES, Routing
from .config import load_environment, load_spec, resolve_routing


def _add_routing_flags(parser: argparse.ArgumentParser) -> None:
    parser.add_argument("--preset", choices=PRESETS, default="balanced")
    for role in ROLES:
        parser.add_argument(f"--{role}-provider", choices=PROVIDERS)
    parser.add_argument("--qwen-region", choices=DASHSCOPE_URLS)
    parser.add_argument("--dry-run", action="store_true", help="print the routing and artifact plan")


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="paperfig", description="Generate and export architecture figures")
    commands = parser.add_subparsers(dest="command", required=True)

    setup = commands.add_parser("setup", help="clone upstreams and provision their isolated environments")
    setup.add_argument("--stage", choices=("all", "paperbanana", "autofigure"), default="all")

    for name in ("generate", "run"):
        command = commands.add_parser(name, help=(
            "generate PNG candidates and a contact sheet" if name == "generate"
            else "generate candidates, reconstruct the selected SVG and export its PDF"
        ))
        command.add_argument("spec", type=Path, help="figure spec YAML")
        command.add_argument("--output-dir", type=Path)
        _add_routing_flags(command)
        if name == "run":
            command.add_argument("--candidate", type=int, default=1, help="one-based candidate number")

    vectorize = commands.add_parser("vectorize", help="reconstruct editable SVG from a PNG")
    vectorize.add_argument("image", type=Path)
    vectorize.add_argument("--output", type=Path)
    vectorize.add_argument("--spec", type=Path, help="optional spec for the figure caption")
    _add_routing_flags(vectorize)

    export = commands.add_parser("export-pdf", help="export SVG to vector PDF with 6 pt padding")
    export.add_argument("svg", type=Path)
    export.add_argument("--output", type=Path)

    web = commands.add_parser("web", help="open the local figure workspace")
    web.add_argument("--port", type=int, default=8765)
    web.add_argument("--no-browser", action="store_true", help="print the local URL without opening a tab")
    return parser


def _public_routes(routing: Routing, roles: tuple[str, ...]) -> dict[str, object]:
    routes = {role: getattr(routing, role).public() for role in roles}
    if "vlm" in routes:
        routes["vlm"]["transport"] = {
            "qwen": "chat-completions", "gemini": "generateContent", "openai": "chat-completions",
        }[routing.vlm.provider]
    if "image" in routes:
        routes["image"]["transport"] = {
            "qwen": "dashscope-multimodal-generation", "gemini": "generateContent",
            "openai": "images/generations",
        }[routing.image.provider]
    if "svg" in routes:
        from .stage2_autofigure import SAM_BACKEND, UPSTREAM_PROVIDER_NAMES

        routes["svg"]["upstream_provider"] = UPSTREAM_PROVIDER_NAMES[routing.svg.provider]
        routes["segmentation"] = {
            "sam_backend": SAM_BACKEND,
            "key_env": "ROBOFLOW_API_KEY",
            "has_key": bool(routing.roboflow_api_key),
        }
    return routes


def _dry_run(args: argparse.Namespace, routing: Routing, roles: tuple[str, ...], **artifacts: object) -> None:
    plan = {
        "command": args.command,
        "preset": routing.preset,
        "qwen_region": routing.qwen_region,
        "routes": _public_routes(routing, roles),
        **artifacts,
    }
    if "image" in roles and routing.image_hint:
        plan["hint"] = routing.image_hint
    print(json.dumps(plan, indent=2, ensure_ascii=False, default=str))


def _generate(args: argparse.Namespace, routing: Routing, root: Path) -> None:
    spec = load_spec(args.spec)
    output = (args.output_dir or root / "outputs" / spec.project_name).resolve()
    full_run = args.command == "run"
    selected = args.candidate if full_run else None
    if selected is not None and not 1 <= selected <= spec.num_candidates:
        raise ValueError(f"--candidate must be between 1 and {spec.num_candidates}")
    roles = ROLES if full_run else ("vlm", "image")
    from ._paperbanana_providers import validate_image_options

    validate_image_options(routing.image.provider, routing.image.model, spec.aspect_ratio, spec.resolution)
    if args.dry_run:
        candidates = [output / f"candidate_{index:02d}.png" for index in range(1, spec.num_candidates + 1)]
        _dry_run(
            args, routing, roles, spec=args.spec.resolve(), output_dir=output,
            aspect_ratio=spec.aspect_ratio, resolution=spec.resolution,
            num_candidates=spec.num_candidates, references=spec.reference_images, candidate_pngs=candidates,
            contact_sheet=output / "contact_sheet.png",
            **({"candidate": selected, "input_png": candidates[selected - 1], "svg": output / "figure.svg",
                "pdf": output / "figure.pdf", "padding_pt": 6} if full_run else {}),
        )
        return
    routing.require_keys(roles, roboflow=full_run)
    from .stage1_paperbanana import generate

    candidates = generate(spec, routing, root / "vendor" / "PaperBanana", output)
    print(output / "contact_sheet.png")
    if selected is not None:
        from .stage2_autofigure import vectorize
        from .stage3_export import export_pdf

        svg = vectorize(
            candidates[selected - 1], routing, root / "vendor" / "AutoFigure-Edit",
            output / "figure.svg", caption=spec.caption,
        )
        print(svg)
        print(export_pdf(svg, output / "figure.pdf"))


def _vectorize(args: argparse.Namespace, routing: Routing, root: Path) -> None:
    image = args.image.resolve()
    output = (args.output or image.with_suffix(".svg")).resolve()
    if image == output:
        raise ValueError("The source PNG and destination SVG must use different paths")
    caption = load_spec(args.spec).caption if args.spec else None
    if args.dry_run:
        _dry_run(args, routing, ("svg",), input_png=image, svg=output)
        return
    routing.require_keys(("svg",), roboflow=True)
    if not image.is_file():
        raise ValueError(f"Input image does not exist: {image}")
    from .stage2_autofigure import vectorize

    print(vectorize(image, routing, root / "vendor" / "AutoFigure-Edit", output, caption=caption))


def main(argv: Sequence[str] | None = None) -> int:
    parser = _parser()
    args = parser.parse_args(argv)
    root = Path.cwd()
    try:
        if args.command == "setup":
            from .setup import setup_upstreams

            setup_upstreams(root, args.stage)
        elif args.command == "web":
            from .web import serve

            serve(root, args.port, open_browser=not args.no_browser)
        elif args.command == "export-pdf":
            from .stage3_export import export_pdf

            svg = args.svg.resolve()
            print(export_pdf(svg, (args.output or svg.with_suffix(".pdf")).resolve()))
        else:
            active_roles = {
                "generate": ("vlm", "image"), "vectorize": ("svg",), "run": ROLES,
            }[args.command]
            routing = resolve_routing(
                load_environment(root), preset=args.preset, vlm_provider=args.vlm_provider,
                image_provider=args.image_provider, svg_provider=args.svg_provider,
                qwen_region=args.qwen_region, active_roles=active_roles,
            )
            if args.command == "vectorize":
                _vectorize(args, routing, root)
            else:
                _generate(args, routing, root)
    except (OSError, ValueError, RuntimeError, subprocess.CalledProcessError) as exc:
        parser.exit(1, f"paperfig: {exc}\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
