"""Run PaperBanana retrieval and generation in the vendor environment."""

from dataclasses import asdict
import json
import os
from pathlib import Path
import subprocess
from tempfile import TemporaryDirectory

import yaml

from ._paperbanana_providers import validate_image_options
from .config import FigureSpec, Routing
from .setup import venv_python
from .utils.contact_sheet import write_contact_sheet


def generate(spec: FigureSpec, routing: Routing, vendor: Path, output_dir: Path) -> list[Path]:
    vendor = vendor.resolve()
    output_dir = output_dir.resolve()
    interpreter = venv_python(vendor)
    if not interpreter.is_file():
        raise RuntimeError("PaperBanana environment is missing. Run paperfig setup.")
    benchmark = vendor / "data" / "PaperBananaBench" / "diagram" / "ref.json"
    if not benchmark.is_file():
        raise RuntimeError("PaperBananaBench diagram references are missing. Run paperfig setup.")
    validate_image_options(routing.image.provider, routing.image.model, spec.aspect_ratio, spec.resolution)

    output_dir.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(prefix=".paperfig-", dir=output_dir) as temporary:
        work_dir = Path(temporary)
        config = {
            "defaults": {
                "main_model_name": routing.vlm.model,
                "image_gen_model_name": routing.image.model,
            },
            "base_urls": {},
        }
        if routing.vlm.provider == "qwen":
            config["base_urls"]["local_openai_base_url"] = routing.vlm.base_url
        (work_dir / "model_config.yaml").write_text(yaml.safe_dump(config), encoding="utf-8")
        payload = json.dumps(
            {
                "spec": spec.model_dump(mode="json"),
                "vlm": asdict(routing.vlm),
                "image": asdict(routing.image),
            }
        )
        worker = Path(__file__).with_name("_paperbanana_worker.py")
        env = {
            key: value for key, value in os.environ.items()
            if not key.upper().endswith("_API_KEY") and key.upper() not in {"PYTHONPATH", "PYTHONHOME"}
        }
        env["PYTHONIOENCODING"] = "utf-8"
        result = subprocess.run(
            [str(interpreter), str(worker), str(vendor), str(work_dir)],
            input=payload,
            cwd=vendor,
            capture_output=True,
            encoding="utf-8",
            env=env,
        )
        if result.returncode:
            details = result.stderr.strip() or result.stdout.strip()
            for route in (routing.vlm, routing.image):
                if route.api_key:
                    details = details.replace(route.api_key, "[redacted]")
            raise RuntimeError(f"PaperBanana failed (exit {result.returncode}).\n{details[-2000:]}")

        candidates = [work_dir / f"candidate_{number:02d}.png" for number in range(1, spec.num_candidates + 1)]
        sheet = work_dir / "contact_sheet.png"
        write_contact_sheet(candidates, sheet)
        for artifact in [*candidates, sheet]:
            artifact.replace(output_dir / artifact.name)
    return [output_dir / candidate.name for candidate in candidates]
