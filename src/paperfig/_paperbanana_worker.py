# SPDX-License-Identifier: MIT AND Apache-2.0
# Copyright (c) 2026 silencedeng92
# Portions adapted from PaperBanana (Copyright 2026 Google LLC).
# Based on agents/retriever_agent.py and agents/visualizer_agent.py at 9ceea03.
# The adapters bound retrieval prompts, route providers, and preserve native image formats.
"""Execute the PaperBanana agents in their own Python environment."""

import asyncio
import base64
from contextlib import AsyncExitStack
from importlib.util import find_spec
from io import BytesIO
import json
from pathlib import Path
import sys
from urllib.parse import urlsplit

import httpx
from google import genai
from google.genai import types
from openai import AsyncOpenAI
from PIL import Image
import yaml

from _paperbanana_providers import generate_qwen_image, openai_image_size
from _paperbanana_retrieval import build_retrieval_prompt


_GEMINI_TRANSPORT_ERRORS = (httpx.TransportError,)
if find_spec("httpx2") is not None:
    import httpx2

    _GEMINI_TRANSPORT_ERRORS += (httpx2.TransportError,)


async def _gemini_generate_content(client, route, model, *, role, contents, config):
    try:
        return await client.models.generate_content(model=model, contents=contents, config=config)
    except _GEMINI_TRANSPORT_ERRORS as exc:
        host = urlsplit(route["base_url"]).hostname
        raise RuntimeError(
            f"Stage 1 Gemini {role} with {model}: transport error {type(exc).__name__} "
            f"while calling {host}. Check whether this shell can reach the Gemini API "
            "and whether its HTTPS proxy is configured correctly."
        ) from exc


def _image_part(item: dict) -> tuple[str, str]:
    encoded = item.get("image_base64") or item["source"]["data"]
    raw = base64.b64decode(encoded)
    with Image.open(BytesIO(raw)) as image:
        if image.format in {"JPEG", "PNG", "WEBP"}:
            return Image.MIME[image.format], encoded
        output = BytesIO()
        image.convert("RGBA").save(output, format="PNG")
    return "image/png", base64.b64encode(output.getvalue()).decode("ascii")


def _gemini_parts(contents: list[dict]) -> list[types.Part]:
    parts = []
    for item in contents:
        if item["type"] == "text":
            parts.append(types.Part.from_text(text=item["text"]))
        else:
            media_type, encoded = _image_part(item)
            parts.append(types.Part.from_bytes(data=base64.b64decode(encoded), mime_type=media_type))
    return parts


def _chat_parts(contents: list[dict]) -> list[dict]:
    parts = []
    for item in contents:
        if item["type"] == "text":
            parts.append({"type": "text", "text": item["text"]})
        else:
            media_type, encoded = _image_part(item)
            parts.append({"type": "image_url", "image_url": {"url": f"data:{media_type};base64,{encoded}"}})
    return parts


async def _run(vendor: Path, work_dir: Path, payload: dict) -> None:
    sys.path.insert(0, str(vendor))
    from agents.critic_agent import CriticAgent
    from agents.planner_agent import PlannerAgent
    from agents.polish_agent import PolishAgent
    from agents.retriever_agent import RetrieverAgent
    from agents.stylist_agent import StylistAgent
    from agents.vanilla_agent import VanillaAgent
    from agents.visualizer_agent import VisualizerAgent
    from utils import generation_utils
    from utils.config import ExpConfig
    from utils.legacy_generation_options import generation_additional_info
    from utils.legacy_ui_results import resolve_final_output
    from utils.paperviz_processor import PaperVizProcessor

    settings = yaml.safe_load((work_dir / "model_config.yaml").read_text(encoding="utf-8"))
    models = settings["defaults"]
    spec = payload["spec"]
    vlm = payload["vlm"]
    image = payload["image"]
    if vlm["provider"] == "qwen":
        vlm["base_url"] = settings["base_urls"]["local_openai_base_url"]

    exp = ExpConfig(
        dataset_name="PaperBananaBench",
        split_name="demo",
        exp_mode="demo_full",
        retrieval_setting="auto",
        max_critic_rounds=1,
        main_model_name=models["main_model_name"],
        image_gen_model_name=models["image_gen_model_name"],
        work_dir=vendor,
    )
    style = f"Target venue style: {spec['venue_style']}."
    if spec["visual_constraints"]:
        style += f" Required visual constraints: {spec['visual_constraints']}"

    async with AsyncExitStack() as stack:
        vlm_client = await stack.enter_async_context(_provider_client(vlm))
        image_client = await stack.enter_async_context(_provider_client(image, image_generation=True))

        async def call_vlm(model_name, contents, config, **_upstream_retry_options):
            # Upstream routes by model-name prefixes and uses OpenAI parameters even for custom servers.
            if vlm["provider"] == "gemini":
                result = await _gemini_generate_content(
                    vlm_client, vlm, model_name, role="VLM", contents=_gemini_parts(contents), config=config,
                )
                text = result.text
            else:
                result = await vlm_client.chat.completions.create(
                    model=model_name,
                    messages=[
                        {"role": "system", "content": config.system_instruction},
                        {"role": "user", "content": _chat_parts(contents)},
                    ],
                )
                text = result.choices[0].message.content
            if not text or not text.strip():
                raise RuntimeError(f"{vlm['provider']} VLM ({model_name}) returned empty text")
            return [text]

        generation_utils.call_model_with_retry_async = call_vlm
        benchmark = vendor / "data" / "PaperBananaBench" / "diagram" / "ref.json"
        reference_pool = json.loads(benchmark.read_text(encoding="utf-8"))
        by_id = {item["id"]: item for item in reference_pool}

        class ReferenceRetriever(RetrieverAgent):
            async def _retrieve_and_parse(self, data, cfg):
                prompt = build_retrieval_prompt(data, cfg, reference_pool)
                response = await call_vlm(
                    self.model_name,
                    [{"type": "text", "text": prompt}],
                    types.GenerateContentConfig(
                        system_instruction=self.system_prompt,
                        temperature=self.exp_config.temperature,
                        candidate_count=1,
                        max_output_tokens=4096,
                    ),
                )
                return self._parse_retrieval_result(response[0].strip(), cfg["task_name"])

            async def process(self, data, retrieval_setting="auto"):
                data = await super().process(data, retrieval_setting)
                retrieved = [by_id[key] for key in data["top10_references"] if key in by_id]
                if not retrieved:
                    raise RuntimeError("PaperBanana retrieved no valid benchmark references")
                local = [
                    {
                        "content": "User-provided figure",
                        "visual_intent": "Use as a style reference only.",
                        "path_to_gt_image": path,
                    }
                    for path in spec["reference_images"]
                ]
                data["retrieved_examples"] = local + retrieved
                return data

        class NativeVisualizer(VisualizerAgent):
            async def process(self, data):
                # Upstream's image keys are named for JPEG. Preserve the native render for the actual output.
                if "current_critic_round" in data:
                    key = f"target_diagram_critic_desc{data['current_critic_round']}"
                else:
                    key = "target_diagram_stylist_desc0"
                prompt = self.task_config["prompt_template"].format(desc=data[key])
                rendered = await _render_image(
                    image_client, image, self.model_name, f"{self.system_prompt}\n{style}\n{prompt}", spec
                )
                data[f"{key}_base64_jpg"] = base64.b64encode(rendered).decode("ascii")
                return data

        processor = PaperVizProcessor(
            exp_config=exp,
            vanilla_agent=VanillaAgent(exp_config=exp),
            planner_agent=PlannerAgent(exp_config=exp),
            visualizer_agent=NativeVisualizer(exp_config=exp),
            stylist_agent=StylistAgent(exp_config=exp),
            critic_agent=CriticAgent(exp_config=exp),
            retriever_agent=ReferenceRetriever(exp_config=exp),
            polish_agent=PolishAgent(exp_config=exp),
        )
        data = [
            {
                "filename": f"candidate_{number:02d}",
                "candidate_id": number,
                "task_name": "diagram",
                "content": f"{spec['method_text']}\n\n{style}",
                "caption": spec["caption"],
                "visual_intent": spec["caption"],
                "additional_info": generation_additional_info(spec["aspect_ratio"], spec["resolution"]),
            }
            for number in range(1, spec["num_candidates"] + 1)
        ]
        async for result in processor.process_queries_batch(data, max_concurrent=4, do_eval=False):
            selected = resolve_final_output(result, exp_mode=exp.exp_mode, task_name="diagram")
            if selected.image_key is None:
                raise RuntimeError(f"PaperBanana returned no image for candidate {result['candidate_id']}")
            rendered = base64.b64decode(result[selected.image_key])
            png_path = work_dir / f"candidate_{result['candidate_id']:02d}.png"
            with Image.open(BytesIO(rendered)) as canvas:
                if canvas.format == "PNG":
                    canvas.verify()
                    png_path.write_bytes(rendered)
                else:
                    canvas.convert("RGBA").save(png_path, format="PNG")


def _provider_client(route: dict, image_generation: bool = False):
    if route["provider"] == "gemini":
        return genai.Client(
            api_key=route["api_key"], vertexai=False, http_options=types.HttpOptions(base_url=route["base_url"])
        ).aio
    if route["provider"] == "qwen" and image_generation:
        return httpx.AsyncClient(timeout=httpx.Timeout(180, connect=15), follow_redirects=False)
    return AsyncOpenAI(api_key=route["api_key"], base_url=route["base_url"], timeout=180)


async def _render_image(client, route: dict, model: str, prompt: str, spec: dict) -> bytes:
    aspect_ratio = spec["aspect_ratio"]
    resolution = spec["resolution"]
    if route["provider"] == "qwen":
        return await generate_qwen_image(
            client, route["base_url"], route["api_key"], model, prompt, aspect_ratio, resolution
        )
    if route["provider"] == "openai":
        result = await client.images.generate(
            model=model,
            prompt=prompt,
            size=openai_image_size(model, aspect_ratio, resolution),
            quality="high",
            output_format="png",
        )
        if result.data and result.data[0].b64_json:
            return base64.b64decode(result.data[0].b64_json)
    else:
        result = await _gemini_generate_content(
            client, route, model, role="image generation",
            contents=prompt,
            config=types.GenerateContentConfig(
                response_modalities=["IMAGE"],
                image_config=types.ImageConfig(
                    aspect_ratio=aspect_ratio,
                    image_size=None if model == "gemini-2.5-flash-image" else resolution,
                ),
            ),
        )
        for candidate in result.candidates or []:
            if not candidate.content:
                continue
            for part in candidate.content.parts or []:
                if not part.thought and part.inline_data and part.inline_data.data:
                    return part.inline_data.data
    raise RuntimeError(f"{route['provider']} image model ({model}) returned no image")


if __name__ == "__main__":
    asyncio.run(_run(Path(sys.argv[1]), Path(sys.argv[2]), json.load(sys.stdin)))
