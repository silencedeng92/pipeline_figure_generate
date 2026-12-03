"""Image routes that PaperBanana's upstream dispatcher does not expose."""

from math import ceil
from urllib.parse import urlsplit


def _dimensions(aspect_ratio: str, long_edge: int, multiple: int = 1) -> tuple[int, int]:
    width, height = map(int, aspect_ratio.split(":"))
    scaled_short_edge = long_edge * min(width, height) / max(width, height)
    short_edge = max(multiple, round(scaled_short_edge / multiple) * multiple)
    return (long_edge, short_edge) if width >= height else (short_edge, long_edge)


def build_qwen_image_request(model: str, prompt: str, aspect_ratio: str, resolution: str) -> dict:
    width, height = _dimensions(aspect_ratio, {"1K": 1024, "2K": 2048, "4K": 3840}[resolution])
    if not 512**2 <= width * height <= 2048**2:
        raise ValueError(
            f"Qwen image generation cannot use {resolution} at {aspect_ratio} "
            "within the native 512²–2048² pixel budget. Choose another resolution or ratio."
        )
    return {
        "model": model,
        "input": {"messages": [{"role": "user", "content": [{"text": prompt}]}]},
        "parameters": {
            "size": f"{width}*{height}",
            "watermark": False,
            "prompt_extend": False,
            "n": 1,
        },
    }


async def generate_qwen_image(
    client, endpoint: str, api_key: str, model: str, prompt: str, aspect_ratio: str, resolution: str
) -> bytes:
    response = await client.post(
        endpoint,
        headers={"Authorization": f"Bearer {api_key}", "Content-Type": "application/json"},
        json=build_qwen_image_request(model, prompt, aspect_ratio, resolution),
    )
    if not response.is_success:
        raise RuntimeError(f"DashScope native image generation returned HTTP {response.status_code}")
    result = response.json()
    if result.get("code"):
        raise RuntimeError(f"DashScope native image generation failed ({result['code']})")
    images = [
        part["image"]
        for choice in result.get("output", {}).get("choices", [])
        for part in choice["message"]["content"]
        if part.get("image")
    ]
    if not images or urlsplit(images[0]).scheme != "https":
        raise RuntimeError("DashScope native image generation returned no HTTPS image URL")
    download = await client.get(images[0])
    if not download.is_success:
        raise RuntimeError(f"DashScope image download returned HTTP {download.status_code}")
    return download.content


def openai_image_size(model: str, aspect_ratio: str, resolution: str) -> str:
    width, height = _dimensions(aspect_ratio, {"1K": 1024, "2K": 2048, "4K": 3840}[resolution], 16)
    if model == "gpt-image-2" or model.startswith("gpt-image-2-"):
        ratio_width, ratio_height = map(int, aspect_ratio.split(":"))
        if max(ratio_width, ratio_height) > min(ratio_width, ratio_height) * 3:
            raise ValueError(f"{model} requires a long-to-short edge ratio of at most 3:1.")
        if width * height < 655_360:
            long_edge = ceil(max(width, height) * (655_360 / (width * height)) ** 0.5 / 16) * 16
            while width * height < 655_360:
                width, height = _dimensions(aspect_ratio, long_edge, 16)
                long_edge += 16
        long_edge = max(width, height)
        short_edge = max(min(width, height), ceil(long_edge / 48) * 16)
        width, height = (long_edge, short_edge) if width >= height else (short_edge, long_edge)
        if width * height > 8_294_400:
            raise ValueError(f"{model} cannot use {resolution} at {aspect_ratio}. Choose another resolution or ratio.")
    return f"{width}x{height}"


def validate_image_options(provider: str, model: str, aspect_ratio: str, resolution: str) -> None:
    if provider == "qwen":
        build_qwen_image_request(model, "", aspect_ratio, resolution)
    elif provider == "openai":
        openai_image_size(model, aspect_ratio, resolution)
    elif model in {"gemini-3-pro-image", "gemini-3-pro-image-preview", "gemini-2.5-flash-image"}:
        ratios = {"1:1", "2:3", "3:2", "3:4", "4:3", "4:5", "5:4", "9:16", "16:9", "21:9"}
        if aspect_ratio not in ratios:
            raise ValueError(f"{model} requires one of these aspect ratios: {', '.join(sorted(ratios))}.")
        if model == "gemini-2.5-flash-image" and resolution != "1K":
            raise ValueError(f"{model} only supports 1K.")
