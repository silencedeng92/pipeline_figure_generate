"""Validate the figure spec and resolve per-role settings from the project .env."""

from __future__ import annotations

import os
import re
from collections.abc import Mapping
from dataclasses import dataclass, field
from pathlib import Path
from urllib.parse import urlsplit, urlunsplit

import yaml
from dotenv import dotenv_values
from pydantic import BaseModel, ConfigDict, Field, ValidationError, field_validator


class FigureSpec(BaseModel):
    model_config = ConfigDict(extra="forbid", str_strip_whitespace=True)

    project_name: str = Field(min_length=1, max_length=120)
    venue_style: str = Field(min_length=1)
    method_text: str = Field(min_length=1)
    caption: str = Field(min_length=1)
    visual_constraints: str | None = None
    aspect_ratio: str = "16:9"
    resolution: str = "2K"
    num_candidates: int = Field(default=4, gt=0, strict=True)
    reference_images: list[Path] = Field(default_factory=list)

    @field_validator("project_name")
    @classmethod
    def validate_project_name(cls, name: str) -> str:
        reserved = r"CON|PRN|AUX|NUL|COM[1-9¹²³]|LPT[1-9¹²³]"
        if (
            re.search(r'[<>:"/\\|?*\x00-\x1f]', name)
            or name.endswith(".")
            or re.fullmatch(reserved, name.split(".", 1)[0].rstrip(), re.IGNORECASE)
        ):
            raise ValueError("must be a valid directory name on Windows and POSIX")
        return name

    @field_validator("aspect_ratio")
    @classmethod
    def validate_aspect_ratio(cls, value: str) -> str:
        if not re.fullmatch(r"[1-9][0-9]{0,3}:[1-9][0-9]{0,3}", value):
            raise ValueError('use a quoted ratio such as "16:9"')
        return value

    @field_validator("resolution")
    @classmethod
    def validate_resolution(cls, value: str) -> str:
        if value.upper() not in {"1K", "2K", "4K"}:
            raise ValueError("use 1K, 2K, or 4K")
        return value.upper()


def load_spec(path: Path) -> FigureSpec:
    try:
        spec = FigureSpec.model_validate(yaml.safe_load(path.read_text(encoding="utf-8-sig")))
    except ValidationError as exc:
        issues = "; ".join(
            f"{'.'.join(map(str, item['loc'])) or 'spec'}: {item['msg']}"
            for item in exc.errors(include_input=False)
        )
        raise ValueError(f"Invalid spec {path}: {issues}") from None
    except yaml.YAMLError as exc:
        raise ValueError(f"Invalid YAML in {path}: {exc}") from None

    spec.reference_images = [
        (path.resolve().parent / image).resolve() for image in spec.reference_images
    ]
    for image in spec.reference_images:
        if not image.is_file():
            raise ValueError(f"Reference image does not exist: {image}")
    return spec


PROVIDERS = ("qwen", "gemini", "openai")
ROLES = ("vlm", "image", "svg")
PRESETS = {
    "balanced": ("qwen", "gemini", "qwen"),
    "qwen-only": ("qwen", "qwen", "qwen"),
    "gemini-only": ("gemini", "gemini", "gemini"),
    "openai-only": ("openai", "openai", "openai"),
}
DASHSCOPE_URLS = {
    "cn": "https://dashscope.aliyuncs.com/compatible-mode/v1",
    "intl": "https://dashscope-intl.aliyuncs.com/compatible-mode/v1",
}
QWEN_IMAGE_PATH = "/api/v1/services/aigc/multimodal-generation/generation"
KEY_NAMES = {"qwen": "DASHSCOPE_API_KEY", "gemini": "GOOGLE_API_KEY", "openai": "OPENAI_API_KEY"}
DEFAULT_MODELS = {
    "qwen": ("qwen3-vl-plus", "qwen-image-2.0-pro"),
    "gemini": ("gemini-3.8-flash", "gemini-3-pro-image"),
    "openai": ("gpt-5.4-mini", "gpt-image-2"),
}


def load_environment(root: Path) -> dict[str, str]:
    values = dotenv_values(root / ".env", interpolate=False, encoding="utf-8-sig")
    return {**{key: value or "" for key, value in values.items()}, **os.environ}


@dataclass(frozen=True)
class Route:
    provider: str
    model: str
    base_url: str
    key_name: str
    api_key: str = field(repr=False)

    def public(self) -> dict[str, str | bool]:
        return {
            "provider": self.provider,
            "model": self.model,
            "base_url": self.base_url,
            "key_env": self.key_name,
            "has_key": bool(self.api_key),
        }


@dataclass(frozen=True)
class Routing:
    vlm: Route
    image: Route
    svg: Route
    roboflow_api_key: str = field(repr=False)
    preset: str = "balanced"
    qwen_region: str = "cn"
    image_hint: str = ""

    def require_keys(self, roles: tuple[str, ...], *, roboflow: bool = False) -> None:
        missing = [
            f"{role}: set {route.key_name} for {route.provider}"
            for role in roles
            if not (route := getattr(self, role)).api_key
        ]
        if roboflow and not self.roboflow_api_key:
            missing.append("segmentation: set ROBOFLOW_API_KEY for Roboflow SAM3")
        if missing:
            message = "Missing API key(s): " + " | ".join(missing)
            if "image" in roles and self.image_hint:
                message += f". {self.image_hint}"
            raise ValueError(message)


def _base_url(raw: str, variable: str) -> str:
    try:
        url = urlsplit(raw)
        if (
            url.scheme in {"http", "https"} and url.hostname and not url.username
            and url.password is None and not url.query and not url.fragment
            and not re.search(r"\s", raw)
        ):
            return raw.rstrip("/")
    except ValueError:
        pass
    raise ValueError(f"{variable} must be an HTTP(S) base URL without credentials, query, or fragment")


def resolve_routing(
    env: Mapping[str, str],
    *,
    preset: str = "balanced",
    vlm_provider: str | None = None,
    image_provider: str | None = None,
    svg_provider: str | None = None,
    qwen_region: str | None = None,
    active_roles: tuple[str, ...] = ROLES,
) -> Routing:
    def setting(name: str, default: str = "") -> str:
        return env.get(name, "").strip() or default

    selected = tuple(
        override or default for override, default in
        zip((vlm_provider, image_provider, svg_provider), PRESETS[preset], strict=True)
    )
    active_providers = {
        provider for role, provider in zip(ROLES, selected, strict=True) if role in active_roles
    }
    region = qwen_region or setting("DASHSCOPE_REGION", "cn")
    if "qwen" in active_providers and region not in DASHSCOPE_URLS:
        raise ValueError("DASHSCOPE_REGION must be cn or intl")
    qwen_url = DASHSCOPE_URLS.get(region, DASHSCOPE_URLS["cn"])
    openai_url = "https://api.openai.com/v1"
    if "qwen" in active_providers:
        qwen_url = _base_url(setting("DASHSCOPE_BASE_URL", qwen_url), "DASHSCOPE_BASE_URL")
    if "openai" in active_providers:
        openai_url = _base_url(setting("OPENAI_BASE_URL", openai_url), "OPENAI_BASE_URL")
    qwen_parts = urlsplit(qwen_url)
    qwen_prefix = (
        qwen_parts.path.removesuffix("/compatible-mode/v1")
        if qwen_parts.path.endswith("/compatible-mode/v1") else ""
    )
    qwen_image_url = urlunsplit(
        (qwen_parts.scheme, qwen_parts.netloc, qwen_prefix + QWEN_IMAGE_PATH, "", "")
    )
    urls = {"qwen": qwen_url, "gemini": "https://generativelanguage.googleapis.com", "openai": openai_url}
    routes = {}
    for role, provider in zip(ROLES, selected, strict=True):
        vlm_default, image_default = DEFAULT_MODELS[provider]
        prefix = provider.upper()
        vlm = setting(f"{prefix}_VLM_MODEL", vlm_default)
        model = {
            "vlm": vlm,
            "image": setting(f"{prefix}_IMAGE_MODEL", image_default),
            "svg": setting(f"{prefix}_SVG_MODEL", vlm),
        }[role]
        url = qwen_image_url if role == "image" and provider == "qwen" else urls[provider]
        key_name = KEY_NAMES[provider]
        routes[role] = Route(provider, model, url, key_name, setting(key_name))

    hint = ""
    if (
        preset == "balanced" and image_provider is None and not routes["image"].api_key
        and setting("OPENAI_API_KEY")
    ):
        hint = "Use --image-provider openai to switch image generation to your OpenAI key."
    return Routing(
        routes["vlm"], routes["image"], routes["svg"], setting("ROBOFLOW_API_KEY"),
        preset, region, hint,
    )
