"""Persist and run one local web task at a time."""

from __future__ import annotations

import base64
import binascii
import json
import re
import warnings
from dataclasses import asdict, dataclass, field, replace
from io import BytesIO
from pathlib import Path
from tempfile import TemporaryDirectory
from threading import RLock, Thread
from time import time
from typing import TypedDict
from urllib.parse import quote, quote_plus
from uuid import uuid4

import yaml
from PIL import Image
from pydantic import ValidationError

from .config import FigureSpec, Routing, load_environment, load_spec, resolve_routing
from .stage1_paperbanana import generate
from .stage2_autofigure import vectorize
from .stage3_export import export_pdf

_RUNNING = {"generate": "generating", "vectorize": "vectorizing", "export": "exporting"}
_JOB_ID = re.compile(r"[a-f0-9]{32}")
_ARTIFACT = re.compile(r"candidate_0([1-4])\.(png|svg|pdf)")
_REFERENCE_FORMATS = {"PNG": "png", "JPEG": "jpg", "WEBP": "webp"}
_FILE_LIMIT = 8 * 1024**2
_UPLOAD_LIMIT = 24 * 1024**2


class JobConflict(RuntimeError):
    """The current task state does not allow the requested action."""


class CandidateResult(TypedDict):
    traced: bool
    timings: dict[str, float]


@dataclass(frozen=True)
class Job:
    id: str
    project_name: str
    num_candidates: int
    created_at: float
    updated_at: float
    status: str
    stage: str | None = None
    stage_started_at: float | None = None
    timings: dict[str, float] = field(default_factory=dict)
    error: str | None = None
    selected_candidate: int | None = None
    generated: bool = False
    pending_trace: bool | None = None
    results: dict[str, CandidateResult] = field(default_factory=dict)


def _reference_uploads(value: object) -> list[tuple[str, bytes]]:
    if not isinstance(value, list) or len(value) > 8:
        raise ValueError("参考图最多上传 8 张。")
    uploads = []
    total = 0
    for number, item in enumerate(value, 1):
        label = f"参考图 {number:02d}"
        if not isinstance(item, dict) or not isinstance(item.get("name"), str):
            raise ValueError(f"{label}缺少文件名。")
        data = item.get("data")
        if not isinstance(data, str) or not data:
            raise ValueError(f"{label}为空。")
        if len(data) > ((_FILE_LIMIT + 2) // 3) * 4:
            raise ValueError(f"{label}超过 8 MiB。")
        try:
            content = base64.b64decode(data, validate=True)
        except (binascii.Error, ValueError) as exc:
            raise ValueError(f"{label}的上传编码无效。") from exc
        if len(content) > _FILE_LIMIT:
            raise ValueError(f"{label}超过 8 MiB。")
        total += len(content)
        if total > _UPLOAD_LIMIT:
            raise ValueError("参考图总大小超过 24 MiB。")
        try:
            with warnings.catch_warnings():
                warnings.simplefilter("error", Image.DecompressionBombWarning)
                with Image.open(BytesIO(content), formats=list(_REFERENCE_FORMATS)) as image:
                    extension = _REFERENCE_FORMATS[image.format]
                    image.load()
        except (Image.DecompressionBombError, Image.DecompressionBombWarning) as exc:
            raise ValueError(f"{label}的像素尺寸过大。") from exc
        except (OSError, ValueError) as exc:
            raise ValueError(f"{label}无法读取。请上传可打开的 PNG、JPEG 或 WebP 图片。") from exc
        uploads.append((f"reference_{number:02d}.{extension}", content))
    return uploads


def _candidate_name(number: int, extension: str) -> str:
    return f"candidate_{number:02d}.{extension}"


def _error_message(error: Exception, routing: Routing | None) -> str:
    message = str(error).strip() or type(error).__name__
    if routing:
        for secret in (routing.vlm.api_key, routing.image.api_key, routing.svg.api_key, routing.roboflow_api_key):
            if secret:
                for value in {secret, quote(secret, safe=""), quote_plus(secret)}:
                    message = message.replace(value, "[redacted]")
    return message[-4000:]


class JobStore:
    def __init__(self, root: Path):
        self.root = root.resolve()
        self.directory = self.root / "outputs" / "paperfig-web"
        self.directory.mkdir(parents=True, exist_ok=True)
        self._lock = RLock()
        self._active_id: str | None = None
        self._jobs: dict[str, Job] = {}
        for directory in self.directory.iterdir():
            manifest = directory / "job.json"
            if not _JOB_ID.fullmatch(directory.name) or not self._local_file(manifest):
                continue
            job = Job(**json.loads(manifest.read_text(encoding="utf-8")))
            if job.id != directory.name:
                raise ValueError(f"任务目录与记录的编号不一致。{directory.name}")
            if (published_at := self._published_generation_time(job)) is not None:
                self._finish_generation(job, published_at=published_at)
            elif job.status in _RUNNING.values():
                self._save(replace(
                    job, status="interrupted", stage_started_at=None, updated_at=time(),
                    error="本地服务在任务运行时退出。可以从中断的阶段重试。",
                ))
            else:
                self._jobs[job.id] = job

    def _local_file(self, path: Path) -> bool:
        expected = self.directory.resolve() / path.parent.name / path.name
        return not path.is_symlink() and not path.parent.is_symlink() and path.resolve() == expected and path.is_file()

    @staticmethod
    def _write_job(directory: Path, job: Job) -> None:
        pending = directory / "job.json.tmp"
        pending.write_text(json.dumps(asdict(job), ensure_ascii=False), encoding="utf-8")
        pending.replace(directory / "job.json")

    def _save(self, job: Job) -> Job:
        self._write_job(self.directory / job.id, job)
        self._jobs[job.id] = job
        return job

    def _job(self, job_id: str) -> Job:
        if job_id not in self._jobs:
            raise FileNotFoundError("任务不存在。")
        return self._jobs[job_id]

    def _path(self, job: Job, number: int, extension: str) -> Path:
        return self.directory / job.id / _candidate_name(number, extension)

    def _result(self, job: Job, number: int) -> CandidateResult | None:
        result = job.results.get(str(number))
        if result is not None and all(self._local_file(self._path(job, number, ext)) for ext in ("svg", "pdf")):
            return result
        return None

    def _public(self, job: Job) -> dict[str, object]:
        data = asdict(job)
        for key in ("generated", "pending_trace", "results"):
            del data[key]
        candidates = []
        if job.generated:
            base = f"/api/jobs/{job.id}/files"
            for number in range(1, job.num_candidates + 1):
                if not self._local_file(self._path(job, number, "png")):
                    continue
                result = self._result(job, number)
                candidates.append({
                    "number": number, "png": f"{base}/{_candidate_name(number, 'png')}",
                    "svg": f"{base}/{_candidate_name(number, 'svg')}" if result is not None else None,
                    "pdf": f"{base}/{_candidate_name(number, 'pdf')}" if result is not None else None,
                    "traced": result["traced"] if result is not None else None,
                })
        return {**data, "candidates": candidates}

    def list_jobs(self) -> dict[str, object]:
        with self._lock:
            jobs = sorted(self._jobs.values(), key=lambda job: job.created_at, reverse=True)
            return {"jobs": [self._public(job) for job in jobs], "active_job": self._active_id}

    def get_job(self, job_id: str) -> dict[str, object]:
        with self._lock:
            return self._public(self._job(job_id))

    def artifact(self, job_id: str, filename: str) -> Path:
        with self._lock:
            job = self._job(job_id)
            match = _ARTIFACT.fullmatch(filename)
            if match is None or not job.generated:
                raise FileNotFoundError("产物不存在。")
            number, extension = int(match[1]), match[2]
            path = self._path(job, number, extension)
            if (
                number > job.num_candidates or not self._local_file(path)
                or (extension != "png" and self._result(job, number) is None)
            ):
                raise FileNotFoundError("产物不存在。")
            return path

    def _require_idle(self) -> None:
        if self._active_id is not None:
            raise JobConflict("已有一个任务在运行。完成后可以继续。")

    def create_job(self, data: object) -> dict[str, object]:
        if not isinstance(data, dict):
            raise ValueError("请提交包含方法和图注的表单。")
        with self._lock:
            self._require_idle()
            values = dict(data)
            references = values.pop("reference_images", [])
            try:
                spec = FigureSpec.model_validate({"venue_style": "NeurIPS", **values})
            except ValidationError as exc:
                details = "\n".join(f"{issue['loc'][0]}：{issue['msg']}" for issue in exc.errors(include_input=False))
                raise ValueError(details) from None
            if spec.num_candidates > 4:
                raise ValueError("候选数量须为 1 至 4。")
            uploads = _reference_uploads(references)
            now = time()
            job = Job(uuid4().hex, spec.project_name, spec.num_candidates, now, now, "interrupted", "generate")
            with TemporaryDirectory(prefix=".paperfig-job-", dir=self.directory) as temporary:
                pending = Path(temporary)
                spec.reference_images = [Path(filename) for filename, _ in uploads]
                for filename, content in uploads:
                    (pending / filename).write_bytes(content)
                (pending / "spec.yaml").write_text(
                    yaml.safe_dump(spec.model_dump(mode="json", exclude_none=True), allow_unicode=True), encoding="utf-8",
                )
                self._write_job(pending, job)
                pending.replace(self.directory / job.id)
            self._jobs[job.id] = job
            return self._start(job, "generate")

    def select_candidate(self, job_id: str, candidate: object) -> dict[str, object]:
        with self._lock:
            job = self._job(job_id)
            self._require_idle()
            if type(candidate) is not int or not 1 <= candidate <= job.num_candidates:
                raise ValueError("请选择有效的候选编号。")
            if not job.generated or not self._local_file(self._path(job, candidate, "png")):
                raise JobConflict("这张候选图尚不可用。")
            timings = {"generate": job.timings["generate"]} if "generate" in job.timings else {}
            if (result := self._result(job, candidate)) is not None:
                return self._public(self._save(replace(
                    job, selected_candidate=candidate, status="complete", stage=None, stage_started_at=None,
                    pending_trace=None, error=None, timings=timings | result["timings"], updated_at=time(),
                )))
            if (
                job.stage == "export" and job.selected_candidate == candidate and job.pending_trace is not None
                and self._local_file(self._path(job, candidate, "svg"))
            ):
                return self._start(job, "export")
            return self._start(replace(job, selected_candidate=candidate, timings=timings, pending_trace=None), "vectorize")

    def retry_job(self, job_id: str) -> dict[str, object]:
        with self._lock:
            job = self._job(job_id)
            self._require_idle()
            if job.status not in {"failed", "interrupted"} or job.stage not in _RUNNING:
                raise JobConflict("该任务当前没有需要重试的阶段。")
            if (published_at := self._published_generation_time(job)) is not None:
                return self._public(self._finish_generation(job, published_at=published_at))
            return self._start(job, job.stage)

    def _start(self, job: Job, stage: str) -> dict[str, object]:
        now = time()
        running = self._save(replace(
            job, status=_RUNNING[stage], stage=stage, stage_started_at=now, updated_at=now, error=None,
            timings={key: value for key, value in job.timings.items() if key != stage},
        ))
        self._active_id = running.id
        try:
            Thread(target=self._run, args=(running,), daemon=True, name=f"paperfig-{stage}").start()
        except RuntimeError as exc:
            return self._public(self._fail(running.id, str(exc)))
        return self._public(running)

    @staticmethod
    def _elapsed(job: Job, now: float) -> dict[str, float]:
        if job.stage is None or job.stage_started_at is None:
            return job.timings
        return {**job.timings, job.stage: max(0.0, now - job.stage_started_at)}

    def _fail(self, job_id: str, message: str) -> Job:
        with self._lock:
            job = self._jobs[job_id]
            now = time()
            failed = replace(
                job, status="failed", error=message, updated_at=now,
                timings=self._elapsed(job, now), stage_started_at=None,
            )
            try:
                return self._save(failed)
            except OSError as exc:
                failed = replace(failed, error=f"{message}\n无法保存任务状态。{exc}")
                self._jobs[job_id] = failed
                return failed
            finally:
                self._active_id = None

    def _has_all_candidates(self, job: Job) -> bool:
        return all(self._local_file(self._path(job, number, "png")) for number in range(1, job.num_candidates + 1))

    def _published_generation_time(self, job: Job) -> float | None:
        # Stage 1 moves the contact sheet into the task directory after all candidate files.
        sheet = self.directory / job.id / "contact_sheet.png"
        if job.stage == "generate" and self._local_file(sheet) and self._has_all_candidates(job):
            return sheet.stat().st_mtime
        return None

    def _finish_generation(self, job: Job, *, published_at: float | None = None) -> Job:
        with self._lock:
            now = time()
            updated = self._save(replace(
                job, status="choosing", stage=None, stage_started_at=None, updated_at=now,
                timings=self._elapsed(job, now if published_at is None else min(now, published_at)),
                error=None, generated=True,
            ))
            self._active_id = None
            return updated

    def _finish_export(self, job: Job, number: int) -> None:
        with self._lock:
            now = time()
            timings = self._elapsed(job, now)
            result: CandidateResult = {
                "traced": bool(job.pending_trace),
                "timings": {key: value for key, value in timings.items() if key != "generate"},
            }
            self._save(replace(
                job, status="complete", stage=None, stage_started_at=None, updated_at=now, timings=timings,
                results=job.results | {str(number): result}, pending_trace=None,
            ))
            self._active_id = None

    def _run(self, job: Job) -> None:
        routing = None
        try:
            directory = self.directory / job.id
            if job.stage == "generate":
                spec = load_spec(directory / "spec.yaml")
                routing = resolve_routing(load_environment(self.root), active_roles=("vlm", "image"))
                routing.require_keys(("vlm", "image"))
                generate(spec, routing, self.root / "vendor" / "PaperBanana", directory)
                if not self._has_all_candidates(job):
                    raise RuntimeError("候选结果不完整。")
                self._finish_generation(job)
                return

            number = job.selected_candidate
            if number is None:
                raise RuntimeError("任务缺少所选候选编号。")
            svg = self._path(job, number, "svg")
            if job.stage == "vectorize":
                spec = load_spec(directory / "spec.yaml")
                routing = resolve_routing(load_environment(self.root), active_roles=("svg",))
                routing.require_keys(("svg",), roboflow=True)
                traced = None

                def record_trace(value: bool) -> None:
                    nonlocal traced
                    traced = value

                vectorize(
                    self._path(job, number, "png"), routing, self.root / "vendor" / "AutoFigure-Edit", svg,
                    caption=spec.caption, on_reconstruction=record_trace,
                )
                if traced is None:
                    raise RuntimeError("重建未记录 SVG 的来源。")
                with self._lock:
                    now = time()
                    job = self._save(replace(
                        job, status="exporting", stage="export", stage_started_at=now, updated_at=now,
                        timings=self._elapsed(job, now), pending_trace=traced,
                    ))

            if job.stage != "export" or job.pending_trace is None or not self._local_file(svg):
                raise RuntimeError("缺少通过保真检查的 SVG。请重新选择候选图。")
            pdf = self._path(job, number, "pdf")
            export_pdf(svg, pdf)
            if not self._local_file(pdf):
                raise RuntimeError("导出未生成 PDF。")
            self._finish_export(job, number)
        except Exception as exc:
            self._fail(job.id, _error_message(exc, routing))
