import base64
import io
import json
import subprocess
from contextlib import closing, redirect_stderr, redirect_stdout
from http.client import HTTPConnection
from pathlib import Path
from tempfile import TemporaryDirectory
from threading import Thread
from time import monotonic, sleep
import unittest
from unittest.mock import AsyncMock, Mock, patch

from PIL import Image, ImageDraw
import pymupdf

from paperfig._paperbanana_providers import generate_qwen_image
from paperfig._paperbanana_retrieval import build_retrieval_prompt
from paperfig._svg_fidelity import assess_fidelity
from paperfig.cli import main
from paperfig.config import QWEN_IMAGE_PATH, load_spec, resolve_routing
from paperfig.stage2_autofigure import vectorize
from paperfig.stage3_export import export_pdf
from paperfig.utils.contact_sheet import write_contact_sheet
from paperfig.web import WebServer
from paperfig.web_jobs import JobConflict, JobStore


SAMPLE = Path(__file__).resolve().parents[1] / "examples" / "sample_spec.yaml"
EXPECTED = {
    "balanced": ("qwen", "gemini", "qwen", "custom"),
    "qwen-only": ("qwen", "qwen", "qwen", "custom"),
    "gemini-only": ("gemini", "gemini", "gemini", "gemini"),
    "openai-only": ("openai", "openai", "openai", "openai_response"),
}
SVG = (
    '<svg xmlns="http://www.w3.org/2000/svg" width="200" height="100">'
    '<rect x="20" y="20" width="60" height="40" fill="#123456"/></svg>'
)


class RoutingTests(unittest.TestCase):
    def test_role_resolution_for_each_preset(self):
        for preset, (vlm, image, svg, _) in EXPECTED.items():
            with self.subTest(preset=preset):
                routing = resolve_routing({}, preset=preset)
                self.assertEqual(
                    (routing.vlm.provider, routing.image.provider, routing.svg.provider),
                    (vlm, image, svg),
                )

    def test_dashscope_region_and_base_url_override(self):
        for region, host in [
            ("cn", "dashscope.aliyuncs.com"), ("intl", "dashscope-intl.aliyuncs.com"),
        ]:
            with self.subTest(region=region):
                routing = resolve_routing({"DASHSCOPE_REGION": region}, preset="qwen-only")
                self.assertEqual(routing.vlm.base_url, f"https://{host}/compatible-mode/v1")
                self.assertEqual(routing.svg.base_url, routing.vlm.base_url)
                self.assertEqual(routing.image.base_url, f"https://{host}{QWEN_IMAGE_PATH}")

        routing = resolve_routing(
            {"DASHSCOPE_REGION": "cn", "DASHSCOPE_BASE_URL": "https://api.example/gateway/compatible-mode/v1/"},
            preset="qwen-only", qwen_region="intl",
        )
        self.assertEqual(routing.qwen_region, "intl")
        self.assertEqual(routing.vlm.base_url, "https://api.example/gateway/compatible-mode/v1")
        self.assertEqual(routing.image.base_url, f"https://api.example/gateway{QWEN_IMAGE_PATH}")

    def test_model_overrides_and_selected_keys(self):
        routing = resolve_routing(
            {
                "QWEN_VLM_MODEL": "planning-model", "QWEN_SVG_MODEL": "drawing-model",
                "OPENAI_IMAGE_MODEL": "rendering-model", "DASHSCOPE_API_KEY": "qwen-key",
                "OPENAI_API_KEY": "openai-key",
            },
            image_provider="openai",
        )
        self.assertEqual(routing.vlm.model, "planning-model")
        self.assertEqual(routing.svg.model, "drawing-model")
        self.assertEqual(routing.image.model, "rendering-model")
        routing.require_keys(("vlm", "image"))
        with self.assertRaisesRegex(ValueError, "segmentation: set ROBOFLOW_API_KEY for Roboflow SAM3"):
            routing.require_keys(("svg",), roboflow=True)

    def test_missing_key_and_balanced_hint(self):
        error_output = io.StringIO()
        env = {"DASHSCOPE_API_KEY": "qwen-key", "OPENAI_API_KEY": "openai-key"}
        with patch("paperfig.cli.load_environment", return_value=env), redirect_stderr(error_output):
            with self.assertRaises(SystemExit) as exit:
                main(["generate", str(SAMPLE)])
        self.assertEqual(exit.exception.code, 1)
        self.assertIn("image: set GOOGLE_API_KEY for gemini", error_output.getvalue())
        self.assertIn("--image-provider openai", error_output.getvalue())
        self.assertNotIn("qwen-key", error_output.getvalue())
        self.assertNotIn("OPENAI_API_KEY", error_output.getvalue())

        for preset, key in (
            ("qwen-only", "DASHSCOPE_API_KEY"), ("openai-only", "OPENAI_API_KEY"),
        ):
            with self.subTest(preset=preset), self.assertRaisesRegex(ValueError, f"svg: set {key}"):
                resolve_routing({}, preset=preset).require_keys(("svg",))

    def test_complete_dry_run_for_each_preset(self):
        env = {"DASHSCOPE_API_KEY": "dummy-dashscope-key", "ROBOFLOW_API_KEY": "dummy-roboflow-key"}
        for preset, (vlm, image, svg, upstream_provider) in EXPECTED.items():
            with self.subTest(preset=preset):
                stdout = io.StringIO()
                with (
                    patch("paperfig.cli.load_environment", return_value=env),
                    patch("paperfig.stage1_paperbanana.generate") as generate,
                    patch("paperfig.stage2_autofigure.vectorize") as vectorize,
                    patch("paperfig.stage3_export.export_pdf") as export,
                    redirect_stdout(stdout),
                ):
                    self.assertEqual(main(["run", str(SAMPLE), "--preset", preset, "--dry-run"]), 0)
                for stage in (generate, vectorize, export):
                    stage.assert_not_called()
                self.assertNotIn("dummy-", stdout.getvalue())
                plan = json.loads(stdout.getvalue())
                routes = plan["routes"]
                self.assertEqual(plan["preset"], preset)
                self.assertEqual((routes["vlm"]["provider"], routes["image"]["provider"], routes["svg"]["provider"]),
                                 (vlm, image, svg))
                self.assertEqual(routes["svg"]["upstream_provider"], upstream_provider)
                self.assertEqual(routes["segmentation"]["sam_backend"], "roboflow")
                for role in ("vlm", "image", "svg"):
                    self.assertTrue(routes[role]["base_url"].startswith("https://"))
                    self.assertTrue(routes[role]["model"])
                    self.assertTrue(routes[role]["key_env"].endswith("_API_KEY"))
                self.assertEqual(plan["num_candidates"], 4)
                self.assertEqual(plan["candidate"], 1)
                self.assertEqual(plan["padding_pt"], 6)
                self.assertEqual(Path(plan["contact_sheet"]).name, "contact_sheet.png")
                self.assertEqual(Path(plan["svg"]).name, "figure.svg")
                self.assertEqual(Path(plan["pdf"]).name, "figure.pdf")


class NativeImageTests(unittest.IsolatedAsyncioTestCase):
    async def test_qwen_posts_native_payload_and_downloads_without_auth_header(self):
        asset_url = "https://files.example/generated.png"
        endpoint = f"https://dashscope-intl.aliyuncs.com{QWEN_IMAGE_PATH}"
        post_response = Mock(is_success=True)
        post_response.json.return_value = {
            "output": {"choices": [{"message": {"content": [{"image": asset_url}]}}]},
        }
        client = Mock(
            post=AsyncMock(return_value=post_response),
            get=AsyncMock(return_value=Mock(is_success=True, content=b"png bytes")),
        )

        result = await generate_qwen_image(
            client, endpoint, "test-key", "qwen-image-2.0-pro", "Architecture", "16:9", "2K",
        )
        self.assertEqual(result, b"png bytes")
        client.post.assert_awaited_once_with(
            endpoint, headers={"Authorization": "Bearer test-key", "Content-Type": "application/json"},
            json={
                "model": "qwen-image-2.0-pro",
                "input": {"messages": [{"role": "user", "content": [{"text": "Architecture"}]}]},
                "parameters": {"size": "2048*1152", "watermark": False, "prompt_extend": False, "n": 1},
            },
        )
        client.get.assert_awaited_once_with(asset_url)


class RetrievalTests(unittest.TestCase):
    def test_large_benchmark_keeps_every_reference_in_a_bounded_prompt(self):
        caption = "多模态架构 " * 80
        method = "Multi-stream fusion method. " * 500
        references = [
            {"id": f"ref-{index:03d}", "visual_intent": caption, "content": method}
            for index in range(298)
        ]
        config = {
            "target_labels": ["Caption", "Methodology section"],
            "candidate_labels": ["Diagram ID", "Caption", "Methodology section"],
            "candidate_type": "Diagram",
            "instruction_suffix": "Select the Top 10 IDs.",
        }
        prompt = build_retrieval_prompt({"content": "Target method", "visual_intent": "Target caption"}, config, references)

        self.assertLess(len(prompt.encode("utf-8")), 100 * 1024)
        self.assertEqual(prompt.count("\n- Diagram ID: "), 298)
        self.assertIn("- Diagram ID: ref-297\n", prompt)
        self.assertIn("- Caption: 多模态架构", prompt)
        self.assertIn("- Methodology section: Multi-stream fusion method.", prompt)
        self.assertIn("Target method", prompt)
        self.assertTrue(prompt.endswith("Select the Top 10 IDs."))
        self.assertEqual(references[-1]["content"], method)


class ArtifactTests(unittest.TestCase):
    def test_spec_defaults_and_paths(self):
        with TemporaryDirectory() as directory:
            path = Path(directory) / "figure.yaml"
            with Image.new("RGB", (30, 20), "white") as image:
                image.save(path.parent / "my reference.png")
            path.write_text(
                "project_name: example\nvenue_style: ICLR\nmethod_text: Flow\n"
                "caption: Overview\nreference_images: [my reference.png]\n",
                encoding="utf-8",
            )
            spec = load_spec(path)
            self.assertEqual(spec.reference_images, [path.parent.resolve() / "my reference.png"])
            self.assertEqual((spec.aspect_ratio, spec.resolution, spec.num_candidates), ("16:9", "2K", 4))

    def test_contact_sheet_and_vector_pdf(self):
        with TemporaryDirectory() as directory:
            root = Path(directory)
            candidates = [root / "candidate_01.png", root / "candidate_02.png"]
            for path, color in zip(candidates, ("navy", "blue"), strict=True):
                with Image.new("RGB", (60, 30), color) as image:
                    image.save(path)
            sheet = root / "contact_sheet.png"
            write_contact_sheet(candidates, sheet)
            with Image.open(sheet) as preview:
                self.assertEqual(preview.format, "PNG")
                self.assertGreater(preview.width, 120)

            svg = root / "architecture.svg"
            svg.write_text(SVG, encoding="utf-8")
            pdf = root / "architecture.pdf"
            self.assertEqual(export_pdf(svg, pdf), pdf)
            with pymupdf.open(pdf) as document:
                self.assertEqual(len(document), 1)
                page = document[0]
                self.assertAlmostEqual(page.rect.width, 72, delta=0.5)
                self.assertAlmostEqual(page.rect.height, 52, delta=0.5)
                self.assertEqual(page.get_images(), [])
                paths = [rect for kind, rect in page.get_bboxlog() if kind == "fill-path"]
                self.assertEqual(len(paths), 1)
                for observed, expected in zip(paths[0], (6, 6, 66, 46), strict=True):
                    self.assertAlmostEqual(observed, expected, delta=0.5)

    def test_export_rejects_external_assets(self):
        with TemporaryDirectory() as directory:
            root = Path(directory)
            svg = root / "figure.svg"
            svg.write_text(SVG.replace("</svg>", '<image href="remote.png"/></svg>'), encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "embedded"):
                export_pdf(svg, root / "figure.pdf")

    def test_vectorize_uses_roboflow_and_scopes_credentials_to_the_child(self):
        with TemporaryDirectory() as directory:
            root = Path(directory)
            image = root / "candidate_01.png"
            with Image.new("RGB", (200, 100), "white") as png:
                drawing = ImageDraw.Draw(png)
                drawing.rectangle((20, 20, 79, 59), fill="#123456")
                drawing.rectangle((135, 30, 164, 59), fill="#cd7937")
                png.save(image)
            (root / "autofigure2.py").touch()
            interpreter = root / "python.exe"
            interpreter.touch()
            target = root / "figure.svg"
            routing = resolve_routing({
                "DASHSCOPE_API_KEY": "dashscope-test-key", "ROBOFLOW_API_KEY": "roboflow-test-key",
            }, preset="qwen-only")

            def run_worker(argv, *, env, input, **options):
                self.assertEqual(argv[argv.index("--sam_backend") + 1], "roboflow")
                self.assertEqual(argv[argv.index("--provider") + 1], "custom")
                self.assertEqual(argv[argv.index("--base_url") + 1], routing.svg.base_url)
                self.assertEqual(argv[argv.index("--svg_model") + 1], routing.svg.model)
                self.assertNotIn(routing.svg.api_key, argv)
                self.assertNotIn(routing.roboflow_api_key, argv)
                self.assertNotIn("OPENAI_API_KEY", env)
                self.assertEqual(env["PAPERFIG_SVG_API_KEY"], routing.svg.api_key)
                self.assertEqual(env["ROBOFLOW_API_KEY"], routing.roboflow_api_key)
                self.assertEqual(json.loads(input), {"caption": "Flow"})
                work_dir = Path(argv[argv.index("--output_dir") + 1])
                (work_dir / "figure.png").write_bytes(image.read_bytes())
                (work_dir / "boxlib.json").write_text(
                    json.dumps({
                        "image_size": {"width": 200, "height": 100},
                        "boxes": [{"prompt": "photograph", "score": 0.9, "x1": 135, "y1": 30,
                                   "x2": 165, "y2": 60}],
                    }),
                    encoding="utf-8",
                )
                draft = SVG.replace('height="100">', 'height="100" viewBox="0 0 200 100">', 1)
                (work_dir / "final.svg").write_text(draft, encoding="utf-8")
                return subprocess.CompletedProcess(argv, 0, stdout="")

            reconstruction = Mock()
            with (
                patch.dict("os.environ", {"OPENAI_API_KEY": "unused-key"}),
                patch("paperfig.setup.venv_python", return_value=interpreter),
                patch("paperfig.stage2_autofigure.subprocess.run", side_effect=run_worker),
                patch("paperfig._trace_svg.trace_svg") as trace,
            ):
                self.assertEqual(
                    vectorize(image, routing, root, target, caption="Flow", on_reconstruction=reconstruction),
                    target,
                )
            reconstruction.assert_called_once_with(False)
            trace.assert_not_called()
            self.assertEqual(target.read_text(encoding="utf-8").count("data:image/png;base64,"), 1)

    def test_vectorize_keeps_source_layout_when_the_model_moves_a_module(self):
        with TemporaryDirectory() as directory:
            root = Path(directory)
            image = root / "candidate.png"
            width, height = 320, 160
            with Image.new("RGB", (width, height), "white") as png:
                drawing = ImageDraw.Draw(png)
                drawing.rectangle((24, 26, 115, 134), fill="#315997")
                drawing.rectangle((205, 26, 294, 134), fill="#dfeafa", outline="#315997", width=3)
                drawing.line((115, 80, 205, 80), fill="#315997", width=4)
                drawing.rectangle((220, 45, 267, 85), fill="#ec9460")
                png.save(image)
            interpreter = root / "python.exe"
            interpreter.touch()
            (root / "autofigure2.py").touch()
            target = root / "figure.svg"
            routing = resolve_routing({
                "DASHSCOPE_API_KEY": "dashscope-test-key", "ROBOFLOW_API_KEY": "roboflow-test-key",
            }, preset="qwen-only")
            shifted = (
                '<svg xmlns="http://www.w3.org/2000/svg" width="320" height="160" viewBox="0 0 320 160">'
                '<rect x="170" y="5" width="92" height="109" fill="#315997"/></svg>'
            )
            draft = root / "shifted.svg"
            draft.write_text(shifted, encoding="utf-8")
            self.assertFalse(assess_fidelity(image, draft).accepted)

            def run_worker(argv, **options):
                work_dir = Path(argv[argv.index("--output_dir") + 1])
                (work_dir / "figure.png").write_bytes(image.read_bytes())
                (work_dir / "final.svg").write_text(shifted, encoding="utf-8")
                (work_dir / "boxlib.json").write_text(json.dumps({
                    "image_size": {"width": width, "height": height},
                    "boxes": [
                        {"prompt": "photograph", "score": 0.99, "x1": 0, "y1": 0, "x2": width, "y2": height},
                        {"prompt": "heatmap", "score": 0.95, "x1": 220, "y1": 45, "x2": 268, "y2": 86},
                        {"prompt": "photograph", "score": 0.85, "x1": 221, "y1": 46, "x2": 265, "y2": 84},
                    ],
                }), encoding="utf-8")
                return subprocess.CompletedProcess(argv, 0, stdout="")

            stderr = io.StringIO()
            reconstruction = Mock()
            with (
                patch("paperfig.setup.venv_python", return_value=interpreter),
                patch("paperfig.stage2_autofigure.subprocess.run", side_effect=run_worker),
                redirect_stderr(stderr),
            ):
                self.assertEqual(
                    vectorize(image, routing, root, target, on_reconstruction=reconstruction), target,
                )
            reconstruction.assert_called_once_with(True)
            self.assertIn("source-coordinate vector trace", stderr.getvalue())
            self.assertTrue(assess_fidelity(image, target).accepted)
            markup = target.read_text(encoding="utf-8")
            self.assertIn("<path", markup)
            self.assertEqual(markup.count("data:image/png;base64,"), 1)

    def test_run_exports_the_selected_candidate(self):
        with TemporaryDirectory() as directory:
            output = Path(directory).resolve()
            candidates = [output / f"candidate_{index:02d}.png" for index in range(1, 5)]
            env = {
                "DASHSCOPE_API_KEY": "dashscope-test-key", "ROBOFLOW_API_KEY": "roboflow-test-key",
                "GOOGLE_API_KEY": "gemini-test-key",
            }

            def redraw(input_png, routing, vendor, svg, *, caption):
                self.assertEqual(input_png, candidates[1])
                self.assertEqual(caption, load_spec(SAMPLE).caption)
                svg.write_text(SVG, encoding="utf-8")
                return svg

            with (
                patch("paperfig.cli.load_environment", return_value=env),
                patch("paperfig.stage1_paperbanana.generate", return_value=candidates) as generate,
                patch("paperfig.stage2_autofigure.vectorize", side_effect=redraw) as vectorize_stage,
                redirect_stdout(io.StringIO()),
            ):
                self.assertEqual(main(["run", str(SAMPLE), "--candidate", "2", "--output-dir", str(output)]), 0)
            generate.assert_called_once()
            vectorize_stage.assert_called_once()
            self.assertTrue((output / "figure.pdf").is_file())


class WebPipelineTests(unittest.TestCase):
    def setUp(self):
        self.root = Path(self.enterContext(TemporaryDirectory()))
        self.store = JobStore(self.root)
        self.spec = {
            "project_name": "Web pipeline", "method_text": "Input enters the encoder.",
            "caption": "An encoder architecture", "num_candidates": 2,
        }
        self.fail_next_export = False
        self.enterContext(patch("paperfig.web_jobs.load_environment", return_value={
            "DASHSCOPE_API_KEY": "dashscope-test-key", "ROBOFLOW_API_KEY": "roboflow-test-key",
            "GOOGLE_API_KEY": "gemini-test-key",
        }))
        self.generate = self.enterContext(patch("paperfig.web_jobs.generate", side_effect=self._generate))
        self.redraw = self.enterContext(patch("paperfig.web_jobs.vectorize", side_effect=self._redraw))
        self.export = self.enterContext(patch("paperfig.web_jobs.export_pdf", side_effect=self._export))

    @staticmethod
    def _generate(spec, routing, vendor, output_dir):
        output_dir.mkdir(parents=True, exist_ok=True)
        candidates = []
        for index in range(1, spec.num_candidates + 1):
            path = output_dir / f"candidate_{index:02d}.png"
            with Image.new("RGB", (32, 18), (index, 0, 0)) as image:
                image.save(path)
            candidates.append(path)
        return candidates

    @staticmethod
    def _redraw(image, routing, vendor, output, *, caption, on_reconstruction):
        output.write_text(SVG.replace("#123456", f"#0000{image.stem[-2:]}"), encoding="utf-8")
        on_reconstruction(image.name == "candidate_02.png")
        return output

    def _export(self, source, destination):
        if self.fail_next_export:
            self.fail_next_export = False
            raise RuntimeError("PDF rendering failed")
        destination.write_bytes(b"%PDF-test\n" + source.read_bytes())
        return destination

    def _serve(self):
        server = WebServer(0, self.store)
        self.addCleanup(server.server_close)
        worker = Thread(target=server.serve_forever, kwargs={"poll_interval": 0.02}, daemon=True)
        worker.start()
        self.addCleanup(worker.join, 5)
        self.addCleanup(server.shutdown)
        return server.server_port

    def _request(self, method, path, *, body=None, headers=None):
        request_headers = dict(headers or {})
        if body is not None:
            request_headers["Content-Type"] = "application/json"
            body = json.dumps(body).encode("utf-8")
        with closing(HTTPConnection("127.0.0.1", self.port, timeout=5)) as connection:
            connection.request(method, path, body=body, headers=request_headers)
            response = connection.getresponse()
            return response.status, response.headers, response.read()

    def _json(self, method, path, *, expected=200, body=None, headers=None):
        status, _, content = self._request(method, path, body=body, headers=headers)
        self.assertEqual(status, expected, content)
        return json.loads(content)

    def _wait_for(self, store, job_id, status):
        deadline = monotonic() + 5
        while monotonic() < deadline:
            job = store.get_job(job_id)
            if job["status"] == status:
                return job
            if job["status"] in {"failed", "interrupted"}:
                self.fail(f"Expected {status}, got {job['status']}: {job['error']}")
            sleep(0.02)
        self.fail(f"Job did not reach {status}: {store.get_job(job_id)}")

    def test_web_reuses_candidates_and_retries_only_pdf_export(self):
        self.port = self._serve()
        status, headers, page = self._request("GET", "/")
        self.assertEqual(status, 200)
        self.assertEqual(headers.get_content_type(), "text/html")
        self.assertIn(b"paperfig", page)
        for asset, media_type in (("/app.js", "text/javascript"), ("/styles.css", "text/css")):
            with self.subTest(asset=asset):
                asset_status, asset_headers, content = self._request("GET", asset)
                self.assertEqual(asset_status, 200)
                self.assertEqual(asset_headers.get_content_type(), media_type)
                self.assertTrue(content)
        self._json("GET", "/api/jobs", expected=403, headers={"Host": "example.test"})
        self._json(
            "POST", "/api/jobs", expected=403, body=self.spec, headers={"Origin": "https://example.test"},
        )
        self.generate.assert_not_called()

        with io.BytesIO() as reference, Image.new("RGB", (32, 18), "white") as image:
            image.save(reference, format="PNG")
            uploaded = reference.getvalue()
        request = {
            **self.spec,
            "reference_images": [{"name": "reference.png", "data": base64.b64encode(uploaded).decode("ascii")}],
        }
        job_id = self._json("POST", "/api/jobs", expected=201, body=request)["id"]
        path = f"/api/jobs/{job_id}"
        self._wait_for(self.store, job_id, "choosing")
        job = self._json("GET", path)
        self.assertEqual([candidate["number"] for candidate in job["candidates"]], [1, 2])
        self.assertEqual(self.generate.call_args.args[0].reference_images[0].read_bytes(), uploaded)

        self.fail_next_export = True
        self._json("POST", f"{path}/select", expected=202, body={"candidate": 2})
        failed = self._wait_for(self.store, job_id, "failed")
        self.assertEqual(failed["stage"], "export")
        self.assertIn("PDF rendering failed", failed["error"])
        self.assertIsNone(failed["candidates"][1]["svg"])
        self.assertIsNone(failed["candidates"][1]["pdf"])
        self._json("GET", f"{path}/files/candidate_02.svg", expected=404)

        self._json("POST", f"{path}/retry", expected=202, body={})
        completed = self._wait_for(self.store, job_id, "complete")
        second = completed["candidates"][1]
        self.assertEqual(completed["selected_candidate"], 2)
        self.assertTrue(second["traced"])
        self.redraw.assert_called_once()
        status, svg_headers, svg = self._request("GET", second["svg"])
        self.assertEqual(status, 200)
        self.assertEqual(svg_headers.get_content_type(), "image/svg+xml")
        self.assertIn("sandbox", svg_headers["Content-Security-Policy"])
        status, _, pdf = self._request("GET", second["pdf"])
        self.assertEqual(status, 200)
        self.assertEqual(pdf, b"%PDF-test\n" + svg)
        self.assertIn(b"#000002", svg)

        self._json("POST", f"{path}/select", expected=202, body={"candidate": 1})
        changed = self._wait_for(self.store, job_id, "complete")
        first, retained = changed["candidates"]
        self.assertEqual(changed["selected_candidate"], 1)
        self.assertFalse(first["traced"])
        self.assertEqual(retained, second)
        self.assertNotEqual(first["svg"], second["svg"])
        self.assertNotEqual(first["pdf"], second["pdf"])

        cached = self._json("POST", f"{path}/select", expected=202, body={"candidate": 2})
        self.assertEqual(cached["status"], "complete")
        self.assertEqual(cached["selected_candidate"], 2)
        self.assertEqual(cached["candidates"][1], second)
        self.assertEqual(
            [call.args[0].name for call in self.redraw.call_args_list], ["candidate_02.png", "candidate_01.png"],
        )
        self.assertEqual(self.export.call_count, 3)
        self.generate.assert_called_once()
        self.assertIsNone(self._json("GET", "/api/jobs")["active_job"])

    def test_web_recovers_interrupted_reconstruction(self):
        job_id = self.store.create_job(self.spec)["id"]
        self._wait_for(self.store, job_id, "choosing")

        with patch("paperfig.web_jobs.Thread") as worker:
            self.assertEqual(self.store.select_candidate(job_id, 2)["status"], "vectorizing")
            worker.return_value.start.assert_called_once_with()
        self.assertEqual(self.store.list_jobs()["active_job"], job_id)
        with self.assertRaises(JobConflict):
            self.store.create_job(self.spec)

        reopened = JobStore(self.root)
        interrupted = reopened.get_job(job_id)
        self.assertEqual(interrupted["status"], "interrupted")
        self.assertEqual(interrupted["stage"], "vectorize")
        self.assertEqual(interrupted["selected_candidate"], 2)
        self.assertEqual([candidate["number"] for candidate in interrupted["candidates"]], [1, 2])
        self.assertIsNone(reopened.list_jobs()["active_job"])

        reopened.retry_job(job_id)
        completed = self._wait_for(reopened, job_id, "complete")
        self.assertEqual(completed["selected_candidate"], 2)
        self.assertTrue(completed["candidates"][1]["traced"])
        self.generate.assert_called_once()
        self.redraw.assert_called_once()
        self.export.assert_called_once()

    def test_web_recovers_published_candidates_without_regenerating(self):
        with patch("paperfig.web_jobs.Thread"):
            job_id = self.store.create_job(self.spec)["id"]
        directory = self.root / "outputs" / "paperfig-web" / job_id
        with Image.new("RGB", (32, 18), "white") as image:
            for name in ("candidate_01.png", "candidate_02.png", "contact_sheet.png"):
                image.save(directory / name)

        recovered = JobStore(self.root).get_job(job_id)
        self.assertEqual(recovered["status"], "choosing")
        self.assertEqual([candidate["number"] for candidate in recovered["candidates"]], [1, 2])
        self.generate.assert_not_called()
