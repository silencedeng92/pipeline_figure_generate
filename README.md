# paperfig

从 YAML 生成论文架构图。PaperBanana 检索参考并生成多张候选 PNG，AutoFigure-Edit 用 Roboflow SAM3 分割选中的候选图，随后重绘为可编辑 SVG。PDF 导出保留矢量路径和文字，并在可见内容四周留 6 pt。

## 安装

在本目录运行。需要 Git、uv 和 CPython 3.12。PDF 转换依赖目前提供 Windows x86-64、Linux x86-64（glibc 2.35+）和 macOS ARM64 的预编译 wheel。

PowerShell

```powershell
$env:UV_CACHE_DIR = Join-Path $PWD '.uv-cache'
$env:UV_PYTHON_INSTALL_DIR = Join-Path $PWD '.uv-python'
uv sync --python 3.12
uv run paperfig setup
if (-not (Test-Path .env)) { Copy-Item .env.example .env }
```

Bash

```bash
export UV_CACHE_DIR="$PWD/.uv-cache"
export UV_PYTHON_INSTALL_DIR="$PWD/.uv-python"
uv sync --python 3.12
uv run paperfig setup
if [ ! -e .env ]; then cp .env.example .env; fi
```

`setup` 克隆并校验下列上游版本，各自创建 `.venv`，运行隔离环境中的 Python，并用 PaperBanana 的 `scripts/prepare_bench.py --tasks diagram` 下载和转换检索库。可用 `setup --stage paperbanana` 或 `setup --stage autofigure` 单独安装。PyTorch 使用 CPU wheel，SAM3 分割在 Roboflow 云端执行。安装和准备检索库无需模型 Key。

| 隔离环境 | 上游版本 |
| --- | --- |
| `.venv` | paperfig 编排、候选拼图和 PDF 导出 |
| `vendor/PaperBanana/.venv` | [PaperBanana `9ceea03`](https://github.com/dwzhu-pku/PaperBanana/tree/9ceea039be86dd40294361856a4b7bf097d9e2b7) |
| `vendor/AutoFigure-Edit/.venv` | [AutoFigure-Edit `9382aad`](https://github.com/ResearAI/AutoFigure-Edit/tree/9382aad466eb367aea6dc1c7108ece8c1920cf53) |

## 供应商和密钥

将选定角色的 Key 填入项目根目录 `.env`。同名进程环境变量优先。涉及矢量化时还需填写 `ROBOFLOW_API_KEY`。

| `--preset` | 规划、风格、评审 | 生图 | SVG 重绘 |
| --- | --- | --- | --- |
| `balanced`（默认） | Qwen | Gemini | Qwen |
| `qwen-only` | Qwen | Qwen | Qwen |
| `gemini-only` | Gemini | Gemini | Gemini |
| `openai-only` | OpenAI | OpenAI | OpenAI |

- Qwen 使用 `DASHSCOPE_API_KEY`。用 `DASHSCOPE_REGION=cn|intl` 或 `--qwen-region` 选择区域。显式 `DASHSCOPE_BASE_URL` 优先，Qwen 生图使用同一主机的 DashScope 原生多模态接口。覆盖地址以 `/compatible-mode/v1` 结尾时，生图地址也保留该路径之前的代理前缀。 [DashScope 生图文档](https://www.alibabacloud.com/help/en/model-studio/qwen-image-api)
- Gemini 使用 `GOOGLE_API_KEY`。`balanced` 缺少 Google Key 且已有 OpenAI Key 时，CLI 会提示加 `--image-provider openai`。
- OpenAI 使用 `OPENAI_API_KEY`，可选 `OPENAI_BASE_URL`。
- 在 `generate`、`vectorize`、`run` 用 `--vlm-provider`、`--image-provider`、`--svg-provider` 覆盖预设。用 `.env.example` 中的 `*_VLM_MODEL`、`*_IMAGE_MODEL` 和 `*_SVG_MODEL` 覆盖模型名。SVG 模型默认继承同供应商的 VLM 模型。

## 本地网页

在项目目录启动。浏览器会打开 `http://127.0.0.1:8765`，服务仅监听本机。

```powershell
uv run --no-sync paperfig web
```

填写项目名、图注和方法，按需上传 PNG、JPEG 或 WebP 参考图。生成设置默认使用 4 张候选、16:9 和 2K。模型沿用 `balanced`，从项目的 `.env` 读取 Qwen、Gemini 和 Roboflow 配置。候选生成完成后选一张重建，再对照 PNG 与 SVG，下载同一候选的 SVG 和 PDF。

任务保存在 `outputs/paperfig-web/`，同名项目的每次生成都有独立记录。关闭浏览器标签后任务会继续运行。用 `Ctrl+C` 退出服务后，可重开并重试中断的阶段。端口被占用时可加 `--port 8766`，也可用 `--no-browser` 仅启动服务。

## 生成与导出

```bash
uv run paperfig run examples/sample_spec.yaml --dry-run
uv run paperfig generate examples/sample_spec.yaml
uv run paperfig vectorize outputs/adaptive-fusion/candidate_02.png --spec examples/sample_spec.yaml
uv run paperfig export-pdf outputs/adaptive-fusion/candidate_02.svg
```

先打开 `outputs/<project_name>/contact_sheet.png` 挑图，再将对应的 `candidate_XX.png` 交给 `vectorize`。可在 Inkscape 或 Illustrator 中检查标签、箭头与占位框，修改 SVG 后再导出。外部图片需先嵌入为 PNG/JPEG。会触发栅格化的 SVG 滤镜会报错。导出根据可见内容计算裁边，PDF 中沿用 SVG 的矢量路径和文字。

矢量化会按源图坐标检查重绘稿的轮廓、画布比例和局部偏差。重绘偏差过大时，自动改用源图坐标的矢量描摹，并再次检查渲染结果。描摹版保留布局，字形可作为路径编辑。Roboflow 识别到的局部照片和热力图以原 PNG 裁片嵌入。

```bash
uv run paperfig run examples/sample_spec.yaml --preset qwen-only --candidate 1
uv run paperfig run examples/sample_spec.yaml --image-provider openai --output-dir outputs/fusion
```

`run` 默认选第 1 张，写出所有候选、`contact_sheet.png`、`figure.svg` 和 `figure.pdf`。`generate` 和 `run` 接受 `--output-dir`，`vectorize` 和 `export-pdf` 接受 `--output`。分阶段运行可复用已有候选。三个 AI 子命令均支持 `--dry-run`，输出供应商、模型、端点、Key 是否已配置及产物路径，无 API 请求。

复制 [示例 Spec](examples/sample_spec.yaml) 并填写方法和图注。默认比例为 `"16:9"`，分辨率为 `2K`，生成 4 张候选。可在 `visual_constraints` 中描述配色、留白或真实图像的空框位置。 `reference_images` 相对 YAML 文件解析。检索使用 PaperBananaBench 的 NeurIPS 图库，`venue_style` 和本地参考图会引导生成风格。生图模型的比例和像素限制按供应商生效。 [PaperBananaBench](https://huggingface.co/datasets/dwzhu/PaperBananaBench)

## 离线测试

```bash
uv run python -m unittest discover -s tests -p test_pipeline_offline.py
```

测试覆盖四套预设、跨角色覆盖、区域路由、缺 Key 提示、模拟 Qwen 生图请求、候选拼图、矢量 PDF 裁边和网页任务流程。

## 许可证与致谢

本项目的自有代码采用 [MIT 许可证](LICENSE)，版权人为 `silencedeng92`。上游代码和数据适用各自的许可证。

- PaperBanana 提供参考图检索和候选图生成。[检索提示词](src/paperfig/_paperbanana_retrieval.py)和[生成适配器](src/paperfig/_paperbanana_worker.py)包含改编代码，保留 Google LLC 的版权声明并沿用 Apache-2.0。[上游版本](https://github.com/dwzhu-pku/PaperBanana/tree/9ceea039be86dd40294361856a4b7bf097d9e2b7) · [Apache-2.0 许可证](LICENSES/Apache-2.0.txt) · [Zhu 等，2026](https://arxiv.org/abs/2601.23265)
- AutoFigure-Edit 提供候选图分割与 SVG 重建接口，安装脚本单独拉取其上游代码。[原 MIT 许可证](https://github.com/ResearAI/AutoFigure-Edit/blob/9382aad466eb367aea6dc1c7108ece8c1920cf53/LICENSE) · [Lin 等，2026](https://arxiv.org/abs/2603.06674)
- PaperBananaBench 提供检索参考图，由安装脚本单独下载。数据许可与引用信息见[数据集卡](https://huggingface.co/datasets/dwzhu/PaperBananaBench)。
