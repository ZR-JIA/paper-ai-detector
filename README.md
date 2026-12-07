# ProseShield Paper AI Detector & Segment Localizer / 科研论文 AI 风险检测与分段定位工具

<p align="center">
  <img src="assets/cover_architecture.png" alt="ProseShield v2.2 Lexicon-Blind Dual-Scale Architecture and Length-Adaptive Routing" width="100%">
</p>

<p align="center">
  <em>Lexicon-blind dual-scale temporal convolution, 16-block discourse attention, length-adaptive routing, 32-step integrated gradients, and hybrid CUSUM + ΔL1 switch localization (<a href="assets/cover_architecture.pdf">Vector PDF</a>).</em>
</p>

[![Preprint DOI](https://img.shields.io/badge/Preprint_v2.6_DOI-10.5281%2Fzenodo.24917410-0B5394)](https://doi.org/10.5281/zenodo.24917410)
[![Concept DOI](https://img.shields.io/badge/Preprint_Latest-10.5281%2Fzenodo.24832556-1F6F8B)](https://doi.org/10.5281/zenodo.24832556)
[![Replication Archive](https://img.shields.io/badge/Replication_v1.4.0-10.5281%2Fzenodo.24918040-2E7D32)](https://doi.org/10.5281/zenodo.24918040)
[![License: MIT](https://img.shields.io/badge/License-MIT-4B5563)](LICENSE)

---

## Overview / 简介

**English** — An offline, pure-CPU (**~0.11 s/paper**, `1.47 MB` bundled weights) scientific prose diagnostic tool built on **ProseShield v2.2** from our preprint (*Wang, 2026*). It provides:
1. **Whole-Paper Structural AI-Risk Detection**: Lexicon-blind 12-channel sentence-rhythm & block-attention routing (`4–24` / `25–71` / `≥72` sentences) calibrated to **non-Anglophone-safe** `1%` and `5%` false-positive cutoffs across four length bins (`0/91` TOEFL essays flagged at both cutoffs).
2. **Minimum-Applicable-Window High-AI Segment Localization**: Sliding-window scanning (`6 / 10 / 16 [default] / 24` sentences, or custom `≥ 4` sentences) through the full manuscript (no 160-sentence truncation), contiguous red/yellow span merging, independent section scoring, hybrid `CUSUM + 15-block ΔL1` authorship switch-point estimation, 32-step integrated gradients (IG) sentence attribution, and Unicode homoglyph obfuscation auditing (with scientific math notation exemption for symbols such as `Xτ`, `Δ¹C`, `km²`).
3. **Three Ready-to-Use Interfaces**: Local **Web UI** (browser upload/paste + offline interactive HTML report), **Stdio MCP Server** (native tool calling for AI coding/writing agents), and **CLI** (`scan`, `batch`, `serve`, `mcp`). Supports `.pdf`, `.docx`, `.tex`, `.xml` (JATS/PMC), `.md`, `.txt`, and raw pasted text.

**中文说明** — 基于我们最新预印本（*Wang, 2026*）中 **ProseShield v2.2** 词盲结构检测框架封装的纯本地 CPU 离线工具（单篇耗时约 **0.11 秒**，内置权重仅 **1.47 MB**，无需联网与 GPU）：
1. **整篇论文结构性 AI 风险检测**：仅凭 12 通道一维句长节奏、分块自注意力与长度自适应路由对英文论文打分，配套四档**非英语母语者安全阈值**（`1%` / `5%` 假阳性率，91 篇非母语 TOEFL 作文误报为 `0/91`）。
2. **最短适用长度的高 AI 率分段定位**：支持 `6 / 10 / 16（默认）/ 24` 句（或自定义 `≥ 4` 句硬底线）全篇滑窗扫描，自动合并连续高风险段落（红 = 超 `1%` 阈值，黄 = 超 `5%` 阈值），输出逐节独立评分、`CUSUM + 块距` 作者切换点、32 步积分梯度（IG）句级归因，以及 Unicode 同形字符混淆审查（豁免 `Xτ`、`Δ¹C`、`km²` 等常规科研数学符号）。
3. **三种开箱即用形态**：**本地网页版（Web UI）**（拖拽上传论文/粘贴文本、在线阅读高亮并导出零外链离线 HTML 报告）、**智能体内置 MCP 工具服务端**（可直接接入各类支持 MCP 的科研写作 Agent）与 **命令行工具（CLI）**，兼容 `.pdf` / `.docx` / `.tex` / `.xml` / `.md` / `.txt`。

---

## Installation / 安装

Requires Python `3.10+` (CPU-only PyTorch is sufficient):

```bash
git clone https://github.com/chengqing198-lang/paper-ai-detector.git
cd paper-ai-detector
pip install -r requirements.txt
# Optional: editable install for console commands `paper-ai-detector` & `paper-ai-detector-mcp`
pip install -e .
```

> All frozen weights and calibration tables (`15` files, `1.47 MB`) are bundled under `artifacts/` and automatically verified via SHA-256 at startup.

---

## 1. Local Web UI / 本地网页版

Start the offline local server (binds to `127.0.0.1:8765`, zero remote assets, in-memory upload handling):

```bash
# Windows: double-click launch_web.bat, or run:
python -B -m paper_ai_detector serve --host 127.0.0.1 --port 8765

# macOS / Linux:
./launch_web.sh
```

Open **http://127.0.0.1:8765/** in your browser to upload a paper (`.pdf`, `.docx`, `.tex`, `.xml`, `.md`, `.txt`) or paste English text, pick a discipline (`EcoEnv`, `BioMed`, `PhysEng`, `CompAI`, `EarthHydro`, `EconSoc`) and localization window, inspect the interactive SVG risk profile & highlighted reader, and download a standalone offline HTML or JSON report.

Sample offline interactive HTML reports bundled in this repo:
- [examples/sample_report_hybrid_demo.html](examples/sample_report_hybrid_demo.html) — Known-source 40-sentence hybrid (sentences `1–20` synthetic, `21–40` human arXiv: flags `20/20` synthetic and `0/20` human at `min_reliable`).
- [examples/sample_report_paper7_v26.html](examples/sample_report_paper7_v26.html) — Full 234-sentence preprint PDF scan (`0/234` red sentences at the `1%` cutoff).

---

## 2. Agent MCP Tool Integration / 智能体 MCP 工具调用

`paper_ai_detector/mcp_server.py` implements a zero-dependency newline-delimited **JSON-RPC 2.0 Stdio MCP Server** (lazy-loads PyTorch on first tool call; cold handshake **< 80 ms**).

Add the following entry to your MCP client configuration (see [mcp_config.example.json](mcp_config.example.json); replace the paths with your local Python interpreter and clone path):

```json
{
  "mcpServers": {
    "paper_ai_detector": {
      "command": "python",
      "args": [
        "-B",
        "-u",
        "/absolute/path/to/paper-ai-detector/paper_ai_detector/mcp_server.py"
      ],
      "env": {
        "CUDA_VISIBLE_DEVICES": "",
        "PYTHONDONTWRITEBYTECODE": "1",
        "PYTHONUTF8": "1"
      }
    }
  }
}
```

### Exposed MCP Tools / 暴露的 4 个内置工具

| MCP Tool | Function / 功能说明 |
|---|---|
| `scan_paper_ai_risk` | Whole-paper `ProseShield v2.2` risk score, length-bin `1%/5%` cutoffs, rhythm profile, homoglyph audit, section scores, switch-point, Top-5 IG sentences, ranked flagged spans, and optional offline HTML/JSON export. |
| `localize_high_ai_segments` | Targeted rewrite localizer returning only flagged high-AI passages with 1-based sentence & paragraph ranges, excerpts, IG driving sentences, and deterministic prose-rhythm revision hints. |
| `compare_revision_ai_risk` | Before-vs-after revision verifier under identical settings: reports risk/coverage/rhythm deltas, `IMPROVED` / `MIXED` / `UNCHANGED` / `REGRESSED` verdict, and over-polishing warnings. |
| `batch_scan_papers` | Recursively scan a folder of manuscripts on CPU, ranked by structural risk, with optional `batch_summary.json` and per-paper offline HTML export. |

---

## 3. Command-Line Interface / 命令行用法

```bash
# Single manuscript scan with default minimum-reliable window (16 sents / stride 4)
python -B -m paper_ai_detector scan path/to/paper.pdf --discipline CompAI --window-mode min_reliable --json-out out/scan.json --html-out out/report.html

# Custom short window (e.g., 8 sentences, stride 2; statistical floor >= 4 sentences)
python -B -m paper_ai_detector scan path/to/draft.docx --window-sents 8 --stride 2 --html-out out/custom.html

# Recursive batch scan with offline HTML reports
python -B -m paper_ai_detector batch path/to/papers_dir --out-dir out/batch --window-mode fine --html

# Launch stdio MCP server via CLI subcommand
python -B -m paper_ai_detector mcp
```

---

## Window Calibration & Empirical Localization / 窗口校准与实测表现

Hard statistical calibration floor is **`4` sentences** (`< 4` sentences returns `INSUFFICIENT_LENGTH`). Evaluated on `90` CPU-benchmarked documents (`30` pre-2022 human STEM arXiv papers, `30` Cosmopedia synthetic textbook passages, `30` equal-length hybrids; whole-document ROC-AUC **`0.951`**, `0/30` human false positives at both cutoffs, hybrid switch-point MAE **`2.73` sentences**):

| Preset | Window / Stride | Frozen Cutoff Bin | Audited Paired AUC (`v2.2`) | Localization Sentence AUC | Precision / Recall @ 1% | Precision / Recall @ 5% | Human Coverage (1% / 5%) | CPU (s/paper) |
|---|---:|---|---:|---:|---|---|---:|---:|
| `floor` | `6 / 2` | `4–15` | `0.789` | `0.863` | `0.997 / 0.147` | `0.974 / 0.297` | `0.0% / 0.9%` | `0.156` |
| `fine` | `10 / 3` | `4–15` | `0.829` | `0.887` | `0.980 / 0.334` | `0.946 / 0.459` | `0.7% / 2.3%` | `0.119` |
| **`min_reliable` (default)** | **`16 / 4`** | **`16–31`** | **`0.847`** | **`0.901`** | **`0.996 / 0.246`** | **`0.918 / 0.435`** | **`0.0% / 3.1%`** | **`0.107`** |
| `section` | `24 / 6` | `16–31` | `0.862` | `0.903` | `0.969 / 0.337` | `0.924 / 0.544` | `0.0% / 1.5%` | `0.106` |

### Scope & Responsible Use / 使用边界与负责任声明
- Validated for **English** scientific and expository prose; PDF files require a selectable text layer (run OCR first on image-only scans).
- Whole-document probabilities and flagged window coverage quantify **structural cadence risk**, not literal "% AI-authored words" or standalone proof of academic misconduct. Always pair automated triage with domain-expert editorial judgment.

---

## Technical Source & Citation / 技术来源与引用

This tool packages the frozen **ProseShield v2.2** lexicon-blind detector, length-adaptive router, non-Anglophone-safe length-bin cutoffs, and hybrid switch-point localizer introduced in our preprint:

> **Preprint (`v2.6`)**: Wang, C. (2026). *How LLM writing differs from human writing: One-dimensional structural detection and the post-generative-AI shift in scientific prose* (Version v2.6). Zenodo. https://doi.org/10.5281/zenodo.24917410 (Latest version Concept DOI: https://doi.org/10.5281/zenodo.24832556)
>
> **Data & Replication Archive (`v1.4.0`)**: Wang, C. (2026). *Replication package for "How LLM writing differs from human writing: One-dimensional structural detection and the post-generative-AI shift in scientific prose"* (Version v1.4.0). Zenodo. https://doi.org/10.5281/zenodo.24918040 (Concept DOI: https://doi.org/10.5281/zenodo.24833680; Source: https://github.com/chengqing198-lang/scientific-prose-rhythm-replication)

```bibtex
@misc{wang2026proseshield,
  author       = {Wang, Chenchen},
  title        = {How LLM writing differs from human writing: One-dimensional structural detection and the post-generative-AI shift in scientific prose},
  year         = {2026},
  month        = dec,
  publisher    = {Zenodo},
  version      = {v2.6},
  doi          = {10.5281/zenodo.24917410},
  url          = {https://doi.org/10.5281/zenodo.24917410}
}
```

## License / 开源协议

Code in this repository is released under the [MIT License](LICENSE). Bundled model weights and calibration profiles originate from the companion CC-BY / open replication archive (`10.5281/zenodo.24918040`).
