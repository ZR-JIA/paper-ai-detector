# HoloCadence-1D & ProseShield · Paper AI Detector v2.0.0 / 科研论文一维结构 AI 检测与小波混合切片定位工具

<p align="center">
  <img src="assets/cover_banner_v2.png" alt="HoloCadence-1D & ProseShield Paper AI Detector v2.0.0 — 126-Year Stylistic Velocity Jump (dψ1/dt) & Symbolic-Spectral Wavelet Architecture" width="100%">
</p>

<p align="center">
  <em><strong>Repository Cover (<a href="assets/cover_banner_v2.pdf">Vector PDF</a>):</strong> (Left) 126-year first-order stylistic derivative <code>dψ₁/dt</code> across <code>1,065,777</code> papers (<code>1900–2026</code>, <code>29,444</code> journal × genre × modality fixed-effect cells) revealing 123 years of <code>±2σ</code> pre-LLM stationarity shattered by the <code>+0.050 SD/yr</code> (<code>z = 6.3, p = 3e−10</code>) post-2023 velocity jump; (Right) <code>HoloCadence-1D v3.0</code> content-lexicon-blind symbolic-spectral &amp; Haar wavelet hybrid localizer (<a href="assets/cover_architecture.pdf">Architecture Vector PDF</a> · <a href="assets/cover_architecture.png">High-Res PNG</a>).</em>
</p>

[![Release](https://img.shields.io/badge/Release-v2.0.0-1F3A73)](https://github.com/chengqing198-lang/paper-ai-detector/releases)
[![Preprint DOI](https://img.shields.io/badge/Preprint_v2.6_DOI-10.5281%2Fzenodo.24917410-0B5394)](https://doi.org/10.5281/zenodo.24917410)
[![Concept DOI](https://img.shields.io/badge/Preprint_Latest-10.5281%2Fzenodo.24832556-1F6F8B)](https://doi.org/10.5281/zenodo.24832556)
[![Replication Archive](https://img.shields.io/badge/Replication_v1.4.0-10.5281%2Fzenodo.24918040-C85A17)](https://doi.org/10.5281/zenodo.24918040)
[![License: MIT](https://img.shields.io/badge/License-MIT-4B5563)](LICENSE)

---

## What's New in v2.0.0 / v2.0.0 核心升级

**English** — `paper-ai-detector v2.0.0` upgrades `v1.0.0` (`ProseShield v2.2`) into a **Tri-Generation Offline CPU Diagnostic Suite** anchored by **`HoloCadence-1D v3.0`** as the **undisputed primary flagship engine** (`~0.12 s/paper` on CPU, `2.2 MB` total verified artifacts, **zero `scikit-learn` or `pickle` runtime dependencies**):

1. **`HoloCadence-1D v3.0` (`--engine v30`, Default Flagship — 100% Open-Class Content-Lexicon Blind)**:
   - Maps every token to a **`|Σ| = 48` stem-erased syntactic-prosodic symbol alphabet** paired with **12 pure intra-sentence cadence channels** (**zero** open-class content nouns, **zero** content verbs, **zero** adjectives, **zero** RLHF buzzword bags). Replacing open-class content words with RLHF buzzwords of matching length/morphology yields **exact `0.0` score drift**!
   - Combines **C1–C3 manuscript sanitization** (stripping `Acknowledgments`, `Funding`, `Data Availability`, `Author Contributions`, `Competing Interests`, `Ethics`, and `Declaration of Generative AI` boilerplate sections; repairing PDF 2-column line-wrap hyphenation; equalizing Harvard `(Smith et al., 2020)` and Vancouver `[1–5]` citations) with **split-conformal genre thresholds** (`Empirical_Research`, `Review_Survey`, `ClinicalTrial_MetaAnalysis`, `BriefLetter_Communication`, `Perspective_Thematic`), cutting pre-2021 compiled 2-column arXiv PDF false positives from **`54.86%` (`v2.2`) → `5.56%` (`v2.3 OOF`) → `2.08%` (`0.69%` at the 1% cutoff)**!
   - Integrates **rFFT spectral density + multi-scale Haar wavelet (`s = 2, 4`) changepoint flux** and sliding-window Nyquist-48 localizers to catch **buzzword-scrubbed single-section (25%) and two-section (50%) human–LLM hybrid manuscripts** (`56.00%` recall at `5%` pre-LLM FPR vs `6.50%` in `v2.2` and `4.38%` in `v2.3` — an **`8.6×` to `12.8×` improvement**).
   - **Native End-to-End 15-Channel 32-Step Integrated Gradients**: Explains `HoloCadence-1D v3.0` predictions directly through `HoloCadenceV30Net`'s own 12 pure cadence channels + 3 sub-sentence symbolic clause phases (`clause_opening_phase`, `clause_body_phase`, `sentence_tail_closure_phase`), completely decoupled from legacy `v2.2` word-list features.
2. **Optional Mountable Lexical Bag-of-Words Add-on (`--lexical-addon` & `--custom-lexicon`, Off by Default)**:
   - Core structural scoring remains **100% content-lexicon blind by default**. When explicitly mounted (`--lexical-addon`, Web UI checkbox, or MCP `"lexical_addon": true`), attaches a 3-tier surface lexicon audit (**Tier-1 Post-2023 RLHF Excess Words**, **Tier-2 Formulaic EAP / Phrasebank Templates**, **Tier-3 User-Supplied Custom `.txt`/`.json` Word Bag**) and classifies manuscripts into a **2×2 Structure-vs-Lexicon Diagnostic Quadrant** (`OVERT_UNSCRUBBED_AI_PATTERN`, `STEALTH_LEXICON_SCRUBBED_AI_PATTERN`, `FORMULAIC_PHRASEBANK_HUMAN_PATTERN`, `HUMAN_CONSISTENT_BOTH`).
3. **Zero-Pickle `ProseShield v2.3` (`--engine v23`) & Bit-Exact Legacy `ProseShield v2.2` (`--engine v22`)**:
   - Bundles the `106,571`-paper debiased `v2.3` 250-tree GBDT calibrator as a dependency-free JSON evaluator (`proshield_v23_100k_calibrator.json`, `< 1e-15` parity vs `scikit-learn`) and preserves bit-identical `v2.2` backward reproducibility (`0.7989975984226928` on `examples/sample_parity.txt`).

**中文说明** — `paper-ai-detector v2.0.0` 将初代 `ProseShield v2.2` 全面升级为以 **`HoloCadence-1D v3.0`** 为**默认主引擎**的三代纯 CPU 离线检测与分段定位套件（无需联网、无需 GPU、零 `scikit-learn`/`pickle` 运行时依赖，启动自动校验全部 `17` 项内置权重与校准表 SHA-256）：
1. **默认主引擎 `HoloCadence-1D v3.0`（`--engine v30`，100% 开放词类词盲）**：采用 `|Σ|=48` 词干擦除句法-韵律符号瓶颈与 12 维纯句法节奏通道（**零名词表、零动词表、零 AI 高频词袋**），结合 **C1–C3 清洗管线**（自动剥离致谢/基金/数据可用性/作者贡献/利益冲突/AI 声明等套话章节、修复双栏 PDF 断词连字符、拉平 Harvard 与 Vancouver 引用格式）与 **5 大体裁分位数共形校准**，将 2021 年前 arXiv 双栏编译 PDF 假阳性率从 `54.86%` 降至 **`2.08%`**（`1%` 档仅 **`0.69%`**），同时依靠 **Haar 小波多尺度变点通量**在“零 AI 高频词”全文局部润色混合稿（25%/50% 章节拼接）上实现 **`56.00%`** 召回率（较 `v2.2`/`v2.3` 提升 **`8.6×–12.8×`**），并配备 **原生 15 通道（12 纯节奏通道 + 3 句内子句相位）32 步积分梯度归因**。
2. **可额外挂载的词袋检测插件（`--lexical-addon` 与 `--custom-lexicon`，默认关闭）**：默认不挂载以保持核心打分绝对词盲；按需挂载后可同步审查 **Tier-1 RLHF 过剩词袋**（`delve`/`pivotal`/`tapestry` 等）、**Tier-2 学术套话短语库**与 **Tier-3 用户自定义 `.txt`/`.json` 词袋文件**，输出 **2×2「一维结构 × 表层词袋」四象限诊断**（精准区分“未洗词直出 AI”、“洗词隐身 AI”、“非母语/传统学术句库人类写作”与“双维度人类一致”）。
3. **三代同包可复现**：内置 `106,571` 篇去偏校准的纯 JSON 树版 `ProseShield v2.3`（`--engine v23`）与位级精确兼容 `v1.0.0` 的 `ProseShield v2.2`（`--engine v22`），每次扫描同时在 `generation_scores` 中返回三代完整指标。

---

## Architecture & Strict Apple-to-Apple 5-Fold Out-of-Fold (`OOF`) Arena Benchmark / 模型架构与严格五折跨刊同场评测

<p align="center">
  <img src="assets/cover_architecture.png" alt="HoloCadence-1D v3.0 Full Symbolic-Spectral & Haar Wavelet Architecture Diagram" width="92%">
</p>

<p align="center">
  <img src="assets/benchmark_century_1m.png" alt="1,065,777-Paper Century Manifold (1900–2026), Quasi-Causal ITS Velocity Breaks, Strict OOF Same-Arena Showdown, and N^-0.51 Scaling Law" width="92%">
</p>

<p align="center">
  <em>Full standalone figures: <a href="assets/cover_architecture.pdf"><code>cover_architecture.pdf</code></a> (Architecture) &amp; <a href="assets/benchmark_century_1m.pdf"><code>benchmark_century_1m.pdf</code></a> (4-panel Century Manifold, Quasi-Causal ITS Breaks, Same-Arena OOF Showdown, and <code>N⁻⁰·⁵¹</code> Precision Scaling).</em>
</p>

All three generations were evaluated on **strict 5-fold out-of-journal holdouts** across `N = 23,987` same-arena manuscripts drawn from our `106,571`-paper debiased full-text & multi-LLM calibration corpus and contextualized against `1,065,777` historical articles (`1900–2026`, `12,833` journals, `29,444` `journal × genre × modality` fixed-effect cells):

| Evaluation Arena (Strict 5-Fold Out-of-Journal OOF) | Cohort Size | `ProseShield v2.2` | `ProseShield v2.3` (True OOF) | **`HoloCadence-1D v3.0` (Flagship OOF)** |
|---|---:|---:|---:|---:|
| **Arena A1 · Pre-2021 2-Column Compiled arXiv PDF FPR (5% / 1% tier)** | `144` PDFs | `54.86% / 38.03%` | `5.56% / 4.23%` | **`2.08% / 0.69%`** |
| **Arena A2 · Pre-LLM (`≤2022`) Full-Text JATS Specificity (1% tier FPR)** | `9,211` papers | `0.69%` | `1.15%` | **`0.85%`** (`0.50%` Empirical, `0.58%` Review) |
| **Arena B · Strict Zero-Buzzword (`llm_hits = 0`) 5-Family Stealth LLM (AUROC / PR-AUC)** | `7,383` docs | `0.9061 / 0.9287` | `0.9532 / 0.9782` | **`0.9697 / 0.9875`** |
| **Arena C1 · Zero-Buzzword Full-Text Hybrids (All 25% + 50% Splices: AUROC / Recall@5%FPR)** | `800` vs `9,211` | `0.5350 / 6.50%` | `0.4071 / 4.38%` | **`0.8509 / 56.00%` (`8.6×–12.8×`)** |
| **Arena C2 · Hard 25% Single-Section Full-Text Polish (AUROC / Recall@5%FPR)** | `400` vs `9,211` | `0.6403 / 8.75%` | `0.3716 / 5.50%` | **`0.8352 / 53.00%`** |
| **Arena C3 · 50% Two-Section Full-Text Splice (AUROC / Recall@5%FPR)** | `400` vs `9,211` | `0.4297 / 4.25%` | `0.4426 / 3.25%` | **`0.8666 / 59.00%`** |
| **Arena D1 · Wild Post-2023 AI-Disclosed (Disclosure Stripped) vs Pre-LLM Full Texts (AUROC)** | `191` vs `9,211` | `0.6518` | `0.9330` | **`0.8872`** (`65.45%` flagged) |
| **Arena D2 · Wild Post-2023 AI-Disclosed vs Explicit No-AI Declared Post-2023 (AUROC)** | `191` vs `25` | `0.5661` | `0.4739` | **`0.5464`** |

### Nyquist Sentence-Budget Law for Syntactic Author Fingerprinting / 句法指纹奈奎斯特边界 (`W ≥ 24–50`)

`HoloCadence-1D v3.0` projects an orthogonal 24-D syntactic author-group embedding `z_author` (`W_reg ⊥ W_auth`). Across `36` disjoint pre-LLM research-group profiles, cross-topic lexicon-blind verification obeys a strict **Nyquist sentence-budget threshold**:
- **`W = 8` sentences (short abstracts)**: Verification AUROC = **`0.6029`** (insufficient multi-sentence prosodic cycles).
- **`W = 24` sentences (extended section)**: Verification AUROC = **`0.8450`**.
- **`W = 50` sentences (full-text horizon)**: Verification AUROC = **`0.9080`**.

To prevent misuse on short abstracts, `paper-ai-detector v2.0.0` strictly enforces `nyquist_fingerprint_eligible = (n_sents >= 24)` and returns `syntactic_fingerprint_z_author = null` whenever `n_sents < 24`.

---

## Installation / 安装

Requires Python `3.10+` (CPU-only PyTorch; **no `scikit-learn` or GPU required**):

```bash
git clone https://github.com/chengqing198-lang/paper-ai-detector.git
cd paper-ai-detector
pip install -r requirements.txt
# Optional: editable install for console commands `paper-ai-detector` & `paper-ai-detector-mcp`
pip install -e .
```

> All `17` frozen weights, JSON GBDT trees, and conformal calibration tables (`2.2 MB`) live under `artifacts/` and pass SHA-256 verification (`ARTIFACTS_SHA256.json`) at startup.

---

## 1. Local Web UI / 本地网页版

Launch the offline local dashboard (`127.0.0.1:8765`, zero external requests, in-memory upload handling):

```bash
# Windows: double-click launch_web.bat, or run:
python -B -m paper_ai_detector serve --host 127.0.0.1 --port 8765

# macOS / Linux:
./launch_web.sh
```

Open **http://127.0.0.1:8765/** to upload `.pdf`, `.docx`, `.xml`, `.tex`, `.md`, or `.txt` files (or paste text), choose **Engine** (`v30` Flagship / `v30_fusion` / `v23` / `v22`), **Genre** (`Auto-Detect` or any of the 5 canonical genres), **Discipline**, **Window Preset**, and optionally toggle **Mount Lexical Bag-of-Words Add-on**.

Bundled v2.0.0 interactive HTML reports:
- [examples/sample_report_hybrid_demo.html](examples/sample_report_hybrid_demo.html) — Known-source 40-sentence hybrid (`1–20` synthetic, `21–40` human arXiv): `HoloCadence-1D v3.0` raises `Hybrid Section Splice Alert` and its native Haar wavelet localizer pinpoints the exact switch boundary **`after_sentence = 20`** (`0` sentence error).
- [examples/sample_report_paper7_v26.html](examples/sample_report_paper7_v26.html) — Full preprint manuscript scan (`HUMAN_CONSISTENT`, `0.0%` red sentences at the `1%` cutoff, boilerplate back-matter automatically stripped).

---

## 2. Command-Line Interface & Mountable Lexical Add-on / 命令行与可挂载词袋插件

```bash
# 1. Default flagship scan (HoloCadence-1D v3.0, 100% content-lexicon blind, auto-detected genre)
python -B -m paper_ai_detector scan path/to/paper.pdf --json-out out/scan.json --html-out out/report.html

# 2. Mount the optional Lexical Bag-of-Words Add-on (Tier-1 RLHF buzzwords + Tier-2 EAP templates + 2x2 quadrant)
python -B -m paper_ai_detector scan path/to/paper.pdf --lexical-addon --html-out out/report_with_lexicon.html

# 3. Mount a custom user word/phrase bag (.txt one phrase per line, or .json list/object)
python -B -m paper_ai_detector scan path/to/draft.docx --custom-lexicon path/to/my_watchlist.txt --json-out out/custom_lex.json

# 4. Explicit genre or historical engine selection (v30 / v30_fusion / v23 / v22)
python -B -m paper_ai_detector scan path/to/review.pdf --engine v30 --genre Review_Survey --discipline EcoEnv
python -B -m paper_ai_detector scan examples/sample_parity.txt --engine v22

# 5. Recursive batch folder scan with CSV/JSON summary and per-paper offline HTML reports
python -B -m paper_ai_detector batch path/to/manuscripts_dir --out-dir out/batch --lexical-addon --html
```

---

## 3. Agent MCP Tool Integration / 智能体 MCP 工具服务端

`paper_ai_detector/mcp_server.py` provides a zero-dependency newline-delimited **JSON-RPC 2.0 Stdio MCP Server** (`serverInfo.version = "2.0.0"`, cold handshake `< 80 ms`). Configure your MCP client (see [mcp_config.example.json](mcp_config.example.json)):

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

All 4 MCP tools (`scan_paper_ai_risk`, `localize_high_ai_segments`, `compare_revision_ai_risk`, `batch_scan_papers`) accept `engine_mode` (`"v30"` default, `"v30_fusion"`, `"v23"`, `"v22"`), `genre` (`"auto"` default or explicit genre), `lexical_addon` (`false` default), and `custom_lexicon_path`, returning `generation_scores`, `hybrid_splice_alert`, native 15-channel `integrated_gradients_top5`, Haar wavelet `switch_points_summary`, and `lexical_addon`.

---

## Responsible Use & Scope / 使用边界与负责任声明

- Validated for **English** scientific prose (`≥ 4` narrative sentences for risk triage; `≥ 24` narrative sentences required for `z_author` syntactic fingerprinting). PDF files require a selectable text layer.
- Structural cadence probabilities and wavelet splice alerts serve as **quantitative editorial triage signals**, never as standalone proof of authorship misconduct. Always combine automated diagnostics with transparent editorial review.

---

## Citation & License / 引用与开源协议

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

Released under the [MIT License](LICENSE). Companion replication archive: https://doi.org/10.5281/zenodo.24918040.
