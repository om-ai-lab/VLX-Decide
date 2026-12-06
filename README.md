<a name="top"></a>

<p align="center">
  <img src="assets/logo-small.png" alt="VLX logo" width="180">
</p>

<h1 align="center">VLX-Decide</h1>

<h3 align="center">A System One Model for Multimodal Agents across Digital and Physical Environments</h3>

<p align="center">
  English | <a href="README_zh.md">中文</a>
</p>

<p align="center">
  <a href="https://x.com/OmAI_lab">
    <img alt="X" src="https://img.shields.io/badge/%F0%9F%93%A3%20X-Follow%20%40OmAI_lab-000000?style=flat-square">
  </a>
  <a href="https://www.youtube.com/@OmAILab_global">
    <img alt="YouTube" src="https://img.shields.io/badge/YouTube-OmAI%20Lab%20Global-FF0000?logo=youtube&logoColor=white&style=flat-square">
  </a>
  <a href="https://discord.gg/SEVNjyXPef">
    <img alt="Discord" src="https://img.shields.io/badge/Discord-Join%20Community-5865F2?logo=discord&logoColor=white&style=flat-square">
  </a>
  <br>
  <a href="#roadmap">
    <img alt="Model Weights Coming Soon" src="https://img.shields.io/badge/%F0%9F%A4%97%20Models-Coming%20Soon-d97706?style=flat-square">
  </a>
  <a href="#roadmap">
    <img alt="Inference Code Coming Soon" src="https://img.shields.io/badge/%F0%9F%92%BB%20Inference%20Code-Coming%20Soon-64748b?style=flat-square">
  </a>
  <a href="#roadmap">
    <img alt="Interactive Demo Coming Soon" src="https://img.shields.io/badge/%F0%9F%9A%80%20Interactive%20Demo-Coming%20Soon-0d9488?style=flat-square">
  </a>
  <a href="https://platform.om-ai.com">
    <img alt="VLX Platform" src="https://img.shields.io/badge/VLX%20Platform-om--ai.com-2563eb?style=flat-square">
  </a>
</p>

<p align="center">
  <a href="#overview">Overview</a> &nbsp;·&nbsp;
  <a href="#highlights">Highlights</a> &nbsp;·&nbsp;
  <a href="#demos">Demos</a> &nbsp;·&nbsp;
  <a href="#interface">Decision Interface</a> &nbsp;·&nbsp;
  <a href="#architecture">Architecture</a> &nbsp;·&nbsp;
  <a href="#rsi">Self-Improvement</a> &nbsp;·&nbsp;
  <a href="#roadmap">Release Status</a> &nbsp;·&nbsp;
  <a href="#community">Community</a>
</p>

---

> [!NOTE]
> **Preview Repository — Models Coming Soon:** This repository currently hosts the official **VLX-Decide** technical overview, architecture introduction, and representative decision demos. Model checkpoints (`VLX-Decide-1.0` series), inference packages, and online platform demos are **coming soon**.

<a name="overview"></a>

## 🎯 Overview

Multimodal agents repeatedly make structured decisions across digital and physical worlds—routing requests, verifying safety or task progress, clicking the right GUI control, locating a referenced object, or picking the matching interval in a video.

Conventional vision–language models handle these tasks by generating free-form text, forcing downstream applications to parse answers with brittle rules and leaving them without reliable confidence estimates. **VLX-Decide** reframes these tasks as a unified **System One** decision interface: given multimodal context (`text`, `JSON`, `images`, or `video`), an instruction, and a supplied candidate set, it returns **a calibrated probability distribution over all candidates in a single forward pass**.

```text
# Conventional generative VLM
context + question  -->  autoregressive token decoding  -->  parse text & guess confidence

# VLX-Decide (System One)
context + typed question + candidates  -->  one forward pass  -->  calibrated probabilities over stable candidate IDs
```

Each candidate retains a stable identifier linked back to its original text, bounding box, GUI element, video interval, or trajectory—giving agents immediately executable outputs alongside trustworthy confidence scores.

<a name="highlights"></a>

## ✨ Highlights

- **⚡ Calibrated probabilities in one forward pass** — Scores up to 255 candidates without autoregressive text generation, eliminating formatting errors and cutting decision latency.
- **🧩 Unified typed decision interface** — Native support for multi-way selection (`choice`), binary verification (`noul`), and ordinal rating (`score`) over shared text, JSON, image, and video context.
- **📍 Grounded multimodal candidates** — Options and question subjects can directly reference bounding boxes, points, polygons, GUI targets, video timestamps/segments, trajectories, or inline media via `text`, `marks`, or `media` rendering.
- **🧠 Mixture of Readouts (MoR)** — Combines an answer-code readout with a candidate readout—a learned match between the question and each candidate's contextual representation—through a learned gate, improving accuracy on large option sets and candidate-order consistency.
- **📈 Autonomous self-improvement (RSI)** — Continuous closed-loop iteration from full evaluation and failure attribution to automated training and comparative validation.

<a name="demos"></a>

## 🧪 Representative Demos

The six real inference examples below showcase **VLX-Decide** across dense referential grounding, mobile GUI action selection, embodied free-space pointing, region-grounded anti-hallucination, multi-frame 3D spatial motion, and continuous robot trajectory planning—all under one unified forward-pass interface. *(Click any card to view the full-resolution figure.)*

<table align="center" width="100%" cellpadding="0" cellspacing="0" style="border-collapse:collapse">
  <tbody>
    <tr>
      <td width="50%" align="center" style="padding:4px">
        <a href="assets/demos/demo-01-referential-grounding-en.png"><img src="assets/demos/demo-01-referential-grounding-en.png" alt="Demo 01: Dense same-class referential grounding (9-way box choice)" width="100%" style="display:block"></a>
      </td>
      <td width="50%" align="center" style="padding:4px">
        <a href="assets/demos/demo-02-mobile-gui-action-en.png"><img src="assets/demos/demo-02-mobile-gui-action-en.png" alt="Demo 02: Mobile GUI next-step action selection (7-way tap point choice)" width="100%" style="display:block"></a>
      </td>
    </tr>
    <tr>
      <td width="50%" align="center" style="padding:4px">
        <a href="assets/demos/demo-03-spatial-pointing-en.png"><img src="assets/demos/demo-03-spatial-pointing-en.png" alt="Demo 03: Embodied free-space point selection inside outlined region" width="100%" style="display:block"></a>
      </td>
      <td width="50%" align="center" style="padding:4px">
        <a href="assets/demos/demo-04-region-verification-en.png"><img src="assets/demos/demo-04-region-verification-en.png" alt="Demo 04: Region-grounded anti-hallucination binary verification (noul)" width="100%" style="display:block"></a>
      </td>
    </tr>
    <tr>
      <td width="50%" align="center" style="padding:4px">
        <a href="assets/demos/demo-05-multiframe-motion-en.png"><img src="assets/demos/demo-05-multiframe-motion-en.png" alt="Demo 05: Multi-frame 3D spatial motion reasoning across two photos" width="100%" style="display:block"></a>
      </td>
      <td width="50%" align="center" style="padding:4px">
        <a href="assets/demos/demo-06-embodied-trajectory-en.png"><img src="assets/demos/demo-06-embodied-trajectory-en.png" alt="Demo 06: Embodied person-following trajectory selection from robot video" width="100%" style="display:block"></a>
      </td>
    </tr>
  </tbody>
</table>

### Structured Request & Real Output Payloads

Inspect the exact structured JSON requests and real VLX-Decide probability distributions corresponding to the six demo cards under [`examples/`](examples/README.md):

| Demo | Capability & Modality | Type | Real Prediction | Payload |
| --- | --- | --- | --- | --- |
| 01 · Dense Referential Grounding | Image (`marks`, 9 boxes) | `choice` | **`B`** (`99.6%`) | [`examples/01_referential_grounding.json`](examples/01_referential_grounding.json) |
| 02 · Mobile GUI Action | Screenshot + History (7 points) | `choice` | **`G`** (`100.0%`) | [`examples/02_mobile_gui_action.json`](examples/02_mobile_gui_action.json) |
| 03 · Embodied Free-Space Pointing | Image + Red Box (4 points) | `choice` | **`D`** (`100.0%`) | [`examples/03_spatial_pointing.json`](examples/03_spatial_pointing.json) |
| 04 · Region Anti-Hallucination | Image + Subject Box | `noul` | **`No`** (`99.0%`) | [`examples/04_region_verification.json`](examples/04_region_verification.json) |
| 05 · Multi-Frame 3D Motion | Two Real Photos | `choice` | **`B`** (`90.2%`) | [`examples/05_multiframe_motion.json`](examples/05_multiframe_motion.json) |
| 06 · Embodied Trajectory Plan | 13-Frame Video + Waypoints | `choice` | **`A`** (`99.2%`) | [`examples/06_embodied_trajectory.json`](examples/06_embodied_trajectory.json) |

<details>
<summary><b>Preview a real grounded request & single-pass response (Demo 01 · 9-way motorcycle grounding)</b></summary>

```json
{
  "images": ["street_motorcycles.jpg"],
  "coords": "norm1000",
  "questions": {
    "refer": {
      "type": "choice",
      "render": "marks",
      "instructions": "Pick the region that matches the description 'first motorcycle on the left'.",
      "criteria": {
        "A": { "region": { "image": 0, "bbox": [734, 243, 1000, 887] } },
        "B": { "region": { "image": 0, "bbox": [2, 311, 194, 861] } },
        "C": { "region": { "image": 0, "bbox": [486, 156, 550, 349] } },
        "D": { "region": { "image": 0, "bbox": [175, 245, 400, 800] } },
        "E": { "region": { "image": 0, "bbox": [725, 384, 1000, 922] } },
        "F": { "region": { "image": 0, "bbox": [320, 125, 397, 342] } },
        "G": { "region": { "image": 0, "bbox": [577, 387, 783, 925] } },
        "H": { "region": { "image": 0, "bbox": [342, 248, 666, 972] } },
        "I": { "region": { "image": 0, "bbox": [361, 358, 652, 983] } }
      }
    }
  }
}
```

```json
{
  "answers": {
    "refer": {
      "type": "choice",
      "choice": "B",
      "probabilities": { "A": 0.0, "B": 0.996, "C": 0.0, "D": 0.002, "E": 0.0, "F": 0.0, "G": 0.0, "H": 0.0, "I": 0.001 },
      "confidence": 0.996
    }
  }
}
```

</details>

<a name="interface"></a>

## 🧩 Unified Decision Interface

VLX-Decide separates the **observation context** from the **candidate domain**, allowing heterogeneous digital and physical agent operations to share one compact schema:

### Three Native Decision Types

| Type | Output Space | Typical Applications |
| --- | --- | --- |
| `choice` | Probability distribution over 1–255 named candidates (including optional rejection such as `"none"`) | Request/model routing, object & GUI selection, event interval retrieval, action/trajectory selection |
| `noul` | Calibrated binary probability `P(true)` | Content moderation, relevance gating, hallucination/constraint checks, task-completion verification |
| `score` | Distribution over 2–10 ordered levels + expected score | Satisfaction/quality grading, object counting ranges, risk severity, progress scoring |

### Three Grounded Candidate Renderings

- **`text`** — Encodes boxes/points on a normalized 0–1000 grid, video moments/intervals in seconds, or ordered trajectory waypoints without adding candidate-specific visual tokens.
- **`marks`** — Overlays labeled boxes, points, polygons, or paths directly on the referenced image or video frame so the option key visually anchors to the scene.
- **`media`** — Appends each candidate's own visual crop, frame, video clip, or overlay inline with its option entry for fine-grained appearance discrimination.

<a name="architecture"></a>

## 🧠 Architecture

<p align="center">
  <img src="assets/figures/vlx-decide-overview.png" alt="VLX-Decide architecture overview: Decision Inputs, One Forward Pass 4-stage pipeline with Mixture of Readouts, and Decision Outputs" width="96%">
  <br>
  <sub>VLX-Decide end-to-end architecture: one forward pass from multimodal decision inputs to calibrated probabilities and resolved candidate IDs.</sub>
</p>

VLX-Decide processes each decision request in four stages:

1. **Candidate Rendering (`Text` / `Marks` / `Media`)** — Serializes the multimodal context, typed instruction, and candidate set into a single prompt, assigning each candidate a single-token answer code while keeping a lossless mapping back to its original identifier.
2. **Shared Multimodal Encoder** — Interleaved visual and text tokens are processed by a hybrid vision–language backbone combining **bidirectional full-attention layers** (allowing candidates and instructions to attend to each other) with efficient **Gated DeltaNet** linear-attention layers.
3. **Mixture of Readouts (MoR)** — Scores each candidate with two readouts of the same backbone states and mixes them through a learned gate:
   - **Code Readout:** an FP32 linear readout associating the final prompt state with the answer code assigned to each candidate.
   - **Candidate Readout:** directly compares the final prompt state with each candidate's contextual token representation, with a **learned gate** (initialized at zero) controlling its contribution alongside the code readout.
4. **Calibrated Scoring & ID Resolution** — Masks unused codes, applies softmax over valid candidates only, and maps the calibrated distribution directly back to the caller's original candidate IDs, bounding boxes, UI targets, video spans, or action plans.

<a name="rsi"></a>

## 📈 Autonomous Self-Improvement (RSI)

To scale decision quality across diverse domains without manual trial-and-error, VLX-Decide is developed with an autonomous **Recursive Self-Improvement (RSI)** workflow: **Full Evaluation → Failure Attribution → Plan Design → Automated Training → Comparative Validation**, feeding validated findings directly into the next diagnostic cycle.

<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="assets/figures/rsi-curve-dark-en.png">
    <img src="assets/figures/rsi-curve-light-en.png" alt="VLX-Decide-1.0 (2B) Self-Improvement Trajectory on Decision Index public text: Baseline 35.3 to 64.5" width="94%">
  </picture>
  <br>
  <sub>Real autonomous self-improvement trajectory of <strong>VLX-Decide-1.0 (2B)</strong> on Decision Index public text (Baseline <strong>35.3</strong> → <strong>64.5</strong>). Each round runs plan design, automated training, and comparative validation.</sub>
</p>

<a name="roadmap"></a>

## 🚀 Release Status & Roadmap

VLX-Decide is planned as a family of multimodal decision models spanning edge-to-cloud parameter scales. Below is the current release status:

| Component | Details | Status |
| --- | --- | --- |
| Project Overview & Demo Showcase | Technical introduction, architecture overview, RSI trajectory, and protocol examples | **Released** *(this repository)* |
| **VLX-Decide-1.0 Models** | `2B` / `27B` checkpoints | **Coming Soon** |
| **Inference & Serving Runtime** | Local Python inference, `/v1/systemone` HTTP server, and deployment guides | **Coming Soon** |
| **Interactive Online Demo** | Hosted multimodal decision playground on [VLX Platform](https://platform.om-ai.com) | **Coming Soon** |
| **Technical Blog** | Detailed capability analysis, benchmarks, and case studies | **Coming Soon** |

### 📦 Repository Scope

This repository currently provides the official VLX-Decide overview, architecture materials, representative demo cards, and example decision payloads. **Model weights and inference packages are not yet hosted here and will be announced once released.** Stay tuned via this repository and the OmAI Lab community channels below.

Documentation corrections, broken-link reports, and demo feedback are welcome—see [CONTRIBUTING.md](CONTRIBUTING.md).

<a name="community"></a>

## 🤝 Community

Join the VLX community to follow **VLX-Decide** release announcements, connect with developers, and explore multimodal AI applications.

<table align="center">
  <thead>
    <tr>
      <th><div align="center">Official WeChat</div></th>
      <th><div align="center">Discord Community</div></th>
    </tr>
  </thead>
  <tbody>
    <tr>
      <td align="center">
        <img src="assets/WeChat.png" alt="VLX official WeChat QR code" width="220">
      </td>
      <td align="center">
        <a href="https://discord.gg/SEVNjyXPef">
          <img src="assets/Discord.png" alt="VLX Discord community QR code" width="220">
        </a>
      </td>
    </tr>
  </tbody>
</table>

For technical support, partnerships, and community inquiries, contact us at **[marketing@hzlh.com](mailto:marketing@hzlh.com)**.

<a name="lineage"></a>

## 🌱 Technology Lineage

**VLX-Decide** extends OmAI Lab's multimodal foundation line—spanning open-vocabulary perception, reinforcement learning, fine-grained grounding, streaming video understanding, embodied navigation, and agentic video reasoning:

[OmDet](https://github.com/om-ai-lab/OmDet) · [VLM-R1](https://github.com/om-ai-lab/VLM-R1) · [VLM-FO1](https://github.com/om-ai-lab/VLM-FO1) · [VLX-Seek](https://github.com/om-ai-lab/VLX-Seek) · [VLX-Flow](https://github.com/om-ai-lab/VLX-Flow) · [VLX-Go](https://github.com/om-ai-lab/VLX-Go) · [VLX-VR](https://github.com/om-ai-lab/VLX-VR)

## 📄 License

This project and the upcoming VLX-Decide models are licensed under the [OmAI Model License v1.0](LICENSE) (non-commercial research and evaluation permitted regardless of annual revenue; commercial use permitted below US$10,000,000 annual revenue). See [LICENSE](LICENSE) for full terms.

<p align="center">
  <a href="#top">↑ Back to top</a>
</p>
