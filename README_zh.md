<a name="top"></a>

<p align="center">
  <img src="assets/logo-small.png" alt="VLX logo" width="180">
</p>

<h1 align="center">VLX-Decide</h1>

<h3 align="center">面向数字与物理环境多模态智能体的 System One 决策模型</h3>

<p align="center">
  <a href="README.md">English</a> | 中文
</p>

<p align="center">
  <a href="https://x.com/OmAI_lab">
    <img alt="X" src="https://img.shields.io/badge/%F0%9F%93%A3%20X-%E5%85%B3%E6%B3%A8%20%40OmAI_lab-000000?style=flat-square">
  </a>
  <a href="https://www.youtube.com/@OmAILab_global">
    <img alt="YouTube" src="https://img.shields.io/badge/YouTube-OmAI%20Lab%20Global-FF0000?logo=youtube&logoColor=white&style=flat-square">
  </a>
  <a href="https://discord.gg/SEVNjyXPef">
    <img alt="Discord" src="https://img.shields.io/badge/Discord-Join%20Community-5865F2?logo=discord&logoColor=white&style=flat-square">
  </a>
  <br>
  <a href="#roadmap">
    <img alt="模型权重即将发布" src="https://img.shields.io/badge/%F0%9F%A4%97%20Models-Coming%20Soon-d97706?style=flat-square">
  </a>
  <a href="#roadmap">
    <img alt="推理代码即将发布" src="https://img.shields.io/badge/%F0%9F%92%BB%20Inference%20Code-Coming%20Soon-64748b?style=flat-square">
  </a>
  <a href="#roadmap">
    <img alt="在线体验即将上线" src="https://img.shields.io/badge/%F0%9F%9A%80%20Interactive%20Demo-Coming%20Soon-0d9488?style=flat-square">
  </a>
  <a href="https://platform.om-ai.com">
    <img alt="VLX 平台" src="https://img.shields.io/badge/VLX%20%E5%B9%B3%E5%8F%B0-om--ai.com-2563eb?style=flat-square">
  </a>
</p>

<p align="center">
  <a href="#overview">项目概览</a> &nbsp;·&nbsp;
  <a href="#highlights">核心亮点</a> &nbsp;·&nbsp;
  <a href="#demos">场景示例</a> &nbsp;·&nbsp;
  <a href="#interface">决策接口</a> &nbsp;·&nbsp;
  <a href="#architecture">模型架构</a> &nbsp;·&nbsp;
  <a href="#rsi">自迭代演进</a> &nbsp;·&nbsp;
  <a href="#roadmap">发布状态</a> &nbsp;·&nbsp;
  <a href="#community">社区</a>
</p>

---

> [!NOTE]
> **预发布预览仓库 · 模型 Coming Soon**：本仓库目前用于展示 **VLX-Decide** 的官方技术概览、架构设计、自迭代轨迹与代表性决策示例。`VLX-Decide-1.0` 系列模型权重、推理部署包与线上交互体验均在准备中（**Coming Soon**）。

<a name="overview"></a>

## 🎯 项目概览

无论是在数字界面还是物理环境中，多模态智能体都需要高频做出结构化决策——例如工单与模型路由、风险与任务进度核验、定位应点击的 GUI 控件、找出画面中被指代的目标区域，或在视频中选出事件发生的片段。

传统视觉语言模型通常以自回归生成自由文本的方式作答，下游系统不得不依赖脆弱的正则或文本解析来提取选项，且难以获得可靠的置信度分布。**VLX-Decide** 将上述任务统一为面向智能体的 **System One 决策接口**：输入多模态上下文（文本、JSON、图像或视频）、任务指令以及候选集合，模型在**单次前向传播内直接输出所有候选选项的校准概率分布**。

```text
# 传统生成式 VLM
多模态上下文 + 问题  -->  自回归逐 token 解码  -->  文本解析与置信度猜测

# VLX-Decide（System One 决策模型）
多模态上下文 + 结构化问题 + 候选集合  -->  单次前向传播  -->  映射回稳定候选 ID 的校准概率分布
```

每个候选项都保留与原始文本、目标框、GUI 控件、视频区间或轨迹绑定的稳定 ID，让智能体可以直接执行决策，并依据校准概率执行门控、复检或安全拒答。

<a name="highlights"></a>

## ✨ 核心亮点

- **⚡ 单次前向输出校准概率** — 无需自回归文本解码，单次前向即可同时为最多 255 个候选项打分，消除格式解析错误并显著降低推理延迟。
- **🧩 统一三大决策原语** — 原生支持多路选择（`choice`）、二元核验（`noul`）与有序等级打分（`score`），可在同一状态上下文上批量评估多个问题。
- **📍 原生多模态锚定候选（Grounded Options）** — 选项或提问对象可直接指向图像框/点/多边形、GUI 控件、视频时刻/片段、轨迹或独立媒体裁剪，支持 `text`、`marks`、`media` 三种呈现方式。
- **🧠 混合决策架构（Mixture of Readouts, MoR）** — 在双向全注意力语义表示之上，通过候选门控融合选项编码分支与候选内容分支，显著增强多候选区分力与选项顺序一致性。
- **📈 自主自迭代演进（RSI）** — 构建“全量评测 → 缺陷归因 → 方案设计 → 自动训练 → 对照验证”闭环，持续驱动决策能力稳步提升。

<a name="demos"></a>

## 🧪 真实场景示例

以下六组均来自 **VLX-Decide** 真实推理结果，展示模型如何在同一套单次前向接口下统一处理密集同类目标指代、手机 GUI 下一步点击、具身空间空位点选、局部区域抗幻觉核验、跨帧 3D 空间位移与连续视频轨迹规划。*（点击任意卡片可查看高清原图。）*

<table align="center" width="100%" cellpadding="0" cellspacing="0" style="border-collapse:collapse">
  <tbody>
    <tr>
      <td width="50%" align="center" style="padding:4px">
        <a href="assets/demos/demo-01-referential-grounding-zh.png"><img src="assets/demos/demo-01-referential-grounding-zh.png" alt="示例 01：密集同类目标指代框选（9 选 choice）" width="100%" style="display:block"></a>
      </td>
      <td width="50%" align="center" style="padding:4px">
        <a href="assets/demos/demo-02-mobile-gui-action-zh.png"><img src="assets/demos/demo-02-mobile-gui-action-zh.png" alt="示例 02：手机端 GUI 下一步点击决策（7 选 choice）" width="100%" style="display:block"></a>
      </td>
    </tr>
    <tr>
      <td width="50%" align="center" style="padding:4px">
        <a href="assets/demos/demo-03-spatial-pointing-zh.png"><img src="assets/demos/demo-03-spatial-pointing-zh.png" alt="示例 03：具身空间约束空位点选（4 选 choice）" width="100%" style="display:block"></a>
      </td>
      <td width="50%" align="center" style="padding:4px">
        <a href="assets/demos/demo-04-region-verification-zh.png"><img src="assets/demos/demo-04-region-verification-zh.png" alt="示例 04：拥挤场景局部区域抗幻觉核验（noul）" width="100%" style="display:block"></a>
      </td>
    </tr>
    <tr>
      <td width="50%" align="center" style="padding:4px">
        <a href="assets/demos/demo-05-multiframe-motion-zh.png"><img src="assets/demos/demo-05-multiframe-motion-zh.png" alt="示例 05：跨帧真实场景 3D 空间位移判断（双图 choice）" width="100%" style="display:block"></a>
      </td>
      <td width="50%" align="center" style="padding:4px">
        <a href="assets/demos/demo-06-embodied-trajectory-zh.png"><img src="assets/demos/demo-06-embodied-trajectory-zh.png" alt="示例 06：具身机器人跟踪轨迹规划选择（视频 + 轨迹 choice）" width="100%" style="display:block"></a>
      </td>
    </tr>
  </tbody>
</table>

### 真实请求与实测输出协议样例

六张示例卡片对应的结构化 JSON 请求与实测概率分布存放在 [`examples/`](examples/README.md) 目录中：

| 示例 | 能力与模态 | 题型 | 实测预测 | 协议文件 |
| --- | --- | --- | --- | --- |
| 01 · 密集同类目标指代框选 | 图像（`marks`，9 框） | `choice` | **`B`**（`99.6%`） | [`examples/01_referential_grounding.json`](examples/01_referential_grounding.json) |
| 02 · 手机端 GUI 下一步点击 | 截图 + 历史步骤（7 点） | `choice` | **`G`**（`100.0%`） | [`examples/02_mobile_gui_action.json`](examples/02_mobile_gui_action.json) |
| 03 · 具身空间约束空位点选 | 图像 + 红框约束（4 点） | `choice` | **`D`**（`100.0%`） | [`examples/03_spatial_pointing.json`](examples/03_spatial_pointing.json) |
| 04 · 局部区域抗幻觉核验 | 图像 + 目标框 | `noul` | **`No`**（`99.0%`） | [`examples/04_region_verification.json`](examples/04_region_verification.json) |
| 05 · 跨帧 3D 空间位移判断 | 双帧实拍对比 | `choice` | **`B`**（`90.2%`） | [`examples/05_multiframe_motion.json`](examples/05_multiframe_motion.json) |
| 06 · 具身机器人轨迹规划选择 | 13 帧视频 + 米制路点 | `choice` | **`A`**（`99.2%`） | [`examples/06_embodied_trajectory.json`](examples/06_embodied_trajectory.json) |

<details>
<summary><b>展开查看真实协议样例（示例 01：9 选密集摩托车指代）</b></summary>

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

## 🧩 统一决策接口

VLX-Decide 将**观测上下文**与**候选空间**解耦，使数字智能体与物理具身智能体的异构决策任务共享同一套简洁协议：

### 三种原生决策题型

| 题型 | 输出空间 | 典型应用场景 |
| --- | --- | --- |
| `choice` | 1–255 个具名候选的校准概率分布（可含 `"none"` 拒答项） | 工单与模型路由、目标与 GUI 控件选择、视频片段检索、动作与轨迹决策 |
| `noul` | 校准二元概率 `P(true)` | 内容审核、相关性门控、约束/幻觉核验、任务完成状态判断 |
| `score` | 2–10 级有序分布 + 期望得分 | 满意度/质量评级、目标数量区间评估、风险等级与任务进度打分 |

### 三种多模态候选呈现方式

- **`text`**：以归一化 0–1000 坐标、视频秒级时间戳或轨迹路点序列描述候选，不增加候选级视觉 token 开销。
- **`marks`**：将候选框、关键点、多边形或路径直接绘制并标注选项 ID 到目标图像或视频帧上，实现直观的视觉锚定。
- **`media`**：在选项列表中直接内联各候选的局部裁剪图、关键帧、视频片段或独立对比图像，强化细粒度外观区分能力。

<a name="architecture"></a>

## 🧠 模型架构

<p align="center">
  <img src="assets/figures/vlx-decide-overview.png" alt="VLX-Decide 模型架构总览：多模态决策输入、单次前向四阶段管线（含混合决策架构 MoR）与结构化决策输出" width="96%">
  <br>
  <sub>VLX-Decide 端到端架构：从多模态决策输入出发，经单次前向传播直接得到校准概率与可回溯的候选 ID。</sub>
</p>

VLX-Decide 通过四个阶段完成单次前向决策：

1. **候选渲染（Candidate Rendering：`Text` / `Marks` / `Media`）**：将多模态状态、结构化指令与候选集合统一渲染为单条输入序列，为每个候选分配单 token 选项编码，并保持与原始几何/媒体的无损 ID 映射。
2. **共享多模态编码器（Shared Multimodal Encoder）**：视觉与文本交错 token 进入混合主干网络，融合**双向全注意力层**（让问题与所有候选项充分交互）与高效 **Gated DeltaNet** 线性注意力层。
3. **混合决策架构（Mixture of Readouts, MoR）**：复用同一遍主干特征，并行融合两条决策路径：
   - **选项编码分支（Code Readout）**：FP32 线性分类头，基于序列末位状态对所有有效选项编码打分。
   - **候选内容分支（Candidate Readout）**：将末位状态与各候选自身上下文表示进行匹配，通过**候选门控**与选项编码分数融合，在保持稳定起点的同时引入候选内容直连判别。
4. **校准归一化与 ID 回溯（Calibrated Scoring & ID Resolution）**：屏蔽未使用的选项槽位，仅在有效候选项上执行 softmax 归一化，将校准概率直接映射回原始候选 ID、边界框、GUI 控件、时间区间或行动方案。

<a name="rsi"></a>

## 📈 自迭代演进（RSI）

为在多领域决策任务上实现持续稳定的能力提升，VLX-Decide 引入自主**递归自迭代（RSI）**研发闭环：**全量评测 → 缺陷归因 → 方案设计 → 自动训练 → 对照验证**，并将复检结论持续回流到下一轮诊断与优化中。

<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="assets/figures/rsi-curve-dark-zh.png">
    <img src="assets/figures/rsi-curve-light-zh.png" alt="VLX-Decide-1.0 (2B) 自迭代轨迹：DI public index (text) 从基线 35.3 持续提升至 64.5" width="94%">
  </picture>
  <br>
  <sub><strong>VLX-Decide-1.0 (2B)</strong> 在 Decision Index（text public）上的真实自迭代演进轨迹：从基线 <strong>35.3</strong> 持续提升至 <strong>64.5</strong>。每轮包含方案设计、自动训练与对照验证。</sub>
</p>

<a name="roadmap"></a>

## 🚀 发布状态与路线图

VLX-Decide 规划覆盖从端侧到云端的多尺寸多模态决策模型家族，当前各模块开放进度如下：

| 模块 | 说明 | 当前状态 |
| --- | --- | --- |
| 项目主页与场景示例 | 官方技术介绍、架构总览、RSI 演进轨迹与协议样例 | **已发布** *（本仓库）* |
| **VLX-Decide-1.0 系列模型** | `2B` / `27B` 模型权重 | **Coming Soon** |
| **推理与服务部署代码** | 本地 Python 推理、`/v1/systemone` HTTP 服务与部署文档 | **Coming Soon** |
| **线上交互体验** | 托管于 [VLX 平台](https://platform.om-ai.com) 的多模态决策在线体验 | **Coming Soon** |
| **技术博客** | 详细能力拆解、基准对比与更多真实案例 | **Coming Soon** |

### 📦 仓库范围说明

本仓库现阶段提供 VLX-Decide 的官方项目介绍、架构素材、场景示例与协议样例。**模型权重下载与本地推理部署包即将推出（Coming Soon）**，敬请关注本仓库更新及下方 OmAI Lab 官方社群通知。

欢迎提交文档勘误、失效链接反馈与场景建议，详见 [CONTRIBUTING.md](CONTRIBUTING.md)。

<a name="community"></a>

## 🤝 社区

加入 VLX 官方社区，第一时间获取 **VLX-Decide** 模型发布通知，与开发者交流多模态智能体应用实践。

<table align="center">
  <thead>
    <tr>
      <th><div align="center">官方微信</div></th>
      <th><div align="center">Discord 社区</div></th>
    </tr>
  </thead>
  <tbody>
    <tr>
      <td align="center">
        <img src="assets/WeChat.png" alt="VLX 官方微信二维码" width="220">
      </td>
      <td align="center">
        <a href="https://discord.gg/SEVNjyXPef">
          <img src="assets/Discord.png" alt="VLX Discord 社区二维码" width="220">
        </a>
      </td>
    </tr>
  </tbody>
</table>

如需技术支持、商务合作或社区咨询，请联系：**[marketing@hzlh.com](mailto:marketing@hzlh.com)**

<a name="lineage"></a>

## 🌱 技术谱系

**VLX-Decide** 承接并拓展 OmAI Lab 在开放词表感知、多模态强化学习、细粒度定位、实时流式视频理解、具身导航与智能体视频推理方向的长期积累：

[OmDet](https://github.com/om-ai-lab/OmDet) · [VLM-R1](https://github.com/om-ai-lab/VLM-R1) · [VLM-FO1](https://github.com/om-ai-lab/VLM-FO1) · [VLX-Seek](https://github.com/om-ai-lab/VLX-Seek) · [VLX-Flow](https://github.com/om-ai-lab/VLX-Flow) · [VLX-Go](https://github.com/om-ai-lab/VLX-Go) · [VLX-VR](https://github.com/om-ai-lab/VLX-VR)

## 📄 开源协议

本项目及后续发布的 VLX-Decide 模型遵循 [OmAI Model License v1.0](LICENSE)（非商业研究与评估不受年营收限制；年营收低于 1,000 万美元的实体可免费用于商业用途）。完整条款请参见 [LICENSE](LICENSE)。

<p align="center">
  <a href="#top">↑ 返回顶部</a>
</p>
