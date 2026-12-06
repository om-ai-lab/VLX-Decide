# VLX-Decide Real Demo Payloads

English | [中文](#中文说明)

These JSON files record the structured requests and real **VLX-Decide** probability outputs corresponding to the six demo cards on the main README.

| File | Capability & Modality | Question Type | Predicted Choice |
| --- | --- | --- | --- |
| [`01_referential_grounding.json`](01_referential_grounding.json) | Dense same-class referential grounding (9 boxes) | `choice` | `B` (`99.6%`) |
| [`02_mobile_gui_action.json`](02_mobile_gui_action.json) | Mobile GUI next-step tap target (7 points) | `choice` | `G` (`100.0%`) |
| [`03_spatial_pointing.json`](03_spatial_pointing.json) | Embodied free-space pointing inside red box (4 points) | `choice` | `D` (`100.0%`) |
| [`04_region_verification.json`](04_region_verification.json) | Region-grounded anti-hallucination check | `noul` | `No` (`99.0%`) |
| [`05_multiframe_motion.json`](05_multiframe_motion.json) | Two-frame 3D spatial motion reasoning | `choice` | `B` (`90.2%`) |
| [`06_embodied_trajectory.json`](06_embodied_trajectory.json) | Continuous robot video + metric waypoint planning | `choice` | `A` (`99.2%`) |

---

## 中文说明

本目录提供与首页 6 张真实案例卡片一一对应的结构化 JSON 请求与 **VLX-Decide** 实测校准概率输出，覆盖密集目标指代、手机 GUI 点击、具身空位点选、局部抗幻觉核验、跨帧 3D 位移判断与机器人轨迹规划。
