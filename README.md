# AI Point Stabilizer (AIPS)

本地优先的**锁定点 / 框选区域视频稳定**工具：在素材里点一个点或框一块区域，把它在整段视频中稳住，并给出稳定前后的抖动量化对比。

默认全流程本地 CPU 跑完，不联网；大模型只作为可选增强，任何增强失败都不影响稳定处理本身。

当前版本：`1.1.0.b2`

## 核心能力

| 能力 | 说明 |
| --- | --- |
| 锁定点 / 框选区域 | 支持单点锁定与矩形区域特征跟踪（区域锚点） |
| 三模式 | `LOCAL_ONLY`（默认，零外网）/ `LOCAL_VLM`（本地模型增强）/ `CLOUD_VLM`（云端，需显式授权） |
| 三档质量 | `fast` / `balanced` / `strong`，对应不同的平滑窗、最大缩放与居中策略 |
| 四步 UI | 导入 → 点选/框选 → 运行 → 预览导出 |
| 质量控制器 | 七级策略（继续 / 亚像素校正 / 重配关键帧 / 短暂遮挡 / 重定位 / 切备用跟踪器 / 标记失败） |
| 精校与恢复 | 置信度低的帧自动精校，跟踪丢失后可重定位恢复 |
| 直通保护 | 源片本身已足够稳时不做补偿，避免「稳定化反而更抖」的负收益 |
| 抖动量化 | 前后对比、稳定分、画面跳变处计数 |

## 快速开始

环境要求：**Python 3.11**；不需要 torch / CUDA（纯 CPU 亦可运行）。

```powershell
cd D:\AIPointStabilizer

# 1. 建虚拟环境
py -3.11 -m venv .venv311

# 2. 安装底座（vendor 内已内嵌，MIT）
.venv311\Scripts\python.exe -m pip install -i https://mirrors.aliyun.com/pypi/simple -e "vendor\Stable-main[video,server]"

# 3. 自检
.venv311\Scripts\python.exe -X utf8 scripts\start_aips.py --check

# 4. 启动（默认只绑 127.0.0.1:7860）
.venv311\Scripts\python.exe -X utf8 scripts\start_aips.py
```

或直接双击 `scripts\start_aips.bat`。端口占用时会自动从 7860 往后探测可用端口。

## 测试

```powershell
# 后端 + 流水线验收：31 项断言（约 65~70s）
.venv311\Scripts\python.exe -X utf8 tests\test_aips_accept.py

# 前端全链路：真实 Edge headless + CDP，16 项断言
.venv311\Scripts\python.exe -X utf8 tests\ui_cdp_check.py

# 冒烟
.venv311\Scripts\python.exe -X utf8 scripts\smoke_test.py
```

## 关键配置（环境变量）

| 变量 | 默认 | 作用 |
| --- | --- | --- |
| `AIPS_STABLE_PASS` | `auto` | 源片已稳则直通；`on` 强制直通，`off` 始终补偿 |
| `AIPS_STABLE_PASS_JITTER` | `0.3` | 直通抖动阈值（px），越小越倾向补偿 |
| `AIPS_TARGET_SMOOTH_S` | `auto` | 目标路径平滑窗；`0` 关闭 |
| `AIPS_STABILIZE_STRENGTH` | `1.0` | 补偿强度混合系数 |

## 目录结构

```
aips/            核心包：api / pipeline / config / guard / providers / quality / trackers / ui
backend/         后端骨架（main / config / api）
app/             应用服务层
frontend/        前端静态资源
scripts/         启动、自检、冒烟脚本
tests/           验收与前端全链路测试
docs/            交付说明与设计文档
config/          运行时设置
vendor/Stable-main/   内嵌底座（MIT，只读，禁止修改）
```

## 红线

1. 默认 `LOCAL_ONLY`，不发起任何非回环网络请求；
2. 云端未显式授权时不上传任何画面；
3. 增强链路失败不得影响主链路；
4. 不修改 `vendor/Stable-main` 下的任何文件。

## 文档

- [V1.1 第一批交付说明](docs/V1.1-第一批-交付说明.md)
- [启动与冒烟验证](docs/启动与冒烟验证.md)
- [本地优先硬约束与三模式](docs/本地优先硬约束与三模式.md)

## 第三方与许可

`vendor/Stable-main` 为 MIT 许可。其跟踪器插件许可各异（如 cotracker3 为 CC-BY-NC-4.0、tapir 为 Apache-2.0），默认仅启用 MIT 的 CPU 跟踪器。
