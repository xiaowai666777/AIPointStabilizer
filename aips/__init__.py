"""AI Point Stabilizer V1.1 —— 本地优先的锁定点视频稳定工具。

包内分层：

- ``aips.guard``     离线守卫：任何外部依赖缺失时静默回落到 LOCAL_ONLY；
- ``aips.config``    三模式 provider 配置与设置持久化；
- ``aips.providers`` 可选增强链路（本地/云端 VLM），失败不影响主链路；
- ``aips.quality``   快速 / 均衡 / 强力 三档质量档案；
- ``aips.trackers``  第二批：CPU 框选区域跟踪插件（``aips_region``）；
- ``aips.pipeline``  第二批：跟踪 → 求解 → 平滑 → 渲染 → 预览的真实闭环；
- ``aips.api``       HTTP 接口层与四步简易 UI。

红线：
1. 默认 LOCAL_ONLY，不发起任何非回环网络请求；
2. 云端未显式授权时不得上传任何画面；
3. 任何增强链路失败都不得影响主链路（稳定处理本身不依赖大模型）；
4. 不修改 vendor/Stable-main 下的任何文件。
"""

__version__ = "1.1.0.b2"
__build__ = "batch2"
