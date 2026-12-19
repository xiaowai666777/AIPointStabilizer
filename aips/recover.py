"""恢复引擎：目标重新出现后，把坐标从「早就丢了」重新接上。

四条路径按优先级依次尝试，任何一条不可用都不会抛错，只记录原因并降级，
最终对外报告**实际跑了哪条路径**、每种路径给出多少内点：

============  ==================================================  ==========
优先级        路径                                                可用条件
============  ==================================================  ==========
1             ALIKED + LightGlue（深度学习局部特征）                torch + kornia/lightglue
2             SIFT（尺度不变特征，CPU 首选）                        cv2.SIFT_create
3             ORB（快，纹理充足时够用）                             cv2.ORB_create
4             BootsTAPIR（稠密点跟踪，需 torch）                     torch + 底座 tapir 插件
============  ==================================================  ==========

本机（纯 CPU、无 torch）的确定性行为：路径 1 与 4 记录为 ``available=False``
并给出原因，路径 2 实际执行，路径 3 作为交叉验证/兜底。这一点会写进报告，
不允许出现「报告说用了 ALIKED 实际没跑」的情况。
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Callable, Sequence

import numpy as np

from aips.quality.metrics import ProxyGeometry, patch_at


@dataclass
class RecoveryAttempt:
    """单条恢复路径的尝试记录。"""

    name: str
    available: bool
    ok: bool
    inliers: int = 0
    matches: int = 0
    score: float = 0.0
    shift: tuple[float, float] | None = None
    note: str = ""

    def as_dict(self) -> dict[str, Any]:
        return {
            "name": self.name,
            "available": bool(self.available),
            "ok": bool(self.ok),
            "inliers": int(self.inliers),
            "matches": int(self.matches),
            "score": round(float(self.score), 4),
            "shift": None if self.shift is None else [round(item, 3) for item in self.shift],
            "note": self.note,
        }


@dataclass
class RecoverResult:
    """恢复结果。``ok=False`` 时 ``center`` 为 ``None``，由控制器决定后续等级。"""

    ok: bool
    center: np.ndarray | None = None
    path: str = "none"
    score: float = 0.0
    reason: str = ""
    attempts: list[RecoveryAttempt] = field(default_factory=list)

    def as_dict(self) -> dict[str, Any]:
        return {
            "ok": self.ok,
            "path": self.path,
            "score": round(float(self.score), 4),
            "reason": self.reason,
            "attempts": [item.as_dict() for item in self.attempts],
        }


class RecoverEngine:
    """重定位/重匹配引擎，四条路径的可用性在构造时探测一次。"""

    def __init__(
        self,
        geometry: ProxyGeometry,
        gray: Callable[[int], np.ndarray],
        options: dict[str, Any] | None = None,
        video: Any | None = None,
    ) -> None:
        import cv2

        self.cv2 = cv2
        self.geometry = geometry
        self.gray = gray
        self.video = video
        opts = dict(options or {})
        self.max_features = int(opts.get("max_features", 2000))
        self.min_inliers = int(opts.get("min_inliers", 12))
        self.min_score = float(opts.get("min_score", 0.28))
        self.ratio = float(opts.get("ratio", 0.75))
        self.allow_tapir = bool(opts.get("allow_tapir", True))
        self._sift = cv2.SIFT_create(nfeatures=self.max_features) if hasattr(cv2, "SIFT_create") else None
        self._orb = cv2.ORB_create(nfeatures=self.max_features) if hasattr(cv2, "ORB_create") else None
        self._deep = _probe_deep_stack()
        self._tapir = _probe_tapir() if self.allow_tapir else {
            "available": False,
            "reason": "调用方关闭了 BootsTAPIR 路径",
        }
        self.path_counts: dict[str, int] = {}
        self.calls = 0
        self.successes = 0

    # -- 验证 ------------------------------------------------------------
    def _verify(self, image: np.ndarray, center: np.ndarray, patch: np.ndarray) -> float:
        if patch is None:
            return 0.0
        if image.shape[0] < patch.shape[0] or image.shape[1] < patch.shape[1]:
            return 0.0
        window, _ = patch_at(image, center, max(patch.shape[0], patch.shape[1]) // 2)
        if window is None:
            return 0.0
        if window.shape[:2] != patch.shape[:2]:
            window = self.cv2.resize(window, (patch.shape[1], patch.shape[0]))
        surface = self.cv2.matchTemplate(
            np.ascontiguousarray(window), patch, self.cv2.TM_CCOEFF_NORMED
        )
        if not surface.size:
            return 0.0
        return float(max(0.0, min(1.0, float(surface[0, 0]))))

    # -- 路径 1：ALIKED + LightGlue --------------------------------------
    def _try_deep(self, window: np.ndarray, template: np.ndarray, origin: np.ndarray) -> RecoveryAttempt:
        if not self._deep["available"]:
            return RecoveryAttempt(
                name="aliked+lightglue", available=False, ok=False, note=self._deep["reason"]
            )
        try:  # pragma: no cover - 本机无 torch，仅在具备依赖的环境执行
            shift, inliers, matches = _run_aliked_lightglue(
                self.cv2, template, window, self._deep, self.ratio
            )
        except Exception as exc:  # noqa: BLE001 - 深度路径失败即降级
            return RecoveryAttempt(
                name="aliked+lightglue", available=True, ok=False, note=f"执行失败：{exc}"
            )
        if shift is None:
            return RecoveryAttempt(
                name="aliked+lightglue",
                available=True,
                ok=False,
                matches=matches,
                note="匹配不足，未形成有效位移",
            )
        center = origin + np.array(
            [template.shape[1] * 0.5, template.shape[0] * 0.5], dtype=np.float64
        ) + shift
        score = self._verify(window, center - origin, template)
        return RecoveryAttempt(
            name="aliked+lightglue",
            available=True,
            ok=inliers >= self.min_inliers,
            inliers=inliers,
            matches=matches,
            score=score,
            shift=(float(shift[0]), float(shift[1])),
            note="ALIKED 描述子 + LightGlue 匹配 + RANSAC",
        )

    # -- 路径 2/3：SIFT / ORB --------------------------------------------
    def _try_sparse(
        self,
        name: str,
        detector: Any,
        norm: int,
        window: np.ndarray,
        template: np.ndarray,
        origin: np.ndarray,
        ratio: float,
    ) -> RecoveryAttempt:
        if detector is None:
            return RecoveryAttempt(name=name, available=False, ok=False, note=f"cv2 未提供 {name.upper()}")
        cv2 = self.cv2
        try:
            kp_t, des_t = detector.detectAndCompute(cv2.cvtColor(template, cv2.COLOR_GRAY2BGR), None)
            kp_w, des_w = detector.detectAndCompute(cv2.cvtColor(window, cv2.COLOR_GRAY2BGR), None)
        except cv2.error as exc:
            return RecoveryAttempt(name=name, available=True, ok=False, note=f"特征提取失败：{exc}")
        if des_t is None or des_w is None or len(kp_t) < 6 or len(kp_w) < 6:
            return RecoveryAttempt(
                name=name,
                available=True,
                ok=False,
                note=f"特征过少（参考 {0 if des_t is None else len(kp_t)} / 当前 {0 if des_w is None else len(kp_w)}）",
            )
        matcher = cv2.BFMatcher(norm)
        try:
            raw = matcher.knnMatch(des_t, des_w, k=2)
        except cv2.error as exc:
            return RecoveryAttempt(name=name, available=True, ok=False, note=f"匹配失败：{exc}")
        good = [
            pair[0]
            for pair in raw
            if len(pair) == 2 and pair[0].distance < ratio * max(1e-6, pair[1].distance)
        ]
        if len(good) < 6:
            return RecoveryAttempt(
                name=name,
                available=True,
                ok=False,
                matches=len(good),
                note=f"比值筛选后仅 {len(good)} 对匹配",
            )
        src = np.float32([kp_t[item.queryIdx].pt for item in good])
        dst = np.float32([kp_w[item.trainIdx].pt for item in good])
        matrix, inliers = cv2.estimateAffinePartial2D(
            src, dst, method=cv2.RANSAC, ransacReprojThreshold=3.0, maxIters=3000, confidence=0.995
        )
        if matrix is None:
            return RecoveryAttempt(
                name=name, available=True, ok=False, matches=len(good), note="RANSAC 未收敛"
            )
        inlier_count = int(inliers.sum()) if inliers is not None else 0
        anchor = np.array([template.shape[1] * 0.5, template.shape[0] * 0.5, 1.0], dtype=np.float64)
        mapped = matrix @ anchor
        center = origin + np.asarray(mapped[:2], dtype=np.float64)
        score = self._verify(window, center - origin, template)
        shift = (float(center[0] - origin[0] - template.shape[1] * 0.5),
                 float(center[1] - origin[1] - template.shape[0] * 0.5))
        return RecoveryAttempt(
            name=name,
            available=True,
            ok=inlier_count >= self.min_inliers and score >= self.min_score,
            inliers=inlier_count,
            matches=len(good),
            score=score,
            shift=shift,
            note=f"比值筛选 {len(good)} 对，RANSAC 内点 {inlier_count} 个",
        )

    # -- 路径 4：BootsTAPIR ----------------------------------------------
    def _try_tapir(
        self, frame: int, ref_frame: int, ref_center: np.ndarray, expect: np.ndarray
    ) -> RecoveryAttempt:
        if not self._tapir["available"]:
            return RecoveryAttempt(
                name="bootstapir", available=False, ok=False, note=self._tapir["reason"]
            )
        if self.video is None:  # pragma: no cover - 需要视频源
            return RecoveryAttempt(
                name="bootstapir", available=True, ok=False, note="未提供视频源，无法做稠密重跟踪"
            )
        try:  # pragma: no cover - 本机无 torch
            from stable.core.types import Query
            from stable.trackers.registry import registry as tracker_registry

            tracker = tracker_registry.create("tapir", device="cpu", prepare=True, options=None)
            scale = self.geometry.scale
            result = tracker.track(
                self.video,
                [Query(frame=int(ref_frame), x=float(ref_center[0] / scale), y=float(ref_center[1] / scale))],
                (min(int(ref_frame), int(frame)), max(int(ref_frame), int(frame)) + 1),
                direction="fwd",
            )
            point = result.points[0, int(frame)]
            if not np.all(np.isfinite(point)):
                return RecoveryAttempt(
                    name="bootstapir", available=True, ok=False, note="TAPIR 在该帧无有效输出"
                )
            center = np.asarray(point, dtype=np.float64) * scale
            score = self._verify(self.gray(int(frame)), center, self.gray(int(ref_frame)))
            return RecoveryAttempt(
                name="bootstapir",
                available=True,
                ok=score >= self.min_score,
                score=score,
                shift=(float(center[0] - ref_center[0]), float(center[1] - ref_center[1])),
                note="经底座 tapir 插件做稠密重跟踪",
            )
        except Exception as exc:  # noqa: BLE001
            return RecoveryAttempt(
                name="bootstapir", available=True, ok=False, note=f"执行失败：{exc}"
            )

    # -- 主入口 ----------------------------------------------------------
    def recover(
        self,
        frame: int,
        ref_frame: int,
        ref_center: Sequence[float],
        expect_center: Sequence[float] | None = None,
        size: Sequence[float] | None = None,
    ) -> RecoverResult:
        """把 ``ref_frame`` 上的 ``ref_center`` 重新定位到 ``frame``。"""
        self.calls += 1
        frame = int(frame)
        ref_frame = int(ref_frame)
        center_ref = np.asarray(ref_center, dtype=np.float64)
        expect = np.asarray(
            expect_center if expect_center is not None else ref_center, dtype=np.float64
        )
        half = _region_half(size)
        template, ref_origin = patch_at(self.gray(ref_frame), center_ref, half)
        if template is None:
            return RecoverResult(ok=False, reason="参考帧区域无效，无法建立重定位模板")

        search_half = int(max(half * 3.0, half + 20))
        window, origin = patch_at(self.gray(frame), expect, search_half)
        if window is None:
            return RecoverResult(ok=False, reason="当前帧搜索窗越界，无法重定位")

        attempts: list[RecoveryAttempt] = []
        attempts.append(self._try_deep(window, template, origin))
        attempts.append(
            self._try_sparse(
                "sift", self._sift, self.cv2.NORM_L2, window, template, origin, self.ratio
            )
        )
        attempts.append(
            self._try_sparse(
                "orb", self._orb, self.cv2.NORM_HAMMING, window, template, origin, 0.78
            )
        )
        attempts.append(self._try_tapir(frame, ref_frame, center_ref, expect))

        usable = [item for item in attempts if item.available and item.ok and item.shift is not None]
        if not usable:
            reasons = "；".join(
                f"{item.name}: {'不可用 - ' if not item.available else '失败 - '}{item.note or '无有效结果'}"
                for item in attempts
            )
            return RecoverResult(ok=False, reason=reasons, attempts=attempts)

        best = max(usable, key=lambda item: (item.inliers, item.score))
        # 位移以参考模板左上角为基准，换算回窗口内坐标后再加窗口原点
        shift = np.array(best.shift, dtype=np.float64)
        center = origin + np.array(
            [template.shape[1] * 0.5, template.shape[0] * 0.5], dtype=np.float64
        ) + shift
        final_score = self._verify(self.gray(frame), center, template)
        self.path_counts[best.name] = self.path_counts.get(best.name, 0) + 1
        self.successes += 1
        return RecoverResult(
            ok=True,
            center=center,
            path=best.name,
            score=final_score,
            reason=f"内点 {best.inliers} 个",
            attempts=attempts,
        )

    def summary(self) -> dict[str, Any]:
        return {
            "calls": int(self.calls),
            "successes": int(self.successes),
            "paths": dict(self.path_counts),
            "deep_stack": dict(self._deep),
            "tapir": dict(self._tapir),
            "sift_available": self._sift is not None,
            "orb_available": self._orb is not None,
        }


def _region_half(size: Sequence[float] | None) -> int:
    if size is not None:
        values = [float(v) for v in np.asarray(size, dtype=np.float64).reshape(-1) if np.isfinite(v)]
        if values:
            return int(max(10, min(80, max(values) * 0.5 + 6)))
    return 24


def _probe_deep_stack() -> dict[str, Any]:
    """探测 ALIKED + LightGlue 是否可用；不可用时给出明确原因。"""
    missing: list[str] = []
    for module in ("torch", "kornia"):
        try:
            __import__(module)
        except Exception:  # noqa: BLE001 - 缺依赖就是缺依赖
            missing.append(module)
    lightglue_ok = False
    for module in ("lightglue", "kornia.feature"):
        try:
            __import__(module)
            lightglue_ok = True
            break
        except Exception:  # noqa: BLE001
            continue
    if missing or not lightglue_ok:
        detail = []
        if missing:
            detail.append("缺少 " + "、".join(missing))
        if not lightglue_ok:
            detail.append("缺少 lightglue/kornia.feature")
        return {
            "available": False,
            "reason": "ALIKED+LightGlue 不可用（" + "，".join(detail) + "），已降级到 SIFT/ORB",
        }
    return {"available": True, "reason": "ALIKED+LightGlue 可用"}


def _probe_tapir() -> dict[str, Any]:
    """探测 BootsTAPIR：需要 torch 且底座注册表里有 tapir 插件。"""
    try:
        __import__("torch")
    except Exception:  # noqa: BLE001
        return {"available": False, "reason": "BootsTAPIR 不可用（缺少 torch），已跳过该路径"}
    try:  # pragma: no cover - 需要 torch
        from stable.trackers.registry import registry as tracker_registry

        tracker_registry.discover()
        plugin = tracker_registry.get("tapir")
        if plugin is None:
            return {"available": False, "reason": "底座注册表缺少 tapir 插件"}
        if not plugin.is_available():
            reason = getattr(plugin, "unavailable_reason", lambda: "依赖缺失")()
            return {"available": False, "reason": f"tapir 插件不可用（{reason}）"}
        return {"available": True, "reason": "tapir 插件可用"}
    except Exception as exc:  # noqa: BLE001
        return {"available": False, "reason": f"探测 tapir 失败（{exc}）"}


def _run_aliked_lightglue(
    cv2: Any, template: np.ndarray, window: np.ndarray, probe: dict[str, Any], ratio: float
) -> tuple[np.ndarray | None, int, int]:  # pragma: no cover - 依赖可选深度栈
    """ALIKED 提特征 + LightGlue 匹配 + RANSAC 求平移（仅在依赖齐全时执行）。"""
    import torch  # noqa: F401

    try:
        from kornia.feature import ALIKED, LightGlueMatcher
    except Exception:  # noqa: BLE001
        from lightglue import ALIKED, LightGlue  # type: ignore[no-redef]

        return _run_aliked_lightglue_lightglue(cv2, template, window, ratio)

    aliked = ALIKED(max_num_keypoints=2048).eval()
    matcher = LightGlueMatcher("aliked").eval()
    with torch.no_grad():
        feat_t = aliked(torch.from_numpy(template)[None, None].float() / 255.0)
        feat_w = aliked(torch.from_numpy(window)[None, None].float() / 255.0)
        distances, indices = matcher(
            feat_t["descriptors"][0], feat_w["descriptors"][0], feat_t["keypoints"][0], feat_w["keypoints"][0]
        )
    pairs = [
        (int(indices[0][i]), int(indices[1][i]))
        for i in range(indices.shape[1])
        if float(distances[i]) < 1.0
    ]
    if len(pairs) < 6:
        return None, 0, len(pairs)
    src = np.float32([feat_t["keypoints"][0][i].tolist() for i, _ in pairs])
    dst = np.float32([feat_w["keypoints"][0][j].tolist() for _, j in pairs])
    matrix, inliers = cv2.estimateAffinePartial2D(
        src, dst, method=cv2.RANSAC, ransacReprojThreshold=3.0
    )
    if matrix is None:
        return None, 0, len(pairs)
    anchor = np.array([template.shape[1] * 0.5, template.shape[0] * 0.5, 1.0])
    mapped = matrix @ anchor
    shift = np.asarray(mapped[:2], dtype=np.float64) - anchor[:2]
    count = int(inliers.sum()) if inliers is not None else 0
    return shift, count, len(pairs)


def _run_aliked_lightglue_lightglue(
    cv2: Any, template: np.ndarray, window: np.ndarray, ratio: float
) -> tuple[np.ndarray | None, int, int]:  # pragma: no cover - 依赖可选深度栈
    """lightglue 官方包分支（kornia 缺失时的备选实现）。"""
    import torch
    from lightglue import ALIKED as LG_ALIKED
    from lightglue import LightGlue
    from lightglue.utils import numpy_image_to_torch

    extractor = LG_ALIKED(max_num_keypoints=2048).eval()
    matcher = LightGlue(features="aliked").eval()
    img_t = numpy_image_to_torch(np.repeat(template[:, :, None], 3, axis=2))
    img_w = numpy_image_to_torch(np.repeat(window[:, :, None], 3, axis=2))
    with torch.no_grad():
        out = matcher({"image0": extractor.extract(img_t), "image1": extractor.extract(img_w)})
    kp_t = out["keypoints0"].numpy()
    kp_w = out["keypoints1"].numpy()
    matches = out["matches"].numpy()
    if len(matches) < 6:
        return None, 0, len(matches)
    src = np.float32([kp_t[i] for i, _ in matches])
    dst = np.float32([kp_w[j] for _, j in matches])
    matrix, inliers = cv2.estimateAffinePartial2D(
        src, dst, method=cv2.RANSAC, ransacReprojThreshold=3.0
    )
    if matrix is None:
        return None, 0, len(matches)
    anchor = np.array([template.shape[1] * 0.5, template.shape[0] * 0.5, 1.0])
    mapped = matrix @ anchor
    shift = np.asarray(mapped[:2], dtype=np.float64) - anchor[:2]
    count = int(inliers.sum()) if inliers is not None else 0
    return shift, count, len(matches)


__all__ = ["RecoverEngine", "RecoverResult", "RecoveryAttempt"]
