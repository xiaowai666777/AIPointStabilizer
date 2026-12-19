"""重定位器：强力档在异常/遮挡区间的全局找回。

链路
----
1. 首选 ALIKED + LightGlue（CNN 特征，弱纹理/大位移更稳）——需要 ONNX 权重，
   缺失时自动降级；
2. 降级 SIFT（有专利但 OpenCV 已内置）；
3. 再降级 ORB（数量多但弱纹理易失败）。

三者的输出统一为：把「基准帧上的参考点」映射到「当前帧」的坐标 + 内点数 + 方法名。
质量控制器只在 ``relocalize`` 级被触发时才调用本模块，因此允许几十毫秒开销。
"""
from __future__ import annotations

from typing import Any

import numpy as np

try:  # OpenCV 必备
    import cv2  # type: ignore
except Exception:  # noqa: BLE001
    cv2 = None  # type: ignore


def _gray(img: np.ndarray) -> np.ndarray:
    if img.ndim == 2:
        return img
    return cv2.cvtColor(img, cv2.COLOR_BGR2GRAY) if cv2 is not None else img[..., :3].mean(axis=2).astype(np.uint8)


def _crop(img: np.ndarray, center: tuple[float, float], size: float) -> tuple[np.ndarray, tuple[int, int], tuple[int, int]] | None:
    h, w = img.shape[:2]
    half = int(round(size / 2))
    x0 = int(round(center[0])) - half
    y0 = int(round(center[1])) - half
    x1 = int(round(center[0])) + half
    y1 = int(round(center[1])) + half
    if x0 < 0 or y0 < 0 or x1 > w or y1 > h or x1 - x0 < 12 or y1 - y0 < 12:
        return None
    return img[y0:y1, x0:x1], (x0, y0), (x1, y1)


def _affine_from_pairs(src: np.ndarray, dst: np.ndarray, min_inliers: int) -> dict[str, Any]:
    mat, inliers = cv2.estimateAffinePartial2D(src, dst, method=cv2.RANSAC, ransacReprojThreshold=3.0)
    if mat is None or inliers is None:
        return {"ok": False, "reason": "RANSAC 未得到一致变换"}
    n_in = int(np.count_nonzero(inliers))
    if n_in < min_inliers:
        return {"ok": False, "reason": f"内点 {n_in} < {min_inliers}"}
    return {"ok": True, "matrix": mat.astype(np.float64), "inliers": n_in, "pairs": int(len(src))}


def _match_sift(ref: np.ndarray, cur: np.ndarray, *, ratio: float = 0.75, min_inliers: int = 6) -> dict[str, Any]:
    sift = cv2.SIFT_create(nfeatures=1200)
    k1, d1 = sift.detectAndCompute(ref, None)
    k2, d2 = sift.detectAndCompute(cur, None)
    if d1 is None or d2 is None or len(k1) < 6 or len(k2) < 6:
        return {"ok": False, "reason": f"特征点不足 (ref={0 if d1 is None else len(k1)}, cur={0 if d2 is None else len(k2)})"}
    matcher = cv2.BFMatcher(cv2.NORM_L2, crossCheck=False)
    knn = matcher.knnMatch(d1, d2, k=2)
    good = [m for m, n in knn if m.distance < ratio * n.distance]
    if len(good) < min_inliers:
        return {"ok": False, "reason": f"匹配不足 ({len(good)})"}
    src = np.float32([k1[m.queryIdx].pt for m in good])
    dst = np.float32([k2[m.trainIdx].pt for m in good])
    return _affine_from_pairs(src, dst, min_inliers)


def _match_orb(ref: np.ndarray, cur: np.ndarray, *, min_inliers: int = 8) -> dict[str, Any]:
    orb = cv2.ORB_create(nfeatures=2000, fastThreshold=8)
    k1, d1 = orb.detectAndCompute(ref, None)
    k2, d2 = orb.detectAndCompute(cur, None)
    if d1 is None or d2 is None or len(k1) < 8 or len(k2) < 8:
        return {"ok": False, "reason": "ORB 特征不足"}
    matcher = cv2.BFMatcher(cv2.NORM_HAMMING, crossCheck=True)
    matches = sorted(matcher.match(d1, d2), key=lambda m: m.distance)[:200]
    if len(matches) < min_inliers:
        return {"ok": False, "reason": f"ORB 匹配不足 ({len(matches)})"}
    src = np.float32([k1[m.queryIdx].pt for m in matches])
    dst = np.float32([k2[m.trainIdx].pt for m in matches])
    return _affine_from_pairs(src, dst, min_inliers)


def aliked_lightglue_status() -> dict[str, Any]:
    """ALIKED+LightGlue 可用性（依赖 onnxruntime + 权重）。"""
    from backend import config
    from backend.core import model_manager

    state = model_manager.describe(next(s for s in model_manager.SPECS if s.name == "aliked_lightglue"))
    try:
        import onnxruntime  # noqa: F401

        rt = True
        rt_ver = getattr(onnxruntime, "__version__", None)
    except Exception:  # noqa: BLE001
        rt, rt_ver = False, None
    return {
        "ok": bool(state["available"] and rt),
        "weights": state["local_path"],
        "weights_present": state["present"],
        "onnxruntime": rt,
        "onnxruntime_version": rt_ver,
        "offline": config.OFFLINE_AFTER_INSTALL,
    }


def _match_aliked(ref: np.ndarray, cur: np.ndarray) -> dict[str, Any]:
    """ALIKED 特征 + LightGlue 匹配（ONNX 推理，CPU 可跑）。"""
    status = aliked_lightglue_status()
    if not status["ok"]:
        return {"ok": False, "reason": f"ALIKED 不可用：{status}"}
    try:
        import onnxruntime as ort  # type: ignore

        from backend.core import model_manager

        path = status["weights"]
        sess = ort.InferenceSession(path, providers=["CPUExecutionProvider"])
        names = [i.name for i in sess.get_inputs()]

        def _feat(img: np.ndarray) -> np.ndarray:
            g = _gray(img).astype(np.float32) / 255.0
            h, w = g.shape
            size = 640
            scale = size / max(h, w)
            resized = cv2.resize(g, (int(round(w * scale)) // 8 * 8 or 8, int(round(h * scale)) // 8 * 8 or 8))
            blob = resized[None, None, :, :].astype(np.float32)
            out = sess.run(None, {names[0]: blob})
            return out[0]

        f1, f2 = _feat(ref), _feat(cur)
        if f1.ndim != 2 or f2.ndim != 2:
            return {"ok": False, "reason": "ALIKED 输出维度异常"}
        sim = f1 @ f2.T
        best = sim.argmax(axis=1)
        src_pts = []
        dst_pts = []
        for i, j in enumerate(best):
            if sim[i, j] < 0.4:
                continue
            src_pts.append((float(i % ref.shape[1]), float(i // ref.shape[1])))
            dst_pts.append((float(int(j) % cur.shape[1]), float(int(j) // cur.shape[1])))
        if len(src_pts) < 8:
            return {"ok": False, "reason": f"LightGlue 匹配不足 ({len(src_pts)})"}
        return _affine_from_pairs(np.float32(src_pts), np.float32(dst_pts), 6)
    except Exception as exc:  # noqa: BLE001
        return {"ok": False, "reason": f"ALIKED 推理失败：{type(exc).__name__}: {exc}"}


def relocalize_point(
    ref_gray: np.ndarray,
    cur_gray: np.ndarray,
    ref_point: tuple[float, float],
    *,
    size: float = 192.0,
    search_size: float = 288.0,
    min_inliers: int = 6,
    allow_aliked: bool = True,
) -> dict[str, Any]:
    """把参考点从基准帧重定位到当前帧，返回全图坐标与置信度。

    ``size`` 决定参考窗口大小：太小特征不够，太大会把邻近运动物体也纳入估计。
    """
    if cv2 is None:
        return {"ok": False, "method": "none", "reason": "OpenCV 不可用"}
    ref_gray = _gray(ref_gray)
    cur_gray = _gray(cur_gray)
    ref_crop = _crop(ref_gray, ref_point, size)
    if ref_crop is None:
        return {"ok": False, "method": "none", "reason": "参考窗口越界（点太靠边）"}
    ref_patch, ref_origin, _ = ref_crop

    # 在当前帧同一位置周围的更大窗口里搜索
    cur_crop = _crop(cur_gray, ref_point, search_size)
    if cur_crop is None:
        # 回退：整帧搜索
        cur_patch, cur_origin = cur_gray, (0, 0)
    else:
        cur_patch, cur_origin, _ = cur_crop

    local_pt = (ref_patch.shape[1] / 2.0, ref_patch.shape[0] / 2.0)
    attempts: list[tuple[str, dict[str, Any]]] = []
    if allow_aliked:
        attempts.append(("aliked_lightglue", _match_aliked(ref_patch, cur_patch)))
    attempts.append(("sift", _match_sift(ref_patch, cur_patch, min_inliers=min_inliers)))
    attempts.append(("orb", _match_orb(ref_patch, cur_patch, min_inliers=max(8, min_inliers))))

    for method, res in attempts:
        if not res.get("ok"):
            continue
        mat = res["matrix"]
        pt = np.array([[local_pt[0]], [local_pt[1]], [1.0]])
        mapped = mat @ pt
        gx = float(mapped[0, 0]) + cur_origin[0]
        gy = float(mapped[1, 0]) + cur_origin[1]
        # 位移合理性：重定位是为了找回漂移，不应跳出搜索范围太远
        jump = float(np.hypot(gx - ref_point[0], gy - ref_point[1]))
        if jump > search_size * 1.2:
            continue
        score = min(1.0, res["inliers"] / 24.0) * (1.0 if method != "orb" else 0.85)
        return {
            "ok": True,
            "method": method,
            "x": gx,
            "y": gy,
            "inliers": res["inliers"],
            "pairs": res.get("pairs", 0),
            "score": round(float(np.clip(score, 0.0, 1.0)), 4),
            "jump_px": round(jump, 2),
        }

    reasons = {m: r.get("reason") for m, r in attempts}
    return {"ok": False, "method": "none", "reason": "全部重定位手段失败", "detail": reasons}


def available() -> dict[str, Any]:
    return {
        "opencv": cv2 is not None,
        "sift": bool(cv2 is not None and hasattr(cv2, "SIFT_create")),
        "orb": bool(cv2 is not None and hasattr(cv2, "ORB_create")),
        "aliked_lightglue": aliked_lightglue_status(),
    }
