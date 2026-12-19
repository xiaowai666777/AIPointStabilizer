"""跟踪引擎：把 LK + 亚像素 + 质量决策 + 恢复串成一条无大模型依赖的闭环。

流程（每帧每点）：
    LK 跟踪 → 辅助点 RANSAC 全局模型 → 指标汇总 → Quality Controller 决策
    → 执行动作（继续 / 亚像素校正 / 关键帧重匹配 / 遮挡预测 / 重定位 / 备用跟踪器 / 失败）
    → 更新可信模板与关键帧 → 落盘缓存

可取消、可分段、可断点续跑（checkpoint），并支持阶段一验收用的遮挡注入。
"""
from __future__ import annotations

import json
import time
from collections import Counter, deque
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable

import numpy as np

from app.core.runtime import AppError, module_logger
from app.tracking import types as T
from app.tracking.backends import select_tracker_backend
from app.tracking.lk_tracker import LKTracker
from app.tracking.quality import QualityController
from app.tracking.recovery import Keyframe, RecoveryEngine
from app.tracking.subpixel import (
    crop_patch,
    ecc_refine,
    fuse_candidates,
    histogram_diff,
    patch_ncc,
    template_refine,
)
from app.tracking.types import (
    LEVEL_PARAMS,
    FrameMetrics,
    FrameRecord,
    GlobalModel,
    QualityParams,
)
from app.services.video_manager import VideoSource

log = module_logger("engine")


class TrackingCancelled(RuntimeError):
    pass


@dataclass
class TrackConfig:
    quality: str = "balanced"
    start_frame: int = 0
    end_frame: int | None = None
    aux_points: int = 24
    keyframe_interval: int = 60
    segment_frames: int = 120
    buffer_frames: int = 48
    lock_point_index: int = 0
    resume: bool = False
    occlude_frames: list[tuple[int, int]] = field(default_factory=list)


@dataclass
class PointState:
    index: int
    pt: np.ndarray
    last_good: np.ndarray
    last_good_frame: int
    vel: np.ndarray
    status: str = T.ST_TRACKING
    miss: int = 0
    confidence: float = 1.0
    template: np.ndarray | None = None
    aux: np.ndarray = field(default_factory=lambda: np.zeros((0, 2), np.float32))
    kf: Keyframe | None = None
    kf_gap: float | None = None

    def snapshot(self) -> dict[str, Any]:
        return {
            "index": self.index,
            "pt": [float(self.pt[0]), float(self.pt[1])],
            "last_good": [float(self.last_good[0]), float(self.last_good[1])],
            "last_good_frame": int(self.last_good_frame),
            "vel": [float(self.vel[0]), float(self.vel[1])],
            "status": self.status,
            "miss": int(self.miss),
            "confidence": float(self.confidence),
        }


class TrackingEngine:
    def __init__(
        self,
        video: VideoSource,
        points_original: list[tuple[float, float]],
        config: TrackConfig | None = None,
        *,
        cancel_event=None,
        progress_cb: Callable[[dict], None] | None = None,
        job_dir: Path | None = None,
    ):
        if not points_original:
            raise AppError("至少需要一个跟踪点", status_code=422)
        self.video = video
        self.cfg = config or TrackConfig()
        if self.cfg.quality not in LEVEL_PARAMS:
            raise AppError(f"未知质量档位: {self.cfg.quality}", status_code=422)
        self.params: QualityParams = LEVEL_PARAMS[self.cfg.quality]
        self.points_original = [(float(x), float(y)) for x, y in points_original]
        self.cancel_event = cancel_event
        self.progress_cb = progress_cb
        self.job_dir = Path(job_dir) if job_dir else None

        self.lk = LKTracker(self.params, aux_count=self.cfg.aux_points)
        self.qc = QualityController(self.params)
        self.recovery = RecoveryEngine(self.params, patch=self.params.patch)

        self.states: list[PointState] = []
        self.records: list[FrameRecord] = []
        self.decisions: Counter = Counter()
        self.statuses: Counter = Counter()
        self.frame_conf: list[tuple[int, float]] = []
        self._recovered = 0
        self._occluded_frames = 0
        self._failed_frames = 0
        self._frames_done = 0
        self._started = 0.0
        self._backend, self._backend_reason = select_tracker_backend("auto")
        self._pending_records: list[FrameRecord] = []

    # ------------------------------------------------------------------ utils
    def _check_cancel(self) -> None:
        if self.cancel_event is not None and self.cancel_event.is_set():
            raise TrackingCancelled("任务已取消")

    def _progress(self, frame: int, total: int, extra: dict | None = None) -> None:
        if not self.progress_cb:
            return
        payload = {
            "frame": frame,
            "total_frames": total,
            "percent": round(100.0 * frame / max(1, total), 2),
            "points": [s.snapshot() for s in self.states],
            "fps": round(self._frames_done / max(1e-6, time.time() - self._started), 2),
        }
        if extra:
            payload.update(extra)
        try:
            self.progress_cb(payload)
        except Exception:
            pass

    def _occluded(self, frame: int) -> bool:
        return any(a <= frame <= b for a, b in self.cfg.occlude_frames)

    @staticmethod
    def _inject_occluder(gray: np.ndarray, pt: np.ndarray, size: int = 64) -> np.ndarray:
        """验收用：在目标位置覆盖一块无纹理噪声块，模拟真实遮挡。"""
        out = gray.copy()
        h, w = out.shape[:2]
        half = size // 2
        x0 = max(0, int(pt[0]) - half)
        y0 = max(0, int(pt[1]) - half)
        x1 = min(w, int(pt[0]) + half)
        y1 = min(h, int(pt[1]) + half)
        if x1 <= x0 or y1 <= y0:
            return out
        rng = np.random.default_rng(int(pt[0]) * 7919 + int(pt[1]))
        out[y0:y1, x0:x1] = rng.integers(20, 235, size=(y1 - y0, x1 - x0), dtype=np.uint8)
        return out

    # ------------------------------------------------------------------ setup
    def _init_states(self, gray0: np.ndarray) -> None:
        s = self.video.scale
        for i, (x, y) in enumerate(self.points_original):
            p = np.array([x * s, y * s], dtype=np.float32)
            h, w = gray0.shape[:2]
            if not (0 <= p[0] < w and 0 <= p[1] < h):
                raise AppError(f"点 {i} 超出画面范围: ({x},{y})", status_code=422)
            aux = self.lk.detect_aux_points(gray0, p)
            st = PointState(
                index=i,
                pt=p.copy(),
                last_good=p.copy(),
                last_good_frame=self.cfg.start_frame,
                vel=np.zeros(2, np.float32),
                template=crop_patch(gray0, p, self.params.patch),
                aux=aux,
            )
            st.kf = self.recovery.build_keyframe(self.cfg.start_frame, gray0, p)
            self.states.append(st)

    # ------------------------------------------------------------------ metrics
    def _compute_metrics(
        self,
        st: PointState,
        gray_prev: np.ndarray,
        gray_cur: np.ndarray,
        frame_idx: int,
        lk_pt: np.ndarray | None,
        lk_ok: bool,
        fb_err: float | None,
        lk_err: float | None,
        model: GlobalModel,
        scene_cut: float,
        predictor_pt: np.ndarray,
    ) -> tuple[FrameMetrics, dict]:
        p = self.params
        m = FrameMetrics()
        cand: np.ndarray | None = None
        cands: list[tuple[np.ndarray, float]] = []
        detail: dict[str, Any] = {}

        base = lk_pt if (lk_ok and lk_pt is not None) else predictor_pt
        tr = template_refine(gray_prev, gray_cur, st.pt, base, patch=p.patch, search=18)
        tpl_pt, tpl_ncc = (tr[0], tr[1]) if tr else (None, None)
        if tpl_pt is not None:
            cands.append((tpl_pt, float(tpl_ncc)))

        ecc_pt = None
        if p.use_ecc and lk_ok and lk_pt is not None:
            er = ecc_refine(gray_prev, gray_cur, st.pt, lk_pt, patch=p.ecc_patch, iters=p.ecc_iters)
            if er is not None:
                ecc_pt, ecc_cc = er
                m.ecc_cc = ecc_cc
                cands.append((ecc_pt, float(ecc_cc)))

        if lk_ok and lk_pt is not None:
            cands.append((lk_pt, 0.9 if (fb_err is None or fb_err <= p.fb_ok) else 0.55))

        # 目标模板（可信帧外观）相似度：遮挡判定的主依据之一
        anchor_ncc = None
        if st.template is not None:
            ref = tpl_pt if tpl_pt is not None else base
            if ref is not None:
                anchor_ncc = self._ncc_against_template(st.template, gray_cur, ref)

        frame_ncc = patch_ncc(gray_prev, gray_cur, st.pt, base, p.patch) if base is not None else None
        m.ncc = anchor_ncc if anchor_ncc is not None else frame_ncc
        m.fb_error = fb_err
        m.lk_err = lk_err
        m.inlier_count = model.inlier_count
        m.inlier_ratio = model.inlier_ratio
        m.scene_cut = scene_cut

        if model.matrix is not None:
            expect = model.apply(st.pt)
            if expect is not None and base is not None:
                m.motion_jump = float(np.linalg.norm(base - expect))
            # 辅助点一致性：内点到模型残差（近似：随机抽样内点重投影误差）
            m.aux_consistency = float(model.residual) if np.isfinite(model.residual) else None
        else:
            if base is not None:
                m.motion_jump = float(np.linalg.norm(base - (st.pt + st.vel)))

        if st.kf is not None:
            due = (not p.rematch_every) or (frame_idx % int(p.rematch_every) == 0)
            if due:
                rr = self.recovery.relocalize(st.kf, gray_cur, expected=base, radius=28, allow_global=False)
                if rr.ok and rr.pt is not None and base is not None:
                    st.kf_gap = float(np.linalg.norm(np.asarray(rr.pt) - base))
                    detail["kf_ncc"] = round(float(rr.score), 4)
                else:
                    st.kf_gap = None
            m.keyframe_consistency = st.kf_gap

        detail.update(
            frame_ncc=None if frame_ncc is None else round(float(frame_ncc), 4),
            anchor_ncc=None if anchor_ncc is None else round(float(anchor_ncc), 4),
            template_ncc=None if tpl_ncc is None else round(float(tpl_ncc), 4),
        )
        m.extra = detail
        return m, {"candidates": cands, "lk_pt": lk_pt, "tpl_pt": tpl_pt, "ecc_pt": ecc_pt, "model": model}

    @staticmethod
    def _ncc_against_template(tpl: np.ndarray, gray: np.ndarray, center: np.ndarray) -> float | None:
        if tpl is None or tpl.size == 0:
            return None
        h, w = gray.shape[:2]
        half_y, half_x = tpl.shape[0] // 2, tpl.shape[1] // 2
        cx, cy = int(round(float(center[0]))), int(round(float(center[1])))
        x0, y0 = cx - half_x, cy - half_y
        x1, y1 = x0 + tpl.shape[1], y0 + tpl.shape[0]
        if x0 < 0 or y0 < 0 or x1 > w or y1 > h:
            return None
        roi = gray[y0:y1, x0:x1]
        if roi.shape != tpl.shape:
            return None
        a = roi.astype(np.float32)
        b = tpl.astype(np.float32)
        a -= a.mean()
        b -= b.mean()
        na = float(np.sqrt((a * a).sum())) + 1e-6
        nb = float(np.sqrt((b * b).sum())) + 1e-6
        return float((a * b).sum() / (na * nb))

    # ------------------------------------------------------------------ 单点单帧
    def _step_point(
        self,
        st: PointState,
        gray_prev: np.ndarray,
        gray_cur: np.ndarray,
        frame_idx: int,
        scene_cut: float,
        buffer: deque,
    ) -> FrameRecord:
        p = self.params
        # 1) LK（含辅助点）
        all_pts = np.vstack([st.pt.reshape(1, 2), st.aux.reshape(-1, 2)]) if len(st.aux) else st.pt.reshape(1, 2)
        step = self.lk.step(gray_prev, gray_cur, all_pts)
        lk_pt = step.points_cur[0] if len(step.points_cur) else None
        lk_ok = bool(len(step.status) and step.status[0] > 0)
        fb_err = float(step.fb_error[0]) if len(step.fb_error) else None
        lk_err = float(step.lk_err[0]) if len(step.lk_err) else None

        # 2) 全局运动模型（辅助点 RANSAC）
        model = GlobalModel(None, np.zeros(0, bool), 0, 0.0, float("inf"))
        pos_valid = 0
        statuses = np.zeros(0, np.uint8)
        pos_cur = np.zeros((0, 2), np.float32)
        if len(st.aux) >= 3 and len(step.points_cur) == len(all_pts):
            statuses = step.status[1:]
            pos_cur = step.points_cur[1:]
            pos_prev = all_pts[1:]
            pos_valid = int(statuses.sum())
            if pos_valid >= 3:
                model = self.lk.global_model(pos_prev, pos_cur, statuses, step.fb_error[1:], fb_thresh=max(p.fb_bad, 2.0))

        predictor = st.last_good + st.vel * (frame_idx - st.last_good_frame)
        m, ctx = self._compute_metrics(
            st, gray_prev, gray_cur, frame_idx, lk_pt, lk_ok, fb_err, lk_err, model, scene_cut, predictor
        )

        qd = self.qc.evaluate(m, consecutive_bad=st.miss if st.status in (T.ST_PREDICTED, T.ST_FAILED) else 0)
        decision = qd.decision
        conf = qd.confidence
        note = ";".join(qd.reasons[:3])
        cands = ctx["candidates"]
        new_pt: np.ndarray | None = None
        status = T.ST_TRACKING

        # 3) 执行决策
        if decision == T.CONTINUE:
            new_pt = lk_pt if lk_ok else (ctx["tpl_pt"] if ctx["tpl_pt"] is not None else predictor)
            status = T.ST_TRACKING
        elif decision == T.SUBPIXEL:
            fused, finfo = fuse_candidates(cands, agree_px=1.2)
            if fused is not None and finfo["n"] >= 2:
                new_pt, status = fused, T.ST_SUBPIXEL
                note += f" | 融合{finfo['used']}/{finfo['n']}候选"
            else:
                new_pt = lk_pt if lk_ok else ctx["tpl_pt"]
                status = T.ST_TRACKING
                note += " | 候选不足，保持LK点"
        elif decision == T.KEYFRAME_REMATCH:
            r = self._try_relocalize(st, gray_cur, base=ctx["tpl_pt"] or predictor, radius=45, allow_global=False)
            if r is not None:
                new_pt, status = r, T.ST_REMATCHED
                note += " | 关键帧重匹配成功"
            else:
                new_pt, status = self._fallback_or_predict(st, gray_cur, frame_idx, buffer, note)
        elif decision == T.OCCLUDED:
            new_pt, status = predictor, T.ST_PREDICTED
            self._occluded_frames += 1
            note += f" | 预测第{st.miss + 1}帧（上限{self._overlaps_limit(st)}）"
        elif decision == T.RELOCALIZE:
            r = self._try_relocalize(st, gray_cur, base=predictor, radius=120, allow_global=True)
            if r is not None:
                new_pt, status = r, T.ST_RELOCALIZED
                note += " | 特征重定位成功"
            else:
                new_pt, status = self._fallback_or_predict(st, gray_cur, frame_idx, buffer, note)
        else:
            new_pt, status = self._fallback_or_predict(st, gray_cur, frame_idx, buffer, note)

        if new_pt is None or not np.isfinite(new_pt).all():
            new_pt = np.asarray(st.last_good, np.float32)
            status = T.ST_FAILED
            note += " | 无有效估计，标记失败"

        # 4) 状态机更新
        trusted = status in (T.ST_TRACKING, T.ST_SUBPIXEL, T.ST_REMATCHED, T.ST_RELOCALIZED)
        semi = status == T.ST_FALLBACK
        if trusted or semi:
            if semi:
                conf = min(conf, 0.6)
            if st.miss > 0:
                self._recovered += 1
            st.vel = (new_pt - st.last_good) / max(1, frame_idx - st.last_good_frame)
            st.last_good = new_pt.copy()
            st.last_good_frame = frame_idx
            st.miss = 0
            st.pt = new_pt
            patch = crop_patch(gray_cur, new_pt, p.patch)
            if patch is not None:
                st.template = patch.copy()
            # 辅助点失效过多则重检测
            if model.inlier_count < p.min_inliers or len(st.aux) < 6:
                aux = self.lk.detect_aux_points(gray_cur, new_pt)
                if len(aux) >= 3:
                    st.aux = aux
            elif len(pos_cur) == len(st.aux):
                good = (statuses > 0) & np.isfinite(pos_cur).all(axis=1)
                if good.sum() >= 6:
                    st.aux = pos_cur[good].astype(np.float32)
            if (
                st.kf is None
                or (frame_idx - st.kf.frame) >= self.cfg.keyframe_interval
                or status in (T.ST_REMATCHED, T.ST_RELOCALIZED)
            ):
                nkf = self.recovery.build_keyframe(frame_idx, gray_cur, new_pt)
                if nkf is not None:
                    st.kf = nkf
                    st.kf_gap = 0.0
        else:
            st.miss += 1
            st.pt = new_pt
            status = T.ST_FAILED if st.miss > int(p.max_predict_frames) else T.ST_PREDICTED
            if status == T.ST_FAILED:
                self._failed_frames += 1

        if status == T.ST_FAILED:
            conf = min(conf, 0.2)
        elif status == T.ST_PREDICTED:
            conf = min(conf, 0.35)
        st.status = status
        st.confidence = float(conf)

        self.decisions[decision] += 1
        self.statuses[status] += 1
        return FrameRecord(
            frame=frame_idx,
            point_index=st.index,
            x=float(new_pt[0]),
            y=float(new_pt[1]),
            status=status,
            decision=decision,
            confidence=float(conf),
            metrics=m.to_dict(),
            note=note,
        )

    def _overlaps_limit(self, st: PointState) -> int:
        return self.params.max_predict_frames

    def _try_relocalize(
        self, st: PointState, gray_cur: np.ndarray, base: np.ndarray | None, radius: int, allow_global: bool
    ) -> np.ndarray | None:
        if st.kf is None:
            return None
        r = self.recovery.relocalize(st.kf, gray_cur, expected=base, radius=radius, allow_global=allow_global)
        if r.ok and r.pt is not None:
            return np.asarray(r.pt, np.float32)
        return None

    def _fallback_or_predict(
        self, st: PointState, gray_cur: np.ndarray, frame_idx: int, buffer: deque, note: str
    ) -> tuple[np.ndarray | None, str]:
        """备用跟踪器重算异常片段；仍失败则转预测。"""
        if st.template is not None and len(buffer) >= 3:
            gap_start_idx = max(0, len(buffer) - (frame_idx - st.last_good_frame) - 1)
            frames = list(buffer)[gap_start_idx:]
            if len(frames) >= 2:
                pt, diag = self.recovery.fallback_segment(frames, frame_idx - len(frames) + 1, st.last_good, st.template)
                if pt is not None:
                    note += " | 备用跟踪器重算成功"
                    return np.asarray(pt, np.float32), T.ST_FALLBACK
        note += " | 备用跟踪器无效，转有限预测"
        self._occluded_frames += 1
        pred = st.last_good + st.vel * max(1, frame_idx - st.last_good_frame)
        return pred, T.ST_PREDICTED

    # ------------------------------------------------------------------ 主循环
    def run(self) -> dict[str, Any]:
        self._started = time.time()
        start = max(0, int(self.cfg.start_frame))
        total_frames = self.video.frame_count or (start + 10000)
        end = self.cfg.end_frame if self.cfg.end_frame is not None else total_frames
        end = min(int(end), total_frames)

        buffer: deque = deque(maxlen=max(8, int(self.cfg.buffer_frames)))
        prev_gray: np.ndarray | None = None
        prev_hist_src: np.ndarray | None = None
        jsonl_path = (self.job_dir / "track_records.jsonl") if self.job_dir else None
        if jsonl_path:
            jsonl_path.parent.mkdir(parents=True, exist_ok=True)
            if not self.cfg.resume:
                jsonl_path.write_text("", encoding="utf-8")
        fh = jsonl_path.open("a", encoding="utf-8") if jsonl_path else None

        try:
            for idx, gray, _color in self.video.iter_frames(start, end):
                self._check_cancel()
                if gray is None:
                    continue
                if self._occluded(idx):
                    for st in self.states:
                        gray = self._inject_occluder(gray, st.pt if st.miss == 0 else st.last_good)

                if prev_gray is None:
                    self._init_states(gray)
                    for st in self.states:
                        rec = FrameRecord(
                            frame=idx, point_index=st.index, x=float(st.pt[0]), y=float(st.pt[1]),
                            status=T.ST_TRACKING, decision=T.CONTINUE, confidence=1.0,
                            metrics={"init": True}, note="初始化锁定点",
                        )
                        self._emit(rec, fh)
                    prev_gray, prev_hist_src = gray, gray
                    buffer.append(gray)
                    self._frames_done += 1
                    self._progress(idx + 1, end)
                    continue

                scene_cut = histogram_diff(prev_hist_src, gray) if prev_hist_src is not None else 0.0
                for st in self.states:
                    rec = self._step_point(st, prev_gray, gray, idx, scene_cut, buffer)
                    self._emit(rec, fh)

                mean_conf = float(np.mean([s.confidence for s in self.states])) if self.states else 0.0
                self.frame_conf.append((idx, mean_conf))
                prev_gray, prev_hist_src = gray, gray
                buffer.append(gray)
                self._frames_done += 1
                self._progress(idx + 1, end, {
                    "mean_confidence": round(mean_conf, 4),
                    "statuses": [s.status for s in self.states],
                })
                if self.job_dir and self._frames_done % max(20, self.cfg.segment_frames) == 0:
                    self._save_checkpoint(idx)
        except TrackingCancelled:
            if fh:
                fh.close()
                fh = None
            return self._result(cancelled=True, start=start, end=end)
        finally:
            if fh:
                fh.close()

        if self.job_dir:
            self._save_checkpoint(int(self.records[-1].frame) if self.records else start)
        return self._result(cancelled=False, start=start, end=end)

    def _emit(self, rec: FrameRecord, fh) -> None:
        self.records.append(rec)
        if fh is not None:
            fh.write(json.dumps(rec.to_dict(), ensure_ascii=False) + "\n")

    # ------------------------------------------------------------------ 断点
    def _save_checkpoint(self, frame_idx: int) -> None:
        if not self.job_dir:
            return
        try:
            payload = {
                "frame": int(frame_idx),
                "quality": self.params.level,
                "video": self.video.path.name,
                "points": [s.snapshot() for s in self.states],
                "counters": {
                    "decisions": dict(self.decisions),
                    "statuses": dict(self.statuses),
                    "recovered": self._recovered,
                    "occluded": self._occluded_frames,
                    "failed": self._failed_frames,
                },
                "ts": time.time(),
            }
            (self.job_dir / "checkpoint.json").write_text(
                json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8"
            )
        except Exception as exc:  # 检查点失败不影响主流程
            log.warning("写检查点失败: %s", exc)

    # ------------------------------------------------------------------ 结果
    def _result(self, cancelled: bool, start: int, end: int) -> dict[str, Any]:
        elapsed = time.time() - self._started
        s = self.video.scale
        per_point: dict[str, Any] = {}
        for st in self.states:
            recs = [r for r in self.records if r.point_index == st.index]
            per_point[str(st.index)] = {
                "records": [r.to_dict() for r in recs],
                "original_point": list(self.points_original[st.index]),
                "last_status": st.status,
            }
        path_frames = [r.frame for r in self.records if r.point_index == self.cfg.lock_point_index]
        fb_vals = [r.metrics.get("fb_error") for r in self.records if r.metrics.get("fb_error") is not None]
        ncc_vals = [r.metrics.get("ncc") for r in self.records if r.metrics.get("ncc") is not None]
        conf_vals = [r.confidence for r in self.records]
        stats = {
            "frames_processed": int(len(path_frames)),
            "frame_range": [int(min(path_frames)), int(max(path_frames))] if path_frames else [start, start],
            "point_count": len(self.states),
            "elapsed_s": round(elapsed, 3),
            "processing_fps": round(self._frames_done / max(1e-6, elapsed), 2),
            "ms_per_frame": round(1000.0 * elapsed / max(1, self._frames_done), 2),
            "decisions": dict(self.decisions),
            "statuses": dict(self.statuses),
            "occluded_frames_injected": int(sum(b - a + 1 for a, b in self.cfg.occlude_frames)),
            "predicted_frames": int(self.statuses.get(T.ST_PREDICTED, 0)),
            "failed_frames": int(self.statuses.get(T.ST_FAILED, 0)),
            "recovered_count": int(self._recovered),
            "mean_confidence": round(float(np.mean(conf_vals)) if conf_vals else 0.0, 4),
            "mean_fb_error_px": round(float(np.mean(fb_vals)), 3) if fb_vals else None,
            "mean_ncc": round(float(np.mean(ncc_vals)), 4) if ncc_vals else None,
            "proxy_scale": round(s, 6),
            "backend": self._backend.name,
            "backend_reason": self._backend_reason,
            "quality": self.params.level,
            "cancelled": cancelled,
        }
        return {
            "video_id": "",
            "video_path": str(self.video.path),
            "width": self.video.width,
            "height": self.video.height,
            "fps": round(self.video.fps, 3),
            "proxy_width": self.video.proxy_w,
            "proxy_height": self.video.proxy_h,
            "proxy_scale": s,
            "quality": self.params.level,
            "backend": self._backend.name,
            "backend_reason": self._backend_reason,
            "points": [
                {"index": i, "x": x, "y": y} for i, (x, y) in enumerate(self.points_original)
            ],
            "stats": stats,
            "per_point": per_point,
            "track_records_path": str(self.job_dir / "track_records.jsonl") if self.job_dir else None,
        }
