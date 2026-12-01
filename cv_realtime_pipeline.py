from __future__ import annotations

import json
import queue
import threading
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np
from scipy.optimize import linear_sum_assignment


@dataclass(frozen=True)
class Detection:
    """Một khung bao phát hiện đối tượng [x1, y1, x2, y2] kèm độ tự tin và nhãn."""

    bbox: tuple[float, float, float, float]
    conf: float
    class_name: str = "person"


@dataclass
class Track:
    """Trạng thái của một đối tượng được theo dõi xuyên suốt nhiều khung hình."""

    track_id: int
    bbox: np.ndarray[Any, Any]
    class_name: str = "person"
    velocity: np.ndarray[Any, Any] = field(default_factory=lambda: np.zeros(4, dtype=np.float32))
    age_lost: int = 0
    hits: int = 1
    history_cy: list[float] = field(default_factory=list)

    def predict(self) -> np.ndarray[Any, Any]:
        """Dự đoán vị trí khung hình kế tiếp theo mô hình vận tốc hằng số."""
        self.bbox = self.bbox + self.velocity
        return self.bbox

    def update(
        self,
        new_bbox: np.ndarray[Any, Any],
        class_name: str,
        alpha: float = 0.8,
        beta: float = 0.5,
    ) -> None:
        """Cập nhật vị trí và vận tốc theo bộ lọc Alpha-Beta (dạng rút gọn của Kalman Filter)."""
        residual = new_bbox - self.bbox
        self.bbox = self.bbox + alpha * residual
        self.velocity = self.velocity + beta * residual
        self.class_name = class_name
        self.age_lost = 0
        self.hits += 1
        cy = float((self.bbox[1] + self.bbox[3]) / 2.0)
        self.history_cy.append(cy)


def compute_iou_matrix(
    boxes_a: np.ndarray[Any, Any],
    boxes_b: np.ndarray[Any, Any],
) -> np.ndarray[Any, Any]:
    """Tính ma trận IoU kích thước (M, N) bằng vector hóa NumPy."""
    if len(boxes_a) == 0 or len(boxes_b) == 0:
        return np.zeros((len(boxes_a), len(boxes_b)), dtype=np.float32)

    x1 = np.maximum(boxes_a[:, None, 0], boxes_b[None, :, 0])
    y1 = np.maximum(boxes_a[:, None, 1], boxes_b[None, :, 1])
    x2 = np.minimum(boxes_a[:, None, 2], boxes_b[None, :, 2])
    y2 = np.minimum(boxes_a[:, None, 3], boxes_b[None, :, 3])

    inter_w = np.maximum(0.0, x2 - x1)
    inter_h = np.maximum(0.0, y2 - y1)
    inter = inter_w * inter_h

    area_a = np.maximum(0.0, boxes_a[:, 2] - boxes_a[:, 0]) * np.maximum(0.0, boxes_a[:, 3] - boxes_a[:, 1])
    area_b = np.maximum(0.0, boxes_b[:, 2] - boxes_b[:, 0]) * np.maximum(0.0, boxes_b[:, 3] - boxes_b[:, 1])
    union = area_a[:, None] + area_b[None, :] - inter

    iou: np.ndarray[Any, Any] = inter / np.maximum(union, 1e-6)
    return iou


class ByteTrackLite:
    """Bộ theo dõi đối tượng 2 vòng kiểu ByteTrack (High-conf trước, Low-conf cứu che khuất sau)."""

    def __init__(
        self,
        high_thresh: float = 0.50,
        low_thresh: float = 0.10,
        iou_thresh: float = 0.30,
        max_age: int = 30,
    ) -> None:
        self.high_thresh = high_thresh
        self.low_thresh = low_thresh
        self.iou_thresh = iou_thresh
        self.max_age = max_age
        self._next_id = 1
        self.tracks: list[Track] = []

    def _match_hungarian(
        self,
        tracks: list[Track],
        dets: list[Detection],
    ) -> tuple[list[tuple[int, int]], list[int], list[int]]:
        """Ghép cặp 1-1 tối ưu toàn cục bằng thuật toán Hungary trên ma trận chi phí (1 - IoU)."""
        if not tracks or not dets:
            return [], list(range(len(tracks))), list(range(len(dets)))

        t_boxes = np.array([t.bbox for t in tracks], dtype=np.float32)
        d_boxes = np.array([d.bbox for d in dets], dtype=np.float32)
        iou_mat = compute_iou_matrix(t_boxes, d_boxes)

        cost_matrix = 1.0 - iou_mat
        row_idx, col_idx = linear_sum_assignment(cost_matrix)

        matched: list[tuple[int, int]] = []
        matched_t: set[int] = set()
        matched_d: set[int] = set()
        for r, c in zip(row_idx, col_idx, strict=True):
            if float(iou_mat[r, c]) >= self.iou_thresh:
                matched.append((int(r), int(c)))
                matched_t.add(int(r))
                matched_d.add(int(c))

        unmatched_t = [i for i in range(len(tracks)) if i not in matched_t]
        unmatched_d = [j for j in range(len(dets)) if j not in matched_d]
        return matched, unmatched_t, unmatched_d

    def update(self, detections: list[Detection]) -> list[Track]:
        """Cập nhật trạng thái toàn bộ đối tượng tại khung hình hiện tại."""
        for t in self.tracks:
            t.predict()

        high_dets = [d for d in detections if d.conf >= self.high_thresh]
        low_dets = [d for d in detections if self.low_thresh <= d.conf < self.high_thresh]

        # Vòng 1: Khớp các track hiện tại với nhóm phát hiện độ tự tin cao
        matched_1, unmatched_t1, unmatched_d1 = self._match_hungarian(self.tracks, high_dets)
        for t_idx, d_idx in matched_1:
            det = high_dets[d_idx]
            self.tracks[t_idx].update(np.array(det.bbox, dtype=np.float32), det.class_name)

        # Vòng 2: Cứu các track chưa khớp bằng nhóm điểm thấp (vật thể bị che khuất một phần)
        rem_tracks = [self.tracks[i] for i in unmatched_t1]
        matched_2, unmatched_t2_local, _ = self._match_hungarian(rem_tracks, low_dets)
        for local_t_idx, d_idx in matched_2:
            det = low_dets[d_idx]
            rem_tracks[local_t_idx].update(np.array(det.bbox, dtype=np.float32), det.class_name)

        # Tăng bộ đếm mất dấu cho các track không khớp ở cả 2 vòng
        for local_t_idx in unmatched_t2_local:
            rem_tracks[local_t_idx].age_lost += 1

        # Xóa các track mất dấu vượt quá giới hạn max_age
        self.tracks = [t for t in self.tracks if t.age_lost <= self.max_age]

        # Cấp Track ID mới cho các đối tượng điểm cao mới xuất hiện
        for d_idx in unmatched_d1:
            det = high_dets[d_idx]
            bbox_arr = np.array(det.bbox, dtype=np.float32)
            cy = float((bbox_arr[1] + bbox_arr[3]) / 2.0)
            self.tracks.append(
                Track(
                    track_id=self._next_id,
                    bbox=bbox_arr,
                    class_name=det.class_name,
                    history_cy=[cy],
                )
            )
            self._next_id += 1

        return [t for t in self.tracks if t.age_lost == 0]


class LineCrossingCounter:
    """Bộ đếm vượt vạch ngang theo cơ chế đổi dấu + chống đếm đúp theo Track ID."""

    def __init__(self, line_y: float) -> None:
        self.line_y = line_y
        self.counted_ids: set[int] = set()

    def update(self, active_tracks: list[Track]) -> int:
        for t in active_tracks:
            if len(t.history_cy) < 2:
                continue
            prev_y, curr_y = t.history_cy[-2], t.history_cy[-1]
            if prev_y < self.line_y <= curr_y and t.track_id not in self.counted_ids:
                self.counted_ids.add(t.track_id)
        return len(self.counted_ids)


class AlertDeduplicator:
    """Chống bão cảnh báo (Alert Storm): mỗi Track ID vi phạm chỉ bắn đúng 1 cảnh báo duy nhất."""

    def __init__(self, violation_class: str = "no_helmet") -> None:
        self.violation_class = violation_class
        self.alerted_ids: set[int] = set()
        self.alerts: list[dict[str, Any]] = []

    def check(self, frame_idx: int, active_tracks: list[Track]) -> list[dict[str, Any]]:
        new_alerts: list[dict[str, Any]] = []
        for t in active_tracks:
            if t.class_name == self.violation_class and t.track_id not in self.alerted_ids:
                self.alerted_ids.add(t.track_id)
                event = {
                    "frame_idx": frame_idx,
                    "track_id": t.track_id,
                    "violation": self.violation_class,
                    "bbox": [round(float(v), 1) for v in t.bbox.tolist()],
                }
                self.alerts.append(event)
                new_alerts.append(event)
        return new_alerts


def run_producer_consumer_simulation(
    total_frames: int = 30,
    camera_fps: float = 60.0,
    infer_delay_ms: float = 35.0,
) -> dict[str, Any]:
    """Mô phỏng luồng RTSP Producer – Consumer với Bounded Queue (maxsize=1) & Frame Dropping."""
    frame_queue: queue.Queue[tuple[int, float] | None] = queue.Queue(maxsize=1)
    dropped_frames = 0
    processed_frames = 0
    latencies_ms: list[float] = []

    def producer() -> None:
        nonlocal dropped_frames
        interval = 1.0 / camera_fps
        for frame_id in range(total_frames):
            ts = time.perf_counter()
            if frame_queue.full():
                try:
                    frame_queue.get_nowait()
                    dropped_frames += 1
                except queue.Empty:
                    pass
            frame_queue.put((frame_id, ts))
            time.sleep(interval)
        frame_queue.put(None)

    def consumer() -> None:
        nonlocal processed_frames
        while True:
            item = frame_queue.get()
            if item is None:
                break
            _, captured_ts = item
            time.sleep(infer_delay_ms / 1000.0)
            latencies_ms.append((time.perf_counter() - captured_ts) * 1000.0)
            processed_frames += 1

    t_prod = threading.Thread(target=producer)
    t_cons = threading.Thread(target=consumer)
    t_prod.start()
    t_cons.start()
    t_prod.join()
    t_cons.join()

    return {
        "total_frames": total_frames,
        "processed_frames": processed_frames,
        "dropped_frames": dropped_frames,
        "drop_rate_pct": round((dropped_frames / max(total_frames, 1)) * 100.0, 2),
        "p50_latency_ms": (round(float(np.percentile(latencies_ms, 50)), 2) if latencies_ms else 0.0),
        "p95_latency_ms": (round(float(np.percentile(latencies_ms, 95)), 2) if latencies_ms else 0.0),
    }


def run_cv_pipeline_demo(
    output_path: str | Path = "cv_realtime_report_week7.json",
) -> dict[str, Any]:
    """Chạy kịch bản tổng hợp: Tracking 2 công nhân (có che khuất) + Đếm vượt vạch + Producer-Consumer."""
    tracker = ByteTrackLite(high_thresh=0.50, low_thresh=0.10, iou_thresh=0.30, max_age=10)
    counter = LineCrossingCounter(line_y=200.0)
    dedup = AlertDeduplicator(violation_class="no_helmet")

    # Mô phỏng 8 khung hình:
    # - Công nhân 1 (đội mũ, 'person'): đi xuống qua vạch y=200
    # - Công nhân 2 (không đội mũ, 'no_helmet'): đi xuống qua vạch y=200, khung 3-4 bị cột che (conf=0.25)
    frames_dets: list[list[Detection]] = []
    for step in range(8):
        y1_w1 = 80.0 + step * 25.0
        y1_w2 = 100.0 + step * 25.0
        conf_w2 = 0.25 if step in (3, 4) else 0.88
        frames_dets.append(
            [
                Detection(
                    bbox=(100.0, y1_w1, 180.0, y1_w1 + 100.0),
                    conf=0.92,
                    class_name="person",
                ),
                Detection(
                    bbox=(350.0, y1_w2, 430.0, y1_w2 + 100.0),
                    conf=conf_w2,
                    class_name="no_helmet",
                ),
            ]
        )

    seen_ids: set[int] = set()
    for frame_idx, dets in enumerate(frames_dets):
        active = tracker.update(dets)
        for t in active:
            seen_ids.add(t.track_id)
        counter.update(active)
        dedup.check(frame_idx, active)

    stream_stats = run_producer_consumer_simulation(total_frames=24, camera_fps=80.0, infer_delay_ms=25.0)

    report: dict[str, Any] = {
        "tracking_summary": {
            "total_frames_simulated": len(frames_dets),
            "unique_track_ids": sorted(seen_ids),
            "id_switches": max(0, len(seen_ids) - 2),
            "line_crossing_count": len(counter.counted_ids),
            "deduplicated_alerts_count": len(dedup.alerts),
            "alerts": dedup.alerts,
        },
        "realtime_stream_simulation": stream_stats,
    }
    Path(output_path).write_text(json.dumps(report, indent=2), encoding="utf-8")
    return report


if __name__ == "__main__":
    summary = run_cv_pipeline_demo()
    print(json.dumps(summary, indent=2, ensure_ascii=False))
