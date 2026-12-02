from __future__ import annotations

import hashlib
import json
import random
import re
from collections.abc import Callable
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any


class TransientError(RuntimeError):
    """Lỗi tạm thời (timeout, HTTP 429/503) -> ĐƯỢC PHÉP Retry."""


class PermanentError(ValueError):
    """Lỗi vĩnh viễn (HTTP 400/401/403, sai schema) -> CẤM Retry, đẩy thẳng DLQ."""


class SecretRedactor:
    """Bộ lọc tự động che mật khẩu URL RTSP, Bearer Token và API Key trước khi ghi log."""

    _PATTERNS: tuple[tuple[re.Pattern[str], str], ...] = (
        (re.compile(r"(rtsp://[^:\s/]+:)([^@\s/]+)(@)"), r"\1[REDACTED]\3"),
        (re.compile(r"(Bearer\s+)[A-Za-z0-9._\-]+"), r"\1[REDACTED]"),
        (re.compile(r"\bsk-[A-Za-z0-9_\-]{8,}\b"), "[REDACTED]"),
    )

    @classmethod
    def sanitize(cls, text: str) -> str:
        """Thay thế mọi chuỗi nhạy cảm trong log/cảnh báo bằng [REDACTED]."""
        sanitized = text
        for pattern, repl in cls._PATTERNS:
            sanitized = pattern.sub(repl, sanitized)
        return sanitized


def canonical_json(payload: dict[str, Any]) -> str:
    """Tuần tự hóa JSON chính tắc để đảm bảo mã băm SHA-256 nhất quán trên mọi máy."""
    return json.dumps(
        payload,
        sort_keys=True,
        separators=(",", ":"),
        ensure_ascii=False,
    )


class TamperEvidentAuditLog:
    """Nhật ký kiểm toán bất biến (.jsonl) sử dụng chuỗi băm SHA-256 (Hash Chaining)."""

    GENESIS_HASH = "0" * 64

    def __init__(self, log_path: str | Path) -> None:
        self.log_path = Path(log_path)
        self._last_hash = self.GENESIS_HASH
        if self.log_path.exists():
            lines = [line for line in self.log_path.read_text(encoding="utf-8").splitlines() if line.strip()]
            if lines:
                last_entry: dict[str, Any] = json.loads(lines[-1])
                self._last_hash = str(last_entry["record_hash"])

    @staticmethod
    def _compute_hash(prev_hash: str, payload: dict[str, Any]) -> str:
        raw = f"{prev_hash}|{canonical_json(payload)}".encode()
        return hashlib.sha256(raw).hexdigest()

    def append(
        self,
        correlation_id: str,
        actor: str,
        action: str,
        resource_id: str,
        outcome: str,
        detail: str = "",
    ) -> dict[str, Any]:
        """Ghi nối tiếp 1 sự kiện kiểm toán 5W được niêm phong bởi prev_hash."""
        payload: dict[str, Any] = {
            "timestamp_utc": datetime.now(timezone.utc).isoformat(),
            "correlation_id": correlation_id,
            "actor": actor,
            "action": action,
            "resource_id": resource_id,
            "outcome": outcome,
            "detail": SecretRedactor.sanitize(detail),
        }
        record_hash = self._compute_hash(self._last_hash, payload)
        record: dict[str, Any] = {
            "prev_hash": self._last_hash,
            "payload": payload,
            "record_hash": record_hash,
        }
        with self.log_path.open("a", encoding="utf-8") as f:
            f.write(canonical_json(record) + "\n")
        self._last_hash = record_hash
        return record

    def verify_integrity(self) -> tuple[bool, str]:
        """Quét lại toàn bộ tệp kiểm toán để phát hiện mọi hành vi sửa/xóa dòng."""
        if not self.log_path.exists():
            return True, "EMPTY"
        expected_prev = self.GENESIS_HASH
        lines = self.log_path.read_text(encoding="utf-8").splitlines()
        for idx, line in enumerate(lines, start=1):
            if not line.strip():
                continue
            entry: dict[str, Any] = json.loads(line)
            if entry["prev_hash"] != expected_prev:
                return False, f"Broken chain link at line {idx}"
            recomputed = self._compute_hash(str(entry["prev_hash"]), entry["payload"])
            if recomputed != entry["record_hash"]:
                return False, f"Tampered payload hash at line {idx}"
            expected_prev = str(entry["record_hash"])
        return True, expected_prev


def compute_backoff_full_jitter(
    attempt_idx: int,
    base_delay_s: float = 1.0,
    cap_delay_s: float = 20.0,
    rng: random.Random | None = None,
) -> float:
    """Tính thời gian chờ Exponential Backoff + Full Jitter chống bão Thundering Herd."""
    rand = rng or random.Random(42)
    upper = min(cap_delay_s, base_delay_s * (2**attempt_idx))
    return round(rand.uniform(0.0, upper), 4)


@dataclass
class TaskExecutionResult:
    """Kết quả thực thi một tác vụ được điều phối bởi Orchestrator."""

    status: str
    attempts: int
    idempotency_key: str
    backoff_delays_s: list[float] = field(default_factory=list)
    output: dict[str, Any] | None = None
    error: str | None = None


class AutomationOpsOrchestrator:
    """Bộ điều phối tự động hóa: Idempotency Key + Retry/Jitter + DLQ + Audit Log."""

    def __init__(
        self,
        audit_log: TamperEvidentAuditLog,
        max_retries: int = 3,
        base_delay_s: float = 1.0,
        cap_delay_s: float = 20.0,
        seed: int = 42,
    ) -> None:
        self.audit_log = audit_log
        self.max_retries = max_retries
        self.base_delay_s = base_delay_s
        self.cap_delay_s = cap_delay_s
        self._rng = random.Random(seed)
        self.completed_store: dict[str, dict[str, Any]] = {}
        self.dead_letter_queue: list[dict[str, Any]] = []
        self.alerts: list[dict[str, Any]] = []

    @staticmethod
    def build_idempotency_key(
        workflow_id: str,
        resource_id: str,
        logical_window: str,
    ) -> str:
        """Sinh khóa lũy đẳng tất định từ định danh luồng, tài nguyên và khung thời gian."""
        raw = f"{workflow_id}|{resource_id}|{logical_window}".encode()
        return hashlib.sha256(raw).hexdigest()[:24]

    def execute_task(
        self,
        workflow_id: str,
        resource_id: str,
        logical_window: str,
        correlation_id: str,
        task_fn: Callable[[int], dict[str, Any]],
    ) -> TaskExecutionResult:
        """Thực thi tác vụ có bảo vệ Idempotency, phân loại lỗi Retry/DLQ và ghi Audit Log."""
        idem_key = self.build_idempotency_key(workflow_id, resource_id, logical_window)

        if idem_key in self.completed_store:
            self.audit_log.append(
                correlation_id=correlation_id,
                actor=workflow_id,
                action="EXECUTE_TASK",
                resource_id=resource_id,
                outcome="SKIPPED_IDEMPOTENT",
                detail=f"Reused cached result for key={idem_key}",
            )
            return TaskExecutionResult(
                status="SKIPPED_IDEMPOTENT",
                attempts=0,
                idempotency_key=idem_key,
                output=self.completed_store[idem_key],
            )

        delays: list[float] = []
        last_error = ""
        for attempt in range(self.max_retries + 1):
            try:
                output = task_fn(attempt)
                self.completed_store[idem_key] = output
                self.audit_log.append(
                    correlation_id=correlation_id,
                    actor=workflow_id,
                    action="EXECUTE_TASK",
                    resource_id=resource_id,
                    outcome="SUCCESS",
                    detail=f"Completed on attempt {attempt + 1}",
                )
                return TaskExecutionResult(
                    status="SUCCESS",
                    attempts=attempt + 1,
                    idempotency_key=idem_key,
                    backoff_delays_s=delays,
                    output=output,
                )
            except PermanentError as exc:
                last_error = SecretRedactor.sanitize(str(exc))
                break
            except TransientError as exc:
                last_error = SecretRedactor.sanitize(str(exc))
                if attempt < self.max_retries:
                    delay = compute_backoff_full_jitter(
                        attempt_idx=attempt,
                        base_delay_s=self.base_delay_s,
                        cap_delay_s=self.cap_delay_s,
                        rng=self._rng,
                    )
                    delays.append(delay)

        dlq_item: dict[str, Any] = {
            "workflow_id": workflow_id,
            "resource_id": resource_id,
            "idempotency_key": idem_key,
            "correlation_id": correlation_id,
            "error": last_error,
            "attempts": len(delays) + 1,
        }
        self.dead_letter_queue.append(dlq_item)
        self.alerts.append({"severity": "CRITICAL", **dlq_item})
        self.audit_log.append(
            correlation_id=correlation_id,
            actor=workflow_id,
            action="ROUTE_TO_DLQ",
            resource_id=resource_id,
            outcome="FAILED_DLQ",
            detail=last_error,
        )
        return TaskExecutionResult(
            status="FAILED_DLQ",
            attempts=len(delays) + 1,
            idempotency_key=idem_key,
            backoff_delays_s=delays,
            error=last_error,
        )


def run_scheduled_ops_demo(
    output_dir: str | Path = "artifacts_week7_ops",
) -> dict[str, Any]:
    """Mô phỏng 1 chu kỳ điều phối: CV Alert (Retry thành công + Idempotent) & IDP (Permanent -> DLQ)."""
    out_dir = Path(output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    audit_path = out_dir / "audit_chain_week7.jsonl"
    if audit_path.exists():
        audit_path.unlink()

    audit_log = TamperEvidentAuditLog(audit_path)
    orch = AutomationOpsOrchestrator(
        audit_log=audit_log,
        max_retries=3,
        base_delay_s=2.0,
        cap_delay_s=20.0,
        seed=42,
    )

    # Kịch bản 1: Pipeline CV gửi cảnh báo sang ERP -> lỗi 503 ở lần 1 & 2, thành công ở lần 3
    def _cv_alert_task(attempt: int) -> dict[str, Any]:
        if attempt < 2:
            raise TransientError(
                f"HTTP 503 ERP unavailable while processing rtsp://admin:Pass2026@10.0.0.8/cam1 (try {attempt + 1})"
            )
        return {"ticket_id": "ERP-2026-0042", "cam_id": "CAM-01", "track_id": 42}

    cv_res_first = orch.execute_task(
        workflow_id="cv_safety_daily_dag",
        resource_id="CAM-01_TRACK-42",
        logical_window="2026-12-08T08:00Z",
        correlation_id="corr-cv-001",
        task_fn=_cv_alert_task,
    )

    # Kịch bản 2: Chạy lại đúng sự kiện đó -> bị chặn bởi Idempotency Key (không tạo trùng phiếu)
    cv_res_replay = orch.execute_task(
        workflow_id="cv_safety_daily_dag",
        resource_id="CAM-01_TRACK-42",
        logical_window="2026-12-08T08:00Z",
        correlation_id="corr-cv-001-retry",
        task_fn=_cv_alert_task,
    )

    # Kịch bản 3: Pipeline IDP gặp lỗi 401 (PermanentError) kèm chuỗi bí mật -> Fail-Fast, che khóa, đẩy DLQ
    def _idp_broken_auth(_attempt: int) -> dict[str, Any]:
        raise PermanentError(
            "HTTP 401 Unauthorized using Bearer eyJhbGciOiJIUzI1NiJ9.token and sk-proj-998877665544"
        )

    idp_res = orch.execute_task(
        workflow_id="idp_invoice_nightly_dag",
        resource_id="INV-2026-0088",
        logical_window="2026-12-08",
        correlation_id="corr-idp-088",
        task_fn=_idp_broken_auth,
    )

    chain_ok, chain_head = audit_log.verify_integrity()
    report: dict[str, Any] = {
        "cv_first_run": {
            "status": cv_res_first.status,
            "attempts": cv_res_first.attempts,
            "backoff_delays_s": cv_res_first.backoff_delays_s,
            "output": cv_res_first.output,
        },
        "cv_idempotent_replay": {
            "status": cv_res_replay.status,
            "attempts": cv_res_replay.attempts,
            "output": cv_res_replay.output,
        },
        "idp_permanent_failure": {
            "status": idp_res.status,
            "attempts": idp_res.attempts,
            "sanitized_error": idp_res.error,
        },
        "dlq_count": len(orch.dead_letter_queue),
        "critical_alerts_count": len(orch.alerts),
        "audit_chain_valid": chain_ok,
        "audit_chain_head_hash": chain_head,
    }
    (out_dir / "ops_report_week7.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    return report


if __name__ == "__main__":
    summary = run_scheduled_ops_demo()
    print(json.dumps(summary, indent=2, ensure_ascii=False))
