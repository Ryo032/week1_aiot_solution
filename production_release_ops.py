from __future__ import annotations

import hashlib
import json
import math
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Any

SEMVER_PATTERN = re.compile(r"^v(?P<major>\d+)\.(?P<minor>\d+)\.(?P<patch>\d+)$")


@dataclass(frozen=True)
class ImageRelease:
    """Bản phát hành Docker Image bất biến (SemVer Tag + SHA-256 Digest)."""

    tag: str
    digest: str
    cve_high_critical_fixed: int = 0

    def validate(self) -> None:
        """Chặn tag ':latest', sai chuẩn SemVer, thiếu digest sha256 hoặc còn CVE đã có bản vá."""
        if (
            self.tag == "latest"
            or not SEMVER_PATTERN.match(self.tag)
            or not self.digest.startswith("sha256:")
            or self.cve_high_critical_fixed > 0
        ):
            raise ValueError(f"Invalid release tag/digest or unpatched CVEs: {self.tag}")


class DeploymentRollbackManager:
    """Quản lý lịch sử triển khai Production và quay lui tức thì theo bản bất biến."""

    def __init__(self) -> None:
        self.history: list[ImageRelease] = []
        self.active_release: ImageRelease | None = None

    def deploy(self, release: ImageRelease) -> ImageRelease:
        release.validate()
        self.history.append(release)
        self.active_release = release
        return release

    def rollback_to_previous(self) -> ImageRelease:
        """Quay lui ngay lập tức về bản ổn định liền trước mà không cần build lại Image."""
        if len(self.history) < 2:
            raise RuntimeError("No previous stable release available for rollback.")
        previous = self.history[-2]
        self.active_release = previous
        return previous


class GitFlowReleaseSimulator:
    """Mô phỏng trạng thái nhánh main/develop qua 1 chu kỳ Release và 1 chu kỳ Hotfix."""

    def __init__(self, initial_tag: str = "v1.3.3") -> None:
        self.main_commits: list[str] = [f"init:{initial_tag}"]
        self.develop_commits: list[str] = [f"init:{initial_tag}"]
        self.tags: list[str] = [initial_tag]

    def run_release(
        self,
        new_tag: str,
        feature_commits: list[str],
        qa_fix: str,
    ) -> dict[str, Any]:
        """Chu kỳ Release: develop -> release/x.y.0 -> main (+ Tag) -> back-merge develop."""
        if not SEMVER_PATTERN.match(new_tag):
            raise ValueError(f"Tag {new_tag} must follow SemVer vX.Y.Z")
        self.develop_commits.extend(feature_commits)
        release_branch = [*self.develop_commits, qa_fix]
        self.main_commits.extend([c for c in release_branch if c not in self.main_commits])
        self.tags.append(new_tag)
        if qa_fix not in self.develop_commits:
            self.develop_commits.append(qa_fix)
        return {
            "branch": f"release/{new_tag.lstrip('v')}",
            "tag": new_tag,
            "back_merged_to_develop": qa_fix in self.develop_commits,
        }

    def run_hotfix(
        self,
        patch_tag: str,
        hotfix_commit: str,
        back_merge: bool = True,
    ) -> dict[str, Any]:
        """Chu kỳ Hotfix: tách từ main -> vá khẩn cấp -> main (+ Patch Tag) -> back-merge develop."""
        if not SEMVER_PATTERN.match(patch_tag):
            raise ValueError(f"Tag {patch_tag} must follow SemVer vX.Y.Z")
        self.main_commits.append(hotfix_commit)
        self.tags.append(patch_tag)
        if back_merge and hotfix_commit not in self.develop_commits:
            self.develop_commits.append(hotfix_commit)
        return {
            "branch": f"hotfix/{patch_tag.lstrip('v')}",
            "tag": patch_tag,
            "back_merged_to_develop": hotfix_commit in self.develop_commits,
        }


def verify_backup_integrity(backup_file: Path, expected_sha256: str) -> bool:
    """Kiểm chứng toàn vẹn mã băm SHA-256 của tệp sao lưu trước khi diễn tập Restore Drill."""
    actual = hashlib.sha256(backup_file.read_bytes()).hexdigest()
    return actual == expected_sha256


def evaluate_backup_dr_sla(
    db_size_mb: float,
    compressed_backup_mb: float,
    network_mbps: float,
    restore_speed_mb_s: float,
    rto_sla_minutes: float = 15.0,
    detect_and_verify_minutes: float = 4.0,
) -> dict[str, Any]:
    """Ước lượng thời gian khôi phục thực tế (RTO) và đối chiếu cam kết SLA."""
    download_speed_mb_s = network_mbps / 8.0
    download_min = (compressed_backup_mb / download_speed_mb_s) / 60.0
    restore_min = (db_size_mb / restore_speed_mb_s) / 60.0
    total_rto_min = round(detect_and_verify_minutes + download_min + restore_min, 2)
    return {
        "download_minutes": round(download_min, 2),
        "restore_minutes": round(restore_min, 2),
        "estimated_rto_minutes": total_rto_min,
        "meets_rto_sla": total_rto_min <= rto_sla_minutes,
    }


def calculate_k8s_rolling_update(
    replicas: int,
    max_surge_pct: float = 0.25,
    max_unavailable_pct: float = 0.25,
) -> dict[str, int]:
    """Tính biên Pod trong pha RollingUpdate của K8s (surge làm tròn lên, unavailable làm tròn xuống)."""
    if replicas < 1:
        raise ValueError("replicas must be >= 1")
    max_surge = math.ceil(replicas * max_surge_pct)
    max_unavailable = math.floor(replicas * max_unavailable_pct)
    return {
        "replicas": replicas,
        "max_surge": max_surge,
        "max_unavailable": max_unavailable,
        "max_pods_total": replicas + max_surge,
        "min_pods_ready": max(0, replicas - max_unavailable),
    }


def audit_prod_compose_hardening(compose_path: str | Path) -> dict[str, bool]:
    """Kiểm toán tĩnh tệp docker-compose.prod.yml theo tiêu chuẩn vận hành Production."""
    content = Path(compose_path).read_text(encoding="utf-8")
    return {
        "no_latest_tag": ":latest" not in content,
        "has_cpu_limit": "cpus:" in content,
        "has_mem_and_swap_limit": ("mem_limit:" in content and "memswap_limit:" in content),
        "has_pids_limit": "pids_limit:" in content,
        "has_restart_policy": "restart:" in content,
        "has_healthcheck": "healthcheck:" in content,
    }


def run_production_release_demo(
    output_dir: str | Path = "artifacts_week7_prod",
) -> dict[str, Any]:
    """Chạy mô phỏng trọn vẹn: Release v1.4.0 -> Rollback -> Hotfix v1.4.1 -> DR Backup & K8s."""
    out_dir = Path(output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    # 1. Mô phỏng Git Flow: 1 chu kỳ Release (v1.4.0) + 1 chu kỳ Hotfix (v1.4.1)
    git_sim = GitFlowReleaseSimulator(initial_tag="v1.3.3")
    rel_info = git_sim.run_release(
        new_tag="v1.4.0",
        feature_commits=["feat: onnx-int8", "feat: bytetrack", "feat: audit-chain"],
        qa_fix="fix(release): clamp backoff cap",
    )
    hotfix_info = git_sim.run_hotfix(
        patch_tag="v1.4.1",
        hotfix_commit="fix(hotfix): guard empty rtsp frame",
        back_merge=True,
    )

    # 2. Mô phỏng Deploy -> Rollback về bản ổn định -> Deploy bản vá Hotfix
    mgr = DeploymentRollbackManager()
    mgr.deploy(ImageRelease(tag="v1.3.3", digest="sha256:aaa111"))
    mgr.deploy(ImageRelease(tag="v1.4.0", digest="sha256:bbb222"))
    rolled_back = mgr.rollback_to_previous()
    hotfix_deployed = mgr.deploy(ImageRelease(tag="v1.4.1", digest="sha256:ccc333"))

    # 3. Kiểm chứng Backup SHA-256 + RTO SLA + Kubernetes Rolling Update
    backup_file = out_dir / "pg_backup_20261202.sql.gz"
    backup_file.write_bytes(b"MOCK_PG_DUMP_WEEK7_PRODUCTION_ARCHIVE")
    expected_hash = hashlib.sha256(backup_file.read_bytes()).hexdigest()

    dr_sla = evaluate_backup_dr_sla(
        db_size_mb=12000.0,
        compressed_backup_mb=3000.0,
        network_mbps=100.0,
        restore_speed_mb_s=40.0,
        rto_sla_minutes=15.0,
    )
    k8s_plan = calculate_k8s_rolling_update(replicas=6, max_surge_pct=0.25, max_unavailable_pct=0.25)

    report: dict[str, Any] = {
        "git_flow_release": rel_info,
        "git_flow_hotfix": hotfix_info,
        "rollback_target_tag": rolled_back.tag,
        "final_active_tag": hotfix_deployed.tag,
        "backup_checksum_valid": verify_backup_integrity(backup_file, expected_hash),
        "dr_sla": dr_sla,
        "k8s_rolling_update_plan": k8s_plan,
    }
    (out_dir / "prod_release_report_week7.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    return report


if __name__ == "__main__":
    summary = run_production_release_demo()
    print(json.dumps(summary, indent=2, ensure_ascii=False))
