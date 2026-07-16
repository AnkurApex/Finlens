from __future__ import annotations

from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]


def main() -> int:
    required = [
        ROOT / "api-gateway/src/main/java/com/finlens/FinLensApiGatewayApplication.java",
        ROOT / "api-gateway/src/main/java/com/finlens/controller/FinLensController.java",
        ROOT / "api-gateway/src/main/java/com/finlens/service/FinLensMlService.java",
        ROOT / "api-gateway/src/main/java/com/finlens/service/EvalReportService.java",
        ROOT / "api-gateway/src/main/resources/application.yml",
        ROOT / "ml-service/observability/langfuse_config.py",
        ROOT / "ml-service/retrieval/semantic_cache.py",
    ]
    missing = [str(path) for path in required if not path.exists()]
    assert not missing, "missing Phase 5 files: " + ", ".join(missing)
    pom = (ROOT / "api-gateway/pom.xml").read_text(encoding="utf-8")
    assert "spring-boot-starter-webflux" in pom
    assert "spring-boot-starter-validation" in pom
    print("[PASS] Phase 5 gateway/observability/cache scaffold verified")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
