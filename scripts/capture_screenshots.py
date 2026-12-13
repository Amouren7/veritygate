r"""Drive the observatory with a headless browser and capture screenshots.

The script seeds a deterministic demo ledger, starts the FastAPI app on a
loopback port, exercises every view on desktop and mobile viewports, records
console/page errors, and writes docs/screenshots/ui_verification.json.

Usage (from the repository root):

    .\.venv\Scripts\python.exe scripts/capture_screenshots.py

Exit code 0 means every view rendered, the interactions worked, and no console
error was observed. The browser is a locally installed Edge or Chrome channel;
nothing is downloaded.
"""

from __future__ import annotations

import json
import os
import socket
import subprocess
import sys
import tempfile
import time
import urllib.error
import urllib.request
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SERVER_PY = ROOT / ".venv" / "Scripts" / "python.exe"
if not SERVER_PY.is_file():
    SERVER_PY = Path(sys.executable)

SHOTS_DIR = ROOT / "docs" / "screenshots"
TEMP_DIR = Path(
    os.environ.get("VERITYGATE_UI_TEMP")
    or (Path(tempfile.gettempdir()) / "veritygate-ui")
)
DEMO_DB = TEMP_DIR / "demo.db"
SERVER_LOG = TEMP_DIR / "server.log"

PORT = int(os.environ.get("VERITYGATE_UI_PORT", "8765"))
BASE_URL = f"http://127.0.0.1:{PORT}"

RISKY_DRAFT = (
    "The migration will definitely finish by 2026-04-30. "
    "We are 100% certain the team can absorb the work. "
    "The rollout has a 73.6% chance of success and will save $1,284,537 in the first year. "
    "The board will approve the budget because the ROI is obvious."
)

VIEWS = ("playground", "calibration", "ledger", "benchmark")


def log(message: str) -> None:
    print(f"[capture] {message}", flush=True)


def wait_for_health(timeout: float = 45.0) -> None:
    deadline = time.time() + timeout
    last_error: Exception | None = None
    while time.time() < deadline:
        try:
            with urllib.request.urlopen(f"{BASE_URL}/api/health", timeout=2) as response:
                if response.status == 200:
                    return
        except (urllib.error.URLError, ConnectionError, TimeoutError) as exc:
            last_error = exc
        time.sleep(0.4)
    raise RuntimeError(f"server did not become healthy at {BASE_URL}: {last_error}")


def port_is_free(port: int) -> bool:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as probe:
        probe.settimeout(0.5)
        return probe.connect_ex(("127.0.0.1", port)) != 0


def seed_demo() -> None:
    TEMP_DIR.mkdir(parents=True, exist_ok=True)
    if DEMO_DB.exists():
        DEMO_DB.unlink()
    env = dict(os.environ)
    env["TEMP"] = str(TEMP_DIR)
    env["TMP"] = str(TEMP_DIR)
    subprocess.run(
        [str(SERVER_PY), str(ROOT / "scripts" / "seed_demo.py"), "--db", str(DEMO_DB), "--reset"],
        cwd=str(ROOT),
        env=env,
        check=True,
    )


def start_server() -> subprocess.Popen:
    env = dict(os.environ)
    env["VERITYGATE_DB"] = str(DEMO_DB)
    env["PYTHONUNBUFFERED"] = "1"
    env["TEMP"] = str(TEMP_DIR)
    env["TMP"] = str(TEMP_DIR)
    log_file = open(SERVER_LOG, "w", encoding="utf-8")
    process = subprocess.Popen(
        [
            str(SERVER_PY),
            "-m",
            "uvicorn",
            "veritygate.web.app:create_app",
            "--factory",
            "--host",
            "127.0.0.1",
            "--port",
            str(PORT),
            "--log-level",
            "warning",
        ],
        cwd=str(ROOT),
        env=env,
        stdout=log_file,
        stderr=subprocess.STDOUT,
        creationflags=getattr(subprocess, "CREATE_NEW_PROCESS_GROUP", 0),
    )
    process._verity_log = log_file  # type: ignore[attr-defined]
    return process


def stop_server(process: subprocess.Popen) -> None:
    if process.poll() is not None:
        return
    try:
        process.terminate()
        process.wait(timeout=8)
    except subprocess.TimeoutExpired:
        process.kill()
        process.wait(timeout=5)
    log_file = getattr(process, "_verity_log", None)
    if log_file is not None:
        log_file.close()


def launch_browser(playwright):
    attempts = [
        ("msedge", {"channel": "msedge"}),
        ("chrome", {"channel": "chrome"}),
        ("chrome-path", {"executable_path": r"C:\Program Files\Google\Chrome\Application\chrome.exe"}),
        ("edge-path", {"executable_path": r"C:\Program Files (x86)\Microsoft\Edge\Application\msedge.exe"}),
    ]
    errors: list[str] = []
    for name, kwargs in attempts:
        try:
            browser = playwright.chromium.launch(headless=True, args=["--disable-gpu"], **kwargs)
            log(f"browser launched via {name}")
            return browser, name
        except Exception as exc:  # noqa: BLE001 - report every attempt
            errors.append(f"{name}: {exc}")
    raise RuntimeError("could not launch a local browser:\n" + "\n".join(errors))


def attach_error_capture(page, sink: dict) -> None:
    def on_console(message) -> None:
        if message.type == "error":
            text = message.text
            if "favicon" in text.lower():
                return
            sink["console_errors"].append(text)

    def on_page_error(error) -> None:
        sink["page_errors"].append(str(error))

    def on_request_failed(request) -> None:
        failure = request.failure or ""
        if "favicon" in request.url.lower():
            return
        sink["failed_requests"].append(f"{request.url} :: {failure}")

    page.on("console", on_console)
    page.on("pageerror", on_page_error)
    page.on("requestfailed", on_request_failed)


def open_view(page, view: str, anchor: str) -> None:
    page.goto(f"{BASE_URL}/#/{view}", wait_until="domcontentloaded", timeout=30000)
    page.wait_for_selector(f'[data-testid="{anchor}"]', timeout=20000)
    page.wait_for_timeout(450)


def run_playground(page) -> dict:
    page.fill('[data-testid="draft-input"]', RISKY_DRAFT)
    policy = page.query_selector('[data-testid="policy-select"]')
    if policy is not None:
        try:
            policy.select_option("advisory_decision")
        except Exception:
            pass
    toggle = page.query_selector('[data-testid="rewrite-toggle"]')
    if toggle is not None and not toggle.is_checked():
        toggle.check()
    page.click('[data-testid="run-gate"]')
    page.wait_for_selector('[data-testid="result-summary"]', timeout=20000)
    page.wait_for_selector('[data-testid="claim-card"]', timeout=20000)
    page.wait_for_timeout(400)
    return {
        "claims": page.locator('[data-testid="claim-card"]').count(),
        "violations": page.locator('[data-testid="violation-item"]').count(),
        "rewrite_present": page.locator('[data-testid="rewrite-output"]').count() > 0,
    }


def settle_first_pending(page) -> dict:
    row = page.query_selector('[data-testid="ledger-row"][data-status="pending"]')
    if row is None:
        return {"settled": False, "reason": "no pending row"}
    row.click()
    page.click('[data-testid="ledger-row"][data-status="pending"] [data-testid="verify-button"]')
    page.wait_for_selector('[data-testid="verify-outcome"]', timeout=10000)
    page.select_option('[data-testid="verify-outcome"]', "confirmed")
    page.click('[data-testid="verify-confirm"]')
    page.wait_for_function(
        """() => {
            const rows = document.querySelectorAll('[data-testid="ledger-row"][data-status="confirmed"]');
            return rows.length > 0;
        }""",
        timeout=15000,
    )
    page.wait_for_timeout(400)
    return {"settled": True, "confirmed_rows": page.locator('[data-testid="ledger-row"][data-status="confirmed"]').count()}


def chart_geometry(page, test_id: str) -> int:
    locator = page.locator(f'[data-testid="{test_id}"]')
    if locator.count() == 0:
        return 0
    element = locator.first
    return element.evaluate(
        "el => el.querySelectorAll('path,circle,line,rect,polyline').length"
    )


def layout_report(page, test_id: str | None = None) -> dict:
    """Record page and chart fit at the current viewport."""
    report = page.evaluate(
        """() => ({
            scrollWidth: document.documentElement.scrollWidth,
            clientWidth: document.documentElement.clientWidth,
            innerWidth: window.innerWidth,
            pageOverflow: document.documentElement.scrollWidth > window.innerWidth + 1,
        })"""
    )
    if test_id and page.locator(f'[data-testid="{test_id}"]').count():
        report["elementFits"] = page.eval_on_selector(
            f'[data-testid="{test_id}"]',
            """el => {
                const rect = el.getBoundingClientRect();
                return rect.left >= -1 && rect.right <= window.innerWidth + 1;
            }""",
        )
    else:
        report["elementFits"] = None
    return report


def capture_view(page, view: str, name: str, sink: dict) -> dict:
    anchor = {
        "playground": "draft-input",
        "calibration": "reliability-chart",
        "ledger": "ledger-row",
        "benchmark": "benchmark-chart",
    }[view]
    started = time.time()
    open_view(page, view, anchor)

    details: dict = {"view": view, "load_ms": int((time.time() - started) * 1000)}
    if view == "playground":
        details.update(run_playground(page))
    elif view == "calibration":
        details["reliability_points"] = chart_geometry(page, "reliability-chart")
        details["trend_points"] = chart_geometry(page, "trend-chart")
        details["brief_present"] = page.locator('[data-testid="calibration-brief"]').count() > 0
    elif view == "ledger":
        details["rows"] = page.locator('[data-testid="ledger-row"]').count()
        details["pending_rows"] = page.locator('[data-testid="ledger-row"][data-status="pending"]').count()
    else:
        details["chart_bars"] = chart_geometry(page, "benchmark-chart")
        details["table_rows"] = page.locator('[data-testid="benchmark-table"] tr').count()

    target = SHOTS_DIR / f"{view}-{name}.png"
    page.screenshot(path=str(target), full_page=True)
    details["screenshot"] = str(target.relative_to(ROOT)).replace("\\", "/")
    details["console_errors"] = list(sink["console_errors"])
    sink["views"].append(details)
    log(f"{name}/{view} captured in {details['load_ms']} ms")
    return details


def verify_desktop(browser, sink: dict) -> None:
    ctx = browser.new_context(viewport={"width": 1440, "height": 900}, device_scale_factor=1)
    page = ctx.new_page()
    attach_error_capture(page, sink)

    open_view(page, "playground", "draft-input")
    result = run_playground(page)
    assert result["claims"] > 0, "playground rendered no claim cards"
    assert result["violations"] > 0, "playground rendered no violations"
    page.screenshot(path=str(SHOTS_DIR / "playground-desktop.png"), full_page=True)
    sink["views"].append(
        {
            "view": "playground",
            "viewport": "desktop",
            "claims": result["claims"],
            "violations": result["violations"],
            "screenshot": "docs/screenshots/playground-desktop.png",
        }
    )

    for view, anchor in (
        ("calibration", "reliability-chart"),
        ("ledger", "ledger-row"),
        ("benchmark", "benchmark-chart"),
    ):
        open_view(page, view, anchor)
        page.wait_for_timeout(500)
        extra: dict = {}
        if view == "calibration":
            extra["reliability_geometry"] = chart_geometry(page, "reliability-chart")
            extra["trend_geometry"] = chart_geometry(page, "trend-chart")
            extra["layout"] = layout_report(page)
            assert extra["reliability_geometry"] >= 3, "reliability chart has no geometry"
            assert extra["trend_geometry"] >= 2, "trend chart has no geometry"
        elif view == "ledger":
            extra["rows"] = page.locator('[data-testid="ledger-row"]').count()
            extra["layout"] = layout_report(page)
            assert extra["rows"] > 0, "ledger table is empty with seeded data"
            extra.update(settle_first_pending(page))
            assert extra.get("settled") is True, "could not settle a pending prediction"
        else:
            extra["bars"] = chart_geometry(page, "benchmark-chart")
            extra["layout"] = layout_report(page, "benchmark-chart")
            assert extra["bars"] >= 4, "benchmark chart has no bars"
        assert extra["layout"]["pageOverflow"] is False, f"{view} overflows at desktop width"
        assert extra["layout"]["elementFits"] is not False, f"{view} chart is clipped at desktop width"
        page.screenshot(path=str(SHOTS_DIR / f"{view}-desktop.png"), full_page=True)
        sink["views"].append(
            {
                "view": view,
                "viewport": "desktop",
                **extra,
                "screenshot": f"docs/screenshots/{view}-desktop.png",
            }
        )
    ctx.close()


def verify_mobile(browser, sink: dict) -> None:
    ctx = browser.new_context(
        viewport={"width": 390, "height": 844},
        device_scale_factor=2,
        is_mobile=True,
        has_touch=True,
    )
    page = ctx.new_page()
    attach_error_capture(page, sink)
    for view, anchor in (
        ("playground", "draft-input"),
        ("calibration", "reliability-chart"),
        ("ledger", "ledger-row"),
        ("benchmark", "benchmark-chart"),
    ):
        open_view(page, view, anchor)
        page.wait_for_timeout(500)
        extra: dict = {}
        if view == "playground":
            extra.update(run_playground(page))
            extra["layout"] = layout_report(page)
            page.screenshot(path=str(SHOTS_DIR / "playground-mobile.png"), full_page=True)
        else:
            if view == "calibration":
                extra["reliability_geometry"] = chart_geometry(page, "reliability-chart")
                extra["layout"] = layout_report(page, "reliability-chart")
            elif view == "ledger":
                extra["rows"] = page.locator('[data-testid="ledger-row"]').count()
                extra["layout"] = layout_report(page)
            else:
                extra["bars"] = chart_geometry(page, "benchmark-chart")
                extra["layout"] = layout_report(page, "benchmark-chart")
            page.screenshot(
                path=str(SHOTS_DIR / f"{view}-mobile.png"),
                full_page=view != "ledger",
            )
        assert extra["layout"]["pageOverflow"] is False, f"{view} overflows at 390px"
        assert extra["layout"]["elementFits"] is not False, f"{view} chart is clipped at 390px"
        sink["views"].append(
            {
                "view": view,
                "viewport": "mobile",
                **extra,
                "screenshot": f"docs/screenshots/{view}-mobile.png",
            }
        )
    ctx.close()


def main() -> int:
    SHOTS_DIR.mkdir(parents=True, exist_ok=True)
    TEMP_DIR.mkdir(parents=True, exist_ok=True)
    if not port_is_free(PORT):
        log(f"port {PORT} is already in use; stop the other process first")
        return 2

    seed_demo()
    server = start_server()
    sink: dict = {
        "generated_at": datetime.now(timezone.utc).replace(microsecond=0).isoformat().replace("+00:00", "Z"),
        "base_url": BASE_URL,
        "console_errors": [],
        "page_errors": [],
        "failed_requests": [],
        "views": [],
        "ok": False,
    }
    try:
        wait_for_health()
        from playwright.sync_api import sync_playwright

        with sync_playwright() as playwright:
            browser, browser_name = launch_browser(playwright)
            sink["browser_name"] = browser_name
            verify_desktop(browser, sink)
            verify_mobile(browser, sink)
            browser.close()

        sink["ok"] = not sink["console_errors"] and not sink["page_errors"]
        output = SHOTS_DIR / "ui_verification.json"
        output.write_text(json.dumps(sink, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
        log(f"console errors: {len(sink['console_errors'])}, page errors: {len(sink['page_errors'])}")
        log(f"report written to {output}")
        if not sink["ok"]:
            for item in sink["console_errors"]:
                log(f"console: {item}")
            for item in sink["page_errors"]:
                log(f"pageerror: {item}")
            return 1
        return 0
    except Exception as exc:  # noqa: BLE001
        sink["ok"] = False
        sink["fatal"] = str(exc)
        (SHOTS_DIR / "ui_verification.json").write_text(
            json.dumps(sink, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
        )
        log(f"FAILED: {exc}")
        try:
            if SERVER_LOG.exists():
                tail = SERVER_LOG.read_text(encoding="utf-8", errors="replace")[-4000:]
                log("server log tail:\n" + tail)
        except OSError:
            pass
        return 1
    finally:
        stop_server(server)


if __name__ == "__main__":
    raise SystemExit(main())
