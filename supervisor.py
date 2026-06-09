#!/usr/bin/env python3
"""
supervisor.py — Auto-restart wrapper for the trading bot.

Runs main.py with auto-restart on crash.
Optionally starts Grafana + Prometheus if the binaries exist.
"""
import subprocess
import sys
import time
import signal
import os


def _find_binary(*candidates: str) -> str | None:
    """Return the first existing binary path, or None."""
    for path in candidates:
        if os.path.exists(path) and os.access(path, os.X_OK):
            return path
    return None


def start_service(name: str, cmd: list[str], logfile: str) -> subprocess.Popen | None:
    """Start a service, return its Popen object (or None if binary missing)."""
    print(f"[supervisor] Starting {name}...")
    os.makedirs(os.path.dirname(logfile) or ".", exist_ok=True)
    with open(logfile, "a") as log:
        log.write(f"\n--- {name} started at {time.strftime('%Y-%m-%d %H:%M:%S')} ---\n")
        proc = subprocess.Popen(
            cmd,
            stdout=log, stderr=log,
            preexec_fn=os.setsid,
        )
    print(f"[supervisor] {name} PID={proc.pid}")
    return proc


def main():
    args = sys.argv[1:] if len(sys.argv) > 1 else []
    bot_cmd = [sys.executable, "main.py"] + args

    services: list[subprocess.Popen] = []

    # ── Optional: Grafana ──
    grafana_bin = _find_binary(
        "/tmp/grafana-v11.5.2/bin/grafana",
        "/usr/bin/grafana",
        "/usr/share/grafana/bin/grafana",
    )
    grafana_cfg = "/tmp/grafana.ini"
    if grafana_bin and os.path.exists(grafana_cfg):
        svc = start_service("Grafana", [grafana_bin, "server", "--config=" + grafana_cfg, "--homepath=" + os.path.dirname(os.path.dirname(grafana_bin))], "/tmp/grafana.log")
        if svc:
            services.append(svc)
    else:
        print("[supervisor] Grafana not found, skipping (set up manually if needed)")

    # ── Optional: Prometheus ──
    prom_bin = _find_binary(
        "/tmp/prometheus-3.4.0.linux-amd64/prometheus",
        "/usr/bin/prometheus",
    )
    prom_cfg = "/tmp/prometheus.yml"
    prom_data = "/tmp/prometheus-data"
    if prom_bin and os.path.exists(prom_cfg):
        os.makedirs(prom_data, exist_ok=True)
        svc = start_service("Prometheus", [prom_bin, "--config.file=" + prom_cfg, "--storage.tsdb.path=" + prom_data, "--web.listen-address=:9090"], "/tmp/prometheus.log")
        if svc:
            services.append(svc)
    else:
        print("[supervisor] Prometheus not found, skipping")

    # ── Bot (always) ──
    print(f"[supervisor] Starting bot: {' '.join(bot_cmd)}")
    while True:
        try:
            proc = subprocess.run(bot_cmd)
            if proc.returncode == 0:
                print("[supervisor] Bot exited cleanly, stopping services.")
                break
            print(f"[supervisor] Bot crashed (code {proc.returncode}), restarting in 5s...")
            time.sleep(5)
        except KeyboardInterrupt:
            print("[supervisor] Stopped by user.")
            break

    # Cleanup
    for svc in services:
        try:
            os.killpg(os.getpgid(svc.pid), signal.SIGTERM)
            print(f"[supervisor] Stopped PID {svc.pid}")
        except Exception:
            pass


if __name__ == "__main__":
    main()
