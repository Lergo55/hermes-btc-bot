#!/usr/bin/env python3
"""
infra/start_services.py — 启动机器人配套服务 (Grafana + Prometheus)

用法:
  python3 infra/start_services.py               # 启动所有服务
  python3 infra/start_services.py --status       # 查看运行状态
  python3 infra/start_services.py --stop         # 停止所有服务
"""
import os, sys, signal, subprocess, time, socket

GRAFANA_HOME = "/tmp/grafana-v11.5.2"
PROMETHEUS_HOME = "/tmp/prometheus-3.4.0.linux-amd64"
PROMETHEUS_DATA = "/tmp/prometheus-data"
PROMETHEUS_CONFIG = "/tmp/prometheus.yml"
LOG_DIR = "/tmp"

PID_FILE = "/tmp/.bot_services.pid"
SERVICES = {
    "prometheus": {
        "cmd": [f"{PROMETHEUS_HOME}/prometheus",
                f"--config.file={PROMETHEUS_CONFIG}",
                f"--storage.tsdb.path={PROMETHEUS_DATA}",
                "--web.listen-address=:9090"],
        "log": f"{LOG_DIR}/prometheus.log",
        "port": 9090,
    },
    "grafana": {
        "cmd": [f"{GRAFANA_HOME}/bin/grafana", "server",
                f"--homepath={GRAFANA_HOME}"],
        "log": f"{LOG_DIR}/grafana.log",
        "port": 3000,
    },
}

def port_open(port):
    s = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
    try:
        s.connect(("127.0.0.1", port))
        s.close()
        return True
    except:
        s.close()
        return False

def start_service(name, cfg):
    if port_open(cfg["port"]):
        print(f"  ✅ {name} 已在运行 (:{cfg['port']})")
        return True
    with open(cfg["log"], "a") as log:
        proc = subprocess.Popen(
            cfg["cmd"], stdout=log, stderr=log,
            preexec_fn=os.setsid,
            env={**os.environ, "HOME": os.environ.get("HOME", "/tmp")},
        )
    time.sleep(3)
    if port_open(cfg["port"]):
        print(f"  ✅ {name} 已启动 (PID={proc.pid}, :{cfg['port']})")
        return True
    else:
        print(f"  ❌ {name} 启动失败, 查看日志: {cfg['log']}")
        return False

def stop_services():
    if os.path.exists(PID_FILE):
        with open(PID_FILE) as f:
            pids = [int(p) for p in f.read().strip().split()]
        for pid in pids:
            try:
                os.killpg(os.getpgid(pid), signal.SIGTERM)
                print(f"  已停止 PID={pid}")
            except: pass
        os.remove(PID_FILE)
    # 也杀孤儿进程
    for name, cfg in SERVICES.items():
        if port_open(cfg["port"]):
            os.system(f"fuser -k {cfg['port']}/tcp 2>/dev/null")
            print(f"  已停止 :{cfg['port']} ({name})")
    print("  全部服务已停止")

def status():
    print("服务状态:")
    for name, cfg in SERVICES.items():
        if port_open(cfg["port"]):
            print(f"  ✅ {name:12s} :{cfg['port']}")
        else:
            print(f"  ❌ {name:12s} :{cfg['port']} (未运行)")
    if port_open(8000):
        print(f"  ✅ bot:8000")
    else:
        print(f"  ❌ bot:8000 (机器人未运行)")

def main():
    action = sys.argv[1] if len(sys.argv) > 1 else "start"

    if action == "--stop" or action == "stop":
        stop_services()
    elif action == "--status" or action == "status":
        status()
    else:
        print("启动配套服务...")
        pids = []
        for name, cfg in SERVICES.items():
            if start_service(name, cfg):
                # 找 PID
                r = os.popen(f"lsof -i :{cfg['port']} -t 2>/dev/null").read().strip()
                if r:
                    pids.extend(r.split("\n"))
        if pids:
            with open(PID_FILE, "w") as f:
                f.write("\n".join(pids))
        status()
        print(f"\nGrafana:   http://localhost:3000  (admin/admin)")
        print(f"Prometheus: http://localhost:9090")

if __name__ == "__main__":
    main()
