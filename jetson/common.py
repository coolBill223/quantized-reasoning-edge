"""llama-server process, HTTP calls and device info shared by measure_idle.py and eval_power.py (stdlib only)."""
import json
import os
import subprocess
import time
import urllib.request

HERE = os.path.dirname(os.path.abspath(__file__))
DEFAULT_SERVER = os.path.expanduser("~/llama.cpp/build/bin/llama-server")   # build_llama.sh default


def add_server_args(p):
    p.add_argument("--server", default=DEFAULT_SERVER, help="llama-server binary (build_llama.sh)")
    p.add_argument("--gguf", required=True)
    p.add_argument("--max_model_length", type=int, default=32768, help="context per slot")
    p.add_argument("--parallel", type=int, default=1, help="server slots = requests in flight; 1 = exclusive energy")
    p.add_argument("--port", type=int, default=8090)
    p.add_argument("--ngl", type=int, default=999, help="layers on the GPU (all)")
    p.add_argument("--tegrastats", default="tegrastats", help="command (fake_tegrastats.py to dry-run elsewhere)")
    p.add_argument("--interval_ms", type=int, default=100, help="tegrastats sampling interval")
    p.add_argument("--cache_ram", type=int, default=None,
                   help="llama-server --cache-ram MiB (host prompt cache, default 8192 if not given; 0 = off). "
                        "The 7B run needs 0: weights + KV + 8 GiB of cached prompts exceed 16 GB -> OOM")


def post(port, path, body, timeout=6 * 3600):
    req = urllib.request.Request(f"http://127.0.0.1:{port}{path}", data=json.dumps(body).encode(),
                                 headers={"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=timeout) as r:
        return json.loads(r.read())


def start_server(args, log_path):
    """Same server settings as the workstation runs (scripts/generate_gguf.py)."""
    cmd = [args.server, "-m", args.gguf, "--port", str(args.port), "--host", "127.0.0.1",
           "-ngl", str(args.ngl), "-fa", "on",
           "-c", str(args.max_model_length * args.parallel), "-np", str(args.parallel),
           "--no-kv-unified", "--no-context-shift", "--cache-type-k", "f16", "--cache-type-v", "f16",
           "--no-webui", "--metrics"]
    if getattr(args, "cache_ram", None) is not None:
        cmd += ["--cache-ram", str(args.cache_ram)]
    print(" ".join(cmd), flush=True)
    proc = subprocess.Popen(cmd, stdout=open(log_path, "a"), stderr=subprocess.STDOUT)
    for _ in range(900):
        if proc.poll() is not None:
            raise RuntimeError(f"llama-server exited with {proc.returncode}, see {log_path}")
        try:
            with urllib.request.urlopen(f"http://127.0.0.1:{args.port}/health", timeout=2) as r:
                if r.status == 200:
                    return proc
        except OSError:
            pass
        time.sleep(1)
    proc.terminate()
    raise RuntimeError(f"llama-server not healthy after 900 s, see {log_path}")


def stop_server(proc):
    proc.terminate()
    try:
        proc.wait(timeout=60)
    except subprocess.TimeoutExpired:
        proc.kill()


def device_info():
    """Power mode and versions, recorded next to every measurement."""
    def run(cmd):
        try:
            return subprocess.run(cmd, capture_output=True, text=True, timeout=10).stdout.strip()
        except (OSError, subprocess.SubprocessError):
            return None

    def read(path):
        try:
            return open(path).read().strip()
        except OSError:
            return None

    return {"hostname": os.uname().nodename, "model": read("/proc/device-tree/model"),
            "l4t": read("/etc/nv_tegra_release"), "nvpmodel": run(["nvpmodel", "-q"]),
            "time": time.strftime("%Y-%m-%d %H:%M:%S")}
