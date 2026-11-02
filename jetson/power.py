"""tegrastats power sampling and energy integration (standard library only).

tegrastats prints one line per interval, e.g. on Orin NX / Orin Nano
  ... VDD_IN 5276mW/5276mW VDD_CPU_GPU_CV 556mW/556mW VDD_SOC 1430mW/1430mW
and on AGX Orin VDD_GPU_SOC / VDD_CPU_CV / VIN_SYS_5V0 / VDDQ_VDD2_1V8AO. The first number of each pair is
the instantaneous power. Its own timestamps have 1 s resolution, so each line is stamped with time.time()
when it arrives; tegrastats runs on a pseudo-terminal so that its output is line-buffered.
The *total* is VDD_IN (module input) if present, else the sum of all rails (AGX Orin: no single input rail).
"""
import os
import pty
import re
import subprocess
import threading
import time

RAIL = re.compile(r"\b((?:VDD|VIN|POM|VDDQ)[A-Z0-9_]*) (\d+)(?:mW)?/(\d+)(?:mW)?")


def parse(line):
    """{rail: mW} from one tegrastats line, plus 'total'; {} if the line has no power rails."""
    rails = {name: int(now) for name, now, _ in RAIL.findall(line)}
    if rails:
        rails["total"] = rails["VDD_IN"] if "VDD_IN" in rails else sum(rails.values())
    return rails


class Tegrastats:
    """Background tegrastats; samples = [(time.time(), {rail: mW})]. Raw lines go to log_path with the stamp."""

    def __init__(self, interval_ms=100, cmd="tegrastats", log_path=None):
        self.cmd, self.interval_ms, self.log_path = cmd, interval_ms, log_path
        self.samples, self.lock = [], threading.Lock()

    def start(self):
        master, slave = pty.openpty()
        self.proc = subprocess.Popen(self.cmd.split() + ["--interval", str(self.interval_ms)],
                                     stdout=slave, stderr=subprocess.STDOUT, stdin=subprocess.DEVNULL, close_fds=True)
        os.close(slave)
        self.master = master
        self.thread = threading.Thread(target=self._read, daemon=True)
        self.thread.start()
        t0 = time.time()
        while not self.samples:                      # fail early if tegrastats prints nothing usable
            if self.proc.poll() is not None or time.time() - t0 > 10:
                raise RuntimeError(f"no power rails from `{self.cmd}` after 10 s (Jetson? JetPack tegrastats in PATH?)")
            time.sleep(0.05)
        return self

    def _read(self):
        log = open(self.log_path, "a") if self.log_path else None
        buf = b""
        while True:
            try:
                chunk = os.read(self.master, 4096)
            except OSError:
                break
            if not chunk:
                break
            buf += chunk
            *lines, buf = buf.split(b"\n")
            now = time.time()
            for raw in lines:
                line = raw.decode(errors="replace").strip()
                rails = parse(line)
                if rails:
                    with self.lock:
                        self.samples.append((now, rails))
                if log and line:
                    log.write(f"{now:.3f} {line}\n")
        if log:
            log.close()

    def stop(self):
        self.proc.terminate()
        try:
            self.proc.wait(timeout=5)
        except subprocess.TimeoutExpired:
            self.proc.kill()
        os.close(self.master)

    def snapshot(self, t0=None, t1=None):
        with self.lock:
            return [s for s in self.samples if (t0 is None or s[0] >= t0) and (t1 is None or s[0] <= t1)]


def mean_power(samples):
    """{rail: mean mW} over samples (time-weighted)."""
    e = energy(samples, samples[0][0], samples[-1][0])
    dt = samples[-1][0] - samples[0][0]
    return {r: 1000 * j / dt for r, j in e.items()}


def energy(samples, t0, t1, idle=None, share=None):
    """{rail: J} over [t0, t1]: power held constant from one sample to the next (zero-order hold).

    idle: {rail: mW} subtracted first (net energy). share(t) -> number of requests running at time t; the
    power of each slice is divided by it, so concurrent requests split the energy instead of double counting.
    """
    out = {}
    for (ta, pa), (tb, _) in zip(samples, samples[1:]):
        a, b = max(ta, t0), min(tb, t1)
        if b <= a:
            continue
        n = share((a + b) / 2) if share else 1
        for rail, mw in pa.items():
            p = mw - (idle or {}).get(rail, 0)
            out[rail] = out.get(rail, 0.0) + p * (b - a) / 1000 / max(n, 1)
    return out
