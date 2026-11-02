#!/usr/bin/env python3
"""Stand-in for tegrastats off the Jetson (dry runs): Orin NX-format lines with synthetic power.
Power rises while an NVIDIA GPU is busy (nvidia-smi) so the integration has something to see; otherwise flat.
  python3 eval_power.py ... --tegrastats "python3 fake_tegrastats.py"
"""
import subprocess
import sys
import time

interval = int(sys.argv[sys.argv.index("--interval") + 1]) if "--interval" in sys.argv else 1000
while True:
    try:
        util = int(subprocess.run(["nvidia-smi", "--query-gpu=utilization.gpu", "--format=csv,noheader,nounits"],
                                  capture_output=True, text=True, timeout=2).stdout.split()[0])
    except (OSError, ValueError, IndexError, subprocess.SubprocessError):
        util = 0
    gpu = 500 + 100 * util
    print(time.strftime("%m-%d-%Y %H:%M:%S") + f" RAM 4000/15656MB GR3D_FREQ {util}% "
          f"VDD_IN {5000 + gpu}mW/{5000 + gpu}mW VDD_CPU_GPU_CV {gpu}mW/{gpu}mW VDD_SOC 1400mW/1400mW", flush=True)
    time.sleep(interval / 1000)
