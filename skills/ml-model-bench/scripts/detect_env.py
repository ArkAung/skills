#!/usr/bin/env python3
"""Hardware (CPU/RAM/GPU) and ML package profiler for ml-model-bench."""

import importlib.util
import json
import os
import subprocess

COST_PER_VCPU_HOUR_USD = 0.0475  # GCP n1/e2-standard reference
GPU_HOURLY_RATES_USD = {
    "T4": 0.35,
    "L4": 0.80,
    "P100": 1.46,
    "V100": 2.48,
    "A100": 3.67,
    "H100": 11.06,
}


def detect_gpu():
  try:
    out = subprocess.check_output(
        ["nvidia-smi", "--query-gpu=name,memory.total", "--format=csv,noheader"],
        stderr=subprocess.DEVNULL,
        text=True,
    ).strip()
    if out:
      line = out.splitlines()[0]
      parts = [p.strip() for p in line.split(",")]
      name = parts[0]
      vram = parts[1] if len(parts) > 1 else "unknown"
      rate = 0.35
      for k, v in GPU_HOURLY_RATES_USD.items():
        if k.lower() in name.lower():
          rate = v
          break
      return {"available": True, "name": name, "vram": vram, "hourly_rate_usd": rate}
  except Exception:
    pass
  return {"available": False, "name": None, "vram": None, "hourly_rate_usd": None}


def detect_ram_gb():
  try:
    with open("/proc/meminfo", "r", encoding="utf-8") as f:
      for line in f:
        if line.startswith("MemTotal:"):
          kb = int(line.split()[1])
          return round(kb / (1024 * 1024), 2)
  except Exception:
    pass
  return None


def detect_packages():
  pkgs = [
      "sklearn",
      "xgboost",
      "lightgbm",
      "catboost",
      "torch",
      "cuml",
      "optuna",
      "scipy",
      "matplotlib",
      "seaborn",
  ]
  found = {}
  for pkg in pkgs:
    spec = importlib.util.find_spec(pkg)
    if spec is None:
      found[pkg] = None
    else:
      try:
        mod = __import__(pkg)
        found[pkg] = getattr(mod, "__version__", "installed")
      except Exception:
        found[pkg] = "installed"
  return found


def main():
  n_cpus = os.cpu_count() or 1
  gpu = detect_gpu()
  info = {
      "active_backend": "GPU" if gpu["available"] else "CPU",
      "cpu_count": n_cpus,
      "ram_gb": detect_ram_gb(),
      "cpu_hourly_rate_usd": round(n_cpus * COST_PER_VCPU_HOUR_USD, 4),
      "gpu": gpu,
      "packages": detect_packages(),
  }
  print(json.dumps(info, indent=2))


if __name__ == "__main__":
  main()
