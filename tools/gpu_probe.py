#!/usr/bin/env python3
"""Report GPU situation for the PT1 (PyTorch/nettest) decision.

Checks: torch + CUDA availability, device name/VRAM, and whether the
installed torch build can see a GPU. Prints a GO/NO-GO summary line.
Exit 0 always (informational).
"""
import sys

def main():
    lines = []
    try:
        import torch
        lines.append(f"torch {torch.__version__}")
        lines.append(f"cuda available: {torch.cuda.is_available()}")
        if torch.cuda.is_available():
            for i in range(torch.cuda.device_count()):
                p = torch.cuda.get_device_properties(i)
                lines.append(f"gpu[{i}] {p.name} VRAM {p.total_memory/1e9:.1f} GB CC {p.major}.{p.minor}")
        else:
            lines.append("NOTE: CPU-only torch build or no GPU visible.")
    except ImportError:
        lines.append("torch NOT installed (pip install torch)")

    # nvidia-smi fallback info
    import shutil, subprocess
    smi = shutil.which("nvidia-smi")
    if smi:
        r = subprocess.run([smi, "--query-gpu=name,memory.total,driver_version",
                            "--format=csv,noheader"], capture_output=True, text=True)
        lines.append("nvidia-smi: " + (r.stdout.strip() or r.stderr.strip()[:200]))
    else:
        lines.append("nvidia-smi not found")

    for l in lines:
        print(l)
    go = any("VRAM" in l and float(l.split("VRAM")[1].split()[0]) >= 8.0 for l in lines)
    print("PT1 GO (GPU>=8GB):" if go else "PT1 NO-GO (storage alone unlocked; GPU needed)")
    return 0

if __name__ == "__main__":
    sys.exit(main())
