"""Simple watchdog for engine/test commands (added after the 12h hang incident).

Runs a command, forwards its output live, and kills the whole process tree if
- the command runs longer than --timeout seconds, or
- it produces no output for --idle seconds.

Usage:
  python tools/watchdog.py --timeout 120 --idle 30 -- python bench.py ...
Exit code: child's code, or 124 on watchdog kill, 2 on usage error.
"""
import argparse
import signal
import subprocess
import sys
import threading
import time


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--timeout", type=float, default=300, help="total seconds allowed")
    ap.add_argument("--idle", type=float, default=60, help="max seconds without output")
    ap.add_argument("command", nargs=argparse.REMAINDER)
    args = ap.parse_args()
    cmd = args.command[1:] if args.command[:1] == ["--"] else args.command
    if not cmd:
        ap.error("no command given (put -- before the command)")

    start = time.time()
    last_output = [start]

    proc = subprocess.Popen(
        cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
        text=True, bufsize=1,
    )

    def reader():
        try:
            for line in proc.stdout:
                print(line, end="", flush=True)
                last_output[0] = time.time()
        except Exception:
            pass

    t = threading.Thread(target=reader, daemon=True)
    t.start()

    def kill_tree():
        if sys.platform == "win32":
            subprocess.run(["taskkill", "/PID", str(proc.pid), "/T", "/F"],
                           capture_output=True)
        else:
            proc.send_signal(signal.SIGKILL)

    while True:
        rc = proc.poll()
        if rc is not None:
            t.join(timeout=2)
            return rc
        now = time.time()
        if now - start > args.timeout:
            print(f"\nWATCHDOG: total timeout {args.timeout}s exceeded, killing pid {proc.pid}", flush=True)
            kill_tree()
            return 124
        if now - last_output[0] > args.idle:
            print(f"\nWATCHDOG: no output for {args.idle}s, killing pid {proc.pid}", flush=True)
            kill_tree()
            return 124
        time.sleep(0.25)


if __name__ == "__main__":
    raise SystemExit(main())
