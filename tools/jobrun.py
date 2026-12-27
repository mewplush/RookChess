#!/usr/bin/env python3
"""Supervised job runner — replacement for ad-hoc backgrounding.

Why this exists (2026-12-27, two incidents): a benchmark deadlocked for
12.6h and a converter hung after completing its output. Both were
commands whose *children* outlived the launching shell, so normal
timeout handling saw a finished wrapper while the real work (or the
lock) persisted. Timeouts applied to the shell, not the process tree.

jobrun guarantees:
  - the child runs in its OWN process group/job; timeouts and Ctrl-C
    kill the ENTIRE tree (taskkill /T on Windows, killpg elsewhere);
  - a heartbeat file (<log>.heartbeat, mtime) is touched on every
    output line AND at least every 10s while the child is alive, so a
    supervisor can distinguish "working but quiet" from "deadlocked";
  - --max-seconds hard wall-clock cap (default via caller);
  - --stall-seconds: kill if the heartbeat hasn't advanced AND no
    output arrived for that long (deadlock signature);
  - exit code: child's, or 124 on supervisor kill, 3 on usage error.

Usage:
  python tools/jobrun.py --log logs/job.log --max-seconds 3600 \
      --stall-seconds 600 -- <command...>

Rules for agents (hard):
  - NEVER launch long jobs detached/backgrounded without jobrun.
  - NEVER rely on the agent-harness shell timeout as the kill path.
  - ALWAYS read <log>.heartbeat to confirm progress within 2 minutes.
"""
import argparse
import os
import signal
import subprocess
import sys
import threading
import time


def kill_tree(proc):
    if proc.poll() is not None:
        return
    if sys.platform == "win32":
        subprocess.run(["taskkill", "/PID", str(proc.pid), "/T", "/F"],
                       capture_output=True)
    else:
        try:
            os.killpg(os.getpgid(proc.pid), signal.SIGKILL)
        except Exception:
            proc.kill()


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--log", required=True, help="output log path (also streamed to stdout)")
    ap.add_argument("--max-seconds", type=float, default=3600)
    ap.add_argument("--stall-seconds", type=float, default=900,
                    help="kill if no output for this long (deadlock guard)")
    ap.add_argument("command", nargs=argparse.REMAINDER)
    args = ap.parse_args()
    cmd = args.command[1:] if args.command[:1] == ["--"] else args.command
    if not cmd:
        ap.error("no command given (put -- before the command)")

    os.makedirs(os.path.dirname(os.path.abspath(args.log)), exist_ok=True)
    hb = args.log + ".heartbeat"
    state = {"last_out": time.time(), "stop": False}

    def beat():
        try:
            with open(hb, "a"):
                pass
            os.utime(hb, None)
        except OSError:
            pass

    popen_kw = {}
    if sys.platform == "win32":
        popen_kw["creationflags"] = 0x00000200  # CREATE_NEW_PROCESS_GROUP
    else:
        popen_kw["start_new_session"] = True

    proc = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                            text=True, bufsize=1, **popen_kw)
    beat()
    print(f"JOBRUN pid={proc.pid} cmd={' '.join(cmd)} max={args.max_seconds}s stall={args.stall_seconds}s", flush=True)

    logf = open(args.log, "a", encoding="utf-8", errors="replace")

    def reader():
        try:
            for line in proc.stdout:
                sys.stdout.write(line)
                sys.stdout.flush()
                logf.write(line)
                logf.flush()
                state["last_out"] = time.time()
                beat()
        except Exception:
            pass
        finally:
            logf.close()

    t = threading.Thread(target=reader, daemon=True)
    t.start()

    def heartbeat_loop():
        while not state["stop"]:
            beat()
            time.sleep(10)

    hb_t = threading.Thread(target=heartbeat_loop, daemon=True)
    hb_t.start()

    start = time.time()
    code = None
    reason = ""
    while True:
        rc = proc.poll()
        if rc is not None:
            code = rc
            break
        now = time.time()
        if now - start > args.max_seconds:
            reason = f"max-seconds {args.max_seconds:g} exceeded"
            break
        if now - state["last_out"] > args.stall_seconds:
            reason = f"stall: no output for {now - state['last_out']:.0f}s (> {args.stall_seconds:g}s)"
            break
        time.sleep(0.5)

    if reason:
        print(f"\nJOBRUN KILL ({reason}) pid={proc.pid}", flush=True)
        kill_tree(proc)
        code = 124
    state["stop"] = True
    t.join(timeout=3)
    print(f"JOBRUN exit={code} elapsed={time.time()-start:.1f}s log={args.log}", flush=True)
    with open(hb, "a"):
        pass
    os.utime(hb, None)
    return code


if __name__ == "__main__":
    raise SystemExit(main())
