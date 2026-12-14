#!/usr/bin/env python3
"""Sequential-probability-ratio test wrapper around rookmatch2.py (with diagnostics).

Plays colour-reversed opening pairs in batches and stops as soon as the LLR
crosses a bound, so you do not waste games on a decided result.

Examples:
  python tools/sprt.py --a new.exe --b old.exe --cwd-a engines/new --cwd-b engines/old \
      --movetime 20 --workers 4 --openings 36 --seed 7 --no-fens --batch 40 --max 400

  # real opening book (EPD/FEN file), verbose console, resumable history
  python tools/sprt.py --a new.exe --b old.exe --cwd-a engines/new --cwd-b engines/old \
      --openings 1 --no-fens --fens openings.epd --fix-fens -v

Bounds follow the standard Wald test: H0 is "A gains <= --elo0", H1 is
"A gains >= --elo1", with --alpha/--beta false-positive/false-negative rates.
The LLR maths is unchanged from the previous version, so results stay comparable.

What gets written (all under --log-dir, default ./logs):
  sprt_<timestamp>.log    everything: config, preflight checks, every line the
                          match runner printed, per-batch stats, final summary
  sprt_<timestamp>.jsonl  one JSON record per batch (seed, W-D-L, LLR, Elo ...)
                          use --resume <file.jsonl> to continue an interrupted run

Requires: python-chess (pip install python-chess).
"""
import argparse
import hashlib
import importlib.util
import json
import logging
import math
import os
import platform
import random
import re
import struct
import subprocess
import sys
import threading
import time
from datetime import datetime
from pathlib import Path

NET_MAGIC_PREFIX = b"RKNUE"
HERE = Path(__file__).resolve().parent
MATCH = HERE / "rookmatch2.py"

log = logging.getLogger("sprt")


# --------------------------------------------------------------------------- #
# CLI
# --------------------------------------------------------------------------- #
def parse_args():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--a', required=True)
    ap.add_argument('--b', required=True)
    ap.add_argument('--cwd-a', default=None)
    ap.add_argument('--cwd-b', default=None)
    ap.add_argument('--movetime', type=int, default=100)
    ap.add_argument('--depth', type=int, default=None,
                    help='fixed-depth play (go depth N) instead of movetime')
    ap.add_argument('--nodes', type=int, default=None,
                    help='fixed-nodes play (go nodes N) instead of movetime')
    ap.add_argument('--per-game-log', action='store_true',
                    help='also write per-game JSONL (<log>.games.jsonl) for pentanomial pair analysis')
    ap.add_argument('--batch', type=int, default=40)
    ap.add_argument('--max', type=int, default=800)
    ap.add_argument('--elo0', type=float, default=0.0)
    ap.add_argument('--elo1', type=float, default=10.0)
    ap.add_argument('--alpha', type=float, default=0.05)
    ap.add_argument('--beta', type=float, default=0.05)
    ap.add_argument('--openings', type=int, default=36)
    ap.add_argument('--workers', type=int, default=4)
    ap.add_argument('--seed', type=int, default=7)
    ap.add_argument('--fens', default=None)
    ap.add_argument('--no-fens', action='store_true', help='use only normal opening lines')
    ap.add_argument('--a-opt', action='append', default=[], metavar='NAME=VALUE',
                    help='UCI option for engine A (repeatable), e.g. Params=knob=value,...')
    ap.add_argument('--b-opt', action='append', default=[], metavar='NAME=VALUE',
                    help='UCI option for engine B (repeatable)')
    # diagnostics
    g = ap.add_argument_group('diagnostics')
    g.add_argument('-v', '--verbose', action='store_true',
                   help='echo every line of match-runner output to the console (always kept in the log file)')
    g.add_argument('--log-dir', default='logs', help='where the .log/.jsonl files go (default ./logs)')
    g.add_argument('--log-file', default=None, help='explicit log path (overrides --log-dir naming)')
    g.add_argument('--tag', default='', help='free-text label stored in the log header and every JSONL record')
    g.add_argument('--batch-timeout', type=float, default=None,
                   help='kill a batch that runs longer than this many seconds')
    g.add_argument('--abort-on-problems', type=int, default=0, metavar='N',
                   help='stop the SPRT once the runner has reported N problem games in total '
                        '(0 = never abort, only warn). Problem games are scored as draws by the runner!')
    g.add_argument('--fix-fens', action='store_true',
                   help='rewrite --fens (EPD / FEN with trailing opcodes) into plain "board stm castling ep 0 1" '
                        'lines the runner can parse, and use the cleaned copy')
    g.add_argument('--no-hash', action='store_true', help='skip md5 fingerprinting of exes and nets')
    g.add_argument('--resume', default=None, metavar='JSONL',
                   help='continue from a previous run\'s .jsonl (totals and RNG state are restored)')
    return ap.parse_args()


# --------------------------------------------------------------------------- #
# Logging
# --------------------------------------------------------------------------- #
def setup_logging(args):
    stamp = datetime.now().strftime('%Y%m%d_%H%M%S')
    if args.log_file:
        log_path = Path(args.log_file)
    else:
        log_path = Path(args.log_dir) / f'sprt_{stamp}.log'
    log_path.parent.mkdir(parents=True, exist_ok=True)
    jsonl_path = log_path.with_suffix('.jsonl')

    log.setLevel(logging.DEBUG)
    log.handlers.clear()

    fh = logging.FileHandler(log_path, encoding='utf-8')
    fh.setLevel(logging.DEBUG)
    fh.setFormatter(logging.Formatter('%(asctime)s %(levelname)-7s %(message)s', '%Y-%m-%d %H:%M:%S'))
    log.addHandler(fh)

    ch = logging.StreamHandler(sys.stdout)
    ch.setLevel(logging.DEBUG if args.verbose else logging.INFO)
    ch.setFormatter(logging.Formatter('%(asctime)s %(levelname)-7s %(message)s', '%H:%M:%S'))
    log.addHandler(ch)
    return log_path, jsonl_path


# --------------------------------------------------------------------------- #
# Preflight: fingerprint engines and nets, validate openings
# --------------------------------------------------------------------------- #
def md5_file(path, chunk=1 << 20):
    h = hashlib.md5()
    with open(path, 'rb') as f:
        while True:
            b = f.read(chunk)
            if not b:
                break
            h.update(b)
    return h.hexdigest()


def net_header(path):
    """Return a short description of an RKNUE net header, or None if not one."""
    try:
        with open(path, 'rb') as f:
            head = f.read(40)
    except OSError as e:
        return f'unreadable ({e})'
    if len(head) < 40 or not head.startswith(NET_MAGIC_PREFIX):
        return None
    magic = head[:8].rstrip(b'\0').decode('ascii', 'replace')
    inputs, h, l2, ob, qa, qb, _l2s, l3 = struct.unpack('<8I', head[8:40])
    return f'{magic} inputs={inputs} H={h} L2={l2} buckets={ob} QA={qa} QB={qb} L3={l3}'


def describe_engine(side, exe, cwd, do_hash):
    info = {'side': side, 'exe': exe, 'cwd': cwd, 'exe_md5': None, 'net_md5': None, 'net_hdr': None}
    exe_p = Path(exe)
    if not exe_p.exists():
        log.error('[%s] executable not found: %s', side, exe)
        return info
    size = exe_p.stat().st_size
    info['exe_md5'] = md5_file(exe_p) if do_hash else None
    log.info('[%s] exe  %s  (%d bytes%s)', side, exe, size,
             f', md5 {info["exe_md5"][:12]}' if info['exe_md5'] else '')

    workdir = Path(cwd) if cwd else Path.cwd()
    if cwd and not workdir.is_dir():
        log.error('[%s] working directory not found: %s', side, cwd)
        return info
    nets = sorted(workdir.glob('*.bin'))
    if not nets:
        log.warning('[%s] no *.bin in %s - engine will use its built-in default or fail to load a net', side, workdir)
    for n in nets:
        hdr = net_header(n)
        md5 = md5_file(n) if do_hash else None
        log.info('[%s] net  %s  (%d bytes%s)  %s', side, n.name, n.stat().st_size,
                 f', md5 {md5[:12]}' if md5 else '', hdr or 'not an RKNUE file')
        if n.name == 'nnue.bin':
            info['net_md5'], info['net_hdr'] = md5, hdr
    if len(nets) > 1:
        log.warning('[%s] %d .bin files in %s - make sure the engine really loads nnue.bin', side, len(nets), workdir)
    return info


def preflight(args, do_hash):
    log.info('--- preflight ---')
    if os.environ.get('ROOK_NNUE'):
        log.warning('ROOK_NNUE=%s is set: it may override the nnue.bin in BOTH working dirs, '
                    'so A and B could be running the same net!', os.environ['ROOK_NNUE'])
    a = describe_engine('A', args.a, args.cwd_a, do_hash)
    b = describe_engine('B', args.b, args.cwd_b, do_hash)

    if args.cwd_a and args.cwd_b and Path(args.cwd_a).resolve() == Path(args.cwd_b).resolve():
        log.error('A and B share one working directory (%s). Two different nets cannot both be nnue.bin there.',
                  args.cwd_a)
    if not args.cwd_a and not args.cwd_b:
        log.warning('no --cwd-a/--cwd-b: both engines start in %s and would load the same nnue.bin', Path.cwd())

    if a['exe_md5'] and b['exe_md5']:
        if a['exe_md5'] != b['exe_md5']:
            log.warning('A and B are DIFFERENT executables. Any Elo difference mixes search/engine-code changes '
                        'with net changes. For a pure net comparison use the same exe in both folders.')
        else:
            log.info('A and B use the same executable build (good for net-vs-net comparisons).')
    if a['net_md5'] and b['net_md5'] and a['net_md5'] == b['net_md5']:
        log.warning('A and B have IDENTICAL nets (md5 %s). Expect ~0 Elo unless the exes differ.',
                    a['net_md5'][:12])
    if a['net_hdr'] and b['net_hdr'] and a['net_hdr'] != b['net_hdr']:
        log.warning('net headers differ: A [%s] vs B [%s]', a['net_hdr'], b['net_hdr'])
    return a, b


def clean_fens(src, dst):
    """Normalise EPD/FEN-with-opcodes lines to 'board stm castling ep 0 1'. Returns (kept, total)."""
    import chess
    seen, out, total = set(), [], 0
    with open(src, encoding='utf-8', errors='replace') as f:
        for line in f:
            if not line.strip():
                continue
            total += 1
            p = line.split()
            if len(p) < 4:
                continue
            fen = ' '.join(p[:4]) + ' 0 1'
            try:
                b = chess.Board(fen)
            except ValueError:
                continue
            if not b.is_valid():
                continue
            key = b.epd()
            if key in seen:
                continue
            seen.add(key)
            out.append(fen)
    Path(dst).write_text('\n'.join(out) + '\n', encoding='utf-8')
    return len(out), total


def check_fens_file(path, sample=3000):
    """Count how many lines the runner (chess.Board(line)) would accept. Returns (ok, bad, first_error)."""
    import chess
    ok = bad = 0
    first = None
    with open(path, encoding='utf-8', errors='replace') as f:
        for i, line in enumerate(f):
            line = line.strip()
            if not line:
                continue
            try:
                b = chess.Board(line)
                if b.is_valid():
                    ok += 1
                else:
                    bad += 1
            except ValueError as e:
                bad += 1
                if first is None:
                    first = (line[:90], str(e)[:90])
            if i + 1 >= sample:
                break
    return ok, bad, first


def check_openings(args):
    """Ask rookmatch2 itself how many distinct start positions it will use."""
    try:
        spec = importlib.util.spec_from_file_location('rookmatch2_probe', MATCH)
        mod = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(mod)
        pool = len(mod.opening_boards(args.openings, args.fens, args.no_fens))
    except Exception as e:  # noqa: BLE001 - diagnostics must never kill the run
        log.warning('could not probe opening pool via rookmatch2 (%s: %s)', type(e).__name__, e)
        return None
    log.info('opening pool: %d distinct start positions (each played with colours reversed)', pool)
    if pool == 0:
        log.error('opening pool is EMPTY - the runner will have nothing to play')
    reuse = (args.max / 2) / max(1, pool)
    if reuse > 2:
        log.warning('up to %d games will cycle through only %d openings (~%.1fx reuse per opening pair). '
                    'Engines are near-deterministic at fixed movetime, so repeated pairs are highly correlated '
                    'and the SPRT will be over-confident. Use a bigger opening set (e.g. --fens openings.epd '
                    '--openings 1 --no-fens --fix-fens).', args.max, pool, reuse)
    return pool


# --------------------------------------------------------------------------- #
# Statistics
# --------------------------------------------------------------------------- #
def expected(elo):
    return 1.0 / (1.0 + 10.0 ** (-elo / 400.0))


def score_to_elo(s):
    if s <= 0:
        return -999.0
    if s >= 1:
        return 999.0
    return -400 * math.log10(1 / s - 1)


def elo_ci(w, d, l, z=1.96):
    """Approximate 95% interval on Elo from the W/D/L counts (trinomial, games assumed independent)."""
    n = w + d + l
    if n == 0:
        return 0.0, 0.0, 0.0
    s = (w + 0.5 * d) / n
    var = (w * (1 - s) ** 2 + d * (0.5 - s) ** 2 + l * (0 - s) ** 2) / n
    se = math.sqrt(var / n)
    return score_to_elo(s), score_to_elo(max(1e-6, s - z * se)), score_to_elo(min(1 - 1e-6, s + z * se))


def los(w, l):
    if w + l == 0:
        return 0.5
    return 0.5 * (1 + math.erf((w - l) / math.sqrt(2 * (w + l))))


def compute_llr(w, d, l, s0, s1):
    """Unchanged from the previous script: trinomial LLR with a smoothed draw probability."""
    n = w + d + l
    pd = (d + 0.5) / (n + 1.0)

    def probs(s):
        pW = max(1e-9, s - 0.5 * pd)
        pL = max(1e-9, 1.0 - pd - pW)
        ssum = pW + pd + pL
        return pW / ssum, pd / ssum, pL / ssum

    p0W, p0D, p0L = probs(s0)
    p1W, p1D, p1L = probs(s1)
    return w * math.log(p1W / p0W) + d * math.log(p1D / p0D) + l * math.log(p1L / p0L)


# --------------------------------------------------------------------------- #
# Running one batch
# --------------------------------------------------------------------------- #
def run_batch(cmd, tag, timeout):
    """Run the match runner, stream every output line into the log, return (rc, lines, timed_out, secs)."""
    env = dict(os.environ, PYTHONUNBUFFERED='1', PYTHONIOENCODING='utf-8')
    t0 = time.time()
    proc = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True,
                            encoding='utf-8', errors='replace', bufsize=1, env=env)
    lines = []

    def reader():
        for raw in proc.stdout:
            line = raw.rstrip('\r\n')
            lines.append(line)
            log.debug('[%s] %s', tag, line)

    t = threading.Thread(target=reader, daemon=True)
    t.start()
    timed_out = False
    try:
        proc.wait(timeout=timeout)
    except subprocess.TimeoutExpired:
        timed_out = True
        log.error('[%s] batch exceeded %.0fs - killing the runner', tag, timeout)
        proc.kill()
        proc.wait()
    except KeyboardInterrupt:
        proc.kill()
        proc.wait()
        raise
    t.join(5)
    return proc.returncode, lines, timed_out, time.time() - t0


RE_WDL = re.compile(r'W-D-L\s+(\d+)-(\d+)-(\d+)')
RE_PROBLEMS = re.compile(r'^problems:\s*(\d+)', re.M)
RE_PLIES = re.compile(r'avg\s+(\d+)\s+plies')
RE_REASONS = re.compile(r'^reasons:\s*(.*)$', re.M)


def parse_batch(text):
    m = RE_WDL.search(text)
    if not m:
        return None
    ww, dd, ll = map(int, m.groups())
    pm = RE_PROBLEMS.search(text)
    plm = RE_PLIES.search(text)
    rm = RE_REASONS.search(text)
    return {
        'w': ww, 'd': dd, 'l': ll,
        'problems': int(pm.group(1)) if pm else 0,
        'avg_plies': int(plm.group(1)) if plm else None,
        'reasons': rm.group(1).strip() if rm else '',
    }


# --------------------------------------------------------------------------- #
# Main
# --------------------------------------------------------------------------- #
def main():
    args = parse_args()
    log_path, jsonl_path = setup_logging(args)
    pergame_path = (jsonl_path.with_name(jsonl_path.name.replace('.jsonl', '.games.jsonl'))
                    if args.per_game_log else None)

    s0, s1 = expected(args.elo0), expected(args.elo1)
    lower = math.log(args.beta / (1 - args.alpha))
    upper = math.log((1 - args.beta) / args.alpha)

    mode_str = (f"depth {args.depth}" if args.depth else f"nodes {args.nodes}" if args.nodes
                else f"movetime {args.movetime}")
    log.info('SPRT elo0=%s elo1=%s alpha=%s beta=%s bounds [%.3f,%.3f] mode=%s',
             args.elo0, args.elo1, args.alpha, args.beta, lower, upper, mode_str)
    log.info('log file: %s', log_path)
    log.debug('python %s on %s', sys.version.split()[0], platform.platform())
    log.debug('argv: %s', ' '.join(sys.argv))
    if args.tag:
        log.info('tag: %s', args.tag)

    if not MATCH.exists():
        log.error('rookmatch2.py not found next to this script (%s)', MATCH)
        return 2

    # Optionally repair the openings file before anything else looks at it.
    if args.fens:
        if not Path(args.fens).exists():
            log.error('--fens file not found: %s', args.fens)
            return 2
        if args.fix_fens:
            dst = log_path.with_suffix('.openings.fen')
            kept, total = clean_fens(args.fens, dst)
            log.info('--fix-fens: %d/%d lines usable -> %s', kept, total, dst)
            args.fens = str(dst)
        else:
            ok, bad, first = check_fens_file(args.fens)
            log.info('--fens %s: first %d lines -> %d parse as FEN, %d rejected', args.fens, ok + bad, ok, bad)
            if ok == 0:
                log.error('NONE of the lines in %s parse as FEN, so the runner will silently skip them all. '
                          'Example: %r -> %s. If this is an EPD file, re-run with --fix-fens.',
                          args.fens, first[0] if first else '?', first[1] if first else '?')
            elif bad:
                log.warning('%d lines rejected; first: %r -> %s', bad, first[0] if first else '?',
                            first[1] if first else '?')

    a_info, b_info = preflight(args, not args.no_hash)
    check_openings(args)
    log.info('--- start ---')

    # Totals (optionally restored from a previous run)
    w = d = l = 0
    problems_total = 0
    batch_no = 0
    rng = random.Random(args.seed)
    if args.resume:
        try:
            with open(args.resume, encoding='utf-8') as f:
                for line in f:
                    rec = json.loads(line)
                    w += rec['batch_w']
                    d += rec['batch_d']
                    l += rec['batch_l']
                    problems_total += rec.get('batch_problems', 0)
                    batch_no += 1
                    rng.randrange(10 ** 9)  # replay the one RNG draw each batch consumed
            log.info('resumed from %s: %d batches, W-D-L %d-%d-%d', args.resume, batch_no, w, d, l)
        except (OSError, ValueError, KeyError) as e:
            log.error('could not resume from %s (%s: %s)', args.resume, type(e).__name__, e)
            return 2

    t_start = time.time()
    decision = 'no decision (max games reached)'
    exit_code = 0

    def summary():
        n = w + d + l
        el = time.time() - t_start
        if n == 0:
            log.info('summary: no games completed')
            return
        e, lo, hi = elo_ci(w, d, l)
        log.info('=' * 72)
        log.info('SUMMARY  %s', decision)
        log.info('games %d   W-D-L %d-%d-%d   score %.1f%%   draws %.1f%%', n, w, d, l,
                 100 * (w + 0.5 * d) / n, 100 * d / n)
        log.info('Elo(A) %+.1f   95%% CI [%+.1f, %+.1f]   LOS %.1f%%', e, lo, hi, 100 * los(w, l))
        log.info('problem games reported by runner: %d   elapsed %.0fs (%.2f s/game this session)',
                 problems_total, el, el / max(1, n))
        log.info('log: %s   history: %s', log_path, jsonl_path)

    try:
        while w + d + l < args.max:
            n = min(args.batch, args.max - (w + d + l))
            batch_no += 1
            seed = rng.randrange(10 ** 9)
            tag = f'batch {batch_no}'
            cmd = [sys.executable, str(MATCH), '--a', args.a, '--b', args.b, '--games', str(n),
                   '--workers', str(args.workers),
                   '--openings', str(args.openings), '--seed', str(seed)]
            if args.depth:
                cmd += ['--depth', str(args.depth)]
            elif args.nodes:
                cmd += ['--nodes', str(args.nodes)]
            else:
                cmd += ['--movetime', str(args.movetime)]
            if pergame_path:
                cmd += ['--per-game-file', str(pergame_path)]
            if args.cwd_a:
                cmd += ['--cwd-a', args.cwd_a]
            if args.cwd_b:
                cmd += ['--cwd-b', args.cwd_b]
            if args.fens:
                cmd += ['--fens', args.fens]
            if args.no_fens:
                cmd += ['--no-fens']
            for opt in args.a_opt:
                cmd += ['--a-opt', opt]
            for opt in args.b_opt:
                cmd += ['--b-opt', opt]
            log.info('[%s] %d games, seed %d', tag, n, seed)
            log.debug('[%s] cmd: %s', tag, ' '.join(cmd))

            rc, lines, timed_out, secs = run_batch(cmd, tag, args.batch_timeout)
            out = '\n'.join(lines)
            res = parse_batch(out)

            if res is None:
                log.error('[%s] could not find a W-D-L line (rc=%s, timed_out=%s). Runner output tail follows:',
                          tag, rc, timed_out)
                for ln in lines[-60:]:
                    log.error('[%s] | %s', tag, ln)
                log.error('hint: run the runner by hand: %s', ' '.join(cmd))
                decision, exit_code = 'aborted: runner output unparsable', 2
                break

            if rc not in (0, None):
                log.warning('[%s] runner exited with code %s', tag, rc)
            played = res['w'] + res['d'] + res['l']
            if played != n:
                log.warning('[%s] asked for %d games but runner reported %d', tag, n, played)
            if res['problems']:
                log.warning('[%s] %d problem game(s): reasons = %s  (the runner scores these as DRAWS)',
                            tag, res['problems'], res['reasons'] or 'n/a')
                for ln in lines:
                    if ln.strip().startswith('error:'):
                        log.warning('[%s] | %s', tag, ln.strip())
            w += res['w']
            d += res['d']
            l += res['l']
            problems_total += res['problems']
            N = w + d + l

            llr = compute_llr(w, d, l, s0, s1)
            score = (w + 0.5 * d) / N
            elo, lo, hi = elo_ci(w, d, l)
            b_score = (res['w'] + 0.5 * res['d']) / played if played else float('nan')

            log.info('[%s] done in %.0fs: W-D-L %d-%d-%d (batch score %.1f%%, avg %s plies)',
                     tag, secs, res['w'], res['d'], res['l'], 100 * b_score,
                     res['avg_plies'] if res['avg_plies'] is not None else '?')
            log.info('N=%4d  W-D-L %d-%d-%d  score %5.1f%%  Elo %+6.1f [%+.0f,%+.0f]  draws %4.1f%%  '
                     'LOS %4.1f%%  LLR %+7.3f  [%.2f,%.2f]',
                     N, w, d, l, score * 100, elo, lo, hi, 100 * d / N, 100 * los(w, l), llr, lower, upper)

            rec = {
                'time': datetime.now().isoformat(timespec='seconds'), 'tag': args.tag, 'batch': batch_no,
                'seed': seed, 'n': n, 'batch_w': res['w'], 'batch_d': res['d'], 'batch_l': res['l'],
                'batch_problems': res['problems'], 'batch_secs': round(secs, 1),
                'w': w, 'd': d, 'l': l, 'elo': round(elo, 2), 'elo_lo': round(lo, 2), 'elo_hi': round(hi, 2),
                'llr': round(llr, 4), 'lower': round(lower, 4), 'upper': round(upper, 4),
                'a_exe_md5': a_info['exe_md5'], 'b_exe_md5': b_info['exe_md5'],
                'a_net_md5': a_info['net_md5'], 'b_net_md5': b_info['net_md5'],
            }
            with open(jsonl_path, 'a', encoding='utf-8') as jf:
                jf.write(json.dumps(rec) + '\n')

            if args.abort_on_problems and problems_total >= args.abort_on_problems:
                log.error('aborting: %d problem games >= --abort-on-problems %d. Results are NOT trustworthy.',
                          problems_total, args.abort_on_problems)
                decision, exit_code = 'aborted: too many problem games', 3
                break
            if llr >= upper:
                decision = f'H1 accepted: net A is better (>= {args.elo1} Elo)'
                break
            if llr <= lower:
                decision = f'H0 accepted: net A is not better (<= {args.elo0} Elo)'
                break
    except KeyboardInterrupt:
        decision, exit_code = f'interrupted by user (resume with --resume {jsonl_path})', 130
        log.warning('interrupted')

    print(f'=> {decision}')
    log.debug('=> %s', decision)
    summary()
    return exit_code


if __name__ == '__main__':
    sys.exit(main())