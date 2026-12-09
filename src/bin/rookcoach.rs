// RookCoach: local web app that drives the rookchess UCI engine. Std-only, no new dependencies.
use std::collections::HashMap;
use std::io::{BufRead, BufReader, Read, Write};
use std::net::{TcpListener, TcpStream};
use std::path::{Path, PathBuf};
use std::process::{Child, ChildStdin, ChildStdout, Command, Stdio};
use std::time::{Duration, Instant};

const HTML: &str = include_str!("coach.html");
const CACHE_MAX: usize = 2048;

struct Eng {
    child: Child,
    w: ChildStdin,
    r: BufReader<ChildStdout>,
}

impl Eng {
    fn start(path: &Path) -> std::io::Result<Eng> {
        let mut child = Command::new(path)
            .stdin(Stdio::piped())
            .stdout(Stdio::piped())
            .stderr(Stdio::null())
            .spawn()?;
        let w = child.stdin.take().ok_or_else(|| std::io::Error::other("engine stdin unavailable"))?;
        let r = BufReader::new(child.stdout.take().ok_or_else(|| std::io::Error::other("engine stdout unavailable"))?);
        let mut e = Eng { child, w, r };
        e.send("uci");
        e.wait("uciok", Duration::from_secs(5))?;
        e.send("isready");
        e.wait("readyok", Duration::from_secs(5))?;
        Ok(e)
    }

    fn send(&mut self, s: &str) {
        let _ = writeln!(self.w, "{s}");
        let _ = self.w.flush();
    }

    fn wait(&mut self, tok: &str, timeout: Duration) -> std::io::Result<()> {
        let mut line = String::new();
        let started = Instant::now();
        loop {
            line.clear();
            let n = self.r.read_line(&mut line)?;
            if n == 0 {
                return Err(std::io::Error::other(format!("engine closed while waiting for {tok}")));
            }
            if line.trim() == tok {
                return Ok(());
            }
            if started.elapsed() > timeout {
                return Err(std::io::Error::other(format!("timed out waiting for {tok}")));
            }
        }
    }

    /// Score is centipawns from the side to move; mates map to +/-(10000 - n).
    fn eval(&mut self, fen: &str, depth: u32) -> String {
        self.send("ucinewgame");
        self.send(&format!("position fen {fen}"));
        self.send(&format!("go depth {depth}"));
        let (mut score, mut pv, mut line) = (0i32, String::new(), String::new());
        let started = Instant::now();
        loop {
            line.clear();
            if self.r.read_line(&mut line).unwrap_or(0) == 0 {
                break;
            }
            let t: Vec<&str> = line.split_whitespace().collect();
            match t.first().copied() {
                Some("info") if t.get(1) != Some(&"string") => {
                    if let Some(i) = t.iter().position(|x| *x == "score") {
                        match (t.get(i + 1).copied(), t.get(i + 2).and_then(|v| v.parse::<i32>().ok())) {
                            (Some("cp"), Some(v)) => score = v.clamp(-9999, 9999),
                            (Some("mate"), Some(v)) => score = if v > 0 { 10000 - v.abs() } else { -10000 + v.abs() },
                            _ => {}
                        }
                    }
                    if let Some(i) = t.iter().position(|x| *x == "pv") {
                        pv = t[i + 1..].join(" ");
                    }
                }
                Some("bestmove") => {
                    let best = t.get(1).copied().unwrap_or("0000");
                    let pv_json = json_escape(&pv);
                    let best_json = json_escape(best);
                    return format!("{{\"s\":{score},\"best\":\"{best_json}\",\"pv\":\"{pv_json}\"}}");
                }
                _ => {}
            }
            // Defensive timeout for pathological engine hangs.
            if started.elapsed() > Duration::from_secs(60) {
                self.send("stop");
            }
            if started.elapsed() > Duration::from_secs(65) {
                break;
            }
        }
        "{\"s\":0,\"best\":\"0000\",\"pv\":\"\"}".into()
    }
}

impl Drop for Eng {
    fn drop(&mut self) {
        self.send("quit");
        let _ = self.child.wait();
    }
}

fn pct(s: &str) -> String {
    let b = s.as_bytes();
    let (mut o, mut i) = (Vec::new(), 0);
    while i < b.len() {
        match b[i] {
            b'%' if i + 2 < b.len() => {
                let h = std::str::from_utf8(&b[i + 1..i + 3])
                    .ok()
                    .and_then(|h| u8::from_str_radix(h, 16).ok());
                o.push(h.unwrap_or(b'?'));
                i += 3;
            }
            b'+' => {
                o.push(b' ');
                i += 1;
            }
            c => {
                o.push(c);
                i += 1;
            }
        }
    }
    String::from_utf8_lossy(&o).into_owned()
}

fn json_escape(s: &str) -> String {
    let mut out = String::with_capacity(s.len());
    for c in s.chars() {
        match c {
            '"' => out.push_str("\\\""),
            '\\' => out.push_str("\\\\"),
            '\n' => out.push_str("\\n"),
            '\r' => out.push_str("\\r"),
            '\t' => out.push_str("\\t"),
            c if c.is_control() => {}
            c => out.push(c),
        }
    }
    out
}

fn is_safe_fen(fen: &str) -> bool {
    let parts: Vec<&str> = fen.split_whitespace().collect();
    if parts.len() != 6 {
        return false;
    }
    let board = parts[0];
    let ranks: Vec<&str> = board.split('/').collect();
    if ranks.len() != 8 {
        return false;
    }
    for rank in ranks {
        let mut files = 0u32;
        for ch in rank.chars() {
            if let Some(d) = ch.to_digit(10) {
                if !(1..=8).contains(&d) {
                    return false;
                }
                files += d;
            } else if "pnbrqkPNBRQK".contains(ch) {
                files += 1;
            } else {
                return false;
            }
        }
        if files != 8 {
            return false;
        }
    }
    matches!(parts[1], "w" | "b")
        && (parts[2] == "-" || parts[2].chars().all(|c| "KQkq".contains(c)))
        && (parts[3] == "-" || (parts[3].len() == 2 && parts[3].as_bytes()[0].is_ascii_lowercase() && parts[3].as_bytes()[1].is_ascii_digit()))
        && parts[4].parse::<u32>().is_ok()
        && parts[5].parse::<u32>().is_ok()
}

struct App {
    eng: Eng,
    engine_path: String,
    cache: HashMap<String, String>,
}

fn parse_query(path: &str) -> HashMap<String, String> {
    let mut out = HashMap::new();
    let Some(q) = path.split_once('?').map(|(_, q)| q) else { return out };
    for kv in q.split('&') {
        if kv.is_empty() {
            continue;
        }
        if let Some((k, v)) = kv.split_once('=') {
            out.insert(pct(k), pct(v));
        } else {
            out.insert(pct(kv), String::new());
        }
    }
    out
}

fn respond(mut s: TcpStream, status: &str, ct: &str, body: &[u8]) {
    let _ = write!(
        s,
        "HTTP/1.1 {status}\r\nContent-Type: {ct}\r\nContent-Length: {}\r\nCache-Control: no-store\r\nX-Content-Type-Options: nosniff\r\nConnection: close\r\n\r\n",
        body.len()
    );
    let _ = s.write_all(body);
}

fn handle(mut s: TcpStream, app: &mut App) {
    let _ = s.set_read_timeout(Some(Duration::from_secs(5)));
    let mut buf = [0u8; 8192];
    let n = s.read(&mut buf).unwrap_or(0);
    let req = String::from_utf8_lossy(&buf[..n]);
    let mut parts = req.lines().next().unwrap_or("").split_whitespace();
    let method = parts.next().unwrap_or("GET");
    let path = parts.next().unwrap_or("/");

    if method != "GET" {
        return respond(s, "405 Method Not Allowed", "text/plain; charset=utf-8", b"Method Not Allowed");
    }

    if path == "/" || path.starts_with("/index.html") {
        return respond(s, "200 OK", "text/html; charset=utf-8", HTML.as_bytes());
    }

    if path == "/health" {
        let body = format!("{{\"ok\":true,\"engine\":\"{}\"}}", json_escape(&app.engine_path));
        return respond(s, "200 OK", "application/json; charset=utf-8", body.as_bytes());
    }

    if path.starts_with("/eval") {
        let q = parse_query(path);
        let depth = q.get("depth").and_then(|v| v.parse::<u32>().ok()).unwrap_or(12).clamp(1, 40);
        let fen = q.get("fen").cloned().unwrap_or_default();
        if !is_safe_fen(&fen) {
            return respond(s, "400 Bad Request", "application/json; charset=utf-8", b"{\"error\":\"invalid fen\"}");
        }
        let key = format!("{depth}|{fen}");
        if let Some(body) = app.cache.get(&key) {
            return respond(s, "200 OK", "application/json; charset=utf-8", body.as_bytes());
        }
        let body = app.eng.eval(&fen, depth);
        if app.cache.len() >= CACHE_MAX {
            // Simple bound: clear cache when full. Keeps code std-only and predictable.
            app.cache.clear();
        }
        app.cache.insert(key, body.clone());
        return respond(s, "200 OK", "application/json; charset=utf-8", body.as_bytes());
    }

    respond(s, "404 Not Found", "text/plain; charset=utf-8", b"Not Found")
}

fn open(url: &str) {
    let _ = if cfg!(windows) {
        Command::new("cmd").args(["/C", "start", "", url]).spawn()
    } else if cfg!(target_os = "macos") {
        Command::new("open").arg(url).spawn()
    } else {
        Command::new("xdg-open").arg(url).spawn()
    };
}

fn find_engine(exe: &Path, arg: Option<String>) -> PathBuf {
    if let Some(p) = arg {
        return p.into();
    }
    let name = if cfg!(windows) { "rookchess.exe" } else { "rookchess" };
    let beside = exe.with_file_name(name);
    if beside.exists() {
        return beside;
    }
    let cwd = std::env::current_dir().unwrap_or_else(|_| PathBuf::from("."));
    let local = cwd.join(name);
    if local.exists() {
        return local;
    }
    beside
}

/// Prefer a stable port so the browser origin (`http://127.0.0.1:PORT`) stays the
/// same across restarts. `localStorage` (game history, username, theme, puzzles)
/// is scoped to that origin, so a random port would look like a brand-new site
/// every launch and the saved data would appear lost.
fn bind_stable() -> TcpListener {
    const BASE: u16 = 8737;
    for port in BASE..=BASE + 4 {
        if let Ok(l) = TcpListener::bind(("127.0.0.1", port)) {
            return l;
        }
    }
    // Fallback keeps the app usable if every stable port is taken; data will not
    // carry over in this rare case, but the app still starts.
    TcpListener::bind("127.0.0.1:0").expect("cannot open a local port")
}

fn main() {
    let exe = std::env::current_exe().unwrap_or_else(|_| PathBuf::from("rookcoach"));
    let path = find_engine(&exe, std::env::args().nth(1));
    let eng = Eng::start(&path).unwrap_or_else(|e| {
        eprintln!(
            "Cannot start RookChess engine at {}: {e}\n\
             Put rookchess next to rookcoach, pass its path as the first argument,\n\
             or build it with `cargo build --release --bin rookchess`.\n\
             Press Enter to exit.",
            path.display()
        );
        let _ = std::io::stdin().read_line(&mut String::new());
        std::process::exit(1);
    });
    let mut app = App {
        engine_path: path.display().to_string(),
        eng,
        cache: HashMap::new(),
    };
    let listener = bind_stable();
    let url = format!("http://127.0.0.1:{}", listener.local_addr().unwrap().port());
    println!("RookCoach running at {url}");
    println!("Engine: {}", app.engine_path);
    println!("Close this window to quit.");
    open(&url);
    for stream in listener.incoming().flatten() {
        handle(stream, &mut app);
    }
}