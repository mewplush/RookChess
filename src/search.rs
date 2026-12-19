use crate::eval::{finish, hce, MATE};
use crate::nnue;
use crate::values::VALUES;
use chess::*;
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::sync::Arc;
use std::time::{Duration, Instant};
use crate::tb;

const HELPER_STACK: usize = 64 << 20;

/// Shared between the UCI thread and every search thread, so `ponderhit` can turn
/// an unlimited ponder search into a timed one without stopping it.
#[derive(Default)]
pub struct PonderCtl {
    /// While true the search ignores the clock and only `stop` ends it.
    pub pondering: AtomicBool,
    /// When `ponderhit` arrived (ns since EPOCH, plus 1); 0 = not yet.
    pub hit_ns: AtomicU64,
    /// Time budget to apply from the `ponderhit` instant; 0 = unlimited.
    pub soft_ms: AtomicU64,
    pub hard_ms: AtomicU64,
    /// Node budget for the current search (`go nodes N`); 0 = unlimited.
    /// Checked in `check_time` against each thread's own node counter, so
    /// with Lazy SMP helpers this is a per-thread approximation (the main
    /// thread's counter governs when helpers are stopped).
    pub nodes_limit: AtomicU64,
}

static EPOCH: std::sync::OnceLock<Instant> = std::sync::OnceLock::new();

pub fn now_ns() -> u64 {
    EPOCH.get_or_init(Instant::now).elapsed().as_nanos() as u64 + 1
}

fn instant_at(ns: u64) -> Instant {
    *EPOCH.get_or_init(Instant::now) + Duration::from_nanos(ns.saturating_sub(1))
}

const INF: i32 = 1_000_000;
const MAX_PLY: usize = 128;
const MATE_BOUND: i32 = MATE - MAX_PLY as i32;
/// Score of a tablebase win: above any evaluation, below every mate score.
const TB_WIN: i32 = 30_000;
const NO_EVAL: i32 = -INF;
const HIST_MAX: i32 = 16384;
const DEFAULT_HASH_MB: usize = 128;

/// Search constants in one place so they can be tuned with SPSA without
/// editing the search logic. Each knob is a clamped atomic: send
/// `setoption name Params value name=value,name=value` to change a running
/// engine, and the `params` UCI command dumps the current values.
pub mod params {
    use std::sync::atomic::{AtomicI32, AtomicU64, Ordering};

    static RAZOR_DEPTH: AtomicI32 = AtomicI32::new(2);
    static RAZOR_MARGIN: AtomicI32 = AtomicI32::new(300);
    static RFP_DEPTH: AtomicI32 = AtomicI32::new(8);
    static RFP_MARGIN: AtomicI32 = AtomicI32::new(85);
    static NMP_MIN_DEPTH: AtomicI32 = AtomicI32::new(3);
    static NMP_BASE_RED: AtomicI32 = AtomicI32::new(3);
    static NMP_DEPTH_DIV: AtomicI32 = AtomicI32::new(3);
    static NMP_EVAL_DIV: AtomicI32 = AtomicI32::new(200);
    static NMP_EVAL_MAX: AtomicI32 = AtomicI32::new(2);
    static IIR_MIN_DEPTH: AtomicI32 = AtomicI32::new(4);
    static LMP_BASE: AtomicI32 = AtomicI32::new(3);
    static LMP_DEPTH: AtomicI32 = AtomicI32::new(7);
    static LMP_IMPROVING_DIV: AtomicI32 = AtomicI32::new(2);
    static FUTILITY_DEPTH: AtomicI32 = AtomicI32::new(6);
    static FUTILITY_BASE: AtomicI32 = AtomicI32::new(90);
    static FUTILITY_SLOPE: AtomicI32 = AtomicI32::new(90);
    static SEE_QUIET_DEPTH: AtomicI32 = AtomicI32::new(8);
    static SEE_QUIET_MARGIN: AtomicI32 = AtomicI32::new(25);
    static SEE_CAPTURE_DEPTH: AtomicI32 = AtomicI32::new(6);
    static SEE_CAPTURE_MARGIN: AtomicI32 = AtomicI32::new(80);
    static SINGULAR_MIN_DEPTH: AtomicI32 = AtomicI32::new(8);
    static SINGULAR_DEPTH_MARGIN: AtomicI32 = AtomicI32::new(3);
    static SINGULAR_MARGIN: AtomicI32 = AtomicI32::new(2);
    static SINGULAR_MULTI_MARGIN: AtomicI32 = AtomicI32::new(25);
    static LMR_PV: AtomicI32 = AtomicI32::new(1);
    static LMR_IMPROVING: AtomicI32 = AtomicI32::new(1);
    static LMR_CHECK: AtomicI32 = AtomicI32::new(1);
    static LMR_HIST_DIV: AtomicI32 = AtomicI32::new(8192);
    static QS_FUTILITY: AtomicI32 = AtomicI32::new(200);
    // RKENG2 (F38): Stockfish-16 ProbCut margins + capture-LMR divisor.
    static PROBCUT_MARGIN: AtomicI32 = AtomicI32::new(168);
    static PROBCUT_IMPROVING: AtomicI32 = AtomicI32::new(61);
    static PROBCUT_CHECK_MARGIN: AtomicI32 = AtomicI32::new(413);
    static LMR_CAPTURE_DIV: AtomicI32 = AtomicI32::new(2);
    static PROBCUT_ON: AtomicI32 = AtomicI32::new(1);
    static ASPIRATION_DELTA: AtomicI32 = AtomicI32::new(18);
    static ASPIRATION_MAX: AtomicI32 = AtomicI32::new(300);
    static ASPIRATION_GROW: AtomicI32 = AtomicI32::new(2);
    static ASPIRATION_GROW_ADD: AtomicI32 = AtomicI32::new(4);
    static FALLING_MARGIN: AtomicI32 = AtomicI32::new(30);
    static HYBRID_MAT: AtomicI32 = AtomicI32::new(5000);
    static CONTHIST_W1: AtomicI32 = AtomicI32::new(2);
    static CONTHIST_W2: AtomicI32 = AtomicI32::new(1);
    static CAPHIST_W: AtomicI32 = AtomicI32::new(1);
    static RULE50_DIV: AtomicI32 = AtomicI32::new(189);

    static LMR_BASE: AtomicU64 = AtomicU64::new((0.75f64).to_bits());
    static LMR_DIV: AtomicU64 = AtomicU64::new((2.25f64).to_bits());

    #[inline]
    pub fn razor_depth() -> i32 { RAZOR_DEPTH.load(Ordering::Relaxed) }
    #[inline]
    pub fn razor_margin() -> i32 { RAZOR_MARGIN.load(Ordering::Relaxed) }
    #[inline]
    pub fn rfp_depth() -> i32 { RFP_DEPTH.load(Ordering::Relaxed) }
    #[inline]
    pub fn rfp_margin() -> i32 { RFP_MARGIN.load(Ordering::Relaxed) }
    #[inline]
    pub fn nmp_min_depth() -> i32 { NMP_MIN_DEPTH.load(Ordering::Relaxed) }
    #[inline]
    pub fn nmp_base_red() -> i32 { NMP_BASE_RED.load(Ordering::Relaxed) }
    #[inline]
    pub fn nmp_depth_div() -> i32 { NMP_DEPTH_DIV.load(Ordering::Relaxed) }
    #[inline]
    pub fn nmp_eval_div() -> i32 { NMP_EVAL_DIV.load(Ordering::Relaxed) }
    #[inline]
    pub fn nmp_eval_max() -> i32 { NMP_EVAL_MAX.load(Ordering::Relaxed) }
    #[inline]
    pub fn iir_min_depth() -> i32 { IIR_MIN_DEPTH.load(Ordering::Relaxed) }
    #[inline]
    pub fn lmp_base() -> i32 { LMP_BASE.load(Ordering::Relaxed) }
    #[inline]
    pub fn lmp_depth() -> i32 { LMP_DEPTH.load(Ordering::Relaxed) }
    #[inline]
    pub fn lmp_improving_div() -> i32 { LMP_IMPROVING_DIV.load(Ordering::Relaxed) }
    #[inline]
    pub fn futility_depth() -> i32 { FUTILITY_DEPTH.load(Ordering::Relaxed) }
    #[inline]
    pub fn futility_base() -> i32 { FUTILITY_BASE.load(Ordering::Relaxed) }
    #[inline]
    pub fn futility_slope() -> i32 { FUTILITY_SLOPE.load(Ordering::Relaxed) }
    #[inline]
    pub fn see_quiet_depth() -> i32 { SEE_QUIET_DEPTH.load(Ordering::Relaxed) }
    #[inline]
    pub fn see_quiet_margin() -> i32 { SEE_QUIET_MARGIN.load(Ordering::Relaxed) }
    #[inline]
    pub fn see_capture_depth() -> i32 { SEE_CAPTURE_DEPTH.load(Ordering::Relaxed) }
    #[inline]
    pub fn see_capture_margin() -> i32 { SEE_CAPTURE_MARGIN.load(Ordering::Relaxed) }
    #[inline]
    pub fn singular_min_depth() -> i32 { SINGULAR_MIN_DEPTH.load(Ordering::Relaxed) }
    #[inline]
    pub fn singular_depth_margin() -> i32 { SINGULAR_DEPTH_MARGIN.load(Ordering::Relaxed) }
    #[inline]
    pub fn singular_margin() -> i32 { SINGULAR_MARGIN.load(Ordering::Relaxed) }
    #[inline]
    pub fn singular_multi_margin() -> i32 { SINGULAR_MULTI_MARGIN.load(Ordering::Relaxed) }
    #[inline]
    pub fn lmr_pv() -> i32 { LMR_PV.load(Ordering::Relaxed) }
    #[inline]
    pub fn lmr_improving() -> i32 { LMR_IMPROVING.load(Ordering::Relaxed) }
    #[inline]
    pub fn lmr_check() -> i32 { LMR_CHECK.load(Ordering::Relaxed) }
    #[inline]
    pub fn lmr_hist_div() -> i32 { LMR_HIST_DIV.load(Ordering::Relaxed) }
    #[inline]
    pub fn qs_futility() -> i32 { QS_FUTILITY.load(Ordering::Relaxed) }
    #[inline]
    pub fn probcut_margin() -> i32 { PROBCUT_MARGIN.load(Ordering::Relaxed) }
    #[inline]
    pub fn probcut_improving() -> i32 { PROBCUT_IMPROVING.load(Ordering::Relaxed) }
    #[inline]
    pub fn probcut_check_margin() -> i32 { PROBCUT_CHECK_MARGIN.load(Ordering::Relaxed) }
    #[inline]
    pub fn lmr_capture_div() -> i32 { LMR_CAPTURE_DIV.load(Ordering::Relaxed) }
    #[inline]
    pub fn probcut_on() -> i32 { PROBCUT_ON.load(Ordering::Relaxed) }
    #[inline]
    pub fn aspiration_delta() -> i32 { ASPIRATION_DELTA.load(Ordering::Relaxed) }
    #[inline]
    pub fn aspiration_max() -> i32 { ASPIRATION_MAX.load(Ordering::Relaxed) }
    #[inline]
    pub fn aspiration_grow() -> i32 { ASPIRATION_GROW.load(Ordering::Relaxed) }
    #[inline]
    pub fn aspiration_grow_add() -> i32 { ASPIRATION_GROW_ADD.load(Ordering::Relaxed) }
    #[inline]
    pub fn falling_margin() -> i32 { FALLING_MARGIN.load(Ordering::Relaxed) }
    #[inline]
    pub fn hybrid_mat() -> i32 { HYBRID_MAT.load(Ordering::Relaxed) }
    #[inline]
    pub fn conthist_w1() -> i32 { CONTHIST_W1.load(Ordering::Relaxed) }
    #[inline]
    pub fn conthist_w2() -> i32 { CONTHIST_W2.load(Ordering::Relaxed) }
    #[inline]
    pub fn caphist_w() -> i32 { CAPHIST_W.load(Ordering::Relaxed) }
    #[inline]
    pub fn rule50_div() -> i32 { RULE50_DIV.load(Ordering::Relaxed) }

    #[inline]
    pub fn lmr_base() -> f64 { f64::from_bits(LMR_BASE.load(Ordering::Relaxed)) }
    #[inline]
    pub fn lmr_div() -> f64 { f64::from_bits(LMR_DIV.load(Ordering::Relaxed)) }

    /// Sets one knob by its lower-case name, clamping to a sane range.
    /// Returns false for an unknown name.
    pub fn set(name: &str, value: f64) -> bool {
        match name {
            "razor_depth" => {
                let v = value.round() as i64;
                RAZOR_DEPTH.store(v.clamp(0, 10) as i32, Ordering::Relaxed);
            }
            "razor_margin" => {
                let v = value.round() as i64;
                RAZOR_MARGIN.store(v.clamp(0, 1000) as i32, Ordering::Relaxed);
            }
            "rfp_depth" => {
                let v = value.round() as i64;
                RFP_DEPTH.store(v.clamp(0, 20) as i32, Ordering::Relaxed);
            }
            "rfp_margin" => {
                let v = value.round() as i64;
                RFP_MARGIN.store(v.clamp(0, 500) as i32, Ordering::Relaxed);
            }
            "nmp_min_depth" => {
                let v = value.round() as i64;
                NMP_MIN_DEPTH.store(v.clamp(1, 10) as i32, Ordering::Relaxed);
            }
            "nmp_base_red" => {
                let v = value.round() as i64;
                NMP_BASE_RED.store(v.clamp(0, 10) as i32, Ordering::Relaxed);
            }
            "nmp_depth_div" => {
                let v = value.round() as i64;
                NMP_DEPTH_DIV.store(v.clamp(1, 10) as i32, Ordering::Relaxed);
            }
            "nmp_eval_div" => {
                let v = value.round() as i64;
                NMP_EVAL_DIV.store(v.clamp(10, 1000) as i32, Ordering::Relaxed);
            }
            "nmp_eval_max" => {
                let v = value.round() as i64;
                NMP_EVAL_MAX.store(v.clamp(0, 10) as i32, Ordering::Relaxed);
            }
            "iir_min_depth" => {
                let v = value.round() as i64;
                IIR_MIN_DEPTH.store(v.clamp(1, 20) as i32, Ordering::Relaxed);
            }
            "lmp_base" => {
                let v = value.round() as i64;
                LMP_BASE.store(v.clamp(0, 20) as i32, Ordering::Relaxed);
            }
            "lmp_depth" => {
                let v = value.round() as i64;
                LMP_DEPTH.store(v.clamp(1, 20) as i32, Ordering::Relaxed);
            }
            "lmp_improving_div" => {
                let v = value.round() as i64;
                LMP_IMPROVING_DIV.store(v.clamp(1, 10) as i32, Ordering::Relaxed);
            }
            "futility_depth" => {
                let v = value.round() as i64;
                FUTILITY_DEPTH.store(v.clamp(1, 20) as i32, Ordering::Relaxed);
            }
            "futility_base" => {
                let v = value.round() as i64;
                FUTILITY_BASE.store(v.clamp(0, 500) as i32, Ordering::Relaxed);
            }
            "futility_slope" => {
                let v = value.round() as i64;
                FUTILITY_SLOPE.store(v.clamp(0, 500) as i32, Ordering::Relaxed);
            }
            "see_quiet_depth" => {
                let v = value.round() as i64;
                SEE_QUIET_DEPTH.store(v.clamp(0, 20) as i32, Ordering::Relaxed);
            }
            "see_quiet_margin" => {
                let v = value.round() as i64;
                SEE_QUIET_MARGIN.store(v.clamp(0, 300) as i32, Ordering::Relaxed);
            }
            "see_capture_depth" => {
                let v = value.round() as i64;
                SEE_CAPTURE_DEPTH.store(v.clamp(0, 20) as i32, Ordering::Relaxed);
            }
            "see_capture_margin" => {
                let v = value.round() as i64;
                SEE_CAPTURE_MARGIN.store(v.clamp(0, 500) as i32, Ordering::Relaxed);
            }
            "singular_min_depth" => {
                let v = value.round() as i64;
                SINGULAR_MIN_DEPTH.store(v.clamp(1, 30) as i32, Ordering::Relaxed);
            }
            "singular_depth_margin" => {
                let v = value.round() as i64;
                SINGULAR_DEPTH_MARGIN.store(v.clamp(0, 10) as i32, Ordering::Relaxed);
            }
            "singular_margin" => {
                let v = value.round() as i64;
                SINGULAR_MARGIN.store(v.clamp(0, 10) as i32, Ordering::Relaxed);
            }
            "singular_multi_margin" => {
                let v = value.round() as i64;
                SINGULAR_MULTI_MARGIN.store(v.clamp(0, 200) as i32, Ordering::Relaxed);
            }
            "lmr_pv" => {
                let v = value.round() as i64;
                LMR_PV.store(v.clamp(0, 4) as i32, Ordering::Relaxed);
            }
            "lmr_improving" => {
                let v = value.round() as i64;
                LMR_IMPROVING.store(v.clamp(0, 4) as i32, Ordering::Relaxed);
            }
            "lmr_check" => {
                let v = value.round() as i64;
                LMR_CHECK.store(v.clamp(0, 4) as i32, Ordering::Relaxed);
            }
            "lmr_hist_div" => {
                let v = value.round() as i64;
                LMR_HIST_DIV.store(v.clamp(512, 65536) as i32, Ordering::Relaxed);
            }
            "qs_futility" => {
                let v = value.round() as i64;
                QS_FUTILITY.store(v.clamp(0, 1000) as i32, Ordering::Relaxed);
            }
            "probcut_margin" => {
                let v = value.round() as i64;
                PROBCUT_MARGIN.store(v.clamp(0, 600) as i32, Ordering::Relaxed);
            }
            "probcut_improving" => {
                let v = value.round() as i64;
                PROBCUT_IMPROVING.store(v.clamp(0, 300) as i32, Ordering::Relaxed);
            }
            "probcut_check_margin" => {
                let v = value.round() as i64;
                PROBCUT_CHECK_MARGIN.store(v.clamp(0, 800) as i32, Ordering::Relaxed);
            }
            "lmr_capture_div" => {
                let v = value.round() as i64;
                LMR_CAPTURE_DIV.store(v.clamp(0, 8) as i32, Ordering::Relaxed);
            }
            "probcut_on" => {
                let v = value.round() as i64;
                PROBCUT_ON.store(v.clamp(0, 1) as i32, Ordering::Relaxed);
            }
            "aspiration_delta" => {
                let v = value.round() as i64;
                ASPIRATION_DELTA.store(v.clamp(5, 100) as i32, Ordering::Relaxed);
            }
            "aspiration_max" => {
                let v = value.round() as i64;
                ASPIRATION_MAX.store(v.clamp(50, 2000) as i32, Ordering::Relaxed);
            }
            "aspiration_grow" => {
                let v = value.round() as i64;
                ASPIRATION_GROW.store(v.clamp(1, 10) as i32, Ordering::Relaxed);
            }
            "aspiration_grow_add" => {
                let v = value.round() as i64;
                ASPIRATION_GROW_ADD.store(v.clamp(0, 20) as i32, Ordering::Relaxed);
            }
            "falling_margin" => {
                let v = value.round() as i64;
                FALLING_MARGIN.store(v.clamp(0, 200) as i32, Ordering::Relaxed);
            }
            "hybrid_mat" => {
                let v = value.round() as i64;
                HYBRID_MAT.store(v.clamp(0, 5000) as i32, Ordering::Relaxed);
            }
            "conthist_w1" => {
                let v = value.round() as i64;
                CONTHIST_W1.store(v.clamp(0, 8) as i32, Ordering::Relaxed);
            }
            "conthist_w2" => {
                let v = value.round() as i64;
                CONTHIST_W2.store(v.clamp(0, 8) as i32, Ordering::Relaxed);
            }
            "caphist_w" => {
                let v = value.round() as i64;
                CAPHIST_W.store(v.clamp(0, 8) as i32, Ordering::Relaxed);
            }
            "rule50_div" => {
                let v = value.round() as i64;
                RULE50_DIV.store(v.clamp(50, 100000) as i32, Ordering::Relaxed);
            }
            "lmr_base" => {
                LMR_BASE.store(value.clamp(0.0f64, 3.0f64).to_bits(), Ordering::Relaxed);
            }
            "lmr_div" => {
                LMR_DIV.store(value.clamp(0.5f64, 6.0f64).to_bits(), Ordering::Relaxed);
            }
            _ => return false,
        }
        true
    }

    /// Current value of one knob, or None for an unknown name.
    pub fn get(name: &str) -> Option<f64> {
        match name {
            "razor_depth" => Some(RAZOR_DEPTH.load(Ordering::Relaxed) as f64),
            "razor_margin" => Some(RAZOR_MARGIN.load(Ordering::Relaxed) as f64),
            "rfp_depth" => Some(RFP_DEPTH.load(Ordering::Relaxed) as f64),
            "rfp_margin" => Some(RFP_MARGIN.load(Ordering::Relaxed) as f64),
            "nmp_min_depth" => Some(NMP_MIN_DEPTH.load(Ordering::Relaxed) as f64),
            "nmp_base_red" => Some(NMP_BASE_RED.load(Ordering::Relaxed) as f64),
            "nmp_depth_div" => Some(NMP_DEPTH_DIV.load(Ordering::Relaxed) as f64),
            "nmp_eval_div" => Some(NMP_EVAL_DIV.load(Ordering::Relaxed) as f64),
            "nmp_eval_max" => Some(NMP_EVAL_MAX.load(Ordering::Relaxed) as f64),
            "iir_min_depth" => Some(IIR_MIN_DEPTH.load(Ordering::Relaxed) as f64),
            "lmp_base" => Some(LMP_BASE.load(Ordering::Relaxed) as f64),
            "lmp_depth" => Some(LMP_DEPTH.load(Ordering::Relaxed) as f64),
            "lmp_improving_div" => Some(LMP_IMPROVING_DIV.load(Ordering::Relaxed) as f64),
            "futility_depth" => Some(FUTILITY_DEPTH.load(Ordering::Relaxed) as f64),
            "futility_base" => Some(FUTILITY_BASE.load(Ordering::Relaxed) as f64),
            "futility_slope" => Some(FUTILITY_SLOPE.load(Ordering::Relaxed) as f64),
            "see_quiet_depth" => Some(SEE_QUIET_DEPTH.load(Ordering::Relaxed) as f64),
            "see_quiet_margin" => Some(SEE_QUIET_MARGIN.load(Ordering::Relaxed) as f64),
            "see_capture_depth" => Some(SEE_CAPTURE_DEPTH.load(Ordering::Relaxed) as f64),
            "see_capture_margin" => Some(SEE_CAPTURE_MARGIN.load(Ordering::Relaxed) as f64),
            "singular_min_depth" => Some(SINGULAR_MIN_DEPTH.load(Ordering::Relaxed) as f64),
            "singular_depth_margin" => Some(SINGULAR_DEPTH_MARGIN.load(Ordering::Relaxed) as f64),
            "singular_margin" => Some(SINGULAR_MARGIN.load(Ordering::Relaxed) as f64),
            "singular_multi_margin" => Some(SINGULAR_MULTI_MARGIN.load(Ordering::Relaxed) as f64),
            "lmr_base" => Some(f64::from_bits(LMR_BASE.load(Ordering::Relaxed))),
            "lmr_div" => Some(f64::from_bits(LMR_DIV.load(Ordering::Relaxed))),
            "lmr_pv" => Some(LMR_PV.load(Ordering::Relaxed) as f64),
            "lmr_improving" => Some(LMR_IMPROVING.load(Ordering::Relaxed) as f64),
            "lmr_check" => Some(LMR_CHECK.load(Ordering::Relaxed) as f64),
            "lmr_hist_div" => Some(LMR_HIST_DIV.load(Ordering::Relaxed) as f64),
            "qs_futility" => Some(QS_FUTILITY.load(Ordering::Relaxed) as f64),
            "probcut_margin" => Some(PROBCUT_MARGIN.load(Ordering::Relaxed) as f64),
            "probcut_improving" => Some(PROBCUT_IMPROVING.load(Ordering::Relaxed) as f64),
            "probcut_check_margin" => Some(PROBCUT_CHECK_MARGIN.load(Ordering::Relaxed) as f64),
            "lmr_capture_div" => Some(LMR_CAPTURE_DIV.load(Ordering::Relaxed) as f64),
            "probcut_on" => Some(PROBCUT_ON.load(Ordering::Relaxed) as f64),
            "aspiration_delta" => Some(ASPIRATION_DELTA.load(Ordering::Relaxed) as f64),
            "aspiration_max" => Some(ASPIRATION_MAX.load(Ordering::Relaxed) as f64),
            "aspiration_grow" => Some(ASPIRATION_GROW.load(Ordering::Relaxed) as f64),
            "aspiration_grow_add" => Some(ASPIRATION_GROW_ADD.load(Ordering::Relaxed) as f64),
            "falling_margin" => Some(FALLING_MARGIN.load(Ordering::Relaxed) as f64),
            "hybrid_mat" => Some(HYBRID_MAT.load(Ordering::Relaxed) as f64),
            "conthist_w1" => Some(CONTHIST_W1.load(Ordering::Relaxed) as f64),
            "conthist_w2" => Some(CONTHIST_W2.load(Ordering::Relaxed) as f64),
            "caphist_w" => Some(CAPHIST_W.load(Ordering::Relaxed) as f64),
            "rule50_div" => Some(RULE50_DIV.load(Ordering::Relaxed) as f64),
            _ => None,
        }
    }

    pub fn names() -> &'static [&'static str] {
        &[
            "razor_depth", "razor_margin", "rfp_depth", "rfp_margin", "nmp_min_depth", "nmp_base_red",
            "nmp_depth_div", "nmp_eval_div", "nmp_eval_max", "iir_min_depth", "lmp_base", "lmp_depth",
            "lmp_improving_div", "futility_depth", "futility_base", "futility_slope", "see_quiet_depth", "see_quiet_margin",
            "see_capture_depth", "see_capture_margin", "singular_min_depth", "singular_depth_margin", "singular_margin", "singular_multi_margin",
            "lmr_base", "lmr_div", "lmr_pv", "lmr_improving", "lmr_check", "lmr_hist_div",
            "qs_futility", "aspiration_delta", "aspiration_max", "aspiration_grow", "aspiration_grow_add", "falling_margin",
            "hybrid_mat", "conthist_w1", "conthist_w2", "caphist_w", "rule50_div",
            "probcut_margin", "probcut_improving", "probcut_check_margin", "lmr_capture_div", "probcut_on",
        ]
    }
}

#[derive(Clone, Copy, PartialEq, Debug)]
enum Bound { Exact, Lower, Upper }

#[derive(Clone, Copy)]
struct Tt { key: u64, score: i32, mv: Option<ChessMove>, depth: i8, bound: Bound, age: u8 }

/// One table slot: `data` holds the packed entry and `check` holds `key ^ data`.
/// A write that races with a read leaves the two words disagreeing, so the torn
/// entry fails verification and is ignored; no locks are needed.
struct Slot { check: AtomicU64, data: AtomicU64 }

/// Transposition table shared by every search thread.
pub struct TtTable { slots: Vec<Slot>, clusters: usize }

fn pack_move(m: Option<ChessMove>) -> u64 {
    let Some(m) = m else { return 0 };
    let promo = match m.get_promotion() {
        None => 0,
        Some(Piece::Knight) => 1,
        Some(Piece::Bishop) => 2,
        Some(Piece::Rook) => 3,
        _ => 4,
    };
    (m.get_source().to_index() | m.get_dest().to_index() << 6 | promo << 12) as u64
}

fn unpack_move(v: u64) -> Option<ChessMove> {
    if v == 0 { return None; }
    let promo = match (v >> 12) & 7 {
        0 => None,
        1 => Some(Piece::Knight),
        2 => Some(Piece::Bishop),
        3 => Some(Piece::Rook),
        _ => Some(Piece::Queen),
    };
    Some(ChessMove::new(ALL_SQUARES[(v & 63) as usize], ALL_SQUARES[((v >> 6) & 63) as usize], promo))
}

/// Layout: score 18 bits | move 15 | depth 8 | bound 2 | age 8.
fn pack(t: &Tt) -> u64 { pack_fields(t.score, pack_move(t.mv), t.depth, t.bound, t.age) }

#[inline]
fn pack_fields(score: i32, mv_bits: u64, depth: i8, bound: Bound, age: u8) -> u64 {
    let score = (score.clamp(-(1 << 17) + 1, (1 << 17) - 1) + (1 << 17)) as u64;
    let bound = match bound { Bound::Exact => 0u64, Bound::Lower => 1, Bound::Upper => 2 };
    score | mv_bits << 18 | (depth as u8 as u64) << 33 | bound << 41 | (age as u64) << 43
}

#[inline]
fn unpack_light(d: u64) -> (i32, Bound) {
    let bound = match (d >> 41) & 3 { 0 => Bound::Exact, 1 => Bound::Lower, _ => Bound::Upper };
    ((d & 0x3FFFF) as i32 - (1 << 17), bound)
}

fn unpack(key: u64, d: u64) -> Tt {
    let bound = match (d >> 41) & 3 { 0 => Bound::Exact, 1 => Bound::Lower, _ => Bound::Upper };
    Tt {
        key,
        score: (d & 0x3FFFF) as i32 - (1 << 17),
        mv: unpack_move((d >> 18) & 0x7FFF),
        depth: ((d >> 33) & 0xFF) as u8 as i8,
        bound,
        age: ((d >> 43) & 0xFF) as u8,
    }
}

impl TtTable {
    fn new(mb: usize) -> Self {
        let n = (mb.max(1) * 1024 * 1024 / std::mem::size_of::<Slot>()).max(1024);
        // SF-style 3-slot clusters: probe checks all 3, replacement evicts the shallowest.
        let clusters = (n / 3).max(1);
        Self { slots: (0..n).map(|_| Slot { check: AtomicU64::new(0), data: AtomicU64::new(0) }).collect(), clusters }
    }
    fn clear(&self) {
        for s in &self.slots {
            s.check.store(0, Ordering::Relaxed);
            s.data.store(0, Ordering::Relaxed);
        }
    }
    /// Base slot of k's 3-slot cluster.
    #[inline]
    fn idx(&self, k: u64) -> usize { (((k as u128 * self.clusters as u128) >> 64) as usize) * 3 }
    /// Whatever is in the slot; its key is only meaningful when it matches the probe.
    #[inline]
    fn get(&self, slot: usize) -> Tt {
        let s = &self.slots[slot];
        let d = s.data.load(Ordering::Relaxed);
        unpack(s.check.load(Ordering::Relaxed) ^ d, d)
    }
    #[inline]
    fn put(&self, slot: usize, t: &Tt) { self.put_raw(slot, t.key, pack(t)); }
    /// The slot's (key, packed data) without decoding the move.
    #[inline]
    fn raw(&self, slot: usize) -> (u64, u64) {
        let s = &self.slots[slot];
        let d = s.data.load(Ordering::Relaxed);
        (s.check.load(Ordering::Relaxed) ^ d, d)
    }
    #[inline]
    fn put_raw(&self, slot: usize, key: u64, d: u64) {
        let s = &self.slots[slot];
        s.data.store(d, Ordering::Relaxed);
        s.check.store(key ^ d, Ordering::Relaxed);
    }
}

struct Timeout;
type R = Result<i32, Timeout>;
type MoveBuf = Vec<(i32, ChessMove)>;

#[derive(Clone, Copy)]
pub struct Pos { pub b: Board, pub hm: u32 }

fn is_capture(b: &Board, m: ChessMove) -> bool {
    b.piece_on(m.get_dest()).is_some()
        || (b.piece_on(m.get_source()) == Some(Piece::Pawn)
            && m.get_source().get_file() != m.get_dest().get_file())
}

impl Pos {
    pub fn child(&self, m: ChessMove) -> Pos {
        let reset = self.b.piece_on(m.get_source()) == Some(Piece::Pawn) || is_capture(&self.b, m);
        Pos { b: self.b.make_move_new(m), hm: if reset { 0 } else { self.hm + 1 } }
    }
}

fn insufficient(b: &Board) -> bool {
    if (*b.pieces(Piece::Pawn) | *b.pieces(Piece::Rook) | *b.pieces(Piece::Queen)) != EMPTY { return false; }
    let bi = *b.pieces(Piece::Bishop);
    let n = b.pieces(Piece::Knight).popcnt();
    if n + bi.popcnt() <= 1 { return true; }
    if n == 0 {
        let dark = bi.0 & 0xAA55_AA55_AA55_AA55;
        return dark == 0 || dark == bi.0;
    }
    false
}

fn to_tt(s: i32, ply: usize) -> i32 {
    if s > MATE_BOUND { s + ply as i32 } else if s < -MATE_BOUND { s - ply as i32 } else { s }
}
fn from_tt(s: i32, ply: usize) -> i32 {
    if s > MATE_BOUND { s - ply as i32 } else if s < -MATE_BOUND { s + ply as i32 } else { s }
}

// ---------------------------------------------------------------- SEE

fn attackers_to(b: &Board, sq: Square, occ: BitBoard) -> BitBoard {
    let pawns = *b.pieces(Piece::Pawn);
    let diag = *b.pieces(Piece::Bishop) | *b.pieces(Piece::Queen);
    let orth = *b.pieces(Piece::Rook) | *b.pieces(Piece::Queen);
    (get_pawn_attacks(sq, Color::Black, !EMPTY) & pawns & *b.color_combined(Color::White))
        | (get_pawn_attacks(sq, Color::White, !EMPTY) & pawns & *b.color_combined(Color::Black))
        | (get_knight_moves(sq) & *b.pieces(Piece::Knight))
        | (get_bishop_moves(sq, occ) & diag)
        | (get_rook_moves(sq, occ) & orth)
        | (get_king_moves(sq) & *b.pieces(Piece::King))
}

/// Static exchange evaluation: does `m` win at least `thr` centipawns? (pins ignored)
fn see_ge(b: &Board, m: ChessMove, thr: i32) -> bool {
    if m.get_promotion().is_some() { return true; }
    let (from, to) = (m.get_source(), m.get_dest());
    let mover = match b.piece_on(from) { Some(p) => p, None => return true };
    let ep = mover == Piece::Pawn && from.get_file() != to.get_file() && b.piece_on(to).is_none();
    let gain = if ep { VALUES[0] } else { b.piece_on(to).map_or(0, |p| VALUES[p.to_index()]) };
    let mut swap = gain - thr;
    if swap < 0 { return false; }
    swap = VALUES[mover.to_index()] - swap;
    if swap <= 0 { return true; }

    let mut occ = *b.combined() ^ BitBoard::from_square(from) ^ BitBoard::from_square(to);
    if ep { occ = occ ^ BitBoard::from_square(Square::make_square(from.get_rank(), to.get_file())); }
    let diag = *b.pieces(Piece::Bishop) | *b.pieces(Piece::Queen);
    let orth = *b.pieces(Piece::Rook) | *b.pieces(Piece::Queen);
    let mut attackers = attackers_to(b, to, occ);
    let mut stm = b.side_to_move();
    let mut res = 1;
    loop {
        stm = !stm;
        attackers = attackers & occ;
        let mine = attackers & *b.color_combined(stm);
        if mine == EMPTY { break; }
        res ^= 1;
        let mut pick = None;
        for pc in [Piece::Pawn, Piece::Knight, Piece::Bishop, Piece::Rook, Piece::Queen, Piece::King] {
            let bb = mine & *b.pieces(pc);
            if bb != EMPTY { pick = bb.into_iter().next().map(|s| (pc, s)); break; }
        }
        let (pc, sq) = match pick { Some(x) => x, None => break };
        if pc == Piece::King {
            let theirs = attackers & *b.color_combined(!stm);
            let r = if theirs != EMPTY { res ^ 1 } else { res };
            return r == 1;
        }
        swap = VALUES[pc.to_index()] - swap;
        if swap < res { break; }
        occ = occ ^ BitBoard::from_square(sq);
        if pc == Piece::Pawn || pc == Piece::Bishop || pc == Piece::Queen {
            attackers = attackers | (get_bishop_moves(to, occ) & diag);
        }
        if pc == Piece::Rook || pc == Piece::Queen {
            attackers = attackers | (get_rook_moves(to, occ) & orth);
        }
    }
    res == 1
}

/// Moves `list[i..]`'s best-scored entry to slot `i` and returns it.
fn pick(list: &mut [(i32, ChessMove)], i: usize) -> ChessMove {
    let mut best = i;
    for j in i + 1..list.len() {
        if list[j].0 > list[best].0 { best = j; }
    }
    list.swap(i, best);
    list[i].1
}

// ---------------------------------------------------------------- searcher

pub struct Searcher {
    /// Suppresses `info` output (benchmarks).
    pub quiet: bool,
    pub ctl: Arc<PonderCtl>,
    tt: Arc<TtTable>,
    helpers: Vec<Searcher>,
    n_threads: usize,
    hstop: Arc<AtomicBool>,
    parent_stop: Option<Arc<AtomicBool>>,
    total: Arc<AtomicU64>,
    age: u8,
    killers: [[Option<ChessMove>; 2]; MAX_PLY],
    history: Vec<i32>,
    counter: [[Option<ChessMove>; 64]; 6],
    conthist: [Vec<i32>; 2],
    caphist: Vec<i32>,
    prev: [Option<(usize, usize)>; MAX_PLY + 2],
    evals: [i32; MAX_PLY + 2],
    /// SF ss->statScore / moveCount / cutoffCnt / doubleExtensions per ply (RKENG2 full port).
    stat_score: [i32; MAX_PLY + 2],
    move_cnt: [i32; MAX_PLY + 2],
    cutoff_cnt: [i32; MAX_PLY + 2],
    dbl_ext: [i32; MAX_PLY + 2],
    nmp_min_ply: usize,
    bufs: Vec<MoveBuf>,
    qbufs: Vec<Vec<ChessMove>>,
    lmr: Vec<i32>,
    hist: Vec<u64>,
    root_idx: i64,
    pub nodes: u64,
    pub completed_depth: i32,
    /// Deepest ply reached on a PV node in the current iteration (reported as `seldepth`).
    pub seldepth: i32,
    deadline: Option<Instant>,
    iter_move: Option<ChessMove>,
    iter_good: bool, // iter_move beat the window's lower bound, so it is safe to play if time runs out
    soft_deadline: Option<Instant>,
    stop: Arc<AtomicBool>,
    start: Option<Instant>,
    ecache: Vec<(u64, i32)>,
    use_nnue: bool,
    acc: Vec<nnue::Acc>,
}

impl Searcher {
    pub fn new(stop: Arc<AtomicBool>) -> Self {
        Self::build(stop, Arc::new(TtTable::new(DEFAULT_HASH_MB)))
    }

    fn build(stop: Arc<AtomicBool>, tt: Arc<TtTable>) -> Self {
        let mut lmr = vec![0i32; 64 * 64];
        for d in 1..64usize {
            for i in 1..64usize {
                lmr[d * 64 + i] = (params::lmr_base()
                    + (d as f64).ln() * (i as f64).ln() / params::lmr_div()) as i32;
            }
        }
        Searcher {
            quiet: false,
            ctl: Arc::new(PonderCtl::default()),
            tt,
            helpers: Vec::new(),
            n_threads: 4,
            hstop: Arc::new(AtomicBool::new(false)),
            parent_stop: None,
            total: Arc::new(AtomicU64::new(0)),
            age: 0,
            killers: [[None; 2]; MAX_PLY],
            history: vec![0; 2 * 64 * 64],
            counter: [[None; 64]; 6],
            conthist: [vec![0; 2 * 6 * 64 * 6 * 64], vec![0; 2 * 6 * 64 * 6 * 64]],
            caphist: vec![0; 2 * 6 * 64 * 6],
            prev: [None; MAX_PLY + 2],
            evals: [NO_EVAL; MAX_PLY + 2],
            stat_score: [0; MAX_PLY + 2],
            move_cnt: [0; MAX_PLY + 2],
            cutoff_cnt: [0; MAX_PLY + 2],
            dbl_ext: [0; MAX_PLY + 2],
            nmp_min_ply: 0,
            bufs: (0..MAX_PLY + 2).map(|_| Vec::new()).collect(),
            qbufs: (0..MAX_PLY + 2).map(|_| Vec::new()).collect(),
            lmr,
            hist: Vec::new(),
            root_idx: 0,
            nodes: 0,
            completed_depth: 0, seldepth: 0,
            deadline: None,
            iter_move: None,
            iter_good: false,
            soft_deadline: None,
            stop,
            start: None,
            ecache: vec![(0, 0); 1 << 20],
            use_nnue: nnue::loaded().is_some(),
            acc: vec![nnue::Acc::ZERO; MAX_PLY + 2],
        }
    }

    /// A helper thread's searcher: same table, its own history and caches.
    fn helper(&self) -> Self {
        let mut h = Self::build(self.hstop.clone(), self.tt.clone());
        h.parent_stop = Some(self.stop.clone());
        h.total = self.total.clone();
        h.ctl = self.ctl.clone();
        h
    }

    fn rebuild_helpers(&mut self) {
        self.helpers = (1..self.n_threads).map(|_| self.helper()).collect();
    }

    pub fn threads(&self) -> usize { self.n_threads }

    /// Total search threads, including the one that picks the move.
    pub fn set_threads(&mut self, n: usize) {
        self.n_threads = n.clamp(1, 64);
        self.rebuild_helpers();
    }

    pub fn resize_tt(&mut self, mb: usize) {
        self.tt = Arc::new(TtTable::new(mb));
        self.rebuild_helpers();
    }

    pub fn clear(&mut self) {
        self.tt.clear();
        self.history.iter_mut().for_each(|x| *x = 0);
        self.counter = [[None; 64]; 6];
        self.conthist[0].iter_mut().for_each(|x| *x = 0);
        self.conthist[1].iter_mut().for_each(|x| *x = 0);
        self.caphist.iter_mut().for_each(|x| *x = 0);
        self.age = 0;
        for h in &mut self.helpers {
            h.history.iter_mut().for_each(|x| *x = 0);
            h.counter = [[None; 64]; 6];
            h.conthist[0].iter_mut().for_each(|x| *x = 0);
            h.conthist[1].iter_mut().for_each(|x| *x = 0);
            h.caphist.iter_mut().for_each(|x| *x = 0);
            h.age = 0;
        }
    }

    /// Nodes searched by all threads so far in the current search.
    pub fn total_nodes(&self) -> u64 {
        self.total.load(Ordering::Relaxed) + (self.nodes & 255)
    }

    /// Static eval with a small hash cache. With a net loaded, `acc[ply]` is the
    /// incrementally updated feature accumulator for this node.
    fn eval(&mut self, b: &Board, hm: u32, ply: usize) -> i32 {
        let mut s = finish(b, self.core(b, ply), hm);
        if !self.use_nnue { s += 10; }
        s
    }

    fn hybrid_use_hce(b: &Board) -> bool {
        let t = params::hybrid_mat();
        if t >= 5000 { return false; }
        let mut diff = 0i32;
        for sq in *b.combined() {
            let v = VALUES[b.piece_on(sq).unwrap().to_index() as usize];
            if b.color_on(sq).unwrap() == Color::White { diff += v; } else { diff -= v; }
        }
        diff.abs() > t
    }

    fn core(&mut self, b: &Board, ply: usize) -> i32 {
        let h = b.get_hash();
        let i = (h as usize) & ((1 << 20) - 1);
        let (k, v) = self.ecache[i];
        if k == h { return v; }
        let c = if self.use_nnue && !Self::hybrid_use_hce(b) {
            nnue::loaded().unwrap().cp_white(&self.acc[ply], b.side_to_move(), nnue::out_bucket(b))
        } else {
            hce(b)
        };
        self.ecache[i] = (h, c);
        c
    }

    fn note_move(&mut self, ply: usize, before: &Board, after: &Board, mv: ChessMove) {
        if !self.use_nnue { return; }
        let cur = self.acc[ply];
        self.acc[ply + 1] = nnue::loaded().unwrap().update(&cur, before, after, mv);
    }

    fn note_null(&mut self, ply: usize) {
        if !self.use_nnue { return; }
        self.acc[ply + 1] = self.acc[ply];
    }

    #[inline]
    fn idx(&self, k: u64) -> usize { self.tt.idx(k) }
    fn probe(&self, k: u64) -> Option<Tt> {
        if k == 0 { return None; }
        let base = self.idx(k);
        for s in base..base + 3 {
            let e = self.tt.get(s);
            if e.key == k { return Some(e); }
        }
        None
    }
    fn store(&mut self, k: u64, depth: i32, score: i32, bound: Bound, mv: Option<ChessMove>, ply: usize) {
        let base = self.idx(k);
        // Prefer the slot already holding k; otherwise evict the shallowest
        // entry in the cluster (stale-age entries first on ties).
        let mut slot = base;
        let mut o = self.tt.get(base);
        let mut same = o.key == k;
        if !same {
            for s in base + 1..base + 3 {
                let e = self.tt.get(s);
                if e.key == k { slot = s; o = e; same = true; break; }
                if (e.depth as i32) < (o.depth as i32)
                    || ((e.depth as i32) == (o.depth as i32) && o.age == self.age && e.age != self.age) {
                    slot = s; o = e;
                }
            }
        }
        let better = o.key == 0 || o.age != self.age || bound == Bound::Exact || depth + 4 > o.depth as i32;
        if !better { return; }
        let mv = if mv.is_none() && same { o.mv } else { mv };
        self.tt.put(slot, &Tt { key: k, score: to_tt(score, ply), mv, depth: depth as i8, bound, age: self.age });
    }

    /// Replaces only shallow or stale entries, so quiescence never evicts real search results.
    fn store_q(&mut self, k: u64, score: i32, bound: Bound, ply: usize) {
        let base = self.idx(k);
        for slot in base..base + 3 {
            let (okey, od) = self.tt.raw(slot);
            let (odepth, oage) = (((od >> 33) & 0xFF) as u8 as i8, ((od >> 43) & 0xFF) as u8);
            if okey == k {
                if odepth <= 0 {
                    let mv_bits = (od >> 18) & 0x7FFF;
                    self.tt.put_raw(slot, k, pack_fields(to_tt(score, ply), mv_bits, 0, bound, self.age));
                }
                return;
            }
            if okey == 0 || oage != self.age || odepth <= 0 {
                self.tt.put_raw(slot, k, pack_fields(to_tt(score, ply), 0, 0, bound, self.age));
                return;
            }
        }
    }

    /// Score and bound only, for quiescence: skips decoding the stored move.
    #[inline]
    fn probe_score(&self, k: u64) -> Option<(i32, Bound)> {
        if k == 0 { return None; }
        let base = self.idx(k);
        for s in base..base + 3 {
            let (key, d) = self.tt.raw(s);
            if key == k { return Some(unpack_light(d)); }
        }
        None
    }

    /// Pulls the child's table slot into cache while its accumulator is being updated.
    #[inline]
    fn prefetch(&self, k: u64) {
        #[cfg(target_arch = "x86_64")]
        // SAFETY: idx() is always inside the table; a prefetch never faults.
        unsafe {
            use std::arch::x86_64::{_mm_prefetch, _MM_HINT_T0};
            _mm_prefetch(self.tt.slots.as_ptr().add(self.idx(k)) as *const i8, _MM_HINT_T0);
        }
    }

    fn check_time(&self) -> Result<(), Timeout> {
        if self.stop.load(Ordering::Relaxed) { return Err(Timeout); }
        if let Some(p) = &self.parent_stop { if p.load(Ordering::Relaxed) { return Err(Timeout); } }
        let nl = self.ctl.nodes_limit.load(Ordering::Relaxed);
        if nl > 0 && self.total_nodes() >= nl { return Err(Timeout); }
        if self.ctl.pondering.load(Ordering::SeqCst) { return Ok(()); }
        let hit = self.ctl.hit_ns.load(Ordering::SeqCst);
        if hit != 0 {
            let hard = self.ctl.hard_ms.load(Ordering::SeqCst);
            if hard == 0 { return Ok(()); }
            return if Instant::now() >= instant_at(hit) + Duration::from_millis(hard) { Err(Timeout) } else { Ok(()) };
        }
        match self.deadline { Some(d) if Instant::now() >= d => Err(Timeout), _ => Ok(()) }
    }

    /// Soft budget and its start: the search's own while thinking normally, none while
    /// pondering, and measured from the `ponderhit` once one has arrived.
    fn eff_timing(&self, soft: Option<Duration>) -> (Option<Duration>, Option<Instant>) {
        if self.ctl.pondering.load(Ordering::SeqCst) { return (None, None); }
        let hit = self.ctl.hit_ns.load(Ordering::SeqCst);
        if hit != 0 {
            let ms = self.ctl.soft_ms.load(Ordering::SeqCst);
            return if ms == 0 { (None, None) } else { (Some(Duration::from_millis(ms)), Some(instant_at(hit))) };
        }
        (soft, self.start)
    }

    /// The reply the table expects after `m`, for `bestmove .. ponder ..`.
    pub fn ponder_move(&self, b: &Board, m: ChessMove) -> Option<ChessMove> {
        let c = b.make_move_new(m);
        let e = self.probe(c.get_hash())?;
        let mv = e.mv?;
        MoveGen::new_legal(&c).any(|x| x == mv).then_some(mv)
    }
    fn visit(&mut self) -> Result<(), Timeout> {
        self.nodes += 1;
        if self.nodes & 255 == 0 {
            self.total.fetch_add(256, Ordering::Relaxed);
            self.check_time()?;
        }
        Ok(())
    }

    /// Draw by 50 moves, insufficient material, or repetition. A repeat of a
    /// position inside the search tree counts as a draw (twofold); repeats that
    /// reach back into the game history need a third occurrence.
    fn drawn(&self, p: &Pos) -> bool {
        if p.hm >= 100 || insufficient(&p.b) { return true; }
        let h = p.b.get_hash();
        let n = self.hist.len() as i64;
        let lo = (n - 1 - p.hm as i64).max(0);
        let (mut i, mut cnt) = (n - 3, 1);
        while i >= lo {
            if self.hist[i as usize] == h {
                if i >= self.root_idx { return true; }
                cnt += 1;
                if cnt >= 3 { return true; }
            }
            i -= 2;
        }
        false
    }

    // ------------------------------------------------------------ ordering

    fn hidx(c: Color, m: ChessMove) -> usize {
        c.to_index() * 4096 + m.get_source().to_index() * 64 + m.get_dest().to_index()
    }

    #[inline]
    fn conthist_idx(stm: Color, pc: usize, m: ChessMove, prev: (usize, usize)) -> usize {
        (((stm.to_index() * 6 + pc) * 64 + m.get_dest().to_index()) * 6 + prev.0) * 64 + prev.1
    }

    #[inline]
    fn caphist_idx(stm: Color, apc: usize, m: ChessMove, vpc: usize) -> usize {
        ((stm.to_index() * 6 + apc) * 64 + m.get_dest().to_index()) * 6 + vpc
    }

    fn score_move(&self, p: &Pos, m: ChessMove, tt: Option<ChessMove>, ply: usize) -> i32 {
        if Some(m) == tt { return 2_000_000; }
        let b = &p.b;
        if let Some(pr) = m.get_promotion() {
            return if pr == Piece::Queen { 1_500_000 } else { -2_000_000 };
        }
        if is_capture(b, m) {
            let v = b.piece_on(m.get_dest()).map_or(VALUES[0], |x| VALUES[x.to_index()]);
            let a = b.piece_on(m.get_source()).map_or(VALUES[0], |x| VALUES[x.to_index()]);
            let good = v >= a || see_ge(b, m, 0);
            let base = if good { 1_000_000 + 10 * v - a } else { -500_000 + 10 * v - a };
            let w = params::caphist_w();
            if w == 0 { return base; }
            let apc = b.piece_on(m.get_source()).map_or(0, |x| x.to_index());
            let vpc = b.piece_on(m.get_dest()).map_or(0, |x| x.to_index());
            return base + w * self.caphist[Self::caphist_idx(b.side_to_move(), apc, m, vpc)];
        }
        if ply < MAX_PLY {
            if Some(m) == self.killers[ply][0] { return 900_000; }
            if Some(m) == self.killers[ply][1] { return 800_000; }
            if let Some((pc, to)) = self.prev[ply] {
                if Some(m) == self.counter[pc][to] { return 700_000; }
            }
        }
        let mut s = 2 * self.history[Self::hidx(b.side_to_move(), m)];
        let (w1, w2) = (params::conthist_w1(), params::conthist_w2());
        if (w1 != 0 || w2 != 0) && ply < MAX_PLY {
            if let Some(pc) = b.piece_on(m.get_source()).map(|x| x.to_index()) {
                if w1 != 0 {
                    if let Some(pp) = self.prev[ply] {
                        s += w1 * self.conthist[0][Self::conthist_idx(b.side_to_move(), pc, m, pp)];
                    }
                }
                if w2 != 0 && ply >= 1 {
                    if let Some(gp) = self.prev[ply - 1] {
                        s += w2 * self.conthist[1][Self::conthist_idx(b.side_to_move(), pc, m, gp)];
                    }
                }
            }
        }
        s
    }

    fn gen(&self, p: &Pos, caps_only: bool, tt: Option<ChessMove>, ply: usize, out: &mut MoveBuf) {
        out.clear();
        if caps_only {
            let mut g = MoveGen::new_legal(&p.b);
            g.set_iterator_mask(*p.b.color_combined(!p.b.side_to_move()));
            for m in &mut g { out.push((self.score_move(p, m, None, ply), m)); }
            let rest = if p.b.en_passant().is_some() { !EMPTY } else { BitBoard(0xFF00_0000_0000_00FF) };
            g.set_iterator_mask(rest);
            for m in &mut g {
                if m.get_promotion().is_some() || is_capture(&p.b, m) {
                    out.push((self.score_move(p, m, None, ply), m));
                }
            }
        } else {
            for m in MoveGen::new_legal(&p.b) { out.push((self.score_move(p, m, tt, ply), m)); }
        }
    }

    fn bump(h: &mut i32, b: i32) { *h += b - *h * b.abs() / HIST_MAX; }

    /// Quiet move `m` caused a beta cutoff: update killers, counter move and history.
    fn reward(&mut self, stm: Color, b: &Board, m: ChessMove, depth: i32, ply: usize, tried: &[ChessMove]) {
        let bonus = (160 * depth - 80).min(1600);
        if self.killers[ply][0] != Some(m) {
            self.killers[ply][1] = self.killers[ply][0];
            self.killers[ply][0] = Some(m);
        }
        if let Some((pc, to)) = self.prev[ply] { self.counter[pc][to] = Some(m); }
        let i = Self::hidx(stm, m);
        Self::bump(&mut self.history[i], bonus);
        for &q in tried {
            let j = Self::hidx(stm, q);
            Self::bump(&mut self.history[j], -bonus);
        }
        if let Some(pc) = b.piece_on(m.get_source()).map(|x| x.to_index()) {
            if let Some(pp) = self.prev[ply] {
                Self::bump(&mut self.conthist[0][Self::conthist_idx(stm, pc, m, pp)], bonus);
                for &q in tried {
                    if let Some(pq) = b.piece_on(q.get_source()).map(|x| x.to_index()) {
                        let j = Self::conthist_idx(stm, pq, q, pp);
                        Self::bump(&mut self.conthist[0][j], -bonus);
                    }
                }
            }
            if ply >= 1 {
                if let Some(gp) = self.prev[ply - 1] {
                    Self::bump(&mut self.conthist[1][Self::conthist_idx(stm, pc, m, gp)], bonus);
                    for &q in tried {
                        if let Some(pq) = b.piece_on(q.get_source()).map(|x| x.to_index()) {
                            let j = Self::conthist_idx(stm, pq, q, gp);
                            Self::bump(&mut self.conthist[1][j], -bonus);
                        }
                    }
                }
            }
        }
    }

    /// Capture `m` caused a beta cutoff: update capture history.
    fn reward_capture(&mut self, stm: Color, b: &Board, m: ChessMove, depth: i32) {
        let bonus = (160 * depth - 80).min(1600);
        if let (Some(apc), Some(vpc)) = (
            b.piece_on(m.get_source()).map(|x| x.to_index()),
            b.piece_on(m.get_dest()).map(|x| x.to_index()),
        ) {
            let j = Self::caphist_idx(stm, apc, m, vpc);
            Self::bump(&mut self.caphist[j], bonus);
        }
    }

    /// SF stat_bonus(depth) = min(336*depth - 547, 1561).
    fn stat_bonus(d: i32) -> i32 { (336 * d - 547).min(1561) }

    /// Continuation-history sum for a quiet move (prev ply + prev-prev ply), 0 if unavailable.
    fn cont_hist_val(&self, stm: Color, b: &Board, m: ChessMove, ply: usize) -> i32 {
        let mut s = 0;
        if ply < MAX_PLY {
            if let Some(pc) = b.piece_on(m.get_source()).map(|x| x.to_index()) {
                if let Some(pp) = self.prev[ply] {
                    s += self.conthist[0][Self::conthist_idx(stm, pc, m, pp)];
                }
                if ply >= 1 {
                    if let Some(gp) = self.prev[ply - 1] {
                        s += self.conthist[1][Self::conthist_idx(stm, pc, m, gp)];
                    }
                }
            }
        }
        s
    }

    /// Bump main + continuation histories for a quiet move (SF update_quiet_stats core).
    fn bump_quiet_hist(&mut self, stm: Color, b: &Board, m: ChessMove, ply: usize, bonus: i32) {
        let i = Self::hidx(stm, m);
        Self::bump(&mut self.history[i], bonus);
        if ply < MAX_PLY {
            if let Some(pc) = b.piece_on(m.get_source()).map(|x| x.to_index()) {
                if let Some(pp) = self.prev[ply] {
                    let j = Self::conthist_idx(stm, pc, m, pp);
                    Self::bump(&mut self.conthist[0][j], bonus);
                }
                if ply >= 1 {
                    if let Some(gp) = self.prev[ply - 1] {
                        let j = Self::conthist_idx(stm, pc, m, gp);
                        Self::bump(&mut self.conthist[1][j], bonus);
                    }
                }
            }
        }
    }

    /// SF Step-14 SEE exception: after this move, an enemy queen/rook/king is
    /// under attack by us that was not attacked before (discovered attack).
    fn discovered_attack(&self, p: &Pos, c: &Pos) -> bool {
        let us = p.b.side_to_move();
        for pc in [Piece::Queen, Piece::Rook, Piece::King] {
            let sqs = *c.b.pieces(pc) & *c.b.color_combined(!us);
            for sq in sqs {
                if attackers_to(&c.b, sq, *c.b.combined()) & *c.b.color_combined(us) != EMPTY
                    && attackers_to(&p.b, sq, *p.b.combined()) & *p.b.color_combined(us) == EMPTY {
                    return true;
                }
            }
        }
        false
    }

    // ------------------------------------------------------------ search

    fn quiesce(&mut self, p: &Pos, alpha: i32, beta: i32, ply: usize) -> R {
        let mut list = std::mem::take(&mut self.bufs[ply]);
        let r = self.qs(p, alpha, beta, ply, &mut list);
        self.bufs[ply] = list;
        r
    }

    fn qs(&mut self, p: &Pos, mut alpha: i32, beta: i32, ply: usize, list: &mut MoveBuf) -> R {
        self.visit()?;
        if ply >= MAX_PLY - 1 { return Ok(self.eval(&p.b, p.hm, ply)); }
        if beta - alpha > 1 && self.seldepth < ply as i32 + 1 { self.seldepth = ply as i32 + 1; }
        let in_check = *p.b.checkers() != EMPTY;
        let a0 = alpha;
        let key = p.b.get_hash();
        let mut best;
        let stand;
        if in_check {
            self.gen(p, false, None, ply, list);
            if list.is_empty() { return Ok(-MATE + ply as i32); }
            if self.drawn(p) { return Ok(0); }
            stand = -INF;
            best = -INF;
        } else {
            if self.drawn(p) { return Ok(0); }
            if beta - alpha == 1 {
                if let Some((escore, ebound)) = self.probe_score(key) {
                    let s = from_tt(escore, ply);
                    match ebound {
                        Bound::Exact => return Ok(s),
                        Bound::Lower if s >= beta => return Ok(s),
                        Bound::Upper if s <= alpha => return Ok(s),
                        _ => {}
                    }
                }
            }
            stand = self.eval(&p.b, p.hm, ply);
            if stand >= beta { return Ok(stand); }
            alpha = alpha.max(stand);
            best = stand;
            self.gen(p, true, None, ply, list);
        }
        // SF qsearch Step 6 pruning state.
        let futility_base = stand + params::qs_futility();
        let prev_sq = if ply > 0 { self.prev[ply].map(|(_, to)| to) } else { None };
        let mut move_count = 0i32;
        let mut quiet_evasions = 0i32;
        for i in 0..list.len() {
            let m = pick(list, i);
            move_count += 1;
            if !in_check && list[i].0 < 0 { break; }
            let c = p.child(m);
            let gives_check = *c.b.checkers() != EMPTY;
            if best > -MATE_BOUND {
                if !gives_check
                    && prev_sq != Some(m.get_dest().to_index())
                    && futility_base > -MATE_BOUND
                    && m.get_promotion().is_none() {
                    if move_count > 2 { continue; }
                    let victim = p.b.piece_on(m.get_dest()).map_or(VALUES[0], |x| VALUES[x.to_index()]);
                    let fut_val = futility_base + victim;
                    if fut_val <= alpha { best = best.max(fut_val); continue; }
                    if futility_base <= alpha && !see_ge(&p.b, m, 1) {
                        best = best.max(futility_base);
                        continue;
                    }
                }
                if quiet_evasions > 1 { break; }
                if !is_capture(&p.b, m) {
                    let (mut c0, mut c1) = (0, 0);
                    if let Some(pc) = p.b.piece_on(m.get_source()).map(|x| x.to_index()) {
                        if let Some(pp) = self.prev[ply] {
                            c0 = self.conthist[0][Self::conthist_idx(p.b.side_to_move(), pc, m, pp)];
                        }
                        if ply >= 1 {
                            if let Some(gp) = self.prev[ply - 1] {
                                c1 = self.conthist[1][Self::conthist_idx(p.b.side_to_move(), pc, m, gp)];
                            }
                        }
                    }
                    if c0 < 0 && c1 < 0 { continue; }
                }
                if !see_ge(&p.b, m, -95) { continue; }
            }
            if !is_capture(&p.b, m) && in_check { quiet_evasions += 1; }
            self.prefetch(c.b.get_hash());
            self.note_move(ply, &p.b, &c.b, m);
            self.hist.push(c.b.get_hash());
            let r = self.quiesce(&c, -beta, -alpha, ply + 1);
            self.hist.pop();
            let s = -r?;
            if s > best { best = s; }
            if s >= beta {
                if !in_check { self.store_q(key, s, Bound::Lower, ply); }
                return Ok(s);
            }
            if s > alpha { alpha = s; }
        }
        if !in_check {
            let bound = if best > a0 { Bound::Exact } else { Bound::Upper };
            self.store_q(key, best, bound, ply);
        }
        Ok(best)
    }

    fn negamax(&mut self, p: &Pos, depth: i32, alpha: i32, beta: i32, ply: usize, nul: bool,
               excl: Option<ChessMove>, cut: bool) -> R {
        if depth <= 0 && *p.b.checkers() == EMPTY { return self.quiesce(p, alpha, beta, ply); }
        let mut list = std::mem::take(&mut self.bufs[ply]);
        let mut quiets = std::mem::take(&mut self.qbufs[ply]);
        let r = self.node(p, depth, alpha, beta, ply, nul, excl, cut, &mut list, &mut quiets);
        self.bufs[ply] = list;
        self.qbufs[ply] = quiets;
        r
    }

    #[allow(clippy::too_many_arguments)]
    fn node(&mut self, p: &Pos, mut depth: i32, mut alpha: i32, mut beta: i32, ply: usize, nul: bool,
            excl: Option<ChessMove>, cut: bool, list: &mut MoveBuf, quiets: &mut Vec<ChessMove>) -> R {
        self.visit()?;
        if ply >= MAX_PLY - 1 { return Ok(self.eval(&p.b, p.hm, ply)); }
        let root = ply == 0;
        let pv = beta - alpha > 1;
        if pv && self.seldepth < ply as i32 + 1 { self.seldepth = ply as i32 + 1; }
        let in_check = *p.b.checkers() != EMPTY;
        if in_check { depth += 1; }
        if depth <= 0 { return self.quiesce(p, alpha, beta, ply); }

        if !root {
            if !in_check && self.drawn(p) { return Ok(0); }
            // Endgame tablebases are exact right after a capture or pawn move.
            if p.hm == 0 && tb::max_pieces() > 0 {
                if let Some(o) = tb::probe_wdl(&p.b) {
                    return Ok(match o {
                        tb::Outcome::Win => TB_WIN - ply as i32,
                        tb::Outcome::Loss => -TB_WIN + ply as i32,
                        tb::Outcome::Draw => 0,
                    });
                }
            }
            // Mate distance pruning.
            alpha = alpha.max(-MATE + ply as i32);
            beta = beta.min(MATE - ply as i32 - 1);
            if alpha >= beta { return Ok(alpha); }
        }
        let a0 = alpha;

        if ply + 2 < MAX_PLY + 2 { self.cutoff_cnt[ply + 2] = 0; }
        self.stat_score[ply] = 0;

        // Step 4: TT lookup (SF cutoff condition + quiet ttMove history updates).
        let key = p.b.get_hash();
        let ent = self.probe(key);
        let tt_mv = ent.and_then(|e| e.mv);
        let ent_depth = ent.map_or(-1, |e| e.depth as i32);
        let tt_value = ent.map_or(NO_EVAL, |e| from_tt(e.score, ply));
        let tt_pv = pv || ent.map_or(false, |e| e.bound == Bound::Exact);
        let tt_capture = tt_mv.map_or(false, |mv| is_capture(&p.b, mv));
        let likely_fail_low = pv && ent.map_or(false, |e| {
            e.bound == Bound::Upper && e.depth as i32 >= depth
        }) && tt_mv.is_some();
        if let Some(e) = ent {
            if !pv && excl.is_none() && e.depth as i32 > depth - (e.bound == Bound::Exact) as i32 {
                let s = from_tt(e.score, ply);
                let hit = match e.bound {
                    Bound::Exact => true,
                    Bound::Lower => s >= beta,
                    Bound::Upper => s <= alpha,
                };
                if hit {
                    // SF Step-4 history updates for a quiet ttMove.
                    if let Some(m) = tt_mv {
                        if !is_capture(&p.b, m) {
                            let stm0 = p.b.side_to_move();
                            if s >= beta {
                                self.bump_quiet_hist(stm0, &p.b, m, ply, Self::stat_bonus(depth));
                            } else {
                                self.bump_quiet_hist(stm0, &p.b, m, ply, -Self::stat_bonus(depth));
                            }
                        }
                    }
                    return Ok(s);
                }
            }
        }

        // Step 6: static eval (ttValue can refine it, ~7 Elo in SF).
        let stat = if in_check { NO_EVAL } else { self.eval(&p.b, p.hm, ply) };
        self.evals[ply] = stat;
        let improvement = if in_check {
            0
        } else if ply >= 2 && self.evals[ply - 2] != NO_EVAL {
            stat - self.evals[ply - 2]
        } else if ply >= 4 && self.evals[ply - 4] != NO_EVAL {
            stat - self.evals[ply - 4]
        } else {
            173
        };
        let improving = improvement > 0;
        let mut eval = stat;
        if let Some(e) = ent {
            let tv = from_tt(e.score, ply);
            if (tv > eval && e.bound == Bound::Lower) || (tv < eval && e.bound == Bound::Upper) {
                eval = tv;
            }
        }

        if excl.is_none() && !in_check {
            // Step 7: Razoring (SF16 form).
            if eval < alpha - 456 - 252 * depth * depth {
                let v = self.quiesce(p, alpha - 1, alpha, ply)?;
                if v < alpha { return Ok(v); }
            }
            // Step 8: Futility pruning, child node (SF16 form).
            if !tt_pv && depth < 9 && eval >= beta && eval < MATE_BOUND
                && eval - 140 * (depth - improving as i32)
                    - (if ply > 0 { self.stat_score[ply - 1] } else { 0 }) / 306 >= beta {
                return Ok(eval);
            }
            // Step 9: Null-move pruning with verification search (SF16 form).
            if !pv && nul && beta.abs() < MATE_BOUND {
                let stm = p.b.side_to_move();
                let non_pawn = *p.b.color_combined(stm) & !(*p.b.pieces(Piece::Pawn) | *p.b.pieces(Piece::King));
                let prev_stat_score = if ply > 0 { self.stat_score[ply - 1] } else { 0 };
                if prev_stat_score < 17329 && eval >= beta && eval >= stat
                    && stat >= beta - 21 * depth - improvement / 13 + 258
                    && non_pawn != EMPTY && ply >= self.nmp_min_ply {
                    if let Some(nb) = p.b.null_move() {
                        let np = Pos { b: nb, hm: p.hm + 1 };
                        self.note_null(ply);
                        self.prev[ply + 1] = None;
                        let red = ((eval - beta) / 173).min(6) + depth / 3 + 4;
                        self.hist.push(nb.get_hash());
                        let r = self.negamax(&np, depth - red, -beta, -beta + 1, ply + 1, false, None, !cut);
                        self.hist.pop();
                        let mut sc = -r?;
                        if sc >= beta {
                            sc = sc.min(TB_WIN - 1);
                            if self.nmp_min_ply > 0 || depth < 14 { return Ok(sc); }
                            // Verification search with NMP disabled below nmp_min_ply.
                            let saved_min = self.nmp_min_ply;
                            self.nmp_min_ply = ply + 3 * (depth - red) as usize / 4;
                            let vr = self.negamax(p, depth - red, beta - 1, beta, ply, false, None, false);
                            self.nmp_min_ply = saved_min;
                            if -vr? >= beta { return Ok(sc); }
                        }
                    }
                }
            }
        }

        // Step 10: no ttMove at PV nodes -> search shallower; cut nodes likewise at depth>=8.
        if pv && tt_mv.is_none() && excl.is_none() && !in_check {
            let extra = if ent_depth >= depth { 2 } else { 0 };
            depth -= 2 + extra;
        }
        if depth <= 0 { return self.quiesce(p, alpha, beta, ply); }
        if cut && depth >= 8 && tt_mv.is_none() && excl.is_none() && !in_check { depth -= 2; }

        // ProbCut (SF16 step 11, RKENG2/F38): if a good capture holds well
        // above beta in a shallow search, prune the whole node. Non-PV only.
        if params::probcut_on() > 0 && !pv && excl.is_none() && !in_check && depth > 3 && beta.abs() < MATE_BOUND {
            let prob_beta = beta + params::probcut_margin()
                - params::probcut_improving() * improving as i32;
            let tt_blocks = ent.map_or(false, |e| {
                e.depth as i32 >= depth - 3 && from_tt(e.score, ply) < prob_beta
            });
            if !tt_blocks && prob_beta < MATE_BOUND {
                self.gen(p, true, None, ply, list);
                for i in 0..list.len() {
                    let m = pick(list, i);
                    if !see_ge(&p.b, m, prob_beta - stat) { continue; }
                    let c = p.child(m);
                    self.prefetch(c.b.get_hash());
                    self.note_move(ply, &p.b, &c.b, m);
                    self.prev[ply + 1] = c.b.piece_on(m.get_dest()).map(|pc| (pc.to_index(), m.get_dest().to_index()));
                    self.hist.push(c.b.get_hash());
                    let qr = self.quiesce(&c, -prob_beta, -prob_beta + 1, ply + 1);
                    let mut v = match qr {
                        Ok(x) => -x,
                        Err(e) => { self.hist.pop(); return Err(e); }
                    };
                    if v >= prob_beta {
                        let sr = self.negamax(&c, depth - 4, -prob_beta, -prob_beta + 1, ply + 1, true, None, !cut);
                        v = match sr {
                            Ok(x) => -x,
                            Err(e) => { self.hist.pop(); return Err(e); }
                        };
                    }
                    self.hist.pop();
                    if v >= prob_beta {
                        self.store(key, depth - 3, v, Bound::Lower, Some(m), ply);
                        return Ok(v);
                    }
                }
            }
        }

        self.gen(p, false, tt_mv, ply, list);
        if list.is_empty() { return Ok(if in_check { -MATE + ply as i32 } else { 0 }); }

        // Small ProbCut in check (SF16 step 12, RKENG2/F38): a deep TT lower
        // bound from a capture, far above beta, cuts the node outright.
        if params::probcut_on() > 0 && in_check && !pv && excl.is_none() {
            if let Some(e) = ent {
                let pc_beta = beta + params::probcut_check_margin();
                let tt_cap = e.mv.map_or(false, |mv| is_capture(&p.b, mv));
                let ts = from_tt(e.score, ply);
                if tt_cap && e.bound == Bound::Lower && e.depth as i32 >= depth - 4
                    && ts >= pc_beta && ts.abs() < MATE_BOUND && beta.abs() < MATE_BOUND {
                    return Ok(pc_beta);
                }
            }
        }
        if !root && in_check && self.drawn(p) { return Ok(0); }

        let stm = p.b.side_to_move();
        let (mut best, mut best_mv) = (-INF, None);
        let mut searched = 0usize;
        quiets.clear();
        self.move_cnt[ply] = 0;
        // SF Step 14 helpers: futility move-count threshold + non-pawn material gate.
        let futility_mc = if improving { 3 + depth * depth } else { (3 + depth * depth) / 2 };
        let has_non_pawn = *p.b.color_combined(stm)
            & !(*p.b.pieces(Piece::Pawn) | *p.b.pieces(Piece::King)) != EMPTY;

        for i in 0..list.len() {
            let m = pick(list, i);
            if Some(m) == excl { continue; }
            if root {
                self.check_time()?;
                // Past the soft target with a verified best move: stop mid-iteration.
                if i > 0 && self.iter_good {
                    let sd = self.soft_deadline.or_else(|| {
                        let (sf, st) = self.eff_timing(None);
                        sf.zip(st).map(|(a, b)| b + a)
                    });
                    if let Some(sd) = sd {
                        if Instant::now() >= sd { return Err(Timeout); }
                    }
                }
            }
            let quiet = !is_capture(&p.b, m) && m.get_promotion().is_none();
            let capture_stage = !quiet;
            let c = p.child(m);
            self.prefetch(c.b.get_hash());
            let gives_check = *c.b.checkers() != EMPTY;

            // SF reduction before pruning (Step 13/14): table value by depth/moveCount.
            let mut r: i32 = if searched > 0 {
                self.lmr[(depth.min(63) as usize) * 64 + searched.min(63)]
            } else { 0 };
            let mut lmr_depth = depth - 1 - r;

            // Step 14: pruning at shallow depth (SF16, ~120 Elo there).
            if !root && has_non_pawn && best > -MATE_BOUND {
                let move_count_pruning = (i as i32 + 1) >= futility_mc;
                if capture_stage || gives_check {
                    // Futility pruning for captures.
                    if !gives_check && lmr_depth < 7 && !in_check {
                        let victim = p.b.piece_on(m.get_dest()).map_or(VALUES[0], |x| VALUES[x.to_index()]);
                        let cap_hist = match (
                            p.b.piece_on(m.get_source()).map(|x| x.to_index()),
                            p.b.piece_on(m.get_dest()).map(|x| x.to_index()),
                        ) {
                            (Some(apc), Some(vpc)) => {
                                self.caphist[Self::caphist_idx(stm, apc, m, vpc)]
                            }
                            _ => 0,
                        };
                        if stat + 197 + 248 * lmr_depth + victim + cap_hist / 7 < alpha { continue; }
                    }
                    // SEE pruning with discovered-attack exception.
                    if !see_ge(&p.b, m, -205 * depth) {
                        if depth < 2 - capture_stage as i32 { continue; }
                        if !self.discovered_attack(p, &c) { continue; }
                    }
                } else {
                    // Quiet-stage skip once moveCount exceeds the futility threshold
                    // (TT move and refutations are still searched, as in SF's picker).
                    let is_refutation = Some(m) == tt_mv
                        || (ply < MAX_PLY && (Some(m) == self.killers[ply][0]
                            || Some(m) == self.killers[ply][1]
                            || self.prev[ply].map_or(false, |(pc, to)| {
                                self.counter[pc][to] == Some(m)
                            })));
                    if move_count_pruning && !is_refutation { continue; }
                    let cont_hist = self.cont_hist_val(stm, &p.b, m, ply);
                    if lmr_depth < 6 && cont_hist < -3832 * depth { continue; }
                    let hist_total = cont_hist + 2 * self.history[Self::hidx(stm, m)];
                    lmr_depth += hist_total / 7011;
                    lmr_depth = lmr_depth.max(-2);
                    if !in_check && lmr_depth < 12 && stat + 112 + 138 * lmr_depth <= alpha { continue; }
                    lmr_depth = lmr_depth.max(0);
                    if !see_ge(&p.b, m, -27 * lmr_depth * lmr_depth - 16 * lmr_depth) { continue; }
                }
            }

            // Step 15: extensions (SF16). Singular first, then check / quiet-TT-killer.
            let mut ext = 0;
            let mut singular_quiet = false;
            let base_depth = depth;
            let singular_min = 4 - (self.completed_depth > 22) as i32
                + 2 * (pv && tt_pv) as i32;
            let mut singular_tried = false;
            if !root && excl.is_none() && depth >= singular_min && Some(m) == tt_mv {
                if let Some(e) = ent {
                    let ts = from_tt(e.score, ply);
                    if e.bound != Bound::Upper && e.depth as i32 >= depth - 3 && ts.abs() < MATE_BOUND {
                        singular_tried = true;
                        let sb = ts - (82 + 65 * (tt_pv && !pv) as i32) * depth / 64;
                        let sv = self.negamax(p, (depth - 1) / 2, sb - 1, sb, ply, false, Some(m), cut)?;
                        if sv < sb {
                            ext = 1;
                            singular_quiet = !tt_capture;
                            if !pv && sv < sb - 21 && self.dbl_ext[ply] <= 11 {
                                ext = 2;
                                if depth < 13 { depth += 1; }
                            }
                        } else if sb >= beta {
                            return Ok(sb);
                        } else if ts >= beta {
                            ext = -2 - (!pv) as i32;
                        } else if ts <= best || ts <= alpha {
                            ext = -1;
                        }
                    }
                }
            }
            if !singular_tried && gives_check && depth > 9 {
                ext = 1;
            } else if !singular_tried && pv && Some(m) == tt_mv
                && ply < MAX_PLY && Some(m) == self.killers[ply][0] {
                let cont0 = if let Some(pc) = p.b.piece_on(m.get_source()).map(|x| x.to_index()) {
                    self.prev[ply].map_or(0, |pp| self.conthist[0][Self::conthist_idx(stm, pc, m, pp)])
                } else { 0 };
                if cont0 >= 5168 { ext = 1; }
            }

            let mut new_depth = base_depth - 1 + ext;
            self.note_move(ply, &p.b, &c.b, m);
            self.prev[ply + 1] = c.b.piece_on(m.get_dest()).map(|pc| (pc.to_index(), m.get_dest().to_index()));
            self.hist.push(c.b.get_hash());
            self.move_cnt[ply + 1] = (searched + 1) as i32;
            self.dbl_ext[ply + 1] = self.dbl_ext[ply] + (ext == 2) as i32;

            // Step 16: reduction adjustments (SF16).
            if tt_pv && !likely_fail_low {
                r -= if cut && ent_depth >= base_depth + 3 { 3 } else { 2 };
            }
            if ply > 0 && self.move_cnt[ply] > 8 { r -= 1; }
            if cut { r += 2; }
            if tt_capture { r += 1; }
            if pv { r -= 1 + 12 / (3 + base_depth); }
            if singular_quiet { r -= 1; }
            if self.cutoff_cnt[ply + 1] > 3 { r += 1; } else if Some(m) == tt_mv { r -= 1; }
            let (mut cont0_v, mut cont1_v) = (0, 0);
            if let Some(pc) = p.b.piece_on(m.get_source()).map(|x| x.to_index()) {
                if let Some(pp) = self.prev[ply] {
                    cont0_v = self.conthist[0][Self::conthist_idx(stm, pc, m, pp)];
                }
                if ply >= 1 {
                    if let Some(gp) = self.prev[ply - 1] {
                        cont1_v = self.conthist[1][Self::conthist_idx(stm, pc, m, gp)];
                    }
                }
            }
            let stat_score_val = 2 * self.history[Self::hidx(stm, m)] + 2 * cont0_v + cont1_v - 4006;
            self.stat_score[ply] = stat_score_val;
            r -= stat_score_val / (11124 + if base_depth > 5 && base_depth < 22 { 4740 } else { 0 });

            // Steps 17/18 + PV re-search (SF16).
            let mut v: i32;
            let prev_mc = if ply > 0 { self.move_cnt[ply] } else { 0 };
            let do_lmr = base_depth >= 2 && searched >= 1
                && (!tt_pv || !capture_stage || (cut && prev_mc > 1));
            if do_lmr {
                let d = (new_depth - r).clamp(1, new_depth + 1);
                match self.negamax(&c, d, -alpha - 1, -alpha, ply + 1, true, None, true) {
                    Ok(x) => v = -x,
                    Err(e) => { self.hist.pop(); return Err(e); }
                }
                if v > alpha && d < new_depth {
                    let do_deeper = v > best + 64 + 11 * (new_depth - d);
                    let do_even = v > alpha + 711 && self.dbl_ext[ply] <= 6;
                    let do_shallower = v < best + new_depth;
                    if do_even { self.dbl_ext[ply + 1] += 1; }
                    new_depth += do_deeper as i32 - do_shallower as i32 + do_even as i32;
                    if new_depth > d {
                        match self.negamax(&c, new_depth, -alpha - 1, -alpha, ply + 1, true, None, !cut) {
                            Ok(x) => v = -x,
                            Err(e) => { self.hist.pop(); return Err(e); }
                        }
                    }
                    let bonus = if v <= alpha { -Self::stat_bonus(new_depth) }
                        else if v >= beta { Self::stat_bonus(new_depth) } else { 0 };
                    if bonus != 0 {
                        if quiet {
                            self.bump_quiet_hist(stm, &p.b, m, ply, bonus);
                        } else if is_capture(&p.b, m) {
                            if let (Some(apc), Some(vpc)) = (
                                p.b.piece_on(m.get_source()).map(|x| x.to_index()),
                                p.b.piece_on(m.get_dest()).map(|x| x.to_index()),
                            ) {
                                let j = Self::caphist_idx(stm, apc, m, vpc);
                                Self::bump(&mut self.caphist[j], bonus);
                            }
                        }
                    }
                }
            } else if !pv || searched >= 1 {
                if tt_mv.is_none() && cut { r += 2; }
                match self.negamax(&c, new_depth - (r > 3) as i32, -alpha - 1, -alpha, ply + 1, true, None, !cut) {
                    Ok(x) => v = -x,
                    Err(e) => { self.hist.pop(); return Err(e); }
                }
            } else {
                v = -INF; // PV first move: the PV search below handles it.
            }
            if pv && (searched == 0 || (v > alpha && (root || v < beta))) {
                match self.negamax(&c, new_depth, -beta, -alpha, ply + 1, true, None, false) {
                    Ok(x) => v = -x,
                    Err(e) => { self.hist.pop(); return Err(e); }
                }
            }
            let r: R = Ok(v);
            self.hist.pop();
            let s = -r?;
            searched += 1;

            if s > best {
                best = s;
                best_mv = Some(m);
                if root { self.iter_move = Some(m); self.iter_good = s > a0; }
                if s > alpha {
                    if s >= beta {
                        self.cutoff_cnt[ply] += 1 + tt_mv.is_none() as i32;
                    } else {
                        // SF Step 20: shrink depth for later moves after an improvement.
                        if base_depth > 1 && beta.abs() < MATE_BOUND && s > -MATE_BOUND {
                            depth -= if base_depth > 3 && base_depth < 12 { 2 } else { 1 };
                        }
                        alpha = s;
                    }
                }
            }
            if alpha >= beta {
                if quiet { self.reward(stm, &p.b, m, depth, ply, quiets.as_slice()); }
                else if is_capture(&p.b, m) { self.reward_capture(stm, &p.b, m, depth); }
                break;
            }
            if quiet { quiets.push(m); }
        }

        // Fail-low: penalize the best quiet try (SF update_all_stats).
        if best <= a0 {
            if let Some(bm) = best_mv {
                if !is_capture(&p.b, bm) && bm.get_promotion().is_none() {
                    self.bump_quiet_hist(stm, &p.b, bm, ply, -Self::stat_bonus(depth));
                }
            }
        }
        if searched == 0 { return Ok(alpha); } // only possible in a singular-verification node
        if excl.is_none() {
            let bound = if best >= beta { Bound::Lower } else if best > a0 { Bound::Exact } else { Bound::Upper };
            self.store(key, depth, best, bound, best_mv, ply);
        }
        Ok(best)
    }

    /// Returns (score from side-to-move's view, best move).
    /// `game_hist` = zobrist hashes of previous game positions (may be empty).
    /// `soft` is the target time per move, `hard` the absolute limit.
    pub fn search(&mut self, b: Board, hm: u32, game_hist: &[u64], max_depth: i32,
                  soft: Option<Duration>, hard: Option<Duration>) -> (i32, Option<ChessMove>) {
        self.age = self.age.wrapping_add(1);
        if self.helpers.is_empty() { return self.search_inner(b, hm, game_hist, max_depth, soft, hard, 0); }
        // Lazy SMP: helpers search the same root and fill the shared table; only
        // this thread chooses the move, and its end of search stops the helpers.
        self.hstop.store(false, Ordering::Relaxed);
        self.total.store(0, Ordering::Relaxed);
        let mut helpers = std::mem::take(&mut self.helpers);
        let age = self.age;
        let result = std::thread::scope(|sc| {
            let mut handles = Vec::new();
            for (i, h) in helpers.iter_mut().enumerate() {
                h.age = age;
                handles.push(
                    std::thread::Builder::new()
                        .stack_size(HELPER_STACK)
                        .spawn_scoped(sc, move || { h.search_inner(b, hm, game_hist, max_depth, None, hard, i + 1); })
                        .expect("failed to start helper thread"),
                );
            }
            let r = self.search_inner(b, hm, game_hist, max_depth, soft, hard, 0);
            self.hstop.store(true, Ordering::Relaxed);
            for h in handles { let _ = h.join(); }
            r
        });
        self.helpers = helpers;
        result
    }

    #[allow(clippy::too_many_arguments)]
    fn search_inner(&mut self, b: Board, hm: u32, game_hist: &[u64], max_depth: i32,
                    soft: Option<Duration>, hard: Option<Duration>, helper_id: usize) -> (i32, Option<ChessMove>) {
        let p = Pos { b, hm };
        let legal: Vec<ChessMove> = MoveGen::new_legal(&b).collect();
        // Tablebase hit at the root: play the move with the best result, fewest moves to zero.
        if helper_id == 0 {
            if let Some((m, o)) = tb::root_move(&b, hm) {
                if legal.contains(&m) {
                    let score = match o { tb::Outcome::Win => TB_WIN, tb::Outcome::Loss => -TB_WIN, tb::Outcome::Draw => 0 };
                    self.nodes = 0;
                    self.total.store(0, Ordering::Relaxed);
                    if !self.quiet { println!("info depth 1 score cp {score} nodes 0 pv {m} string tablebase"); }
                    return (score, Some(m));
                }
            }
        }
        if legal.is_empty() { return (if *b.checkers() != EMPTY { -MATE } else { 0 }, None); }

        self.hist = game_hist.to_vec();
        if self.hist.last() != Some(&b.get_hash()) { self.hist.push(b.get_hash()); }
        self.root_idx = self.hist.len() as i64 - 1;
        self.nodes = 0;
        self.completed_depth = 0;
        if helper_id == 0 && self.helpers.is_empty() { self.total.store(0, Ordering::Relaxed); }
        self.killers = [[None; 2]; MAX_PLY];
        self.stat_score = [0; MAX_PLY + 2];
        self.move_cnt = [0; MAX_PLY + 2];
        self.cutoff_cnt = [0; MAX_PLY + 2];
        self.dbl_ext = [0; MAX_PLY + 2];
        self.nmp_min_ply = 0;
        self.prev = [None; MAX_PLY + 2];
        self.history.iter_mut().for_each(|x| *x /= 2);
        self.start = Some(Instant::now());
        self.deadline = hard.map(|t| Instant::now() + t);

        if self.use_nnue { self.acc[0] = nnue::loaded().unwrap().refresh(&b); }
        let mut best_move = Some(legal[0]);
        let mut best_score = self.eval(&b, hm, 0);
        if legal.len() == 1 && hard.is_some() { return (best_score, best_move); }
        let mut prev = best_score;
        let (mut stable, mut last_move, mut fell) = (0, None, false);

        for d in 1..=max_depth {
            self.seldepth = 0;
            if self.check_time().is_err() { break; }
            // Helpers skip different depths so the threads do not all repeat one iteration.
            if helper_id > 0 && d > 1 && (d as usize + helper_id) % 3 == 0 { continue; }
            let mut f = 1.0;
            if d > 1 {
                if let (Some(sf), Some(st)) = self.eff_timing(soft) {
                    f = match stable { 0 => 1.25, 1 => 1.0, 2 => 0.85, _ => 0.7 };
                    if fell { f *= 1.3; }
                    if st.elapsed().as_secs_f64() > sf.as_secs_f64() * f * 0.6 { break; }
                }
            }
            self.soft_deadline = match self.eff_timing(soft) {
                (Some(sf), Some(st)) => Some(st + sf.mul_f64(f)),
                _ => None,
            };
            let mut delta = params::aspiration_delta();
            let (mut alpha, mut beta) = if d >= 5 { (prev - delta, prev + delta) } else { (-INF, INF) };
            let res = loop {
                self.iter_move = None;
                self.iter_good = false;
                let r = self.negamax(&p, d, alpha, beta, 0, true, None, false);
                match r {
                    Ok(s) if s <= alpha && alpha > -INF => {
                        beta = (alpha + beta) / 2;
                        alpha = if delta > params::aspiration_max() { -INF } else { (s - delta).max(-INF) };
                        delta += delta / params::aspiration_grow() + params::aspiration_grow_add();
                    }
                    Ok(s) if s >= beta && beta < INF => {
                        beta = if delta > params::aspiration_max() { INF } else { (s + delta).min(INF) };
                        delta += delta / params::aspiration_grow() + params::aspiration_grow_add();
                    }
                    other => break other,
                }
            };
            match res {
                Ok(s) => {
                    if let Some(m) = self.iter_move {
                        stable = if Some(m) == last_move { stable + 1 } else { 0 };
                        last_move = Some(m);
                        fell = d > 1 && s < prev - params::falling_margin();
                        best_score = s; prev = s; best_move = Some(m); self.completed_depth = d;
                        let ms = self.start.map_or(1, |t| t.elapsed().as_millis()).max(1);
                        if helper_id == 0 && !self.quiet {
                            let n = self.total_nodes();
                            println!("info depth {} seldepth {} score {} nodes {} nps {} time {} pv {}",
                                     d, self.seldepth.max(d), uci_score(s), n, n as u128 * 1000 / ms, ms, m);
                        }
                    }
                }
                Err(Timeout) => {
                    // Interrupted iteration: keep its best move if it already beat the window.
                    if self.iter_good {
                        if let Some(m) = self.iter_move { best_move = Some(m); }
                    }
                    break;
                }
            }
        }
        self.deadline = None;
        self.soft_deadline = None;
        (best_score, best_move)
    }
}

fn uci_score(s: i32) -> String {
    if s.abs() > MATE_BOUND {
        let n = (MATE - s.abs() + 1) / 2;
        format!("mate {}", if s > 0 { n } else { -n })
    } else {
        format!("cp {}", s)
    }
}
#[cfg(test)]
mod tests {
    use super::*;
    use std::str::FromStr;

    #[test]
    fn tt_entry_round_trip() {
        let mvs = [None, Some(ChessMove::new(Square::E2, Square::E4, None)),
                   Some(ChessMove::new(Square::A7, Square::A8, Some(Piece::Knight))),
                   Some(ChessMove::new(Square::H7, Square::G8, Some(Piece::Queen)))];
        for mv in mvs {
            for score in [-MATE, -12345, -1, 0, 7, 31999, MATE] {
                for (bound, depth, age) in [(Bound::Exact, 0i8, 0u8), (Bound::Lower, 63, 255), (Bound::Upper, 127, 9)] {
                    let t = Tt { key: 0xDEAD_BEEF_1234_5678, score, mv, depth, bound, age };
                    let u = unpack(t.key, pack(&t));
                    assert_eq!((u.score, u.mv, u.depth, u.bound, u.age), (score, mv, depth, bound, age));
                }
            }
        }
    }

    #[test]
    fn shared_table_rejects_torn_entries() {
        let tt = TtTable::new(1);
        let t = Tt { key: 42, score: 10, mv: None, depth: 5, bound: Bound::Exact, age: 1 };
        let slot = tt.idx(42);
        tt.put(slot, &t);
        assert_eq!(tt.get(slot).key, 42);
        tt.slots[slot].data.store(pack(&Tt { score: 99, ..t }), Ordering::Relaxed); // half-written
        assert_ne!(tt.get(slot).key, 42, "a torn entry must not verify");
    }

    #[test]
    fn helpers_return_a_legal_move() {
        let mut s = Searcher::new(Arc::new(AtomicBool::new(false)));
        s.resize_tt(4);
        s.set_threads(4);
        for fen in ["rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w KQkq - 0 1",
                    "r3k2r/p1ppqpb1/bn2pnp1/3PN3/1p2P3/2N2Q1p/PPPBBPPP/R3K2R w KQkq - 0 1"] {
            let b = Board::from_str(fen).unwrap();
            let (_, mv) = s.search(b, 0, &[], 6, None, None);
            assert!(MoveGen::new_legal(&b).any(|m| Some(m) == mv));
            assert!(s.total_nodes() >= s.nodes, "helper nodes are counted");
        }
    }
}