//! tiny-model: std-only gated DeltaNet trainer + generator.
//!
//!   model prepare --data data/english,data/rust --out runs/v1 [--vocab 1024]
//!   model train   --data runs/v1 --out runs/v1/model [--epochs 16]
//!   model gen     --ckpt runs/v1/model_best.bin --prompt "hello, how are you?"
//!   model eval    --ckpt runs/v1/model_best.bin --data runs/v1
//!   model info    --ckpt runs/v1/model_best.bin

mod code_eval;
mod json;
mod model;
mod prepare;
mod tokenizer;
mod vocab;

use model::{penalizable, Adam, Config, GenState, Params, Rng};
use prepare::PackedExample;
use std::collections::{BTreeMap, BTreeSet, HashMap};
use std::io::Write;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::sync::Arc;
use std::time::{Duration, Instant};

/// Tee every trainer stdout line to a log file as well, so a run leaves
/// its own epoch/throughput history even when stdout is not redirected.
struct RunLog {
    file: Option<std::fs::File>,
}

impl RunLog {
    /// Open the run log; `append` keeps earlier epochs when a run resumes.
    fn open(path: &Path, append: bool) -> RunLog {
        let mut opts = std::fs::OpenOptions::new();
        opts.create(true).write(true);
        if append {
            opts.append(true);
        } else {
            opts.truncate(true);
        }
        match opts.open(path) {
            Ok(f) => RunLog { file: Some(f) },
            Err(e) => {
                eprintln!("cannot write run log {}: {e}", path.display());
                RunLog { file: None }
            }
        }
    }
    fn line(&mut self, text: &str) {
        println!("{text}");
        if let Some(f) = self.file.as_mut() {
            if let Err(e) = writeln!(f, "{text}") {
                eprintln!("run log write failed: {e}");
                self.file = None;
            }
        }
    }
}

const USAGE: &str = "\
tiny-model (std-only gated DeltaNet)

usage:
  model prepare --data DIR[,DIR] --out DIR [--vocab N|auto] [--epochs N]
                [--thinking-target] [--held-ids FILE | --freeze-held]
  model freeze-held --data DIR[,DIR] --out FILE
  model code-eval --suite FILE (--ckpt FILE | --ckpt-dir DIR) [--out FILE]
                  [--detail FILE]
  model train --data DIR --out PREFIX [--epochs N] [--d N] [--layers N]
              [--lr F] [--bsz N] [--seed N] [--workers N]
              [--held-fracs F[,F...]] [--max-steps N] [--loops N] [--conv-k N]
              [--ngram-rows N] [--init CKPT] [--best-held F] [--log FILE]
              [--resume STATE] [--state-file FILE] [--stop-epoch N]
              [--fresh] [--state-every N] [--state-sec F] [--auto-resume]
              [--retry-limit N] [--retry-delay-sec F]
  model watch --data DIR --out PREFIX [train flags] [--watch-sec F]
              [--watch-retry-limit N]
  model gen --ckpt FILE --prompt TEXT [--tokens N] [--temp F] [--seed N]
            [--raw] [--think] [--think-tokens N] [--greedy] [--top-k N]
            [--rep-penalty F]
  model probe --ckpt FILE [--file prompts.txt] [--tokens N] [--temp F]
              [--seed N] [--out FILE]
  model scan-loops --data DIR[,DIR] [--top N] [--show-code]
  model eval --ckpt FILE --data DIR [--split train|heldout] [--breakdown]
  model info --ckpt FILE
";

struct Cli {
    flags: HashMap<String, String>,
}

impl Cli {
    fn get(&self, key: &str) -> Option<&str> {
        self.flags.get(key).map(|s| s.as_str())
    }
    fn req(&self, key: &str) -> Result<String, String> {
        self.get(key)
            .map(|s| s.to_string())
            .ok_or_else(|| format!("missing --{key}"))
    }
    fn num<T: std::str::FromStr>(&self, key: &str, default: T) -> Result<T, String> {
        match self.get(key) {
            None => Ok(default),
            Some(s) => s
                .parse::<T>()
                .map_err(|_| format!("--{key} {s:?} is not a number")),
        }
    }
}

fn parse_args(args: &[String]) -> Result<Cli, String> {
    let mut flags = HashMap::new();
    let mut i = 0;
    while i < args.len() {
        let a = &args[i];
        if let Some(key) = a.strip_prefix("--") {
            if matches!(
                key,
                "raw"
                    | "think"
                    | "greedy"
                    | "thinking-target"
                    | "breakdown"
                    | "show-code"
                    | "freeze-held"
                    | "fresh"
                    | "auto-resume"
            ) {
                flags.insert(key.to_string(), "true".to_string());
                i += 1;
                continue;
            }
            let v = args
                .get(i + 1)
                .ok_or_else(|| format!("--{key} needs a value"))?;
            i += 1;
            flags.insert(key.to_string(), v.clone());
        } else {
            return Err(format!("unexpected argument {a:?}"));
        }
        i += 1;
    }
    Ok(Cli { flags })
}

fn cmd_prepare(cli: &Cli) -> i32 {
    let data_s = match cli.req("data") {
        Ok(s) => s,
        Err(e) => {
            eprintln!("{e}");
            return 2;
        }
    };
    let out_s = match cli.req("out") {
        Ok(s) => s,
        Err(e) => {
            eprintln!("{e}");
            return 2;
        }
    };
    // --vocab auto (the default) sizes the vocabulary from the corpus
    // via vocab.rs; a number pins it. --epochs feeds the exposure floor
    // of that plan (an entry must be seen often enough to train).
    let vocab: Option<usize> = match cli.get("vocab") {
        None | Some("auto") => None,
        Some(s) => match s.parse::<usize>() {
            Ok(v) if v > 0 => Some(v),
            _ => {
                eprintln!("--vocab {s:?} is neither a positive number nor auto");
                return 2;
            }
        },
    };
    let epochs: usize = match cli.num("epochs", 48usize) {
        Ok(v) if v > 0 => v,
        Ok(_) => {
            eprintln!("--epochs must be at least 1");
            return 2;
        }
        Err(e) => {
            eprintln!("{e}");
            return 2;
        }
    };
    let dirs: Vec<PathBuf> = data_s
        .split(',')
        .map(|s| PathBuf::from(s.trim()))
        .filter(|p| !p.as_os_str().is_empty())
        .collect();
    let thinking_target = cli.get("thinking-target").is_some();
    let held_ids = cli.get("held-ids").map(Path::new);
    match prepare::prepare(
        &dirs,
        Path::new(&out_s),
        vocab,
        epochs,
        thinking_target,
        held_ids,
        cli.get("freeze-held").is_some(),
    ) {
        Ok(prep) => {
            for (k, v) in &prep.meta {
                println!("{k}={v}");
            }
            println!(
                "prepared {} -> {}",
                prep.train.len() + prep.held.len(),
                out_s
            );
            0
        }
        Err(e) => {
            eprintln!("{e}");
            1
        }
    }
}

fn cmd_freeze_held(cli: &Cli) -> i32 {
    let data_s = match cli.req("data") {
        Ok(s) => s,
        Err(e) => {
            eprintln!("{e}");
            return 2;
        }
    };
    let out = match cli.req("out") {
        Ok(s) => s,
        Err(e) => {
            eprintln!("{e}");
            return 2;
        }
    };
    let dirs: Vec<PathBuf> = data_s
        .split(',')
        .map(|s| PathBuf::from(s.trim()))
        .filter(|p| !p.as_os_str().is_empty())
        .collect();
    match prepare::freeze_held_ids(&dirs, Path::new(&out)) {
        Ok(n) => {
            println!("frozen_held_rows={n} out={out}");
            0
        }
        Err(e) => {
            eprintln!("{e}");
            1
        }
    }
}

fn target_count(mask: &[u32]) -> usize {
    mask.iter().skip(1).filter(|m| **m == 1).count()
}

/// Returns (example-weighted macro loss, token-weighted loss). Train
/// loss is token-weighted, so heldout_tok compares like-for-like;
/// heldout_macro keeps the per-example view and drives best-checkpoint
/// selection.
fn heldout_losses(
    params: &Params,
    cfg: &Config,
    held: &[PackedExample],
    workers: usize,
) -> (f32, f32) {
    if held.is_empty() {
        return (f32::NAN, f32::NAN);
    }
    let workers = workers.clamp(1, held.len());
    let chunk = held.len().div_ceil(workers);
    // Each chunk returns its partials; partials are added in chunk
    // order, so the result is deterministic for a fixed worker count
    // and the eval uses the machine instead of one thread.
    let partials: Vec<(f32, usize, f32, usize)> = std::thread::scope(|scope| {
        let mut handles = Vec::new();
        for grp in held.chunks(chunk) {
            handles.push(scope.spawn(move || {
                let mut ex_sum = 0.0f32;
                let mut ex_n = 0usize;
                let mut tok_sum = 0.0f32;
                let mut tok_n = 0usize;
                for ex in grp {
                    let (loss, cnt) = model::seq_loss(params, cfg, &ex.ids, &ex.mask);
                    if cnt > 0 {
                        ex_sum += loss / cnt as f32;
                        ex_n += 1;
                        tok_sum += loss;
                        tok_n += cnt;
                    }
                }
                (ex_sum, ex_n, tok_sum, tok_n)
            }));
        }
        handles
            .into_iter()
            .map(|h| h.join().expect("heldout worker panicked"))
            .collect()
    });
    let mut ex_sum = 0.0f32;
    let mut ex_n = 0usize;
    let mut tok_sum = 0.0f32;
    let mut tok_n = 0usize;
    for (es, en, ts, tn) in partials {
        ex_sum += es;
        ex_n += en;
        tok_sum += ts;
        tok_n += tn;
    }
    let macro_loss = if ex_n == 0 {
        f32::NAN
    } else {
        ex_sum / ex_n as f32
    };
    let tok_loss = if tok_n == 0 {
        f32::NAN
    } else {
        tok_sum / tok_n as f32
    };
    (macro_loss, tok_loss)
}

/// Parse a comma-separated list of intra-epoch heldout fractions. Each
/// fraction must be in (0, 1]; they are sorted so points are emitted in
/// training order.
fn parse_fracs(s: &str) -> Result<Vec<f32>, String> {
    let mut out = Vec::new();
    for part in s.split(',') {
        let v: f32 = part
            .trim()
            .parse()
            .map_err(|_| format!("--held-fracs {part:?} is not a number"))?;
        if !v.is_finite() || v <= 0.0 || v > 1.0 {
            return Err(format!("--held-fracs {v} must be in (0, 1]"));
        }
        out.push(v);
    }
    if out.is_empty() {
        return Err("--held-fracs needs at least one fraction".to_string());
    }
    out.sort_by(|a, b| a.total_cmp(b));
    Ok(out)
}

/// Immutable inputs to the intra-epoch heldout probe. Grouped in a
/// struct to keep the emit function within clippy's argument limit.
struct HeldCtx<'a> {
    params: &'a Params,
    cfg: &'a Config,
    held: &'a [PackedExample],
    fracs: &'a [f32],
    frac_steps: &'a [usize],
    workers: usize,
}

/// Emit any heldout-probe points whose step boundary has been crossed.
/// Each point is a full macro evaluation on the held set, so a one-epoch
/// arm yields a five-point trajectory instead of a single end number.
fn emit_held_points(
    ctx: &HeldCtx<'_>,
    epoch: usize,
    step_no: usize,
    epoch_start_step: usize,
    next_frac: &mut usize,
    probe_wall: &mut f64,
    log: &mut RunLog,
) {
    while *next_frac < ctx.fracs.len()
        && step_no.saturating_sub(epoch_start_step) >= ctx.frac_steps[*next_frac]
    {
        let probe_start = Instant::now();
        let (loss, tok_loss) = heldout_losses(ctx.params, ctx.cfg, ctx.held, ctx.workers);
        *probe_wall += probe_start.elapsed().as_secs_f64();
        log.line(&format!(
            "held_point epoch {} frac {:.2} step {} heldout_macro {:.6} heldout_tok {:.6}",
            epoch + 1,
            ctx.fracs[*next_frac],
            step_no,
            loss,
            tok_loss
        ));
        *next_frac += 1;
    }
}

/// On `--resume` the state file is the authority for the protocol. An
/// explicit flag that disagrees with the saved state is an error, so a
/// resume cannot silently re-frame batching, epochs, schedule or shape.
fn check_resume_flags(cli: &Cli, st: &model::TrainState) -> Result<(), String> {
    let checks: [(&str, usize); 8] = [
        ("bsz", st.bsz),
        ("epochs", st.epochs),
        ("max-steps", st.max_steps),
        ("d", st.cfg.d),
        ("layers", st.cfg.layers),
        ("loops", st.cfg.loops),
        ("conv-k", st.cfg.conv_k),
        ("ngram-rows", st.cfg.ngram_rows),
    ];
    for (key, saved) in checks {
        if cli.get(key).is_some() {
            let given: usize = cli.num(key, saved)?;
            if given != saved {
                return Err(format!(
                    "--{key} {given} disagrees with the resume state ({saved}); the state file is the authority"
                ));
            }
        }
    }
    if cli.get("lr").is_some() {
        let given: f32 = cli.num("lr", st.lr_peak)?;
        if given != st.lr_peak {
            return Err(format!(
                "--lr {given} disagrees with the resume state ({}); the state file is the authority",
                st.lr_peak
            ));
        }
    }
    if cli.get("seed").is_some() {
        let given: u64 = cli.num("seed", st.seed)?;
        if given != st.seed {
            return Err(format!(
                "--seed {given} disagrees with the resume state ({}); the state file is the authority",
                st.seed
            ));
        }
    }
    if cli.get("best-held").is_some() {
        let given: f32 = cli.num("best-held", st.best_held)?;
        if given != st.best_held {
            return Err(format!(
                "--best-held {given} disagrees with the resume state ({}); the state file is the authority",
                st.best_held
            ));
        }
    }
    // Worker count changes the float accumulation order, so a resume
    // with a different explicit worker count would no longer match the
    // uninterrupted run. 0 is the auto flag: let the state win.
    if st.workers > 0 && cli.get("workers").is_some() {
        let given: usize = cli.num("workers", st.workers)?;
        if given != 0 && given != st.workers {
            return Err(format!(
                "--workers {given} disagrees with the resume state ({}); the state file is the authority",
                st.workers
            ));
        }
    }
    Ok(())
}

/// `--init` loads the shape from the checkpoint. A shape flag that
/// disagrees with it must refuse instead of being ignored.
fn check_init_flags(cli: &Cli, cfg: &Config) -> Result<(), String> {
    let checks: [(&str, usize); 5] = [
        ("d", cfg.d),
        ("layers", cfg.layers),
        ("loops", cfg.loops),
        ("conv-k", cfg.conv_k),
        ("ngram-rows", cfg.ngram_rows),
    ];
    for (key, saved) in checks {
        if cli.get(key).is_some() {
            let given: usize = cli.num(key, saved)?;
            if given != saved {
                return Err(format!(
                    "--{key} {given} disagrees with the --init checkpoint ({saved}); the checkpoint sets the shape"
                ));
            }
        }
    }
    Ok(())
}

// ------------------------------------------------------- auto-resume support

/// Exclusive lock held for the lifetime of a trainer or supervisor
/// process; the OS releases it when the process dies, so a stale lock
/// file never blocks a restart.
struct RunLock {
    _file: std::fs::File,
}

fn sibling_path(out_prefix: &Path, suffix: &str) -> PathBuf {
    let mut os = out_prefix.as_os_str().to_os_string();
    os.push(suffix);
    PathBuf::from(os)
}

fn acquire_run_lock(path: &Path) -> Result<RunLock, String> {
    if let Some(parent) = path.parent() {
        if !parent.as_os_str().is_empty() {
            std::fs::create_dir_all(parent)
                .map_err(|e| format!("cannot create {}: {e}", parent.display()))?;
        }
    }
    let mut file = std::fs::OpenOptions::new()
        .create(true)
        .write(true)
        .truncate(false)
        .open(path)
        .map_err(|e| format!("cannot open lock {}: {e}", path.display()))?;
    match file.try_lock() {
        Ok(()) => {
            let _ = file.set_len(0);
            let _ = file.write_all(format!("{}\n", std::process::id()).as_bytes());
            let _ = file.flush();
            Ok(RunLock { _file: file })
        }
        Err(e) => Err(format!(
            "another process is already training into this output (lock {}: {e})",
            path.display()
        )),
    }
}

fn default_state_path(out_prefix: &Path) -> PathBuf {
    sibling_path(out_prefix, "_state.bin")
}

/// State path authority: explicit --state-file, else the --resume path
/// (so a resumed run keeps updating the state it read), else the
/// default `<out>_state.bin` next to the checkpoints.
fn resolve_state_path(cli: &Cli, out_prefix: &Path) -> PathBuf {
    if let Some(p) = cli.get("state-file") {
        return PathBuf::from(p);
    }
    if let Some(r) = cli.get("resume") {
        return PathBuf::from(r);
    }
    default_state_path(out_prefix)
}

/// A fresh run must not silently auto-resume an old state; move the old
/// state aside to `<state>.bak` (kept for recovery) instead of deleting.
fn move_state_aside(path: &Path) -> Result<Option<PathBuf>, String> {
    if !path.is_file() {
        return Ok(None);
    }
    let mut bak_os = path.as_os_str().to_os_string();
    bak_os.push(".bak");
    let bak = PathBuf::from(bak_os);
    std::fs::rename(path, &bak).map_err(|e| {
        format!(
            "cannot move existing state {} aside to {}: {e}",
            path.display(),
            bak.display()
        )
    })?;
    Ok(Some(bak))
}

fn fnv_word(mut h: u64, w: u64) -> u64 {
    h ^= w;
    h.wrapping_mul(0x0000_0100_0000_01b3)
}

/// Fingerprint of the packed dataset (vocab size, every example's ids,
/// mask and exid) so a resume cannot silently continue on different
/// data that happens to share a vocabulary size.
fn packed_data_tag(
    tok: &tokenizer::Tokenizer,
    train: &[PackedExample],
    held: &[PackedExample],
) -> u64 {
    let mut h: u64 = 0xcbf2_9ce4_8422_2325;
    h = fnv_word(h, tok.len() as u64);
    for atom in &tok.vocab {
        h = fnv_word(h, atom.len() as u64);
        for &b in atom.as_bytes() {
            h = fnv_word(h, b as u64);
        }
    }
    for ex in train.iter().chain(held.iter()) {
        h = fnv_word(h, ex.ids.len() as u64);
        for &id in &ex.ids {
            h = fnv_word(h, id as u64);
        }
        for &m in &ex.mask {
            h = fnv_word(h, m as u64);
        }
        for &b in ex.exid.as_bytes() {
            h = fnv_word(h, b as u64);
        }
    }
    if h == 0 {
        1
    } else {
        h
    }
}

/// Deterministic epoch plan: shuffle row order, sort modest blocks by
/// length for homogeneous batches, then shuffle batch starts. The RNG
/// advances only here, so a snapshot taken before the call rebuilds the
/// identical plan for a mid-epoch resume.
fn epoch_plan(train: &[PackedExample], bsz: usize, rng: &mut Rng) -> (Vec<usize>, Vec<usize>) {
    let mut order: Vec<usize> = (0..train.len()).collect();
    rng.shuffle(&mut order);
    let bucket = bsz.saturating_mul(64);
    for block in order.chunks_mut(bucket) {
        block.sort_by_key(|&idx| train[idx].ids.len());
    }
    let mut starts: Vec<usize> = (0..order.len()).step_by(bsz).collect();
    rng.shuffle(&mut starts);
    (order, starts)
}

/// Protocol scalars that never change during a run; grouped so the
/// state snapshot helper stays under the argument-count lint.
struct RunMeta {
    total_steps: usize,
    warmup: usize,
    best_held: f32,
    lr_peak: f32,
    seed: u64,
    bsz: usize,
    epochs: usize,
    max_steps: usize,
    data_tag: u64,
    workers: usize,
}

struct EpochProgress {
    step_no: usize,
    next_epoch: usize,
    epoch_step_idx: usize,
    epoch_start_step: usize,
    epoch_loss_sum: f32,
    epoch_tokens: usize,
    epoch_seq_tokens: usize,
    last_lr: f32,
    epoch_rng: Rng,
}

fn snapshot_state(
    cfg: Config,
    params: &Params,
    adam: &Adam,
    rng: &Rng,
    meta: &RunMeta,
    prog: &EpochProgress,
) -> model::TrainState {
    model::TrainState {
        cfg,
        params: params.clone(),
        adam: Adam {
            m: adam.m.clone(),
            v: adam.v.clone(),
            t: adam.t,
        },
        rng: rng.clone(),
        step_no: prog.step_no,
        next_epoch: prog.next_epoch,
        total_steps: meta.total_steps,
        warmup: meta.warmup,
        best_held: meta.best_held,
        lr_peak: meta.lr_peak,
        seed: meta.seed,
        bsz: meta.bsz,
        epochs: meta.epochs,
        max_steps: meta.max_steps,
        data_tag: meta.data_tag,
        workers: meta.workers,
        epoch_step_idx: prog.epoch_step_idx,
        epoch_start_step: prog.epoch_start_step,
        epoch_loss_sum: prog.epoch_loss_sum,
        epoch_tokens: prog.epoch_tokens,
        epoch_seq_tokens: prog.epoch_seq_tokens,
        last_lr: prog.last_lr,
        epoch_rng: prog.epoch_rng.clone(),
    }
}

struct MidEpoch {
    step_idx: usize,
    start_step: usize,
    loss_sum: f32,
    tokens: usize,
    seq_tokens: usize,
    last_lr: f32,
    rng: Rng,
}

/// Remove supervisor-only flags and the resume/state flags the
/// supervisor owns, so the child gets the user's training flags only.
fn filter_supervise_args(args: &[String]) -> Vec<String> {
    let mut out = Vec::new();
    let mut i = 0usize;
    while i < args.len() {
        match args[i].as_str() {
            "--auto-resume" | "--fresh" => {
                i += 1;
            }
            "--retry-limit" | "--retry-delay-sec" | "--resume" | "--state-file" => {
                i += 2;
            }
            _ => {
                out.push(args[i].clone());
                i += 1;
            }
        }
    }
    out
}

/// Remove watcher-only flags so the child supervisor gets the training
/// flags plus the `--auto-resume` the watcher adds itself.
fn filter_watch_args(args: &[String]) -> Vec<String> {
    let mut out = Vec::new();
    let mut i = 0usize;
    while i < args.len() {
        match args[i].as_str() {
            "--watch-sec" | "--watch-retry-limit" => {
                i += 2;
            }
            "--auto-resume" => {
                i += 1;
            }
            _ => {
                out.push(args[i].clone());
                i += 1;
            }
        }
    }
    out
}

fn unix_ms() -> u128 {
    std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .map(|d| d.as_millis())
        .unwrap_or(0)
}

/// Append one lifecycle line and force it to disk, so a sudden external
/// termination still leaves the last known state of the process tree.
fn supervise_append(log: &Path, msg: &str) -> String {
    let line = format!("[{}] {msg}", unix_ms());
    if let Ok(mut f) = std::fs::OpenOptions::new()
        .create(true)
        .append(true)
        .open(log)
    {
        let _ = writeln!(f, "{line}");
        let _ = f.flush();
        let _ = f.sync_data();
    }
    line
}

fn supervise_note(log: &Path, msg: &str) {
    let line = supervise_append(log, msg);
    eprintln!("{line}");
}

/// Launcher context: user, console/session and terminal variables show
/// which shell or agent session owned the process tree.
fn launch_context() -> String {
    let exe = std::env::current_exe()
        .map(|p| p.display().to_string())
        .unwrap_or_else(|_| "?".to_string());
    let cwd = std::env::current_dir()
        .map(|p| p.display().to_string())
        .unwrap_or_else(|_| "?".to_string());
    let args: Vec<String> = std::env::args().collect();
    let env_var = |k: &str| std::env::var(k).unwrap_or_else(|_| "unset".to_string());
    format!(
        "pid={} exe={:?} cwd={:?} args={:?} user={:?} session={:?} wt_session={:?} term={:?}",
        std::process::id(),
        exe,
        cwd,
        args,
        env_var("USERNAME"),
        env_var("SESSIONNAME"),
        env_var("WT_SESSION"),
        env_var("TERM_PROGRAM")
    )
}

/// Write panics into the lifecycle log before the default hook prints
/// them, so a crash is not lost when stderr was redirected or closed.
fn install_panic_hook(log: &Path) {
    let path = log.to_path_buf();
    let default = std::panic::take_hook();
    std::panic::set_hook(Box::new(move |info| {
        let loc = info
            .location()
            .map(|l| format!("{}:{}:{}", l.file(), l.line(), l.column()))
            .unwrap_or_else(|| "?".to_string());
        let msg = info.to_string().replace('\n', " | ");
        let line = format!(
            "[{}] PANIC pid={} at {loc}: {msg}",
            unix_ms(),
            std::process::id()
        );
        if let Ok(mut f) = std::fs::OpenOptions::new()
            .create(true)
            .append(true)
            .open(&path)
        {
            let _ = writeln!(f, "{line}");
            let _ = f.flush();
            let _ = f.sync_data();
        }
        default(info);
    }));
}

/// Background heartbeat for the supervisor log. Each line is synced to
/// disk; the last heartbeat timestamp marks when the supervisor tree
/// disappeared, and the state age shows whether the trainer still saves.
struct HeartbeatGuard {
    stop: Arc<AtomicBool>,
    handle: Option<std::thread::JoinHandle<()>>,
}

impl Drop for HeartbeatGuard {
    fn drop(&mut self) {
        self.stop.store(true, Ordering::Relaxed);
        if let Some(h) = self.handle.take() {
            let _ = h.join();
        }
    }
}

fn start_heartbeat(
    log: PathBuf,
    child_pid: Arc<AtomicU64>,
    state_path: PathBuf,
    run_log: PathBuf,
    actor: &'static str,
    child_name: &'static str,
) -> HeartbeatGuard {
    let stop = Arc::new(AtomicBool::new(false));
    let stop_thread = Arc::clone(&stop);
    let started = Instant::now();
    let handle = std::thread::spawn(move || {
        let mut waited_ms = 0u64;
        loop {
            if stop_thread.load(Ordering::Relaxed) {
                break;
            }
            std::thread::sleep(Duration::from_millis(250));
            waited_ms += 250;
            if waited_ms < 30_000 {
                continue;
            }
            waited_ms = 0;
            let pid = child_pid.load(Ordering::Relaxed);
            let trainer = if pid == 0 {
                "none".to_string()
            } else {
                pid.to_string()
            };
            let state_age = std::fs::metadata(&state_path)
                .and_then(|m| m.modified())
                .ok()
                .and_then(|t| t.duration_since(std::time::UNIX_EPOCH).ok())
                .map(|d| (unix_ms().saturating_sub(d.as_millis()) as f64 / 1000.0).max(0.0))
                .map(|s| format!("{s:.0}"))
                .unwrap_or_else(|| "none".to_string());
            let stats = match model::TrainState::load(&state_path) {
                Ok(st) => state_stats_fields(
                    &st,
                    log_last_epoch_stats(&run_log).as_ref(),
                    log_last_trainer_live(&run_log).as_ref(),
                ),
                Err(_) => "state_stats unavailable".to_string(),
            };
            let _ = supervise_append(
                &log,
                &format!(
                    "heartbeat {actor}_pid={} {child_name}_pid={} elapsed_s={:.0} state_saved_age_s={state_age} {stats}",
                    std::process::id(),
                    trainer,
                    started.elapsed().as_secs_f64()
                ),
            );
        }
    });
    HeartbeatGuard {
        stop,
        handle: Some(handle),
    }
}

fn state_progress(st: &model::TrainState) -> (usize, usize, usize, usize) {
    (st.next_epoch, st.epoch_step_idx, st.step_no, st.epochs)
}

/// 1-based epoch number shown in logs and heartbeats: the epoch in progress
/// or the next one to run, and the final count once the run is complete.
fn state_display_epoch(st: &model::TrainState) -> usize {
    if st.next_epoch >= st.epochs {
        st.epochs
    } else {
        st.next_epoch + 1
    }
}

#[derive(Clone, Copy)]
struct LogEpochStats {
    epoch: usize,
    train_loss: f32,
    heldout_macro: f32,
    heldout_tok: f32,
    lr: f32,
}

fn parse_epoch_line(line: &str) -> Option<LogEpochStats> {
    let mut toks = line.split_whitespace();
    if toks.next()? != "epoch" {
        return None;
    }
    let epoch = toks.next()?.parse::<usize>().ok()?;
    let mut train_loss = None;
    let mut heldout_macro = None;
    let mut heldout_tok = None;
    let mut lr = None;
    while let Some(key) = toks.next() {
        let val = toks.next()?;
        match key {
            "train_loss" => train_loss = val.parse::<f32>().ok(),
            "heldout_macro" => heldout_macro = val.parse::<f32>().ok(),
            "heldout_tok" => heldout_tok = val.parse::<f32>().ok(),
            "lr" => lr = val.parse::<f32>().ok(),
            _ => {}
        }
    }
    Some(LogEpochStats {
        epoch,
        train_loss: train_loss?,
        heldout_macro: heldout_macro?,
        heldout_tok: heldout_tok?,
        lr: lr?,
    })
}

fn log_last_epoch_stats(path: &Path) -> Option<LogEpochStats> {
    let text = std::fs::read_to_string(path).ok()?;
    let mut last = None;
    for line in text.lines() {
        if let Some(stats) = parse_epoch_line(line) {
            last = Some(stats);
        }
    }
    last
}

/// Live loss values from the newest trainer heartbeat in the run log,
/// so supervisor and watcher heartbeats move between state saves.
#[derive(Clone, Copy)]
struct TrainerLive {
    epoch_loss: f32,
    last_batch_loss: f32,
    interval_loss: f32,
    lr: f32,
}

fn parse_trainer_heartbeat(line: &str) -> Option<TrainerLive> {
    let mut toks = line.split_whitespace();
    if toks.next()? != "heartbeat" || toks.next()? != "trainer" {
        return None;
    }
    let mut epoch_loss = None;
    let mut last_batch_loss = None;
    let mut interval_loss = None;
    let mut lr = None;
    let toks: Vec<&str> = toks.collect();
    for pair in toks.windows(2) {
        let val = pair[1];
        match pair[0] {
            "epoch_loss" => epoch_loss = val.parse::<f32>().ok(),
            "last_batch_loss" => last_batch_loss = val.parse::<f32>().ok(),
            "interval_loss" => interval_loss = val.parse::<f32>().ok(),
            "lr" => lr = val.parse::<f32>().ok(),
            _ => {}
        }
    }
    Some(TrainerLive {
        epoch_loss: epoch_loss?,
        last_batch_loss: last_batch_loss?,
        interval_loss: interval_loss?,
        lr: lr?,
    })
}

fn log_last_trainer_live(path: &Path) -> Option<TrainerLive> {
    let text = std::fs::read_to_string(path).ok()?;
    text.lines().rev().find_map(|line| {
        let body = line.split_once("] ").map(|(_, b)| b).unwrap_or(line);
        parse_trainer_heartbeat(body)
    })
}

/// Last completed epoch number in a trainer run log, if any.
fn log_last_epoch(path: &Path) -> Option<usize> {
    log_last_epoch_stats(path).map(|s| s.epoch)
}

fn last_epoch_fields(last: Option<&LogEpochStats>) -> (String, String, String, String) {
    match last {
        Some(s) => (
            format!("{:.4}", s.train_loss),
            format!("{:.4}", s.heldout_macro),
            format!("{:.4}", s.heldout_tok),
            format!("{:.6}", s.lr),
        ),
        None => (
            "none".to_string(),
            "none".to_string(),
            "none".to_string(),
            "none".to_string(),
        ),
    }
}

fn state_stats_fields(
    st: &model::TrainState,
    last: Option<&LogEpochStats>,
    live: Option<&TrainerLive>,
) -> String {
    let display_epoch = state_display_epoch(st);
    let epoch_loss = match live {
        Some(l) => format!("{:.4}", l.epoch_loss),
        None if st.epoch_tokens > 0 => {
            format!("{:.4}", st.epoch_loss_sum / st.epoch_tokens as f32)
        }
        None => "none".to_string(),
    };
    let (last_batch, interval) = match live {
        Some(l) => (
            format!("{:.4}", l.last_batch_loss),
            format!("{:.4}", l.interval_loss),
        ),
        None => ("none".to_string(), "none".to_string()),
    };
    let lr = live.map(|l| l.lr).unwrap_or(st.last_lr);
    let (last_tl, last_hm, last_ht, last_lr) = last_epoch_fields(last);
    format!(
        "epoch {display_epoch}/{} step {}/{} cursor {} epoch_loss {epoch_loss} last_batch_loss {last_batch} interval_loss {interval} last_train_loss {last_tl} last_heldout_macro {last_hm} last_heldout_tok {last_ht} last_lr {last_lr} best_held {:.4} lr {lr:.6} epoch_tokens {} epoch_seq_tokens {} workers {} bsz {} seed {} d {} layers {} vocab {} params {}",
        st.epochs,
        st.step_no,
        st.total_steps,
        st.epoch_step_idx,
        st.best_held,
        st.epoch_tokens,
        st.epoch_seq_tokens,
        st.workers,
        st.bsz,
        st.seed,
        st.cfg.d,
        st.cfg.layers,
        st.cfg.vocab,
        st.params.count()
    )
}

fn cmd_train_supervise(cli: &Cli, args: &[String]) -> i32 {
    if let Err(e) = cli.req("data") {
        eprintln!("{e}");
        return 2;
    }
    let out_s = match cli.req("out") {
        Ok(s) => s,
        Err(e) => {
            eprintln!("{e}");
            return 2;
        }
    };
    if cli.get("fresh").is_some() && cli.get("resume").is_some() {
        eprintln!("--resume and --fresh cannot be combined");
        return 2;
    }
    let retry_limit: usize = match cli.num("retry-limit", 5usize) {
        Ok(v) if v >= 1 => v,
        Ok(_) => {
            eprintln!("--retry-limit must be at least 1");
            return 2;
        }
        Err(e) => {
            eprintln!("{e}");
            return 2;
        }
    };
    let retry_delay: f64 = match cli.num("retry-delay-sec", 2.0f64) {
        Ok(v) if v.is_finite() && v >= 0.0 => v,
        Ok(_) => {
            eprintln!("--retry-delay-sec must be a finite non-negative number");
            return 2;
        }
        Err(e) => {
            eprintln!("{e}");
            return 2;
        }
    };
    let out_prefix = PathBuf::from(&out_s);
    if let Some(parent) = out_prefix.parent() {
        if !parent.as_os_str().is_empty() {
            if let Err(e) = std::fs::create_dir_all(parent) {
                eprintln!("cannot create {}: {e}", parent.display());
                return 1;
            }
        }
    }
    let state_path = resolve_state_path(cli, &out_prefix);
    if let (Some(r), Some(s)) = (cli.get("resume"), cli.get("state-file")) {
        if Path::new(r) != Path::new(s) {
            eprintln!(
                "with --auto-resume, --resume {r} and --state-file {s} must name the same file"
            );
            return 2;
        }
    }
    if cli.get("resume").is_some() && cli.get("fresh").is_none() && !state_path.is_file() {
        eprintln!("--resume state {} does not exist", state_path.display());
        return 2;
    }
    if let Some(parent) = state_path.parent() {
        if !parent.as_os_str().is_empty() {
            if let Err(e) = std::fs::create_dir_all(parent) {
                eprintln!("cannot create {}: {e}", parent.display());
                return 1;
            }
        }
    }
    let lock_path = sibling_path(&out_prefix, ".supervise.lock");
    let _lock = match acquire_run_lock(&lock_path) {
        Ok(l) => l,
        Err(e) => {
            eprintln!("{e}");
            return 3;
        }
    };
    let note_path = sibling_path(&out_prefix, ".supervise.log");
    install_panic_hook(&note_path);
    supervise_note(
        &note_path,
        &format!("supervisor start {}", launch_context()),
    );
    let exe = match std::env::current_exe() {
        Ok(p) => p,
        Err(e) => {
            eprintln!("cannot resolve current executable: {e}");
            return 1;
        }
    };
    let child_args = filter_supervise_args(args);
    let fresh = cli.get("fresh").is_some();
    let mut failures = 0usize;
    let mut last_progress: Option<(usize, usize, usize, usize)> = None;
    let mut first = true;
    let child_pid = Arc::new(AtomicU64::new(0));
    let mut last_child_pid: u32 = 0;
    let run_log = cli
        .get("log")
        .map(PathBuf::from)
        .unwrap_or_else(|| PathBuf::from(format!("{}.log", out_prefix.display())));
    let _heartbeat = start_heartbeat(
        note_path.clone(),
        Arc::clone(&child_pid),
        state_path.clone(),
        run_log,
        "supervisor",
        "trainer",
    );
    loop {
        if fresh && first {
            match move_state_aside(&state_path) {
                Ok(Some(bak)) => supervise_note(
                    &note_path,
                    &format!(
                        "fresh run: moved existing state {} to {}",
                        state_path.display(),
                        bak.display()
                    ),
                ),
                Ok(None) => {}
                Err(e) => {
                    supervise_note(&note_path, &e);
                    return 1;
                }
            }
        }
        let state_exists = state_path.is_file();
        if state_exists {
            match model::TrainState::load(&state_path) {
                Ok(st) => {
                    supervise_note(
                        &note_path,
                        &format!(
                            "state {}: epoch {}/{} step {} (epoch cursor {}) d {} layers {} best_held {:.4}",
                            state_path.display(),
                            state_display_epoch(&st),
                            st.epochs,
                            st.step_no,
                            st.epoch_step_idx,
                            st.cfg.d,
                            st.cfg.layers,
                            st.best_held
                        ),
                    );
                }
                Err(e) => {
                    supervise_note(
                        &note_path,
                        &format!(
                            "state {} is unreadable ({e}); refusing to restart from scratch (restore the file, move it aside, or pass --fresh)",
                            state_path.display()
                        ),
                    );
                    return 1;
                }
            }
        }
        let mut cmd = std::process::Command::new(&exe);
        cmd.arg("train").args(&child_args);
        cmd.arg("--state-file").arg(&state_path);
        if state_exists {
            cmd.arg("--resume").arg(&state_path);
        }
        cmd.env("MAYA_SUPERVISOR_LOCK", &lock_path);
        supervise_note(
            &note_path,
            &format!(
                "launching trainer (state {}, fresh_start {})",
                if state_exists { "resume" } else { "new" },
                fresh && first
            ),
        );
        let attempt_start = Instant::now();
        let status: Option<std::io::Result<std::process::ExitStatus>> = match cmd.spawn() {
            Ok(mut child) => {
                let pid = child.id();
                last_child_pid = pid;
                child_pid.store(pid as u64, Ordering::Relaxed);
                supervise_note(&note_path, &format!("trainer started pid={pid}"));
                let wait = child.wait();
                child_pid.store(0, Ordering::Relaxed);
                Some(wait)
            }
            Err(e) => {
                supervise_note(&note_path, &format!("cannot launch {}: {e}", exe.display()));
                None
            }
        };
        first = false;
        let code = match &status {
            Some(Ok(s)) => s.code(),
            Some(Err(e)) => {
                supervise_note(&note_path, &format!("waiting for trainer failed: {e}"));
                None
            }
            None => None,
        };
        if let Some(Ok(s)) = &status {
            let hex = match s.code() {
                Some(c) => format!("0x{:08X}", c as u32),
                None => "none".to_string(),
            };
            supervise_note(
                &note_path,
                &format!(
                    "trainer exited pid={last_child_pid} code={code:?} hex={hex} elapsed_s={:.0}",
                    attempt_start.elapsed().as_secs_f64()
                ),
            );
        }
        if matches!(&status, Some(Ok(s)) if s.success()) {
            let complete = model::TrainState::load(&state_path)
                .map(|st| st.next_epoch >= st.epochs || st.step_no >= st.total_steps)
                .unwrap_or(false);
            if complete {
                supervise_note(&note_path, "trainer exited successfully; run complete");
            } else {
                supervise_note(
                    &note_path,
                    "trainer exited successfully but the state is not complete (stopped early)",
                );
            }
            return 0;
        }
        if code == Some(2) {
            supervise_note(
                &note_path,
                "trainer rejected the configuration (exit 2); not retrying",
            );
            return 2;
        }
        let new_progress = model::TrainState::load(&state_path)
            .ok()
            .map(|st| state_progress(&st));
        if new_progress.is_some() && new_progress != last_progress {
            failures = 0;
            last_progress = new_progress;
        }
        failures += 1;
        if failures >= retry_limit {
            supervise_note(
                &note_path,
                &format!(
                    "giving up after {failures} failed attempt(s) without progress (exit {:?})",
                    code
                ),
            );
            return 1;
        }
        let delay = (retry_delay * 2f64.powi((failures - 1) as i32)).min(60.0);
        supervise_note(
            &note_path,
            &format!(
                "trainer exited with {:?}; retry {failures}/{retry_limit} in {delay:.1}s",
                code
            ),
        );
        std::thread::sleep(Duration::from_secs_f64(delay));
    }
}

fn state_terminal(st: &model::TrainState) -> bool {
    st.next_epoch >= st.epochs || st.step_no >= st.total_steps
}

/// A run is done only when the state is terminal and `_final.bin` exists;
/// a terminal state without `_final.bin` still needs the trainer once to
/// finalize the checkpoint (the same crash window handled on resume).
fn run_is_complete(st: &model::TrainState, final_path: &Path) -> bool {
    state_terminal(st) && final_path.is_file()
}

/// Read-only probe for `<out>.supervise.lock`; does not truncate or write
/// the lock file. A concurrent supervisor can still win the lock after the
/// probe, so the supervisor reports lock contention with exit code 3.
fn lock_is_held(path: &Path) -> bool {
    match std::fs::OpenOptions::new()
        .write(true)
        .truncate(false)
        .open(path)
    {
        Ok(file) => file.try_lock().is_err(),
        Err(_) => false,
    }
}

/// Watch an existing run: if the supervisor or trainer tree disappears
/// while the saved state is incomplete, launch the supervisor again.
/// Intended to run from Task Scheduler so it is outside the terminal's
/// process tree.
fn cmd_train_watch(cli: &Cli, args: &[String]) -> i32 {
    if let Err(e) = cli.req("data") {
        eprintln!("{e}");
        return 2;
    }
    let out_s = match cli.req("out") {
        Ok(s) => s,
        Err(e) => {
            eprintln!("{e}");
            return 2;
        }
    };
    if cli.get("fresh").is_some() {
        eprintln!("--fresh cannot be used with watch; watch only resumes an existing run");
        return 2;
    }
    let watch_sec: f64 = match cli.num("watch-sec", 10.0f64) {
        Ok(v) if v.is_finite() && v >= 0.1 => v,
        Ok(_) => {
            eprintln!("--watch-sec must be at least 0.1 seconds");
            return 2;
        }
        Err(e) => {
            eprintln!("{e}");
            return 2;
        }
    };
    let retry_limit: usize = match cli.num("watch-retry-limit", 5usize) {
        Ok(v) if v >= 1 => v,
        Ok(_) => {
            eprintln!("--watch-retry-limit must be at least 1");
            return 2;
        }
        Err(e) => {
            eprintln!("{e}");
            return 2;
        }
    };
    let out_prefix = PathBuf::from(&out_s);
    if let Some(parent) = out_prefix.parent() {
        if !parent.as_os_str().is_empty() {
            if let Err(e) = std::fs::create_dir_all(parent) {
                eprintln!("cannot create {}: {e}", parent.display());
                return 1;
            }
        }
    }
    let state_path = resolve_state_path(cli, &out_prefix);
    if !state_path.is_file() {
        eprintln!(
            "watch state {} does not exist; start the run once before watching",
            state_path.display()
        );
        return 2;
    }
    let lock_path = sibling_path(&out_prefix, ".watch.lock");
    let _lock = match acquire_run_lock(&lock_path) {
        Ok(l) => l,
        Err(e) => {
            eprintln!("{e}");
            return 2;
        }
    };
    let note_path = sibling_path(&out_prefix, ".watch.log");
    install_panic_hook(&note_path);
    supervise_note(&note_path, &format!("watcher start {}", launch_context()));
    let exe = match std::env::current_exe() {
        Ok(p) => p,
        Err(e) => {
            eprintln!("cannot resolve current executable: {e}");
            return 1;
        }
    };
    let child_args = filter_watch_args(args);
    let supervise_lock = sibling_path(&out_prefix, ".supervise.lock");
    let final_path = sibling_path(&out_prefix, "_final.bin");
    let child_pid = Arc::new(AtomicU64::new(0));
    let mut last_child_pid: u32 = 0;
    let run_log = cli
        .get("log")
        .map(PathBuf::from)
        .unwrap_or_else(|| PathBuf::from(format!("{}.log", out_prefix.display())));
    let _heartbeat = start_heartbeat(
        note_path.clone(),
        Arc::clone(&child_pid),
        state_path.clone(),
        run_log,
        "watcher",
        "supervisor",
    );
    let mut failures = 0usize;
    let mut last_progress: Option<(usize, usize, usize, usize)> = None;
    let mut announced_busy = false;
    loop {
        let st = match model::TrainState::load(&state_path) {
            Ok(st) => st,
            Err(e) => {
                supervise_note(
                    &note_path,
                    &format!(
                        "state {} is unreadable ({e}); refusing to restart; watcher stopping",
                        state_path.display()
                    ),
                );
                return 1;
            }
        };
        if run_is_complete(&st, &final_path) {
            supervise_note(
                &note_path,
                &format!(
                    "run complete: epoch {} of {}, step {} of {}, checkpoint {} present; watcher exit",
                    state_display_epoch(&st),
                    st.epochs,
                    st.step_no,
                    st.total_steps,
                    final_path.display()
                ),
            );
            return 0;
        }
        let terminal = state_terminal(&st);
        let reason = if terminal {
            "final checkpoint missing"
        } else {
            "run incomplete"
        };
        let progress = state_progress(&st);
        if last_progress.is_some() && last_progress != Some(progress) {
            failures = 0;
        }
        last_progress = Some(progress);
        if lock_is_held(&supervise_lock) {
            if !announced_busy {
                supervise_note(
                    &note_path,
                    "another supervisor holds the run lock; monitoring",
                );
                announced_busy = true;
            }
            std::thread::sleep(Duration::from_secs_f64(watch_sec));
            continue;
        }
        announced_busy = false;
        let mut cmd = std::process::Command::new(&exe);
        cmd.arg("train").args(&child_args).arg("--auto-resume");
        let attempt_start = Instant::now();
        supervise_note(
            &note_path,
            &format!(
                "launching supervisor ({reason}: epoch {} of {}, step {} of {})",
                state_display_epoch(&st),
                st.epochs,
                st.step_no,
                st.total_steps
            ),
        );
        let status: Option<std::io::Result<std::process::ExitStatus>> = match cmd.spawn() {
            Ok(mut child) => {
                let pid = child.id();
                last_child_pid = pid;
                child_pid.store(pid as u64, Ordering::Relaxed);
                supervise_note(&note_path, &format!("supervisor started pid={pid}"));
                let wait = child.wait();
                child_pid.store(0, Ordering::Relaxed);
                Some(wait)
            }
            Err(e) => {
                supervise_note(&note_path, &format!("cannot launch {}: {e}", exe.display()));
                None
            }
        };
        let code = match &status {
            Some(Ok(s)) => s.code(),
            Some(Err(e)) => {
                supervise_note(&note_path, &format!("waiting for supervisor failed: {e}"));
                None
            }
            None => None,
        };
        if let Some(Ok(s)) = &status {
            let hex = match s.code() {
                Some(c) => format!("0x{:08X}", c as u32),
                None => "none".to_string(),
            };
            supervise_note(
                &note_path,
                &format!(
                    "supervisor exited pid={last_child_pid} code={code:?} hex={hex} elapsed_s={:.0}",
                    attempt_start.elapsed().as_secs_f64()
                ),
            );
        }
        let after = match model::TrainState::load(&state_path) {
            Ok(st) => st,
            Err(e) => {
                supervise_note(
                    &note_path,
                    &format!(
                        "state {} is unreadable after supervisor exit ({e}); watcher stopping",
                        state_path.display()
                    ),
                );
                return 1;
            }
        };
        if run_is_complete(&after, &final_path) {
            supervise_note(
                &note_path,
                &format!(
                    "run complete: epoch {} of {}, step {} of {}, checkpoint {} present; watcher exit",
                    state_display_epoch(&after),
                    after.epochs,
                    after.step_no,
                    after.total_steps,
                    final_path.display()
                ),
            );
            return 0;
        }
        let terminal_after = state_terminal(&after);
        if code == Some(0) && !terminal_after {
            supervise_note(
                &note_path,
                "supervisor exited cleanly but the run is not complete (stopped early); watcher exit",
            );
            return 0;
        }
        if code == Some(0) {
            supervise_note(
                &note_path,
                &format!(
                    "state is terminal but {} is missing after a clean supervisor exit; treating as failure",
                    final_path.display()
                ),
            );
        }
        if code == Some(3) {
            supervise_note(
                &note_path,
                "another supervisor holds the run lock; monitoring",
            );
            announced_busy = true;
            std::thread::sleep(Duration::from_secs_f64(watch_sec));
            continue;
        }
        if code == Some(2) {
            supervise_note(
                &note_path,
                "supervisor rejected the configuration (exit 2); watcher stopping",
            );
            return 2;
        }
        let new_progress = state_progress(&after);
        if new_progress != progress {
            failures = 0;
        }
        last_progress = Some(new_progress);
        failures += 1;
        if failures >= retry_limit {
            supervise_note(
                &note_path,
                &format!(
                    "watcher giving up after {failures} supervisor restart(s) without state progress (exit {:?})",
                    code
                ),
            );
            return 1;
        }
        let delay = (watch_sec * 2f64.powi((failures - 1) as i32)).min(300.0);
        supervise_note(
            &note_path,
            &format!(
                "supervisor exited with {:?}; watcher restart {failures}/{retry_limit} in {delay:.1}s",
                code
            ),
        );
        std::thread::sleep(Duration::from_secs_f64(delay));
    }
}

fn cmd_train(cli: &Cli, args: &[String]) -> i32 {
    if cli.get("auto-resume").is_some() {
        return cmd_train_supervise(cli, args);
    }
    let data_s = match cli.req("data") {
        Ok(s) => s,
        Err(e) => {
            eprintln!("{e}");
            return 2;
        }
    };
    let out_s = match cli.req("out") {
        Ok(s) => s,
        Err(e) => {
            eprintln!("{e}");
            return 2;
        }
    };
    let out_prefix = PathBuf::from(&out_s);
    if let Some(parent) = out_prefix.parent() {
        if !parent.as_os_str().is_empty() {
            if let Err(e) = std::fs::create_dir_all(parent) {
                eprintln!("cannot create {}: {e}", parent.display());
                return 1;
            }
        }
    }
    if cli.get("fresh").is_some() && cli.get("resume").is_some() {
        eprintln!("--resume and --fresh cannot be combined");
        return 2;
    }
    let state_file = resolve_state_path(cli, &out_prefix);
    if let Some(parent) = state_file.parent() {
        if !parent.as_os_str().is_empty() {
            if let Err(e) = std::fs::create_dir_all(parent) {
                eprintln!("cannot create {}: {e}", parent.display());
                return 1;
            }
        }
    }
    let lock_path = sibling_path(&out_prefix, ".lock");
    let _lock = match acquire_run_lock(&lock_path) {
        Ok(l) => l,
        Err(e) => {
            eprintln!("{e}");
            return 2;
        }
    };
    let fresh_bak = if cli.get("fresh").is_some() {
        match move_state_aside(&state_file) {
            Ok(b) => b,
            Err(e) => {
                eprintln!("{e}");
                return 1;
            }
        }
    } else {
        None
    };
    let log_path = match cli.get("log") {
        Some(p) => PathBuf::from(p),
        None => PathBuf::from(format!("{}.log", out_prefix.display())),
    };
    let explicit_resume = cli.get("resume").map(|s| s.to_string());
    let auto_resume =
        explicit_resume.is_none() && cli.get("fresh").is_none() && state_file.is_file();
    let resume_path: Option<String> = match (&explicit_resume, auto_resume) {
        (Some(r), _) => Some(r.clone()),
        (None, true) => Some(state_file.display().to_string()),
        _ => None,
    };
    let mut log = RunLog::open(&log_path, resume_path.is_some());
    install_panic_hook(&log_path);
    let mut last_epoch_stats: Option<LogEpochStats> = log_last_epoch_stats(&log_path);
    log.line(&format!(
        "[{}] trainer start {}",
        unix_ms(),
        launch_context()
    ));
    if let Some(bak) = &fresh_bak {
        log.line(&format!(
            "fresh run: moved existing state {} to {}",
            state_file.display(),
            bak.display()
        ));
    }
    if auto_resume {
        log.line(&format!(
            "auto-resume: found state {}",
            state_file.display()
        ));
    }
    let mut epochs: usize = match cli.num("epochs", 16) {
        Ok(v) => v,
        Err(e) => {
            eprintln!("{e}");
            return 2;
        }
    };
    let mut bsz: usize = match cli.num("bsz", 8) {
        Ok(v) => v.max(1),
        Err(e) => {
            eprintln!("{e}");
            return 2;
        }
    };
    // Worker threads for batch gradient accumulation: 0 (default) =
    // auto = cores-2 clamped to [1,8], leaving the machine breathing
    // room; --workers 1 forces the serial path.
    let workers_flag: usize = match cli.num("workers", 0) {
        Ok(v) => v,
        Err(e) => {
            eprintln!("{e}");
            return 2;
        }
    };
    let mut workers: usize = if workers_flag > 0 {
        workers_flag
    } else {
        std::thread::available_parallelism()
            .map(|n| n.get().saturating_sub(2).clamp(1, 8))
            .unwrap_or(1)
    };
    let lr_peak: f32 = match cli.num("lr", 0.003f32) {
        Ok(v) => v,
        Err(e) => {
            eprintln!("{e}");
            return 2;
        }
    };
    let seed: u64 = match cli.num("seed", 1u64) {
        Ok(v) => v,
        Err(e) => {
            eprintln!("{e}");
            return 2;
        }
    };
    let fracs: Vec<f32> = match cli.get("held-fracs") {
        None => Vec::new(),
        Some(s) => match parse_fracs(s) {
            Ok(v) => v,
            Err(e) => {
                eprintln!("{e}");
                return 2;
            }
        },
    };
    let mut max_steps: usize = match cli.num("max-steps", 0usize) {
        Ok(v) => v,
        Err(e) => {
            eprintln!("{e}");
            return 2;
        }
    };
    let stop_epoch: usize = match cli.num("stop-epoch", 0usize) {
        Ok(v) => v,
        Err(e) => {
            eprintln!("{e}");
            return 2;
        }
    };
    // Mid-epoch state interval: save when either the step count
    // (--state-every, 0 disables) or the wall-clock interval
    // (--state-sec, 0 disables) is reached. Time-based saving matters
    // for large batches where one step takes seconds.
    let state_every: usize = match cli.num("state-every", 1000usize) {
        Ok(v) => v,
        Err(e) => {
            eprintln!("{e}");
            return 2;
        }
    };
    let state_sec: f64 = match cli.num("state-sec", 300.0f64) {
        Ok(v) if v.is_finite() && v >= 0.0 => v,
        Ok(_) => {
            eprintln!("--state-sec must be a finite non-negative number");
            return 2;
        }
        Err(e) => {
            eprintln!("{e}");
            return 2;
        }
    };

    let (tok, train, held) = match prepare::load_packed(Path::new(&data_s)) {
        Ok(v) => v,
        Err(e) => {
            eprintln!("{e}");
            return 1;
        }
    };
    let data_tag = packed_data_tag(&tok, &train, &held);
    // Epoch count the vocabulary plan assumed (prepare --epochs); the
    // exposure floor of `vocab auto` depends on it.
    let planned_epochs: Option<usize> = prepare::read_meta(Path::new(&data_s))
        .ok()
        .and_then(|m| m.get("vocab_epochs").and_then(|v| v.parse().ok()));
    if train.is_empty() {
        eprintln!("no train examples in {data_s}");
        return 1;
    }
    // Dynamic sizing (Human directive): parameter count follows the
    // train-token total at train time, Chinchilla-style. Explicit
    // --d/--layers pin one or both dimensions.
    let train_tokens: usize = train.iter().map(|e| e.ids.len()).sum();
    let fix_d: Option<usize> = match cli.get("d") {
        None => None,
        Some(s) => match s.parse() {
            Ok(v) => Some(v),
            Err(_) => {
                eprintln!("--d {s:?} is not a number");
                return 2;
            }
        },
    };
    let fix_layers: Option<usize> = match cli.get("layers") {
        None => None,
        Some(s) => match s.parse() {
            Ok(v) => Some(v),
            Err(_) => {
                eprintln!("--layers {s:?} is not a number");
                return 2;
            }
        },
    };
    if fix_d == Some(0) || fix_layers == Some(0) {
        eprintln!("--d and --layers must be at least 1");
        return 2;
    }
    let loops: usize = match cli.num("loops", 1usize) {
        Ok(v) if (1..=8).contains(&v) => v,
        Ok(v) => {
            eprintln!("--loops {v} must be in 1..=8");
            return 2;
        }
        Err(e) => {
            eprintln!("{e}");
            return 2;
        }
    };
    let conv_k: usize = match cli.num("conv-k", 0usize) {
        Ok(v) if v == 0 || (2..=8).contains(&v) => v,
        Ok(v) => {
            eprintln!("--conv-k {v} must be 0 (off) or in 2..=8");
            return 2;
        }
        Err(e) => {
            eprintln!("{e}");
            return 2;
        }
    };
    if conv_k > 0 && loops > 1 {
        eprintln!("--conv-k and --loops > 1 cannot be combined");
        return 2;
    }
    let ngram_rows: usize = match cli.num("ngram-rows", 0usize) {
        Ok(v) if v == 0 || (64..=4096).contains(&v) => v,
        Ok(v) => {
            eprintln!("--ngram-rows {v} must be 0 (off) or in 64..=4096");
            return 2;
        }
        Err(e) => {
            eprintln!("{e}");
            return 2;
        }
    };
    let init_ckpt: Option<String> = cli.get("init").map(|s| s.to_string());
    if resume_path.is_some() && init_ckpt.is_some() {
        eprintln!("--resume and --init cannot be combined");
        return 2;
    }
    let mut mid_epoch: Option<MidEpoch> = None;
    let resume = match &resume_path {
        Some(path) => match model::TrainState::load(Path::new(path)) {
            Ok(st) => {
                if st.cfg.vocab != tok.len() {
                    eprintln!(
                        "--resume vocabulary {} does not match packed vocabulary {}",
                        st.cfg.vocab,
                        tok.len()
                    );
                    return 2;
                }
                if st.data_tag != 0 && st.data_tag != data_tag {
                    eprintln!(
                        "--resume state was saved for a different packed dataset (state tag {:016x}, current data tag {:016x})",
                        st.data_tag, data_tag
                    );
                    return 2;
                }
                if let Err(e) = check_resume_flags(cli, &st) {
                    eprintln!("{e}");
                    return 2;
                }
                if st.next_epoch >= st.epochs || st.step_no >= st.total_steps {
                    // The run reached its end in the state; a crash may
                    // have landed between the last state save and the
                    // final checkpoint write. Finalize idempotently
                    // instead of refusing or retraining.
                    let final_path = PathBuf::from(format!("{}_final.bin", out_prefix.display()));
                    if let Err(e) = st.params.save(&st.cfg, &tok, &final_path) {
                        eprintln!("{e}");
                        return 1;
                    }
                    if held.is_empty() {
                        let best_path = PathBuf::from(format!("{}_best.bin", out_prefix.display()));
                        if let Err(e) = st.params.save(&st.cfg, &tok, &best_path) {
                            eprintln!("{e}");
                            return 1;
                        }
                    } else {
                        let best_path = PathBuf::from(format!("{}_best.bin", out_prefix.display()));
                        if !best_path.is_file() {
                            log.line(&format!(
                                "warning: {}_best.bin is missing for a completed state; the final checkpoint is intact",
                                out_prefix.display()
                            ));
                        }
                    }
                    log.line(&format!(
                        "resume complete: epoch {} of {}, step {} of {}; wrote {}_final.bin (best heldout {:.4})",
                        state_display_epoch(&st),
                        st.epochs,
                        st.step_no,
                        st.total_steps,
                        out_prefix.display(),
                        st.best_held
                    ));
                    log.line(&format!(
                        "[{}] trainer exit pid={} code=0 (resume complete)",
                        unix_ms(),
                        std::process::id()
                    ));
                    return 0;
                }
                if st.workers > 0 {
                    workers = st.workers;
                }
                if st.epoch_step_idx > 0 {
                    if !fracs.is_empty() {
                        eprintln!(
                            "--held-fracs cannot resume a mid-epoch state; finish the epoch first or pass --fresh"
                        );
                        return 2;
                    }
                    mid_epoch = Some(MidEpoch {
                        step_idx: st.epoch_step_idx,
                        start_step: st.epoch_start_step,
                        loss_sum: st.epoch_loss_sum,
                        tokens: st.epoch_tokens,
                        seq_tokens: st.epoch_seq_tokens,
                        last_lr: st.last_lr,
                        rng: st.epoch_rng.clone(),
                    });
                }
                if let Some(last_epoch) = log_last_epoch(&log_path) {
                    if last_epoch > st.next_epoch + 1 {
                        log.line(&format!(
                            "warning: run log reports epoch {last_epoch} but state is at epoch {}; the state may be stale (was the run started without --state-file?)",
                            state_display_epoch(&st)
                        ));
                    }
                }
                log.line(&format!(
                    "resume from {path}: epoch {} step {} epoch_cursor {} d {} layers {} best_held {:.4}",
                    state_display_epoch(&st),
                    st.step_no,
                    st.epoch_step_idx,
                    st.cfg.d,
                    st.cfg.layers,
                    st.best_held
                ));
                Some(st)
            }
            Err(e) => {
                eprintln!(
                    "cannot load --resume {path}: {e} (restore the file, move it aside, or pass --fresh to start over)"
                );
                return 1;
            }
        },
        None => None,
    };
    let mut rng;
    let mut adam;
    let mut step_no;
    let mut best_held;
    let total_steps;
    let warmup;
    let lr_peak_run;
    let state_seed;
    let start_epoch;
    let (cfg, params) = match resume {
        Some(st) => {
            let model::TrainState {
                cfg,
                params,
                adam: st_adam,
                rng: st_rng,
                step_no: st_step,
                next_epoch,
                total_steps: st_total,
                warmup: st_warmup,
                best_held: st_best,
                lr_peak: st_lr,
                seed: st_seed,
                bsz: st_bsz,
                epochs: st_epochs,
                max_steps: st_max_steps,
                ..
            } = st;
            rng = st_rng;
            adam = st_adam;
            step_no = st_step;
            best_held = st_best;
            total_steps = st_total;
            warmup = st_warmup;
            lr_peak_run = st_lr;
            state_seed = st_seed;
            start_epoch = next_epoch;
            bsz = st_bsz;
            epochs = st_epochs;
            max_steps = st_max_steps;
            (cfg, params)
        }
        None => {
            let (cfg, params) = match &init_ckpt {
                Some(path) => {
                    let (cfg, params, init_tok) = match Params::load(Path::new(path)) {
                        Ok(v) => v,
                        Err(e) => {
                            eprintln!("cannot load --init {path}: {e}");
                            return 1;
                        }
                    };
                    if init_tok.len() != tok.len() {
                        eprintln!(
                            "--init vocabulary {} does not match packed vocabulary {}",
                            init_tok.len(),
                            tok.len()
                        );
                        return 2;
                    }
                    if let Err(e) = check_init_flags(cli, &cfg) {
                        eprintln!("{e}");
                        return 2;
                    }
                    log.line(&format!(
                        "init from {path}: d {} layers {} params {}",
                        cfg.d,
                        cfg.layers,
                        params.count()
                    ));
                    (cfg, params)
                }
                None => {
                    let (d, layers, dyn_params) = model::dynamic_shape_with_ngram(
                        tok.len(),
                        train_tokens,
                        epochs,
                        fix_d,
                        fix_layers,
                        ngram_rows,
                    );
                    let target = (train_tokens / 20).max(4096);
                    log.line(&format!(
                        "dynamic shape: train_tokens={train_tokens} epochs={epochs} target_params={target} ngram_rows={ngram_rows} chosen d={d} layers={layers} params={dyn_params}"
                    ));
                    if fix_d.is_none() && fix_layers.is_none() && dyn_params * 10 < target * 9 {
                        log.line(&format!(
                            "warning: target {target} params is beyond the shape grid (closest d{d} L{layers} {dyn_params} params); raise the grid in model::dynamic_shape_with_ngram"
                        ));
                    }
                    let cfg = Config {
                        vocab: tok.len(),
                        d,
                        layers,
                        ffn: d * 4,
                        loops,
                        conv_k,
                        ngram_rows,
                    };
                    let mut init_rng = Rng::new(seed);
                    let params = Params::init(&cfg, &mut init_rng);
                    (cfg, params)
                }
            };
            let mut ts = (train.len().div_ceil(bsz).max(1) * epochs).max(1);
            if max_steps > 0 {
                ts = ts.min(max_steps);
            }
            let wu = if init_ckpt.is_some() {
                1
            } else {
                (ts / 33).max(1)
            };
            let bs: f32 = match cli.num("best-held", f32::INFINITY) {
                Ok(v) => v,
                Err(e) => {
                    eprintln!("{e}");
                    return 2;
                }
            };
            rng = Rng::new(seed);
            adam = Adam::new(&cfg);
            step_no = 0;
            best_held = bs;
            total_steps = ts;
            warmup = wu;
            lr_peak_run = lr_peak;
            state_seed = seed;
            start_epoch = 0;
            (cfg, params)
        }
    };
    let train = std::sync::Arc::new(train);
    let mut params = std::sync::Arc::new(params);
    if let Some(plan_epochs) = planned_epochs {
        if plan_epochs != epochs {
            log.line(&format!(
                "warning: vocab was planned for {plan_epochs} epochs (prepare --epochs) but this run trains {epochs} epochs; the vocab exposure floor assumed {plan_epochs}"
            ));
        }
    }
    log.line(&format!(
        "train: vocab {} d {} layers {} params {} train_rows {} held_rows {} epochs {} workers {} loops {} conv_k {} ngram_rows {}",
        cfg.vocab,
        cfg.d,
        cfg.layers,
        params.count(),
        train.len(),
        held.len(),
        epochs,
        workers,
        cfg.loops,
        cfg.conv_k,
        cfg.ngram_rows
    ));
    // Persistent worker pool: threads are spawned once per run, and each
    // keeps its own reusable gradient buffer plus its thread-local
    // scratch/cache pools. This replaces spawning and joining OS threads
    // and allocating fresh Params on every optimizer step.
    struct BatchJob {
        params: std::sync::Arc<Params>,
        train: std::sync::Arc<Vec<PackedExample>>,
        indices: Vec<usize>,
        inv_n: f32,
        grads: Params,
    }
    struct BatchResult {
        grads: Params,
        loss_sum: f32,
        cnt: usize,
        seq_tokens: usize,
    }
    struct Worker {
        job_tx: std::sync::mpsc::Sender<BatchJob>,
        res_rx: std::sync::mpsc::Receiver<BatchResult>,
        handle: std::thread::JoinHandle<()>,
    }
    let mut pool: Vec<Worker> = Vec::new();
    let mut worker_grads: Vec<Option<Params>> = Vec::new();
    if workers > 1 {
        for _ in 0..workers {
            let (job_tx, job_rx) = std::sync::mpsc::channel::<BatchJob>();
            let (res_tx, res_rx) = std::sync::mpsc::channel::<BatchResult>();
            let handle = std::thread::spawn(move || {
                while let Ok(job) = job_rx.recv() {
                    let BatchJob {
                        params,
                        train,
                        indices,
                        inv_n,
                        mut grads,
                    } = job;
                    model::clear_grads(&mut grads);
                    let (mut ls_sum, mut cnt_sum, mut seq_sum) = (0.0f32, 0usize, 0usize);
                    for idx in indices {
                        let ex = &train[idx];
                        let n = target_count(&ex.mask);
                        if n == 0 {
                            continue;
                        }
                        let (ls, cnt) = model::loss_and_grads(
                            &params, &cfg, &ex.ids, &ex.mask, &mut grads, inv_n,
                        );
                        ls_sum += ls;
                        cnt_sum += cnt;
                        seq_sum += ex.ids.len();
                    }
                    // Release the shared handles before the result is
                    // visible so the main thread can take unique
                    // ownership of params for the optimizer step.
                    drop(params);
                    drop(train);
                    let res = BatchResult {
                        grads,
                        loss_sum: ls_sum,
                        cnt: cnt_sum,
                        seq_tokens: seq_sum,
                    };
                    if res_tx.send(res).is_err() {
                        break;
                    }
                }
            });
            pool.push(Worker {
                job_tx,
                res_rx,
                handle,
            });
            worker_grads.push(Some(model::zero_grads(&cfg)));
        }
    }
    let mut batch_grads = model::zero_grads(&cfg);
    let mut last_lr = lr_peak_run;
    if let Some(mid) = &mid_epoch {
        last_lr = mid.last_lr;
    }
    let mut meta = RunMeta {
        total_steps,
        warmup,
        best_held,
        lr_peak: lr_peak_run,
        seed: state_seed,
        bsz,
        epochs,
        max_steps,
        data_tag,
        workers,
    };
    let mut pending_mid = mid_epoch;
    let supervisor_lock: Option<PathBuf> = std::env::var_os("MAYA_SUPERVISOR_LOCK")
        .map(PathBuf::from)
        .filter(|p| !p.as_os_str().is_empty());
    let mut last_supervisor_check = Instant::now();
    let mut last_state_save = Instant::now();
    let mut last_heartbeat = Instant::now();
    let mut last_batch_loss: Option<f32> = None;
    let mut interval_loss_sum = 0.0f32;
    let mut interval_tokens = 0usize;
    let mut run_seq_tokens = 0usize;
    let mut run_target_tokens = 0usize;
    let mut probe_wall = 0.0f64;
    let run_start = Instant::now();

    for epoch in start_epoch..epochs {
        if step_no >= total_steps {
            break;
        }
        let saved_mid = if epoch == start_epoch {
            pending_mid.take()
        } else {
            None
        };
        let epoch_rng_snapshot;
        let (
            order,
            starts,
            epoch_start_step,
            mut epoch_loss,
            mut epoch_tokens,
            mut epoch_seq_tokens,
            skip,
        ) = if let Some(mid) = saved_mid {
            if mid.start_step + mid.step_idx != step_no {
                eprintln!(
                    "resume state cursor mismatch: epoch_start {} + cursor {} != step {}",
                    mid.start_step, mid.step_idx, step_no
                );
                return 1;
            }
            epoch_rng_snapshot = mid.rng.clone();
            let mut plan_rng = epoch_rng_snapshot.clone();
            let (order, starts) = epoch_plan(&train, bsz, &mut plan_rng);
            if mid.step_idx >= starts.len() {
                eprintln!(
                    "resume state cursor {} is beyond the epoch plan ({} starts)",
                    mid.step_idx,
                    starts.len()
                );
                return 1;
            }
            last_lr = mid.last_lr;
            (
                order,
                starts,
                mid.start_step,
                mid.loss_sum,
                mid.tokens,
                mid.seq_tokens,
                mid.step_idx,
            )
        } else {
            // Length bucketing for the parallel batch path. Sequence
            // lengths are very skewed (median ~105, p99 ~577 tokens),
            // so a batch of 8 split one example per worker waits for
            // its longest member and leaves roughly half the workers
            // idle. Sorting within modest blocks of the shuffled order
            // makes batches length-homogeneous; shuffling the batches
            // afterwards keeps step order random. Step count, batch
            // size, merge order and LR schedule are unchanged.
            epoch_rng_snapshot = rng.clone();
            let (order, starts) = epoch_plan(&train, bsz, &mut rng);
            (order, starts, step_no, 0.0f32, 0usize, 0usize, 0usize)
        };
        let epoch_steps = starts
            .len()
            .min(total_steps.saturating_sub(epoch_start_step));
        let frac_steps: Vec<usize> = fracs
            .iter()
            .map(|&f| ((epoch_steps as f32) * f).ceil() as usize)
            .collect();
        let mut next_frac = 0usize;
        let emit_points = !fracs.is_empty() && !held.is_empty();
        let mut steps_since_state = 0usize;
        for (sidx, &start) in starts.iter().enumerate().skip(skip) {
            if step_no >= total_steps {
                break;
            }
            if emit_points {
                let ctx = HeldCtx {
                    params: &params,
                    cfg: &cfg,
                    held: &held,
                    fracs: &fracs,
                    frac_steps: &frac_steps,
                    workers,
                };
                emit_held_points(
                    &ctx,
                    epoch,
                    step_no,
                    epoch_start_step,
                    &mut next_frac,
                    &mut probe_wall,
                    &mut log,
                );
            }
            let chunk = &order[start..(start + bsz).min(order.len())];
            // Token-weighted batch loss: each target token gets weight
            // 1 / batch_target_tokens, so short replies no longer get
            // ~30x more gradient per token than long code replies.
            let batch_targets: usize = chunk
                .iter()
                .map(|&idx| target_count(&train[idx].mask))
                .sum();
            let inv_n = if batch_targets > 0 {
                1.0 / batch_targets as f32
            } else {
                0.0
            };
            model::clear_grads(&mut batch_grads);
            let grads = &mut batch_grads;
            let mut batch_ls = 0.0f32;
            if workers <= 1 {
                for &idx in chunk {
                    let ex = &train[idx];
                    let n = target_count(&ex.mask);
                    if n == 0 {
                        continue;
                    }
                    let (ls, cnt) =
                        model::loss_and_grads(&params, &cfg, &ex.ids, &ex.mask, &mut *grads, inv_n);
                    batch_ls += ls;
                    epoch_loss += ls;
                    epoch_tokens += cnt;
                    epoch_seq_tokens += ex.ids.len();
                }
            } else {
                // Parallel accumulation: each worker owns a slice of
                // the batch and its own reused grads buffer; results
                // are merged in worker order (deterministic floats).
                let group = chunk.len().div_ceil(workers).max(1);
                let groups: Vec<&[usize]> = chunk.chunks(group).collect();
                for (wi, grp) in groups.iter().enumerate() {
                    let wg = worker_grads[wi].take().expect("worker grads buffer");
                    let job = BatchJob {
                        params: std::sync::Arc::clone(&params),
                        train: std::sync::Arc::clone(&train),
                        indices: grp.to_vec(),
                        inv_n,
                        grads: wg,
                    };
                    if pool[wi].job_tx.send(job).is_err() {
                        eprintln!("worker {wi} is gone");
                        return 1;
                    }
                }
                for wi in 0..groups.len() {
                    let res = match pool[wi].res_rx.recv() {
                        Ok(r) => r,
                        Err(_) => {
                            eprintln!("worker {wi} failed to return a result");
                            return 1;
                        }
                    };
                    model::add_grads(&mut *grads, &res.grads);
                    worker_grads[wi] = Some(res.grads);
                    batch_ls += res.loss_sum;
                    epoch_loss += res.loss_sum;
                    epoch_tokens += res.cnt;
                    epoch_seq_tokens += res.seq_tokens;
                }
            }
            if batch_targets > 0 {
                last_batch_loss = Some(batch_ls / batch_targets as f32);
                interval_loss_sum += batch_ls;
                interval_tokens += batch_targets;
            }
            let gn = model::grad_norm(grads);
            // A non-finite norm poisons every grad NaN-wise, and
            // scaling cannot fix it (NaN * 0 is still NaN, and
            // 1/inf * inf is NaN too), so skip the update outright.
            // step_no still advances to keep the LR schedule aligned.
            if !gn.is_finite() {
                eprintln!(
                    "non-finite grad norm at step {}, skipping update",
                    step_no + 1
                );
                step_no += 1;
            } else {
                if gn > 1.0 {
                    model::scale_grads(grads, 1.0 / gn);
                }
                step_no += 1;
                let lr = if step_no <= warmup {
                    lr_peak_run * step_no as f32 / warmup as f32
                } else {
                    let prog = (step_no - warmup) as f32 / (total_steps - warmup).max(1) as f32;
                    lr_peak_run * 0.5 * (1.0 + (std::f32::consts::PI * prog).cos())
                };
                last_lr = lr;
                let params_mut = match std::sync::Arc::get_mut(&mut params) {
                    Some(p) => p,
                    None => {
                        eprintln!("params still shared at optimizer step");
                        return 1;
                    }
                };
                adam.step(params_mut, grads, lr, 0.01);
            }
            steps_since_state += 1;
            let supervisor_gone = match &supervisor_lock {
                Some(path) if last_supervisor_check.elapsed().as_secs_f64() >= 1.0 => {
                    last_supervisor_check = Instant::now();
                    !lock_is_held(path)
                }
                _ => false,
            };
            let due_steps = state_every > 0 && steps_since_state >= state_every;
            let due_time = state_sec > 0.0 && last_state_save.elapsed().as_secs_f64() >= state_sec;
            if fracs.is_empty()
                && step_no < total_steps
                && (supervisor_gone || due_steps || due_time)
            {
                let prog = EpochProgress {
                    step_no,
                    next_epoch: epoch,
                    epoch_step_idx: sidx + 1,
                    epoch_start_step,
                    epoch_loss_sum: epoch_loss,
                    epoch_tokens,
                    epoch_seq_tokens,
                    last_lr,
                    epoch_rng: epoch_rng_snapshot.clone(),
                };
                let st = snapshot_state(cfg, &params, &adam, &rng, &meta, &prog);
                if let Err(e) = st.save(&state_file) {
                    eprintln!("save state failed: {e}");
                    log.line(&format!("[{}] ERROR save state failed: {e}", unix_ms()));
                    return 1;
                }
                steps_since_state = 0;
                last_state_save = Instant::now();
                log.line(&format!(
                    "[{}] state saved mid-epoch epoch {}/{} step {} cursor {} (pid {})",
                    unix_ms(),
                    state_display_epoch(&st),
                    st.epochs,
                    st.step_no,
                    st.epoch_step_idx,
                    std::process::id()
                ));
            }
            if supervisor_gone {
                log.line(&format!(
                    "[{}] supervisor lock is free; trainer exiting for watcher relaunch (pid {})",
                    unix_ms(),
                    std::process::id()
                ));
                return 1;
            }
            if last_heartbeat.elapsed().as_secs_f64() >= 60.0 {
                let epoch_loss_now = if epoch_tokens > 0 {
                    format!("{:.4}", epoch_loss / epoch_tokens as f32)
                } else {
                    "none".to_string()
                };
                let batch_loss_now = match last_batch_loss {
                    Some(v) => format!("{v:.4}"),
                    None => "none".to_string(),
                };
                let interval_loss_now = if interval_tokens > 0 {
                    format!("{:.4}", interval_loss_sum / interval_tokens as f32)
                } else {
                    "none".to_string()
                };
                let (ltl, lhm, lht, llr) = last_epoch_fields(last_epoch_stats.as_ref());
                let total_seq_seen = run_seq_tokens + epoch_seq_tokens;
                let total_target_seen = run_target_tokens + epoch_tokens;
                let elapsed = run_start.elapsed().as_secs_f64().max(1e-9);
                let tokens_per_sec = total_seq_seen as f64 / elapsed;
                log.line(&format!(
                    "[{}] heartbeat trainer pid={} epoch {}/{} step {}/{} cursor {} epoch_loss {epoch_loss_now} last_batch_loss {batch_loss_now} interval_loss {interval_loss_now} last_train_loss {ltl} last_heldout_macro {lhm} last_heldout_tok {lht} last_lr {llr} best_held {:.4} lr {:.6} epoch_tokens {} epoch_seq_tokens {} run_seq_tokens {} run_target_tokens {} tokens_per_sec {:.1} workers {} bsz {} seed {} d {} layers {} vocab {} params {} state_age_s {:.0}",
                    unix_ms(),
                    std::process::id(),
                    epoch + 1,
                    epochs,
                    step_no,
                    total_steps,
                    sidx + 1,
                    best_held,
                    last_lr,
                    epoch_tokens,
                    epoch_seq_tokens,
                    total_seq_seen,
                    total_target_seen,
                    tokens_per_sec,
                    workers,
                    bsz,
                    seed,
                    cfg.d,
                    cfg.layers,
                    cfg.vocab,
                    params.count(),
                    last_state_save.elapsed().as_secs_f64()
                ));
                interval_loss_sum = 0.0;
                interval_tokens = 0;
                last_heartbeat = Instant::now();
            }
        }
        if emit_points {
            let ctx = HeldCtx {
                params: &params,
                cfg: &cfg,
                held: &held,
                fracs: &fracs,
                frac_steps: &frac_steps,
                workers,
            };
            emit_held_points(
                &ctx,
                epoch,
                step_no,
                epoch_start_step,
                &mut next_frac,
                &mut probe_wall,
                &mut log,
            );
        }
        run_seq_tokens += epoch_seq_tokens;
        run_target_tokens += epoch_tokens;
        let held_start = Instant::now();
        let (held_loss, held_tok) = heldout_losses(&params, &cfg, &held, workers);
        probe_wall += held_start.elapsed().as_secs_f64();
        let train_loss = if epoch_tokens > 0 {
            epoch_loss / epoch_tokens as f32
        } else {
            f32::NAN
        };
        log.line(&format!(
            "epoch {} train_loss {:.4} heldout_macro {:.4} heldout_tok {:.4} lr {:.6}",
            epoch + 1,
            train_loss,
            held_loss,
            held_tok,
            last_lr
        ));
        last_epoch_stats = Some(LogEpochStats {
            epoch: epoch + 1,
            train_loss,
            heldout_macro: held_loss,
            heldout_tok: held_tok,
            lr: last_lr,
        });
        if held_loss.is_finite() && held_loss < best_held {
            best_held = held_loss;
            meta.best_held = best_held;
            let p = PathBuf::from(format!("{}_best.bin", out_prefix.display()));
            if let Err(e) = params.save(&cfg, &tok, &p) {
                eprintln!("save best failed: {e}");
                return 1;
            }
        }
        let prog = EpochProgress {
            step_no,
            next_epoch: epoch + 1,
            epoch_step_idx: 0,
            epoch_start_step: 0,
            epoch_loss_sum: 0.0,
            epoch_tokens: 0,
            epoch_seq_tokens: 0,
            last_lr,
            epoch_rng: rng.clone(),
        };
        let st = snapshot_state(cfg, &params, &adam, &rng, &meta, &prog);
        if let Err(e) = st.save(&state_file) {
            eprintln!("save state failed: {e}");
            log.line(&format!("[{}] ERROR save state failed: {e}", unix_ms()));
            return 1;
        }
        last_state_save = Instant::now();
        log.line(&format!(
            "[{}] state saved epoch {} step {} (pid {})",
            unix_ms(),
            epoch + 1,
            step_no,
            std::process::id()
        ));
        if stop_epoch > 0 && epoch + 1 >= stop_epoch {
            log.line(&format!("stopped after epoch {} (state saved)", epoch + 1));
            break;
        }
    }
    for w in pool.drain(..) {
        drop(w.job_tx);
        let _ = w.handle.join();
    }
    let wall_s = run_start.elapsed().as_secs_f64();
    // Heldout evaluations are independent of --workers; report
    // them separately so throughput arms compare training time, not eval.
    let train_wall_s = (wall_s - probe_wall).max(1e-9);
    log.line(&format!(
        "run_stats wall_s {:.3} train_wall_s {:.3} eval_wall_s {:.3} steps {} seq_tokens {} target_tokens {} tokens_per_sec {:.1}",
        wall_s,
        train_wall_s,
        probe_wall,
        step_no,
        run_seq_tokens,
        run_target_tokens,
        run_seq_tokens as f64 / train_wall_s
    ));
    if held.is_empty() {
        // No heldout signal to select on: _best mirrors _final so
        // downstream tooling always finds a best checkpoint.
        let best_path = PathBuf::from(format!("{}_best.bin", out_prefix.display()));
        if let Err(e) = params.save(&cfg, &tok, &best_path) {
            eprintln!("save best (empty held) failed: {e}");
            return 1;
        }
    }
    let final_path = PathBuf::from(format!("{}_final.bin", out_prefix.display()));
    let code = match params.save(&cfg, &tok, &final_path) {
        Ok(()) => {
            log.line(&format!(
                "saved {}_final.bin{} (best heldout {:.4})",
                out_prefix.display(),
                if best_held.is_finite() || held.is_empty() {
                    format!(" and {}_best.bin", out_prefix.display())
                } else {
                    String::new()
                },
                best_held
            ));
            0
        }
        Err(e) => {
            eprintln!("{e}");
            log.line(&format!("[{}] ERROR final save failed: {e}", unix_ms()));
            1
        }
    };
    log.line(&format!(
        "[{}] trainer exit pid={} code={code}",
        unix_ms(),
        std::process::id()
    ));
    code
}

#[derive(Debug, Clone)]
struct GenOpts {
    max_tokens: usize,
    temp: f32,
    top_k: usize,
    rep_penalty: f32,
    raw: bool,
    think: bool,
    think_tokens: usize,
}

fn sample_token(
    logits: &[f32],
    opts: &GenOpts,
    generated: &[u32],
    tok: &tokenizer::Tokenizer,
    rng: &mut Rng,
) -> u32 {
    // Repetition penalty (CTRL-style): shrink logits of penalizable
    // content tokens already generated in this segment.
    let mut adj: Vec<f32> = logits.to_vec();
    if opts.rep_penalty != 1.0 && opts.rep_penalty > 0.0 {
        let mut seen: Vec<u32> = Vec::new();
        for &g in generated {
            if !seen.contains(&g) && penalizable(tok, g) {
                seen.push(g);
            }
        }
        for id in seen {
            let l = &mut adj[id as usize];
            if *l > 0.0 {
                *l /= opts.rep_penalty;
            } else {
                *l *= opts.rep_penalty;
            }
        }
    }
    // PAD/BOS/THINK are never trained as targets; never sample them.
    // (EOS stays selectable: it ends the reply. SEP stays: the
    // thinking segment stops on it.)
    for special in [tokenizer::PAD_ID, tokenizer::BOS_ID, tokenizer::THINK_ID] {
        if (special as usize) < adj.len() {
            adj[special as usize] = f32::NEG_INFINITY;
        }
    }
    if opts.temp <= 0.0 {
        let mut best = 0usize;
        for i in 1..adj.len() {
            if adj[i] > adj[best] {
                best = i;
            }
        }
        return best as u32;
    }
    let scaled: Vec<f32> = adj.iter().map(|x| x / opts.temp).collect();
    // Top-k cutoff on scaled logits (0 = off).
    let cutoff = if opts.top_k > 0 && opts.top_k < scaled.len() {
        let mut sorted = scaled.clone();
        sorted.sort_by(|a, b| b.total_cmp(a));
        sorted[opts.top_k - 1]
    } else {
        f32::NEG_INFINITY
    };
    let m = scaled.iter().cloned().fold(f32::NEG_INFINITY, f32::max);
    let weights: Vec<f32> = scaled
        .iter()
        .map(|x| if *x >= cutoff { (x - m).exp() } else { 0.0 })
        .collect();
    let total: f32 = weights.iter().sum();
    let mut r = rng.next_f32() * total;
    for (i, w) in weights.iter().enumerate() {
        r -= w;
        if r <= 0.0 {
            return i as u32;
        }
    }
    (logits.len() - 1) as u32
}

struct GenCtx<'a> {
    params: &'a Params,
    cfg: &'a Config,
    tok: &'a tokenizer::Tokenizer,
    state: &'a mut GenState,
    logits: &'a mut Vec<f32>,
    rng: &'a mut Rng,
}

/// Generation statistics the probe bench reports: without these, an
/// immediate EOS and a SEP loop both decode to an empty string and
/// look identical (decode drops specials).
#[derive(Debug, Clone, Copy)]
struct GenStats {
    answer_tokens: usize,
    answer_specials: usize,
    ended_eos: bool,
}

/// Generate one segment. Returns (tokens, stopped_by_sep, ended_eos).
/// EOS stops without being included; SEP stops (not included) only
/// when stop_at_sep, for the thinking segment boundary.
fn generate_segment(
    ctx: &mut GenCtx<'_>,
    opts: &GenOpts,
    budget: usize,
    stop_at_sep: bool,
) -> (Vec<u32>, bool, bool) {
    let mut generated: Vec<u32> = Vec::new();
    let mut stopped_by_sep = false;
    let mut ended_eos = false;
    for _ in 0..budget {
        let next = sample_token(ctx.logits, opts, &generated, ctx.tok, ctx.rng);
        if next == tokenizer::EOS_ID {
            ended_eos = true;
            break;
        }
        if stop_at_sep && next == tokenizer::SEP_ID {
            stopped_by_sep = true;
            break;
        }
        generated.push(next);
        *ctx.logits = model::step_token(ctx.params, ctx.cfg, next, ctx.state);
    }
    (generated, stopped_by_sep, ended_eos)
}

fn answer_stats(ids: &[u32], ended_eos: bool) -> GenStats {
    let specials = ids
        .iter()
        .filter(|&&id| id == tokenizer::SEP_ID || id == tokenizer::THINK_ID)
        .count();
    GenStats {
        answer_tokens: ids.len(),
        answer_specials: specials,
        ended_eos,
    }
}

/// Full generation for one prompt. Chat mode (default) feeds
/// [bos] prompt [sep] exactly as packed training sequences do.
/// Think mode generates a thinking segment up to the [sep] boundary,
/// feeds that [sep], then generates the answer segment.
fn run_generation(
    params: &Params,
    cfg: &Config,
    tok: &tokenizer::Tokenizer,
    prompt: &str,
    opts: &GenOpts,
    rng: &mut Rng,
) -> (Option<String>, String, GenStats) {
    let mut state = GenState::new(cfg);
    let mut logits = model::step_token(params, cfg, tokenizer::BOS_ID, &mut state);
    for id in tok.encode(prompt) {
        logits = model::step_token(params, cfg, id, &mut state);
    }
    if !opts.raw {
        logits = model::step_token(params, cfg, tokenizer::SEP_ID, &mut state);
    }
    if opts.think && !opts.raw {
        // Feed the <think> marker when this vocab has one, matching
        // the packed layout; older checkpoints fall back to bare SEP.
        if let Some(tid) = tok.think_id() {
            logits = model::step_token(params, cfg, tid, &mut state);
        }
        let (think_ids, _hit_sep, think_eos) = {
            let mut ctx = GenCtx {
                params,
                cfg,
                tok,
                state: &mut state,
                logits: &mut logits,
                rng,
            };
            generate_segment(&mut ctx, opts, opts.think_tokens, true)
        };
        let thinking = tok.decode(&think_ids);
        if think_eos {
            // EOS inside the thinking segment ends the whole reply:
            // the model chose silence, and feeding SEP anyway would
            // pretend an answer phase exists (generation review).
            let stats = answer_stats(&[], true);
            return (Some(thinking), String::new(), stats);
        }
        // Answer phase begins after a [sep] boundary token.
        logits = model::step_token(params, cfg, tokenizer::SEP_ID, &mut state);
        let (answer_ids, _, answer_eos) = {
            let mut ctx = GenCtx {
                params,
                cfg,
                tok,
                state: &mut state,
                logits: &mut logits,
                rng,
            };
            generate_segment(&mut ctx, opts, opts.max_tokens, false)
        };
        let stats = answer_stats(&answer_ids, answer_eos);
        (Some(thinking), tok.decode(&answer_ids), stats)
    } else {
        let (ids, _, ended_eos) = {
            let mut ctx = GenCtx {
                params,
                cfg,
                tok,
                state: &mut state,
                logits: &mut logits,
                rng,
            };
            generate_segment(&mut ctx, opts, opts.max_tokens, false)
        };
        let stats = answer_stats(&ids, ended_eos);
        (None, tok.decode(&ids), stats)
    }
}

fn gen_opts(cli: &Cli) -> Result<GenOpts, String> {
    let temp = if cli.get("greedy").is_some() {
        0.0
    } else {
        cli.num("temp", 0.0f32)?
    };
    Ok(GenOpts {
        max_tokens: cli.num("tokens", 48)?,
        temp,
        top_k: cli.num("top-k", 0usize)?,
        rep_penalty: cli.num("rep-penalty", 1.15f32)?,
        raw: cli.get("raw").is_some(),
        think: cli.get("think").is_some(),
        think_tokens: cli.num("think-tokens", 24)?,
    })
}

fn cmd_gen(cli: &Cli) -> i32 {
    let ckpt = match cli.req("ckpt") {
        Ok(s) => s,
        Err(e) => {
            eprintln!("{e}");
            return 2;
        }
    };
    let prompt = cli.get("prompt").unwrap_or("").to_string();
    let seed: u64 = match cli.num("seed", 7u64) {
        Ok(v) => v,
        Err(e) => {
            eprintln!("{e}");
            return 2;
        }
    };
    let (cfg, params, tok) = match Params::load(Path::new(&ckpt)) {
        Ok(v) => v,
        Err(e) => {
            eprintln!("{e}");
            return 1;
        }
    };
    let opts = match gen_opts(cli) {
        Ok(o) => o,
        Err(e) => {
            eprintln!("{e}");
            return 2;
        }
    };
    let mut rng = Rng::new(seed);
    let (thinking, answer, _stats) = run_generation(&params, &cfg, &tok, &prompt, &opts, &mut rng);
    if let Some(th) = thinking {
        println!("thinking: {th}");
    }
    println!("{answer}");
    0
}

const PROBES: &[&str] = &[
    "hello, how are you today?",
    "thanks, that fixed it.",
    "what is a borrow in rust?",
    "how do I count words with a hash map in std rust?",
    "why does the compiler say cannot assign twice to immutable variable?",
    "show me shadowing a variable.",
    "how do I add two u32 values without wrapping silently on overflow?",
    "what does mut mean in rust?",
    "my program exits with no message. what do I check first?",
    "how do I run two counts at once and collect both answers in threads?",
    "what is a closure in rust?",
    "show parsing a bool and a number from text.",
];

fn cmd_probe(cli: &Cli) -> i32 {
    let ckpt = match cli.req("ckpt") {
        Ok(s) => s,
        Err(e) => {
            eprintln!("{e}");
            return 2;
        }
    };
    let seed: u64 = match cli.num("seed", 11u64) {
        Ok(v) => v,
        Err(e) => {
            eprintln!("{e}");
            return 2;
        }
    };
    let (cfg, params, tok) = match Params::load(Path::new(&ckpt)) {
        Ok(v) => v,
        Err(e) => {
            eprintln!("{e}");
            return 1;
        }
    };
    let opts = match gen_opts(cli) {
        Ok(o) => o,
        Err(e) => {
            eprintln!("{e}");
            return 2;
        }
    };
    // Prompt suite: --file overrides the built-in set (one prompt per
    // line, blank lines and #-comments skipped).
    let prompts: Vec<String> = match cli.get("file") {
        Some(path) => {
            let text = match std::fs::read_to_string(path) {
                Ok(t) => t,
                Err(e) => {
                    eprintln!("cannot read {path}: {e}");
                    return 1;
                }
            };
            let v: Vec<String> = text
                .lines()
                .map(|l| l.trim().trim_start_matches('\u{FEFF}').trim().to_string())
                .filter(|l| !l.is_empty() && !l.starts_with('#'))
                .collect();
            if v.is_empty() {
                eprintln!("probe file {path} has no prompts");
                return 1;
            }
            v
        }
        None => PROBES.iter().map(|s| s.to_string()).collect(),
    };
    let mut report = format!(
        "# probe {} tokens={} temp={} rep_penalty={} prompts={}\n",
        Path::new(&ckpt).display(),
        opts.max_tokens,
        opts.temp,
        opts.rep_penalty,
        prompts.len()
    );
    let mut empty = 0usize;
    for (i, prompt) in prompts.iter().enumerate() {
        let mut rng = Rng::new(seed + i as u64);
        let (thinking, answer, stats) =
            run_generation(&params, &cfg, &tok, prompt, &opts, &mut rng);
        if answer.trim().is_empty() {
            empty += 1;
        }
        report.push_str(&format!("\n## {}\nprompt: {}\n", i + 1, prompt));
        let mut prompt_tokens = tok.encode(prompt).len() + usize::from(!opts.raw);
        if opts.think && !opts.raw && tok.think_id().is_some() {
            prompt_tokens += 1;
        }
        report.push_str(&format!("prompt_tokens: {prompt_tokens}\n"));
        if let Some(th) = thinking {
            report.push_str(&format!("thinking: {th}\n"));
        }
        report.push_str(&format!("assistant: {answer}\n"));
        // Distinguish immediate-EOS empties from SEP loops, which
        // decode identically (specials dropped).
        report.push_str(&format!(
            "tokens: {} specials: {} ended_eos: {}\n",
            stats.answer_tokens, stats.answer_specials, stats.ended_eos
        ));
    }
    report.push_str(&format!(
        "\nempty: {empty}/{} prompts answered with silence\n",
        prompts.len()
    ));
    print!("{report}");
    if let Some(out) = cli.get("out") {
        if let Err(e) = std::fs::write(out, &report) {
            eprintln!("cannot write {out}: {e}");
            return 1;
        }
    }
    0
}

#[derive(Default)]
struct LoopBucket {
    flagged: usize,
    row_counts: BTreeMap<&'static str, usize>,
    hit_counts: BTreeMap<&'static str, usize>,
    samples: BTreeMap<&'static str, Vec<(String, usize, String)>>,
    rows: Vec<(String, String, Vec<String>)>,
}

fn looks_like_test_data(hit: &code_eval::RepetitionHit) -> bool {
    let data_token = |token: &str| {
        token.chars().all(|c| c.is_ascii_digit())
            || token.len() <= 1
            || matches!(token, "true" | "false" | "some" | "none")
    };
    match hit.kind {
        "word-run" => data_token(&hit.sample),
        "word-window" => !hit.sample.is_empty() && hit.sample.split(' ').all(data_token),
        _ => false,
    }
}

impl LoopBucket {
    fn record(&mut self, id: &str, path: &str, hits: &[code_eval::RepetitionHit], top: usize) {
        self.flagged += 1;
        let mut kinds = BTreeSet::new();
        for hit in hits {
            *self.hit_counts.entry(hit.kind).or_insert(0) += 1;
            kinds.insert(hit.kind);
            let list = self.samples.entry(hit.kind).or_default();
            if list.len() < top && !list.iter().any(|(sample, _, _)| sample == &hit.sample) {
                list.push((hit.sample.clone(), hit.count, id.to_string()));
            }
        }
        for kind in kinds {
            *self.row_counts.entry(kind).or_insert(0) += 1;
        }
        self.rows.push((
            id.to_string(),
            path.to_string(),
            hits.iter()
                .map(|h| format!("{}:{}x{}", h.kind, h.count, h.sample.replace('\n', " ")))
                .collect(),
        ));
    }

    fn print_kinds(&self) {
        println!("kind\trows\thits");
        for (kind, hit_count) in &self.hit_counts {
            println!(
                "{kind}\t{}\t{hit_count}",
                self.row_counts.get(kind).copied().unwrap_or(0)
            );
        }
    }

    fn print_samples(&self) {
        for (kind, list) in &self.samples {
            for (sample, count, id) in list {
                println!("{kind}\t{count}\t{id}\t{}", sample.replace('\n', " "));
            }
        }
    }

    fn print_rows(&self) {
        for (id, path, hits) in &self.rows {
            println!("{id}\t{path}\t{}", hits.join(" | "));
        }
    }
}

fn cmd_scan_loops(cli: &Cli) -> i32 {
    let dirs = match cli.req("data") {
        Ok(s) => s,
        Err(e) => {
            eprintln!("{e}");
            return 2;
        }
    };
    let top: usize = match cli.num("top", 10usize) {
        Ok(v) => v,
        Err(e) => {
            eprintln!("{e}");
            return 2;
        }
    };
    let show_code = cli.get("show-code").is_some();
    let mut files: Vec<PathBuf> = Vec::new();
    for dir in dirs.split(',').map(str::trim).filter(|s| !s.is_empty()) {
        let entries = match std::fs::read_dir(dir) {
            Ok(e) => e,
            Err(e) => {
                eprintln!("cannot read {dir}: {e}");
                return 1;
            }
        };
        for entry in entries.flatten() {
            let path = entry.path();
            if path.extension().and_then(|e| e.to_str()) == Some("jsonl") {
                files.push(path);
            }
        }
    }
    files.sort();
    let file_count = files.len();
    let mut rows = 0usize;
    let mut prose = LoopBucket::default();
    let mut code = LoopBucket::default();
    for path in files {
        let text = match std::fs::read_to_string(&path) {
            Ok(t) => t,
            Err(e) => {
                eprintln!("cannot read {}: {e}", path.display());
                return 1;
            }
        };
        for (lineno, line) in text.lines().enumerate() {
            if line.trim().is_empty() {
                continue;
            }
            rows += 1;
            let value = match json::parse(line) {
                Ok(v) => v,
                Err(e) => {
                    eprintln!("{}:{}: bad json: {e}", path.display(), lineno + 1);
                    return 1;
                }
            };
            let id = value
                .get("id")
                .and_then(json::Value::as_str)
                .unwrap_or("<no id>");
            let mut assistant = String::new();
            if let Some(turns) = value.get("turns").and_then(json::Value::as_arr) {
                for turn in turns {
                    if turn.get("role").and_then(json::Value::as_str) == Some("assistant") {
                        if let Some(t) = turn.get("text").and_then(json::Value::as_str) {
                            assistant.push_str(t);
                            assistant.push('\n');
                        }
                    }
                }
            }
            let (prose_text, code_text) = code_eval::split_prose_and_code(&assistant);
            let mut prose_hits = Vec::new();
            let mut code_hits = code_eval::repetition_hits(&code_text);
            for hit in code_eval::repetition_hits(&prose_text) {
                if looks_like_test_data(&hit) {
                    code_hits.push(hit);
                } else {
                    prose_hits.push(hit);
                }
            }
            let path_label = path.display().to_string();
            if !prose_hits.is_empty() {
                prose.record(id, &path_label, &prose_hits, top);
            }
            if !code_hits.is_empty() {
                code.record(id, &path_label, &code_hits, top);
            }
        }
    }
    println!(
        "# scan-loops files={file_count} rows={rows} prose_flagged={} code_test_flagged={}",
        prose.flagged, code.flagged
    );
    println!("# prose summary");
    prose.print_kinds();
    println!("# prose samples");
    prose.print_samples();
    println!("# prose flagged rows");
    prose.print_rows();
    println!("# code/test-data summary");
    code.print_kinds();
    if show_code {
        println!("# code/test-data samples");
        code.print_samples();
        println!("# code/test-data flagged rows");
        code.print_rows();
    } else {
        println!("# code/test-data details omitted; pass --show-code");
    }
    0
}

fn collect_checkpoints(cli: &Cli) -> Result<Vec<(String, PathBuf)>, String> {
    if let Some(ckpt) = cli.get("ckpt") {
        return Ok(vec![(ckpt.replace('\\', "/"), PathBuf::from(ckpt))]);
    }
    let dir = cli
        .get("ckpt-dir")
        .ok_or_else(|| "code-eval needs --ckpt FILE or --ckpt-dir DIR".to_string())?;
    let mut paths: Vec<PathBuf> = Vec::new();
    for entry in
        std::fs::read_dir(dir).map_err(|e| format!("cannot read checkpoint dir {dir}: {e}"))?
    {
        let entry = entry.map_err(|e| format!("read dir {dir}: {e}"))?;
        let cand = entry.path().join("model_best.bin");
        if cand.is_file() {
            paths.push(cand);
        }
    }
    paths.sort();
    if paths.is_empty() {
        return Err(format!("no */model_best.bin checkpoints under {dir}"));
    }
    Ok(paths
        .into_iter()
        .map(|p| (p.display().to_string().replace('\\', "/"), p))
        .collect())
}

struct EvalRows {
    table: Vec<String>,
    detail: Vec<String>,
}

fn eval_one_checkpoint(
    checkpoint: &str,
    path: &Path,
    suite: &code_eval::Suite,
) -> Result<EvalRows, String> {
    let (cfg, params, tok) = Params::load(path)?;
    let opts = GenOpts {
        max_tokens: suite.max_tokens,
        temp: 0.0,
        top_k: 0,
        rep_penalty: 1.0,
        raw: false,
        think: false,
        think_tokens: 0,
    };
    let mut by_cat: BTreeMap<String, code_eval::Counts> = BTreeMap::new();
    let mut total = code_eval::Counts::default();
    let mut detail = Vec::with_capacity(suite.cases.len());
    for (i, case) in suite.cases.iter().enumerate() {
        let mut rng = Rng::new(i as u64);
        let (_, answer, stats) = run_generation(&params, &cfg, &tok, &case.prompt, &opts, &mut rng);
        let stopped_at_cap = !stats.ended_eos && stats.answer_tokens >= suite.max_tokens;
        let empty = answer.trim().is_empty();
        let repetition_loops = code_eval::has_repetition_loop(&answer);
        let outcome =
            code_eval::check_reply(&answer, &case.expected, std::time::Duration::from_secs(2));
        let counts = code_eval::Counts {
            prompts: 1,
            compiled: usize::from(outcome.compiled()),
            correct: usize::from(outcome.correct()),
            empty: usize::from(empty),
            stopped_at_cap: usize::from(stopped_at_cap),
            repetition_loops: usize::from(repetition_loops),
        };
        total.add(&counts);
        by_cat
            .entry(case.category.clone())
            .or_default()
            .add(&counts);
        detail.push(format!(
            "{}\t{checkpoint}\t{}\t{}\t{}\t{}\t{}\t{}\t{}\t{}\t{}",
            suite.version,
            case.id,
            case.category,
            case.variant,
            outcome.label(),
            stats.answer_tokens,
            stats.ended_eos,
            stopped_at_cap,
            empty,
            repetition_loops
        ));
    }
    let mut table = Vec::new();
    let mut push_row = |category: &str, c: &code_eval::Counts| {
        table.push(format!(
            "{}\t{checkpoint}\ttrue\t{}\t{category}\t{}\t{}\t{}\t{}\t{}\t{}",
            suite.version,
            suite.max_tokens,
            c.prompts,
            c.compiled,
            c.correct,
            c.empty,
            c.stopped_at_cap,
            c.repetition_loops
        ));
    };
    push_row("all", &total);
    for (cat, counts) in &by_cat {
        push_row(cat, counts);
    }
    Ok(EvalRows { table, detail })
}

fn cmd_code_eval(cli: &Cli) -> i32 {
    let suite_path = match cli.req("suite") {
        Ok(s) => s,
        Err(e) => {
            eprintln!("{e}");
            return 2;
        }
    };
    let suite = match code_eval::load_suite(Path::new(&suite_path)) {
        Ok(s) => s,
        Err(e) => {
            eprintln!("{e}");
            return 1;
        }
    };
    let checkpoints = match collect_checkpoints(cli) {
        Ok(c) => c,
        Err(e) => {
            eprintln!("{e}");
            return 2;
        }
    };
    let scan_mode = cli.get("ckpt-dir").is_some();
    let header = "suite_version\tcheckpoint\tgreedy\ttoken_cap\tcategory\tprompts\tcompiled\tcorrect\tempty\tstopped_at_cap\trepetition_loops";
    let mut table = vec![header.to_string()];
    let mut detail = vec![
        "suite_version\tcheckpoint\tcase_id\tcategory\tvariant\toutcome\ttokens\tended_eos\tstopped_at_cap\tempty\trepetition_loop".to_string(),
    ];
    let mut loaded = 0usize;
    for (label, path) in &checkpoints {
        match eval_one_checkpoint(label, path, &suite) {
            Ok(rows) => {
                loaded += 1;
                table.extend(rows.table);
                detail.extend(rows.detail);
                eprintln!("evaluated {label}");
            }
            Err(e) if scan_mode => {
                eprintln!("skipping incompatible {label}: {e}");
            }
            Err(e) => {
                eprintln!("cannot evaluate {label}: {e}");
                return 1;
            }
        }
    }
    if loaded == 0 {
        eprintln!("no compatible checkpoints evaluated");
        return 1;
    }
    let text = format!("{}\n", table.join("\n"));
    if let Some(out) = cli.get("out") {
        if let Err(e) = std::fs::write(out, &text) {
            eprintln!("cannot write {out}: {e}");
            return 1;
        }
        println!(
            "wrote {out}: {loaded} checkpoint(s), suite {} ({})",
            suite.version,
            suite.cases.len()
        );
    } else {
        print!("{text}");
    }
    if let Some(path) = cli.get("detail") {
        if let Err(e) = std::fs::write(path, format!("{}\n", detail.join("\n"))) {
            eprintln!("cannot write {path}: {e}");
            return 1;
        }
    }
    0
}

fn cmd_eval(cli: &Cli) -> i32 {
    let ckpt = match cli.req("ckpt") {
        Ok(s) => s,
        Err(e) => {
            eprintln!("{e}");
            return 2;
        }
    };
    let data_s = match cli.req("data") {
        Ok(s) => s,
        Err(e) => {
            eprintln!("{e}");
            return 2;
        }
    };
    let (cfg, params, _tok) = match Params::load(Path::new(&ckpt)) {
        Ok(v) => v,
        Err(e) => {
            eprintln!("{e}");
            return 1;
        }
    };
    let (packed_tok, train, held) = match prepare::load_packed(Path::new(&data_s)) {
        Ok(v) => v,
        Err(e) => {
            eprintln!("{e}");
            return 1;
        }
    };
    if cfg.vocab != packed_tok.len() {
        eprintln!(
            "checkpoint vocab {} != packed tokenizer vocab {}",
            cfg.vocab,
            packed_tok.len()
        );
        return 1;
    }
    let (split_name, examples) = if cli.get("split") == Some("train") {
        ("train", &train)
    } else {
        ("heldout", &held)
    };
    let eval_workers = std::thread::available_parallelism()
        .map(|n| n.get())
        .unwrap_or(1)
        .min(8);
    let (loss, tok_loss) = heldout_losses(&params, &cfg, examples, eval_workers);
    println!(
        "{split_name}_macro_loss={loss:.4} {split_name}_tok_loss={tok_loss:.4} {split_name}_rows={}",
        examples.len()
    );
    if cli.get("breakdown").is_some() {
        print_breakdown(&params, &cfg, examples);
    }
    0
}

/// Per-category loss breakdown: categories parsed from exids
/// (`en_<category>_NNNNNN` / `rs_<category>_NNNNNN`), worst first,
/// then per-domain subtotals. Shows which domain/category is weak.
fn print_breakdown(params: &Params, cfg: &Config, examples: &[PackedExample]) {
    let workers = std::thread::available_parallelism()
        .map(|n| n.get())
        .unwrap_or(1)
        .min(8)
        .clamp(1, examples.len().max(1));
    let chunk = examples.len().div_ceil(workers).max(1);
    let parts: Vec<Vec<(f32, String)>> = std::thread::scope(|scope| {
        let mut handles = Vec::new();
        for grp in examples.chunks(chunk) {
            handles.push(scope.spawn(move || {
                let mut out = Vec::new();
                for ex in grp {
                    let (loss_sum, n) = model::seq_loss(params, cfg, &ex.ids, &ex.mask);
                    if n > 0 {
                        out.push((loss_sum / n as f32, ex.exid.clone()));
                    }
                }
                out
            }));
        }
        handles
            .into_iter()
            .map(|h| h.join().unwrap_or_default())
            .collect()
    });
    let mut groups: std::collections::BTreeMap<(String, String), Vec<f32>> =
        std::collections::BTreeMap::new();
    for part in parts {
        for (loss, exid) in part {
            let (domain, rest) = exid.split_once('_').unwrap_or(("?", exid.as_str()));
            let cat = rest.rsplit_once('_').map(|(c, _)| c).unwrap_or(rest);
            groups
                .entry((domain.to_string(), cat.to_string()))
                .or_default()
                .push(loss);
        }
    }
    let mut rows: Vec<((String, String), f32, usize)> = groups
        .iter()
        .map(|(k, v)| (k.clone(), v.iter().sum::<f32>() / v.len() as f32, v.len()))
        .collect();
    rows.sort_by(|a, b| b.1.total_cmp(&a.1));
    for ((domain, cat), loss, n) in &rows {
        println!("{domain}/{cat} loss={loss:.4} n={n}");
    }
    let mut domains: std::collections::BTreeMap<String, Vec<f32>> =
        std::collections::BTreeMap::new();
    for ((domain, _), losses) in &groups {
        domains
            .entry(domain.clone())
            .or_default()
            .extend(losses.iter().copied());
    }
    for (domain, losses) in &domains {
        let m = losses.iter().sum::<f32>() / losses.len() as f32;
        println!("domain {domain} loss={m:.4} n={}", losses.len());
    }
}

fn cmd_info(cli: &Cli) -> i32 {
    let ckpt = match cli.req("ckpt") {
        Ok(s) => s,
        Err(e) => {
            eprintln!("{e}");
            return 2;
        }
    };
    match Params::load(Path::new(&ckpt)) {
        Ok((cfg, params, tok)) => {
            println!(
                "vocab={} d={} layers={} ffn={} params={} tokens={}",
                cfg.vocab,
                cfg.d,
                cfg.layers,
                cfg.ffn,
                params.count(),
                tok.len()
            );
            0
        }
        Err(e) => {
            eprintln!("{e}");
            1
        }
    }
}

fn main() {
    let args: Vec<String> = std::env::args().skip(1).collect();
    if args.is_empty() || args.iter().any(|a| a == "--help" || a == "-h") {
        print!("{USAGE}");
        std::process::exit(if args.is_empty() { 2 } else { 0 });
    }
    let cli = match parse_args(&args[1..]) {
        Ok(c) => c,
        Err(e) => {
            eprintln!("{e}\n{USAGE}");
            std::process::exit(2);
        }
    };
    let code = match args[0].as_str() {
        "prepare" => cmd_prepare(&cli),
        "freeze-held" => cmd_freeze_held(&cli),
        "code-eval" => cmd_code_eval(&cli),
        "train" => cmd_train(&cli, &args[1..]),
        "watch" => cmd_train_watch(&cli, &args[1..]),
        "gen" => cmd_gen(&cli),
        "probe" => cmd_probe(&cli),
        "scan-loops" => cmd_scan_loops(&cli),
        "eval" => cmd_eval(&cli),
        "info" => cmd_info(&cli),
        other => {
            eprintln!("unknown subcommand {other:?}\n{USAGE}");
            2
        }
    };
    std::process::exit(code);
}

#[cfg(test)]
mod tests {
    use super::{
        check_init_flags, check_resume_flags, filter_supervise_args, filter_watch_args, parse_args,
        parse_epoch_line, parse_fracs, parse_trainer_heartbeat, resolve_state_path,
        run_is_complete, Cli, RunLog,
    };
    use crate::model::{Adam, Config, Params, Rng, TrainState};

    fn cli_of(args: &[&str]) -> Cli {
        let owned: Vec<String> = args.iter().map(|s| s.to_string()).collect();
        match parse_args(&owned) {
            Ok(c) => c,
            Err(e) => panic!("bad test args: {e}"),
        }
    }

    #[test]
    fn init_flags_refuse_shape_mismatch() {
        let cfg = Config {
            vocab: 64,
            d: 96,
            layers: 10,
            ffn: 384,
            loops: 1,
            conv_k: 0,
            ngram_rows: 0,
        };
        let ok = cli_of(&["--init", "x.bin", "--d", "96", "--layers", "10"]);
        assert!(check_init_flags(&ok, &cfg).is_ok());
        let err = match check_init_flags(&cli_of(&["--init", "x.bin", "--d", "128"]), &cfg) {
            Ok(()) => panic!("mismatch must refuse"),
            Err(e) => e,
        };
        assert!(
            err.contains("--d 128 disagrees with the --init checkpoint (96)"),
            "{err}"
        );
        assert!(
            check_init_flags(&cli_of(&["--init", "x.bin", "--ngram-rows", "192"]), &cfg).is_err()
        );
    }

    #[test]
    fn resume_refuses_disagreeing_best_held() {
        let cfg = Config {
            vocab: 8,
            d: 8,
            layers: 1,
            ffn: 32,
            loops: 1,
            conv_k: 0,
            ngram_rows: 0,
        };
        let st = TrainState {
            params: Params::zeros(&cfg),
            adam: Adam::new(&cfg),
            rng: Rng::new(1),
            cfg,
            step_no: 5,
            next_epoch: 1,
            total_steps: 20,
            warmup: 1,
            best_held: 1.8604,
            lr_peak: 0.003,
            seed: 1,
            bsz: 8,
            epochs: 3,
            max_steps: 0,
            data_tag: 0,
            workers: 8,
            epoch_step_idx: 0,
            epoch_start_step: 0,
            epoch_loss_sum: 0.0,
            epoch_tokens: 0,
            epoch_seq_tokens: 0,
            last_lr: 0.003,
            epoch_rng: Rng::new(1),
        };
        assert!(check_resume_flags(&cli_of(&["--resume", "s.bin", "--bsz", "8"]), &st).is_ok());
        assert!(
            check_resume_flags(&cli_of(&["--resume", "s.bin", "--best-held", "1.5"]), &st).is_err()
        );
        let same = cli_of(&["--resume", "s.bin", "--best-held", "1.8604"]);
        assert!(check_resume_flags(&same, &st).is_ok());
        assert!(check_resume_flags(&cli_of(&["--resume", "s.bin", "--workers", "8"]), &st).is_ok());
        assert!(check_resume_flags(&cli_of(&["--resume", "s.bin", "--workers", "0"]), &st).is_ok());
        assert!(
            check_resume_flags(&cli_of(&["--resume", "s.bin", "--workers", "4"]), &st).is_err()
        );
    }

    #[test]
    fn state_path_defaults_and_supervisor_args() {
        let out = std::path::Path::new("models/runs/v1/model");
        let cli = cli_of(&["--data", "d", "--out", "models/runs/v1/model"]);
        assert_eq!(
            resolve_state_path(&cli, out),
            std::path::PathBuf::from("models/runs/v1/model_state.bin")
        );
        let cli = cli_of(&["--data", "d", "--out", "x", "--resume", "custom.bin"]);
        assert_eq!(
            resolve_state_path(&cli, out),
            std::path::PathBuf::from("custom.bin")
        );
        let cli = cli_of(&[
            "--data",
            "d",
            "--out",
            "x",
            "--state-file",
            "s.bin",
            "--resume",
            "r.bin",
        ]);
        assert_eq!(
            resolve_state_path(&cli, out),
            std::path::PathBuf::from("s.bin")
        );
        let args: Vec<String> = [
            "--data",
            "models/runs/v24",
            "--out",
            "models/runs/v24/model",
            "--workers",
            "14",
            "--auto-resume",
            "--retry-limit",
            "3",
            "--retry-delay-sec",
            "1.5",
            "--resume",
            "old.bin",
            "--state-file",
            "state.bin",
            "--fresh",
        ]
        .iter()
        .map(|s| s.to_string())
        .collect();
        let filtered = filter_supervise_args(&args);
        assert_eq!(
            filtered,
            vec![
                "--data",
                "models/runs/v24",
                "--out",
                "models/runs/v24/model",
                "--workers",
                "14"
            ]
        );
    }

    #[test]
    fn watch_args_strip_watcher_flags_and_auto_resume() {
        let args: Vec<String> = [
            "--data",
            "models/runs/v24",
            "--out",
            "models/runs/v24/model",
            "--workers",
            "14",
            "--auto-resume",
            "--watch-sec",
            "5",
            "--watch-retry-limit",
            "3",
            "--retry-limit",
            "2",
        ]
        .iter()
        .map(|s| s.to_string())
        .collect();
        let filtered = filter_watch_args(&args);
        assert_eq!(
            filtered,
            vec![
                "--data",
                "models/runs/v24",
                "--out",
                "models/runs/v24/model",
                "--workers",
                "14",
                "--retry-limit",
                "2"
            ]
        );
    }

    #[test]
    fn complete_requires_final_checkpoint() {
        let cfg = Config {
            vocab: 8,
            d: 8,
            layers: 1,
            ffn: 32,
            loops: 1,
            conv_k: 0,
            ngram_rows: 0,
        };
        let mut st = TrainState {
            params: Params::zeros(&cfg),
            adam: Adam::new(&cfg),
            rng: Rng::new(1),
            cfg,
            step_no: 5,
            next_epoch: 1,
            total_steps: 20,
            warmup: 1,
            best_held: 1.8604,
            lr_peak: 0.003,
            seed: 1,
            bsz: 8,
            epochs: 3,
            max_steps: 0,
            data_tag: 0,
            workers: 8,
            epoch_step_idx: 0,
            epoch_start_step: 0,
            epoch_loss_sum: 0.0,
            epoch_tokens: 0,
            epoch_seq_tokens: 0,
            last_lr: 0.003,
            epoch_rng: Rng::new(1),
        };
        let dir = std::env::temp_dir().join(format!("tiny-model-watch-{}", std::process::id()));
        std::fs::create_dir_all(&dir).expect("dir");
        let final_path = dir.join("model_final.bin");
        st.next_epoch = st.epochs;
        assert!(!run_is_complete(&st, &final_path));
        std::fs::write(&final_path, b"x").expect("write final");
        assert!(run_is_complete(&st, &final_path));
        st.next_epoch = 1;
        assert!(!run_is_complete(&st, &final_path));
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn parses_epoch_log_stats() {
        let line = "epoch 7 train_loss 1.2345 heldout_macro 2.3456 heldout_tok 1.5678 lr 0.002500";
        let stats = parse_epoch_line(line).expect("epoch line");
        assert_eq!(stats.epoch, 7);
        assert!((stats.train_loss - 1.2345).abs() < 1e-6);
        assert!((stats.heldout_macro - 2.3456).abs() < 1e-6);
        assert!((stats.heldout_tok - 1.5678).abs() < 1e-6);
        assert!((stats.lr - 0.0025).abs() < 1e-9);
        assert!(parse_epoch_line("heartbeat trainer pid=1").is_none());
    }

    #[test]
    fn parses_trainer_heartbeat_live_stats() {
        let line = "heartbeat trainer pid=1 epoch 7/48 step 100/200 cursor 5 epoch_loss 1.3600 last_batch_loss 1.2500 interval_loss 1.3300 last_train_loss 1.3859 last_heldout_macro 1.9843 last_heldout_tok 1.4176 last_lr 0.002930 best_held 1.9843 lr 0.002906 epoch_tokens 10 epoch_seq_tokens 20";
        let live = parse_trainer_heartbeat(line).expect("trainer heartbeat");
        assert!((live.epoch_loss - 1.36).abs() < 1e-6);
        assert!((live.last_batch_loss - 1.25).abs() < 1e-6);
        assert!((live.interval_loss - 1.33).abs() < 1e-6);
        assert!((live.lr - 0.002906).abs() < 1e-9);
        assert!(parse_trainer_heartbeat("epoch 7 train_loss 1.2").is_none());
    }

    #[test]
    fn parse_fracs_sorts_and_keeps_valid_values() {
        let got = match parse_fracs("0.75,0.1,0.5,0.25,1") {
            Ok(v) => v,
            Err(e) => panic!("valid fractions rejected: {e}"),
        };
        assert_eq!(got.len(), 5);
        assert!((got[0] - 0.1).abs() < 1e-6);
        assert!((got[1] - 0.25).abs() < 1e-6);
        assert!((got[4] - 1.0).abs() < 1e-6);
    }

    #[test]
    fn run_log_tees_lines_to_file() {
        let dir = std::env::temp_dir().join(format!("tiny-model-log-{}", std::process::id()));
        std::fs::create_dir_all(&dir).expect("dir");
        let path = dir.join("run.log");
        let mut log = RunLog::open(&path, false);
        log.line("epoch 1 train_loss 0.5000");
        log.line("run_stats wall_s 1.000");
        let text = std::fs::read_to_string(&path).expect("read log");
        assert!(text.contains("epoch 1 train_loss 0.5000"));
        assert!(text.contains("run_stats wall_s 1.000"));
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn parse_fracs_rejects_bad_values() {
        assert!(parse_fracs("0").is_err());
        assert!(parse_fracs("1.1").is_err());
        assert!(parse_fracs("abc").is_err());
        assert!(parse_fracs("").is_err());
    }

    #[test]
    fn test_data_hits_are_separated_from_prose() {
        let data = crate::code_eval::RepetitionHit {
            kind: "word-window",
            sample: "true false true".to_string(),
            count: 2,
        };
        let prose = crate::code_eval::RepetitionHit {
            kind: "word-window",
            sample: "the answer is odd".to_string(),
            count: 2,
        };
        assert!(super::looks_like_test_data(&data));
        assert!(!super::looks_like_test_data(&prose));
    }
}
