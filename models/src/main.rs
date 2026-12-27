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
use std::collections::{BTreeMap, HashMap};
use std::io::Write;
use std::path::{Path, PathBuf};
use std::time::Instant;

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
  model gen --ckpt FILE --prompt TEXT [--tokens N] [--temp F] [--seed N]
            [--raw] [--think] [--think-tokens N] [--greedy] [--top-k N]
            [--rep-penalty F]
  model probe --ckpt FILE [--file prompts.txt] [--tokens N] [--temp F]
              [--seed N] [--out FILE]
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
                "raw" | "think" | "greedy" | "thinking-target" | "breakdown" | "freeze-held"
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

fn cmd_train(cli: &Cli) -> i32 {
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
    let log_path = match cli.get("log") {
        Some(p) => PathBuf::from(p),
        None => PathBuf::from(format!("{}.log", out_prefix.display())),
    };
    let mut log = RunLog::open(&log_path, cli.get("resume").is_some());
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
    let workers: usize = if workers_flag > 0 {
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
    let state_file: Option<PathBuf> = cli.get("state-file").map(PathBuf::from);

    let (tok, train, held) = match prepare::load_packed(Path::new(&data_s)) {
        Ok(v) => v,
        Err(e) => {
            eprintln!("{e}");
            return 1;
        }
    };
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
    let resume_path: Option<String> = cli.get("resume").map(|s| s.to_string());
    if resume_path.is_some() && init_ckpt.is_some() {
        eprintln!("--resume and --init cannot be combined");
        return 2;
    }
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
                if let Err(e) = check_resume_flags(cli, &st) {
                    eprintln!("{e}");
                    return 2;
                }
                if st.next_epoch >= st.epochs || st.step_no >= st.total_steps {
                    eprintln!(
                        "--resume state has nothing left to train: epoch {} of {}, step {} of {}",
                        st.next_epoch, st.epochs, st.step_no, st.total_steps
                    );
                    return 2;
                }
                log.line(&format!(
                    "resume from {path}: epoch {} step {} d {} layers {} best_held {:.4}",
                    st.next_epoch, st.step_no, st.cfg.d, st.cfg.layers, st.best_held
                ));
                Some(st)
            }
            Err(e) => {
                eprintln!("cannot load --resume {path}: {e}");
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
    let mut run_seq_tokens = 0usize;
    let mut run_target_tokens = 0usize;
    let mut probe_wall = 0.0f64;
    let run_start = Instant::now();

    for epoch in start_epoch..epochs {
        if step_no >= total_steps {
            break;
        }
        let mut order: Vec<usize> = (0..train.len()).collect();
        rng.shuffle(&mut order);
        // Length bucketing for the parallel batch path. Sequence lengths
        // are very skewed (median ~105, p99 ~577 tokens), so a batch of
        // 8 split one example per worker waits for its longest member
        // and leaves roughly half the workers idle. Sorting within
        // modest blocks of the shuffled order makes batches
        // length-homogeneous; shuffling the batches afterwards keeps
        // step order random. Step count, batch size, merge order and LR
        // schedule are unchanged.
        let bucket = bsz.saturating_mul(64);
        for block in order.chunks_mut(bucket) {
            block.sort_by_key(|&idx| train[idx].ids.len());
        }
        let mut starts: Vec<usize> = (0..order.len()).step_by(bsz).collect();
        rng.shuffle(&mut starts);
        let epoch_start_step = step_no;
        let epoch_steps = starts
            .len()
            .min(total_steps.saturating_sub(epoch_start_step));
        let frac_steps: Vec<usize> = fracs
            .iter()
            .map(|&f| ((epoch_steps as f32) * f).ceil() as usize)
            .collect();
        let mut next_frac = 0usize;
        let emit_points = !fracs.is_empty() && !held.is_empty();
        let (mut epoch_loss, mut epoch_tokens, mut epoch_seq_tokens) = (0.0f32, 0usize, 0usize);
        for &start in &starts {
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
            if workers <= 1 {
                for &idx in chunk {
                    let ex = &train[idx];
                    let n = target_count(&ex.mask);
                    if n == 0 {
                        continue;
                    }
                    let (ls, cnt) =
                        model::loss_and_grads(&params, &cfg, &ex.ids, &ex.mask, &mut *grads, inv_n);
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
                    epoch_loss += res.loss_sum;
                    epoch_tokens += res.cnt;
                    epoch_seq_tokens += res.seq_tokens;
                }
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
                continue;
            }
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
        if held_loss.is_finite() && held_loss < best_held {
            best_held = held_loss;
            let p = PathBuf::from(format!("{}_best.bin", out_prefix.display()));
            if let Err(e) = params.save(&cfg, &tok, &p) {
                eprintln!("save best failed: {e}");
                return 1;
            }
        }
        if let Some(p) = &state_file {
            let st = model::TrainState {
                cfg,
                params: (*params).clone(),
                adam: Adam {
                    m: adam.m.clone(),
                    v: adam.v.clone(),
                    t: adam.t,
                },
                rng: rng.clone(),
                step_no,
                next_epoch: epoch + 1,
                total_steps,
                warmup,
                best_held,
                lr_peak: lr_peak_run,
                seed: state_seed,
                bsz,
                epochs,
                max_steps,
            };
            if let Err(e) = st.save(p) {
                eprintln!("save state failed: {e}");
                return 1;
            }
        }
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
    match params.save(&cfg, &tok, &final_path) {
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
            1
        }
    }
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
        "train" => cmd_train(&cli),
        "gen" => cmd_gen(&cli),
        "probe" => cmd_probe(&cli),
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
    use super::{check_init_flags, check_resume_flags, parse_args, parse_fracs, Cli, RunLog};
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
        };
        assert!(check_resume_flags(&cli_of(&["--resume", "s.bin", "--bsz", "8"]), &st).is_ok());
        assert!(
            check_resume_flags(&cli_of(&["--resume", "s.bin", "--best-held", "1.5"]), &st).is_err()
        );
        let same = cli_of(&["--resume", "s.bin", "--best-held", "1.8604"]);
        assert!(check_resume_flags(&same, &st).is_ok());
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
}
