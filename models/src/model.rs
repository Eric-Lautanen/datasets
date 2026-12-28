//! Gated DeltaNet dense model (std only): forward, manual backprop,
//! AdamW, checkpoint IO. One head per layer with a d×d fast-weight
//! state, scalar sigmoid decay/beta gates, L2-normalized q/k, tied
//! embedding/head, RMSNorm residuals, dense silu FFN. Conventions
//! follow DBllm's shipped gated DeltaNet (train/src/deltanet.rs):
//! decayed state predicts, delta error updates, output reads the
//! updated state. No short convolution in v1 (documented divergence).

use crate::tokenizer::Tokenizer;
use std::io::Write;

// ---------------------------------------------------------------- rng

#[derive(Debug, Clone)]
pub struct Rng {
    state: u64,
    spare: Option<f32>,
}

impl Rng {
    pub fn new(seed: u64) -> Rng {
        Rng {
            state: seed ^ 0x9E37_79B9_7F4A_7C15,
            spare: None,
        }
    }
    pub fn next_u64(&mut self) -> u64 {
        // splitmix64
        self.state = self.state.wrapping_add(0x9E37_79B9_7F4A_7C15);
        let mut z = self.state;
        z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        z ^ (z >> 31)
    }
    pub fn next_f32(&mut self) -> f32 {
        // uniform in (0,1)
        let v = (self.next_u64() >> 40) as f32 / (1u64 << 24) as f32;
        v.max(f32::MIN_POSITIVE)
    }
    pub fn normal(&mut self) -> f32 {
        if let Some(s) = self.spare.take() {
            return s;
        }
        let u1 = self.next_f32();
        let u2 = self.next_f32();
        let r = (-2.0f32 * u1.ln()).sqrt();
        let theta = 2.0 * std::f32::consts::PI * u2;
        self.spare = Some(r * theta.sin());
        r * theta.cos()
    }
    pub fn shuffle(&mut self, xs: &mut [usize]) {
        for i in (1..xs.len()).rev() {
            let j = (self.next_u64() % (i as u64 + 1)) as usize;
            xs.swap(i, j);
        }
    }
    /// Snapshot the generator so a resumed run continues the same
    /// shuffle stream.
    pub fn state(&self) -> (u64, Option<f32>) {
        (self.state, self.spare)
    }
    /// Restore a snapshot taken with `state`.
    pub fn set_state(&mut self, state: u64, spare: Option<f32>) {
        self.state = state;
        self.spare = spare;
    }
}

// ---------------------------------------------------------------- config/params

#[derive(Debug, Clone, Copy)]
pub struct Config {
    pub vocab: usize,
    pub d: usize,
    pub layers: usize,
    pub ffn: usize,
    /// Number of shared-weight passes over the layer block. 1 is the
    /// original gated DeltaNet; 2 is the looped-depth arm (B9). The
    /// layer weights are reused, so loops add compute, not parameters.
    pub loops: usize,
    /// Causal convolution width on the residual stream before each layer.
    /// 0 disables it; 4 is the B1 arm (Qwen4-style short conv). Weights are
    /// a fixed uniform average, so the arm adds no parameters.
    pub conv_k: usize,
    /// Rows in the hashed bigram lookup table. 0 disables it; 192 is the
    /// B7 arm, which keeps the parameter increase under 2%.
    pub ngram_rows: usize,
}

#[derive(Debug, Clone)]
pub struct LayerParams {
    pub wq: Vec<f32>,
    pub wk: Vec<f32>,
    pub wv: Vec<f32>,
    pub wo: Vec<f32>,
    pub wb: Vec<f32>,
    pub wa: Vec<f32>,
    pub bb: f32,
    pub ba: f32,
    pub n1: Vec<f32>,
    pub w1: Vec<f32>,
    pub w2: Vec<f32>,
    pub n2: Vec<f32>,
}

#[derive(Debug, Clone)]
pub struct Params {
    pub emb: Vec<f32>,
    pub ngram: Vec<f32>,
    pub layers: Vec<LayerParams>,
    pub final_norm: Vec<f32>,
}

fn fill(rng: &mut Rng, v: &mut [f32], sigma: f32) {
    for x in v.iter_mut() {
        *x = rng.normal() * sigma;
    }
}

impl Params {
    pub fn zeros(cfg: &Config) -> Params {
        let d = cfg.d;
        Params {
            emb: vec![0.0; cfg.vocab * d],
            ngram: vec![0.0; cfg.ngram_rows * d],
            layers: (0..cfg.layers)
                .map(|_| LayerParams {
                    wq: vec![0.0; d * d],
                    wk: vec![0.0; d * d],
                    wv: vec![0.0; d * d],
                    wo: vec![0.0; d * d],
                    wb: vec![0.0; d],
                    wa: vec![0.0; d],
                    bb: 0.0,
                    ba: 0.0,
                    n1: vec![0.0; d],
                    w1: vec![0.0; d * cfg.ffn],
                    w2: vec![0.0; cfg.ffn * d],
                    n2: vec![0.0; d],
                })
                .collect(),
            final_norm: vec![0.0; d],
        }
    }

    pub fn init(cfg: &Config, rng: &mut Rng) -> Params {
        let d = cfg.d as f32;
        let mut p = Params::zeros(cfg);
        fill(rng, &mut p.emb, 0.02);
        fill(rng, &mut p.ngram, 0.02);
        let s_attn = 1.0 / d.sqrt();
        let s_ffn1 = (2.0 / (cfg.d + cfg.ffn) as f32).sqrt();
        let s_ffn2 = (2.0 / (cfg.ffn + cfg.d) as f32).sqrt();
        for l in &mut p.layers {
            fill(rng, &mut l.wq, s_attn);
            fill(rng, &mut l.wk, s_attn);
            fill(rng, &mut l.wv, s_attn);
            fill(rng, &mut l.wo, s_attn);
            l.bb = 0.0; // beta = 0.5
            l.ba = 2.0; // alpha = sigmoid(2) ~ 0.88 retention at init
            for g in l.n1.iter_mut() {
                *g = 1.0;
            }
            for g in l.n2.iter_mut() {
                *g = 1.0;
            }
            fill(rng, &mut l.w1, s_ffn1);
            fill(rng, &mut l.w2, s_ffn2);
        }
        for g in p.final_norm.iter_mut() {
            *g = 1.0;
        }
        p
    }

    pub fn count(&self) -> usize {
        let mut n = self.emb.len() + self.ngram.len() + self.final_norm.len();
        for l in &self.layers {
            n += l.wq.len()
                + l.wk.len()
                + l.wv.len()
                + l.wo.len()
                + l.wb.len()
                + l.wa.len()
                + 2
                + l.n1.len()
                + l.w1.len()
                + l.w2.len()
                + l.n2.len();
        }
        n
    }

    pub fn save(
        &self,
        cfg: &Config,
        tok: &Tokenizer,
        path: &std::path::Path,
    ) -> Result<(), String> {
        let mut buf: Vec<u8> = Vec::new();
        buf.extend_from_slice(b"TMDL4\0");
        for v in [
            cfg.vocab,
            cfg.d,
            cfg.layers,
            cfg.ffn,
            cfg.loops,
            cfg.conv_k,
            cfg.ngram_rows,
        ] {
            buf.extend_from_slice(&(v as u32).to_le_bytes());
        }
        buf.extend_from_slice(&(tok.vocab.len() as u32).to_le_bytes());
        for t in &tok.vocab {
            buf.extend_from_slice(&(t.len() as u32).to_le_bytes());
            buf.extend_from_slice(t.as_bytes());
        }
        self.write_f32s(&mut buf);
        // Atomic save: write a sibling temp file, then rename over
        // the destination, so a crash mid-write can never corrupt a
        // previously good checkpoint.
        let tmp = path.with_extension("tmp");
        std::fs::write(&tmp, buf).map_err(|e| format!("cannot write {}: {e}", tmp.display()))?;
        std::fs::rename(&tmp, path)
            .map_err(|e| format!("cannot rename {} to {}: {e}", tmp.display(), path.display()))
    }

    pub fn load(path: &std::path::Path) -> Result<(Config, Params, Tokenizer), String> {
        let data =
            std::fs::read(path).map_err(|e| format!("cannot read {}: {e}", path.display()))?;
        let mut pos = 0usize;
        let take = |pos: &mut usize, n: usize| -> Result<&[u8], String> {
            let end = pos.checked_add(n).ok_or("checkpoint overflow")?;
            let s = data
                .get(*pos..end)
                .ok_or_else(|| "checkpoint truncated".to_string())?;
            *pos = end;
            Ok(s)
        };
        let magic = take(&mut pos, 6)?;
        if magic != b"TMDL1\0" && magic != b"TMDL2\0" && magic != b"TMDL3\0" && magic != b"TMDL4\0"
        {
            return Err("checkpoint bad magic".into());
        }
        let mut u32s = [0usize; 4];
        for v in u32s.iter_mut() {
            let b = take(&mut pos, 4)?;
            *v = u32::from_le_bytes([b[0], b[1], b[2], b[3]]) as usize;
        }
        let loops = if magic == b"TMDL2\0" || magic == b"TMDL3\0" || magic == b"TMDL4\0" {
            let b = take(&mut pos, 4)?;
            u32::from_le_bytes([b[0], b[1], b[2], b[3]]) as usize
        } else {
            1
        };
        if loops == 0 || loops > 8 {
            return Err(format!("checkpoint loop count {loops} is implausible"));
        }
        let conv_k = if magic == b"TMDL3\0" || magic == b"TMDL4\0" {
            let b = take(&mut pos, 4)?;
            u32::from_le_bytes([b[0], b[1], b[2], b[3]]) as usize
        } else {
            0
        };
        if conv_k > 8 {
            return Err(format!("checkpoint conv width {conv_k} is implausible"));
        }
        let ngram_rows = if magic == b"TMDL4\0" {
            let b = take(&mut pos, 4)?;
            u32::from_le_bytes([b[0], b[1], b[2], b[3]]) as usize
        } else {
            0
        };
        if ngram_rows > 4096 {
            return Err(format!("checkpoint ngram rows {ngram_rows} is implausible"));
        }
        let cfg = Config {
            vocab: u32s[0],
            d: u32s[1],
            layers: u32s[2],
            ffn: u32s[3],
            loops,
            conv_k,
            ngram_rows,
        };
        let ntok = u32::from_le_bytes(take(&mut pos, 4)?.try_into().unwrap()) as usize;
        // Bound the header count before trusting it for allocation:
        // a corrupt ntok must fail here, not try to reserve gigabytes.
        if ntok > 1_000_000 {
            return Err(format!("checkpoint vocab count {ntok} is implausible"));
        }
        let mut vocab = Vec::with_capacity(ntok);
        for _ in 0..ntok {
            let len = u32::from_le_bytes(take(&mut pos, 4)?.try_into().unwrap()) as usize;
            let s = std::str::from_utf8(take(&mut pos, len)?)
                .map_err(|_| "checkpoint token not utf8".to_string())?;
            vocab.push(s.to_string());
        }
        if cfg.vocab != vocab.len() {
            return Err(format!(
                "checkpoint header vocab {} != tokenizer size {}",
                cfg.vocab,
                vocab.len()
            ));
        }
        let params = Params::read_f32s(&cfg, &data, &mut pos)?;
        if pos != data.len() {
            return Err("checkpoint has trailing bytes".into());
        }
        let tok = Tokenizer::from_vocab(vocab);
        if tok.is_empty() {
            return Err("checkpoint tokenizer is empty".into());
        }
        Ok((cfg, params, tok))
    }
}

/// Append one float slice as little-endian f32.
fn push_f32s(v: &[f32], buf: &mut Vec<u8>) {
    for x in v {
        buf.extend_from_slice(&x.to_le_bytes());
    }
}

fn state_take<'a>(data: &'a [u8], pos: &mut usize, n: usize) -> Result<&'a [u8], String> {
    let end = pos.checked_add(n).ok_or("state overflow")?;
    let s = data
        .get(*pos..end)
        .ok_or_else(|| "state truncated".to_string())?;
    *pos = end;
    Ok(s)
}

fn state_u32(data: &[u8], pos: &mut usize) -> Result<u32, String> {
    let b = state_take(data, pos, 4)?;
    Ok(u32::from_le_bytes([b[0], b[1], b[2], b[3]]))
}

fn state_u64(data: &[u8], pos: &mut usize) -> Result<u64, String> {
    let b = state_take(data, pos, 8)?;
    Ok(u64::from_le_bytes([
        b[0], b[1], b[2], b[3], b[4], b[5], b[6], b[7],
    ]))
}

fn state_f32(data: &[u8], pos: &mut usize) -> Result<f32, String> {
    let b = state_take(data, pos, 4)?;
    Ok(f32::from_le_bytes([b[0], b[1], b[2], b[3]]))
}

/// True when every parameter float is finite (load rejects NaN/inf).
fn params_finite(p: &Params) -> bool {
    let ok = |s: &[f32]| s.iter().all(|x| x.is_finite());
    ok(&p.emb)
        && ok(&p.ngram)
        && ok(&p.final_norm)
        && p.layers.iter().all(|l| {
            ok(&l.wq)
                && ok(&l.wk)
                && ok(&l.wv)
                && ok(&l.wo)
                && ok(&l.wb)
                && ok(&l.wa)
                && l.bb.is_finite()
                && l.ba.is_finite()
                && ok(&l.n1)
                && ok(&l.w1)
                && ok(&l.w2)
                && ok(&l.n2)
        })
}

impl Params {
    /// Append every parameter as little-endian f32 in the fixed order
    /// used by the resume state file: emb, ngram, then each layer's
    /// tensors in declaration order, then final_norm.
    pub fn write_f32s(&self, buf: &mut Vec<u8>) {
        push_f32s(&self.emb, buf);
        push_f32s(&self.ngram, buf);
        for l in &self.layers {
            push_f32s(&l.wq, buf);
            push_f32s(&l.wk, buf);
            push_f32s(&l.wv, buf);
            push_f32s(&l.wo, buf);
            push_f32s(&l.wb, buf);
            push_f32s(&l.wa, buf);
            buf.extend_from_slice(&l.bb.to_le_bytes());
            buf.extend_from_slice(&l.ba.to_le_bytes());
            push_f32s(&l.n1, buf);
            push_f32s(&l.w1, buf);
            push_f32s(&l.w2, buf);
            push_f32s(&l.n2, buf);
        }
        push_f32s(&self.final_norm, buf);
    }

    /// Read one parameter set written by `write_f32s`, advancing `pos`.
    pub fn read_f32s(cfg: &Config, data: &[u8], pos: &mut usize) -> Result<Params, String> {
        let read = |pos: &mut usize, n: usize| -> Result<Vec<f32>, String> {
            let bytes = n.checked_mul(4).ok_or("state overflow")?;
            let b = state_take(data, pos, bytes)?;
            let mut v = Vec::with_capacity(n);
            for c in b.as_chunks::<4>().0 {
                v.push(f32::from_le_bytes(*c));
            }
            Ok(v)
        };
        let d = cfg.d;
        let emb = read(pos, cfg.vocab * d)?;
        let ngram = read(pos, cfg.ngram_rows * d)?;
        let mut layers = Vec::with_capacity(cfg.layers);
        for _ in 0..cfg.layers {
            let wq = read(pos, d * d)?;
            let wk = read(pos, d * d)?;
            let wv = read(pos, d * d)?;
            let wo = read(pos, d * d)?;
            let wb = read(pos, d)?;
            let wa = read(pos, d)?;
            let bb = state_f32(data, pos)?;
            let ba = state_f32(data, pos)?;
            let n1 = read(pos, d)?;
            let w1 = read(pos, d * cfg.ffn)?;
            let w2 = read(pos, cfg.ffn * d)?;
            let n2 = read(pos, d)?;
            layers.push(LayerParams {
                wq,
                wk,
                wv,
                wo,
                wb,
                wa,
                bb,
                ba,
                n1,
                w1,
                w2,
                n2,
            });
        }
        let final_norm = read(pos, d)?;
        Ok(Params {
            emb,
            ngram,
            layers,
            final_norm,
        })
    }
}

/// Complete trainer state saved after each epoch (and periodically
/// mid-epoch), so a run can stop and resume later on the same
/// schedule: weights, Adam moments and step counter, RNG position,
/// schedule position, best heldout, and the mid-epoch cursor (shuffle
/// RNG snapshot, start index and running epoch accumulators).
/// File layout (little-endian): magic "TRST2\0" ("TRST1\0" still loads),
/// 7 u32 config words (vocab, d, layers, ffn, loops, conv_k, ngram_rows),
/// 9 u64 meta words (adam_t, step_no, next_epoch, total_steps, warmup,
/// seed, bsz, epochs, max_steps), f32 lr_peak, f32 best_held, u64 rng
/// state, u8 spare-present flag, f32 spare, then the TRST2 extension:
/// u64 data_tag, u64 workers, u64 epoch_step_idx, u64 epoch_start_step,
/// f32 epoch_loss_sum, u64 epoch_tokens, u64 epoch_seq_tokens, f32
/// last_lr, u64 epoch_rng state, u8 epoch_rng spare flag, f32 epoch_rng
/// spare; then the f32 parameter, Adam m and Adam v arrays in
/// `Params::write_f32s` order.
pub struct TrainState {
    pub cfg: Config,
    pub params: Params,
    pub adam: Adam,
    pub rng: Rng,
    pub step_no: usize,
    pub next_epoch: usize,
    pub total_steps: usize,
    pub warmup: usize,
    pub best_held: f32,
    pub lr_peak: f32,
    pub seed: u64,
    pub bsz: usize,
    pub epochs: usize,
    pub max_steps: usize,
    /// Fingerprint of the packed dataset this state was trained on;
    /// 0 means "unknown" (a TRST1 state written before this check).
    pub data_tag: u64,
    /// Worker count that produced this state; 0 means unknown (TRST1).
    pub workers: usize,
    /// Number of batch starts already consumed in `next_epoch` (mid-epoch
    /// checkpoint); 0 at an epoch boundary.
    pub epoch_step_idx: usize,
    pub epoch_start_step: usize,
    pub epoch_loss_sum: f32,
    pub epoch_tokens: usize,
    pub epoch_seq_tokens: usize,
    pub last_lr: f32,
    /// RNG snapshot taken before the current epoch's shuffles, so a
    /// mid-epoch resume rebuilds the identical order/starts plan.
    pub epoch_rng: Rng,
}

impl TrainState {
    pub fn save(&self, path: &std::path::Path) -> Result<(), String> {
        let cfg = &self.cfg;
        let mut buf: Vec<u8> = Vec::new();
        buf.extend_from_slice(b"TRST2\0");
        for v in [
            cfg.vocab,
            cfg.d,
            cfg.layers,
            cfg.ffn,
            cfg.loops,
            cfg.conv_k,
            cfg.ngram_rows,
        ] {
            buf.extend_from_slice(&(v as u32).to_le_bytes());
        }
        buf.extend_from_slice(&(self.adam.t as u64).to_le_bytes());
        buf.extend_from_slice(&(self.step_no as u64).to_le_bytes());
        buf.extend_from_slice(&(self.next_epoch as u64).to_le_bytes());
        buf.extend_from_slice(&(self.total_steps as u64).to_le_bytes());
        buf.extend_from_slice(&(self.warmup as u64).to_le_bytes());
        buf.extend_from_slice(&self.seed.to_le_bytes());
        buf.extend_from_slice(&(self.bsz as u64).to_le_bytes());
        buf.extend_from_slice(&(self.epochs as u64).to_le_bytes());
        buf.extend_from_slice(&(self.max_steps as u64).to_le_bytes());
        buf.extend_from_slice(&self.lr_peak.to_le_bytes());
        buf.extend_from_slice(&self.best_held.to_le_bytes());
        let (rng_state, rng_spare) = self.rng.state();
        buf.extend_from_slice(&rng_state.to_le_bytes());
        buf.push(u8::from(rng_spare.is_some()));
        buf.extend_from_slice(&rng_spare.unwrap_or(0.0).to_le_bytes());
        buf.extend_from_slice(&self.data_tag.to_le_bytes());
        buf.extend_from_slice(&(self.workers as u64).to_le_bytes());
        buf.extend_from_slice(&(self.epoch_step_idx as u64).to_le_bytes());
        buf.extend_from_slice(&(self.epoch_start_step as u64).to_le_bytes());
        buf.extend_from_slice(&self.epoch_loss_sum.to_le_bytes());
        buf.extend_from_slice(&(self.epoch_tokens as u64).to_le_bytes());
        buf.extend_from_slice(&(self.epoch_seq_tokens as u64).to_le_bytes());
        buf.extend_from_slice(&self.last_lr.to_le_bytes());
        let (epoch_rng_state, epoch_rng_spare) = self.epoch_rng.state();
        buf.extend_from_slice(&epoch_rng_state.to_le_bytes());
        buf.push(u8::from(epoch_rng_spare.is_some()));
        buf.extend_from_slice(&epoch_rng_spare.unwrap_or(0.0).to_le_bytes());
        self.params.write_f32s(&mut buf);
        self.adam.m.write_f32s(&mut buf);
        self.adam.v.write_f32s(&mut buf);
        // Atomic save: write and fsync a sibling temp file, then rename
        // over the destination, so a crash mid-write cannot corrupt a
        // good state. Retry the rename briefly: on Windows a scanner or
        // indexer can hold the destination open for a moment.
        let mut tmp_os = path.as_os_str().to_os_string();
        tmp_os.push(".tmp");
        let tmp = std::path::PathBuf::from(tmp_os);
        if let Some(parent) = path.parent() {
            if !parent.as_os_str().is_empty() {
                std::fs::create_dir_all(parent)
                    .map_err(|e| format!("cannot create {}: {e}", parent.display()))?;
            }
        }
        {
            let mut f = std::fs::File::create(&tmp)
                .map_err(|e| format!("cannot write {}: {e}", tmp.display()))?;
            f.write_all(&buf)
                .map_err(|e| format!("cannot write {}: {e}", tmp.display()))?;
            f.sync_all()
                .map_err(|e| format!("cannot sync {}: {e}", tmp.display()))?;
        }
        let mut last_err = String::new();
        for attempt in 0..5u64 {
            match std::fs::rename(&tmp, path) {
                Ok(()) => return Ok(()),
                Err(e) => {
                    last_err =
                        format!("cannot rename {} to {}: {e}", tmp.display(), path.display());
                    if attempt < 4 {
                        std::thread::sleep(std::time::Duration::from_millis(50 * (attempt + 1)));
                    }
                }
            }
        }
        Err(last_err)
    }

    pub fn load(path: &std::path::Path) -> Result<TrainState, String> {
        let data =
            std::fs::read(path).map_err(|e| format!("cannot read {}: {e}", path.display()))?;
        let mut pos = 0usize;
        let magic = state_take(&data, &mut pos, 6)?;
        let version = if magic == b"TRST1\0" {
            1
        } else if magic == b"TRST2\0" {
            2
        } else {
            return Err("state bad magic".into());
        };
        let mut words = [0usize; 7];
        for w in words.iter_mut() {
            *w = state_u32(&data, &mut pos)? as usize;
        }
        let cfg = Config {
            vocab: words[0],
            d: words[1],
            layers: words[2],
            ffn: words[3],
            loops: words[4],
            conv_k: words[5],
            ngram_rows: words[6],
        };
        if cfg.vocab == 0
            || cfg.vocab > 1_000_000
            || cfg.d == 0
            || cfg.d > 4096
            || cfg.layers == 0
            || cfg.layers > 64
            || cfg.ffn == 0
            || cfg.ffn > 16384
            || cfg.loops == 0
            || cfg.loops > 8
            || cfg.conv_k > 8
            || cfg.ngram_rows > 4096
        {
            return Err("state config is implausible".into());
        }
        let mut meta = [0u64; 9];
        for m in meta.iter_mut() {
            *m = state_u64(&data, &mut pos)?;
        }
        let lr_peak = state_f32(&data, &mut pos)?;
        let best_held = state_f32(&data, &mut pos)?;
        let rng_state = state_u64(&data, &mut pos)?;
        let spare_flag = state_take(&data, &mut pos, 1)?[0];
        let spare_val = state_f32(&data, &mut pos)?;
        if spare_flag > 1 {
            return Err("state rng spare flag is invalid".into());
        }
        if spare_flag == 1 && !spare_val.is_finite() {
            return Err("state rng spare value is not finite".into());
        }
        let rng_spare = if spare_flag == 1 {
            Some(spare_val)
        } else {
            None
        };
        if meta[7] == 0
            || meta[6] == 0
            || meta[2] > meta[7]
            || meta[1] > meta[3]
            || meta[4] > meta[3]
        {
            return Err(format!(
                "state schedule is out of range: step {} of {}, next_epoch {} of {}, warmup {}, bsz {}",
                meta[1], meta[3], meta[2], meta[7], meta[4], meta[6]
            ));
        }
        if !lr_peak.is_finite() || lr_peak <= 0.0 || best_held.is_nan() {
            return Err("state lr_peak or best_held is not a valid number".into());
        }
        let mut rng = Rng::new(0);
        rng.set_state(rng_state, rng_spare);
        let (
            data_tag,
            workers,
            epoch_step_idx,
            epoch_start_step,
            epoch_loss_sum,
            epoch_tokens,
            epoch_seq_tokens,
            last_lr,
            epoch_rng,
        ) = if version >= 2 {
            let data_tag = state_u64(&data, &mut pos)?;
            let workers = state_u64(&data, &mut pos)? as usize;
            let epoch_step_idx = state_u64(&data, &mut pos)? as usize;
            let epoch_start_step = state_u64(&data, &mut pos)? as usize;
            let epoch_loss_sum = state_f32(&data, &mut pos)?;
            let epoch_tokens = state_u64(&data, &mut pos)? as usize;
            let epoch_seq_tokens = state_u64(&data, &mut pos)? as usize;
            let last_lr = state_f32(&data, &mut pos)?;
            let er_state = state_u64(&data, &mut pos)?;
            let er_flag = state_take(&data, &mut pos, 1)?[0];
            let er_spare = state_f32(&data, &mut pos)?;
            if er_flag > 1 {
                return Err("state epoch rng spare flag is invalid".into());
            }
            if er_flag == 1 && !er_spare.is_finite() {
                return Err("state epoch rng spare value is not finite".into());
            }
            let mut er = Rng::new(0);
            er.set_state(er_state, if er_flag == 1 { Some(er_spare) } else { None });
            (
                data_tag,
                workers,
                epoch_step_idx,
                epoch_start_step,
                epoch_loss_sum,
                epoch_tokens,
                epoch_seq_tokens,
                last_lr,
                er,
            )
        } else {
            (0, 0, 0, 0, 0.0, 0, 0, lr_peak, rng.clone())
        };
        if workers > 4096 {
            return Err("state worker count is implausible".into());
        }
        if epoch_step_idx > meta[1] as usize || epoch_start_step > meta[1] as usize {
            return Err("state epoch cursor is out of range".into());
        }
        if epoch_step_idx > 0 && meta[2] as usize >= meta[7] as usize {
            return Err("state has a mid-epoch cursor on a completed epoch".into());
        }
        if epoch_step_idx > 0 && meta[1] >= meta[3] {
            return Err("state has a mid-epoch cursor on an exhausted step budget".into());
        }
        if !epoch_loss_sum.is_finite() || !last_lr.is_finite() || last_lr < 0.0 {
            return Err("state epoch accumulators are not valid numbers".into());
        }
        let params = Params::read_f32s(&cfg, &data, &mut pos)?;
        let m = Params::read_f32s(&cfg, &data, &mut pos)?;
        let v = Params::read_f32s(&cfg, &data, &mut pos)?;
        if pos != data.len() {
            return Err("state has trailing bytes".into());
        }
        if !params_finite(&params) || !params_finite(&m) || !params_finite(&v) {
            return Err("state has a non-finite parameter or optimizer value".into());
        }
        Ok(TrainState {
            cfg,
            params,
            adam: Adam {
                m,
                v,
                t: meta[0] as usize,
            },
            rng,
            step_no: meta[1] as usize,
            next_epoch: meta[2] as usize,
            total_steps: meta[3] as usize,
            warmup: meta[4] as usize,
            seed: meta[5],
            bsz: meta[6] as usize,
            epochs: meta[7] as usize,
            max_steps: meta[8] as usize,
            best_held,
            lr_peak,
            data_tag,
            workers,
            epoch_step_idx,
            epoch_start_step,
            epoch_loss_sum,
            epoch_tokens,
            epoch_seq_tokens,
            last_lr,
            epoch_rng,
        })
    }
}

// ---------------------------------------------------------------- math helpers

/// Exact parameter count for a shape including an optional n-gram table (mirrors `Params::count`).
pub fn param_count_with_ngram(vocab: usize, d: usize, layers: usize, ngram_rows: usize) -> usize {
    let ffn = d * 4;
    let per_layer = 4 * d * d + 2 * d + 2 + d + d * ffn + ffn * d + d;
    vocab * d + ngram_rows * d + layers * per_layer + d
}

/// Dynamic shape sizing (DBllm `shape_for_corpus` pattern): pick
/// width/depth so params ≈ one-pass tokens / 20 (Chinchilla), searching a
/// small deterministic grid. Epochs are repeats of the same tokens, so
/// they buy fitting, not capacity, and are deliberately not counted here.
/// `fix_d`/`fix_layers` pin one dimension when the user supplied it.
/// Among shapes within 10% of the target, prefer the deepest one: a
/// single-head DeltaNet gets more sequential steps and a smaller d*d
/// state per token (d96 L8 over d128 L4 for near-equal params).
/// Returns (d, layers, params).
pub fn dynamic_shape(
    vocab: usize,
    train_tokens: usize,
    epochs_requested: usize,
    fix_d: Option<usize>,
    fix_layers: Option<usize>,
) -> (usize, usize, usize) {
    dynamic_shape_with_ngram(vocab, train_tokens, epochs_requested, fix_d, fix_layers, 0)
}

/// Same as `dynamic_shape`, accounting for an optional `ngram_rows * d` table.
pub fn dynamic_shape_with_ngram(
    vocab: usize,
    train_tokens: usize,
    _epochs_requested: usize,
    fix_d: Option<usize>,
    fix_layers: Option<usize>,
    ngram_rows: usize,
) -> (usize, usize, usize) {
    let target = (train_tokens / 20).max(4096);
    let ds: Vec<usize> = match fix_d {
        Some(f) => vec![f],
        None => vec![16, 24, 32, 48, 64, 96, 128, 192, 256, 320, 384, 512],
    };
    // Depth floor 3 for free search: v6's L1 pick (pure param-count
    // closeness) collapsed conditioning - depth earns its params.
    let ls: Vec<usize> = match fix_layers {
        Some(f) => vec![f],
        None => vec![3, 4, 6, 8, 10, 12],
    };
    let mut candidates: Vec<(usize, usize, usize)> = Vec::new();
    for &d in &ds {
        for &layers in &ls {
            candidates.push((
                d,
                layers,
                param_count_with_ngram(vocab, d, layers, ngram_rows),
            ));
        }
    }
    let window = target / 10;
    let near: Vec<(usize, usize, usize)> = candidates
        .iter()
        .copied()
        .filter(|&(_, _, p)| p.abs_diff(target) <= window)
        .collect();
    if near.is_empty() {
        let mut best = candidates[0];
        for &c in &candidates[1..] {
            if c.2.abs_diff(target) < best.2.abs_diff(target) {
                best = c;
            }
        }
        return best;
    }
    near.into_iter()
        .max_by_key(|&(d, layers, params)| {
            (
                layers,
                std::cmp::Reverse(params.abs_diff(target)),
                std::cmp::Reverse(d),
            )
        })
        .expect("near set is non-empty")
}

pub fn sigmoid(x: f32) -> f32 {
    1.0 / (1.0 + (-x).exp())
}

fn silu(x: f32) -> f32 {
    x * sigmoid(x)
}

fn silu_grad(x: f32) -> f32 {
    let s = sigmoid(x);
    s * (1.0 + x * (1.0 - s))
}

/// y[j] = sum_i x[i] * W[i*d_out + j], W row-major [d_in][d_out].
fn matvec_into(x: &[f32], w: &[f32], d_in: usize, d_out: usize, y: &mut [f32]) {
    y.fill(0.0);
    for i in 0..d_in {
        let xi = x[i];
        let row = &w[i * d_out..(i + 1) * d_out];
        for (yj, rj) in y.iter_mut().zip(row.iter()) {
            *yj += xi * rj;
        }
    }
}

/// Tokens per tile in the batched matmul helpers. A 32-column weight
/// block for the wide FFN matrices (384 rows at d=96) is 48 KB, too big
/// for L1, so processing 8 tokens per pass reuses each block 8 times
/// before it is evicted instead of reloading it every token. 8 rather
/// than 16: a 16x32 y tile needs 32 zmm registers on its own and spills
/// y back to L1 on every i step; 8 rows fit beside wrow and the xi
/// broadcast, and the halved dyt working set in matmul_t_into (16 KB at
/// d_out=512) leaves L1 headroom.
const TILE_T: usize = 8;

/// Batched y[t, j] = sum_i x[t, i] * W[i, j] over a whole sequence.
fn matmul_into(x: &[f32], w: &[f32], t_len: usize, d_in: usize, d_out: usize, y: &mut [f32]) {
    const JB: usize = 32;
    for jb in (0..d_out).step_by(JB) {
        let jlen = JB.min(d_out - jb);
        for t0 in (0..t_len).step_by(TILE_T) {
            let nt = TILE_T.min(t_len - t0);
            for tt in 0..nt {
                let t = t0 + tt;
                y[t * d_out + jb..t * d_out + jb + jlen].fill(0.0);
            }
            for i in 0..d_in {
                let wrow = &w[i * d_out + jb..i * d_out + jb + jlen];
                for tt in 0..nt {
                    let t = t0 + tt;
                    let xi = x[t * d_in + i];
                    let yrow = &mut y[t * d_out + jb..t * d_out + jb + jlen];
                    for (yj, wj) in yrow.iter_mut().zip(wrow.iter()) {
                        *yj += xi * wj;
                    }
                }
            }
        }
    }
}

/// Batched gradient wrt x: dx[t, i] = sum_j dy[t, j] * W[i, j].
fn matmul_t_into(dy: &[f32], w: &[f32], t_len: usize, d_in: usize, d_out: usize, dx: &mut [f32]) {
    for t0 in (0..t_len).step_by(TILE_T) {
        let nt = TILE_T.min(t_len - t0);
        for i in 0..d_in {
            let wrow = &w[i * d_out..(i + 1) * d_out];
            for tt in 0..nt {
                let t = t0 + tt;
                let dyt = &dy[t * d_out..(t + 1) * d_out];
                dx[t * d_in + i] = dot(dyt, wrow);
            }
        }
    }
}

/// Batched outer product: dW[i, j] += sum_t x[t, i] * dy[t, j].
fn outer_accum_batch(
    dw: &mut [f32],
    x: &[f32],
    dy: &[f32],
    t_len: usize,
    d_in: usize,
    d_out: usize,
) {
    const JB: usize = 32;
    for jb in (0..d_out).step_by(JB) {
        let jlen = JB.min(d_out - jb);
        for t0 in (0..t_len).step_by(TILE_T) {
            let nt = TILE_T.min(t_len - t0);
            for i in 0..d_in {
                let drow = &mut dw[i * d_out + jb..i * d_out + jb + jlen];
                for tt in 0..nt {
                    let t = t0 + tt;
                    let xi = x[t * d_in + i];
                    let dyt = &dy[t * d_out + jb..t * d_out + jb + jlen];
                    for (dd, yj) in drow.iter_mut().zip(dyt.iter()) {
                        *dd += xi * yj;
                    }
                }
            }
        }
    }
}

fn dot(a: &[f32], b: &[f32]) -> f32 {
    const L: usize = 16;
    let n = a.len().min(b.len());
    let (a, b) = (&a[..n], &b[..n]);
    let mut acc = [0.0f32; L];
    let (ca, ra) = a.as_chunks::<L>();
    let (cb, rb) = b.as_chunks::<L>();
    for (x, y) in ca.iter().zip(cb.iter()) {
        for k in 0..L {
            acc[k] += x[k] * y[k];
        }
    }
    let mut s: f32 = acc.iter().sum();
    for (x, y) in ra.iter().zip(rb.iter()) {
        s += x * y;
    }
    s
}

/// FNV-1a hash of the previous two token ids into the n-gram table.
fn ngram_row(prev1: u32, prev2: u32, rows: usize) -> usize {
    let mut h = 0xcbf2_9ce4_8422_2325u64;
    for word in [prev1, prev2] {
        for b in word.to_le_bytes() {
            h ^= b as u64;
            h = h.wrapping_mul(0x0100_0000_01b3);
        }
    }
    (h % rows as u64) as usize
}

/// Reverse the fixed k-tap causal average: token t fed conv outputs at
/// t..t+k-1, so its gradient is the mean of those output gradients.
fn conv_backward_into(dh: &mut [f32], k: usize, d: usize, t_len: usize, tmp: &mut [f32]) {
    let inv_k = 1.0 / k as f32;
    let tmp = &mut tmp[..t_len * d];
    tmp.fill(0.0);
    for t in 0..t_len {
        for m in 0..k {
            let src = t + m;
            if src < t_len {
                for j in 0..d {
                    tmp[t * d + j] += dh[src * d + j] * inv_k;
                }
            }
        }
    }
    dh.copy_from_slice(tmp);
}

const EPS: f32 = 1e-5;

/// Writes xhat = x * rstd into `out`; returns rstd.
fn rms_hat_into(x: &[f32], out: &mut [f32]) -> f32 {
    let d = x.len() as f32;
    let ms = dot(x, x) / d;
    let rstd = 1.0 / (ms + EPS).sqrt();
    for (o, v) in out.iter_mut().zip(x.iter()) {
        *o = v * rstd;
    }
    rstd
}

/// y = gain * xhat. Backward: dx written to `out` (via `dxhat`
/// scratch), dgain accumulates.
fn rms_backward_into(
    dxn: &[f32],
    xhat: &[f32],
    rstd: f32,
    gain: &[f32],
    dgain: &mut [f32],
    dxhat: &mut [f32],
    out: &mut [f32],
) {
    let d = xhat.len();
    for i in 0..d {
        dxhat[i] = dxn[i] * gain[i];
        dgain[i] += dxn[i] * xhat[i];
    }
    let mean: f32 = dot(&dxhat[..d], xhat) / d as f32;
    for i in 0..d {
        out[i] = rstd * (dxhat[i] - xhat[i] * mean);
    }
}

/// L2 normalize: writes xhat into `out`; returns r = sqrt(sum x^2 + eps).
fn l2hat_into(x: &[f32], out: &mut [f32]) -> f32 {
    let r = (dot(x, x) + EPS).sqrt();
    for (o, v) in out.iter_mut().zip(x.iter()) {
        *o = v / r;
    }
    r
}

fn l2_backward_into(dhat: &[f32], hat: &[f32], r: f32, out: &mut [f32]) {
    let c = dot(dhat, hat);
    for i in 0..hat.len() {
        out[i] = (dhat[i] - hat[i] * c) / r;
    }
}

/// L2 normalize in place; returns r = sqrt(sum x^2 + eps).
fn l2_normalize_in_place(x: &mut [f32]) -> f32 {
    let r = (dot(x, x) + EPS).sqrt();
    for v in x.iter_mut() {
        *v /= r;
    }
    r
}

// ---------------------------------------------------------------- caches

/// Tokens between stored fast-weight state checkpoints. Backward rebuilds
/// each chunk from its checkpoint instead of keeping d*d floats per token
/// (64 KB per token per layer at d=128, larger than L2).
const STATE_CKPT_K: usize = 16;

#[derive(Debug, Clone, Default)]
struct LayerCache {
    t_len: usize,
    x1hat: Vec<f32>,
    xn1: Vec<f32>,
    rstd1: Vec<f32>,
    x2hat: Vec<f32>,
    xn2: Vec<f32>,
    rstd2: Vec<f32>,
    qhat: Vec<f32>,
    khat: Vec<f32>,
    rq: Vec<f32>,
    rk: Vec<f32>,
    v: Vec<f32>,
    beta: Vec<f32>,
    alpha: Vec<f32>,
    o: Vec<f32>,
    state_ckpts: Vec<f32>,
    err: Vec<f32>,
    ffn_a: Vec<f32>,
}

impl LayerCache {
    /// Reuse a worker's buffers: every slot is overwritten by the
    /// forward pass, so no re-zeroing (and no page-fault churn).
    fn resize_for(&mut self, t_len: usize, d: usize, ffn: usize) {
        self.t_len = t_len;
        let td = t_len * d;
        for (v, n) in [
            (&mut self.x1hat, td),
            (&mut self.xn1, td),
            (&mut self.rstd1, t_len),
            (&mut self.x2hat, td),
            (&mut self.xn2, td),
            (&mut self.rstd2, t_len),
            (&mut self.qhat, td),
            (&mut self.khat, td),
            (&mut self.rq, t_len),
            (&mut self.rk, t_len),
            (&mut self.v, td),
            (&mut self.beta, t_len),
            (&mut self.alpha, t_len),
            (&mut self.o, td),
            (&mut self.err, td),
            (&mut self.ffn_a, t_len * ffn),
        ] {
            v.resize(n, 0.0);
        }
        self.state_ckpts
            .resize(t_len.div_ceil(STATE_CKPT_K) * d * d, 0.0);
    }
}

/// Process-wide pool of sequence workspaces: any thread (training
/// workers, heldout/eval threads, probe threads) takes one for the
/// duration of a sequence and returns it. Buffers stay grown to the
/// longest sequence seen, so an eval thread spawning next to the idle
/// training workers reuses their workspaces instead of allocating a
/// second full set.
static WORK_POOL: std::sync::Mutex<Vec<SeqWork>> = std::sync::Mutex::new(Vec::new());

thread_local! {
    static SCRATCH_POOL: std::cell::RefCell<Vec<Scratch>> =
        const { std::cell::RefCell::new(Vec::new()) };
}

/// Target tokens per tied-head block: the embedding table is read and
/// its gradient updated once per block instead of once per token.
const HEAD_BLOCK: usize = 16;

/// Per-token temporaries, pooled per worker thread so the hot loop
/// allocates nothing. Every field is overwritten before it is read;
/// `resize_for` only guarantees capacity/shape.
#[derive(Debug, Default)]
struct Scratch {
    xhat: Vec<f32>,
    xn: Vec<f32>,
    q: Vec<f32>,
    k: Vec<f32>,
    v: Vec<f32>,
    qhat: Vec<f32>,
    khat: Vec<f32>,
    pred: Vec<f32>,
    err: Vec<f32>,
    o: Vec<f32>,
    attn: Vec<f32>,
    h1: Vec<f32>,
    x2hat: Vec<f32>,
    xn2: Vec<f32>,
    a: Vec<f32>,
    act: Vec<f32>,
    f: Vec<f32>,
    gk: Vec<f32>,
    ge: Vec<f32>,
    derr_t: Vec<f32>,
    dqhat: Vec<f32>,
    dkhat: Vec<f32>,
    dxhat: Vec<f32>,
    dh_norm: Vec<f32>,
    dstate: Vec<f32>,
    ck_state: Vec<f32>,
    row: Vec<f32>,
}

impl Scratch {
    fn take(cfg: &Config) -> Scratch {
        let mut s = SCRATCH_POOL
            .with(|p| p.borrow_mut().pop())
            .unwrap_or_default();
        s.resize_for(cfg);
        s
    }
    fn put(self) {
        SCRATCH_POOL.with(|p| p.borrow_mut().push(self));
    }
    fn resize_for(&mut self, cfg: &Config) {
        let d = cfg.d;
        for v in [
            &mut self.xhat,
            &mut self.xn,
            &mut self.q,
            &mut self.k,
            &mut self.v,
            &mut self.qhat,
            &mut self.khat,
            &mut self.pred,
            &mut self.err,
            &mut self.o,
            &mut self.attn,
            &mut self.h1,
            &mut self.x2hat,
            &mut self.xn2,
            &mut self.f,
            &mut self.gk,
            &mut self.ge,
            &mut self.derr_t,
            &mut self.dqhat,
            &mut self.dkhat,
            &mut self.dxhat,
            &mut self.dh_norm,
        ] {
            v.resize(d, 0.0);
        }
        for v in [&mut self.a, &mut self.act] {
            v.resize(cfg.ffn, 0.0);
        }
        self.dstate.resize(d * d, 0.0);
        self.ck_state.resize(d * d, 0.0);
        self.row.resize(cfg.vocab, 0.0);
    }
}

/// One sequence's full working set, pooled per worker thread: residual
/// stream buffers, backward grads, per-layer caches, layer-major states,
/// the per-chunk replay buffer, and scratch. One `take`/`put` per
/// sequence replaces all per-token and per-sequence allocations.
#[derive(Debug, Default)]
struct SeqWork {
    h_a: Vec<f32>,
    h_b: Vec<f32>,
    h_src: Vec<f32>,
    h1: Vec<f32>,
    attn: Vec<f32>,
    act: Vec<f32>,
    xn_final: Vec<f32>,
    xhat_final: Vec<f32>,
    rstd_final: Vec<f32>,
    dh: Vec<f32>,
    dxn_final: Vec<f32>,
    da: Vec<f32>,
    dxn2: Vec<f32>,
    dxn1: Vec<f32>,
    dx1: Vec<f32>,
    do_vec: Vec<f32>,
    dq: Vec<f32>,
    dk: Vec<f32>,
    derr: Vec<f32>,
    dh1: Vec<f32>,
    chunk_states: Vec<f32>,
    states: Vec<Vec<f32>>,
    caches: Vec<LayerCache>,
    scratch: Scratch,
    targets: Vec<usize>,
    head_xn: Vec<f32>,
    head_dxn: Vec<f32>,
    head_logits: Vec<f32>,
    head_dlog: Vec<f32>,
}

impl SeqWork {
    fn take(cfg: &Config) -> SeqWork {
        let mut w = WORK_POOL
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .pop()
            .unwrap_or_default();
        w.scratch.resize_for(cfg);
        let d = cfg.d;
        let total_layers = cfg.layers * cfg.loops;
        w.states.resize_with(total_layers, Vec::new);
        for st in w.states.iter_mut() {
            st.resize(d * d, 0.0);
        }
        w.chunk_states.resize(STATE_CKPT_K * d * d, 0.0);
        w.head_xn.resize(HEAD_BLOCK * d, 0.0);
        w.head_dxn.resize(HEAD_BLOCK * d, 0.0);
        w.head_logits.resize(HEAD_BLOCK * cfg.vocab, 0.0);
        w.head_dlog.resize(HEAD_BLOCK * cfg.vocab, 0.0);
        w
    }
    fn put(self) {
        WORK_POOL
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .push(self);
    }
    fn resize_seq(&mut self, cfg: &Config, t_len: usize) {
        let d = cfg.d;
        let ffn = cfg.ffn;
        let td = t_len * d;
        let tf = t_len * ffn;
        for v in [
            &mut self.h_a,
            &mut self.h_b,
            &mut self.h_src,
            &mut self.h1,
            &mut self.attn,
            &mut self.xn_final,
            &mut self.xhat_final,
            &mut self.dh,
            &mut self.dxn_final,
            &mut self.dxn1,
            &mut self.dx1,
            &mut self.do_vec,
            &mut self.dq,
            &mut self.dk,
            &mut self.derr,
            &mut self.dh1,
            &mut self.dxn2,
        ] {
            v.resize(td, 0.0);
        }
        for v in [&mut self.act, &mut self.da] {
            v.resize(tf, 0.0);
        }
        self.rstd_final.resize(t_len, 0.0);
        let total_layers = cfg.layers * cfg.loops;
        self.caches.truncate(total_layers);
        while self.caches.len() < total_layers {
            self.caches.push(LayerCache::default());
        }
        for c in self.caches.iter_mut() {
            c.resize_for(t_len, d, ffn);
        }
    }
}

// ---------------------------------------------------------------- forward

/// Borrowed inputs/outputs of one layer forward pass.
struct FwdIo<'a> {
    h_in: &'a [f32],
    h_out: &'a mut [f32],
    attn: &'a mut [f32],
    h1: &'a mut [f32],
    act: &'a mut [f32],
    state: &'a mut [f32],
    cache: &'a mut LayerCache,
    s: &'a mut Scratch,
}

/// One layer over the whole sequence, layer-major: the norms, the
/// q/k/v/o projections and the FFN run batched over all tokens; only
/// the fast-weight state recurrence is sequential in t.
fn layer_forward(cfg: &Config, lp: &LayerParams, io: FwdIo<'_>) {
    let FwdIo {
        h_in,
        h_out,
        attn,
        h1,
        act,
        state,
        cache,
        s,
    } = io;
    let d = cfg.d;
    let ffn = cfg.ffn;
    let t_len = cache.t_len;

    for t in 0..t_len {
        let sl = t * d..(t + 1) * d;
        let rstd = rms_hat_into(&h_in[sl.clone()], &mut cache.x1hat[sl.clone()]);
        cache.rstd1[t] = rstd;
        for i in 0..d {
            cache.xn1[t * d + i] = cache.x1hat[t * d + i] * lp.n1[i];
        }
    }
    matmul_into(&cache.xn1, &lp.wq, t_len, d, d, &mut cache.qhat);
    matmul_into(&cache.xn1, &lp.wk, t_len, d, d, &mut cache.khat);
    matmul_into(&cache.xn1, &lp.wv, t_len, d, d, &mut cache.v);
    for t in 0..t_len {
        let sl = t * d..(t + 1) * d;
        cache.rq[t] = l2_normalize_in_place(&mut cache.qhat[sl.clone()]);
        cache.rk[t] = l2_normalize_in_place(&mut cache.khat[sl]);
        let xn1 = &cache.xn1[t * d..(t + 1) * d];
        cache.beta[t] = sigmoid(dot(&lp.wb, xn1) + lp.bb);
        cache.alpha[t] = sigmoid(dot(&lp.wa, xn1) + lp.ba);
    }

    // Sequential delta-rule recurrence; checkpoint S every K tokens so
    // backward can rebuild each chunk instead of storing S per token.
    let ck = STATE_CKPT_K;
    for t in 0..t_len {
        if t % ck == 0 {
            let ci = t / ck;
            cache.state_ckpts[ci * d * d..(ci + 1) * d * d].copy_from_slice(state);
        }
        let sl = t * d..(t + 1) * d;
        let alpha = cache.alpha[t];
        let beta = cache.beta[t];
        s.pred.fill(0.0);
        for i in 0..d {
            let ki = cache.khat[t * d + i];
            let row = &state[i * d..(i + 1) * d];
            for (p, r) in s.pred.iter_mut().zip(row.iter()) {
                *p += ki * r;
            }
        }
        for j in 0..d {
            let e = cache.v[t * d + j] - alpha * s.pred[j];
            s.err[j] = e;
            cache.err[t * d + j] = e;
        }
        let o_row = &mut cache.o[sl];
        o_row.fill(0.0);
        for i in 0..d {
            let f = beta * cache.khat[t * d + i];
            let qi = cache.qhat[t * d + i];
            let row = &mut state[i * d..(i + 1) * d];
            for ((r, e), oj) in row.iter_mut().zip(s.err.iter()).zip(o_row.iter_mut()) {
                let sn = alpha * *r + f * e;
                *r = sn;
                *oj += qi * sn;
            }
        }
    }

    matmul_into(&cache.o, &lp.wo, t_len, d, d, attn);
    for i in 0..t_len * d {
        h1[i] = h_in[i] + attn[i];
    }
    for t in 0..t_len {
        let sl = t * d..(t + 1) * d;
        let rstd = rms_hat_into(&h1[sl.clone()], &mut cache.x2hat[sl.clone()]);
        cache.rstd2[t] = rstd;
        for i in 0..d {
            cache.xn2[t * d + i] = cache.x2hat[t * d + i] * lp.n2[i];
        }
    }
    matmul_into(&cache.xn2, &lp.w1, t_len, d, ffn, &mut cache.ffn_a);
    for (ai, xi) in act.iter_mut().zip(cache.ffn_a.iter()) {
        *ai = silu(*xi);
    }
    matmul_into(act, &lp.w2, t_len, ffn, d, h_out);
    for i in 0..t_len * d {
        h_out[i] += h1[i];
    }
}

/// Tied-head logits for one position: out[j] = dot(emb[j], xn).
fn head_row(params: &Params, d: usize, xn: &[f32], out: &mut [f32]) {
    for (j, o) in out.iter_mut().enumerate() {
        *o = dot(&params.emb[j * d..(j + 1) * d], xn);
    }
}

/// logits[t, j] = dot(xn[t], emb[j]) for a block of target tokens;
/// each embedding row is loaded once for the whole block.
fn head_logits_block(
    emb: &[f32],
    d: usize,
    vocab: usize,
    xn: &[f32],
    b: usize,
    logits: &mut [f32],
) {
    for j in 0..vocab {
        let erow = &emb[j * d..(j + 1) * d];
        for t in 0..b {
            logits[t * vocab + j] = dot(&xn[t * d..(t + 1) * d], erow);
        }
    }
}

/// dxn[t, j] = sum_i dlog[t, i] * emb[i, j] for a block of targets.
fn head_dxn_block(emb: &[f32], d: usize, vocab: usize, dlog: &[f32], b: usize, out: &mut [f32]) {
    const JB: usize = 32;
    for jb in (0..d).step_by(JB) {
        let jlen = JB.min(d - jb);
        for t in 0..b {
            out[t * d + jb..t * d + jb + jlen].fill(0.0);
        }
        for i in 0..vocab {
            let erow = &emb[i * d + jb..i * d + jb + jlen];
            for t in 0..b {
                let di = dlog[t * vocab + i];
                let orow = &mut out[t * d + jb..t * d + jb + jlen];
                for (o, e) in orow.iter_mut().zip(erow.iter()) {
                    *o += di * *e;
                }
            }
        }
    }
}

/// grad_emb[i, j] += sum_t dlog[t, i] * xn[t, j] for a block of targets.
/// Row blocks stay in L1 across the block's tokens. 32 rows at d=128 is
/// 16 KB, under half of a 32 KB L1d, leaving room for dlog and xt.
fn head_emb_grad_block(
    emb_grad: &mut [f32],
    d: usize,
    vocab: usize,
    dlog: &[f32],
    xn: &[f32],
    b: usize,
) {
    const IB: usize = 32;
    for ib in (0..vocab).step_by(IB) {
        let ilen = IB.min(vocab - ib);
        for t in 0..b {
            let dl = &dlog[t * vocab + ib..t * vocab + ib + ilen];
            let xt = &xn[t * d..(t + 1) * d];
            for r in 0..ilen {
                let coef = dl[r];
                let grow = &mut emb_grad[(ib + r) * d..(ib + r + 1) * d];
                for (g, x) in grow.iter_mut().zip(xt.iter()) {
                    *g += coef * x;
                }
            }
        }
    }
}

/// Forward over `tokens`, filling `w` (final-normed rows in `w.xn_final`,
/// layer caches in `w.caches`). States start at zero. Head logits are not
/// materialized here: callers compute one target row at a time so the
/// softmax row stays in cache and non-target positions cost nothing.
fn forward_into(params: &Params, cfg: &Config, tokens: &[u32], w: &mut SeqWork) {
    let t_len = tokens.len();
    let d = cfg.d;
    let total_layers = cfg.layers * cfg.loops;
    w.resize_seq(cfg, t_len);
    for (t, &tok) in tokens.iter().enumerate() {
        let sl = t * d..(t + 1) * d;
        let id = tok as usize;
        w.h_a[sl].copy_from_slice(&params.emb[id * d..(id + 1) * d]);
    }
    if cfg.ngram_rows > 0 {
        for t in 0..t_len {
            let prev1 = if t >= 1 { tokens[t - 1] } else { 0 };
            let prev2 = if t >= 2 { tokens[t - 2] } else { 0 };
            let row = ngram_row(prev1, prev2, cfg.ngram_rows);
            let sl = t * d..(t + 1) * d;
            for (dst, g) in w.h_a[sl]
                .iter_mut()
                .zip(params.ngram[row * d..(row + 1) * d].iter())
            {
                *dst += *g;
            }
        }
    }
    for st in w.states.iter_mut() {
        st.fill(0.0);
    }
    let k = cfg.conv_k;
    let inv_k = if k > 0 { 1.0 / k as f32 } else { 0.0 };
    for l in 0..total_layers {
        let lp = &params.layers[l % cfg.layers];
        if k > 0 {
            for t in 0..t_len {
                let out = &mut w.h_src[t * d..(t + 1) * d];
                out.fill(0.0);
                for m in 0..k.min(t + 1) {
                    let src = &w.h_a[(t - m) * d..(t - m + 1) * d];
                    for (o, x) in out.iter_mut().zip(src.iter()) {
                        *o += x * inv_k;
                    }
                }
            }
            let io = FwdIo {
                h_in: &w.h_src,
                h_out: &mut w.h_b,
                attn: &mut w.attn,
                h1: &mut w.h1,
                act: &mut w.act,
                state: &mut w.states[l],
                cache: &mut w.caches[l],
                s: &mut w.scratch,
            };
            layer_forward(cfg, lp, io);
        } else {
            let io = FwdIo {
                h_in: &w.h_a,
                h_out: &mut w.h_b,
                attn: &mut w.attn,
                h1: &mut w.h1,
                act: &mut w.act,
                state: &mut w.states[l],
                cache: &mut w.caches[l],
                s: &mut w.scratch,
            };
            layer_forward(cfg, lp, io);
        }
        std::mem::swap(&mut w.h_a, &mut w.h_b);
    }
    for t in 0..t_len {
        let sl = t * d..(t + 1) * d;
        let rstd = rms_hat_into(&w.h_a[sl.clone()], &mut w.xhat_final[sl.clone()]);
        w.rstd_final[t] = rstd;
        for i in 0..d {
            w.xn_final[t * d + i] = w.xhat_final[t * d + i] * params.final_norm[i];
        }
    }
}

/// Cross-entropy (sum, count) over masked target positions, no grads.
pub fn seq_loss(params: &Params, cfg: &Config, tokens: &[u32], mask: &[u32]) -> (f32, usize) {
    let d = cfg.d;
    let mut w = SeqWork::take(cfg);
    forward_into(params, cfg, tokens, &mut w);
    let mut sum = 0.0f32;
    let mut n = 0usize;
    for t in 0..tokens.len().saturating_sub(1) {
        if mask[t + 1] == 0 {
            continue;
        }
        head_row(
            params,
            d,
            &w.xn_final[t * d..(t + 1) * d],
            &mut w.scratch.row,
        );
        let row = &w.scratch.row;
        let target = tokens[t + 1] as usize;
        let m = row.iter().cloned().fold(f32::NEG_INFINITY, f32::max);
        let denom: f32 = row.iter().map(|x| (x - m).exp()).sum();
        sum += m + denom.ln() - row[target];
        n += 1;
    }
    w.put();
    (sum, n)
}

// ---------------------------------------------------------------- backward

pub fn zero_grads(cfg: &Config) -> Params {
    let mut g = Params::zeros(cfg);
    // Gains are handled as zero-initialized accumulators (init is ones
    // in Params::init, so a zero Params is a correct grads template
    // apart from bb/ba which are scalars accumulated from zero).
    for l in &mut g.layers {
        l.bb = 0.0;
        l.ba = 0.0;
    }
    g
}

/// Zero every gradient buffer in place so a persistent worker reuses
/// one Params allocation across batches.
pub fn clear_grads(g: &mut Params) {
    g.emb.fill(0.0);
    g.ngram.fill(0.0);
    g.final_norm.fill(0.0);
    for l in &mut g.layers {
        l.wq.fill(0.0);
        l.wk.fill(0.0);
        l.wv.fill(0.0);
        l.wo.fill(0.0);
        l.wb.fill(0.0);
        l.wa.fill(0.0);
        l.n1.fill(0.0);
        l.w1.fill(0.0);
        l.w2.fill(0.0);
        l.n2.fill(0.0);
        l.bb = 0.0;
        l.ba = 0.0;
    }
}

/// One layer backward over the whole sequence. `w.dh` enters as the
/// grad wrt this layer's output and leaves as the grad wrt its input.
fn layer_backward(
    cfg: &Config,
    lp: &LayerParams,
    gp: &mut LayerParams,
    cache: &LayerCache,
    w: &mut SeqWork,
) {
    let d = cfg.d;
    let ffn = cfg.ffn;
    let t_len = cache.t_len;
    let td = t_len * d;

    // ---- FFN branch, batched over tokens.
    for t in 0..t_len {
        let a_pre = &cache.ffn_a[t * ffn..(t + 1) * ffn];
        let act = &mut w.act[t * ffn..(t + 1) * ffn];
        for i in 0..ffn {
            act[i] = silu(a_pre[i]);
        }
    }
    outer_accum_batch(&mut gp.w2, &w.act, &w.dh, t_len, ffn, d);
    matmul_t_into(&w.dh, &lp.w2, t_len, ffn, d, &mut w.da);
    for t in 0..t_len {
        let a_pre = &cache.ffn_a[t * ffn..(t + 1) * ffn];
        let da = &mut w.da[t * ffn..(t + 1) * ffn];
        for i in 0..ffn {
            da[i] *= silu_grad(a_pre[i]);
        }
    }
    outer_accum_batch(&mut gp.w1, &cache.xn2, &w.da, t_len, d, ffn);
    matmul_t_into(&w.da, &lp.w1, t_len, d, ffn, &mut w.dxn2);

    // ---- RMS2 backward -> dh1 = dh2 + norm grad.
    for t in 0..t_len {
        let sl = t * d..(t + 1) * d;
        rms_backward_into(
            &w.dxn2[sl.clone()],
            &cache.x2hat[sl.clone()],
            cache.rstd2[t],
            &lp.n2,
            &mut gp.n2,
            &mut w.scratch.dxhat,
            &mut w.scratch.dh_norm,
        );
        for i in 0..d {
            w.dh1[t * d + i] = w.dh[t * d + i] + w.scratch.dh_norm[i];
        }
    }

    // ---- Attention output projection, batched.
    outer_accum_batch(&mut gp.wo, &cache.o, &w.dh1, t_len, d, d);
    matmul_t_into(&w.dh1, &lp.wo, t_len, d, d, &mut w.do_vec);

    // ---- Delta recurrence backward in chunks. Each chunk rebuilds its
    // S_prev snapshots by replaying the forward update from the stored
    // checkpoint, which keeps memory at d*d floats per K tokens instead
    // of per token.
    w.scratch.dstate.fill(0.0);
    let ck = STATE_CKPT_K;
    let n_chunks = t_len.div_ceil(ck);
    for c in (0..n_chunks).rev() {
        let start = c * ck;
        let end = ((c + 1) * ck).min(t_len);
        w.scratch
            .ck_state
            .copy_from_slice(&cache.state_ckpts[c * d * d..(c + 1) * d * d]);
        for t in start..end {
            let slot = (t - start) * d * d;
            w.chunk_states[slot..slot + d * d].copy_from_slice(&w.scratch.ck_state);
            let sl = t * d..(t + 1) * d;
            let alpha = cache.alpha[t];
            let beta = cache.beta[t];
            let khat = &cache.khat[sl.clone()];
            let state = &mut w.scratch.ck_state;
            let pred = &mut w.scratch.pred;
            pred.fill(0.0);
            for i in 0..d {
                let ki = khat[i];
                let row = &state[i * d..(i + 1) * d];
                for (p, r) in pred.iter_mut().zip(row.iter()) {
                    *p += ki * r;
                }
            }
            let err = &mut w.scratch.err;
            for j in 0..d {
                err[j] = cache.v[t * d + j] - alpha * pred[j];
            }
            for i in 0..d {
                let f = beta * khat[i];
                let row = &mut state[i * d..(i + 1) * d];
                for (r, e) in row.iter_mut().zip(err.iter()) {
                    *r = alpha * *r + f * *e;
                }
            }
        }
        for t in (start..end).rev() {
            let idx = t - start;
            let s_prev = &w.chunk_states[idx * d * d..(idx + 1) * d * d];
            let sl = t * d..(t + 1) * d;
            let qhat = &cache.qhat[sl.clone()];
            let khat = &cache.khat[sl.clone()];
            let err = &cache.err[sl.clone()];
            let do_vec = &w.do_vec[sl.clone()];
            let alpha = cache.alpha[t];
            let beta = cache.beta[t];
            let dqhat = &mut w.scratch.dqhat;
            let gk = &mut w.scratch.gk;
            let ge = &mut w.scratch.ge;
            let derr_t = &mut w.scratch.derr_t;
            let dkhat = &mut w.scratch.dkhat;
            let do_err = dot(do_vec, err);
            gk.fill(0.0);
            let mut gsp = 0.0f32;
            for i in 0..d {
                let srow = &s_prev[i * d..(i + 1) * d];
                let grow = &mut w.scratch.dstate[i * d..(i + 1) * d];
                let (qi, ki) = (qhat[i], khat[i]);
                dqhat[i] = alpha * dot(do_vec, srow) + beta * ki * do_err;
                for (gj, dj) in grow.iter_mut().zip(do_vec.iter()) {
                    *gj += qi * dj;
                }
                for (a, gj) in gk.iter_mut().zip(grow.iter()) {
                    *a += ki * gj;
                }
                ge[i] = dot(grow, err);
                gsp += dot(grow, srow);
            }
            for i in 0..d {
                derr_t[i] = beta * gk[i];
            }
            let dbeta = dot(gk, err);
            let mut sdsum = 0.0f32;
            for i in 0..d {
                let srow = &s_prev[i * d..(i + 1) * d];
                let grow = &mut w.scratch.dstate[i * d..(i + 1) * d];
                let ki = khat[i];
                let sd = dot(srow, derr_t);
                dkhat[i] = beta * ge[i] - alpha * sd;
                sdsum += ki * sd;
                for (gj, ej) in grow.iter_mut().zip(derr_t.iter()) {
                    *gj = alpha * (*gj - ki * ej);
                }
            }
            let dalpha = gsp - sdsum;
            let dzb = dbeta * beta * (1.0 - beta);
            gp.bb += dzb;
            let dza = dalpha * alpha * (1.0 - alpha);
            gp.ba += dza;
            let xn1 = &cache.xn1[sl.clone()];
            let dxn1_t = &mut w.dxn1[sl.clone()];
            for i in 0..d {
                gp.wb[i] += dzb * xn1[i];
                gp.wa[i] += dza * xn1[i];
                dxn1_t[i] = dzb * lp.wb[i] + dza * lp.wa[i];
            }
            l2_backward_into(dqhat, qhat, cache.rq[t], &mut w.dq[sl.clone()]);
            l2_backward_into(dkhat, khat, cache.rk[t], &mut w.dk[sl.clone()]);
            w.derr[sl].copy_from_slice(derr_t);
        }
    }

    // ---- q/k/v projection grads, batched over tokens.
    outer_accum_batch(&mut gp.wq, &cache.xn1, &w.dq, t_len, d, d);
    outer_accum_batch(&mut gp.wk, &cache.xn1, &w.dk, t_len, d, d);
    outer_accum_batch(&mut gp.wv, &cache.xn1, &w.derr, t_len, d, d);
    matmul_t_into(&w.dq, &lp.wq, t_len, d, d, &mut w.dx1);
    for i in 0..td {
        w.dxn1[i] += w.dx1[i];
    }
    matmul_t_into(&w.dk, &lp.wk, t_len, d, d, &mut w.dx1);
    for i in 0..td {
        w.dxn1[i] += w.dx1[i];
    }
    matmul_t_into(&w.derr, &lp.wv, t_len, d, d, &mut w.dx1);
    for i in 0..td {
        w.dxn1[i] += w.dx1[i];
    }

    // ---- RMS1 backward + residual identity (h1 = h + attn).
    for t in 0..t_len {
        let sl = t * d..(t + 1) * d;
        rms_backward_into(
            &w.dxn1[sl.clone()],
            &cache.x1hat[sl.clone()],
            cache.rstd1[t],
            &lp.n1,
            &mut gp.n1,
            &mut w.scratch.dxhat,
            &mut w.scratch.dh_norm,
        );
        for i in 0..d {
            w.dh[t * d + i] = w.scratch.dh_norm[i] + w.dh1[t * d + i];
        }
    }
}

/// Forward+backward for one sequence. Returns (loss_sum, n_targets).
/// Gradients accumulate into `grads`, scaled by `inv_n`, which the
/// caller sets to 1/batch_target_tokens (token-weighted batch loss).
pub fn loss_and_grads(
    params: &Params,
    cfg: &Config,
    tokens: &[u32],
    mask: &[u32],
    grads: &mut Params,
    inv_n: f32,
) -> (f32, usize) {
    let d = cfg.d;
    let t_len = tokens.len();
    let mut w = SeqWork::take(cfg);
    forward_into(params, cfg, tokens, &mut w);

    // Tied head in blocks of target tokens: one fused pass computes the
    // logits block, loss, softmax and dlog, then the embedding gradient
    // and final-norm inputs. The embedding table is read and updated
    // once per block instead of once per target token.
    w.dxn_final.fill(0.0);
    let mut targets = std::mem::take(&mut w.targets);
    targets.clear();
    for t in 0..t_len.saturating_sub(1) {
        if mask[t + 1] == 1 {
            targets.push(t);
        }
    }
    let vocab = cfg.vocab;
    let mut loss_sum = 0.0f32;
    let n = targets.len();
    for block in targets.chunks(HEAD_BLOCK) {
        let b = block.len();
        for (i, &t) in block.iter().enumerate() {
            w.head_xn[i * d..(i + 1) * d].copy_from_slice(&w.xn_final[t * d..(t + 1) * d]);
        }
        head_logits_block(
            &params.emb,
            d,
            vocab,
            &w.head_xn[..b * d],
            b,
            &mut w.head_logits[..b * vocab],
        );
        for (i, &t) in block.iter().enumerate() {
            let row = &w.head_logits[i * vocab..(i + 1) * vocab];
            let target = tokens[t + 1] as usize;
            let m = row.iter().cloned().fold(f32::NEG_INFINITY, f32::max);
            let dlog = &mut w.head_dlog[i * vocab..(i + 1) * vocab];
            let mut denom = 0.0f32;
            for (dj, x) in dlog.iter_mut().zip(row.iter()) {
                let e = (x - m).exp();
                *dj = e;
                denom += e;
            }
            loss_sum += m + denom.ln() - row[target];
            let inv = inv_n / denom;
            for (j, dj) in dlog.iter_mut().enumerate() {
                *dj = (*dj * inv) - if j == target { inv_n } else { 0.0 };
            }
        }
        head_dxn_block(
            &params.emb,
            d,
            vocab,
            &w.head_dlog[..b * vocab],
            b,
            &mut w.head_dxn[..b * d],
        );
        for (i, &t) in block.iter().enumerate() {
            w.dxn_final[t * d..(t + 1) * d].copy_from_slice(&w.head_dxn[i * d..(i + 1) * d]);
        }
        head_emb_grad_block(
            &mut grads.emb,
            d,
            vocab,
            &w.head_dlog[..b * vocab],
            &w.head_xn[..b * d],
            b,
        );
    }
    w.targets = targets;
    if n == 0 {
        w.put();
        return (0.0, 0);
    }
    // Final RMSNorm backward on target positions only: dxn_final is zero
    // elsewhere, so skipping those positions only avoids work and a
    // zero dgain contribution.
    w.dh[..t_len * d].fill(0.0);
    for &t in &w.targets {
        let sl = t * d..(t + 1) * d;
        rms_backward_into(
            &w.dxn_final[sl.clone()],
            &w.xhat_final[sl.clone()],
            w.rstd_final[t],
            &params.final_norm,
            &mut grads.final_norm,
            &mut w.scratch.dxhat,
            &mut w.scratch.dh_norm,
        );
        w.dh[sl].copy_from_slice(&w.scratch.dh_norm);
    }
    // Layer stack backward, last pass first. Shared weights: each pass
    // has its own cache and accumulates into the same gradients.
    let caches = std::mem::take(&mut w.caches);
    for l in (0..cfg.layers * cfg.loops).rev() {
        layer_backward(
            cfg,
            &params.layers[l % cfg.layers],
            &mut grads.layers[l % cfg.layers],
            &caches[l],
            &mut w,
        );
        if cfg.conv_k > 0 {
            conv_backward_into(&mut w.dh, cfg.conv_k, d, t_len, &mut w.attn);
        }
    }
    w.caches = caches;
    if cfg.ngram_rows > 0 {
        let rows = cfg.ngram_rows;
        for t in 0..t_len {
            let prev1 = if t >= 1 { tokens[t - 1] } else { 0 };
            let prev2 = if t >= 2 { tokens[t - 2] } else { 0 };
            let row = ngram_row(prev1, prev2, rows);
            for j in 0..d {
                grads.ngram[row * d + j] += w.dh[t * d + j];
            }
        }
    }
    for t in 0..t_len {
        let id = tokens[t] as usize;
        for i in 0..d {
            grads.emb[id * d + i] += w.dh[t * d + i];
        }
    }
    w.put();
    (loss_sum, n)
}

// ---------------------------------------------------------------- optimizer

pub struct Adam {
    pub m: Params,
    pub v: Params,
    pub t: usize,
}

impl Adam {
    pub fn new(cfg: &Config) -> Adam {
        Adam {
            m: Params::zeros(cfg),
            v: Params::zeros(cfg),
            t: 0,
        }
    }

    pub fn step(&mut self, params: &mut Params, grads: &Params, lr: f32, wd: f32) {
        self.t += 1;
        let b1 = 0.9f32;
        let b2 = 0.999f32;
        let bc1 = 1.0 - b1.powi(self.t as i32);
        let bc2 = 1.0 - b2.powi(self.t as i32);
        // Hoist bias-correction divisions out of the per-parameter loop:
        // two multiplies replace two divisions per parameter.
        let lr_bc1 = lr / bc1;
        let inv_bc2 = 1.0 / bc2;
        let upd = |p: &mut [f32], g: &[f32], m: &mut [f32], v: &mut [f32], apply_wd: bool| {
            let wd_lr = if apply_wd { wd * lr } else { 0.0 };
            // Zip loops drop the per-element bounds checks so LLVM can
            // vectorize the update across the whole parameter tensor.
            for (((pi, gi), mi), vi) in p
                .iter_mut()
                .zip(g.iter())
                .zip(m.iter_mut())
                .zip(v.iter_mut())
            {
                let mi_new = b1 * *mi + (1.0 - b1) * *gi;
                let vi_new = b2 * *vi + (1.0 - b2) * *gi * *gi;
                *mi = mi_new;
                *vi = vi_new;
                let vh = vi_new * inv_bc2;
                *pi -= lr_bc1 * mi_new / (vh.sqrt() + 1e-8) + wd_lr * *pi;
            }
        };
        upd(
            &mut params.emb,
            &grads.emb,
            &mut self.m.emb,
            &mut self.v.emb,
            true,
        );
        upd(
            &mut params.ngram,
            &grads.ngram,
            &mut self.m.ngram,
            &mut self.v.ngram,
            true,
        );
        upd(
            &mut params.final_norm,
            &grads.final_norm,
            &mut self.m.final_norm,
            &mut self.v.final_norm,
            false,
        );
        for l in 0..cfg_layers(params) {
            let (lp, gp, mp, vp) = (
                &mut params.layers[l],
                &grads.layers[l],
                &mut self.m.layers[l],
                &mut self.v.layers[l],
            );
            upd(&mut lp.wq, &gp.wq, &mut mp.wq, &mut vp.wq, true);
            upd(&mut lp.wk, &gp.wk, &mut mp.wk, &mut vp.wk, true);
            upd(&mut lp.wv, &gp.wv, &mut mp.wv, &mut vp.wv, true);
            upd(&mut lp.wo, &gp.wo, &mut mp.wo, &mut vp.wo, true);
            upd(&mut lp.wb, &gp.wb, &mut mp.wb, &mut vp.wb, false);
            upd(&mut lp.wa, &gp.wa, &mut mp.wa, &mut vp.wa, false);
            upd(&mut lp.n1, &gp.n1, &mut mp.n1, &mut vp.n1, false);
            upd(&mut lp.w1, &gp.w1, &mut mp.w1, &mut vp.w1, true);
            upd(&mut lp.w2, &gp.w2, &mut mp.w2, &mut vp.w2, true);
            upd(&mut lp.n2, &gp.n2, &mut mp.n2, &mut vp.n2, false);
            // Scalar biases.
            for (p, g, m, v) in [
                (&mut lp.bb, gp.bb, &mut mp.bb, &mut vp.bb),
                (&mut lp.ba, gp.ba, &mut mp.ba, &mut vp.ba),
            ] {
                *m = b1 * *m + (1.0 - b1) * g;
                *v = b2 * *v + (1.0 - b2) * g * g;
                let mh = *m / bc1;
                let vh = *v / bc2;
                *p -= lr * mh / (vh.sqrt() + 1e-8);
            }
        }
    }
}

fn cfg_layers(p: &Params) -> usize {
    p.layers.len()
}

fn sum_sq(v: &[f32]) -> f32 {
    dot(v, v)
}

pub fn grad_norm(g: &Params) -> f32 {
    let mut s = sum_sq(&g.emb) + sum_sq(&g.ngram) + sum_sq(&g.final_norm);
    for l in &g.layers {
        s += sum_sq(&l.wq)
            + sum_sq(&l.wk)
            + sum_sq(&l.wv)
            + sum_sq(&l.wo)
            + sum_sq(&l.wb)
            + sum_sq(&l.wa)
            + l.bb * l.bb
            + l.ba * l.ba
            + sum_sq(&l.n1)
            + sum_sq(&l.w1)
            + sum_sq(&l.w2)
            + sum_sq(&l.n2);
    }
    s.sqrt()
}

/// Accumulate one worker's gradients into the batch gradients
/// (fieldwise +=). Merge order is fixed by the caller, so parallel
/// accumulation is deterministic for a fixed worker count.
pub fn add_grads(dst: &mut Params, src: &Params) {
    fn add_into(d: &mut [f32], s: &[f32]) {
        for (a, b) in d.iter_mut().zip(s.iter()) {
            *a += b;
        }
    }
    add_into(&mut dst.emb, &src.emb);
    add_into(&mut dst.ngram, &src.ngram);
    add_into(&mut dst.final_norm, &src.final_norm);
    for (dl, sl) in dst.layers.iter_mut().zip(src.layers.iter()) {
        add_into(&mut dl.wq, &sl.wq);
        add_into(&mut dl.wk, &sl.wk);
        add_into(&mut dl.wv, &sl.wv);
        add_into(&mut dl.wo, &sl.wo);
        add_into(&mut dl.wb, &sl.wb);
        add_into(&mut dl.wa, &sl.wa);
        add_into(&mut dl.n1, &sl.n1);
        add_into(&mut dl.w1, &sl.w1);
        add_into(&mut dl.w2, &sl.w2);
        add_into(&mut dl.n2, &sl.n2);
        dl.bb += sl.bb;
        dl.ba += sl.ba;
    }
}

pub fn scale_grads(g: &mut Params, factor: f32) {
    let scale_slice = |v: &mut [f32]| {
        for x in v.iter_mut() {
            *x *= factor;
        }
    };
    scale_slice(&mut g.emb);
    scale_slice(&mut g.ngram);
    scale_slice(&mut g.final_norm);
    for l in &mut g.layers {
        scale_slice(&mut l.wq);
        scale_slice(&mut l.wk);
        scale_slice(&mut l.wv);
        scale_slice(&mut l.wo);
        scale_slice(&mut l.wb);
        scale_slice(&mut l.wa);
        scale_slice(&mut l.n1);
        scale_slice(&mut l.w1);
        scale_slice(&mut l.w2);
        scale_slice(&mut l.n2);
        l.bb *= factor;
        l.ba *= factor;
    }
}

// ---------------------------------------------------------------- generation

/// Repetition penalty applies to content tokens only: penalizing
/// spaces, punctuation, and function words ("the", "a") fights the
/// grammar itself and wrecks greedy output (generation review).
pub fn penalizable(tok: &Tokenizer, id: u32) -> bool {
    let Some(text) = tok.vocab.get(id as usize) else {
        return false;
    };
    let core = text.trim();
    if core.is_empty() || !core.chars().any(|c| c.is_ascii_alphabetic()) {
        return false;
    }
    // Keep English function words and Rust keywords/common prelude
    // names unpenalized: repeating `let`, `mut`, `fn`, `self`, `Ok`,
    // `Err`, `Some`, `None`, `std` is required syntax in code.
    !matches!(
        core.to_ascii_lowercase().as_str(),
        "the"
            | "a"
            | "an"
            | "is"
            | "are"
            | "of"
            | "to"
            | "and"
            | "in"
            | "it"
            | "so"
            | "with"
            | "for"
            | "on"
            | "that"
            | "this"
            | "as"
            | "by"
            | "or"
            | "if"
            | "not"
            | "be"
            | "at"
            | "from"
            | "let"
            | "mut"
            | "fn"
            | "pub"
            | "use"
            | "mod"
            | "const"
            | "static"
            | "struct"
            | "enum"
            | "impl"
            | "trait"
            | "type"
            | "where"
            | "while"
            | "loop"
            | "else"
            | "match"
            | "return"
            | "break"
            | "continue"
            | "self"
            | "super"
            | "crate"
            | "ref"
            | "move"
            | "unsafe"
            | "extern"
            | "async"
            | "await"
            | "dyn"
            | "true"
            | "false"
            | "std"
            | "core"
            | "alloc"
            | "ok"
            | "err"
            | "some"
            | "none"
            | "string"
            | "vec"
            | "option"
            | "result"
    )
}

pub struct GenState {
    pub states: Vec<Vec<f32>>,
    pub conv_hist: Vec<Vec<f32>>,
    pub conv_pos: usize,
    pub last_tokens: [u32; 2],
}

impl GenState {
    pub fn new(cfg: &Config) -> GenState {
        let k = cfg.conv_k;
        GenState {
            states: (0..cfg.layers * cfg.loops)
                .map(|_| vec![0.0; cfg.d * cfg.d])
                .collect(),
            conv_hist: if k > 0 {
                (0..cfg.layers * cfg.loops)
                    .map(|_| vec![0.0; cfg.d * k])
                    .collect()
            } else {
                Vec::new()
            },
            conv_pos: 0,
            last_tokens: [0; 2],
        }
    }
}

/// One-token layer forward for generation (no cache, no batching).
fn layer_token_step(
    cfg: &Config,
    lp: &LayerParams,
    h: &[f32],
    state: &mut [f32],
    s: &mut Scratch,
    h_out: &mut [f32],
) {
    let d = cfg.d;
    let ffn = cfg.ffn;
    rms_hat_into(h, &mut s.xhat);
    for (xn_i, (xh, g)) in s.xn.iter_mut().zip(s.xhat.iter().zip(lp.n1.iter())) {
        *xn_i = xh * g;
    }
    matvec_into(&s.xn, &lp.wq, d, d, &mut s.q);
    matvec_into(&s.xn, &lp.wk, d, d, &mut s.k);
    matvec_into(&s.xn, &lp.wv, d, d, &mut s.v);
    l2hat_into(&s.q, &mut s.qhat);
    l2hat_into(&s.k, &mut s.khat);
    let beta = sigmoid(dot(&lp.wb, &s.xn) + lp.bb);
    let alpha = sigmoid(dot(&lp.wa, &s.xn) + lp.ba);
    s.pred.fill(0.0);
    for i in 0..d {
        let ki = s.khat[i];
        let row = &state[i * d..(i + 1) * d];
        for (p, r) in s.pred.iter_mut().zip(row.iter()) {
            *p += ki * r;
        }
    }
    for j in 0..d {
        s.err[j] = s.v[j] - alpha * s.pred[j];
    }
    s.o.fill(0.0);
    for i in 0..d {
        let f = beta * s.khat[i];
        let qi = s.qhat[i];
        let row = &mut state[i * d..(i + 1) * d];
        for ((r, e), oj) in row.iter_mut().zip(s.err.iter()).zip(s.o.iter_mut()) {
            let sn = alpha * *r + f * e;
            *r = sn;
            *oj += qi * sn;
        }
    }
    matvec_into(&s.o, &lp.wo, d, d, &mut s.attn);
    for i in 0..d {
        s.h1[i] = h[i] + s.attn[i];
    }
    rms_hat_into(&s.h1, &mut s.x2hat);
    for (xn_i, (xh, g)) in s.xn2.iter_mut().zip(s.x2hat.iter().zip(lp.n2.iter())) {
        *xn_i = xh * g;
    }
    matvec_into(&s.xn2, &lp.w1, d, ffn, &mut s.a);
    for (act_i, a_i) in s.act.iter_mut().zip(s.a.iter()) {
        *act_i = silu(*a_i);
    }
    matvec_into(&s.act, &lp.w2, ffn, d, &mut s.f);
    for i in 0..d {
        h_out[i] = s.h1[i] + s.f[i];
    }
}

/// One-token forward for generation. Returns logits for the next token.
pub fn step_token(params: &Params, cfg: &Config, token: u32, state: &mut GenState) -> Vec<f32> {
    let d = cfg.d;
    let id = token as usize;
    let mut h: Vec<f32> = params.emb[id * d..(id + 1) * d].to_vec();
    if cfg.ngram_rows > 0 {
        let row = ngram_row(state.last_tokens[0], state.last_tokens[1], cfg.ngram_rows);
        for (dst, g) in h
            .iter_mut()
            .zip(params.ngram[row * d..(row + 1) * d].iter())
        {
            *dst += *g;
        }
    }
    state.last_tokens = [token, state.last_tokens[0]];
    let mut h_next = vec![0.0f32; d];
    let k = cfg.conv_k;
    let inv_k = if k > 0 { 1.0 / k as f32 } else { 0.0 };
    let mut h_conv = vec![0.0f32; d];
    let mut scratch = Scratch::take(cfg);
    for l in 0..cfg.layers * cfg.loops {
        let h_src: &[f32] = if k > 0 {
            let hist = &mut state.conv_hist[l];
            let slot = state.conv_pos % k;
            for j in 0..d {
                h_conv[j] = h[j] * inv_k;
            }
            for m in 1..k {
                let prev = (state.conv_pos + k - m) % k;
                for (dst, x) in h_conv.iter_mut().zip(hist[prev * d..(prev + 1) * d].iter()) {
                    *dst += x * inv_k;
                }
            }
            hist[slot * d..(slot + 1) * d].copy_from_slice(&h);
            &h_conv
        } else {
            &h
        };
        layer_token_step(
            cfg,
            &params.layers[l % cfg.layers],
            h_src,
            &mut state.states[l],
            &mut scratch,
            &mut h_next,
        );
        std::mem::swap(&mut h, &mut h_next);
    }
    scratch.put();
    if k > 0 {
        state.conv_pos = state.conv_pos.wrapping_add(1);
    }
    let mut xf = vec![0.0f32; d];
    let _ = rms_hat_into(&h, &mut xf);
    let xn: Vec<f32> = xf
        .iter()
        .zip(params.final_norm.iter())
        .map(|(a, g)| a * g)
        .collect();
    (0..cfg.vocab)
        .map(|vid| dot(&params.emb[vid * d..(vid + 1) * d], &xn))
        .collect()
}

#[cfg(test)]
mod tests {
    use super::*;

    fn tiny_cfg() -> Config {
        Config {
            vocab: 13,
            d: 8,
            layers: 2,
            ffn: 16,
            loops: 1,
            conv_k: 0,
            ngram_rows: 0,
        }
    }

    #[test]
    fn gradient_check() {
        let cfg = tiny_cfg();
        let mut rng = Rng::new(42);
        let mut params = Params::init(&cfg, &mut rng);
        let tokens: Vec<u32> = vec![1, 5, 7, 3, 9, 2];
        let mask: Vec<u32> = vec![0, 1, 1, 0, 1, 1];
        let (loss_sum, n) = seq_loss(&params, &cfg, &tokens, &mask);
        assert!(n > 0 && loss_sum.is_finite());

        let mut grads = zero_grads(&cfg);
        let inv_n = 1.0 / n as f32;
        let (ls, _n2) = loss_and_grads(&params, &cfg, &tokens, &mask, &mut grads, inv_n);
        assert!((ls - loss_sum).abs() < 1e-4, "{ls} vs {loss_sum}");

        // Numeric central differences on selected parameters.
        let eps = 1e-3f32;
        let mut check = |get: &mut dyn FnMut(&Params) -> f32,
                         set: &mut dyn FnMut(&mut Params, f32),
                         analytic: f32,
                         label: &str| {
            let orig = get(&params);
            set(&mut params, orig + eps);
            let (lp, _) = seq_loss(&params, &cfg, &tokens, &mask);
            set(&mut params, orig - eps);
            let (lm, _) = seq_loss(&params, &cfg, &tokens, &mask);
            set(&mut params, orig);
            let numeric = ((lp - lm) / (2.0 * eps)) * inv_n;
            let diff = (numeric - analytic).abs();
            assert!(
                diff < 0.005 + 0.10 * numeric.abs().max(analytic.abs()),
                "{label}: numeric {numeric} analytic {analytic} diff {diff}"
            );
        };
        check(
            &mut |p: &Params| p.emb[5 * 8 + 3],
            &mut |p: &mut Params, v: f32| p.emb[5 * 8 + 3] = v,
            grads.emb[5 * 8 + 3],
            "emb[5,3]",
        );
        check(
            &mut |p: &Params| p.layers[0].wq[3 * 8 + 2],
            &mut |p: &mut Params, v: f32| p.layers[0].wq[3 * 8 + 2] = v,
            grads.layers[0].wq[3 * 8 + 2],
            "l0.wq[3,2]",
        );
        check(
            &mut |p: &Params| p.layers[1].wb[4],
            &mut |p: &mut Params, v: f32| p.layers[1].wb[4] = v,
            grads.layers[1].wb[4],
            "l1.wb[4]",
        );
        check(
            &mut |p: &Params| p.layers[0].ba,
            &mut |p: &mut Params, v: f32| p.layers[0].ba = v,
            grads.layers[0].ba,
            "l0.ba",
        );
        check(
            &mut |p: &Params| p.layers[1].w1[2 * 16 + 5],
            &mut |p: &mut Params, v: f32| p.layers[1].w1[2 * 16 + 5] = v,
            grads.layers[1].w1[2 * 16 + 5],
            "l1.w1[2,5]",
        );
        check(
            &mut |p: &Params| p.final_norm[1],
            &mut |p: &mut Params, v: f32| p.final_norm[1] = v,
            grads.final_norm[1],
            "final_norm[1]",
        );
        let _ = &mut params;
    }

    #[test]
    fn dynamic_shape_scales_with_tokens() {
        let (_d1, _l1, p_small) = dynamic_shape(1024, 20_000, 16, None, None);
        let (_d2, _l2, p_big) = dynamic_shape(1024, 2_000_000, 20, None, None);
        assert!(p_big > p_small, "{p_big} vs {p_small}");
        // Epochs repeat the same tokens, so they must not inflate the shape.
        assert_eq!(
            dynamic_shape(1024, 50_000, 4, None, None),
            dynamic_shape(1024, 50_000, 64, None, None)
        );
        // Fixed dimension is honoured even off-grid.
        let (d, _l, _p) = dynamic_shape(1024, 50_000, 16, Some(40), None);
        assert_eq!(d, 40);
        assert_eq!(param_count_with_ngram(13, 8, 2, 0), {
            // param_count_with_ngram assumes the train-time ffn = 4*d shape.
            let cfg = Config {
                vocab: 13,
                d: 8,
                layers: 2,
                ffn: 32,
                loops: 1,
                conv_k: 0,
                ngram_rows: 0,
            };
            let mut rng = Rng::new(1);
            Params::init(&cfg, &mut rng).count()
        });
    }

    #[test]
    fn dynamic_shape_prefers_depth_near_target() {
        // Same target as v20: d96 L8 is within 10% and deeper than
        // d128 L4, so depth wins the tie-break.
        let (d, layers, _) = dynamic_shape(2048, 20_340_840, 16, None, None);
        assert_eq!((d, layers), (96, 8));
    }

    #[test]
    fn dynamic_shape_scales_past_256_and_counts_ngram() {
        let (d, layers, p) = dynamic_shape(16_384, 600_000_000, 16, None, None);
        assert!(d > 256, "expected width past 256, got d={d} L={layers}");
        let emb_share = (16_384 * d) as f32 / p as f32;
        assert!(
            emb_share <= 0.25,
            "top ladder vocab must fit under 25% embedding cap: {emb_share:.3}"
        );
        assert_eq!(param_count_with_ngram(13, 8, 2, 64), {
            let cfg = Config {
                vocab: 13,
                d: 8,
                layers: 2,
                ffn: 32,
                loops: 1,
                conv_k: 0,
                ngram_rows: 64,
            };
            let mut rng = Rng::new(1);
            Params::init(&cfg, &mut rng).count()
        });
    }

    #[test]
    fn save_load_roundtrip() {
        let mut cfg = tiny_cfg();
        cfg.loops = 2;
        let mut rng = Rng::new(7);
        // The checkpoint header vocab must equal the tokenizer size
        // (load enforces it), so size the config from the built
        // tokenizer instead of the requested build size.
        let tok = Tokenizer::build_from_counts(
            &crate::tokenizer::atom_counts(&["hello world test"]),
            cfg.vocab,
        );
        cfg.vocab = tok.len();
        let params = Params::init(&cfg, &mut rng);
        let dir = std::env::temp_dir().join(format!("tiny-model-ckpt-{}", std::process::id()));
        std::fs::create_dir_all(&dir).expect("dir");
        let path = dir.join("m.bin");
        params.save(&cfg, &tok, &path).expect("save");
        let (cfg2, back, tok2) = Params::load(&path).expect("load");
        assert_eq!(cfg2.vocab, cfg.vocab);
        assert_eq!(cfg2.loops, 2);
        assert_eq!(back.emb, params.emb);
        assert_eq!(back.layers[0].wq, params.layers[0].wq);
        assert_eq!(back.layers[1].ba, params.layers[1].ba);
        assert_eq!(tok2.vocab, tok.vocab);
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn gen_step_runs() {
        let cfg = tiny_cfg();
        let mut rng = Rng::new(3);
        let params = Params::init(&cfg, &mut rng);
        let mut st = GenState::new(&cfg);
        let logits = step_token(&params, &cfg, BOS_ID_FOR_TEST, &mut st);
        assert_eq!(logits.len(), cfg.vocab);
        assert!(logits.iter().all(|x| x.is_finite()));
    }

    #[test]
    fn looped_depth_gradient_check() {
        let mut cfg = tiny_cfg();
        cfg.loops = 2;
        let mut rng = Rng::new(11);
        let params = Params::init(&cfg, &mut rng);
        let tokens = vec![1u32, 5, 7, 3, 9, 2];
        let mask = vec![0u32, 1, 1, 0, 1, 1];
        let (ls, n) = seq_loss(&params, &cfg, &tokens, &mask);
        assert!(n > 0 && ls.is_finite());
        let mut grads = zero_grads(&cfg);
        let (ls2, _) = loss_and_grads(&params, &cfg, &tokens, &mask, &mut grads, 1.0 / n as f32);
        assert!((ls - ls2).abs() < 1e-4, "{ls} vs {ls2}");
        // Both passes write to the same shared weight: the analytic
        // gradient must equal the numeric derivative of the looped loss.
        let eps = 1e-3f32;
        let idx = 3;
        let orig = params.layers[0].wq[idx];
        let mut probe = params.clone();
        probe.layers[0].wq[idx] = orig + eps;
        let (lp, _) = seq_loss(&probe, &cfg, &tokens, &mask);
        probe.layers[0].wq[idx] = orig - eps;
        let (lm, _) = seq_loss(&probe, &cfg, &tokens, &mask);
        let numeric = (lp - lm) / (2.0 * eps) / n as f32;
        let analytic = grads.layers[0].wq[idx];
        assert!(
            (numeric - analytic).abs() < 0.02,
            "numeric {numeric} vs analytic {analytic}"
        );
    }

    #[test]
    fn conv_gradient_check() {
        let mut cfg = tiny_cfg();
        cfg.conv_k = 4;
        let mut rng = Rng::new(19);
        let params = Params::init(&cfg, &mut rng);
        let tokens = vec![1u32, 5, 7, 3, 9, 2, 4];
        let mask = vec![0u32, 1, 1, 0, 1, 1, 1];
        let (ls, n) = seq_loss(&params, &cfg, &tokens, &mask);
        assert!(n > 0 && ls.is_finite());
        let mut grads = zero_grads(&cfg);
        let (ls2, _) = loss_and_grads(&params, &cfg, &tokens, &mask, &mut grads, 1.0 / n as f32);
        assert!((ls - ls2).abs() < 1e-4, "{ls} vs {ls2}");
        let eps = 1e-3f32;
        let idx = 5 * 8 + 3;
        let orig = params.emb[idx];
        let mut probe = params.clone();
        probe.emb[idx] = orig + eps;
        let (lp, _) = seq_loss(&probe, &cfg, &tokens, &mask);
        probe.emb[idx] = orig - eps;
        let (lm, _) = seq_loss(&probe, &cfg, &tokens, &mask);
        let numeric = (lp - lm) / (2.0 * eps) / n as f32;
        let analytic = grads.emb[idx];
        assert!(
            (numeric - analytic).abs() < 0.02,
            "numeric {numeric} vs analytic {analytic}"
        );
    }

    #[test]
    fn ngram_gradient_check() {
        let mut cfg = tiny_cfg();
        cfg.ngram_rows = 64;
        let mut rng = Rng::new(23);
        let params = Params::init(&cfg, &mut rng);
        let tokens = vec![1u32, 5, 7, 3, 9, 2, 4];
        let mask = vec![0u32, 1, 1, 0, 1, 1, 1];
        let (ls, n) = seq_loss(&params, &cfg, &tokens, &mask);
        assert!(n > 0 && ls.is_finite());
        let mut grads = zero_grads(&cfg);
        let (ls2, _) = loss_and_grads(&params, &cfg, &tokens, &mask, &mut grads, 1.0 / n as f32);
        assert!((ls - ls2).abs() < 1e-4, "{ls} vs {ls2}");
        let idx = grads
            .ngram
            .iter()
            .enumerate()
            .max_by(|a, b| a.1.abs().total_cmp(&b.1.abs()))
            .map(|(i, _)| i)
            .unwrap_or(0);
        let orig = params.ngram[idx];
        let eps = 1e-3f32;
        let mut probe = params.clone();
        probe.ngram[idx] = orig + eps;
        let (lp, _) = seq_loss(&probe, &cfg, &tokens, &mask);
        probe.ngram[idx] = orig - eps;
        let (lm, _) = seq_loss(&probe, &cfg, &tokens, &mask);
        let numeric = (lp - lm) / (2.0 * eps) / n as f32;
        let analytic = grads.ngram[idx];
        assert!(
            (numeric - analytic).abs() < 0.02,
            "numeric {numeric} vs analytic {analytic}"
        );
    }

    #[test]
    fn checkpointed_backward_matches_numeric_beyond_chunk() {
        let mut cfg = tiny_cfg();
        cfg.ngram_rows = 64;
        let mut rng = Rng::new(31);
        let params = Params::init(&cfg, &mut rng);
        // Longer than STATE_CKPT_K so backward crosses chunk boundaries
        // and must rebuild S_prev from the stored checkpoints.
        let tokens: Vec<u32> = (0..20).map(|i| (i * 5 % 11 + 1) as u32).collect();
        let mask: Vec<u32> = (0..20).map(|i| if i == 0 { 0 } else { 1 }).collect();
        let (ls, n) = seq_loss(&params, &cfg, &tokens, &mask);
        assert!(n > 0 && ls.is_finite());
        let mut grads = zero_grads(&cfg);
        let (ls2, _) = loss_and_grads(&params, &cfg, &tokens, &mask, &mut grads, 1.0 / n as f32);
        assert!((ls - ls2).abs() < 1e-4, "{ls} vs {ls2}");
        let eps = 1e-3f32;
        let idx = 3 * 8 + 2;
        let orig = params.layers[0].wq[idx];
        let mut probe = params.clone();
        probe.layers[0].wq[idx] = orig + eps;
        let (lp, _) = seq_loss(&probe, &cfg, &tokens, &mask);
        probe.layers[0].wq[idx] = orig - eps;
        let (lm, _) = seq_loss(&probe, &cfg, &tokens, &mask);
        let numeric = (lp - lm) / (2.0 * eps) / n as f32;
        let analytic = grads.layers[0].wq[idx];
        assert!(
            (numeric - analytic).abs() < 0.02,
            "wq: numeric {numeric} analytic {analytic}"
        );
        let id = tokens[19] as usize;
        let idx = id * 8 + 4;
        let orig = params.emb[idx];
        let mut probe = params.clone();
        probe.emb[idx] = orig + eps;
        let (lp, _) = seq_loss(&probe, &cfg, &tokens, &mask);
        probe.emb[idx] = orig - eps;
        let (lm, _) = seq_loss(&probe, &cfg, &tokens, &mask);
        let numeric = (lp - lm) / (2.0 * eps) / n as f32;
        let analytic = grads.emb[idx];
        assert!(
            (numeric - analytic).abs() < 0.02,
            "emb: numeric {numeric} analytic {analytic}"
        );
    }

    #[test]
    fn ngram_grads_reach_optimizer() {
        let mut cfg = tiny_cfg();
        cfg.ngram_rows = 8;
        let mut rng = Rng::new(37);
        let mut params = Params::init(&cfg, &mut rng);
        let mut grads = zero_grads(&cfg);
        grads.ngram[3] = 0.5;
        let norm = grad_norm(&grads);
        assert!((norm - 0.5).abs() < 1e-6, "grad_norm missed ngram: {norm}");
        let mut scaled = grads.clone();
        scale_grads(&mut scaled, 2.0);
        assert!((scaled.ngram[3] - 1.0).abs() < 1e-6);
        let mut acc = zero_grads(&cfg);
        add_grads(&mut acc, &grads);
        assert!((acc.ngram[3] - 0.5).abs() < 1e-6);
        let mut adam = Adam::new(&cfg);
        let before = params.ngram.clone();
        adam.step(&mut params, &grads, 0.01, 0.0);
        assert_ne!(before, params.ngram, "Adam did not update ngram");
    }

    #[test]
    fn train_state_roundtrip() {
        let mut cfg = tiny_cfg();
        cfg.ngram_rows = 8;
        let mut rng = Rng::new(41);
        let mut params = Params::init(&cfg, &mut rng);
        let grads = zero_grads(&cfg);
        let mut adam = Adam::new(&cfg);
        adam.step(&mut params, &grads, 0.01, 0.01);
        let (st, spare) = rng.state();
        let mut epoch_rng = Rng::new(99);
        let _ = epoch_rng.next_f32();
        let state = super::TrainState {
            cfg,
            params: params.clone(),
            adam,
            rng: rng.clone(),
            step_no: 17,
            next_epoch: 3,
            total_steps: 99,
            warmup: 4,
            best_held: 1.5,
            lr_peak: 0.003,
            seed: 7,
            bsz: 8,
            epochs: 6,
            max_steps: 0,
            data_tag: 0x1234_5678_9abc_def0,
            workers: 8,
            epoch_step_idx: 5,
            epoch_start_step: 12,
            epoch_loss_sum: 2.25,
            epoch_tokens: 77,
            epoch_seq_tokens: 99,
            last_lr: 0.0025,
            epoch_rng: epoch_rng.clone(),
        };
        let dir = std::env::temp_dir().join(format!("tiny-model-state-{}", std::process::id()));
        std::fs::create_dir_all(&dir).expect("dir");
        let path = dir.join("state.bin");
        state.save(&path).expect("save state");
        let got = super::TrainState::load(&path).expect("load state");
        assert_eq!(got.cfg.vocab, cfg.vocab);
        assert_eq!(got.cfg.d, cfg.d);
        assert_eq!(got.cfg.ngram_rows, cfg.ngram_rows);
        assert_eq!(got.step_no, 17);
        assert_eq!(got.next_epoch, 3);
        assert_eq!(got.total_steps, 99);
        assert_eq!(got.warmup, 4);
        assert_eq!(got.best_held, 1.5);
        assert_eq!(got.lr_peak, 0.003);
        assert_eq!(got.seed, 7);
        assert_eq!(got.bsz, 8);
        assert_eq!(got.epochs, 6);
        assert_eq!(got.data_tag, 0x1234_5678_9abc_def0);
        assert_eq!(got.workers, 8);
        assert_eq!(got.epoch_step_idx, 5);
        assert_eq!(got.epoch_start_step, 12);
        assert_eq!(got.epoch_loss_sum, 2.25);
        assert_eq!(got.epoch_tokens, 77);
        assert_eq!(got.epoch_seq_tokens, 99);
        assert_eq!(got.last_lr, 0.0025);
        assert_eq!(got.epoch_rng.state(), epoch_rng.state());
        assert_eq!(got.adam.t, state.adam.t);
        assert_eq!(got.rng.state(), (st, spare));
        assert_eq!(got.params.emb, params.emb);
        assert_eq!(got.params.ngram, params.ngram);
        assert_eq!(got.params.layers[1].w2, params.layers[1].w2);
        assert_eq!(got.params.layers[1].bb, params.layers[1].bb);
        assert_eq!(got.params.final_norm, params.final_norm);
        assert_eq!(got.adam.m.emb, state.adam.m.emb);
        assert_eq!(got.adam.m.layers[0].ba, state.adam.m.layers[0].ba);
        assert_eq!(got.adam.v.layers[0].wq, state.adam.v.layers[0].wq);
        // A corrupt file must fail cleanly, not load a partial state.
        std::fs::write(&path, b"TRST1\0short").expect("write bad state");
        assert!(super::TrainState::load(&path).is_err());
        std::fs::write(&path, b"NOPE!!").expect("write bad magic");
        assert!(super::TrainState::load(&path).is_err());
        // Out-of-range schedule, NaN best_held and NaN parameter floats
        // are refused instead of loading a corrupt state.
        state.save(&path).expect("save state again");
        let good = std::fs::read(&path).expect("read state");
        assert_eq!(&good[..6], b"TRST2\0");
        let bad = dir.join("bad.bin");
        let mut b = good.clone();
        b[50..58].copy_from_slice(&99u64.to_le_bytes());
        std::fs::write(&bad, &b).expect("write bad next_epoch");
        assert!(super::TrainState::load(&bad).is_err());
        let mut b = good.clone();
        b[110..114].copy_from_slice(&f32::NAN.to_le_bytes());
        std::fs::write(&bad, &b).expect("write nan best_held");
        assert!(super::TrainState::load(&bad).is_err());
        // TRST2 extension ends at byte 196; parameters start at 196.
        let mut b = good.clone();
        b[196..200].copy_from_slice(&f32::NAN.to_le_bytes());
        std::fs::write(&bad, &b).expect("write nan param");
        assert!(super::TrainState::load(&bad).is_err());
        // A mid-epoch cursor on a finished epoch is refused.
        let mut b = good.clone();
        b[50..58].copy_from_slice(&6u64.to_le_bytes());
        std::fs::write(&bad, &b).expect("write completed next_epoch");
        assert!(super::TrainState::load(&bad).is_err());
        // A TRST1 state (no extension) still loads with safe defaults.
        let state1 = super::TrainState {
            epoch_step_idx: 0,
            epoch_start_step: 0,
            epoch_loss_sum: 0.0,
            epoch_tokens: 0,
            epoch_seq_tokens: 0,
            last_lr: 0.003,
            epoch_rng: rng.clone(),
            ..state
        };
        let mut buf: Vec<u8> = Vec::new();
        buf.extend_from_slice(b"TRST1\0");
        let cfg = &state1.cfg;
        for v in [
            cfg.vocab,
            cfg.d,
            cfg.layers,
            cfg.ffn,
            cfg.loops,
            cfg.conv_k,
            cfg.ngram_rows,
        ] {
            buf.extend_from_slice(&(v as u32).to_le_bytes());
        }
        buf.extend_from_slice(&(state1.adam.t as u64).to_le_bytes());
        buf.extend_from_slice(&(state1.step_no as u64).to_le_bytes());
        buf.extend_from_slice(&(state1.next_epoch as u64).to_le_bytes());
        buf.extend_from_slice(&(state1.total_steps as u64).to_le_bytes());
        buf.extend_from_slice(&(state1.warmup as u64).to_le_bytes());
        buf.extend_from_slice(&state1.seed.to_le_bytes());
        buf.extend_from_slice(&(state1.bsz as u64).to_le_bytes());
        buf.extend_from_slice(&(state1.epochs as u64).to_le_bytes());
        buf.extend_from_slice(&(state1.max_steps as u64).to_le_bytes());
        buf.extend_from_slice(&state1.lr_peak.to_le_bytes());
        buf.extend_from_slice(&state1.best_held.to_le_bytes());
        let (rs, rp) = state1.rng.state();
        buf.extend_from_slice(&rs.to_le_bytes());
        buf.push(u8::from(rp.is_some()));
        buf.extend_from_slice(&rp.unwrap_or(0.0).to_le_bytes());
        state1.params.write_f32s(&mut buf);
        state1.adam.m.write_f32s(&mut buf);
        state1.adam.v.write_f32s(&mut buf);
        let old = dir.join("old.bin");
        std::fs::write(&old, &buf).expect("write trst1");
        let got1 = super::TrainState::load(&old).expect("load trst1");
        assert_eq!(got1.data_tag, 0);
        assert_eq!(got1.workers, 0);
        assert_eq!(got1.epoch_step_idx, 0);
        assert_eq!(got1.last_lr, state1.lr_peak);
        assert_eq!(got1.params.emb, state1.params.emb);
        let _ = std::fs::remove_dir_all(&dir);
    }

    const BOS_ID_FOR_TEST: u32 = 1;
}
