//! Gated DeltaNet dense model (std only): forward, manual backprop,
//! AdamW, checkpoint IO. One head per layer with a d×d fast-weight
//! state, scalar sigmoid decay/beta gates, L2-normalized q/k, tied
//! embedding/head, RMSNorm residuals, dense silu FFN. Conventions
//! follow DBllm's shipped gated DeltaNet (train/src/deltanet.rs):
//! decayed state predicts, delta error updates, output reads the
//! updated state. No short convolution in v1 (documented divergence).

use crate::tokenizer::Tokenizer;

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
        let push = |v: &[f32], buf: &mut Vec<u8>| {
            for x in v {
                buf.extend_from_slice(&x.to_le_bytes());
            }
        };
        push(&self.emb, &mut buf);
        push(&self.ngram, &mut buf);
        for l in &self.layers {
            push(&l.wq, &mut buf);
            push(&l.wk, &mut buf);
            push(&l.wv, &mut buf);
            push(&l.wo, &mut buf);
            push(&l.wb, &mut buf);
            push(&l.wa, &mut buf);
            buf.extend_from_slice(&l.bb.to_le_bytes());
            buf.extend_from_slice(&l.ba.to_le_bytes());
            push(&l.n1, &mut buf);
            push(&l.w1, &mut buf);
            push(&l.w2, &mut buf);
            push(&l.n2, &mut buf);
        }
        push(&self.final_norm, &mut buf);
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
        let read_f32s = |pos: &mut usize, n: usize| -> Result<Vec<f32>, String> {
            let b = take(pos, n * 4)?;
            let mut v = Vec::with_capacity(n);
            for chunk in b.chunks(4) {
                v.push(f32::from_le_bytes([chunk[0], chunk[1], chunk[2], chunk[3]]));
            }
            Ok(v)
        };
        let emb = read_f32s(&mut pos, cfg.vocab * cfg.d)?;
        let ngram = read_f32s(&mut pos, cfg.ngram_rows * cfg.d)?;
        let mut layers = Vec::new();
        for _ in 0..cfg.layers {
            let wq = read_f32s(&mut pos, cfg.d * cfg.d)?;
            let wk = read_f32s(&mut pos, cfg.d * cfg.d)?;
            let wv = read_f32s(&mut pos, cfg.d * cfg.d)?;
            let wo = read_f32s(&mut pos, cfg.d * cfg.d)?;
            let wb = read_f32s(&mut pos, cfg.d)?;
            let wa = read_f32s(&mut pos, cfg.d)?;
            let bb = f32::from_le_bytes(take(&mut pos, 4)?.try_into().unwrap());
            let ba = f32::from_le_bytes(take(&mut pos, 4)?.try_into().unwrap());
            let n1 = read_f32s(&mut pos, cfg.d)?;
            let w1 = read_f32s(&mut pos, cfg.d * cfg.ffn)?;
            let w2 = read_f32s(&mut pos, cfg.ffn * cfg.d)?;
            let n2 = read_f32s(&mut pos, cfg.d)?;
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
        let final_norm = read_f32s(&mut pos, cfg.d)?;
        if pos != data.len() {
            return Err("checkpoint has trailing bytes".into());
        }
        Ok((
            cfg,
            Params {
                emb,
                ngram,
                layers,
                final_norm,
            },
            Tokenizer::from_vocab(vocab),
        ))
    }
}

// ---------------------------------------------------------------- math helpers

/// Exact parameter count for a shape (mirrors `Params::count`).
pub fn param_count_for(vocab: usize, d: usize, layers: usize) -> usize {
    let ffn = d * 4;
    let per_layer = 4 * d * d + 2 * d + 2 + d + d * ffn + ffn * d + d;
    vocab * d + layers * per_layer + d
}

/// Dynamic shape sizing (DBllm `shape_for_corpus` pattern): pick
/// width/depth so params ≈ one-pass tokens / 20 (Chinchilla), searching a
/// small deterministic grid. Epochs are repeats of the same tokens, so
/// they buy fitting, not capacity, and are deliberately not counted here.
/// `fix_d`/`fix_layers` pin one dimension when the user supplied it.
/// Returns (d, layers, params).
pub fn dynamic_shape(
    vocab: usize,
    train_tokens: usize,
    _epochs_requested: usize,
    fix_d: Option<usize>,
    fix_layers: Option<usize>,
) -> (usize, usize, usize) {
    let target = (train_tokens / 20).max(4096);
    let ds: Vec<usize> = match fix_d {
        Some(f) => vec![f],
        None => vec![16, 24, 32, 48, 64, 96, 128, 192, 256],
    };
    // Depth floor 3 for free search: v6's L1 pick (pure param-count
    // closeness) collapsed conditioning - depth earns its params.
    let ls: Vec<usize> = match fix_layers {
        Some(f) => vec![f],
        None => vec![3, 4, 6, 8, 10, 12],
    };
    let mut best: Option<(usize, usize, usize)> = None;
    for &d in &ds {
        for &layers in &ls {
            let params = param_count_for(vocab, d, layers);
            let smaller =
                best.is_none_or(|(_, _, bp)| params.abs_diff(target) < bp.abs_diff(target));
            if smaller {
                best = Some((d, layers, params));
            }
        }
    }
    best.expect("grid always contains the fixed values or a free dimension")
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

/// gradient wrt x: dx[i] = sum_j dy[j] * W[i*d_out + j]
fn matvec_t_into(dy: &[f32], w: &[f32], d_in: usize, d_out: usize, out: &mut [f32]) {
    for i in 0..d_in {
        out[i] = dot(dy, &w[i * d_out..(i + 1) * d_out]);
    }
}

fn outer_accum(dw: &mut [f32], x: &[f32], dy: &[f32], d_out: usize) {
    for (i, &xi) in x.iter().enumerate() {
        let row = &mut dw[i * d_out..(i + 1) * d_out];
        for (rj, dj) in row.iter_mut().zip(dy.iter()) {
            *rj += xi * dj;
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
fn conv_backward_into(dh: &mut [f32], k: usize, d: usize, t_len: usize) {
    let inv_k = 1.0 / k as f32;
    let mut pre = vec![0.0f32; t_len * d];
    for t in 0..t_len {
        for m in 0..k {
            let src = t + m;
            if src < t_len {
                for j in 0..d {
                    pre[t * d + j] += dh[src * d + j] * inv_k;
                }
            }
        }
    }
    dh.copy_from_slice(&pre);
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

// ---------------------------------------------------------------- caches

#[derive(Debug, Clone)]
pub struct LayerCache {
    pub x1hat: Vec<f32>,
    pub xn1: Vec<f32>,
    pub rstd1: Vec<f32>,
    pub x2hat: Vec<f32>,
    pub xn2: Vec<f32>,
    pub rstd2: Vec<f32>,
    pub qhat: Vec<f32>,
    pub khat: Vec<f32>,
    pub rq: Vec<f32>,
    pub rk: Vec<f32>,
    pub v: Vec<f32>,
    pub beta: Vec<f32>,
    pub alpha: Vec<f32>,
    pub o: Vec<f32>,
    pub states_prev: Vec<f32>,
    pub err: Vec<f32>,
    pub ffn_a: Vec<f32>,
}

type FinalCache = (Vec<f32>, Vec<f32>);

thread_local! {
    static CACHE_POOL: std::cell::RefCell<Vec<LayerCache>> = const { std::cell::RefCell::new(Vec::new()) };
    static FINAL_POOL: std::cell::RefCell<Vec<FinalCache>> =
        const { std::cell::RefCell::new(Vec::new()) };
    static SCRATCH_POOL: std::cell::RefCell<Vec<Scratch>> = const { std::cell::RefCell::new(Vec::new()) };
}

/// Per-token/per-layer temporaries, pooled per worker thread so the
/// hot loop allocates nothing (was ~30 short-lived Vecs per token per
/// layer). Every field is fully overwritten before it is read within
/// a step; `resize_for` only guarantees capacity/shape.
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
    da: Vec<f32>,
    dxn2: Vec<f32>,
    dh1_norm: Vec<f32>,
    dh1: Vec<f32>,
    do_vec: Vec<f32>,
    dqhat: Vec<f32>,
    gk: Vec<f32>,
    ge: Vec<f32>,
    derr: Vec<f32>,
    dkhat: Vec<f32>,
    dxn1: Vec<f32>,
    dq: Vec<f32>,
    dk: Vec<f32>,
    dx_q: Vec<f32>,
    dx_k: Vec<f32>,
    dx_v: Vec<f32>,
    dh_norm: Vec<f32>,
    dxhat: Vec<f32>,
    dstate: Vec<f32>,
}

impl Scratch {
    fn take(d: usize, ffn: usize) -> Scratch {
        let mut s = SCRATCH_POOL
            .with(|p| p.borrow_mut().pop())
            .unwrap_or_default();
        s.resize_for(d, ffn);
        s
    }
    fn put(self) {
        SCRATCH_POOL.with(|p| p.borrow_mut().push(self));
    }
    fn resize_for(&mut self, d: usize, ffn: usize) {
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
            &mut self.dxn2,
            &mut self.dh1_norm,
            &mut self.dh1,
            &mut self.do_vec,
            &mut self.dqhat,
            &mut self.gk,
            &mut self.ge,
            &mut self.derr,
            &mut self.dkhat,
            &mut self.dxn1,
            &mut self.dq,
            &mut self.dk,
            &mut self.dx_q,
            &mut self.dx_k,
            &mut self.dx_v,
            &mut self.dh_norm,
            &mut self.dxhat,
        ] {
            v.resize(d, 0.0);
        }
        self.a.resize(ffn, 0.0);
        self.act.resize(ffn, 0.0);
        self.da.resize(ffn, 0.0);
        self.dstate.resize(d * d, 0.0);
    }
}

impl LayerCache {
    /// Reuse a worker's buffers: every slot is overwritten by the
    /// forward pass, so no re-zeroing (and no mmap/page-fault churn).
    fn resize_for(&mut self, t_len: usize, d: usize, ffn: usize) {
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
            (&mut self.states_prev, t_len * d * d),
            (&mut self.err, td),
            (&mut self.ffn_a, t_len * ffn),
        ] {
            v.resize(n, 0.0);
        }
    }
    fn zeros(t_len: usize, d: usize, ffn: usize) -> LayerCache {
        let td = t_len * d;
        LayerCache {
            x1hat: vec![0.0; td],
            xn1: vec![0.0; td],
            rstd1: vec![0.0; t_len],
            x2hat: vec![0.0; td],
            xn2: vec![0.0; td],
            rstd2: vec![0.0; t_len],
            qhat: vec![0.0; td],
            khat: vec![0.0; td],
            rq: vec![0.0; t_len],
            rk: vec![0.0; t_len],
            v: vec![0.0; td],
            beta: vec![0.0; t_len],
            alpha: vec![0.0; t_len],
            o: vec![0.0; td],
            states_prev: vec![0.0; t_len * d * d],
            err: vec![0.0; td],
            ffn_a: vec![0.0; t_len * ffn],
        }
    }
}

#[derive(Debug, Clone)]
pub struct SeqCache {
    pub layers: Vec<LayerCache>,
    pub xhat_final: Vec<f32>,
    pub rstd_final: Vec<f32>,
}

// ---------------------------------------------------------------- forward

/// One position of a layer step: input residual, index, output slot.
struct StepPos<'a> {
    h: &'a [f32],
    t: usize,
    out: &'a mut [f32],
}

fn layer_step(
    cfg: &Config,
    lp: &LayerParams,
    pos: StepPos<'_>,
    state: &mut [f32],
    cache: Option<&mut LayerCache>,
    s: &mut Scratch,
) {
    let StepPos { h, t, out: h_out } = pos;
    let d = cfg.d;
    let ffn = cfg.ffn;
    let rstd1 = rms_hat_into(h, &mut s.xhat);
    for (xn_i, (xh, g)) in s.xn.iter_mut().zip(s.xhat.iter().zip(lp.n1.iter())) {
        *xn_i = xh * g;
    }

    matvec_into(&s.xn, &lp.wq, d, d, &mut s.q);
    matvec_into(&s.xn, &lp.wk, d, d, &mut s.k);
    matvec_into(&s.xn, &lp.wv, d, d, &mut s.v);
    let rq = l2hat_into(&s.q, &mut s.qhat);
    let rk = l2hat_into(&s.k, &mut s.khat);
    let beta = sigmoid(dot(&lp.wb, &s.xn) + lp.bb);
    let alpha = sigmoid(dot(&lp.wa, &s.xn) + lp.ba);

    // Snapshot S_prev for backward, then decay in place.
    let mut cache = cache;
    if let Some(c) = cache.as_mut() {
        let dst = &mut c.states_prev[t * d * d..(t + 1) * d * d];
        dst.copy_from_slice(state);
    }
    // pass 1: pred = alpha * S_prev^T khat (no separate decay pass)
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
    // pass 2: S = alpha*S + beta*khat x err, and o = S^T qhat, fused.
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
    if let Some(c) = cache.as_mut() {
        let slot = t * d..(t + 1) * d;
        c.err[slot.clone()].copy_from_slice(&s.err);
        c.x1hat[slot.clone()].copy_from_slice(&s.xhat);
        c.xn1[slot.clone()].copy_from_slice(&s.xn);
        c.rstd1[t] = rstd1;
        c.qhat[slot.clone()].copy_from_slice(&s.qhat);
        c.khat[slot.clone()].copy_from_slice(&s.khat);
        c.rq[t] = rq;
        c.rk[t] = rk;
        c.v[slot.clone()].copy_from_slice(&s.v);
        c.beta[t] = beta;
        c.alpha[t] = alpha;
        c.o[slot].copy_from_slice(&s.o);
    }

    matvec_into(&s.o, &lp.wo, d, d, &mut s.attn);
    for i in 0..d {
        s.h1[i] = h[i] + s.attn[i];
    }

    let rstd2 = rms_hat_into(&s.h1, &mut s.x2hat);
    for (xn_i, (xh, g)) in s.xn2.iter_mut().zip(s.x2hat.iter().zip(lp.n2.iter())) {
        *xn_i = xh * g;
    }
    matvec_into(&s.xn2, &lp.w1, d, ffn, &mut s.a);
    for (act_i, a_i) in s.act.iter_mut().zip(s.a.iter()) {
        *act_i = silu(*a_i);
    }
    matvec_into(&s.act, &lp.w2, ffn, d, &mut s.f);

    if let Some(c) = cache.as_mut() {
        let slot = t * d..(t + 1) * d;
        c.x2hat[slot.clone()].copy_from_slice(&s.x2hat);
        c.xn2[slot.clone()].copy_from_slice(&s.xn2);
        c.rstd2[t] = rstd2;
        c.ffn_a[t * ffn..(t + 1) * ffn].copy_from_slice(&s.a);
    }

    for i in 0..d {
        h_out[i] = s.h1[i] + s.f[i];
    }
}

/// Tied-head logits for one position: out[j] = dot(emb[j], xn).
fn head_row(params: &Params, d: usize, xn: &[f32], out: &mut [f32]) {
    for (j, o) in out.iter_mut().enumerate() {
        *o = dot(&params.emb[j * d..(j + 1) * d], xn);
    }
}

/// Forward over a token sequence. Returns the final-normed hidden rows
/// [T][d] (input to the tied head) plus a cache when `want_cache`
/// (training). States start at zero. Head logits are not materialized
/// here: callers compute one target row at a time so the softmax row
/// stays in cache and non-target positions cost nothing.
pub fn forward_sequence(
    params: &Params,
    cfg: &Config,
    tokens: &[u32],
    want_cache: bool,
) -> (Vec<f32>, Option<SeqCache>) {
    let t_len = tokens.len();
    let d = cfg.d;
    // Looped depth: the same layer weights are applied several times,
    // each pass with its own fast-weight state and forward cache.
    let total_layers = cfg.layers * cfg.loops;
    let mut states: Vec<Vec<f32>> = (0..total_layers).map(|_| vec![0.0; d * d]).collect();
    let mut layer_caches: Vec<LayerCache> = if want_cache {
        let mut pooled = CACHE_POOL.with(|p| std::mem::take(&mut *p.borrow_mut()));
        pooled.truncate(total_layers);
        while pooled.len() < total_layers {
            pooled.push(LayerCache::zeros(0, d, cfg.ffn));
        }
        for c in pooled.iter_mut() {
            c.resize_for(t_len, d, cfg.ffn);
        }
        pooled
    } else {
        Vec::new()
    };
    let (mut xhat_final, mut rstd_final) = if want_cache {
        let (mut a, mut c) = FINAL_POOL
            .with(|p| p.borrow_mut().pop())
            .unwrap_or_default();
        a.resize(t_len * d, 0.0);
        c.resize(t_len, 0.0);
        (a, c)
    } else {
        (Vec::new(), Vec::new())
    };
    let mut xn_final = vec![0.0f32; t_len * d];
    let mut h = vec![0.0f32; d];
    let mut h_next = vec![0.0f32; d];
    let mut xf = vec![0.0f32; d];
    let mut xn = vec![0.0f32; d];
    let k = cfg.conv_k;
    let inv_k = if k > 0 { 1.0 / k as f32 } else { 0.0 };
    let mut conv_hist: Vec<Vec<f32>> = if k > 0 {
        (0..total_layers).map(|_| vec![0.0f32; k * d]).collect()
    } else {
        Vec::new()
    };
    let mut h_conv = vec![0.0f32; d];
    let mut scratch = Scratch::take(d, cfg.ffn);

    for t in 0..t_len {
        let id = tokens[t] as usize;
        h.copy_from_slice(&params.emb[id * d..(id + 1) * d]);
        if cfg.ngram_rows > 0 {
            let prev1 = if t >= 1 { tokens[t - 1] } else { 0 };
            let prev2 = if t >= 2 { tokens[t - 2] } else { 0 };
            let row = ngram_row(prev1, prev2, cfg.ngram_rows);
            for (dst, g) in h
                .iter_mut()
                .zip(params.ngram[row * d..(row + 1) * d].iter())
            {
                *dst += *g;
            }
        }
        for l in 0..total_layers {
            let h_src: &[f32] = if k > 0 {
                let hist = &mut conv_hist[l];
                let slot = (t % k) * d;
                for j in 0..d {
                    h_conv[j] = h[j] * inv_k;
                }
                for m in 1..k {
                    let prev = ((t + k - m) % k) * d;
                    for (dst, x) in h_conv.iter_mut().zip(hist[prev..prev + d].iter()) {
                        *dst += x * inv_k;
                    }
                }
                hist[slot..slot + d].copy_from_slice(&h);
                &h_conv
            } else {
                &h
            };
            if want_cache {
                let c = &mut layer_caches[l];
                layer_step(
                    cfg,
                    &params.layers[l % cfg.layers],
                    StepPos {
                        h: h_src,
                        t,
                        out: &mut h_next,
                    },
                    &mut states[l],
                    Some(c),
                    &mut scratch,
                );
            } else {
                layer_step(
                    cfg,
                    &params.layers[l % cfg.layers],
                    StepPos {
                        h: h_src,
                        t,
                        out: &mut h_next,
                    },
                    &mut states[l],
                    None,
                    &mut scratch,
                );
            }
            std::mem::swap(&mut h, &mut h_next);
        }
        let rstd = rms_hat_into(&h, &mut xf);
        for i in 0..d {
            xn[i] = xf[i] * params.final_norm[i];
        }
        if want_cache {
            xhat_final[t * d..(t + 1) * d].copy_from_slice(&xf);
            rstd_final[t] = rstd;
        }
        xn_final[t * d..(t + 1) * d].copy_from_slice(&xn);
    }
    scratch.put();
    let cache = if want_cache {
        Some(SeqCache {
            layers: layer_caches,
            xhat_final,
            rstd_final,
        })
    } else {
        None
    };
    (xn_final, cache)
}

/// Cross-entropy (sum, count) over masked target positions, no grads.
pub fn seq_loss(params: &Params, cfg: &Config, tokens: &[u32], mask: &[u32]) -> (f32, usize) {
    let (xn_final, _) = forward_sequence(params, cfg, tokens, false);
    let d = cfg.d;
    let mut row = vec![0.0f32; cfg.vocab];
    let mut sum = 0.0f32;
    let mut n = 0usize;
    for t in 0..tokens.len().saturating_sub(1) {
        if mask[t + 1] == 0 {
            continue;
        }
        head_row(params, d, &xn_final[t * d..(t + 1) * d], &mut row);
        let target = tokens[t + 1] as usize;
        let m = row.iter().cloned().fold(f32::NEG_INFINITY, f32::max);
        let denom: f32 = row.iter().map(|x| (x - m).exp()).sum();
        sum += m + denom.ln() - row[target];
        n += 1;
    }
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

fn layer_backward(
    cfg: &Config,
    lp: &LayerParams,
    gp: &mut LayerParams,
    cache: &LayerCache,
    s: &mut Scratch,
    dh: &mut [f32],
    t_len: usize,
) {
    let d = cfg.d;
    let ffn = cfg.ffn;
    s.dstate.fill(0.0); // grad wrt S at step t+1 (updated in place)

    for t in (0..t_len).rev() {
        let sl = t * d..(t + 1) * d;
        let dh2 = &dh[sl.clone()];
        let xn1 = &cache.xn1[sl.clone()];
        let xn2 = &cache.xn2[sl.clone()];
        let x1hat = &cache.x1hat[sl.clone()];
        let x2hat = &cache.x2hat[sl.clone()];
        let qhat = &cache.qhat[sl.clone()];
        let khat = &cache.khat[sl.clone()];
        let o = &cache.o[sl.clone()];
        let beta = cache.beta[t];
        let alpha = cache.alpha[t];
        let s_prev = &cache.states_prev[t * d * d..(t + 1) * d * d];

        // ---- FFN branch (df flows straight from dh2)
        let a_pre = &cache.ffn_a[t * ffn..(t + 1) * ffn];
        for i in 0..ffn {
            s.act[i] = silu(a_pre[i]);
        }
        outer_accum(&mut gp.w2, &s.act, dh2, d);
        matvec_t_into(dh2, &lp.w2, ffn, d, &mut s.da);
        for i in 0..ffn {
            s.da[i] *= silu_grad(a_pre[i]);
        }
        outer_accum(&mut gp.w1, xn2, &s.da, ffn);
        matvec_t_into(&s.da, &lp.w1, d, ffn, &mut s.dxn2);

        // ---- RMS2 backward -> grad wrt h1 (plus residual dh2)
        rms_backward_into(
            &s.dxn2,
            x2hat,
            cache.rstd2[t],
            &lp.n2,
            &mut gp.n2,
            &mut s.dxhat,
            &mut s.dh1_norm,
        );
        for i in 0..d {
            s.dh1[i] = dh2[i] + s.dh1_norm[i];
        }

        // ---- Attention output projection
        outer_accum(&mut gp.wo, o, &s.dh1, d);
        matvec_t_into(&s.dh1, &lp.wo, d, d, &mut s.do_vec);

        // ---- Delta recurrence backward (fused, row-contiguous).
        // err is cached from the forward pass; g carries dS in place.
        let err = &cache.err[sl.clone()];
        let do_err = dot(&s.do_vec, err);
        s.gk.fill(0.0);
        let mut gsp = 0.0f32;
        for i in 0..d {
            let srow = &s_prev[i * d..(i + 1) * d];
            let grow = &mut s.dstate[i * d..(i + 1) * d];
            let (qi, ki) = (qhat[i], khat[i]);
            s.dqhat[i] = alpha * dot(&s.do_vec, srow) + beta * ki * do_err;
            for (gj, dj) in grow.iter_mut().zip(s.do_vec.iter()) {
                *gj += qi * dj;
            }
            for (a, gj) in s.gk.iter_mut().zip(grow.iter()) {
                *a += ki * gj;
            }
            s.ge[i] = dot(grow, err);
            gsp += dot(grow, srow);
        }
        for i in 0..d {
            s.derr[i] = beta * s.gk[i];
        }
        let dbeta = dot(&s.gk, err);
        let mut sdsum = 0.0f32;
        for i in 0..d {
            let srow = &s_prev[i * d..(i + 1) * d];
            let grow = &mut s.dstate[i * d..(i + 1) * d];
            let ki = khat[i];
            let sd = dot(srow, &s.derr);
            s.dkhat[i] = beta * s.ge[i] - alpha * sd;
            sdsum += ki * sd;
            for (gj, ej) in grow.iter_mut().zip(s.derr.iter()) {
                *gj = alpha * (*gj - ki * ej);
            }
        }
        let dalpha = gsp - sdsum;

        // ---- Gates
        s.dxn1.fill(0.0);
        let dzb = dbeta * beta * (1.0 - beta);
        gp.bb += dzb;
        let dza = dalpha * alpha * (1.0 - alpha);
        gp.ba += dza;
        for i in 0..d {
            gp.wb[i] += dzb * xn1[i];
            gp.wa[i] += dza * xn1[i];
            s.dxn1[i] += dzb * lp.wb[i] + dza * lp.wa[i];
        }

        // ---- q/k l2 backward, then projections (dv was a clone of derr)
        l2_backward_into(&s.dqhat, qhat, cache.rq[t], &mut s.dq);
        l2_backward_into(&s.dkhat, khat, cache.rk[t], &mut s.dk);
        outer_accum(&mut gp.wq, xn1, &s.dq, d);
        outer_accum(&mut gp.wk, xn1, &s.dk, d);
        outer_accum(&mut gp.wv, xn1, &s.derr, d);
        matvec_t_into(&s.dq, &lp.wq, d, d, &mut s.dx_q);
        matvec_t_into(&s.dk, &lp.wk, d, d, &mut s.dx_k);
        matvec_t_into(&s.derr, &lp.wv, d, d, &mut s.dx_v);
        for i in 0..d {
            s.dxn1[i] += s.dx_q[i] + s.dx_k[i] + s.dx_v[i];
        }

        // ---- RMS1 backward + residual identity (h1 = h + attn)
        rms_backward_into(
            &s.dxn1,
            x1hat,
            cache.rstd1[t],
            &lp.n1,
            &mut gp.n1,
            &mut s.dxhat,
            &mut s.dh_norm,
        );
        for i in 0..d {
            dh[t * d + i] = s.dh_norm[i] + s.dh1[i];
        }
    }
}

/// Forward+backward for one sequence. Returns (loss_sum, n_targets).
/// Gradients accumulate into `grads`, scaled by `scale` (pass
/// 1/(n_targets * batch_weight) style scaling from the caller via the
/// dlogits scale computed here as `inv_n`).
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
    let (xn_final, cache) = forward_sequence(params, cfg, tokens, true);
    let cache = cache.expect("cache requested");

    // Fused head pass: one target at a time, computing the logit row,
    // the cross-entropy loss, softmax and dlog in a single [vocab]
    // buffer (L1-resident), plus head grads and final-norm inputs.
    let mut dh = vec![0.0f32; t_len * d];
    let mut dxn_final = vec![0.0f32; t_len * d];
    let mut row = vec![0.0f32; cfg.vocab];
    let mut dlog = vec![0.0f32; cfg.vocab];
    let mut loss_sum = 0.0f32;
    let mut n = 0usize;
    for t in 0..t_len.saturating_sub(1) {
        if mask[t + 1] == 0 {
            continue;
        }
        let xn = &xn_final[t * d..(t + 1) * d];
        head_row(params, d, xn, &mut row);
        let target = tokens[t + 1] as usize;
        let m = row.iter().cloned().fold(f32::NEG_INFINITY, f32::max);
        let mut denom = 0.0f32;
        for (dj, x) in dlog.iter_mut().zip(row.iter()) {
            let e = (x - m).exp();
            *dj = e;
            denom += e;
        }
        loss_sum += m + denom.ln() - row[target];
        n += 1;
        let inv = inv_n / denom;
        let dxn_t = &mut dxn_final[t * d..(t + 1) * d];
        for (j, dj) in dlog.iter_mut().enumerate() {
            *dj = (*dj * inv) - if j == target { inv_n } else { 0.0 };
            let dj = *dj;
            let erow = &params.emb[j * d..(j + 1) * d];
            let grow = &mut grads.emb[j * d..(j + 1) * d];
            for ((g, x), (dx, e)) in grow
                .iter_mut()
                .zip(xn.iter())
                .zip(dxn_t.iter_mut().zip(erow.iter()))
            {
                *g += dj * x;
                *dx += dj * e;
            }
        }
    }
    if n == 0 {
        // Return the pooled caches before the early exit.
        let SeqCache {
            layers,
            xhat_final,
            rstd_final,
        } = cache;
        CACHE_POOL.with(|p| *p.borrow_mut() = layers);
        FINAL_POOL.with(|p| p.borrow_mut().push((xhat_final, rstd_final)));
        return (0.0, 0);
    }
    // Final RMSNorm backward (per position).
    let mut dx = vec![0.0f32; d];
    let mut dxhat = vec![0.0f32; d];
    for t in 0..t_len {
        let sl = t * d..(t + 1) * d;
        rms_backward_into(
            &dxn_final[sl.clone()],
            &cache.xhat_final[sl.clone()],
            cache.rstd_final[t],
            &params.final_norm,
            &mut grads.final_norm,
            &mut dxhat,
            &mut dx,
        );
        dh[sl].copy_from_slice(&dx);
    }
    // Embedding input grads (scatter) are added after the layer stack
    // backward has produced grads wrt the embedding output per position:
    // dh currently holds grad wrt last layer output = embedding output
    // of the FIRST layer input? No: dh is grad wrt residual stream
    // entering layer 0 after backward through all layers (each layer
    // backward consumed its block output grad). Embedding scatter below.
    // Shared weights: each pass has its own cache but accumulates into
    // the same parameter gradients, so looping needs no new derivative.
    let mut scratch = Scratch::take(d, cfg.ffn);
    for l in (0..cfg.layers * cfg.loops).rev() {
        layer_backward(
            cfg,
            &params.layers[l % cfg.layers],
            &mut grads.layers[l % cfg.layers],
            &cache.layers[l],
            &mut scratch,
            &mut dh,
            t_len,
        );
        if cfg.conv_k > 0 {
            conv_backward_into(&mut dh, cfg.conv_k, d, t_len);
        }
    }
    scratch.put();
    if cfg.ngram_rows > 0 {
        let rows = cfg.ngram_rows;
        for t in 0..t_len {
            let prev1 = if t >= 1 { tokens[t - 1] } else { 0 };
            let prev2 = if t >= 2 { tokens[t - 2] } else { 0 };
            let row = ngram_row(prev1, prev2, rows);
            for j in 0..d {
                grads.ngram[row * d + j] += dh[t * d + j];
            }
        }
    }
    for t in 0..t_len {
        let id = tokens[t] as usize;
        for i in 0..d {
            grads.emb[id * d + i] += dh[t * d + i];
        }
    }
    let SeqCache {
        layers,
        xhat_final,
        rstd_final,
    } = cache;
    CACHE_POOL.with(|p| *p.borrow_mut() = layers);
    FINAL_POOL.with(|p| p.borrow_mut().push((xhat_final, rstd_final)));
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
        let upd = |p: &mut [f32], g: &[f32], m: &mut [f32], v: &mut [f32], apply_wd: bool| {
            for i in 0..p.len() {
                m[i] = b1 * m[i] + (1.0 - b1) * g[i];
                v[i] = b2 * v[i] + (1.0 - b2) * g[i] * g[i];
                let mh = m[i] / bc1;
                let vh = v[i] / bc2;
                let decay = if apply_wd { wd * lr * p[i] } else { 0.0 };
                p[i] -= lr * mh / (vh.sqrt() + 1e-8) + decay;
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
    let mut scratch = Scratch::take(d, cfg.ffn);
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
        layer_step(
            cfg,
            &params.layers[l % cfg.layers],
            StepPos {
                h: h_src,
                t: 0,
                out: &mut h_next,
            },
            &mut state.states[l],
            None,
            &mut scratch,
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
        assert_eq!(param_count_for(13, 8, 2), {
            // param_count_for assumes the train-time ffn = 4*d shape.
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
    fn save_load_roundtrip() {
        let mut cfg = tiny_cfg();
        cfg.loops = 2;
        let mut rng = Rng::new(7);
        // The checkpoint header vocab must equal the tokenizer size
        // (load enforces it), so size the config from the built
        // tokenizer instead of the requested build size.
        let tok = Tokenizer::build_from_counts(
            &crate::tokenizer::atom_counts(&["hello world test".to_string()]),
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

    const BOS_ID_FOR_TEST: u32 = 1;
}
