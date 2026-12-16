use std::collections::HashMap;
use std::fs;
use std::path::{Path, PathBuf};

const PAD_ID: u32 = 0;
const BOS_ID: u32 = 1;
const EOS_ID: u32 = 2;
const SEP_ID: u32 = 3;
const THINK_ID: u32 = 4;
const EPS: f32 = 1e-5;

#[derive(Clone)]
pub struct ModelEntry {
    pub label: String,
    pub path: PathBuf,
}

#[derive(Clone)]
struct Tokenizer {
    vocab: Vec<String>,
    map: HashMap<String, u32>,
}

impl Tokenizer {
    fn from_vocab(vocab: Vec<String>) -> Tokenizer {
        let mut map = HashMap::new();
        for (index, token) in vocab.iter().enumerate() {
            map.insert(token.clone(), index as u32);
        }
        Tokenizer { vocab, map }
    }

    fn encode(&self, text: &str) -> Vec<u32> {
        let mut out = Vec::new();
        for atom in atomize(text) {
            if let Some(&id) = self.map.get(&atom) {
                out.push(id);
            } else {
                for ch in atom.chars() {
                    out.push(self.map.get(&ch.to_string()).copied().unwrap_or(PAD_ID));
                }
            }
        }
        out
    }

    fn decode(&self, ids: &[u32]) -> String {
        let mut out = String::new();
        for &id in ids {
            match self.vocab.get(id as usize) {
                Some(token)
                    if !matches!(
                        token.as_str(),
                        "<pad>" | "<bos>" | "<eos>" | "<sep>" | "<think>"
                    ) =>
                {
                    out.push_str(token);
                }
                _ => {}
            }
        }
        out
    }
}

fn atomize(text: &str) -> Vec<String> {
    let chars: Vec<char> = text.chars().collect();
    let mut out = Vec::new();
    let mut i = 0usize;
    while i < chars.len() {
        let c = chars[i];
        if c.is_ascii_alphanumeric() || c == '_' || c == '\'' || c == '.' {
            let start = i;
            while i < chars.len()
                && (chars[i].is_ascii_alphanumeric()
                    || chars[i] == '_'
                    || chars[i] == '\''
                    || chars[i] == '.')
            {
                i += 1;
            }
            out.push(chars[start..i].iter().collect());
        } else if c == ' ' {
            let start = i;
            while i < chars.len() && chars[i] == ' ' {
                i += 1;
            }
            out.push(chars[start..i].iter().collect());
        } else {
            out.push(c.to_string());
            i += 1;
        }
    }
    out
}

#[derive(Debug, Clone, Copy)]
struct Config {
    vocab: usize,
    d: usize,
    layers: usize,
    ffn: usize,
}

#[derive(Clone)]
struct LayerParams {
    wq: Vec<f32>,
    wk: Vec<f32>,
    wv: Vec<f32>,
    wo: Vec<f32>,
    wb: Vec<f32>,
    wa: Vec<f32>,
    bb: f32,
    ba: f32,
    n1: Vec<f32>,
    w1: Vec<f32>,
    w2: Vec<f32>,
    n2: Vec<f32>,
}

#[derive(Clone)]
struct Params {
    emb: Vec<f32>,
    layers: Vec<LayerParams>,
    final_norm: Vec<f32>,
}

impl Params {
    fn load(path: &Path) -> Result<(Config, Params, Tokenizer), String> {
        let data = fs::read(path).map_err(|e| format!("cannot read {}: {e}", path.display()))?;
        let mut pos = 0usize;
        let take = |pos: &mut usize, n: usize| -> Result<&[u8], String> {
            let end = pos.checked_add(n).ok_or("checkpoint overflow")?;
            let slice = data
                .get(*pos..end)
                .ok_or_else(|| "checkpoint truncated".to_string())?;
            *pos = end;
            Ok(slice)
        };
        if take(&mut pos, 6)? != b"TMDL1\0" {
            return Err("checkpoint bad magic".into());
        }
        let mut dims = [0usize; 4];
        for value in dims.iter_mut() {
            let bytes = take(&mut pos, 4)?;
            *value = u32::from_le_bytes([bytes[0], bytes[1], bytes[2], bytes[3]]) as usize;
        }
        let cfg = Config {
            vocab: dims[0],
            d: dims[1],
            layers: dims[2],
            ffn: dims[3],
        };
        let bytes = take(&mut pos, 4)?;
        let ntok = u32::from_le_bytes([bytes[0], bytes[1], bytes[2], bytes[3]]) as usize;
        if ntok > 1_000_000 {
            return Err(format!("checkpoint vocab count {ntok} is implausible"));
        }
        let mut vocab = Vec::with_capacity(ntok);
        for _ in 0..ntok {
            let len_bytes = take(&mut pos, 4)?;
            let len = u32::from_le_bytes([len_bytes[0], len_bytes[1], len_bytes[2], len_bytes[3]])
                as usize;
            let token = std::str::from_utf8(take(&mut pos, len)?)
                .map_err(|_| "checkpoint token not utf8".to_string())?;
            vocab.push(token.to_string());
        }
        if cfg.vocab != vocab.len() {
            return Err(format!(
                "checkpoint header vocab {} != tokenizer size {}",
                cfg.vocab,
                vocab.len()
            ));
        }
        let read_f32s = |pos: &mut usize, n: usize| -> Result<Vec<f32>, String> {
            let bytes = take(pos, n.checked_mul(4).ok_or("float count overflow")?)?;
            let mut values = Vec::with_capacity(n);
            for chunk in bytes.chunks(4) {
                values.push(f32::from_le_bytes([chunk[0], chunk[1], chunk[2], chunk[3]]));
            }
            Ok(values)
        };
        let emb = read_f32s(
            &mut pos,
            cfg.vocab.checked_mul(cfg.d).ok_or("embedding overflow")?,
        )?;
        let mut layers = Vec::new();
        for _ in 0..cfg.layers {
            let wq = read_f32s(&mut pos, cfg.d.checked_mul(cfg.d).ok_or("wq overflow")?)?;
            let wk = read_f32s(&mut pos, cfg.d.checked_mul(cfg.d).ok_or("wk overflow")?)?;
            let wv = read_f32s(&mut pos, cfg.d.checked_mul(cfg.d).ok_or("wv overflow")?)?;
            let wo = read_f32s(&mut pos, cfg.d.checked_mul(cfg.d).ok_or("wo overflow")?)?;
            let wb = read_f32s(&mut pos, cfg.d)?;
            let wa = read_f32s(&mut pos, cfg.d)?;
            let bytes = take(&mut pos, 4)?;
            let bb = f32::from_le_bytes([bytes[0], bytes[1], bytes[2], bytes[3]]);
            let bytes = take(&mut pos, 4)?;
            let ba = f32::from_le_bytes([bytes[0], bytes[1], bytes[2], bytes[3]]);
            let n1 = read_f32s(&mut pos, cfg.d)?;
            let w1 = read_f32s(&mut pos, cfg.d.checked_mul(cfg.ffn).ok_or("w1 overflow")?)?;
            let w2 = read_f32s(&mut pos, cfg.ffn.checked_mul(cfg.d).ok_or("w2 overflow")?)?;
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
                layers,
                final_norm,
            },
            Tokenizer::from_vocab(vocab),
        ))
    }
}

fn sigmoid(x: f32) -> f32 {
    1.0 / (1.0 + (-x).exp())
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
    let mut sum: f32 = acc.iter().sum();
    for (x, y) in ra.iter().zip(rb.iter()) {
        sum += x * y;
    }
    sum
}

fn matvec(x: &[f32], w: &[f32], d_in: usize, d_out: usize) -> Vec<f32> {
    let mut out = vec![0.0f32; d_out];
    for i in 0..d_in {
        let xi = x[i];
        let row = &w[i * d_out..(i + 1) * d_out];
        for (target, weight) in out.iter_mut().zip(row.iter()) {
            *target += xi * weight;
        }
    }
    out
}

fn rms_hat(x: &[f32], out: &mut [f32]) {
    let d = x.len() as f32;
    let mut mean_square = 0.0f32;
    for value in x {
        mean_square += value * value;
    }
    mean_square /= d;
    let rstd = 1.0 / (mean_square + EPS).sqrt();
    for (target, value) in out.iter_mut().zip(x.iter()) {
        *target = value * rstd;
    }
}

fn l2hat(x: &[f32]) -> Vec<f32> {
    let norm = (dot(x, x) + EPS).sqrt();
    x.iter().map(|value| value / norm).collect()
}

fn layer_step(cfg: Config, lp: &LayerParams, h: &[f32], state: &mut [f32], h_out: &mut [f32]) {
    let d = cfg.d;
    let ffn = cfg.ffn;
    let mut xhat = vec![0.0f32; d];
    rms_hat(h, &mut xhat);
    let xn: Vec<f32> = xhat.iter().zip(lp.n1.iter()).map(|(x, g)| x * g).collect();
    let q = matvec(&xn, &lp.wq, d, d);
    let k = matvec(&xn, &lp.wk, d, d);
    let v = matvec(&xn, &lp.wv, d, d);
    let qhat = l2hat(&q);
    let khat = l2hat(&k);
    let beta = sigmoid(dot(&lp.wb, &xn) + lp.bb);
    let alpha = sigmoid(dot(&lp.wa, &xn) + lp.ba);
    let mut pred = vec![0.0f32; d];
    for i in 0..d {
        let ki = khat[i];
        let row = &state[i * d..(i + 1) * d];
        for (target, value) in pred.iter_mut().zip(row.iter()) {
            *target += ki * value;
        }
    }
    let err: Vec<f32> = (0..d).map(|j| v[j] - alpha * pred[j]).collect();
    let mut o = vec![0.0f32; d];
    for i in 0..d {
        let factor = beta * khat[i];
        let qi = qhat[i];
        let row = &mut state[i * d..(i + 1) * d];
        for ((value, error), target) in row.iter_mut().zip(err.iter()).zip(o.iter_mut()) {
            let next = alpha * *value + factor * error;
            *value = next;
            *target += qi * next;
        }
    }
    let attn = matvec(&o, &lp.wo, d, d);
    let h1: Vec<f32> = (0..d).map(|i| h[i] + attn[i]).collect();
    let mut x2hat = vec![0.0f32; d];
    rms_hat(&h1, &mut x2hat);
    let xn2: Vec<f32> = x2hat.iter().zip(lp.n2.iter()).map(|(x, g)| x * g).collect();
    let a = matvec(&xn2, &lp.w1, d, ffn);
    let act: Vec<f32> = a.iter().map(|value| value * sigmoid(*value)).collect();
    let ffn_out = matvec(&act, &lp.w2, ffn, d);
    for i in 0..d {
        h_out[i] = h1[i] + ffn_out[i];
    }
}

pub struct GenState {
    states: Vec<Vec<f32>>,
}

impl GenState {
    fn new(cfg: Config) -> GenState {
        GenState {
            states: (0..cfg.layers)
                .map(|_| vec![0.0f32; cfg.d * cfg.d])
                .collect(),
        }
    }
}

fn step_token(params: &Params, cfg: Config, token: u32, state: &mut GenState) -> Vec<f32> {
    let d = cfg.d;
    let id = token as usize;
    let mut h = params.emb[id * d..(id + 1) * d].to_vec();
    let mut h_next = vec![0.0f32; d];
    for layer in 0..cfg.layers {
        layer_step(
            cfg,
            &params.layers[layer],
            &h,
            &mut state.states[layer],
            &mut h_next,
        );
        std::mem::swap(&mut h, &mut h_next);
    }
    let mut xhat = vec![0.0f32; d];
    rms_hat(&h, &mut xhat);
    let xn: Vec<f32> = xhat
        .iter()
        .zip(params.final_norm.iter())
        .map(|(value, gain)| value * gain)
        .collect();
    (0..cfg.vocab)
        .map(|id| dot(&params.emb[id * d..(id + 1) * d], &xn))
        .collect()
}

fn penalizable(tok: &Tokenizer, id: u32) -> bool {
    let Some(text) = tok.vocab.get(id as usize) else {
        return false;
    };
    let core = text.trim();
    if core.len() <= 2 || !core.chars().any(|c| c.is_ascii_alphabetic()) {
        return false;
    }
    !matches!(
        core.to_ascii_lowercase().as_str(),
        "the" | "a" | "an" | "is" | "are" | "of" | "to" | "and" | "in" | "it" | "so"
    )
}

pub struct Model {
    cfg: Config,
    params: Params,
    tok: Tokenizer,
}

impl Model {
    pub fn load(path: &Path) -> Result<Model, String> {
        let (cfg, params, tok) = Params::load(path)?;
        Ok(Model { cfg, params, tok })
    }

    pub fn start(&self, prompt: &str, max_tokens: usize) -> Generator {
        let mut state = GenState::new(self.cfg);
        // Training packs each row as [bos] prompt [sep] answer, so the
        // prompt crosses that same boundary before the first sampled token.
        step_token(&self.params, self.cfg, BOS_ID, &mut state);
        for id in self.tok.encode(prompt) {
            step_token(&self.params, self.cfg, id, &mut state);
        }
        let logits = step_token(&self.params, self.cfg, SEP_ID, &mut state);
        Generator {
            cfg: self.cfg,
            params: self.params.clone(),
            tok: self.tok.clone(),
            state,
            logits,
            generated: Vec::new(),
            max_tokens,
            ended: false,
        }
    }
}

pub struct Generator {
    cfg: Config,
    params: Params,
    tok: Tokenizer,
    state: GenState,
    logits: Vec<f32>,
    generated: Vec<u32>,
    max_tokens: usize,
    ended: bool,
}

impl Generator {
    pub fn advance(&mut self, count: usize) -> (String, bool) {
        let mut out = String::new();
        for _ in 0..count {
            if self.ended || self.generated.len() >= self.max_tokens {
                self.ended = true;
                break;
            }
            let next = self.sample();
            if next == EOS_ID {
                self.ended = true;
                break;
            }
            self.generated.push(next);
            out.push_str(&self.tok.decode(&[next]));
            self.logits = step_token(&self.params, self.cfg, next, &mut self.state);
        }
        (out, self.ended)
    }

    fn sample(&self) -> u32 {
        let mut best = 0usize;
        let mut best_value = f32::NEG_INFINITY;
        // Short atoms and function words carry the grammar; penalizing
        // them makes greedy decoding stall on punctuation instead.
        let mut seen: Vec<u32> = Vec::new();
        for &id in &self.generated {
            if !seen.contains(&id) && penalizable(&self.tok, id) {
                seen.push(id);
            }
        }
        for (id, &raw) in self.logits.iter().enumerate().take(self.cfg.vocab) {
            if matches!(id as u32, PAD_ID | BOS_ID | THINK_ID) {
                continue;
            }
            let mut value = raw;
            if seen.contains(&(id as u32)) {
                if value > 0.0 {
                    value /= 1.15;
                } else {
                    value *= 1.15;
                }
            }
            if value > best_value {
                best_value = value;
                best = id;
            }
        }
        best as u32
    }
}

pub fn runs_dir() -> Option<PathBuf> {
    // Discovery happens at startup so checkpoints from future training
    // jobs appear in the selector without rebuilding this app.
    let candidates = [
        std::env::var("DATASET_RUNS")
            .ok()
            .map(PathBuf::from)
            .unwrap_or_default(),
        PathBuf::from("models/runs"),
        PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../../models/runs"),
    ];
    candidates.into_iter().find(|path| path.is_dir())
}

fn version(label: &str) -> u32 {
    let digits: String = label
        .trim_start_matches('v')
        .chars()
        .take_while(|c| c.is_ascii_digit())
        .collect();
    digits.parse().unwrap_or(0)
}

fn walk(dir: &Path, root: &Path, out: &mut Vec<ModelEntry>) {
    let Ok(entries) = fs::read_dir(dir) else {
        return;
    };
    let mut paths: Vec<PathBuf> = entries
        .filter_map(|entry| entry.ok().map(|e| e.path()))
        .collect();
    paths.sort();
    for path in paths {
        if path.is_dir() {
            walk(&path, root, out);
        } else if path.extension().and_then(|ext| ext.to_str()) == Some("bin") {
            let relative = path
                .strip_prefix(root)
                .unwrap_or(path.as_path())
                .to_string_lossy()
                .replace('\\', "/");
            out.push(ModelEntry {
                label: relative.trim_end_matches(".bin").to_string(),
                path,
            });
        }
    }
}

pub fn list_models() -> Vec<ModelEntry> {
    let Some(root) = runs_dir() else {
        return Vec::new();
    };
    let mut models = Vec::new();
    walk(&root, &root, &mut models);
    models.sort_by(|a, b| {
        version(&b.label)
            .cmp(&version(&a.label))
            .then_with(|| a.label.cmp(&b.label))
    });
    models
}

pub fn fallback(prompt: &str) -> String {
    let text = prompt.trim();
    if text.is_empty() {
        return "Type something and I'll answer.".to_string();
    }
    let words: Vec<&str> = text.split_whitespace().collect();
    let topic = words
        .iter()
        .rev()
        .find(|word| word.len() > 3 && !"about with that this what how why your".contains(*word))
        .copied()
        .unwrap_or("that");
    let lower = text.to_lowercase();
    if lower.contains('?') {
        format!("I can talk about {topic}. What would you like to know?")
    } else if lower.contains("thank") {
        format!("You're welcome. I'm glad I could help with {topic}.")
    } else {
        format!("I hear you. Tell me more about {topic}.")
    }
}
