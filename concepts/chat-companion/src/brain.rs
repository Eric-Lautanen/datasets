use crate::harness;
use chat_companion::model::{self, Config, GenState, Params};
use chat_companion::tokenizer::{self, Tokenizer};
use std::fs;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicBool, Ordering};

pub const MAX_TOKENS: usize = 256;
pub const MAX_THINK_TOKENS: usize = 64;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum StopReason {
    Eos,
    Cap,
}

impl StopReason {
    pub fn label(self) -> &'static str {
        match self {
            StopReason::Eos => "stopped: EOS",
            StopReason::Cap => "stopped: cap 256",
        }
    }
}

#[derive(Debug)]
pub enum StreamEvent {
    Reasoning(String),
    Token(String),
    Done(StopReason),
}

#[derive(Clone)]
pub struct ModelEntry {
    pub label: String,
    pub path: PathBuf,
}

pub struct Model {
    cfg: Config,
    params: Params,
    tok: Tokenizer,
    thinking_as_target: bool,
}

/// Read the run metadata beside a checkpoint. Checkpoints from runs that
/// did not train thinking targets must stay on the answer-only path.
fn thinking_as_target(path: &Path) -> bool {
    let Some(dir) = path.parent() else {
        return false;
    };
    let Ok(meta) = fs::read_to_string(dir.join("meta.txt")) else {
        return false;
    };
    meta.lines()
        .any(|line| line.trim() == "thinking_as_target=true")
}

impl Model {
    pub fn load(path: &Path) -> Result<Model, String> {
        let thinking_as_target = thinking_as_target(path);
        let (cfg, params, tok) = Params::load(path)?;
        Ok(Model {
            cfg,
            params,
            tok,
            thinking_as_target,
        })
    }

    pub fn start_segments(&self, segments: &[String], max_tokens: usize) -> Generator {
        self.start_segments_cancellable(segments, max_tokens, &AtomicBool::new(false))
            .expect("prompt is not cancelled")
    }

    /// Prompt segments are encoded exactly like a packed row: [bos], then
    /// each segment followed by [sep]. The last [sep] opens the reply.
    pub fn start_segments_cancellable(
        &self,
        segments: &[String],
        max_tokens: usize,
        cancel: &AtomicBool,
    ) -> Option<Generator> {
        self.start_impl(segments, max_tokens, 0, cancel)
    }

    /// Like start_segments_cancellable, but when the run trained thinking
    /// targets and the vocab has the thinking marker, it feeds that marker
    /// and generates a reasoning segment up to [sep], then the answer.
    pub fn start_reasoning_segments_cancellable(
        &self,
        segments: &[String],
        max_tokens: usize,
        max_think_tokens: usize,
        cancel: &AtomicBool,
    ) -> Option<Generator> {
        self.start_impl(segments, max_tokens, max_think_tokens, cancel)
    }

    fn start_impl(
        &self,
        segments: &[String],
        max_tokens: usize,
        max_think_tokens: usize,
        cancel: &AtomicBool,
    ) -> Option<Generator> {
        if cancel.load(Ordering::Relaxed) {
            return None;
        }
        let with_think =
            max_think_tokens > 0 && self.thinking_as_target && self.tok.think_id().is_some();
        let ids = prefill_ids(&self.tok, segments, with_think);
        let mut state = GenState::new(&self.cfg);
        let mut logits = Vec::new();
        for id in ids {
            if cancel.load(Ordering::Relaxed) {
                return None;
            }
            logits = model::step_token(&self.params, &self.cfg, id, &mut state);
        }
        Some(Generator {
            cfg: self.cfg,
            params: self.params.clone(),
            tok: self.tok.clone(),
            state,
            logits,
            generated: Vec::new(),
            max_tokens,
            stop: None,
            stage: if with_think {
                Stage::Reasoning
            } else {
                Stage::Answer
            },
            think_left: if with_think { max_think_tokens } else { 0 },
        })
    }
}

fn prompt_ids(tok: &Tokenizer, segments: &[String]) -> Vec<u32> {
    let mut ids = vec![tokenizer::BOS_ID];
    for (index, segment) in segments.iter().enumerate() {
        // Packing encodes the fixed system marker separately from the
        // system text, so keep that token boundary here too.
        if index == 0 && segments.len() > 1 {
            if let Some(system) = segment.strip_prefix(harness::SYSTEM_MARKER) {
                ids.extend(tok.encode(harness::SYSTEM_MARKER));
                ids.extend(tok.encode(system));
                ids.push(tokenizer::SEP_ID);
                continue;
            }
        }
        ids.extend(tok.encode(segment));
        ids.push(tokenizer::SEP_ID);
    }
    if segments.is_empty() {
        ids.push(tokenizer::SEP_ID);
    }
    ids
}

fn prefill_ids(tok: &Tokenizer, segments: &[String], with_think: bool) -> Vec<u32> {
    let mut ids = prompt_ids(tok, segments);
    if with_think {
        if let Some(id) = tok.think_id() {
            ids.push(id);
        }
    }
    ids
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Stage {
    Reasoning,
    Answer,
}

pub struct Generator {
    cfg: Config,
    params: Params,
    tok: Tokenizer,
    state: GenState,
    logits: Vec<f32>,
    generated: Vec<u32>,
    max_tokens: usize,
    stop: Option<StopReason>,
    stage: Stage,
    think_left: usize,
}

impl Generator {
    /// One streamed event: reasoning text, answer text, or the final stop.
    pub fn next_event(&mut self) -> StreamEvent {
        loop {
            if let Some(reason) = self.stop {
                return StreamEvent::Done(reason);
            }
            match self.stage {
                Stage::Reasoning => {
                    if self.think_left == 0 {
                        self.finish_reasoning();
                        continue;
                    }
                    let next = self.sample();
                    if next == tokenizer::EOS_ID {
                        self.stop = Some(StopReason::Eos);
                        return StreamEvent::Done(StopReason::Eos);
                    }
                    if next == tokenizer::SEP_ID {
                        self.finish_reasoning();
                        continue;
                    }
                    self.think_left -= 1;
                    self.generated.push(next);
                    let piece = self.tok.decode(&[next]);
                    self.logits = model::step_token(&self.params, &self.cfg, next, &mut self.state);
                    return StreamEvent::Reasoning(piece);
                }
                Stage::Answer => {
                    if self.generated.len() >= self.max_tokens {
                        self.stop = Some(StopReason::Cap);
                        return StreamEvent::Done(StopReason::Cap);
                    }
                    let next = self.sample();
                    if next == tokenizer::EOS_ID {
                        self.stop = Some(StopReason::Eos);
                        return StreamEvent::Done(StopReason::Eos);
                    }
                    self.generated.push(next);
                    let piece = self.tok.decode(&[next]);
                    self.logits = model::step_token(&self.params, &self.cfg, next, &mut self.state);
                    return StreamEvent::Token(piece);
                }
            }
        }
    }

    fn finish_reasoning(&mut self) {
        self.stage = Stage::Answer;
        self.generated.clear();
        self.logits =
            model::step_token(&self.params, &self.cfg, tokenizer::SEP_ID, &mut self.state);
    }

    pub fn advance(&mut self, count: usize) -> (String, Option<StopReason>) {
        let mut out = String::new();
        for _ in 0..count {
            match self.next_event() {
                StreamEvent::Reasoning(piece) | StreamEvent::Token(piece) => out.push_str(&piece),
                StreamEvent::Done(_) => break,
            }
            if self.stop.is_some() {
                break;
            }
        }
        (out, self.stop)
    }

    fn sample(&self) -> u32 {
        // Same greedy path as models/src/main.rs: CTRL-style repetition
        // penalty at 1.15 on content tokens already generated, specials
        // masked, then the argmax (lowest id wins ties).
        let mut adj = self.logits.clone();
        let mut seen: Vec<u32> = Vec::new();
        for &id in &self.generated {
            if !seen.contains(&id) && model::penalizable(&self.tok, id) {
                seen.push(id);
            }
        }
        for id in seen {
            if let Some(logit) = adj.get_mut(id as usize) {
                if *logit > 0.0 {
                    *logit /= 1.15;
                } else {
                    *logit *= 1.15;
                }
            }
        }
        for special in [tokenizer::PAD_ID, tokenizer::BOS_ID, tokenizer::THINK_ID] {
            if let Some(logit) = adj.get_mut(special as usize) {
                *logit = f32::NEG_INFINITY;
            }
        }
        let mut best = 0usize;
        for i in 1..adj.len() {
            if adj[i] > adj[best] {
                best = i;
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

pub fn fallback() -> String {
    "No model is loaded.".to_string()
}

#[cfg(test)]
mod tests {
    use super::*;
    use chat_companion::model::Rng;

    fn greedy_reference(model: &Model, prompt: &str, max_tokens: usize) -> String {
        let mut state = GenState::new(&model.cfg);
        model::step_token(&model.params, &model.cfg, tokenizer::BOS_ID, &mut state);
        for id in model.tok.encode(prompt) {
            model::step_token(&model.params, &model.cfg, id, &mut state);
        }
        let mut logits =
            model::step_token(&model.params, &model.cfg, tokenizer::SEP_ID, &mut state);
        let mut generated: Vec<u32> = Vec::new();
        let mut out = String::new();
        for _ in 0..max_tokens {
            let mut adj = logits.clone();
            let mut seen: Vec<u32> = Vec::new();
            for &id in &generated {
                if !seen.contains(&id) && model::penalizable(&model.tok, id) {
                    seen.push(id);
                }
            }
            for id in seen {
                let logit = &mut adj[id as usize];
                if *logit > 0.0 {
                    *logit /= 1.15;
                } else {
                    *logit *= 1.15;
                }
            }
            for special in [tokenizer::PAD_ID, tokenizer::BOS_ID, tokenizer::THINK_ID] {
                if (special as usize) < adj.len() {
                    adj[special as usize] = f32::NEG_INFINITY;
                }
            }
            let mut best = 0usize;
            for i in 1..adj.len() {
                if adj[i] > adj[best] {
                    best = i;
                }
            }
            let next = best as u32;
            if next == tokenizer::EOS_ID {
                break;
            }
            generated.push(next);
            out.push_str(&model.tok.decode(&[next]));
            logits = model::step_token(&model.params, &model.cfg, next, &mut state);
        }
        out
    }

    fn app_greedy(model: &Model, prompt: &str, max_tokens: usize) -> String {
        let segments = [prompt.to_string()];
        let mut generator = model.start_segments(&segments, max_tokens);
        let (out, _) = generator.advance(max_tokens);
        out
    }

    #[test]
    fn cancelled_start_returns_none() {
        let mut cfg = Config {
            vocab: 128,
            d: 8,
            layers: 2,
            ffn: 16,
            loops: 1,
            conv_k: 0,
            ngram_rows: 0,
        };
        let tok =
            Tokenizer::build_from_counts(&tokenizer::atom_counts(&["hello world"]), cfg.vocab);
        cfg.vocab = tok.len();
        let model = Model {
            cfg,
            params: Params::zeros(&cfg),
            tok,
            thinking_as_target: false,
        };
        let cancel = AtomicBool::new(true);
        let segments = ["hello".to_string()];
        assert!(model
            .start_segments_cancellable(&segments, 16, &cancel)
            .is_none());
    }

    #[test]
    fn thinking_target_is_read_from_run_meta() {
        let dir = std::env::temp_dir().join(format!("chat-companion-meta-{}", std::process::id()));
        std::fs::create_dir_all(&dir).expect("dir");
        let ckpt = dir.join("model.bin");
        assert!(!thinking_as_target(&ckpt));
        std::fs::write(dir.join("meta.txt"), "vocab=8\nthinking_as_target=false\n").expect("meta");
        assert!(!thinking_as_target(&ckpt));
        std::fs::write(dir.join("meta.txt"), "thinking_as_target=true\n").expect("meta");
        assert!(thinking_as_target(&ckpt));
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn prompt_ids_match_packed_segments() {
        let tok = Tokenizer::build_from_counts(
            &tokenizer::atom_counts(&["trained format be brief hello there friend"]),
            160,
        );
        let segments = vec![
            "SYSTEM: be brief hello".to_string(),
            "there".to_string(),
            "friend".to_string(),
        ];
        let ids = prompt_ids(&tok, &segments);
        let mut want = vec![tokenizer::BOS_ID];
        want.extend(tok.encode(harness::SYSTEM_MARKER));
        want.extend(tok.encode("be brief hello"));
        want.push(tokenizer::SEP_ID);
        for segment in &segments[1..] {
            want.extend(tok.encode(segment));
            want.push(tokenizer::SEP_ID);
        }
        assert_eq!(ids, want);
        assert_eq!(
            prompt_ids(&tok, &["hello".to_string()]),
            [
                vec![tokenizer::BOS_ID],
                tok.encode("hello"),
                vec![tokenizer::SEP_ID]
            ]
            .concat()
        );
        assert_eq!(
            prompt_ids(&tok, &[]),
            vec![tokenizer::BOS_ID, tokenizer::SEP_ID]
        );
    }

    #[test]
    fn prefill_ids_append_think_after_separator() {
        let tok =
            Tokenizer::build_from_counts(&tokenizer::atom_counts(&["hello there friend"]), 160);
        let segments = vec!["hello".to_string(), "there".to_string()];
        let base = prompt_ids(&tok, &segments);
        assert_eq!(prefill_ids(&tok, &segments, false), base);
        let with_think = prefill_ids(&tok, &segments, true);
        if let Some(think) = tok.think_id() {
            assert_eq!(with_think.len(), base.len() + 1);
            assert_eq!(&with_think[..base.len()], &base[..]);
            assert_eq!(with_think[base.len()], think);
        } else {
            assert_eq!(with_think, base);
        }
    }

    #[test]
    fn reasoning_start_falls_back_without_thinking_target() {
        let tok = Tokenizer::build_from_counts(&tokenizer::atom_counts(&["hello world"]), 128);
        let cfg = Config {
            vocab: tok.len(),
            d: 8,
            layers: 2,
            ffn: 16,
            loops: 1,
            conv_k: 0,
            ngram_rows: 0,
        };
        assert!(tok.think_id().is_some());
        let model = Model {
            cfg,
            params: Params::zeros(&cfg),
            tok,
            thinking_as_target: false,
        };
        let segments = ["hello".to_string()];
        let mut generator = model
            .start_reasoning_segments_cancellable(&segments, 4, 2, &AtomicBool::new(false))
            .expect("prompt is not cancelled");
        assert_eq!(generator.stage, Stage::Answer);
        match generator.next_event() {
            StreamEvent::Done(reason) => assert_eq!(reason, StopReason::Eos),
            other => panic!("expected done, got {other:?}"),
        }
    }

    #[test]
    fn generator_reports_eos_and_cap() {
        let cfg = Config {
            vocab: 128,
            d: 8,
            layers: 2,
            ffn: 16,
            loops: 1,
            conv_k: 0,
            ngram_rows: 0,
        };
        let tok =
            Tokenizer::build_from_counts(&tokenizer::atom_counts(&["hello world"]), cfg.vocab);
        let mut cfg = cfg;
        cfg.vocab = tok.len();
        let model = Model {
            cfg,
            params: Params::zeros(&cfg),
            tok,
            thinking_as_target: false,
        };
        let segments = ["hello".to_string()];
        let mut eos = model.start_segments(&segments, 16);
        let (out, reason) = eos.advance(16);
        assert!(out.is_empty());
        assert_eq!(reason, Some(StopReason::Eos));
        let mut cap = model.start_segments(&segments, 0);
        let (out, reason) = cap.advance(1);
        assert!(out.is_empty());
        assert_eq!(reason, Some(StopReason::Cap));
    }

    #[test]
    fn generator_streams_reasoning_then_switches_to_answer() {
        let tok = Tokenizer::build_from_counts(&tokenizer::atom_counts(&["hello world"]), 128);
        let cfg = Config {
            vocab: tok.len(),
            d: 8,
            layers: 2,
            ffn: 16,
            loops: 1,
            conv_k: 0,
            ngram_rows: 0,
        };
        assert!(tok.think_id().is_some());
        let model = Model {
            cfg,
            params: Params::zeros(&cfg),
            tok,
            thinking_as_target: true,
        };
        let word = model.tok.encode("hello")[0];
        let segments = ["hello".to_string()];
        let mut generator = model
            .start_reasoning_segments_cancellable(&segments, 4, 2, &AtomicBool::new(false))
            .expect("prompt is not cancelled");
        assert_eq!(generator.stage, Stage::Reasoning);
        generator.logits = vec![-1.0; generator.cfg.vocab as usize];
        generator.logits[word as usize] = 10.0;
        match generator.next_event() {
            StreamEvent::Reasoning(piece) => {
                assert_eq!(piece, model.tok.decode(&[word]));
            }
            other => panic!("expected reasoning, got {other:?}"),
        }
        assert_eq!(generator.think_left, 1);
        assert_eq!(generator.generated, vec![word]);
        generator.think_left = 0;
        match generator.next_event() {
            StreamEvent::Done(reason) => assert_eq!(reason, StopReason::Eos),
            other => panic!("expected done, got {other:?}"),
        }
        assert_eq!(generator.stage, Stage::Answer);
        assert!(generator.generated.is_empty());
    }

    #[test]
    fn current_format_checkpoint_loads_with_all_features() {
        let mut cfg = Config {
            vocab: 128,
            d: 8,
            layers: 2,
            ffn: 16,
            loops: 2,
            conv_k: 4,
            ngram_rows: 32,
        };
        let tok = Tokenizer::build_from_counts(
            &tokenizer::atom_counts(&["hello world test", "fn main() {}"]),
            cfg.vocab,
        );
        cfg.vocab = tok.len();
        let mut rng = Rng::new(41);
        let params = Params::init(&cfg, &mut rng);
        let dir = std::env::temp_dir().join(format!("chat-companion-ckpt-{}", std::process::id()));
        std::fs::create_dir_all(&dir).expect("dir");
        let path = dir.join("model.bin");
        params.save(&cfg, &tok, &path).expect("save");
        let model = Model::load(&path).expect("load current format");
        assert_eq!(model.cfg.loops, 2);
        assert_eq!(model.cfg.conv_k, 4);
        assert_eq!(model.cfg.ngram_rows, 32);
        for prompt in ["hello", "what is a borrow in rust?"] {
            let app = app_greedy(&model, prompt, 16);
            let trainer = greedy_reference(&model, prompt, 16);
            assert_eq!(app, trainer, "prompt {prompt}");
        }
        let _ = std::fs::remove_dir_all(&dir);
    }
}
