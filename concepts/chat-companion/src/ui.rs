use crate::avatar;
use crate::brain::{self, Model, ModelEntry, StopReason};
use crate::draw::{self, Canvas, Region};
use crate::harness;
use std::cell::RefCell;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::mpsc::{self, Receiver};
use std::sync::Arc;
use std::thread;

pub use crate::avatar::Emotion;

pub const WINDOW_WIDTH: u32 = 1360;
pub const WINDOW_HEIGHT: u32 = 800;
pub const TITLE_H: i32 = 36;

// Theme. Teal marks the companion, blue marks the user and the actions.
const ACCENT: u32 = 0xff2dd4bf;
const ACCENT_BLUE: u32 = 0xff38bdf8;
const CARD_BORDER: u32 = 0xff1b304d;
const CARD_TOP: u32 = 0xff0e1b2f;
const CARD_BOTTOM: u32 = 0xff0b1627;
const FIELD: u32 = 0xff0a1524;
const USER_BUBBLE: u32 = 0xff2563eb;
const USER_BUBBLE_TOP: u32 = 0xff3b82f6;
const BOT_BUBBLE: u32 = 0xff15263f;
const BOT_BORDER: u32 = 0xff203a5c;
const REASON_BG: u32 = 0xff0b192c;
const REASON_BORDER: u32 = 0xff263b56;
const TRACK: u32 = 0xff1a2c46;
const SUCCESS: u32 = 0xff34d399;
const PINK: u32 = 0xfff472b6;
const DANGER: u32 = 0xfff87171;

const BODY_SCALE: u32 = 2;
const STEP: i32 = 30;
const LINE_H: i32 = 21;
const BUBBLE_TOP: i32 = 13;
const LABEL_H: i32 = 17;
const ITEM_GAP: i32 = 12;
const ROW_H: i32 = 34;
const LIST_FOOTER: i32 = 40;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Who {
    User,
    Bot,
}

#[derive(Clone)]
pub struct Message {
    pub who: Who,
    pub reasoning: String,
    pub text: String,
    pub stop: Option<StopReason>,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Hit {
    TitleMin,
    TitleMax,
    TitleClose,
    Input,
    Send,
    Clear,
    Tools,
    System,
    Picker,
    PickerItem(usize),
    PickerUp,
    PickerDown,
    Transcript,
    None,
}

#[derive(Clone, Copy, Debug)]
pub struct Rect {
    pub x: i32,
    pub y: i32,
    pub w: i32,
    pub h: i32,
}

impl Rect {
    fn contains(self, x: i32, y: i32) -> bool {
        x >= self.x && x < self.x + self.w && y >= self.y && y < self.y + self.h
    }
}

struct Layout {
    chat: Rect,
    header: Rect,
    transcript: Rect,
    input: Rect,
    send: Rect,
    clear: Rect,
    tools: Rect,
    system: Rect,
    picker: Rect,
    right: Rect,
}

fn layout(width: i32, height: i32) -> Layout {
    // The chat card takes two thirds of the usable width; the companion
    // card gets the remaining third.
    let outer = 16;
    let gap = 16;
    let top = TITLE_H + 10;
    let usable = (width - outer * 2 - gap).max(240);
    let left_w = usable * 2 / 3;
    let right_w = usable - left_w;
    let chat_h = (height - top - outer).max(180);
    let chat = Rect {
        x: outer,
        y: top,
        w: left_w,
        h: chat_h,
    };
    let right = Rect {
        x: outer + left_w + gap,
        y: top,
        w: right_w,
        h: chat_h,
    };
    let header = Rect {
        x: chat.x + 12,
        y: chat.y + 12,
        w: (chat.w - 24).max(160),
        h: 56,
    };
    let picker = Rect {
        x: header.x + 4,
        y: header.y + 12,
        w: 360.min(header.w - 120).max(120),
        h: 34,
    };
    let clear = Rect {
        x: header.x + header.w - 88,
        y: header.y + 13,
        w: 84,
        h: 32,
    };
    let tools = Rect {
        x: clear.x - 92,
        y: clear.y,
        w: 84,
        h: 32,
    };
    let system = Rect {
        x: tools.x - 8 - 118,
        y: tools.y,
        w: 118,
        h: tools.h,
    };
    let input_h = 48;
    let input_y = chat.y + chat.h - 16 - input_h;
    let send_w = 104;
    let input = Rect {
        x: chat.x + 16,
        y: input_y,
        w: (chat.w - 32 - send_w - 10).max(80),
        h: input_h,
    };
    let send = Rect {
        x: input.x + input.w + 10,
        y: input_y,
        w: send_w,
        h: input_h,
    };
    let transcript_y = header.y + header.h + 8;
    let transcript = Rect {
        x: chat.x + 12,
        y: transcript_y,
        w: (chat.w - 24).max(100),
        h: (input_y - 12 - transcript_y).max(1),
    };
    Layout {
        chat,
        header,
        transcript,
        input,
        send,
        clear,
        tools,
        system,
        picker,
        right,
    }
}

fn bar_y(l: &Layout) -> i32 {
    l.right.y + l.right.h - 58
}

fn stage_rect(l: &Layout) -> Rect {
    let y = l.right.y + 96;
    Rect {
        x: l.right.x + 16,
        y,
        w: (l.right.w - 32).max(20),
        h: (bar_y(l) - y - 12).max(20),
    }
}

fn ground_y(l: &Layout) -> i32 {
    let stage = stage_rect(l);
    stage.y + stage.h - 16
}

fn title_buttons(width: i32) -> (Rect, Rect, Rect) {
    let button = |x: i32| Rect {
        x,
        y: 0,
        w: 46,
        h: TITLE_H,
    };
    (
        button(width - 46 * 3),
        button(width - 46 * 2),
        button(width - 46),
    )
}

enum ModelStatus {
    Missing,
    Loaded(String),
    Failed(String),
}

impl ModelStatus {
    fn text(&self) -> &str {
        match self {
            ModelStatus::Missing => "No checkpoints found",
            ModelStatus::Loaded(message) | ModelStatus::Failed(message) => message,
        }
    }

    fn tone(&self) -> u32 {
        match self {
            ModelStatus::Missing => draw::MUTED,
            ModelStatus::Loaded(_) => SUCCESS,
            ModelStatus::Failed(_) => DANGER,
        }
    }
}

pub struct AppState {
    pub messages: Vec<Message>,
    pub input: String,
    pub emotion: Emotion,
    pub base_emotion: Emotion,
    pub speaking: bool,
    pub talk_ticks: u32,
    pub tick: u32,
    pub hover: Hit,
    pub models: Vec<ModelEntry>,
    pub model_index: usize,
    model_status: ModelStatus,
    pub picker_open: bool,
    pub tools_open: bool,
    pub system_prompt: bool,
    pub picker_scroll: usize,
    pub scroll: usize,
    pub model: Option<Arc<Model>>,
    pub avatar_cache: avatar::Cache,
    chrome: RefCell<Option<Canvas>>,
    stream: Option<Receiver<brain::StreamEvent>>,
    stream_cancel: Option<Arc<AtomicBool>>,
}

impl AppState {
    pub fn new() -> AppState {
        let models = brain::list_models();
        let mut state = AppState {
            messages: Vec::new(),
            input: String::new(),
            emotion: Emotion::Neutral,
            base_emotion: Emotion::Neutral,
            speaking: false,
            talk_ticks: 0,
            tick: 0,
            hover: Hit::None,
            models,
            model_index: 0,
            model_status: ModelStatus::Missing,
            picker_open: false,
            tools_open: false,
            system_prompt: true,
            picker_scroll: 0,
            scroll: 0,
            model: None,
            avatar_cache: avatar::Cache::default(),
            chrome: RefCell::new(None),
            stream: None,
            stream_cancel: None,
        };
        state.load_selected();
        state
    }

    pub fn model_label(&self) -> &str {
        self.models
            .get(self.model_index)
            .map_or("no model", |entry| entry.label.as_str())
    }

    pub fn load_selected(&mut self) {
        let Some(entry) = self.models.get(self.model_index).cloned() else {
            self.model = None;
            self.model_status = ModelStatus::Missing;
            return;
        };
        match Model::load(&entry.path) {
            Ok(model) => {
                self.model_status = ModelStatus::Loaded(format!("Loaded {}", entry.label));
                self.model = Some(Arc::new(model));
            }
            Err(error) => {
                self.model = None;
                self.model_status = ModelStatus::Failed(format!("Load failed: {error}"));
            }
        }
    }

    pub fn toggle_picker(&mut self) {
        self.picker_open = !self.picker_open;
        if self.picker_open {
            self.tools_open = false;
            self.picker_scroll = self.model_index.min(self.models.len().saturating_sub(1));
        }
    }

    pub fn toggle_tools(&mut self) {
        self.tools_open = !self.tools_open;
        if self.tools_open {
            self.picker_open = false;
        }
    }

    pub fn toggle_system(&mut self) {
        self.system_prompt = !self.system_prompt;
    }

    pub fn move_picker(&mut self, delta: isize) {
        let max = self.models.len().saturating_sub(1) as isize;
        self.picker_scroll = (self.picker_scroll as isize + delta).clamp(0, max) as usize;
    }

    pub fn choose_model(&mut self, index: usize) {
        self.model_index = index.min(self.models.len().saturating_sub(1));
        self.load_selected();
        self.picker_open = false;
    }

    pub fn send(&mut self) {
        let text = self.input.trim().to_string();
        if text.is_empty() {
            return;
        }
        self.messages.push(Message {
            who: Who::User,
            reasoning: String::new(),
            text: text.clone(),
            stop: None,
        });
        self.input.clear();
        self.scroll = 0;
        self.cancel_stream();
        self.base_emotion = Emotion::from_text(&text);
        self.emotion = Emotion::Thinking;
        self.speaking = false;
        self.talk_ticks = 0;
        if let Some(model) = self.model.clone() {
            let (sender, receiver) = mpsc::channel();
            let cancel = Arc::new(AtomicBool::new(false));
            let worker_cancel = Arc::clone(&cancel);
            let segments = transcript_segments(&self.messages, self.system_prompt);
            self.stream = Some(receiver);
            self.stream_cancel = Some(cancel);
            thread::spawn(move || {
                let Some(mut generator) = model.start_reasoning_segments_cancellable(
                    &segments,
                    brain::MAX_TOKENS,
                    brain::MAX_THINK_TOKENS,
                    &worker_cancel,
                ) else {
                    return;
                };
                loop {
                    if worker_cancel.load(Ordering::Relaxed) {
                        return;
                    }
                    let event = generator.next_event();
                    match event {
                        brain::StreamEvent::Reasoning(piece) => {
                            if !piece.is_empty()
                                && sender.send(brain::StreamEvent::Reasoning(piece)).is_err()
                            {
                                return;
                            }
                        }
                        brain::StreamEvent::Token(piece) => {
                            if !piece.is_empty()
                                && sender.send(brain::StreamEvent::Token(piece)).is_err()
                            {
                                return;
                            }
                        }
                        brain::StreamEvent::Done(reason) => {
                            let _ = sender.send(brain::StreamEvent::Done(reason));
                            return;
                        }
                    }
                }
            });
        } else {
            let answer = brain::fallback();
            self.messages.push(Message {
                who: Who::Bot,
                reasoning: String::new(),
                text: answer,
                stop: None,
            });
            self.emotion = self.base_emotion;
            self.speaking = true;
            self.talk_ticks = 40;
        }
    }

    fn cancel_stream(&mut self) {
        if let Some(cancel) = self.stream_cancel.take() {
            cancel.store(true, Ordering::Relaxed);
        }
        self.stream = None;
    }

    fn push_bot_piece(&mut self, piece: &str) {
        let into_bot = self
            .messages
            .last()
            .map(|message| message.who == Who::Bot)
            .unwrap_or(false);
        if into_bot {
            if let Some(last) = self.messages.last_mut() {
                last.text.push_str(piece);
            }
        } else {
            self.messages.push(Message {
                who: Who::Bot,
                reasoning: String::new(),
                text: piece.to_string(),
                stop: None,
            });
        }
    }

    fn push_bot_reasoning(&mut self, piece: &str) {
        let into_bot = self
            .messages
            .last()
            .map(|message| message.who == Who::Bot)
            .unwrap_or(false);
        if into_bot {
            if let Some(last) = self.messages.last_mut() {
                last.reasoning.push_str(piece);
            }
        } else {
            self.messages.push(Message {
                who: Who::Bot,
                reasoning: piece.to_string(),
                text: String::new(),
                stop: None,
            });
        }
    }

    fn finish_reply(&mut self, reason: StopReason) {
        self.stream = None;
        self.stream_cancel = None;
        self.speaking = true;
        self.talk_ticks = 50;
        let bot_at_end = self
            .messages
            .last()
            .map(|message| message.who == Who::Bot)
            .unwrap_or(false);
        if bot_at_end {
            if let Some(last) = self.messages.last_mut() {
                last.stop = Some(reason);
            }
        } else {
            self.messages.push(Message {
                who: Who::Bot,
                reasoning: String::new(),
                text: String::new(),
                stop: Some(reason),
            });
        }
        let detected = self
            .messages
            .last()
            .map(|message| Emotion::from_text(&message.text))
            .unwrap_or(Emotion::Neutral);
        if detected != Emotion::Neutral {
            self.base_emotion = detected;
        }
        self.emotion = self.base_emotion;
    }

    pub fn reset_chrome(&mut self) {
        *self.chrome.borrow_mut() = None;
    }

    pub fn clear(&mut self) {
        self.messages.clear();
        self.input.clear();
        self.cancel_stream();
        self.scroll = 0;
        self.speaking = false;
        self.talk_ticks = 0;
        self.emotion = Emotion::Neutral;
        self.base_emotion = Emotion::Neutral;
    }

    pub fn tick(&mut self) -> bool {
        let was_streaming = self.is_thinking();
        let was_speaking = self.speaking;
        let before = self
            .messages
            .last()
            .map(|message| message.text.len() + message.reasoning.len())
            .unwrap_or(0);
        self.tick = self.tick.wrapping_add(1);
        if self.stream.is_some() {
            let mut events = Vec::new();
            let mut disconnected = false;
            if let Some(receiver) = &self.stream {
                loop {
                    match receiver.try_recv() {
                        Ok(event) => events.push(event),
                        Err(mpsc::TryRecvError::Empty) => break,
                        Err(mpsc::TryRecvError::Disconnected) => {
                            disconnected = true;
                            break;
                        }
                    }
                }
            }
            let mut done = None;
            for event in events {
                match event {
                    brain::StreamEvent::Reasoning(piece) => {
                        if !piece.is_empty() {
                            self.push_bot_reasoning(&piece);
                        }
                    }
                    brain::StreamEvent::Token(piece) => {
                        if !piece.is_empty() {
                            self.push_bot_piece(&piece);
                        }
                    }
                    brain::StreamEvent::Done(reason) => done = Some(reason),
                }
            }
            if let Some(reason) = done {
                self.finish_reply(reason);
            } else if disconnected {
                self.stream = None;
                self.stream_cancel = None;
                self.emotion = self.base_emotion;
            }
        } else if self.talk_ticks > 0 {
            self.talk_ticks -= 1;
            if self.talk_ticks == 0 {
                self.speaking = false;
            }
        }
        let after = self
            .messages
            .last()
            .map(|message| message.text.len() + message.reasoning.len())
            .unwrap_or(0);
        was_streaming != self.is_thinking()
            || was_speaking != self.speaking
            || before != after
            || self.speaking
            || self.is_thinking()
            || self.tick.is_multiple_of(4)
            || self.tick.is_multiple_of(14)
    }

    pub fn is_thinking(&self) -> bool {
        self.stream.is_some()
    }
}

fn transcript_segments(messages: &[Message], include_system: bool) -> Vec<String> {
    let turns: Vec<harness::Turn> = messages
        .iter()
        .filter(|message| !(message.who == Who::Bot && message.text.is_empty()))
        .map(|message| harness::Turn {
            text: message.text.as_str(),
        })
        .collect();
    harness::chat_segments_with_system(&turns, include_system)
}

pub fn hit_test(state: &AppState, x: i32, y: i32, width: i32, height: i32) -> Hit {
    if let Some(hit) = title_hit(width, x, y) {
        return hit;
    }
    let l = layout(width, height);
    if state.picker_open {
        let (list, up, down) = picker_parts(l.picker, state.models.len());
        let rows = picker_rows(state.models.len());
        let first = state
            .picker_scroll
            .min(state.models.len().saturating_sub(1));
        for slot in 0..rows {
            if picker_row(list, slot).contains(x, y) && first + slot < state.models.len() {
                return Hit::PickerItem(first + slot);
            }
        }
        if up.contains(x, y) {
            return Hit::PickerUp;
        }
        if down.contains(x, y) {
            return Hit::PickerDown;
        }
        if list.contains(x, y) || l.picker.contains(x, y) {
            return Hit::Picker;
        }
    }
    if l.send.contains(x, y) {
        return Hit::Send;
    }
    if l.clear.contains(x, y) {
        return Hit::Clear;
    }
    if l.tools.contains(x, y) {
        return Hit::Tools;
    }
    if l.system.contains(x, y) {
        return Hit::System;
    }
    if l.picker.contains(x, y) {
        return Hit::Picker;
    }
    if l.input.contains(x, y) {
        return Hit::Input;
    }
    if l.transcript.contains(x, y) {
        return Hit::Transcript;
    }
    Hit::None
}

pub fn title_hit(width: i32, x: i32, y: i32) -> Option<Hit> {
    let (minimize, maximize, close) = title_buttons(width);
    if minimize.contains(x, y) {
        Some(Hit::TitleMin)
    } else if maximize.contains(x, y) {
        Some(Hit::TitleMax)
    } else if close.contains(x, y) {
        Some(Hit::TitleClose)
    } else {
        None
    }
}

fn picker_rows(count: usize) -> usize {
    count.clamp(1, 9)
}

fn picker_row(list: Rect, slot: usize) -> Rect {
    Rect {
        x: list.x + 6,
        y: list.y + 6 + slot as i32 * ROW_H,
        w: list.w - 12,
        h: ROW_H - 2,
    }
}

fn picker_parts(picker: Rect, count: usize) -> (Rect, Rect, Rect) {
    let rows = picker_rows(count);
    let list = Rect {
        x: picker.x,
        y: picker.y + picker.h + 8,
        w: picker.w.max(300),
        h: rows as i32 * ROW_H + LIST_FOOTER + 8,
    };
    let footer_y = list.y + list.h - LIST_FOOTER;
    let up = Rect {
        x: list.x + list.w - 68,
        y: footer_y + 6,
        w: 28,
        h: 26,
    };
    let down = Rect {
        x: list.x + list.w - 36,
        y: footer_y + 6,
        w: 28,
        h: 26,
    };
    (list, up, down)
}

#[derive(Clone, Copy, PartialEq, Eq, Debug)]
enum LineKind {
    Text,
    Code,
}

#[derive(Clone, Debug)]
struct BubbleLine {
    text: String,
    kind: LineKind,
}

fn wrap_line(paragraph: &str, max_width: i32, scale: u32) -> Vec<String> {
    let mut lines = Vec::new();
    let mut line = String::new();
    for word in paragraph.split_whitespace() {
        let candidate = if line.is_empty() {
            word.to_string()
        } else {
            format!("{line} {word}")
        };
        if Canvas::text_width(&candidate, scale) <= max_width || line.is_empty() {
            line = candidate;
        } else {
            lines.push(line);
            line = word.to_string();
        }
    }
    lines.push(line);
    lines
}

fn wrap_code(line: &str, max_width: i32, scale: u32) -> Vec<String> {
    let expanded = line.replace('\t', "    ");
    if expanded.is_empty() {
        return vec![String::new()];
    }
    let mut lines = Vec::new();
    let mut current = String::new();
    for ch in expanded.chars() {
        let mut candidate = current.clone();
        candidate.push(ch);
        if !current.is_empty() && Canvas::text_width(&candidate, scale) > max_width {
            lines.push(current);
            current = ch.to_string();
        } else {
            current = candidate;
        }
    }
    if !current.is_empty() || lines.is_empty() {
        lines.push(current);
    }
    lines
}

fn wrap_plain(text: &str, max_width: i32, scale: u32) -> Vec<String> {
    let mut lines = Vec::new();
    for raw in text.split('\n') {
        let line = raw.trim_end_matches('\r');
        lines.extend(wrap_line(line, max_width, scale));
    }
    lines
}

fn reasoning_panel_height(lines: usize) -> i32 {
    if lines == 0 {
        0
    } else {
        8 + 14 + 4 + (lines as i32 - 1) * LINE_H + 15 + 8
    }
}

fn parse_markdown(text: &str, max_width: i32, scale: u32) -> Vec<BubbleLine> {
    let mut lines = Vec::new();
    let mut in_code = false;
    for raw in text.split('\n') {
        let line = raw.trim_end_matches('\r');
        if line.trim_start().starts_with("```") {
            in_code = !in_code;
            continue;
        }
        if in_code {
            for chunk in wrap_code(line, max_width, scale) {
                lines.push(BubbleLine {
                    text: chunk,
                    kind: LineKind::Code,
                });
            }
        } else {
            for chunk in wrap_line(line, max_width, scale) {
                lines.push(BubbleLine {
                    text: chunk,
                    kind: LineKind::Text,
                });
            }
        }
    }
    if lines.is_empty() {
        lines.push(BubbleLine {
            text: String::new(),
            kind: LineKind::Text,
        });
    }
    lines
}

fn tail_text(text: &str, max_width: i32, scale: u32) -> String {
    if Canvas::text_width(text, scale) <= max_width {
        return text.to_string();
    }
    let chars: Vec<char> = text.chars().collect();
    let mut start = 0;
    while start < chars.len() {
        let tail: String = chars[start..].iter().collect();
        if Canvas::text_width(&tail, scale) <= max_width {
            return tail;
        }
        start += 1;
    }
    String::new()
}

fn with_alpha(color: u32, alpha: u8) -> u32 {
    ((alpha as u32) << 24) | (color & 0x00ff_ffff)
}

fn text_center_y(rect: Rect, scale: u32) -> i32 {
    rect.y + (rect.h - draw::text_pixels(scale) as i32) / 2 + 2
}

fn centered_in(canvas: &mut Canvas, text: &str, rect: Rect, scale: u32, color: u32) {
    let width = Canvas::text_width(text, scale);
    canvas.text(
        text,
        rect.x + (rect.w - width) / 2,
        text_center_y(rect, scale),
        scale,
        color,
    );
}

fn centered_fit(
    canvas: &mut Canvas,
    text: &str,
    center_x: i32,
    y: i32,
    max_width: i32,
    scale: u32,
    color: u32,
) {
    let width = Canvas::text_width(text, scale).min(max_width);
    canvas.fit_text(text, center_x - width / 2, y, max_width, scale, color);
}

/// Rounded rectangle with a one-pixel border and a flat fill.
fn framed(canvas: &mut Canvas, rect: Rect, radius: i32, border: u32, fill: u32) {
    canvas.rounded(rect.x, rect.y, rect.w, rect.h, radius, border);
    canvas.rounded(
        rect.x + 1,
        rect.y + 1,
        rect.w - 2,
        rect.h - 2,
        (radius - 1).max(0),
        fill,
    );
}

/// Rounded rectangle with a one-pixel border and a vertical gradient fill.
fn framed_shaded(canvas: &mut Canvas, rect: Rect, radius: i32, border: u32, shade: (u32, u32)) {
    canvas.rounded(rect.x, rect.y, rect.w, rect.h, radius, border);
    canvas.rounded_shaded(
        rect.x + 1,
        rect.y + 1,
        rect.w - 2,
        rect.h - 2,
        (radius - 1).max(0),
        shade,
    );
}

fn card(canvas: &mut Canvas, rect: Rect, radius: i32) {
    canvas.soft_shadow(rect.x, rect.y, rect.w, rect.h, radius);
    framed_shaded(canvas, rect, radius, CARD_BORDER, (CARD_TOP, CARD_BOTTOM));
}

fn draw_chrome(canvas: &mut Canvas, l: &Layout) {
    let width = canvas.width as i32;
    let height = canvas.height as i32;
    canvas.gradient(0, 0, width, height, draw::BG_TOP, draw::BG_BOTTOM);
    // Soft colour washes give the dark background some depth.
    canvas.ellipse(
        width * 3 / 4,
        0,
        width / 3,
        height / 2,
        draw::rgba(56, 189, 248, 7),
    );
    canvas.ellipse(
        width / 5,
        height,
        width / 3,
        height / 2,
        draw::rgba(45, 212, 191, 6),
    );
    card(canvas, l.chat, 18);
    card(canvas, l.right, 18);
    canvas.rect(
        l.header.x,
        l.header.y + l.header.h + 2,
        l.header.w,
        1,
        with_alpha(CARD_BORDER, 130),
    );
    canvas.rect(
        l.header.x,
        l.input.y - 12,
        l.header.w,
        1,
        with_alpha(CARD_BORDER, 160),
    );
    let stage = stage_rect(l);
    framed_shaded(
        canvas,
        stage,
        16,
        with_alpha(CARD_BORDER, 180),
        (draw::rgba(14, 31, 54, 255), draw::rgba(8, 19, 35, 255)),
    );
    for glow in [170, 125, 82] {
        canvas.ellipse(
            stage.x + stage.w / 2,
            stage.y + stage.h * 2 / 5,
            glow,
            glow,
            draw::rgba(45, 212, 191, 8),
        );
    }
    let ground = ground_y(l);
    for radius in [130, 104, 78, 52] {
        canvas.ellipse(
            stage.x + stage.w / 2,
            ground,
            radius,
            radius / 8,
            draw::rgba(3, 8, 16, 26),
        );
    }
    canvas.rect(
        stage.x + 26,
        ground,
        stage.w - 52,
        1,
        draw::rgba(32, 58, 92, 190),
    );
    canvas.rect(
        l.right.x + 20,
        l.right.y + 84,
        l.right.w - 40,
        1,
        with_alpha(CARD_BORDER, 140),
    );
}

fn draw_title(canvas: &mut Canvas, state: &AppState, width: i32) {
    canvas.rect(0, 0, width, TITLE_H, draw::BG_TOP);
    canvas.rect(0, TITLE_H - 1, width, 1, with_alpha(CARD_BORDER, 160));
    // App mark: rounded gradient tile with a simple companion glyph.
    canvas.rounded_shaded(14, 6, 24, 24, 7, (ACCENT_BLUE, ACCENT));
    canvas.rounded(23, 10, 7, 7, 3, draw::TEXT);
    canvas.rounded(20, 19, 13, 5, 2, draw::TEXT);
    canvas.text("Chat Companion", 48, 11, 2, draw::TEXT);
    let title_w = Canvas::text_width("Chat Companion", 2);
    canvas.rounded(48 + title_w + 12, 16, 3, 3, 1, with_alpha(draw::MUTED, 160));
    canvas.text("Local chat", 48 + title_w + 23, 13, 1, draw::MUTED);
    let (minimize, maximize, close) = title_buttons(width);
    for (rect, hit) in [
        (minimize, Hit::TitleMin),
        (maximize, Hit::TitleMax),
        (close, Hit::TitleClose),
    ] {
        let hovered = state.hover == hit;
        if hovered {
            let fill = if hit == Hit::TitleClose {
                DANGER
            } else {
                draw::rgba(255, 255, 255, 22)
            };
            canvas.rounded(rect.x + 4, rect.y + 4, rect.w - 8, rect.h - 8, 8, fill);
        }
        let ink = if hovered { draw::TEXT } else { draw::MUTED };
        let cx = rect.x + rect.w / 2;
        let cy = rect.y + rect.h / 2;
        match hit {
            Hit::TitleMin => canvas.rect(cx - 5, cy, 10, 1, ink),
            Hit::TitleMax => {
                canvas.rect(cx - 5, cy - 5, 10, 1, ink);
                canvas.rect(cx - 5, cy + 4, 10, 1, ink);
                canvas.rect(cx - 5, cy - 5, 1, 10, ink);
                canvas.rect(cx + 4, cy - 5, 1, 10, ink);
            }
            Hit::TitleClose => {
                canvas.line(cx - 5, cy - 5, cx + 5, cy + 5, 1, ink);
                canvas.line(cx + 5, cy - 5, cx - 5, cy + 5, 1, ink);
            }
            _ => {}
        }
    }
}

fn draw_header(canvas: &mut Canvas, state: &AppState, l: &Layout) {
    let hovering = state.hover == Hit::Picker;
    let active = hovering || state.picker_open;
    let fill = if state.picker_open {
        draw::rgba(19, 42, 60, 255)
    } else if hovering {
        draw::rgba(20, 38, 63, 255)
    } else {
        draw::rgba(13, 26, 45, 255)
    };
    let border = if active { ACCENT } else { CARD_BORDER };
    framed(canvas, l.picker, 10, border, fill);
    let mid = l.picker.y + l.picker.h / 2;
    canvas.rounded(l.picker.x + 14, l.picker.y + 13, 8, 8, 4, ACCENT);
    canvas.fit_text(
        state.model_label(),
        l.picker.x + 30,
        text_center_y(l.picker, 2),
        l.picker.w - 58,
        2,
        draw::TEXT,
    );
    let chevron = if active { ACCENT } else { draw::MUTED };
    let cx = l.picker.x + l.picker.w - 18;
    if state.picker_open {
        canvas.line(cx - 5, mid + 2, cx, mid - 3, 2, chevron);
        canvas.line(cx, mid - 3, cx + 5, mid + 2, 2, chevron);
    } else {
        canvas.line(cx - 5, mid - 3, cx, mid + 2, 2, chevron);
        canvas.line(cx, mid + 2, cx + 5, mid - 3, 2, chevron);
    }
    // Model status sits between the selector and the Tools button.
    let status = state.model_status.text();
    let sx = l.picker.x + l.picker.w + 14;
    let room = l.system.x - 12 - sx;
    if room > 48 {
        canvas.rounded(sx, mid - 3, 6, 6, 3, state.model_status.tone());
        canvas.fit_text(
            status,
            sx + 14,
            text_center_y(l.picker, 1),
            room - 14,
            1,
            draw::MUTED,
        );
    }
    let clear_hover = state.hover == Hit::Clear;
    let clear_fill = if clear_hover {
        with_alpha(DANGER, 46)
    } else {
        draw::rgba(255, 255, 255, 10)
    };
    let clear_border = if clear_hover {
        with_alpha(DANGER, 120)
    } else {
        draw::rgba(255, 255, 255, 18)
    };
    framed(canvas, l.clear, 10, clear_border, clear_fill);
    centered_in(
        canvas,
        "Clear",
        l.clear,
        2,
        if clear_hover { DANGER } else { draw::MUTED },
    );
    let tools_hover = state.hover == Hit::Tools;
    let tools_active = tools_hover || state.tools_open;
    let tools_fill = if state.tools_open {
        with_alpha(ACCENT_BLUE, 42)
    } else if tools_hover {
        draw::rgba(255, 255, 255, 14)
    } else {
        draw::rgba(255, 255, 255, 10)
    };
    let tools_border = if tools_active {
        with_alpha(ACCENT_BLUE, 150)
    } else {
        draw::rgba(255, 255, 255, 18)
    };
    framed(canvas, l.tools, 10, tools_border, tools_fill);
    centered_in(
        canvas,
        "Tools",
        l.tools,
        2,
        if tools_active {
            ACCENT_BLUE
        } else {
            draw::MUTED
        },
    );
    let system_hover = state.hover == Hit::System;
    let system_active = system_hover || state.system_prompt;
    let system_fill = if state.system_prompt {
        with_alpha(ACCENT_BLUE, 42)
    } else if system_hover {
        draw::rgba(255, 255, 255, 14)
    } else {
        draw::rgba(255, 255, 255, 10)
    };
    let system_border = if system_active {
        with_alpha(ACCENT_BLUE, 150)
    } else {
        draw::rgba(255, 255, 255, 18)
    };
    framed(canvas, l.system, 10, system_border, system_fill);
    let box_side = 16;
    let bx = l.system.x + 10;
    let by = l.system.y + (l.system.h - box_side) / 2;
    canvas.rounded(
        bx,
        by,
        box_side,
        box_side,
        4,
        if state.system_prompt {
            ACCENT_BLUE
        } else {
            with_alpha(draw::MUTED, 120)
        },
    );
    canvas.rounded(
        bx + 1,
        by + 1,
        box_side - 2,
        box_side - 2,
        3,
        if state.system_prompt {
            ACCENT_BLUE
        } else {
            FIELD
        },
    );
    if state.system_prompt {
        canvas.line(bx + 4, by + 8, bx + 7, by + 11, 2, draw::BG_TOP);
        canvas.line(bx + 7, by + 11, bx + 12, by + 5, 2, draw::BG_TOP);
    }
    canvas.text(
        "System",
        bx + box_side + 8,
        text_center_y(l.system, 2),
        2,
        if system_active {
            ACCENT_BLUE
        } else {
            draw::MUTED
        },
    );
}

fn draw_picker(canvas: &mut Canvas, state: &AppState, l: &Layout) {
    let count = state.models.len();
    let (list, up, down) = picker_parts(l.picker, count);
    canvas.soft_shadow(list.x, list.y, list.w, list.h, 14);
    framed_shaded(
        canvas,
        list,
        14,
        BOT_BORDER,
        (draw::rgba(17, 33, 55, 255), draw::rgba(11, 23, 41, 255)),
    );
    let rows = picker_rows(count);
    let first = state.picker_scroll.min(count.saturating_sub(1));
    for slot in 0..rows {
        let index = first + slot;
        if index >= count {
            break;
        }
        let rect = picker_row(list, slot);
        let selected = index == state.model_index;
        let hovered = state.hover == Hit::PickerItem(index);
        if selected {
            canvas.rounded(rect.x, rect.y, rect.w, rect.h, 8, with_alpha(ACCENT, 36));
            canvas.rounded(rect.x + 10, rect.y + 13, 6, 6, 3, ACCENT);
        } else if hovered {
            canvas.rounded(
                rect.x,
                rect.y,
                rect.w,
                rect.h,
                8,
                draw::rgba(255, 255, 255, 14),
            );
        }
        canvas.fit_text(
            &state.models[index].label,
            rect.x + 24,
            text_center_y(rect, 2),
            rect.w - 34,
            2,
            if selected { draw::TEXT } else { draw::MUTED },
        );
    }
    let footer_y = list.y + list.h - LIST_FOOTER;
    canvas.rect(
        list.x + 10,
        footer_y,
        list.w - 20,
        1,
        with_alpha(CARD_BORDER, 170),
    );
    let summary = match count {
        0 => "No checkpoints found".to_string(),
        1 => "1 model".to_string(),
        n => format!("{n} models"),
    };
    canvas.text(&summary, list.x + 16, footer_y + 14, 1, draw::MUTED);
    for (rect, hit, up_arrow) in [(up, Hit::PickerUp, true), (down, Hit::PickerDown, false)] {
        let hovered = state.hover == hit;
        let fill = if hovered {
            with_alpha(ACCENT, 40)
        } else {
            draw::PANEL_ALT
        };
        canvas.rounded(rect.x, rect.y, rect.w, rect.h, 8, fill);
        let ink = if hovered { ACCENT } else { draw::TEXT };
        let cx = rect.x + rect.w / 2;
        let cy = rect.y + rect.h / 2;
        if up_arrow {
            canvas.line(cx - 4, cy + 2, cx, cy - 2, 2, ink);
            canvas.line(cx, cy - 2, cx + 4, cy + 2, 2, ink);
        } else {
            canvas.line(cx - 4, cy - 2, cx, cy + 2, 2, ink);
            canvas.line(cx, cy + 2, cx + 4, cy - 2, 2, ink);
        }
    }
}

struct Bubble {
    who: Who,
    reasoning: Vec<String>,
    reasoning_panel_h: i32,
    lines: Vec<BubbleLine>,
    height: i32,
    typing: bool,
    stop: Option<StopReason>,
}

fn draw_empty(canvas: &mut Canvas, rect: Rect) {
    let cx = rect.x + rect.w / 2;
    let cy = rect.y + rect.h / 2 - 44;
    canvas.rounded(cx - 32, cy - 32, 64, 64, 20, with_alpha(ACCENT, 26));
    canvas.rounded(cx - 31, cy - 31, 62, 62, 19, with_alpha(ACCENT, 14));
    canvas.rounded(cx - 15, cy - 13, 30, 5, 2, ACCENT);
    canvas.rounded(cx - 15, cy - 3, 22, 5, 2, with_alpha(ACCENT, 180));
    canvas.rounded(cx - 15, cy + 7, 14, 5, 2, with_alpha(ACCENT, 110));
    centered_fit(
        canvas,
        "Start the conversation",
        cx,
        cy + 48,
        rect.w - 40,
        3,
        draw::TEXT,
    );
    centered_fit(
        canvas,
        "Ask Maya anything. Everything stays on this device.",
        cx,
        cy + 80,
        rect.w - 40,
        2,
        draw::MUTED,
    );
}

fn draw_label(canvas: &mut Canvas, rect: Rect, text: &str, x: i32, y: i32, color: u32) {
    if y + 15 > rect.y && y < rect.y + rect.h {
        canvas.text(text, x, y, 1, color);
    }
}

fn bot_bubble(canvas: &mut Canvas, rect: Rect) {
    framed(canvas, rect, 15, BOT_BORDER, BOT_BUBBLE);
    let bar = (rect.h - 24).max(8);
    canvas.rounded(rect.x, rect.y + 12, 3, bar, 1, ACCENT);
}

fn draw_typing(canvas: &mut Canvas, state: &AppState, rect: Rect, bubble_y: i32, label_y: i32) {
    let width = 78;
    let x = rect.x + 14;
    draw_label(canvas, rect, "Maya", x + 4, label_y, ACCENT);
    bot_bubble(
        canvas,
        Rect {
            x,
            y: bubble_y,
            w: width,
            h: 40,
        },
    );
    let phase = (state.tick / 7) as usize;
    let start = x + (width - (3 * 6 + 2 * 7)) / 2;
    for slot in 0..3 {
        let alpha = match (phase + slot) % 3 {
            0 => 90,
            1 => 150,
            _ => 235,
        };
        canvas.rounded(
            start + slot as i32 * 13,
            bubble_y + 17,
            6,
            6,
            3,
            with_alpha(draw::TEXT, alpha),
        );
    }
}

fn max_bubble_width(rect: Rect) -> i32 {
    ((rect.w as f32 * 0.72) as i32)
        .clamp(180, 620)
        .min(rect.w - 28)
}

fn draw_bubble(canvas: &mut Canvas, rect: Rect, bubble: &Bubble, label_y: i32, bubble_y: i32) {
    let mut line_w = bubble
        .lines
        .iter()
        .map(|line| Canvas::text_width(&line.text, BODY_SCALE))
        .max()
        .unwrap_or(0);
    for line in &bubble.reasoning {
        line_w = line_w.max(Canvas::text_width(line, BODY_SCALE));
    }
    let max_bubble = max_bubble_width(rect);
    let min_width = if bubble.reasoning.is_empty() {
        88.min(max_bubble)
    } else {
        150.min(max_bubble)
    };
    let width = (line_w + 44).min(max_bubble).max(min_width);
    let x = match bubble.who {
        Who::User => rect.x + rect.w - 14 - width,
        Who::Bot => rect.x + 14,
    };
    let (name, name_x, name_color) = match bubble.who {
        Who::User => ("You", x + width - Canvas::text_width("You", 1), draw::MUTED),
        Who::Bot => ("Maya", x + 4, ACCENT),
    };
    draw_label(canvas, rect, name, name_x, label_y, name_color);
    if let Some(reason) = bubble.stop {
        let suffix_x = name_x + Canvas::text_width(name, 1) + 8;
        draw_label(canvas, rect, reason.label(), suffix_x, label_y, draw::MUTED);
    }
    let shape = Rect {
        x,
        y: bubble_y,
        w: width,
        h: bubble.height,
    };
    match bubble.who {
        Who::User => canvas.rounded_shaded(
            shape.x,
            shape.y,
            shape.w,
            shape.h,
            15,
            (USER_BUBBLE_TOP, USER_BUBBLE),
        ),
        Who::Bot => bot_bubble(canvas, shape),
    }
    let mut answer_y = bubble_y + BUBBLE_TOP;
    if !bubble.reasoning.is_empty() {
        let panel = Rect {
            x: x + 8,
            y: bubble_y + BUBBLE_TOP,
            w: width - 16,
            h: bubble.reasoning_panel_h,
        };
        canvas.rounded(panel.x, panel.y, panel.w, panel.h, 8, REASON_BORDER);
        canvas.rounded(
            panel.x + 1,
            panel.y + 1,
            panel.w - 2,
            panel.h - 2,
            7,
            REASON_BG,
        );
        canvas.rounded(panel.x + 1, panel.y + 10, 3, (panel.h - 20).max(4), 1, PINK);
        let label_y = panel.y + 8;
        if label_y + 15 > rect.y && label_y < rect.y + rect.h {
            canvas.text("REASONING", panel.x + 14, label_y, 1, PINK);
        }
        let text_x = panel.x + 14;
        let text_w = panel.w - 26;
        for (index, line) in bubble.reasoning.iter().enumerate() {
            let line_y = panel.y + 8 + 14 + 4 + index as i32 * LINE_H;
            if line_y >= rect.y + 2 && line_y + LINE_H <= rect.y + rect.h {
                canvas.fit_text(line, text_x, line_y, text_w, BODY_SCALE, draw::MUTED);
            }
        }
        answer_y = panel.y + panel.h;
        if !bubble.lines.is_empty() {
            answer_y += 10;
        }
    }
    for (index, line) in bubble.lines.iter().enumerate() {
        let line_y = answer_y + index as i32 * LINE_H;
        if line_y >= rect.y + 2 && line_y + LINE_H <= rect.y + rect.h {
            let (line_color, line_fill) = match line.kind {
                LineKind::Text => (draw::TEXT, None),
                LineKind::Code => (
                    draw::rgba(186, 230, 253, 255),
                    Some(draw::rgba(5, 13, 24, 255)),
                ),
            };
            if let Some(fill) = line_fill {
                canvas.rounded(x + 8, line_y - 3, width - 16, LINE_H, 4, fill);
            }
            canvas.fit_text(
                &line.text,
                x + 17,
                line_y,
                width - 30,
                BODY_SCALE,
                line_color,
            );
        }
    }
}

fn scroll_offset(scroll: usize, overflow: i32) -> i32 {
    let max_scroll = (overflow + STEP - 1) / STEP;
    (scroll.min(max_scroll as usize) as i32 * STEP).min(overflow)
}

fn draw_transcript(canvas: &mut Canvas, state: &AppState, rect: Rect) {
    if rect.h < 60 || rect.w < 120 {
        return;
    }
    if state.messages.is_empty() && !state.is_thinking() {
        draw_empty(canvas, rect);
        return;
    }
    let max_bubble = max_bubble_width(rect);
    let text_max = (max_bubble - 44).max(80);
    let mut bubbles: Vec<Bubble> = state
        .messages
        .iter()
        .map(|message| {
            let has_reasoning = message.who == Who::Bot && !message.reasoning.trim().is_empty();
            let reasoning = if has_reasoning {
                wrap_plain(message.reasoning.trim(), text_max, BODY_SCALE)
            } else {
                Vec::new()
            };
            let reasoning_panel_h = reasoning_panel_height(reasoning.len());
            let has_answer = !message.text.is_empty();
            let lines = if has_answer {
                parse_markdown(&message.text, text_max, BODY_SCALE)
            } else {
                Vec::new()
            };
            let answer_h = if has_answer {
                (lines.len() as i32 - 1) * LINE_H + 15
            } else {
                0
            };
            let height = if has_reasoning {
                BUBBLE_TOP + reasoning_panel_h + if has_answer { 10 + answer_h } else { 0 } + 13
            } else if has_answer {
                BUBBLE_TOP + answer_h + 13
            } else {
                41
            };
            Bubble {
                who: message.who,
                reasoning,
                reasoning_panel_h,
                lines,
                height,
                typing: false,
                stop: message.stop,
            }
        })
        .collect();
    if state.is_thinking() && state.messages.last().map(|m| m.who) == Some(Who::User) {
        bubbles.push(Bubble {
            who: Who::Bot,
            reasoning: Vec::new(),
            reasoning_panel_h: 0,
            lines: Vec::new(),
            height: 40,
            typing: true,
            stop: None,
        });
    }
    let total: i32 = bubbles
        .iter()
        .map(|bubble| LABEL_H + bubble.height + ITEM_GAP)
        .sum::<i32>()
        - ITEM_GAP;
    let inner = (rect.h - 16).max(1);
    let overflow = (total - inner).max(0);
    let scroll = scroll_offset(state.scroll, overflow);
    let mut y = rect.y + 8 - (overflow - scroll);
    canvas.set_clip(Some(Region {
        x0: rect.x.max(0) as usize,
        y0: rect.y.max(0) as usize,
        x1: (rect.x + rect.w).max(0) as usize,
        y1: (rect.y + rect.h).max(0) as usize,
    }));
    for bubble in &bubbles {
        let bubble_y = y + LABEL_H;
        let visible = bubble_y + bubble.height > rect.y - 2 && bubble_y < rect.y + rect.h + 2;
        if visible {
            if bubble.typing {
                draw_typing(canvas, state, rect, bubble_y, y);
            } else {
                draw_bubble(canvas, rect, bubble, y, bubble_y);
            }
        }
        y += LABEL_H + bubble.height + ITEM_GAP;
    }
    canvas.set_clip(None);
    if overflow > 0 {
        let track_x = rect.x + rect.w - 6;
        let track_y = rect.y + 10;
        let track_h = rect.h - 20;
        let thumb_h = (track_h * inner / total.max(1)).clamp(28, track_h.max(1));
        let travel = (track_h - thumb_h).max(0);
        let thumb_y = track_y + travel - scroll * travel / overflow.max(1);
        canvas.rounded(
            track_x,
            track_y,
            4,
            track_h,
            2,
            with_alpha(CARD_BORDER, 150),
        );
        canvas.rounded(track_x, thumb_y, 4, thumb_h, 2, with_alpha(ACCENT, 210));
    }
}

fn draw_input(canvas: &mut Canvas, state: &AppState, l: &Layout) {
    let hovering = matches!(state.hover, Hit::Input | Hit::Send);
    let border = if hovering {
        with_alpha(ACCENT, 170)
    } else {
        CARD_BORDER
    };
    framed(canvas, l.input, 12, border, FIELD);
    let blink = state.tick % 28 < 14;
    let text_y = text_center_y(l.input, BODY_SCALE);
    let max_text = (l.input.w - 34).max(20);
    let text = if state.input.is_empty() {
        "Message Maya...".to_string()
    } else {
        tail_text(&state.input, max_text, BODY_SCALE)
    };
    let color = if state.input.is_empty() {
        draw::MUTED
    } else {
        draw::TEXT
    };
    canvas.text(&text, l.input.x + 16, text_y, BODY_SCALE, color);
    if blink {
        let caret_x = l.input.x + 19 + Canvas::text_width(&text, BODY_SCALE);
        if caret_x < l.input.x + l.input.w - 12 {
            canvas.rounded(caret_x, l.input.y + 15, 2, 18, 1, ACCENT);
        }
    }
    let enabled = !state.input.trim().is_empty();
    let send_hover = state.hover == Hit::Send;
    let (top, bottom, ink) = if !enabled {
        (
            draw::rgba(30, 52, 74, 255),
            draw::rgba(23, 41, 61, 255),
            with_alpha(draw::MUTED, 190),
        )
    } else if send_hover {
        (
            draw::rgba(110, 231, 213, 255),
            draw::rgba(45, 212, 191, 255),
            draw::rgba(5, 26, 32, 255),
        )
    } else {
        (
            ACCENT,
            draw::rgba(20, 184, 166, 255),
            draw::rgba(5, 26, 32, 255),
        )
    };
    canvas.rounded_shaded(l.send.x, l.send.y, l.send.w, l.send.h, 12, (top, bottom));
    centered_in(canvas, "Send", l.send, 2, ink);
}

fn draw_right(canvas: &mut Canvas, state: &AppState, l: &Layout) {
    let right = l.right;
    canvas.text("COMPANION", right.x + 20, right.y + 18, 1, draw::MUTED);
    canvas.text("Maya", right.x + 20, right.y + 34, 3, draw::TEXT);
    let name_w = Canvas::text_width("Maya", 3);
    let chip = Rect {
        x: right.x + 20 + name_w + 12,
        y: right.y + 32,
        w: 56,
        h: 22,
    };
    framed(
        canvas,
        chip,
        11,
        with_alpha(ACCENT, 38),
        with_alpha(ACCENT, 16),
    );
    centered_in(canvas, "LOCAL", chip, 1, ACCENT);
    let (status, dot) = if state.is_thinking() {
        ("Thinking", PINK)
    } else if state.speaking {
        ("Speaking", ACCENT_BLUE)
    } else {
        ("Online", SUCCESS)
    };
    let pulse = if state.is_thinking() && (state.tick / 8).is_multiple_of(2) {
        150
    } else {
        255
    };
    let status_w = Canvas::text_width(status, 1);
    let sx = right.x + right.w - 20 - status_w;
    canvas.text(status, sx, right.y + 26, 1, draw::MUTED);
    canvas.rounded(sx - 14, right.y + 29, 7, 7, 3, with_alpha(dot, pulse));
    let stage = stage_rect(l);
    state.avatar_cache.draw(
        canvas,
        avatar::Area {
            x: stage.x,
            y: stage.y,
            width: stage.w,
            height: stage.h,
        },
        state.emotion,
        state.speaking || state.is_thinking(),
        state.tick,
    );
    let by = bar_y(l);
    let inner_x = right.x + 20;
    let inner_w = right.w - 40;
    canvas.text("MOOD", inner_x, by, 1, draw::MUTED);
    let label = state.emotion.label();
    let label_w = Canvas::text_width(label, 2);
    canvas.text(
        label,
        inner_x + inner_w - label_w,
        by - 4,
        2,
        state.emotion.color(),
    );
    let gap = 8;
    let segment = ((inner_w - gap * 4) / 5).max(1);
    for slot in 0..5 {
        let x = inner_x + slot * (segment + gap);
        let active = slot < state.emotion.level();
        canvas.rounded(
            x,
            by + 24,
            segment,
            6,
            3,
            if active { state.emotion.color() } else { TRACK },
        );
    }
}

fn draw_tools(canvas: &mut Canvas, l: &Layout) {
    let panel = l.transcript;
    if panel.w < 240 || panel.h < 160 {
        return;
    }
    canvas.soft_shadow(panel.x, panel.y, panel.w, panel.h, 14);
    framed_shaded(
        canvas,
        panel,
        14,
        BOT_BORDER,
        (draw::rgba(12, 25, 43, 255), draw::rgba(8, 18, 33, 255)),
    );
    canvas.set_clip(Some(Region {
        x0: panel.x.max(0) as usize,
        y0: panel.y.max(0) as usize,
        x1: (panel.x + panel.w).max(0) as usize,
        y1: (panel.y + panel.h).max(0) as usize,
    }));
    let x = panel.x + 18;
    let max_w = panel.w - 36;
    let bottom = panel.y + panel.h - 14;
    let mut y = panel.y + 14;
    canvas.text("TOOLS", x, y, 2, ACCENT);
    let title_w = Canvas::text_width("TOOLS", 2);
    canvas.fit_text(
        "read tools approved, write tools need confirmation",
        x + title_w + 12,
        y + 4,
        max_w - title_w - 12,
        1,
        draw::MUTED,
    );
    y += 28;
    for tool in &harness::TOOLS {
        if y + 21 > bottom {
            break;
        }
        let color = if tool.access == harness::READ {
            SUCCESS
        } else {
            PINK
        };
        canvas.text(tool.name, x, y, 2, draw::TEXT);
        let name_w = Canvas::text_width(tool.name, 2);
        canvas.text(
            &format!("[{}]", tool.access),
            x + name_w + 10,
            y + 4,
            1,
            color,
        );
        y += 21;
        for line in wrap_line(tool.description, max_w, 1) {
            if y + 14 > bottom {
                break;
            }
            canvas.text(&line, x, y, 1, draw::MUTED);
            y += 15;
        }
        for line in wrap_code(tool.schema, max_w, 1) {
            if y + 14 > bottom {
                break;
            }
            canvas.text(&line, x, y, 1, draw::CYAN);
            y += 15;
        }
        y += 7;
    }
    if y + 18 <= bottom {
        canvas.rect(x, y, max_w, 1, with_alpha(CARD_BORDER, 170));
        y += 10;
        canvas.text("SYSTEM PROMPT", x, y, 1, ACCENT);
        y += 17;
        for line in wrap_line(harness::SYSTEM_PROMPT, max_w, 1) {
            if y + 14 > bottom {
                break;
            }
            canvas.text(&line, x, y, 1, draw::MUTED);
            y += 15;
        }
    }
    canvas.set_clip(None);
}

pub fn render(canvas: &mut Canvas, state: &AppState) {
    let width = canvas.width as i32;
    let height = canvas.height as i32;
    let l = layout(width, height);
    {
        let mut guard = state.chrome.borrow_mut();
        let stale = guard
            .as_ref()
            .map(|base| base.width != canvas.width || base.height != canvas.height)
            .unwrap_or(true);
        if stale {
            let mut base = Canvas::new(canvas.width, canvas.height);
            draw_chrome(&mut base, &l);
            *guard = Some(base);
        }
        canvas
            .pixels
            .copy_from_slice(&guard.as_ref().expect("cached chrome").pixels);
    }
    draw_title(canvas, state, width);
    draw_header(canvas, state, &l);
    draw_transcript(canvas, state, l.transcript);
    if state.tools_open {
        draw_tools(canvas, &l);
    }
    draw_input(canvas, state, &l);
    draw_right(canvas, state, &l);
    if state.picker_open {
        draw_picker(canvas, state, &l);
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn state() -> AppState {
        let mut state = AppState::new();
        state.input = "hello there".to_string();
        state
    }

    #[test]
    fn layout_gives_chat_two_thirds_of_the_width() {
        let l = layout(WINDOW_WIDTH as i32, WINDOW_HEIGHT as i32);
        let ratio = l.chat.w as f32 / (l.chat.w + l.right.w) as f32;
        assert!((ratio - 2.0 / 3.0).abs() < 0.01);
        assert!(l.transcript.y > l.header.y);
        assert!(l.input.y > l.transcript.y);
    }

    #[test]
    fn title_buttons_win_over_content_hits() {
        let width = WINDOW_WIDTH as i32;
        let height = WINDOW_HEIGHT as i32;
        let (_, _, close) = title_buttons(width);
        assert_eq!(
            hit_test(&state(), close.x + 10, 10, width, height),
            Hit::TitleClose
        );
        assert_eq!(title_hit(width, close.x + 10, 10), Some(Hit::TitleClose));
    }

    #[test]
    fn input_send_clear_and_picker_hits_match_layout() {
        let l = layout(WINDOW_WIDTH as i32, WINDOW_HEIGHT as i32);
        let state = state();
        let width = WINDOW_WIDTH as i32;
        let height = WINDOW_HEIGHT as i32;
        assert_eq!(
            hit_test(&state, l.input.x + 10, l.input.y + 10, width, height),
            Hit::Input
        );
        assert_eq!(
            hit_test(&state, l.send.x + 10, l.send.y + 10, width, height),
            Hit::Send
        );
        assert_eq!(
            hit_test(&state, l.clear.x + 10, l.clear.y + 10, width, height),
            Hit::Clear
        );
        assert_eq!(
            hit_test(&state, l.picker.x + 10, l.picker.y + 10, width, height),
            Hit::Picker
        );
        assert_eq!(
            hit_test(&state, l.system.x + 10, l.system.y + 10, width, height),
            Hit::System
        );
    }

    #[test]
    fn system_checkbox_toggles_and_renders_both_states() {
        let mut state = state();
        let l = layout(WINDOW_WIDTH as i32, WINDOW_HEIGHT as i32);
        let width = WINDOW_WIDTH as i32;
        let height = WINDOW_HEIGHT as i32;
        assert!(state.system_prompt);
        assert_eq!(
            hit_test(&state, l.system.x + 10, l.system.y + 10, width, height),
            Hit::System
        );
        state.toggle_system();
        assert!(!state.system_prompt);
        let mut canvas = Canvas::new(WINDOW_WIDTH as usize, WINDOW_HEIGHT as usize);
        render(&mut canvas, &state);
        assert!(canvas.pixels.iter().any(|pixel| *pixel != 0));
        state.toggle_system();
        assert!(state.system_prompt);
    }

    #[test]
    fn emoji_and_emotion_detection_follow_user_words() {
        assert_eq!(Emotion::from_text("thanks, that is great"), Emotion::Happy);
        assert_eq!(Emotion::from_text("I feel sad about it"), Emotion::Sad);
        assert_eq!(Emotion::from_text("what is a borrow?"), Emotion::Surprised);
        assert_eq!(Emotion::from_text("show me a loop"), Emotion::Neutral);
    }

    #[test]
    fn send_clear_and_streaming_change_the_transcript() {
        let mut state = AppState::new();
        state.model = None;
        state.input = "hello there".to_string();
        state.send();
        assert_eq!(state.messages.len(), 2);
        assert!(state.input.is_empty());
        assert!(state.speaking);
        state.clear();
        assert!(state.messages.is_empty());
        assert!(!state.speaking);
    }

    #[test]
    fn scroll_zero_shows_the_bottom_and_scroll_moves_up() {
        assert_eq!(scroll_offset(0, 200), 0);
        assert_eq!(scroll_offset(1, 200), STEP);
        assert_eq!(scroll_offset(2, 200), STEP * 2);
        assert_eq!(scroll_offset(999, 200), 200);
        assert_eq!(scroll_offset(3, 0), 0);
    }

    #[test]
    fn fenced_code_blocks_keep_spacing_and_hide_fences() {
        let text = "before\n```rust\nfn main() {\n    let x = 1;\n\n    x\n}\n```\nafter";
        let lines = parse_markdown(text, 600, BODY_SCALE);
        let summary: Vec<(LineKind, &str)> = lines
            .iter()
            .map(|line| (line.kind, line.text.as_str()))
            .collect();
        assert_eq!(
            summary,
            vec![
                (LineKind::Text, "before"),
                (LineKind::Code, "fn main() {"),
                (LineKind::Code, "    let x = 1;"),
                (LineKind::Code, ""),
                (LineKind::Code, "    x"),
                (LineKind::Code, "}"),
                (LineKind::Text, "after"),
            ]
        );
        assert!(lines.iter().all(|line| !line.text.contains("```")));
    }

    #[test]
    fn unclosed_fence_streams_as_code() {
        let lines = parse_markdown("intro\n```rust\n    let mut n = ", 600, BODY_SCALE);
        assert_eq!(lines.len(), 2);
        assert_eq!(lines[0].kind, LineKind::Text);
        assert_eq!(lines[1].kind, LineKind::Code);
        assert_eq!(lines[1].text, "    let mut n = ");
        let long = parse_markdown("```\n    abcdefghij\n```", 30, BODY_SCALE);
        assert!(long.iter().all(|line| line.kind == LineKind::Code));
        assert_eq!(
            long.iter()
                .map(|line| line.text.as_str())
                .collect::<String>(),
            "    abcdefghij"
        );
    }

    #[test]
    fn tools_button_toggles_the_panel_and_hit_test_finds_it() {
        let mut state = state();
        let l = layout(WINDOW_WIDTH as i32, WINDOW_HEIGHT as i32);
        let width = WINDOW_WIDTH as i32;
        let height = WINDOW_HEIGHT as i32;
        assert_eq!(
            hit_test(&state, l.tools.x + 10, l.tools.y + 10, width, height),
            Hit::Tools
        );
        state.toggle_tools();
        assert!(state.tools_open);
        let mut canvas = Canvas::new(WINDOW_WIDTH as usize, WINDOW_HEIGHT as usize);
        render(&mut canvas, &state);
        assert!(canvas.pixels.iter().any(|pixel| *pixel != 0));
        state.toggle_picker();
        assert!(state.picker_open);
        assert!(!state.tools_open);
        state.toggle_tools();
        assert!(state.tools_open);
        assert!(!state.picker_open);
    }

    #[test]
    fn tick_streams_pieces_and_finishes_on_done() {
        let mut state = AppState::new();
        state.model = None;
        state.messages.push(Message {
            who: Who::User,
            reasoning: String::new(),
            text: "hi".to_string(),
            stop: None,
        });
        let (sender, receiver) = mpsc::channel();
        state.stream = Some(receiver);
        state.stream_cancel = Some(Arc::new(AtomicBool::new(false)));
        state.emotion = Emotion::Thinking;
        assert!(state.is_thinking());
        sender
            .send(brain::StreamEvent::Reasoning("check the input".to_string()))
            .unwrap();
        assert!(state.tick());
        assert_eq!(state.messages.len(), 2);
        assert_eq!(state.messages[1].reasoning, "check the input");
        assert_eq!(state.messages[1].text, "");
        sender
            .send(brain::StreamEvent::Token("hel".to_string()))
            .unwrap();
        sender
            .send(brain::StreamEvent::Token("lo".to_string()))
            .unwrap();
        assert!(state.tick());
        assert_eq!(state.messages.len(), 2);
        assert_eq!(state.messages[1].who, Who::Bot);
        assert_eq!(state.messages[1].reasoning, "check the input");
        assert_eq!(state.messages[1].text, "hello");
        assert_eq!(state.messages[1].stop, None);
        sender
            .send(brain::StreamEvent::Done(StopReason::Eos))
            .unwrap();
        assert!(state.tick());
        assert_eq!(state.messages[1].stop, Some(StopReason::Eos));
        assert!(!state.is_thinking());
        assert!(state.speaking);
    }

    #[test]
    fn transcript_prompt_includes_all_previous_turns() {
        let messages = vec![
            Message {
                who: Who::User,
                reasoning: String::new(),
                text: "hi".to_string(),
                stop: None,
            },
            Message {
                who: Who::Bot,
                reasoning: "private thought".to_string(),
                text: "hello".to_string(),
                stop: Some(StopReason::Eos),
            },
            Message {
                who: Who::User,
                reasoning: String::new(),
                text: "next".to_string(),
                stop: None,
            },
        ];
        let segments = transcript_segments(&messages, true);
        assert_eq!(segments.len(), 4);
        assert!(segments[0].starts_with(harness::SYSTEM_MARKER));
        assert_eq!(&segments[1..], &["hi", "hello", "next"]);
        let marker_count: usize = segments
            .iter()
            .map(|text| text.matches(harness::SYSTEM_MARKER).count())
            .sum();
        assert_eq!(marker_count, 1);
        assert!(!segments.iter().any(|text| text.contains("private thought")));
        let without_system = transcript_segments(&messages, false);
        assert_eq!(without_system, ["hi", "hello", "next"]);
        assert!(!without_system.iter().any(|text| text.contains("TOOLS (")));
    }

    #[test]
    fn clear_cancels_the_active_stream() {
        let mut state = AppState::new();
        state.model = None;
        state.input = "hi".to_string();
        state.send();
        state.messages.push(Message {
            who: Who::User,
            reasoning: String::new(),
            text: "again".to_string(),
            stop: None,
        });
        let (_sender, receiver) = mpsc::channel();
        let cancel = Arc::new(AtomicBool::new(false));
        state.stream = Some(receiver);
        state.stream_cancel = Some(Arc::clone(&cancel));
        state.clear();
        assert!(!state.is_thinking());
        assert!(cancel.load(Ordering::Relaxed));
    }

    #[test]
    fn render_fills_canvas_without_panicking() {
        let mut state = state();
        let mut empty = Canvas::new(WINDOW_WIDTH as usize, WINDOW_HEIGHT as usize);
        render(&mut empty, &state);
        assert!(empty.pixels.iter().any(|pixel| *pixel != 0));
        state.messages.push(Message {
            who: Who::User,
            reasoning: String::new(),
            text: "Hello, how are you today?".to_string(),
            stop: None,
        });
        state.messages.push(Message {
            who: Who::Bot,
            reasoning: "The user greeted me. Reply warmly and ask what they need.".to_string(),
            text: "I'm doing well. What can I help you with?".to_string(),
            stop: Some(StopReason::Eos),
        });
        state.messages.push(Message {
            who: Who::Bot,
            reasoning: "Show a short Rust example in a fenced block.".to_string(),
            text: "Example:\n```rust\nfn main() {\n    println!(\"hi\");\n}\n```".to_string(),
            stop: Some(StopReason::Cap),
        });
        for emotion in [
            Emotion::Neutral,
            Emotion::Happy,
            Emotion::Sad,
            Emotion::Angry,
            Emotion::Surprised,
            Emotion::Thinking,
        ] {
            state.emotion = emotion;
            let mut canvas = Canvas::new(WINDOW_WIDTH as usize, WINDOW_HEIGHT as usize);
            render(&mut canvas, &state);
            assert!(canvas.pixels.iter().any(|pixel| *pixel != 0));
        }
    }
}
