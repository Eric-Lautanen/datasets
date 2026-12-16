use crate::avatar;
use crate::brain::{self, Generator, Model, ModelEntry};
use crate::draw::{self, Canvas};
use std::cell::RefCell;

pub use crate::avatar::Emotion;

pub const WINDOW_WIDTH: u32 = 1360;
pub const WINDOW_HEIGHT: u32 = 800;
pub const TITLE_H: i32 = 34;

const TOP: u32 = 0xff2fa6a6;
const TOP_LIGHT: u32 = 0xff62ccc3;
const USER_BUBBLE: u32 = 0xff245ea8;
const BOT_BUBBLE: u32 = 0xff182c47;
const PINK: u32 = 0xfff08ba8;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Who {
    User,
    Bot,
}

#[derive(Clone)]
pub struct Message {
    pub who: Who,
    pub text: String,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Hit {
    TitleMin,
    TitleMax,
    TitleClose,
    Input,
    Send,
    Clear,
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
    header: Rect,
    transcript: Rect,
    input: Rect,
    send: Rect,
    clear: Rect,
    picker: Rect,
    right: Rect,
}

fn layout(width: i32, height: i32) -> Layout {
    // The chat column takes two thirds of the usable width; the
    // companion panel gets the remaining third.
    let outer = 16;
    let gap = 16;
    let top = TITLE_H + 12;
    let usable = width - outer * 2 - gap;
    let left_w = usable * 2 / 3;
    let right_w = usable - left_w;
    let left = Rect {
        x: outer,
        y: top,
        w: left_w,
        h: height - top - outer,
    };
    let header = Rect {
        x: left.x + 12,
        y: left.y + 12,
        w: left.w - 24,
        h: 48,
    };
    let input_y = left.y + left.h - 64;
    let input = Rect {
        x: header.x,
        y: input_y,
        w: header.w - 112,
        h: 48,
    };
    let send = Rect {
        x: input.x + input.w + 10,
        y: input_y,
        w: 102,
        h: 48,
    };
    let clear = Rect {
        x: header.x + header.w - 92,
        y: header.y + 8,
        w: 80,
        h: 32,
    };
    let picker = Rect {
        x: header.x + 12,
        y: header.y + 8,
        w: header.w - 116,
        h: 32,
    };
    let transcript = Rect {
        x: header.x,
        y: header.y + header.h + 10,
        w: header.w,
        h: input_y - header.y - header.h - 20,
    };
    let right = Rect {
        x: outer + left_w + gap,
        y: top,
        w: right_w,
        h: height - top - outer,
    };
    Layout {
        header,
        transcript,
        input,
        send,
        clear,
        picker,
        right,
    }
}

fn bar_y(l: &Layout) -> i32 {
    l.right.y + l.right.h - 62
}

fn stage_rect(l: &Layout) -> Rect {
    Rect {
        x: l.right.x + 12,
        y: l.right.y + 86,
        w: l.right.w - 24,
        h: bar_y(l) - l.right.y - 96,
    }
}

fn ground_y(l: &Layout) -> i32 {
    let stage = stage_rect(l);
    stage.y + stage.h - 10
}

fn title_buttons(width: i32) -> (Rect, Rect, Rect) {
    (
        Rect {
            x: width - 132,
            y: 0,
            w: 44,
            h: TITLE_H,
        },
        Rect {
            x: width - 88,
            y: 0,
            w: 44,
            h: TITLE_H,
        },
        Rect {
            x: width - 44,
            y: 0,
            w: 44,
            h: TITLE_H,
        },
    )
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
    pub model_status: String,
    pub picker_open: bool,
    pub picker_scroll: usize,
    pub scroll: usize,
    pub model: Option<Model>,
    pub avatar_cache: avatar::Cache,
    chrome: RefCell<Option<Canvas>>,
    generator: Option<Generator>,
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
            model_status: String::new(),
            picker_open: false,
            picker_scroll: 0,
            scroll: 0,
            model: None,
            avatar_cache: avatar::Cache::default(),
            chrome: RefCell::new(None),
            generator: None,
        };
        state.load_selected();
        state
    }

    pub fn model_label(&self) -> String {
        match self.models.get(self.model_index) {
            Some(entry) => entry.label.clone(),
            None => "built-in replies".to_string(),
        }
    }

    pub fn load_selected(&mut self) {
        let Some(entry) = self.models.get(self.model_index).cloned() else {
            self.model = None;
            self.model_status = "No checkpoints found - built-in replies".to_string();
            return;
        };
        match Model::load(&entry.path) {
            Ok(model) => {
                self.model_status = format!("Loaded {}", entry.label);
                self.model = Some(model);
            }
            Err(error) => {
                self.model = None;
                self.model_status = format!("Load failed: {error}");
            }
        }
    }

    pub fn send(&mut self) {
        let text = self.input.trim().to_string();
        if text.is_empty() {
            return;
        }
        self.messages.push(Message {
            who: Who::User,
            text,
        });
        self.input.clear();
        self.scroll = 0;
        self.base_emotion = Emotion::from_text(&self.messages.last().unwrap().text);
        self.emotion = Emotion::Thinking;
        self.speaking = false;
        self.talk_ticks = 0;
        let prompt = self.messages.last().unwrap().text.clone();
        if let Some(model) = &self.model {
            self.generator = Some(model.start(&prompt, 56));
        } else {
            let answer = brain::fallback(&prompt);
            self.messages.push(Message {
                who: Who::Bot,
                text: answer,
            });
            self.emotion = self.base_emotion;
            self.speaking = true;
            self.talk_ticks = 40;
        }
    }

    pub fn reset_chrome(&mut self) {
        *self.chrome.borrow_mut() = None;
    }

    pub fn clear(&mut self) {
        self.messages.clear();
        self.input.clear();
        self.generator = None;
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
            .map(|message| message.text.len())
            .unwrap_or(0);
        self.tick = self.tick.wrapping_add(1);
        if let Some(generator) = self.generator.as_mut() {
            // A few tokens per tick keep the mouth animation live while
            // the answer streams into the bubble.
            let (piece, ended) = generator.advance(3);
            if !piece.is_empty() {
                if self
                    .messages
                    .last()
                    .map(|message| message.who == Who::Bot)
                    .unwrap_or(false)
                {
                    if let Some(last) = self.messages.last_mut() {
                        last.text.push_str(&piece);
                    }
                } else {
                    self.messages.push(Message {
                        who: Who::Bot,
                        text: piece,
                    });
                }
            }
            if ended {
                self.generator = None;
                self.speaking = true;
                self.talk_ticks = 50;
                if let Some(last) = self.messages.last_mut() {
                    let detected = Emotion::from_text(&last.text);
                    self.base_emotion = if detected == Emotion::Neutral {
                        self.base_emotion
                    } else {
                        detected
                    };
                }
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
            .map(|message| message.text.len())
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
        self.generator.is_some()
    }
}

pub fn hit_test(state: &AppState, x: i32, y: i32, width: i32, height: i32) -> Hit {
    let (minimize, maximize, close) = title_buttons(width);
    if minimize.contains(x, y) {
        return Hit::TitleMin;
    }
    if maximize.contains(x, y) {
        return Hit::TitleMax;
    }
    if close.contains(x, y) {
        return Hit::TitleClose;
    }
    let l = layout(width, height);
    if state.picker_open {
        let (list, _, up, down) = picker_parts(l.picker);
        let rows = picker_rows(state.models.len());
        let top = list.y + 4;
        let first = state.picker_scroll.min(rows.saturating_sub(1));
        for slot in 0..rows {
            let rect = Rect {
                x: list.x + 4,
                y: top + slot as i32 * 30,
                w: list.w - 8,
                h: 28,
            };
            if rect.contains(x, y) && first + slot < state.models.len() {
                return Hit::PickerItem(first + slot);
            }
        }
        if up.contains(x, y) {
            return Hit::PickerUp;
        }
        if down.contains(x, y) {
            return Hit::PickerDown;
        }
        if list.contains(x, y) {
            return Hit::Picker;
        }
        return Hit::Picker;
    }
    if l.send.contains(x, y) {
        return Hit::Send;
    }
    if l.clear.contains(x, y) {
        return Hit::Clear;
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

fn picker_parts(picker: Rect) -> (Rect, Rect, Rect, Rect) {
    let rows = picker_rows(usize::MAX);
    let list = Rect {
        x: picker.x,
        y: picker.y + picker.h + 6,
        w: picker.w,
        h: rows as i32 * 30 + 38,
    };
    let up = Rect {
        x: list.x + list.w - 62,
        y: list.y + list.h - 32,
        w: 26,
        h: 26,
    };
    let down = Rect {
        x: list.x + list.w - 32,
        y: list.y + list.h - 32,
        w: 26,
        h: 26,
    };
    (list, picker, up, down)
}

fn wrap(text: &str, max_width: i32, scale: u32) -> Vec<String> {
    let mut lines = Vec::new();
    for paragraph in text.split('\n') {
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
    }
    if lines.is_empty() {
        lines.push(String::new());
    }
    lines
}

fn centered_text(canvas: &mut Canvas, text: &str, rect: Rect, scale: u32, color: u32, y: i32) {
    let width = Canvas::text_width(text, scale);
    canvas.text(text, rect.x + (rect.w - width) / 2, y, scale, color);
}

fn panel(canvas: &mut Canvas, rect: Rect, fill: u32) {
    canvas.round_rect(rect.x, rect.y, rect.w, rect.h, 14, draw::BORDER);
    canvas.round_rect(rect.x + 1, rect.y + 1, rect.w - 2, rect.h - 2, 13, fill);
}

fn draw_chrome(canvas: &mut Canvas, l: &Layout) {
    let width = canvas.width as i32;
    let height = canvas.height as i32;
    canvas.gradient(0, 0, width, height, draw::BG_TOP, draw::BG_BOTTOM);
    canvas.rect(
        l.right.x - 8,
        l.right.y + 8,
        1,
        l.right.h - 16,
        draw::rgba(28, 54, 87, 120),
    );
    panel(canvas, l.header, draw::PANEL);
    panel(canvas, l.transcript, draw::rgba(9, 18, 33, 255));
    canvas.round_rect(l.input.x, l.input.y, l.input.w, l.input.h, 10, draw::BORDER);
    canvas.round_rect(
        l.input.x + 1,
        l.input.y + 1,
        l.input.w - 2,
        l.input.h - 2,
        9,
        draw::rgba(13, 26, 44, 255),
    );
    panel(canvas, l.right, draw::PANEL);
    let stage = stage_rect(l);
    canvas.round_rect(
        stage.x,
        stage.y,
        stage.w,
        stage.h,
        12,
        draw::rgba(11, 28, 45, 255),
    );
    for glow in [170, 130, 90] {
        canvas.ellipse(
            stage.x + stage.w / 2,
            stage.y + stage.h / 2,
            glow,
            glow,
            draw::rgba(47, 166, 166, 9),
        );
    }
    let ground = ground_y(l);
    for radius in [104, 84, 64, 44] {
        canvas.ellipse(
            stage.x + stage.w / 2,
            ground,
            radius,
            radius / 9,
            draw::rgba(6, 16, 30, 34),
        );
    }
    canvas.line(
        stage.x + 22,
        ground,
        stage.x + stage.w - 22,
        ground,
        1,
        draw::BORDER,
    );
}

fn draw_title(canvas: &mut Canvas, state: &AppState, width: i32) {
    canvas.rect(0, 0, width, TITLE_H, draw::rgba(4, 10, 22, 255));
    canvas.rect(0, TITLE_H - 1, width, 1, draw::BORDER);
    canvas.round_rect(10, 6, 22, 22, 6, TOP);
    canvas.ellipse(21, 13, 5, 5, draw::TEXT);
    canvas.round_rect(15, 20, 12, 5, 2, draw::TEXT);
    canvas.text("Chat Companion", 42, 5, 2, draw::TEXT);
    canvas.text("std-only local chat", 190, 9, 1, draw::MUTED);
    canvas.fit_text(&state.model_status, 350, 9, 380, 1, draw::MUTED);
    let (minimize, maximize, close) = title_buttons(width);
    for (rect, hit) in [
        (minimize, Hit::TitleMin),
        (maximize, Hit::TitleMax),
        (close, Hit::TitleClose),
    ] {
        let hovered = state.hover == hit;
        let close_hover = hovered && hit == Hit::TitleClose;
        let base = if close_hover {
            draw::rgba(224, 64, 82, 255)
        } else if hovered {
            draw::rgba(47, 166, 166, 55)
        } else {
            draw::rgba(4, 10, 22, 255)
        };
        canvas.rect(rect.x, rect.y, rect.w, rect.h, base);
        let ink = if close_hover { draw::TEXT } else { draw::MUTED };
        match hit {
            Hit::TitleMin => canvas.rect(rect.x + 16, rect.y + 16, 12, 2, ink),
            Hit::TitleMax => {
                canvas.rect(rect.x + 17, rect.y + 12, 10, 2, ink);
                canvas.rect(rect.x + 17, rect.y + 22, 10, 2, ink);
                canvas.rect(rect.x + 17, rect.y + 12, 2, 12, ink);
                canvas.rect(rect.x + 25, rect.y + 12, 2, 12, ink);
            }
            _ => {
                canvas.line(rect.x + 17, rect.y + 12, rect.x + 27, rect.y + 22, 2, ink);
                canvas.line(rect.x + 27, rect.y + 12, rect.x + 17, rect.y + 22, 2, ink);
            }
        }
    }
}

fn draw_header(canvas: &mut Canvas, state: &AppState, l: &Layout) {
    let picker_color = if state.hover == Hit::Picker || state.picker_open {
        draw::PANEL_ALT
    } else {
        draw::rgba(13, 26, 44, 255)
    };
    canvas.round_rect(
        l.picker.x,
        l.picker.y,
        l.picker.w,
        l.picker.h,
        8,
        draw::BORDER,
    );
    canvas.round_rect(
        l.picker.x + 1,
        l.picker.y + 1,
        l.picker.w - 2,
        l.picker.h - 2,
        7,
        picker_color,
    );
    canvas.round_rect(l.picker.x + 9, l.picker.y + 10, 8, 8, 2, TOP_LIGHT);
    canvas.fit_text(
        &state.model_label(),
        l.picker.x + 24,
        l.picker.y + 8,
        l.picker.w - 40,
        2,
        draw::TEXT,
    );
    canvas.line(
        l.picker.x + l.picker.w - 22,
        l.picker.y + 12,
        l.picker.x + l.picker.w - 16,
        l.picker.y + 18,
        2,
        draw::MUTED,
    );
    canvas.line(
        l.picker.x + l.picker.w - 16,
        l.picker.y + 18,
        l.picker.x + l.picker.w - 10,
        l.picker.y + 12,
        2,
        draw::MUTED,
    );
    let clear_color = if state.hover == Hit::Clear {
        draw::rgba(224, 90, 110, 220)
    } else {
        draw::PANEL_ALT
    };
    canvas.round_rect(l.clear.x, l.clear.y, l.clear.w, l.clear.h, 8, clear_color);
    centered_text(canvas, "Clear", l.clear, 2, draw::TEXT, l.clear.y + 8);
}

fn draw_picker(canvas: &mut Canvas, state: &AppState, l: &Layout) {
    let (list, _, up, down) = picker_parts(l.picker);
    canvas.round_rect(list.x, list.y, list.w, list.h, 10, draw::BORDER);
    canvas.round_rect(
        list.x + 1,
        list.y + 1,
        list.w - 2,
        list.h - 2,
        9,
        draw::rgba(10, 22, 40, 255),
    );
    let rows = picker_rows(state.models.len());
    let first = state
        .picker_scroll
        .min(state.models.len().saturating_sub(1));
    for slot in 0..rows {
        let index = first + slot;
        if index >= state.models.len() {
            break;
        }
        let rect = Rect {
            x: list.x + 4,
            y: list.y + 4 + slot as i32 * 30,
            w: list.w - 8,
            h: 28,
        };
        let selected = index == state.model_index;
        if selected || state.hover == Hit::PickerItem(index) {
            canvas.round_rect(
                rect.x,
                rect.y,
                rect.w,
                rect.h,
                6,
                draw::rgba(47, 166, 166, 45),
            );
        }
        if selected {
            canvas.ellipse(rect.x + 14, rect.y + 14, 4, 4, TOP_LIGHT);
        }
        canvas.fit_text(
            &state.models[index].label,
            rect.x + 25,
            rect.y + 7,
            rect.w - 32,
            1,
            if selected { draw::TEXT } else { draw::MUTED },
        );
    }
    canvas.round_rect(up.x, up.y, up.w, up.h, 5, draw::PANEL_ALT);
    canvas.line(up.x + 8, up.y + 16, up.x + 13, up.y + 10, 2, draw::TEXT);
    canvas.line(up.x + 13, up.y + 10, up.x + 18, up.y + 16, 2, draw::TEXT);
    let total = format!("{} models", state.models.len());
    canvas.text(&total, list.x + 12, list.y + list.h - 26, 1, draw::MUTED);
    canvas.round_rect(down.x, down.y, down.w, down.h, 5, draw::PANEL_ALT);
    canvas.line(
        down.x + 8,
        down.y + 12,
        down.x + 13,
        down.y + 18,
        2,
        draw::TEXT,
    );
    canvas.line(
        down.x + 13,
        down.y + 18,
        down.x + 18,
        down.y + 12,
        2,
        draw::TEXT,
    );
}

struct Bubble {
    who: Who,
    lines: Vec<String>,
    height: i32,
}

fn draw_transcript(canvas: &mut Canvas, state: &AppState, rect: Rect) {
    let scale = 2;
    let line_h = 22;
    let max_width = rect.w - 52;
    let mut bubbles = Vec::new();
    for message in &state.messages {
        let lines = wrap(&message.text, max_width, scale);
        let height = lines.len() as i32 * line_h + 30;
        bubbles.push(Bubble {
            who: message.who,
            lines,
            height,
        });
    }
    if bubbles.is_empty() {
        canvas.text(
            "No messages yet. Type below and press Enter.",
            rect.x + 18,
            rect.y + 20,
            2,
            draw::MUTED,
        );
        canvas.text(
            state.model_status.as_str(),
            rect.x + 18,
            rect.y + 52,
            1,
            draw::rgba(112, 135, 165, 170),
        );
        return;
    }
    let total: i32 = bubbles.iter().map(|bubble| bubble.height + 10).sum();
    let overflow = (total - (rect.h - 16)).max(0);
    let max_scroll = (overflow + 29) / 30;
    let scroll = state.scroll.min(max_scroll as usize) as i32 * 30;
    let mut y = rect.y + 8 - overflow + scroll;
    for bubble in &bubbles {
        if y + bubble.height > rect.y + 4 && y < rect.y + rect.h - 4 {
            // Slack keeps fit_text from clipping the final word into "..".
            let mut width = 44;
            for line in &bubble.lines {
                width = width.max(Canvas::text_width(line, scale) + 44);
            }
            let width = width.min(rect.w - 24);
            let x = match bubble.who {
                Who::User => rect.x + rect.w - 12 - width,
                Who::Bot => rect.x + 12,
            };
            let fill = match bubble.who {
                Who::User => USER_BUBBLE,
                Who::Bot => BOT_BUBBLE,
            };
            canvas.round_rect(x, y, width, bubble.height, 9, fill);
            if bubble.who == Who::Bot {
                canvas.round_rect(x, y, 3, bubble.height, 2, TOP_LIGHT);
            }
            let name = match bubble.who {
                Who::User => "You",
                Who::Bot => "Maya",
            };
            let name_color = match bubble.who {
                Who::User => draw::rgba(205, 226, 255, 220),
                Who::Bot => TOP_LIGHT,
            };
            canvas.text(name, x + 12, y + 6, 1, name_color);
            for (index, line) in bubble.lines.iter().enumerate() {
                let line_y = y + 22 + index as i32 * line_h;
                if line_y >= rect.y + 6 && line_y + line_h <= rect.y + rect.h - 4 {
                    canvas.fit_text(line, x + 12, line_y, width - 20, scale, draw::TEXT);
                }
            }
        }
        y += bubble.height + 10;
    }
    if overflow > 0 {
        let track_h = rect.h - 24;
        let thumb_h = (track_h * (rect.h - 16) / total.max(1)).max(24);
        let travel = track_h - thumb_h;
        let thumb_y = rect.y + 12 + travel - scroll * travel / overflow.max(1);
        canvas.round_rect(
            rect.x + rect.w - 7,
            rect.y + 12,
            4,
            track_h,
            2,
            draw::BORDER,
        );
        canvas.round_rect(rect.x + rect.w - 7, thumb_y, 4, thumb_h, 2, TOP);
    }
}

fn draw_input(canvas: &mut Canvas, state: &AppState, l: &Layout) {
    let mut text = state.input.clone();
    let blink = state.tick % 28 < 14;
    if state.input.is_empty() {
        let placeholder = "Type a message...";
        canvas.text(placeholder, l.input.x + 14, l.input.y + 14, 2, draw::MUTED);
        if blink {
            canvas.text(
                "|",
                l.input.x + 14 + Canvas::text_width(placeholder, 2),
                l.input.y + 14,
                2,
                draw::TEXT,
            );
        }
    } else {
        if blink {
            text.push('|');
        }
        canvas.fit_text(
            &text,
            l.input.x + 14,
            l.input.y + 14,
            l.input.w - 28,
            2,
            draw::TEXT,
        );
    }
    let send_color = if state.hover == Hit::Send {
        draw::rgba(72, 205, 196, 255)
    } else {
        TOP
    };
    canvas.round_rect(
        l.send.x,
        l.send.y + 3,
        l.send.w,
        l.send.h,
        9,
        draw::rgba(20, 70, 80, 140),
    );
    canvas.round_rect(l.send.x, l.send.y, l.send.w, l.send.h, 9, send_color);
    centered_text(canvas, "Send", l.send, 2, draw::TEXT, l.send.y + 9);
    centered_text(
        canvas,
        "Enter",
        l.send,
        1,
        draw::rgba(230, 250, 250, 190),
        l.send.y + 30,
    );
}

fn draw_right(canvas: &mut Canvas, state: &AppState, l: &Layout) {
    canvas.text("COMPANION", l.right.x + 18, l.right.y + 16, 2, draw::MUTED);
    canvas.text("Maya", l.right.x + 18, l.right.y + 40, 3, draw::TEXT);
    canvas.round_rect(
        l.right.x + 102,
        l.right.y + 44,
        58,
        20,
        6,
        draw::rgba(47, 166, 166, 45),
    );
    canvas.text("LOCAL", l.right.x + 112, l.right.y + 47, 1, TOP_LIGHT);
    let status = if state.is_thinking() {
        "Thinking"
    } else if state.speaking {
        "Speaking"
    } else {
        "Online"
    };
    let dot_color = if state.is_thinking() {
        PINK
    } else {
        draw::rgba(47, 208, 123, 255)
    };
    canvas.ellipse(l.right.x + l.right.w - 74, l.right.y + 26, 5, 5, dot_color);
    canvas.text(
        status,
        l.right.x + l.right.w - 62,
        l.right.y + 20,
        1,
        draw::MUTED,
    );
    canvas.line(
        l.right.x + 18,
        l.right.y + 76,
        l.right.x + l.right.w - 18,
        l.right.y + 76,
        1,
        draw::BORDER,
    );
    let bar_y = bar_y(l);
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
    canvas.ellipse(l.right.x + 20, bar_y + 7, 5, 5, state.emotion.color());
    canvas.text("Mood", l.right.x + 32, bar_y, 2, draw::TEXT);
    canvas.text(
        state.emotion.label(),
        l.right.x + l.right.w - 20 - Canvas::text_width(state.emotion.label(), 2),
        bar_y,
        2,
        state.emotion.color(),
    );
    for slot in 0..5 {
        let x = l.right.x + 20 + slot * 38;
        let active = slot < state.emotion.level();
        canvas.round_rect(
            x,
            bar_y + 28,
            30,
            5,
            2,
            if active {
                state.emotion.color()
            } else {
                draw::BORDER
            },
        );
    }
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
        assert!(l.transcript.w + 24 > l.right.w * 2 - 4);
        assert!(l.transcript.w + 24 < l.right.w * 2 + 4);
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
    fn render_fills_canvas_without_panicking() {
        let mut state = state();
        state.messages.push(Message {
            who: Who::User,
            text: "Hello, how are you today?".to_string(),
        });
        state.messages.push(Message {
            who: Who::Bot,
            text: "I'm doing well. What can I help you with?".to_string(),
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
