mod avatar;
mod brain;
mod draw;
mod harness;
mod platform;
mod ui;

use draw::Canvas;
use platform::{Event, Key, Platform};
use std::time::Instant;
use ui::{AppState, Emotion, Hit, Message, Who, WINDOW_HEIGHT, WINDOW_WIDTH};

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum TitleAction {
    Minimize,
    Maximize,
    Close,
}

fn apply_click(state: &mut AppState, hit: Hit) -> Option<TitleAction> {
    // A click outside an open menu dismisses it before the click takes effect.
    if state.picker_open
        && !matches!(
            hit,
            Hit::Picker | Hit::PickerItem(_) | Hit::PickerUp | Hit::PickerDown
        )
    {
        state.picker_open = false;
    }
    if state.tools_open && hit != Hit::Tools {
        state.tools_open = false;
    }
    match hit {
        Hit::TitleMin => return Some(TitleAction::Minimize),
        Hit::TitleMax => return Some(TitleAction::Maximize),
        Hit::TitleClose => return Some(TitleAction::Close),
        Hit::Input | Hit::Transcript | Hit::None => {}
        Hit::Tools => state.toggle_tools(),
        Hit::System => state.toggle_system(),
        Hit::Send => state.send(),
        Hit::Clear => state.clear(),
        Hit::Picker => state.toggle_picker(),
        Hit::PickerItem(index) => state.choose_model(index),
        Hit::PickerUp => state.move_picker(-1),
        Hit::PickerDown => state.move_picker(1),
    }
    None
}

fn printable(ch: char) -> bool {
    !ch.is_control() && !('\u{F700}'..='\u{F8FF}').contains(&ch)
}

fn clean_paste(text: &str) -> String {
    text.chars()
        .map(|ch| match ch {
            '\n' | '\r' | '\t' => ' ',
            other => other,
        })
        .filter(|ch| printable(*ch))
        .collect()
}

fn copy_text(state: &AppState) -> String {
    if !state.input.is_empty() {
        return state.input.clone();
    }
    state
        .messages
        .iter()
        .rev()
        .find(|message| message.who == Who::Bot)
        .map(|message| message.text.clone())
        .unwrap_or_default()
}

fn apply_key(state: &mut AppState, key: Key) {
    if state.picker_open {
        match key {
            Key::Escape => state.picker_open = false,
            Key::Up => state.move_picker(-1),
            Key::Down => state.move_picker(1),
            Key::Enter => state.choose_model(state.picker_scroll),
            _ => {}
        }
        return;
    }
    if state.tools_open && key == Key::Escape {
        state.tools_open = false;
        return;
    }
    match key {
        Key::Enter => state.send(),
        Key::Backspace => {
            state.input.pop();
        }
        Key::Up => state.scroll = state.scroll.saturating_add(1),
        Key::Down => state.scroll = state.scroll.saturating_sub(1),
        Key::Escape => state.input.clear(),
        _ => {}
    }
}

fn demo(args: &[String]) {
    platform::init_text();
    let mut state = AppState::new();
    state.messages.push(Message {
        who: Who::User,
        reasoning: String::new(),
        text: "Hello, how are you today?".to_string(),
        stop: None,
    });
    state.messages.push(Message {
        who: Who::Bot,
        reasoning: String::new(),
        text: "I'm doing well, thanks for asking. What can I help you with?".to_string(),
        stop: Some(brain::StopReason::Eos),
    });
    state.messages.push(Message {
        who: Who::User,
        reasoning: String::new(),
        text: "Can you explain how a borrow works in Rust?".to_string(),
        stop: None,
    });
    state.messages.push(Message {
        who: Who::Bot,
        reasoning: "The user asks what a borrow is. Explain ownership without copying."
            .to_string(),
        text: "A borrow lets you use a value without taking ownership. The value stays with its owner, and the borrow ends when you are done with it.".to_string(),
        stop: Some(brain::StopReason::Cap),
    });
    let mut suffix = String::new();
    for argument in args {
        if let Some(mood) = argument.strip_prefix("--mood=") {
            state.emotion = match mood {
                "happy" => Emotion::Happy,
                "sad" => Emotion::Sad,
                "angry" => Emotion::Angry,
                "surprised" => Emotion::Surprised,
                "thinking" => Emotion::Thinking,
                _ => Emotion::Neutral,
            };
            suffix.push_str(&format!("-{mood}"));
        }
        if argument == "--picker" {
            state.toggle_picker();
            suffix.push_str("-picker");
        }
        if argument == "--tools" {
            state.tools_open = true;
            suffix.push_str("-tools");
        }
        if argument == "--no-system" {
            state.system_prompt = false;
            suffix.push_str("-nosys");
        }
    }
    let mut canvas = Canvas::new(WINDOW_WIDTH as usize, WINDOW_HEIGHT as usize);
    ui::render(&mut canvas, &state);
    let icon = std::env::temp_dir().join("chatcompanion-icon.ico");
    let _ = draw::write_icon(&icon);
    let path = std::env::temp_dir().join(format!("chat-companion-demo{suffix}.png"));
    match canvas.save_png(&path) {
        Ok(()) => println!("Rendered Chat Companion to {}", path.display()),
        Err(error) => println!("Render failed: {error}"),
    }
}

fn bench(args: &[String]) {
    platform::init_text();
    let mut state = AppState::new();
    state.messages.push(Message {
        who: Who::User,
        reasoning: String::new(),
        text: "Can you explain how a borrow works in Rust?".to_string(),
        stop: None,
    });
    state.messages.push(Message {
        who: Who::Bot,
        reasoning: "The user asks what a borrow is. Explain ownership without copying.".to_string(),
        text: "A borrow lets you use a value without taking ownership.".to_string(),
        stop: None,
    });
    let cold = args.iter().any(|argument| argument == "--cold");
    let frames = 120u32;
    let mut canvas = Canvas::new(WINDOW_WIDTH as usize, WINDOW_HEIGHT as usize);
    let start = Instant::now();
    for frame in 0..frames {
        state.tick = frame;
        if cold {
            state.avatar_cache = avatar::Cache::default();
            state.reset_chrome();
        }
        ui::render(&mut canvas, &state);
    }
    let elapsed = start.elapsed().as_secs_f64();
    println!(
        "bench: {} frames {:.3}s {:.3} ms/frame ({})",
        frames,
        elapsed,
        elapsed * 1000.0 / frames as f64,
        if cold { "cold, no caches" } else { "cached" }
    );
}

fn run() -> Result<(), String> {
    let mut platform = Platform::new("Chat Companion", WINDOW_WIDTH, WINDOW_HEIGHT)?;
    let mut state = AppState::new();
    let mut dirty = true;
    loop {
        let event = platform.next_event();
        match event {
            Some(Event::Close) | None => {
                platform.shutdown();
                return Ok(());
            }
            Some(Event::Resize(width, height)) => {
                platform
                    .canvas_mut()
                    .resize(width as usize, height as usize);
                dirty = true;
            }
            Some(Event::Tick) => {
                if state.tick() {
                    dirty = true;
                }
            }
            Some(Event::MouseMove(x, y)) => {
                let width = platform.canvas().width as i32;
                let height = platform.canvas().height as i32;
                let hit = ui::hit_test(&state, x, y, width, height);
                if hit != state.hover {
                    state.hover = hit;
                    dirty = true;
                }
            }
            Some(Event::MouseDown(x, y)) => {
                let width = platform.canvas().width as i32;
                let height = platform.canvas().height as i32;
                let hit = ui::hit_test(&state, x, y, width, height);
                if let Some(action) = apply_click(&mut state, hit) {
                    match action {
                        TitleAction::Minimize => platform.minimize(),
                        TitleAction::Maximize => platform.toggle_maximize(),
                        TitleAction::Close => {
                            platform.shutdown();
                            return Ok(());
                        }
                    }
                }
                dirty = true;
            }
            Some(Event::Char(ch)) => {
                if !state.picker_open && printable(ch) {
                    state.input.push(ch);
                    dirty = true;
                }
            }
            Some(Event::Copy) => {
                let text = copy_text(&state);
                if !text.is_empty() {
                    platform.set_clipboard(&text);
                }
            }
            Some(Event::Paste(text)) => {
                if !state.picker_open {
                    let pasted = clean_paste(&text);
                    if !pasted.is_empty() {
                        state.input.push_str(&pasted);
                        dirty = true;
                    }
                }
            }
            Some(Event::Key(key)) => {
                apply_key(&mut state, key);
                dirty = true;
            }
            Some(Event::MouseLeave) => {
                if state.hover != Hit::None {
                    state.hover = Hit::None;
                    dirty = true;
                }
            }
            Some(Event::MouseUp(_, _)) => {}
        }
        if dirty {
            ui::render(platform.canvas_mut(), &state);
            platform.present();
            dirty = false;
        }
    }
}

fn main() {
    let args: Vec<String> = std::env::args().collect();
    if args.iter().any(|argument| argument == "--demo") {
        demo(&args);
        return;
    }
    if args.iter().any(|argument| argument == "--help") {
        println!("Chat Companion - std-only local chat with an emotional avatar");
        println!("--demo            render a sample chat to a PNG and exit");
        println!("--mood=happy      preview an emotion with --demo");
        println!("--picker          preview the model selector with --demo");
        println!("--tools           preview the tools panel with --demo");
        println!(
            "--no-system       preview the system prompt checkbox off, or leave it out with --ask"
        );
        println!("--model LABEL     select a checkpoint label for --ask (e.g. v24/model_best)");
        println!("--ask TEXT        generate one reply from the selected model and exit");
        println!("--bench           time 120 rendered frames (--cold disables caches)");
        println!("--list-models     list checkpoints found in models/runs");
        println!("--install         install the app on Windows");
        println!("--uninstall       remove the Windows install");
        println!("--help            show this text");
        return;
    }
    if args.iter().any(|argument| argument == "--ask") {
        let prompt = args
            .iter()
            .skip_while(|argument| argument.as_str() != "--ask")
            .nth(1)
            .cloned()
            .unwrap_or_default();
        let include_system = !args.iter().any(|argument| argument == "--no-system");
        let wanted = args
            .iter()
            .position(|argument| argument == "--model")
            .and_then(|index| args.get(index + 1));
        let mut state = AppState::new();
        if let Some(label) = wanted {
            if let Some(index) = state
                .models
                .iter()
                .position(|entry| entry.label == *label || entry.path.to_string_lossy() == *label)
            {
                state.choose_model(index);
            } else {
                println!("Unknown model label: {label}");
                return;
            }
        }
        match &state.model {
            Some(model) => {
                let turns = [harness::Turn { text: &prompt }];
                let segments = if include_system {
                    harness::prompt(&prompt)
                } else {
                    harness::chat_segments_with_system(&turns, false)
                };
                let mut generator = model.start_segments(&segments, brain::MAX_TOKENS);
                let reason = loop {
                    let (piece, stopped) = generator.advance(8);
                    print!("{piece}");
                    if let Some(stop) = stopped {
                        break stop;
                    }
                };
                println!();
                println!("{}", reason.label());
            }
            None => println!("{}", brain::fallback()),
        }
        return;
    }
    if args.iter().any(|argument| argument == "--bench") {
        bench(&args);
        return;
    }
    if args.iter().any(|argument| argument == "--list-models") {
        let models = brain::list_models();
        if models.is_empty() {
            println!("No checkpoints found. Set DATASET_RUNS or run from the repository root.");
        }
        for (index, entry) in models.iter().enumerate() {
            println!("{index}: {} -> {}", entry.label, entry.path.display());
        }
        return;
    }
    if args.iter().any(|argument| argument == "--install") {
        match platform::install() {
            Ok(()) => println!("install complete"),
            Err(error) => println!("install failed: {error}"),
        }
        return;
    }
    if args.iter().any(|argument| argument == "--uninstall") {
        match platform::uninstall() {
            Ok(()) => println!("uninstall complete"),
            Err(error) => println!("uninstall failed: {error}"),
        }
        return;
    }
    if let Err(error) = run() {
        println!("Chat Companion could not start: {error}");
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn tools_click_toggles_and_escape_closes_the_panel() {
        let mut state = AppState::new();
        assert_eq!(apply_click(&mut state, Hit::Tools), None);
        assert!(state.tools_open);
        apply_key(&mut state, Key::Escape);
        assert!(!state.tools_open);
        apply_click(&mut state, Hit::Tools);
        assert!(state.tools_open);
        apply_click(&mut state, Hit::Transcript);
        assert!(!state.tools_open);
    }

    #[test]
    fn system_click_toggles_the_system_prompt() {
        let mut state = AppState::new();
        assert!(state.system_prompt);
        assert_eq!(apply_click(&mut state, Hit::System), None);
        assert!(!state.system_prompt);
        apply_click(&mut state, Hit::System);
        assert!(state.system_prompt);
    }

    #[test]
    fn enter_sends_and_backspace_edits_the_input() {
        let mut state = AppState::new();
        for ch in "hello".chars() {
            state.input.push(ch);
        }
        apply_key(&mut state, Key::Backspace);
        assert_eq!(state.input, "hell");
        apply_key(&mut state, Key::Enter);
        assert!(state.input.is_empty());
        assert_eq!(state.messages.first().unwrap().text, "hell");
    }

    #[test]
    fn picker_toggles_and_selection_loads_a_model() {
        let mut state = AppState::new();
        let (width, height) = (WINDOW_WIDTH as i32, WINDOW_HEIGHT as i32);
        assert_eq!(ui::hit_test(&state, 50, 75, width, height), Hit::Picker);
        assert_eq!(apply_click(&mut state, Hit::Picker), None);
        assert!(state.picker_open);
        if state.models.len() > 1 {
            assert_eq!(apply_click(&mut state, Hit::PickerItem(1)), None);
            assert_eq!(state.model_index, 1);
            assert!(!state.picker_open);
        }
    }

    #[test]
    fn picker_and_scroll_keys_drive_the_state() {
        let mut state = AppState::new();
        state.models = vec![
            brain::ModelEntry {
                label: "v2".to_string(),
                path: "missing-v2.bin".into(),
            },
            brain::ModelEntry {
                label: "v1".to_string(),
                path: "missing-v1.bin".into(),
            },
        ];
        state.model_index = 0;
        state.toggle_picker();
        assert!(state.picker_open);
        apply_key(&mut state, Key::Up);
        assert_eq!(state.picker_scroll, 0);
        apply_key(&mut state, Key::Down);
        apply_key(&mut state, Key::Down);
        assert_eq!(state.picker_scroll, 1);
        apply_key(&mut state, Key::Escape);
        assert!(!state.picker_open);
        state.toggle_picker();
        assert_eq!(state.picker_scroll, state.model_index);
        apply_key(&mut state, Key::Down);
        apply_key(&mut state, Key::Enter);
        assert!(!state.picker_open);
        assert_eq!(state.model_index, 1);
        apply_key(&mut state, Key::Up);
        apply_key(&mut state, Key::Up);
        assert_eq!(state.scroll, 2);
        apply_key(&mut state, Key::Down);
        assert_eq!(state.scroll, 1);
        apply_key(&mut state, Key::Down);
        apply_key(&mut state, Key::Down);
        assert_eq!(state.scroll, 0);
    }

    #[test]
    fn paste_filters_controls_and_copy_prefers_input_then_last_reply() {
        assert_eq!(clean_paste("a\u{3}b\nc\td"), "ab c d");
        let mut state = AppState::new();
        state.model = None;
        state.messages.push(Message {
            who: Who::Bot,
            reasoning: "private thought".to_string(),
            text: "last reply".to_string(),
            stop: None,
        });
        assert_eq!(copy_text(&state), "last reply");
        state.input = "typed".to_string();
        assert_eq!(copy_text(&state), "typed");
    }

    #[test]
    fn clear_empties_the_transcript() {
        let mut state = AppState::new();
        state.input = "hi".to_string();
        apply_key(&mut state, Key::Enter);
        state.clear();
        assert!(state.messages.is_empty());
    }
}
