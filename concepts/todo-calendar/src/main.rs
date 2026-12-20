mod draw;
mod model;
mod platform;
mod ui;

use draw::Canvas;
use platform::{Event, Key, Platform};
use ui::{AddForm, AppState, Hit, View, WINDOW_HEIGHT, WINDOW_WIDTH};

fn apply_click(state: &mut AppState, hit: Hit) {
    match hit {
        Hit::Nav(index) => state.nav = index,
        Hit::Prev => state.shift_month(-1),
        Hit::Next => state.shift_month(1),
        Hit::View(index) => {
            state.view = match index {
                0 => View::Month,
                1 => View::Week,
                _ => View::Day,
            };
        }
        Hit::Search => state.search_active = true,
        Hit::Add => {
            state.add = Some(AddForm {
                title: String::new(),
                time_index: 0,
                priority: model::Priority::Blue,
            });
        }
        Hit::Day(date) => state.select_day(date),
        Hit::Task(index) => state.store.toggle(index),
        Hit::UpcomingMore => {
            if let Some(index) = state
                .store
                .upcoming_query(state.selected, &state.search)
                .into_iter()
                .next()
            {
                let date = state.store.tasks[index].date;
                state.select_day(date);
            }
        }
        Hit::AddSave => state.save_add(),
        Hit::AddCancel => state.add = None,
        Hit::AddTime => {
            if let Some(form) = state.add.as_mut() {
                form.time_index = (form.time_index + 1) % 6;
            }
        }
        Hit::AddPriority(index) => {
            if let Some(form) = state.add.as_mut() {
                form.priority = match index {
                    0 => model::Priority::Blue,
                    1 => model::Priority::Purple,
                    2 => model::Priority::Green,
                    _ => model::Priority::Orange,
                };
            }
        }
        Hit::TitleMin | Hit::TitleMax | Hit::TitleClose | Hit::None => {}
    }
}

fn apply_key(state: &mut AppState, key: Key) {
    if state.add.is_some() {
        match key {
            Key::Enter => state.save_add(),
            Key::Escape => state.add = None,
            Key::Backspace => {
                if let Some(form) = state.add.as_mut() {
                    form.title.pop();
                }
            }
            _ => {}
        }
        return;
    }
    if state.search_active {
        match key {
            Key::Escape | Key::Enter => state.search_active = false,
            Key::Backspace => {
                state.search.pop();
            }
            _ => {}
        }
        return;
    }
    let offset = match key {
        Key::Left => -1,
        Key::Right => 1,
        Key::Up => -7,
        Key::Down => 7,
        Key::Enter => {
            if let Some(index) = state
                .store
                .indices_for(state.selected)
                .into_iter()
                .find(|index| !state.store.tasks[*index].done)
            {
                state.store.toggle(index);
            }
            return;
        }
        _ => return,
    };
    let date = state.selected.add_days(offset);
    state.select_day(date);
}

fn apply_char(state: &mut AppState, ch: char) {
    if ch.is_control() {
        return;
    }
    if let Some(form) = state.add.as_mut() {
        form.title.push(ch);
    } else if state.search_active {
        state.search.push(ch);
    }
}

fn demo(args: &[String]) {
    platform::init_text();
    let mut state = AppState::new();
    let suffix = if args.iter().any(|argument| argument == "--view=week") {
        state.view = View::Week;
        "-week"
    } else if args.iter().any(|argument| argument == "--view=day") {
        state.view = View::Day;
        "-day"
    } else {
        ""
    };
    let mut canvas = Canvas::new(WINDOW_WIDTH as usize, WINDOW_HEIGHT as usize);
    ui::render(&mut canvas, &state);
    let icon = std::env::temp_dir().join("todoflow-icon.ico");
    let _ = draw::write_icon(&icon);
    let path = std::env::temp_dir().join(format!("todo-calendar-demo{suffix}.png"));
    match canvas.save_png(&path) {
        Ok(()) => println!("Rendered TodoFlow dashboard to {}", path.display()),
        Err(error) => println!("Render failed: {error}"),
    }
    state.tick += 1;
}

fn run() -> Result<(), String> {
    let mut platform = Platform::new("TodoFlow - Calendar", WINDOW_WIDTH, WINDOW_HEIGHT)?;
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
                state.tick += 1;
                dirty = true;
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
                match hit {
                    Hit::TitleMin => platform.minimize(),
                    Hit::TitleMax => platform.toggle_maximize(),
                    Hit::TitleClose => {
                        platform.shutdown();
                        return Ok(());
                    }
                    _ => apply_click(&mut state, hit),
                }
                dirty = true;
            }
            Some(Event::Char(ch)) => {
                apply_char(&mut state, ch);
                dirty = true;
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
        println!("TodoFlow calendar dashboard");
        println!("--demo       render the dashboard to a PNG and exit");
        println!("--view=week  render the Week view with --demo");
        println!("--view=day   render the Day view with --demo");
        println!("--install    install the app on Windows");
        println!("--uninstall  remove the Windows install");
        println!("--help       show this text");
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
        println!("TodoFlow could not start: {error}");
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn add_dialog_edits_the_store() {
        let mut state = AppState::new();
        let before = state.store.tasks.len();
        apply_click(&mut state, Hit::Add);
        assert!(state.add.is_some());
        for ch in "Test taskx".chars() {
            apply_char(&mut state, ch);
        }
        apply_key(&mut state, Key::Backspace);
        apply_click(&mut state, Hit::AddPriority(2));
        apply_click(&mut state, Hit::AddSave);
        assert_eq!(state.store.tasks.len(), before + 1);
        let task = state.store.tasks.last().expect("new task");
        assert_eq!(task.title, "Test task");
        assert_eq!(task.priority, model::Priority::Green);
        assert_eq!(task.date, model::TODAY);
        assert!(state.add.is_none());
    }

    #[test]
    fn upcoming_more_jumps_to_the_next_task_date() {
        let mut state = AppState::new();
        let next = state.store.upcoming(model::TODAY)[0];
        let date = state.store.tasks[next].date;
        apply_click(&mut state, Hit::UpcomingMore);
        assert_eq!(state.selected, date);
    }

    #[test]
    fn escape_cancels_dialog_without_editing() {
        let mut state = AppState::new();
        let before = state.store.tasks.len();
        apply_click(&mut state, Hit::Add);
        apply_char(&mut state, 'x');
        apply_key(&mut state, Key::Escape);
        assert!(state.add.is_none());
        assert_eq!(state.store.tasks.len(), before);
    }

    #[test]
    fn control_characters_do_not_edit_text_fields() {
        let mut state = AppState::new();
        apply_click(&mut state, Hit::Add);
        apply_char(&mut state, 'A');
        apply_char(&mut state, '\r');
        apply_char(&mut state, '\u{8}');
        apply_char(&mut state, 'B');
        assert_eq!(state.add.as_ref().expect("dialog").title, "AB");
        apply_key(&mut state, Key::Escape);
        apply_click(&mut state, Hit::Search);
        apply_char(&mut state, 'x');
        apply_char(&mut state, '\t');
        assert_eq!(state.search, "x");
    }

    #[test]
    fn upcoming_more_respects_the_search_filter() {
        let mut state = AppState::new();
        state.search = "Design".to_string();
        apply_click(&mut state, Hit::UpcomingMore);
        assert_eq!(state.selected, model::Date::new(2026, 12, 19));
    }

    #[test]
    fn navigation_toggles_and_search_change_state() {
        let mut state = AppState::new();
        apply_click(&mut state, Hit::Prev);
        assert_eq!(state.month, 11);
        apply_click(&mut state, Hit::Next);
        assert_eq!(state.month, 12);
        apply_click(&mut state, Hit::View(1));
        assert_eq!(state.view, View::Week);
        apply_click(&mut state, Hit::Day(model::Date::new(2026, 12, 20)));
        assert_eq!(state.selected.day, 20);
        apply_key(&mut state, Key::Left);
        assert_eq!(state.selected.day, 19);
        let first = state.store.indices_for(model::Date::new(2026, 12, 19))[0];
        apply_key(&mut state, Key::Enter);
        assert!(state.store.tasks[first].done);
        apply_click(&mut state, Hit::Search);
        apply_char(&mut state, 'z');
        assert_eq!(state.search, "z");
        apply_key(&mut state, Key::Escape);
        assert!(!state.search_active);
    }
}
