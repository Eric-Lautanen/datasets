use crate::draw::{self, with_alpha, Canvas};
use crate::model::{self, Date, Priority, Store, TODAY};

pub const WINDOW_WIDTH: u32 = 1440;
pub const WINDOW_HEIGHT: u32 = 856;
pub const TITLE_H: i32 = 34;

const NAV_ITEMS: [&str; 5] = ["Calendar", "Tasks", "Tags", "Insights", "Settings"];
const VIEW_ITEMS: [&str; 3] = ["Month", "Week", "Day"];
const TIMES: [&str; 6] = [
    "9:00 AM", "11:00 AM", "2:00 PM", "4:00 PM", "6:00 PM", "8:00 PM",
];
const PRIORITIES: [Priority; 4] = [
    Priority::Blue,
    Priority::Purple,
    Priority::Green,
    Priority::Orange,
];
const WEEKDAY_INITIALS: [&str; 7] = ["M", "T", "W", "T", "F", "S", "S"];
const SHORTCUTS: [(&str, &str); 3] = [
    ("Arrows", "Move day"),
    ("Enter", "Toggle task"),
    ("Esc", "Close dialog"),
];

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum View {
    Month,
    Week,
    Day,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Hit {
    Nav(usize),
    Prev,
    Next,
    View(usize),
    Search,
    Add,
    Day(Date),
    Task(usize),
    AddSave,
    AddCancel,
    AddTime,
    AddPriority(usize),
    TitleMin,
    TitleMax,
    TitleClose,
    UpcomingMore,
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
    side: Rect,
    header: Rect,
    cal: Rect,
    right: Rect,
    footer: Rect,
}

fn layout(width: i32, height: i32) -> Layout {
    let outer = 20;
    let footer_h = 58;
    let board_y = TITLE_H + 8;
    let board_h = height - outer * 2 - footer_h - 14;
    let side = Rect {
        x: outer,
        y: board_y,
        w: 208,
        h: board_h,
    };
    let main_x = side.x + side.w + 16;
    let right_w = 372;
    let right = Rect {
        x: width - outer - right_w,
        y: board_y,
        w: right_w,
        h: board_h,
    };
    let main_w = right.x - 16 - main_x;
    let header = Rect {
        x: main_x,
        y: board_y,
        w: main_w,
        h: 72,
    };
    let cal = Rect {
        x: main_x,
        y: board_y + 84,
        w: main_w,
        h: board_h - 84,
    };
    let footer = Rect {
        x: outer,
        y: height - outer - footer_h,
        w: width - outer * 2,
        h: footer_h,
    };
    Layout {
        side,
        header,
        cal,
        right,
        footer,
    }
}

pub struct AddForm {
    pub title: String,
    pub time_index: usize,
    pub priority: Priority,
}

pub struct AppState {
    pub store: Store,
    pub selected: Date,
    pub year: i32,
    pub month: u32,
    pub view: View,
    pub nav: usize,
    pub hover: Hit,
    pub add: Option<AddForm>,
    pub search: String,
    pub search_active: bool,
    pub tick: u32,
}

impl AppState {
    pub fn new() -> Self {
        Self {
            store: Store::seeded(),
            selected: TODAY,
            year: TODAY.year,
            month: TODAY.month,
            view: View::Month,
            nav: 0,
            hover: Hit::None,
            add: None,
            search: String::new(),
            search_active: false,
            tick: 0,
        }
    }

    pub fn shift_month(&mut self, amount: i32) {
        let total = self.year * 12 + self.month as i32 - 1 + amount;
        self.year = total.div_euclid(12);
        self.month = total.rem_euclid(12) as u32 + 1;
    }

    pub fn select_day(&mut self, date: Date) {
        self.selected = date;
        self.year = date.year;
        self.month = date.month;
    }

    pub fn save_add(&mut self) {
        if let Some(form) = self.add.take() {
            let title = form.title.trim();
            if title.is_empty() {
                return;
            }
            self.store
                .add(self.selected, TIMES[form.time_index], title, form.priority);
        }
    }
}

fn surface(canvas: &mut Canvas, rect: Rect, radius: i32, fill: u32) {
    canvas.round_rect(rect.x, rect.y, rect.w, rect.h, radius, draw::BORDER);
    if rect.w > 2 && rect.h > 2 {
        let inner_radius = radius - 1;
        canvas.round_rect(
            rect.x + 1,
            rect.y + 1,
            rect.w - 2,
            rect.h - 2,
            inner_radius.max(0),
            fill,
        );
    }
}

fn panel(canvas: &mut Canvas, rect: Rect, fill: u32) {
    surface(canvas, rect, 16, fill);
    canvas.rect(
        rect.x + 18,
        rect.y + 1,
        rect.w - 36,
        1,
        with_alpha(0xffffff, 14),
    );
}

fn primary_button(canvas: &mut Canvas, rect: Rect, hovered: bool) {
    let fill = if hovered {
        draw::rgba(96, 165, 255, 255)
    } else {
        draw::BLUE
    };
    canvas.round_rect(
        rect.x,
        rect.y + 4,
        rect.w,
        rect.h,
        10,
        draw::rgba(20, 60, 130, 150),
    );
    canvas.round_rect(rect.x, rect.y, rect.w, rect.h, 10, fill);
    canvas.round_rect(
        rect.x + 1,
        rect.y + 1,
        rect.w - 2,
        rect.h / 2,
        9,
        with_alpha(0xffffff, 22),
    );
}

fn centered_text(canvas: &mut Canvas, text: &str, rect: Rect, scale: u32, color: u32, y: i32) {
    let width = Canvas::text_width(text, scale);
    canvas.text(text, rect.x + (rect.w - width) / 2, y, scale, color);
}

fn day_text(day: u32, buffer: &mut [u8; 2]) -> &str {
    if day < 10 {
        buffer[0] = b'0' + day as u8;
        std::str::from_utf8(&buffer[..1]).unwrap_or("?")
    } else {
        buffer[0] = b'0' + (day / 10) as u8;
        buffer[1] = b'0' + (day % 10) as u8;
        std::str::from_utf8(&buffer[..2]).unwrap_or("?")
    }
}

fn chevron_down(canvas: &mut Canvas, x: i32, y: i32, color: u32) {
    canvas.line(x, y, x + 5, y + 5, 2, color);
    canvas.line(x + 5, y + 5, x + 10, y, 2, color);
}

fn chevron(canvas: &mut Canvas, x: i32, y: i32, right: bool, color: u32) {
    if right {
        canvas.line(x, y, x + 6, y + 6, 2, color);
        canvas.line(x + 6, y + 6, x, y + 12, 2, color);
    } else {
        canvas.line(x + 6, y, x, y + 6, 2, color);
        canvas.line(x, y + 6, x + 6, y + 12, 2, color);
    }
}

fn nav_rect(side: Rect, index: usize) -> Rect {
    Rect {
        x: side.x + 12,
        y: side.y + 116 + index as i32 * 46,
        w: side.w - 24,
        h: 40,
    }
}

fn view_rect(header: Rect, index: usize) -> Rect {
    Rect {
        x: header.x + header.w - 480 + index as i32 * 78,
        y: header.y + 18,
        w: 76,
        h: 36,
    }
}

fn search_rect(header: Rect) -> Rect {
    Rect {
        x: header.x + header.w - 222,
        y: header.y + 18,
        w: 44,
        h: 36,
    }
}

fn search_field_rect(header: Rect, active: bool) -> Rect {
    if active {
        Rect {
            x: header.x + header.w - 480,
            y: header.y + 18,
            w: 300,
            h: 36,
        }
    } else {
        search_rect(header)
    }
}

fn add_rect(header: Rect) -> Rect {
    Rect {
        x: header.x + header.w - 154,
        y: header.y + 18,
        w: 142,
        h: 36,
    }
}

fn prev_rect(header: Rect) -> Rect {
    Rect {
        x: header.x + 12,
        y: header.y + 16,
        w: 32,
        h: 40,
    }
}

fn next_rect(header: Rect) -> Rect {
    Rect {
        x: header.x + 52,
        y: header.y + 16,
        w: 32,
        h: 40,
    }
}

fn upcoming_more_rect(right: Rect, divider: i32) -> Rect {
    Rect {
        x: right.x + right.w - 42,
        y: divider,
        w: 36,
        h: 34,
    }
}

fn calendar_cells(cal: Rect, state: &AppState) -> Vec<(Rect, Date)> {
    let rows = model::month_rows(state.year, state.month);
    let first = Date::new(state.year, state.month, 1);
    let offset = first.weekday() as i64;
    let grid_y = cal.y + 48;
    let grid_h = cal.h - 62;
    let row_h = grid_h / rows as i32;
    let grid_x = cal.x + 12;
    let col_w = (cal.w - 24) / 7;
    let mut cells = Vec::with_capacity(rows * 7);
    for row in 0..rows {
        for col in 0..7 {
            let rect = Rect {
                x: grid_x + col * col_w,
                y: grid_y + row as i32 * row_h,
                w: col_w,
                h: row_h,
            };
            cells.push((rect, first.add_days(row as i64 * 7 + col as i64 - offset)));
        }
    }
    cells
}

fn week_cells(cal: Rect, state: &AppState) -> Vec<(Rect, Date)> {
    let start = state.selected.add_days(-(state.selected.weekday() as i64));
    let col_w = (cal.w - 24) / 7;
    (0..7)
        .map(|col| {
            (
                Rect {
                    x: cal.x + 12 + col * col_w,
                    y: cal.y + 8,
                    w: col_w,
                    h: cal.h - 22,
                },
                start.add_days(col as i64),
            )
        })
        .collect()
}

fn day_task_rows(cal: Rect, state: &AppState) -> Vec<(Rect, usize)> {
    let list_x = cal.x + 272;
    let list_w = cal.w - 296;
    state
        .store
        .indices_for(state.selected)
        .into_iter()
        .take(6)
        .enumerate()
        .map(|(slot, index)| {
            (
                Rect {
                    x: list_x,
                    y: cal.y + 66 + slot as i32 * 76,
                    w: list_w,
                    h: 68,
                },
                index,
            )
        })
        .collect()
}

fn task_rows(right: Rect, state: &AppState) -> Vec<(Rect, usize)> {
    let indices = state.store.indices_for_query(state.selected, &state.search);
    indices
        .into_iter()
        .take(4)
        .enumerate()
        .map(|(slot, index)| {
            (
                Rect {
                    x: right.x + 14,
                    y: right.y + 76 + slot as i32 * 66,
                    w: right.w - 28,
                    h: 60,
                },
                index,
            )
        })
        .collect()
}

// Render and hit testing share this offset so the Upcoming rows sit under their heading.
fn divider_y(right: Rect, state: &AppState) -> i32 {
    let count = state
        .store
        .count_for_query(state.selected, &state.search)
        .min(4);
    if count == 0 {
        right.y + 80
    } else {
        right.y + 82 + count as i32 * 66
    }
}

fn upcoming_rows(right: Rect, state: &AppState) -> Vec<(Rect, usize)> {
    let divider = divider_y(right, state);
    state
        .store
        .upcoming_query(state.selected, &state.search)
        .into_iter()
        .enumerate()
        .map(|(slot, index)| {
            (
                Rect {
                    x: right.x + 14,
                    y: divider + 34 + slot as i32 * 52,
                    w: right.w - 28,
                    h: 48,
                },
                index,
            )
        })
        .collect()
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

fn modal_rects(width: i32, height: i32) -> (Rect, Rect, Rect, Rect, Rect, Rect) {
    let panel_w = 452;
    let panel_h = 322;
    let base = Rect {
        x: (width - panel_w) / 2,
        y: (height - panel_h) / 2,
        w: panel_w,
        h: panel_h,
    };
    let input = Rect {
        x: base.x + 26,
        y: base.y + 86,
        w: panel_w - 52,
        h: 42,
    };
    let time = Rect {
        x: base.x + 26,
        y: base.y + 156,
        w: 160,
        h: 36,
    };
    let priority = Rect {
        x: base.x + 196,
        y: base.y + 156,
        w: 230,
        h: 36,
    };
    let save = Rect {
        x: base.x + 236,
        y: base.y + 256,
        w: 116,
        h: 42,
    };
    let cancel = Rect {
        x: base.x + 100,
        y: base.y + 256,
        w: 116,
        h: 42,
    };
    (base, input, time, priority, save, cancel)
}

pub fn hit_test(state: &AppState, x: i32, y: i32, width: i32, height: i32) -> Hit {
    if state.add.is_some() {
        let (_, _, time, priority, save, cancel) = modal_rects(width, height);
        if save.contains(x, y) {
            return Hit::AddSave;
        }
        if cancel.contains(x, y) {
            return Hit::AddCancel;
        }
        if time.contains(x, y) {
            return Hit::AddTime;
        }
        if priority.contains(x, y) {
            let slot = (x - priority.x) / 56;
            if (0..4).contains(&slot) {
                return Hit::AddPriority(slot as usize);
            }
        }
        return Hit::None;
    }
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
    for index in 0..NAV_ITEMS.len() {
        if nav_rect(l.side, index).contains(x, y) {
            return Hit::Nav(index);
        }
    }
    if prev_rect(l.header).contains(x, y) {
        return Hit::Prev;
    }
    if next_rect(l.header).contains(x, y) {
        return Hit::Next;
    }
    if search_field_rect(l.header, state.search_active).contains(x, y) {
        return Hit::Search;
    }
    if !state.search_active {
        for index in 0..VIEW_ITEMS.len() {
            if view_rect(l.header, index).contains(x, y) {
                return Hit::View(index);
            }
        }
    }
    if add_rect(l.header).contains(x, y) {
        return Hit::Add;
    }
    let day_cells = match state.view {
        View::Month => calendar_cells(l.cal, state),
        View::Week => week_cells(l.cal, state),
        View::Day => Vec::new(),
    };
    for (rect, date) in day_cells {
        if rect.contains(x, y) {
            return Hit::Day(date);
        }
    }
    if state.view == View::Day {
        for (rect, index) in day_task_rows(l.cal, state) {
            if rect.contains(x, y) {
                return Hit::Task(index);
            }
        }
    }
    for (rect, index) in task_rows(l.right, state) {
        if rect.contains(x, y) {
            return Hit::Task(index);
        }
    }
    let divider = divider_y(l.right, state);
    if upcoming_more_rect(l.right, divider).contains(x, y) {
        return Hit::UpcomingMore;
    }
    for (rect, index) in upcoming_rows(l.right, state) {
        if rect.contains(x, y) {
            return Hit::Task(index);
        }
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

fn draw_title(canvas: &mut Canvas, state: &AppState, width: i32) {
    canvas.rect(0, 0, width, TITLE_H, draw::rgba(4, 9, 18, 255));
    canvas.rect(0, TITLE_H - 1, width, 1, draw::rgba(28, 54, 84, 255));
    let mark = Rect {
        x: 10,
        y: 6,
        w: 22,
        h: 22,
    };
    canvas.round_rect(mark.x, mark.y, mark.w, mark.h, 6, draw::BLUE);
    canvas.line(
        mark.x + 5,
        mark.y + 12,
        mark.x + 9,
        mark.y + 16,
        2,
        draw::TEXT,
    );
    canvas.line(
        mark.x + 9,
        mark.y + 16,
        mark.x + 17,
        mark.y + 6,
        2,
        draw::TEXT,
    );
    canvas.text("TodoFlow", 44, 7, 2, draw::TEXT);
    canvas.text(
        "Calendar",
        44 + Canvas::text_width("TodoFlow", 2) + 14,
        11,
        1,
        draw::MUTED,
    );

    let (minimize, maximize, close) = title_buttons(width);
    for (rect, hit) in [
        (minimize, Hit::TitleMin),
        (maximize, Hit::TitleMax),
        (close, Hit::TitleClose),
    ] {
        let hovered = state.hover == hit;
        let close_hover = hovered && hit == Hit::TitleClose;
        if hovered {
            let fill = if close_hover {
                draw::rgba(224, 64, 82, 255)
            } else {
                draw::rgba(74, 141, 255, 45)
            };
            canvas.rect(rect.x, rect.y, rect.w, rect.h, fill);
        }
        let ink = if close_hover {
            draw::TEXT
        } else if hovered {
            draw::CYAN
        } else {
            draw::MUTED
        };
        match hit {
            Hit::TitleMin => {
                canvas.rect(rect.x + 16, rect.y + 16, 12, 2, ink);
            }
            Hit::TitleMax => {
                let x = rect.x + 17;
                let y = rect.y + 12;
                canvas.rect(x, y, 10, 2, ink);
                canvas.rect(x, y + 10, 10, 2, ink);
                canvas.rect(x, y, 2, 12, ink);
                canvas.rect(x + 8, y, 2, 12, ink);
            }
            _ => {
                canvas.line(rect.x + 17, rect.y + 12, rect.x + 27, rect.y + 22, 2, ink);
                canvas.line(rect.x + 27, rect.y + 12, rect.x + 17, rect.y + 22, 2, ink);
            }
        }
    }
}

fn draw_nav_icon(canvas: &mut Canvas, index: usize, x: i32, y: i32, color: u32) {
    match index {
        0 => {
            canvas.round_rect(x, y + 1, 14, 12, 3, color);
            canvas.rect(x + 1, y + 5, 12, 1, draw::PANEL);
            canvas.rect(x + 6, y + 6, 2, 6, draw::PANEL);
        }
        1 => {
            canvas.round_rect(x, y, 14, 14, 3, color);
            canvas.line(x + 3, y + 7, x + 6, y + 10, 2, draw::PANEL);
            canvas.line(x + 6, y + 10, x + 12, y + 3, 2, draw::PANEL);
        }
        2 => {
            canvas.line(x + 10, y + 1, x + 1, y + 8, 2, color);
            canvas.line(x + 1, y + 8, x + 11, y + 14, 2, color);
            canvas.ellipse(x + 11, y + 1, 2, 2, color);
        }
        3 => {
            canvas.round_rect(x + 1, y + 8, 3, 6, 1, color);
            canvas.round_rect(x + 6, y + 4, 3, 10, 1, color);
            canvas.round_rect(x + 11, y, 3, 14, 1, color);
        }
        _ => {
            canvas.ring(x + 7, y + 7, 7, 7, 2, color);
            canvas.ellipse(x + 7, y + 7, 2, 2, color);
            canvas.rect(x + 6, y, 2, 3, color);
        }
    }
}

fn draw_sidebar(canvas: &mut Canvas, state: &AppState, l: &Layout) {
    panel(canvas, l.side, draw::PANEL);
    let logo = Rect {
        x: l.side.x + 16,
        y: l.side.y + 16,
        w: 44,
        h: 44,
    };
    canvas.round_rect(
        logo.x,
        logo.y + 2,
        logo.w,
        logo.h,
        12,
        with_alpha(draw::BLUE, 90),
    );
    canvas.round_rect(logo.x, logo.y, logo.w, logo.h, 12, draw::BLUE);
    canvas.round_rect(
        logo.x + 1,
        logo.y + 1,
        logo.w - 2,
        logo.h / 2,
        11,
        with_alpha(0xffffff, 22),
    );
    canvas.line(
        logo.x + 11,
        logo.y + 23,
        logo.x + 19,
        logo.y + 31,
        4,
        draw::TEXT,
    );
    canvas.line(
        logo.x + 19,
        logo.y + 31,
        logo.x + 33,
        logo.y + 14,
        4,
        draw::TEXT,
    );
    canvas.text("TodoFlow", l.side.x + 72, l.side.y + 20, 2, draw::TEXT);
    canvas.text("Calendar", l.side.x + 72, l.side.y + 42, 1, draw::MUTED);
    canvas.text(
        "WORKSPACE",
        l.side.x + 20,
        l.side.y + 92,
        1,
        with_alpha(draw::MUTED, 190),
    );

    for (index, label) in NAV_ITEMS.iter().enumerate() {
        let rect = nav_rect(l.side, index);
        let active = state.nav == index;
        let hovered = state.hover == Hit::Nav(index);
        if active || hovered {
            let fill = if active {
                with_alpha(draw::BLUE, 66)
            } else {
                with_alpha(draw::BLUE, 28)
            };
            canvas.round_rect(rect.x, rect.y, rect.w, rect.h, 10, fill);
        }
        if active {
            canvas.round_rect(rect.x, rect.y + 8, 3, rect.h - 16, 2, draw::CYAN);
        }
        let icon_color = if active {
            draw::CYAN
        } else if hovered {
            draw::TEXT
        } else {
            draw::MUTED
        };
        draw_nav_icon(canvas, index, rect.x + 16, rect.y + 13, icon_color);
        let label_color = if active || hovered {
            draw::TEXT
        } else {
            draw::MUTED
        };
        canvas.text(label, rect.x + 44, rect.y + 10, 2, label_color);
    }

    let sync = Rect {
        x: l.side.x + 12,
        y: l.side.y + l.side.h - 112,
        w: l.side.w - 24,
        h: 56,
    };
    surface(canvas, sync, 12, draw::PANEL_ALT);
    let pulse = if state.tick % 40 < 20 { 3 } else { 4 };
    canvas.ellipse(
        sync.x + 18,
        sync.y + 20,
        pulse + 4,
        pulse + 4,
        draw::rgba(47, 208, 123, 45),
    );
    canvas.ellipse(
        sync.x + 18,
        sync.y + 20,
        pulse,
        pulse,
        draw::rgba(47, 208, 123, 230),
    );
    canvas.text("Sync Ready", sync.x + 34, sync.y + 10, 2, draw::TEXT);
    canvas.text(
        "Last synced: 18:42",
        sync.x + 16,
        sync.y + 35,
        1,
        draw::MUTED,
    );
    canvas.text(
        "Built with Rust",
        l.side.x + 18,
        l.side.y + l.side.h - 30,
        1,
        with_alpha(draw::MUTED, 190),
    );
}

fn draw_header(canvas: &mut Canvas, state: &AppState, l: &Layout) {
    panel(canvas, l.header, draw::PANEL);

    for (rect, hit, right) in [
        (prev_rect(l.header), Hit::Prev, false),
        (next_rect(l.header), Hit::Next, true),
    ] {
        let hovered = state.hover == hit;
        if hovered {
            canvas.round_rect(rect.x, rect.y + 2, rect.w, rect.h - 4, 9, draw::PANEL_ALT);
        }
        let color = if hovered { draw::CYAN } else { draw::MUTED };
        if right {
            chevron(canvas, rect.x + 11, l.header.y + 28, true, color);
        } else {
            chevron(canvas, rect.x + 13, l.header.y + 28, false, color);
        }
    }

    let title = format!("{} {}", model::month_name(state.month), state.year);
    let title_x = l.header.x + 96;
    canvas.text(&title, title_x, l.header.y + 21, 2, draw::TEXT);
    chevron_down(
        canvas,
        title_x + Canvas::text_width(&title, 2) + 14,
        l.header.y + 27,
        draw::MUTED,
    );

    if !state.search_active {
        let first = view_rect(l.header, 0);
        let last = view_rect(l.header, 2);
        let track = Rect {
            x: first.x - 4,
            y: first.y - 4,
            w: last.x + last.w + 4 - (first.x - 4),
            h: 44,
        };
        surface(canvas, track, 12, draw::PANEL_ALT);
        for (index, label) in VIEW_ITEMS.iter().enumerate() {
            let rect = view_rect(l.header, index);
            let active = match state.view {
                View::Month => index == 0,
                View::Week => index == 1,
                View::Day => index == 2,
            };
            if active {
                canvas.round_rect(rect.x, rect.y + 1, rect.w, rect.h, 9, draw::BLUE);
                canvas.rect(
                    rect.x + 10,
                    rect.y + 1,
                    rect.w - 20,
                    1,
                    with_alpha(0xffffff, 55),
                );
            } else if state.hover == Hit::View(index) {
                canvas.round_rect(rect.x, rect.y, rect.w, rect.h, 9, with_alpha(0xffffff, 14));
            }
            centered_text(
                canvas,
                label,
                rect,
                2,
                if active { draw::TEXT } else { draw::MUTED },
                rect.y + 8,
            );
        }
    }

    let search = search_field_rect(l.header, state.search_active);
    if state.search_active {
        canvas.round_rect(search.x, search.y, search.w, search.h, 10, draw::CYAN);
        canvas.round_rect(
            search.x + 1,
            search.y + 1,
            search.w - 2,
            search.h - 2,
            9,
            draw::PANEL_ALT,
        );
    } else if state.hover == Hit::Search {
        canvas.round_rect(search.x, search.y, search.w, search.h, 10, draw::PANEL_ALT);
    }
    let icon_color = if state.search_active || state.hover == Hit::Search {
        draw::CYAN
    } else {
        draw::MUTED
    };
    let icon_x = if state.search_active {
        search.x + 18
    } else {
        search.x + 14
    };
    canvas.ring(icon_x, search.y + 15, 6, 6, 2, icon_color);
    canvas.line(
        icon_x + 5,
        search.y + 19,
        icon_x + 11,
        search.y + 25,
        2,
        icon_color,
    );
    if state.search_active {
        let blink = state.tick % 28 < 14;
        if state.search.is_empty() && !blink {
            canvas.text("Search tasks", search.x + 36, search.y + 12, 1, draw::MUTED);
        } else {
            let mut text = state.search.clone();
            if blink {
                text.push('|');
            }
            canvas.fit_text_end(
                &text,
                search.x + 36,
                search.y + 12,
                search.w - 48,
                1,
                draw::CYAN,
            );
        }
    }

    let add = add_rect(l.header);
    primary_button(canvas, add, state.hover == Hit::Add);
    canvas.line(
        add.x + 18,
        add.y + 11,
        add.x + 18,
        add.y + 25,
        2,
        draw::TEXT,
    );
    canvas.line(
        add.x + 11,
        add.y + 18,
        add.x + 25,
        add.y + 18,
        2,
        draw::TEXT,
    );
    canvas.text("Add Task", add.x + 38, add.y + 9, 2, draw::TEXT);
}

fn draw_month(canvas: &mut Canvas, state: &AppState, l: &Layout) {
    panel(canvas, l.cal, draw::PANEL);
    let col_w = (l.cal.w - 24) / 7;
    for col in [0, 6] {
        canvas.round_rect(
            l.cal.x + 12 + col * col_w + 2,
            l.cal.y + 44,
            col_w - 4,
            l.cal.h - 58,
            12,
            draw::rgba(74, 141, 255, 10),
        );
    }
    for col in 0..7 {
        let header = Rect {
            x: l.cal.x + 12 + col * col_w,
            y: l.cal.y + 12,
            w: col_w,
            h: 24,
        };
        centered_text(
            canvas,
            model::weekday_name(col as u32),
            header,
            1,
            if col == 0 || col == 6 {
                with_alpha(draw::CYAN, 170)
            } else {
                draw::MUTED
            },
            l.cal.y + 17,
        );
    }
    canvas.rect(l.cal.x + 12, l.cal.y + 40, l.cal.w - 24, 1, draw::BORDER);

    for (rect, date) in calendar_cells(l.cal, state) {
        let selected = date == state.selected;
        let is_today = date == TODAY;
        let in_month = date.year == state.year && date.month == state.month;
        let hovered = state.hover == Hit::Day(date);
        if hovered && !selected {
            canvas.round_rect(
                rect.x + 5,
                rect.y + 5,
                rect.w - 10,
                rect.h - 10,
                10,
                draw::rgba(74, 141, 255, 24),
            );
        }
        if selected {
            let phase = state.tick % 24;
            let pulse = if phase < 12 { phase } else { 24 - phase };
            let glow = draw::rgba(61, 141, 255, (30 + pulse) as u8);
            canvas.round_rect(rect.x + 4, rect.y + 4, rect.w - 8, rect.h - 8, 12, glow);
            surface(
                canvas,
                Rect {
                    x: rect.x + 7,
                    y: rect.y + 7,
                    w: rect.w - 14,
                    h: rect.h - 14,
                },
                10,
                with_alpha(draw::BLUE, 42),
            );
        }
        canvas.rect(
            rect.x + 10,
            rect.y + rect.h - 1,
            rect.w - 20,
            1,
            with_alpha(draw::BORDER, 150),
        );
        canvas.rect(
            rect.x + rect.w - 1,
            rect.y + 10,
            1,
            rect.h - 20,
            with_alpha(draw::BORDER, 150),
        );

        let number_color = if selected {
            draw::TEXT
        } else if is_today {
            draw::CYAN
        } else if in_month {
            draw::TEXT
        } else {
            with_alpha(draw::MUTED, 120)
        };
        let mut day_buffer = [0u8; 2];
        let day_label = day_text(date.day, &mut day_buffer);
        let number_w = Canvas::text_width(day_label, 2);
        let center_x = rect.x + 14 + number_w / 2;
        let center_y = rect.y + 22;
        if selected {
            canvas.round_rect(rect.x + 8, center_y - 13, number_w + 12, 26, 13, draw::BLUE);
        } else if is_today {
            canvas.ring(center_x, center_y, number_w / 2 + 7, 13, 2, draw::CYAN);
        }
        canvas.text(day_label, rect.x + 14, rect.y + 12, 2, number_color);

        let mut dots = [Priority::Blue; 3];
        let count = state.store.dots_into(date, &mut dots);
        if count > 0 {
            let total_width = count as i32 * 12 - 4;
            let start_x = rect.x + (rect.w - total_width) / 2;
            for (slot, priority) in dots[..count].iter().enumerate() {
                canvas.ellipse(
                    start_x + slot as i32 * 12 + 4,
                    rect.y + rect.h - 20,
                    3,
                    3,
                    if in_month {
                        priority.color()
                    } else {
                        with_alpha(priority.color(), 120)
                    },
                );
            }
        }
    }
}

fn draw_check(canvas: &mut Canvas, x: i32, y: i32, done: bool, color: u32) {
    if done {
        canvas.ellipse(x + 9, y + 9, 9, 9, color);
        canvas.line(x + 5, y + 9, x + 8, y + 12, 2, draw::PANEL);
        canvas.line(x + 8, y + 12, x + 13, y + 5, 2, draw::PANEL);
    } else {
        canvas.ring(x + 9, y + 9, 8, 8, 2, color);
    }
}

fn draw_adaptive_title(
    canvas: &mut Canvas,
    text: &str,
    x: i32,
    y: i32,
    max_width: i32,
    color: u32,
) -> i32 {
    let scale = if Canvas::text_width(text, 2) <= max_width {
        2
    } else {
        1
    };
    canvas.fit_text(text, x, y, max_width, scale, color)
}

fn draw_task_row(canvas: &mut Canvas, rect: Rect, index: usize, state: &AppState, compact: bool) {
    let task = &state.store.tasks[index];
    let color = task.priority.color();
    let hovered = state.hover == Hit::Task(index);
    if hovered {
        surface(canvas, rect, 10, draw::PANEL_ALT);
    }
    let bar_h = rect.h - 28;
    canvas.round_rect(
        rect.x + 3,
        rect.y + (rect.h - bar_h) / 2,
        3,
        bar_h,
        2,
        color,
    );
    let center_y = rect.y + rect.h / 2;
    let check_color = if task.done {
        draw::MUTED
    } else if compact {
        if hovered {
            color
        } else {
            draw::MUTED
        }
    } else {
        color
    };
    draw_check(canvas, rect.x + 18, center_y - 9, task.done, check_color);
    let text_color = if task.done { draw::MUTED } else { draw::TEXT };
    let max_width = rect.w - 46 - 92;
    let title_x = rect.x + 46;
    let title_y = if compact {
        center_y - 10
    } else {
        center_y - 17
    };
    let title_width =
        draw_adaptive_title(canvas, &task.title, title_x, title_y, max_width, text_color);
    if task.done {
        canvas.rect(
            title_x,
            center_y - if compact { 2 } else { 9 },
            title_width,
            1,
            draw::MUTED,
        );
    }
    if compact {
        let label = task.date.short_label();
        let label_w = Canvas::text_width(&label, 1);
        canvas.text(
            &label,
            rect.x + rect.w - 14 - label_w,
            center_y - 5,
            1,
            draw::MUTED,
        );
    } else {
        let subtitle = format!("{} \u{2022} {} priority", task.tag, task.priority.label());
        canvas.text(&subtitle, title_x, center_y + 5, 1, draw::MUTED);
        let time_w = Canvas::text_width(task.time, 1);
        canvas.text(
            task.time,
            rect.x + rect.w - 14 - time_w,
            center_y - 5,
            1,
            draw::MUTED,
        );
    }
}

fn draw_week(canvas: &mut Canvas, state: &AppState, l: &Layout) {
    panel(canvas, l.cal, draw::PANEL);
    for (col, (rect, date)) in week_cells(l.cal, state).iter().enumerate() {
        let selected = date == &state.selected;
        let is_today = *date == TODAY;
        let hovered = state.hover == Hit::Day(*date);
        let header = Rect {
            x: rect.x + 6,
            y: rect.y + 4,
            w: rect.w - 12,
            h: 34,
        };
        if selected {
            canvas.round_rect(header.x, header.y, header.w, header.h, 9, draw::BLUE);
        } else if hovered {
            canvas.round_rect(header.x, header.y, header.w, header.h, 9, draw::PANEL_ALT);
        }
        centered_text(
            canvas,
            model::weekday_name(col as u32),
            header,
            1,
            if selected {
                with_alpha(draw::TEXT, 210)
            } else if col == 0 || col == 6 {
                with_alpha(draw::CYAN, 170)
            } else {
                draw::MUTED
            },
            header.y + 4,
        );
        let mut day_buffer = [0u8; 2];
        let day_label = day_text(date.day, &mut day_buffer);
        centered_text(
            canvas,
            day_label,
            header,
            2,
            if selected {
                draw::TEXT
            } else if is_today {
                draw::CYAN
            } else {
                draw::TEXT
            },
            header.y + 13,
        );
        let body = Rect {
            x: rect.x + 6,
            y: rect.y + 44,
            w: rect.w - 12,
            h: rect.h - 50,
        };
        surface(canvas, body, 10, draw::PANEL_ALT);
        let indices = state.store.indices_for(*date);
        for (slot, index) in indices.iter().take(5).enumerate() {
            let task = &state.store.tasks[*index];
            let y = body.y + 10 + slot as i32 * 30;
            canvas.round_rect(
                body.x + 4,
                y - 3,
                body.w - 8,
                22,
                6,
                with_alpha(draw::PANEL, 150),
            );
            canvas.ellipse(
                body.x + 14,
                y + 5,
                3,
                3,
                if task.done {
                    with_alpha(task.priority.color(), 130)
                } else {
                    task.priority.color()
                },
            );
            canvas.fit_text(
                &task.title,
                body.x + 24,
                y,
                body.w - 34,
                1,
                if task.done { draw::MUTED } else { draw::TEXT },
            );
        }
        if indices.len() > 5 {
            canvas.text(
                &format!("+{} more", indices.len() - 5),
                body.x + 14,
                body.y + 10 + 5 * 30,
                1,
                draw::CYAN,
            );
        }
    }
}

fn draw_day(canvas: &mut Canvas, state: &AppState, l: &Layout) {
    panel(canvas, l.cal, draw::PANEL);
    let date = state.selected;
    let card = Rect {
        x: l.cal.x + 20,
        y: l.cal.y + 24,
        w: 230,
        h: l.cal.h - 48,
    };
    surface(canvas, card, 14, draw::PANEL_ALT);
    let indices = state.store.indices_for(date);
    let done = indices
        .iter()
        .filter(|index| state.store.tasks[**index].done)
        .count();
    let content_h = 188;
    let oy = card.y + ((card.h - content_h) / 2).max(24);
    canvas.round_rect(card.x + 24, oy, 40, 4, 2, draw::BLUE);
    let mut day_buffer = [0u8; 2];
    let day_label = day_text(date.day, &mut day_buffer);
    canvas.text(day_label, card.x + 24, oy + 18, 4, draw::TEXT);
    canvas.text(
        model::weekday_name(date.weekday()),
        card.x + 24,
        oy + 76,
        2,
        draw::CYAN,
    );
    let subtitle = format!("{} {}", model::month_name(date.month), date.year);
    canvas.text(&subtitle, card.x + 24, oy + 104, 1, draw::MUTED);
    canvas.rect(card.x + 24, oy + 126, card.w - 48, 1, draw::BORDER);
    let summary = if indices.is_empty() {
        "No tasks".to_string()
    } else {
        format!("{done} of {} done", indices.len())
    };
    canvas.text(&summary, card.x + 24, oy + 140, 1, draw::MUTED);
    if date == TODAY {
        let pill = Rect {
            x: card.x + 24,
            y: oy + 164,
            w: 62,
            h: 24,
        };
        canvas.round_rect(
            pill.x,
            pill.y,
            pill.w,
            pill.h,
            12,
            with_alpha(draw::BLUE, 60),
        );
        centered_text(canvas, "Today", pill, 1, draw::CYAN, pill.y + 8);
    }

    let list_x = l.cal.x + 272;
    let list_w = l.cal.w - 296;
    canvas.text("Schedule", list_x, l.cal.y + 26, 2, draw::TEXT);
    if !indices.is_empty() {
        let count = format!("{} tasks", indices.len());
        let count_w = Canvas::text_width(&count, 1);
        canvas.text(
            &count,
            list_x + list_w - count_w,
            l.cal.y + 32,
            1,
            draw::MUTED,
        );
    }
    canvas.rect(list_x, l.cal.y + 54, list_w, 1, draw::BORDER);
    if indices.is_empty() {
        canvas.text("No tasks scheduled", list_x, l.cal.y + 82, 2, draw::MUTED);
        canvas.text(
            "Use Add Task to plan this day",
            list_x,
            l.cal.y + 112,
            1,
            with_alpha(draw::MUTED, 170),
        );
    }
    for (rect, index) in day_task_rows(l.cal, state) {
        draw_task_row(canvas, rect, index, state, false);
    }
}

fn draw_right(canvas: &mut Canvas, state: &AppState, l: &Layout) {
    panel(canvas, l.right, draw::PANEL);
    let heading = if state.selected == TODAY {
        "Today"
    } else {
        model::weekday_name(state.selected.weekday())
    };
    canvas.text(heading, l.right.x + 18, l.right.y + 16, 2, draw::TEXT);
    let badge = format!(
        "{} {}",
        model::short_month(state.selected.month),
        state.selected.day
    );
    let badge_w = Canvas::text_width(&badge, 1) + 22;
    let badge_rect = Rect {
        x: l.right.x + l.right.w - 18 - badge_w,
        y: l.right.y + 13,
        w: badge_w,
        h: 26,
    };
    canvas.round_rect(
        badge_rect.x,
        badge_rect.y,
        badge_rect.w,
        badge_rect.h,
        13,
        with_alpha(draw::BLUE, 55),
    );
    centered_text(canvas, &badge, badge_rect, 1, draw::CYAN, badge_rect.y + 9);
    canvas.rect(
        l.right.x + 18,
        l.right.y + 54,
        l.right.w - 36,
        1,
        draw::BORDER,
    );

    let rows = task_rows(l.right, state);
    if rows.is_empty() {
        canvas.text(
            "No tasks scheduled",
            l.right.x + 18,
            l.right.y + 70,
            1,
            draw::MUTED,
        );
    }
    for (rect, index) in rows {
        draw_task_row(canvas, rect, index, state, false);
    }
    let divider = divider_y(l.right, state);
    canvas.rect(l.right.x + 18, divider, l.right.w - 36, 1, draw::BORDER);
    canvas.text("Upcoming", l.right.x + 18, divider + 8, 2, draw::TEXT);
    let more = upcoming_more_rect(l.right, divider);
    if state.hover == Hit::UpcomingMore {
        canvas.round_rect(
            more.x + 2,
            more.y + 3,
            more.w - 4,
            more.h - 6,
            9,
            draw::PANEL_ALT,
        );
    }
    chevron(
        canvas,
        l.right.x + l.right.w - 32,
        divider + 14,
        true,
        if state.hover == Hit::UpcomingMore {
            draw::CYAN
        } else {
            draw::MUTED
        },
    );

    for (rect, index) in upcoming_rows(l.right, state) {
        draw_task_row(canvas, rect, index, state, true);
    }

    let week_start = state.selected.add_days(-(state.selected.weekday() as i64));
    let mut total = 0usize;
    let mut done = 0usize;
    let mut daily = [(0usize, 0usize); 7];
    for (slot, day) in daily.iter_mut().enumerate() {
        let indices = state.store.indices_for(week_start.add_days(slot as i64));
        *day = (
            indices.len(),
            indices
                .iter()
                .filter(|index| state.store.tasks[**index].done)
                .count(),
        );
        total += day.0;
        done += day.1;
    }
    let card = Rect {
        x: l.right.x + 14,
        y: divider + 146,
        w: l.right.w - 28,
        h: 96,
    };
    surface(canvas, card, 12, draw::PANEL_ALT);
    canvas.text("This week", card.x + 14, card.y + 12, 1, draw::TEXT);
    let summary = format!("{done} of {total} done");
    let summary_w = Canvas::text_width(&summary, 1);
    canvas.text(
        &summary,
        card.x + card.w - summary_w - 14,
        card.y + 12,
        1,
        draw::MUTED,
    );
    for (slot, (count, finished)) in daily.iter().enumerate() {
        let x = card.x + 20 + slot as i32 * 46;
        let bar_height = 34;
        let track = Rect {
            x,
            y: card.y + 34,
            w: 18,
            h: bar_height,
        };
        canvas.round_rect(
            track.x,
            track.y,
            track.w,
            track.h,
            5,
            with_alpha(draw::PANEL, 220),
        );
        if *count > 0 {
            let filled = (bar_height as usize * finished / count).max(4) as i32;
            canvas.round_rect(
                track.x,
                track.y + bar_height - filled,
                track.w,
                filled.min(bar_height),
                5,
                if *finished == *count {
                    draw::CYAN
                } else {
                    draw::BLUE
                },
            );
        }
        centered_text(
            canvas,
            WEEKDAY_INITIALS[slot],
            Rect {
                x: track.x,
                y: card.y + 74,
                w: track.w,
                h: 12,
            },
            1,
            draw::MUTED,
            card.y + 76,
        );
    }
}

fn draw_footer(canvas: &mut Canvas, l: &Layout) {
    panel(canvas, l.footer, draw::PANEL);
    canvas.rect(
        l.footer.x + 18,
        l.footer.y + 18,
        29,
        22,
        draw::rgba(74, 141, 255, 45),
    );
    canvas.text("\"", l.footer.x + 24, l.footer.y + 10, 4, draw::CYAN);
    canvas.text(
        "Small steps. Big progress.",
        l.footer.x + 60,
        l.footer.y + 21,
        2,
        draw::TEXT,
    );
    let mut right = l.footer.x + l.footer.w - 18;
    for (key, label) in SHORTCUTS.iter().rev() {
        let key_w = Canvas::text_width(key, 1);
        let label_w = Canvas::text_width(label, 1);
        let chip_w = 12 + key_w + 8 + label_w + 12;
        let chip = Rect {
            x: right - chip_w,
            y: l.footer.y + (l.footer.h - 26) / 2,
            w: chip_w,
            h: 26,
        };
        surface(canvas, chip, 8, draw::PANEL_ALT);
        canvas.text(key, chip.x + 12, chip.y + 9, 1, draw::CYAN);
        canvas.text(label, chip.x + 12 + key_w + 8, chip.y + 9, 1, draw::MUTED);
        right = chip.x - 8;
    }
}

fn draw_modal(canvas: &mut Canvas, state: &AppState, width: i32, height: i32) {
    canvas.rect(0, 0, width, height, draw::rgba(2, 7, 16, 210));
    let (base, input, time, priority, save, cancel) = modal_rects(width, height);
    canvas.round_rect(
        base.x - 12,
        base.y + 4,
        base.w + 24,
        base.h + 20,
        24,
        draw::rgba(0, 0, 0, 80),
    );
    canvas.round_rect(
        base.x - 5,
        base.y + 2,
        base.w + 10,
        base.h + 10,
        19,
        draw::rgba(0, 0, 0, 110),
    );
    canvas.round_rect(base.x, base.y, base.w, base.h, 16, draw::BORDER);
    canvas.round_rect(
        base.x + 1,
        base.y + 1,
        base.w - 2,
        base.h - 2,
        15,
        draw::PANEL,
    );
    canvas.rect(
        base.x + 26,
        base.y + 1,
        base.w - 52,
        1,
        with_alpha(0xffffff, 18),
    );
    canvas.text("Add Task", base.x + 26, base.y + 20, 3, draw::TEXT);
    let date_label = state.selected.short_label();
    let date_w = Canvas::text_width(&date_label, 1);
    canvas.text(
        &date_label,
        base.x + base.w - 26 - date_w,
        base.y + 38,
        1,
        draw::MUTED,
    );

    canvas.text("Title", base.x + 26, base.y + 66, 1, draw::MUTED);
    canvas.round_rect(
        input.x,
        input.y,
        input.w,
        input.h,
        10,
        with_alpha(draw::BLUE, 170),
    );
    canvas.round_rect(
        input.x + 1,
        input.y + 1,
        input.w - 2,
        input.h - 2,
        9,
        draw::PANEL_ALT,
    );
    let form = state.add.as_ref().expect("modal is open");
    let blink = state.tick % 28 < 14;
    if form.title.is_empty() && !blink {
        canvas.text(
            "Task title",
            input.x + 14,
            input.y + 12,
            2,
            with_alpha(draw::MUTED, 160),
        );
    } else {
        let mut title = String::with_capacity(form.title.len() + 1);
        title.push_str(&form.title);
        if blink {
            title.push('|');
        }
        canvas.fit_text_end(
            &title,
            input.x + 14,
            input.y + 12,
            input.w - 28,
            2,
            draw::TEXT,
        );
    }

    canvas.text("Time", base.x + 26, base.y + 132, 1, draw::MUTED);
    let time_hover = state.hover == Hit::AddTime;
    if time_hover {
        canvas.round_rect(time.x, time.y, time.w, time.h, 9, draw::CYAN);
        canvas.round_rect(
            time.x + 1,
            time.y + 1,
            time.w - 2,
            time.h - 2,
            8,
            draw::PANEL_ALT,
        );
    } else {
        surface(canvas, time, 9, draw::PANEL_ALT);
    }
    canvas.text(
        TIMES[form.time_index],
        time.x + 12,
        time.y + 10,
        2,
        draw::TEXT,
    );
    chevron_down(
        canvas,
        time.x + time.w - 24,
        time.y + 15,
        if time_hover { draw::CYAN } else { draw::MUTED },
    );

    canvas.text("Priority", base.x + 196, base.y + 132, 1, draw::MUTED);
    for (index, item) in PRIORITIES.iter().enumerate() {
        let x = priority.x + index as i32 * 56;
        let swatch = Rect {
            x,
            y: priority.y + 4,
            w: 44,
            h: 28,
        };
        if *item == form.priority {
            canvas.round_rect(
                swatch.x - 2,
                swatch.y - 2,
                swatch.w + 4,
                swatch.h + 4,
                9,
                draw::TEXT,
            );
        }
        canvas.round_rect(swatch.x, swatch.y, swatch.w, swatch.h, 7, item.color());
        if *item == form.priority || state.hover == Hit::AddPriority(index) {
            canvas.round_rect(
                swatch.x + 2,
                swatch.y + 2,
                swatch.w - 4,
                swatch.h - 4,
                5,
                with_alpha(0xffffff, 55),
            );
        }
    }

    primary_button(canvas, save, state.hover == Hit::AddSave);
    centered_text(canvas, "Save", save, 2, draw::TEXT, save.y + 13);

    let cancel_hover = state.hover == Hit::AddCancel;
    if cancel_hover {
        surface(canvas, cancel, 10, with_alpha(draw::BLUE, 40));
    } else {
        surface(canvas, cancel, 10, draw::PANEL_ALT);
    }
    centered_text(
        canvas,
        "Cancel",
        cancel,
        2,
        if cancel_hover {
            draw::TEXT
        } else {
            draw::MUTED
        },
        cancel.y + 13,
    );
}

pub fn render(canvas: &mut Canvas, state: &AppState) {
    let width = canvas.width as i32;
    let height = canvas.height as i32;
    canvas.gradient(0, 0, width, height, draw::BG_TOP, draw::BG_BOTTOM);
    draw_title(canvas, state, width);
    let l = layout(width, height);
    draw_sidebar(canvas, state, &l);
    draw_header(canvas, state, &l);
    match state.view {
        View::Month => draw_month(canvas, state, &l),
        View::Week => draw_week(canvas, state, &l),
        View::Day => draw_day(canvas, state, &l),
    }
    draw_right(canvas, state, &l);
    draw_footer(canvas, &l);
    if state.add.is_some() {
        draw_modal(canvas, state, width, height);
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn state() -> AppState {
        AppState::new()
    }

    #[test]
    fn title_buttons_hit_before_content() {
        let width = WINDOW_WIDTH as i32;
        let height = WINDOW_HEIGHT as i32;
        let (minimize, maximize, close) = title_buttons(width);
        assert_eq!(
            hit_test(&state(), minimize.x + 10, 10, width, height),
            Hit::TitleMin
        );
        assert_eq!(
            hit_test(&state(), maximize.x + 10, 10, width, height),
            Hit::TitleMax
        );
        assert_eq!(
            hit_test(&state(), close.x + 10, 10, width, height),
            Hit::TitleClose
        );
        assert_eq!(hit_test(&state(), 400, 10, width, height), Hit::None);
        assert_eq!(title_hit(width, close.x + 10, 10), Some(Hit::TitleClose));
    }

    #[test]
    fn header_and_sidebar_hits_match_layout() {
        let width = WINDOW_WIDTH as i32;
        let height = WINDOW_HEIGHT as i32;
        let l = layout(width, height);
        let nav = nav_rect(l.side, 1);
        assert_eq!(
            hit_test(&state(), nav.x + 8, nav.y + 8, width, height),
            Hit::Nav(1)
        );
        assert_eq!(
            hit_test(&state(), l.header.x + 20, l.header.y + 30, width, height),
            Hit::Prev
        );
        assert_eq!(
            hit_test(&state(), l.header.x + 60, l.header.y + 30, width, height),
            Hit::Next
        );
        let view = view_rect(l.header, 2);
        assert_eq!(
            hit_test(&state(), view.x + 8, view.y + 8, width, height),
            Hit::View(2)
        );
        let add = add_rect(l.header);
        assert_eq!(
            hit_test(&state(), add.x + 8, add.y + 8, width, height),
            Hit::Add
        );
        let search = search_rect(l.header);
        assert_eq!(
            hit_test(&state(), search.x + 8, search.y + 8, width, height),
            Hit::Search
        );
    }

    #[test]
    fn calendar_and_task_hits_match_layout() {
        let width = WINDOW_WIDTH as i32;
        let height = WINDOW_HEIGHT as i32;
        let mut state = state();
        let l = layout(width, height);
        let cells = calendar_cells(l.cal, &state);
        let (rect, date) = cells
            .iter()
            .find(|(_, date)| *date == TODAY)
            .expect("selected day is in the grid");
        assert_eq!(
            hit_test(&state, rect.x + 4, rect.y + 4, width, height),
            Hit::Day(*date)
        );
        let rows = task_rows(l.right, &state);
        let (rect, index) = rows[0];
        assert_eq!(
            hit_test(&state, rect.x + 4, rect.y + 4, width, height),
            Hit::Task(index)
        );
        state.add = Some(AddForm {
            title: String::new(),
            time_index: 0,
            priority: Priority::Blue,
        });
        let (_, _, _, _, save, cancel) = modal_rects(width, height);
        assert_eq!(
            hit_test(&state, save.x + 4, save.y + 4, width, height),
            Hit::AddSave
        );
        assert_eq!(
            hit_test(&state, cancel.x + 4, cancel.y + 4, width, height),
            Hit::AddCancel
        );
    }

    #[test]
    fn modal_input_click_does_not_save_or_close() {
        let width = WINDOW_WIDTH as i32;
        let height = WINDOW_HEIGHT as i32;
        let mut state = state();
        state.add = Some(AddForm {
            title: "Draft".to_string(),
            time_index: 0,
            priority: Priority::Blue,
        });
        let (base, input, _, _, save, _) = modal_rects(width, height);
        assert_eq!(
            hit_test(&state, input.x + 8, input.y + 8, width, height),
            Hit::None
        );
        assert_eq!(
            hit_test(&state, base.x + 4, base.y + base.h - 4, width, height),
            Hit::None
        );
        assert_eq!(
            hit_test(&state, save.x + 4, save.y + 4, width, height),
            Hit::AddSave
        );
    }

    #[test]
    fn day_view_schedule_rows_are_clickable_tasks() {
        let width = WINDOW_WIDTH as i32;
        let height = WINDOW_HEIGHT as i32;
        let mut state = state();
        let l = layout(width, height);
        state.view = View::Day;
        let indices = state.store.indices_for(state.selected);
        assert!(!indices.is_empty());
        let rect = Rect {
            x: l.cal.x + 272,
            y: l.cal.y + 66,
            w: l.cal.w - 296,
            h: 68,
        };
        assert_eq!(
            hit_test(&state, rect.x + 4, rect.y + 4, width, height),
            Hit::Task(indices[0])
        );
    }

    #[test]
    fn active_search_field_expands_over_the_view_buttons() {
        let width = WINDOW_WIDTH as i32;
        let height = WINDOW_HEIGHT as i32;
        let mut state = state();
        state.search_active = true;
        let l = layout(width, height);
        let view = view_rect(l.header, 0);
        assert_eq!(
            hit_test(&state, view.x + 8, view.y + 8, width, height),
            Hit::Search
        );
        let add = add_rect(l.header);
        assert_eq!(
            hit_test(&state, add.x + 8, add.y + 8, width, height),
            Hit::Add
        );
    }

    #[test]
    fn calendar_cells_stay_inside_the_panel() {
        let state = state();
        let l = layout(WINDOW_WIDTH as i32, WINDOW_HEIGHT as i32);
        let cells = calendar_cells(l.cal, &state);
        assert_eq!(cells.len(), model::month_rows(2026, 12) * 7);
        for (rect, _) in cells {
            assert!(rect.x >= l.cal.x + 12);
            assert!(rect.x + rect.w <= l.cal.x + l.cal.w - 12);
            assert!(rect.y >= l.cal.y + 48);
            assert!(rect.y + rect.h <= l.cal.y + l.cal.h - 14);
        }
    }

    #[test]
    fn shifting_months_crosses_year_boundaries() {
        let mut state = state();
        state.shift_month(1);
        assert_eq!((state.year, state.month), (2027, 1));
        state.shift_month(-2);
        assert_eq!((state.year, state.month), (2026, 11));
    }

    #[test]
    fn an_empty_add_title_is_not_saved() {
        let mut state = state();
        let before = state.store.tasks.len();
        state.add = Some(AddForm {
            title: "   ".to_string(),
            time_index: 0,
            priority: Priority::Blue,
        });
        state.save_add();
        assert_eq!(state.store.tasks.len(), before);
        assert!(state.add.is_none());
    }

    #[test]
    fn week_and_day_views_change_hit_targets() {
        let width = WINDOW_WIDTH as i32;
        let height = WINDOW_HEIGHT as i32;
        let mut state = state();
        let l = layout(width, height);
        state.view = View::Week;
        let cells = week_cells(l.cal, &state);
        assert_eq!(cells.len(), 7);
        let (rect, date) = cells[2];
        assert_eq!(
            hit_test(&state, rect.x + 4, rect.y + 4, width, height),
            Hit::Day(date)
        );
        state.view = View::Day;
        assert_eq!(
            hit_test(&state, rect.x + 4, rect.y + 4, width, height),
            Hit::None
        );
    }

    #[test]
    fn upcoming_chevron_is_hit() {
        let width = WINDOW_WIDTH as i32;
        let height = WINDOW_HEIGHT as i32;
        let state = state();
        let l = layout(width, height);
        let divider = divider_y(l.right, &state);
        assert_eq!(
            hit_test(
                &state,
                l.right.x + l.right.w - 30,
                divider + 10,
                width,
                height
            ),
            Hit::UpcomingMore
        );
    }

    #[test]
    fn render_fills_canvas_without_panicking() {
        let state = state();
        let mut canvas = Canvas::new(WINDOW_WIDTH as usize, WINDOW_HEIGHT as usize);
        render(&mut canvas, &state);
        assert!(canvas.pixels.iter().any(|pixel| *pixel != 0));
        assert_eq!(canvas.width, WINDOW_WIDTH as usize);
    }
}
