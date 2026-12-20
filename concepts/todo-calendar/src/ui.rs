use crate::draw::{self, Canvas};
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
        w: 196,
        h: board_h,
    };
    let main_x = side.x + side.w + 16;
    let right_w = 366;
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

fn panel(canvas: &mut Canvas, rect: Rect, fill: u32) {
    canvas.round_rect(rect.x, rect.y, rect.w, rect.h, 14, draw::BORDER);
    canvas.round_rect(rect.x + 1, rect.y + 1, rect.w - 2, rect.h - 2, 13, fill);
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
        y: side.y + 112 + index as i32 * 46,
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
                    y: cal.y + 48,
                    w: col_w,
                    h: cal.h - 62,
                },
                start.add_days(col as i64),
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
    if (Rect {
        x: l.header.x + 12,
        y: l.header.y + 16,
        w: 32,
        h: 40,
    })
    .contains(x, y)
    {
        return Hit::Prev;
    }
    if (Rect {
        x: l.header.x + 52,
        y: l.header.y + 16,
        w: 32,
        h: 40,
    })
    .contains(x, y)
    {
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
        let list_x = l.cal.x + 272;
        let list_w = l.cal.w - 296;
        for (slot, index) in state
            .store
            .indices_for(state.selected)
            .into_iter()
            .take(6)
            .enumerate()
        {
            let rect = Rect {
                x: list_x,
                y: l.cal.y + 66 + slot as i32 * 76,
                w: list_w,
                h: 68,
            };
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
    if (Rect {
        x: l.right.x + l.right.w - 42,
        y: divider,
        w: 36,
        h: 34,
    })
    .contains(x, y)
    {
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
    canvas.rect(0, 0, width, TITLE_H, draw::rgba(4, 10, 22, 255));
    canvas.rect(0, TITLE_H - 1, width, 1, draw::rgba(28, 54, 87, 255));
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
    canvas.text("TodoFlow - Calendar", 44, 5, 2, draw::TEXT);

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
            draw::rgba(61, 141, 255, 55)
        } else {
            draw::rgba(4, 10, 22, 255)
        };
        canvas.rect(rect.x, rect.y, rect.w, rect.h, base);
        let ink = if close_hover { draw::TEXT } else { draw::MUTED };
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

fn draw_sidebar(canvas: &mut Canvas, state: &AppState, l: &Layout) {
    panel(canvas, l.side, draw::PANEL);
    let logo = Rect {
        x: l.side.x + 16,
        y: l.side.y + 18,
        w: 46,
        h: 46,
    };
    canvas.round_rect(logo.x, logo.y, logo.w, logo.h, 12, draw::BLUE);
    canvas.round_rect(
        logo.x + 3,
        logo.y + 3,
        logo.w - 6,
        logo.h - 6,
        10,
        draw::PANEL,
    );
    canvas.line(
        logo.x + 13,
        logo.y + 24,
        logo.x + 21,
        logo.y + 32,
        4,
        draw::CYAN,
    );
    canvas.line(
        logo.x + 21,
        logo.y + 32,
        logo.x + 35,
        logo.y + 15,
        4,
        draw::CYAN,
    );
    canvas.text("TodoFlow", l.side.x + 16, l.side.y + 76, 2, draw::TEXT);

    for (index, label) in NAV_ITEMS.iter().enumerate() {
        let rect = nav_rect(l.side, index);
        let active = state.nav == index;
        if active || state.hover == Hit::Nav(index) {
            let color = if active {
                draw::rgba(61, 141, 255, 70)
            } else {
                draw::rgba(61, 141, 255, 34)
            };
            canvas.round_rect(rect.x, rect.y, rect.w, rect.h, 9, color);
            canvas.round_rect(rect.x, rect.y + 6, 3, rect.h - 12, 2, draw::CYAN);
        }
        let icon_x = rect.x + 14;
        let icon_y = rect.y + 12;
        let color = if active { draw::CYAN } else { draw::MUTED };
        match index {
            0 => {
                canvas.rect(icon_x, icon_y + 2, 14, 12, color);
                canvas.line(icon_x, icon_y + 6, icon_x + 14, icon_y + 6, 1, draw::PANEL);
            }
            1 => {
                canvas.rect(icon_x, icon_y, 14, 14, color);
                canvas.line(
                    icon_x + 3,
                    icon_y + 7,
                    icon_x + 6,
                    icon_y + 10,
                    2,
                    draw::PANEL,
                );
                canvas.line(
                    icon_x + 6,
                    icon_y + 10,
                    icon_x + 12,
                    icon_y + 3,
                    2,
                    draw::PANEL,
                );
            }
            2 => {
                canvas.line(icon_x + 10, icon_y + 1, icon_x + 1, icon_y + 8, 2, color);
                canvas.line(icon_x + 1, icon_y + 8, icon_x + 11, icon_y + 14, 2, color);
                canvas.ellipse(icon_x + 11, icon_y + 1, 2, 2, color);
            }
            3 => {
                canvas.rect(icon_x + 1, icon_y + 8, 3, 6, color);
                canvas.rect(icon_x + 6, icon_y + 4, 3, 10, color);
                canvas.rect(icon_x + 11, icon_y, 3, 14, color);
            }
            _ => {
                canvas.ellipse(icon_x + 7, icon_y + 7, 7, 7, color);
                canvas.ellipse(icon_x + 7, icon_y + 7, 3, 3, draw::PANEL);
                canvas.rect(icon_x + 6, icon_y, 2, 4, color);
            }
        }
        canvas.text(
            label,
            rect.x + 40,
            rect.y + 7,
            2,
            if active { draw::TEXT } else { draw::MUTED },
        );
    }

    let sync = Rect {
        x: l.side.x + 12,
        y: l.side.y + l.side.h - 116,
        w: l.side.w - 24,
        h: 58,
    };
    canvas.round_rect(sync.x, sync.y, sync.w, sync.h, 9, draw::BORDER);
    canvas.round_rect(
        sync.x + 1,
        sync.y + 1,
        sync.w - 2,
        sync.h - 2,
        8,
        draw::PANEL_ALT,
    );
    let pulse = if state.tick % 40 < 20 { 3 } else { 4 };
    canvas.ellipse(
        sync.x + 16,
        sync.y + 20,
        pulse,
        pulse,
        draw::rgba(47, 208, 123, 220),
    );
    canvas.text("Sync Ready", sync.x + 28, sync.y + 12, 2, draw::TEXT);
    canvas.text(
        "Last synced: 18:42",
        sync.x + 16,
        sync.y + 36,
        1,
        draw::MUTED,
    );
    canvas.text(
        "Built with Rust",
        l.side.x + 16,
        l.side.y + l.side.h - 34,
        1,
        draw::MUTED,
    );
}

fn draw_header(canvas: &mut Canvas, state: &AppState, l: &Layout) {
    panel(canvas, l.header, draw::PANEL);
    let prev = state.hover == Hit::Prev;
    let next = state.hover == Hit::Next;
    chevron(
        canvas,
        l.header.x + 17,
        l.header.y + 28,
        false,
        if prev { draw::CYAN } else { draw::MUTED },
    );
    chevron(
        canvas,
        l.header.x + 57,
        l.header.y + 28,
        true,
        if next { draw::CYAN } else { draw::MUTED },
    );
    let title = format!("{} {}", model::month_name(state.month), state.year);
    let title_x = l.header.x + 90;
    canvas.text(&title, title_x, l.header.y + 21, 2, draw::TEXT);
    chevron_down(
        canvas,
        title_x + Canvas::text_width(&title, 2) + 14,
        l.header.y + 27,
        draw::MUTED,
    );

    for (index, label) in VIEW_ITEMS.iter().enumerate() {
        let rect = view_rect(l.header, index);
        let active = match state.view {
            View::Month => index == 0,
            View::Week => index == 1,
            View::Day => index == 2,
        };
        if active {
            canvas.round_rect(rect.x, rect.y, rect.w, rect.h, 9, draw::BLUE);
        } else if state.hover == Hit::View(index) {
            canvas.round_rect(rect.x, rect.y, rect.w, rect.h, 9, draw::PANEL_ALT);
        }
        centered_text(
            canvas,
            label,
            rect,
            2,
            if active { draw::TEXT } else { draw::MUTED },
            rect.y + 6,
        );
    }

    let search = search_field_rect(l.header, state.search_active);
    if state.search_active {
        canvas.round_rect(search.x, search.y, search.w, search.h, 9, draw::BORDER);
        canvas.round_rect(
            search.x + 1,
            search.y + 1,
            search.w - 2,
            search.h - 2,
            8,
            draw::PANEL_ALT,
        );
    } else if state.hover == Hit::Search {
        canvas.round_rect(search.x, search.y, search.w, search.h, 9, draw::PANEL_ALT);
    }
    let icon_color = if state.search_active {
        draw::CYAN
    } else {
        draw::MUTED
    };
    canvas.ellipse(search.x + 18, search.y + 15, 7, 7, icon_color);
    canvas.line(
        search.x + 23,
        search.y + 20,
        search.x + 30,
        search.y + 27,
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
    let add_color = if state.hover == Hit::Add {
        draw::rgba(82, 159, 255, 255)
    } else {
        draw::BLUE
    };
    canvas.round_rect(
        add.x,
        add.y + 4,
        add.w,
        add.h,
        10,
        draw::rgba(20, 60, 130, 160),
    );
    canvas.round_rect(add.x, add.y, add.w, add.h, 9, add_color);
    canvas.rect(
        add.x + 10,
        add.y + 1,
        add.w - 20,
        1,
        draw::rgba(255, 255, 255, 55),
    );
    canvas.line(
        add.x + 17,
        add.y + 11,
        add.x + 17,
        add.y + 25,
        2,
        draw::TEXT,
    );
    canvas.line(
        add.x + 10,
        add.y + 18,
        add.x + 24,
        add.y + 18,
        2,
        draw::TEXT,
    );
    canvas.text("Add Task", add.x + 34, add.y + 7, 2, draw::TEXT);
}

fn draw_month(canvas: &mut Canvas, state: &AppState, l: &Layout) {
    panel(canvas, l.cal, draw::PANEL);
    let col_w = (l.cal.w - 24) / 7;
    for col in [0, 6] {
        canvas.rect(
            l.cal.x + 12 + col * col_w,
            l.cal.y + 44,
            col_w,
            l.cal.h - 58,
            draw::rgba(61, 141, 255, 12),
        );
    }
    for col in 0..7 {
        centered_text(
            canvas,
            model::weekday_name(col as u32),
            Rect {
                x: l.cal.x + 12 + col * col_w,
                y: l.cal.y + 12,
                w: col_w,
                h: 24,
            },
            1,
            if col == 0 || col == 6 {
                draw::rgba(54, 212, 255, 150)
            } else {
                draw::MUTED
            },
            l.cal.y + 14,
        );
    }
    canvas.rect(l.cal.x + 12, l.cal.y + 40, l.cal.w - 24, 1, draw::BORDER);

    for (rect, date) in calendar_cells(l.cal, state) {
        let selected = date == state.selected;
        let in_month = date.year == state.year && date.month == state.month;
        let hovered = state.hover == Hit::Day(date);
        if selected {
            let phase = state.tick % 24;
            let pulse = if phase < 12 { phase } else { 24 - phase };
            let glow = draw::rgba(61, 141, 255, (38 + pulse) as u8);
            canvas.round_rect(rect.x + 6, rect.y + 6, rect.w - 12, rect.h - 12, 10, glow);
            canvas.round_rect(
                rect.x + 9,
                rect.y + 9,
                rect.w - 18,
                rect.h - 18,
                8,
                draw::BLUE,
            );
        } else if hovered {
            canvas.round_rect(
                rect.x + 8,
                rect.y + 8,
                rect.w - 16,
                rect.h - 16,
                8,
                draw::rgba(61, 141, 255, 28),
            );
        }
        canvas.rect(rect.x, rect.y + rect.h - 1, rect.w, 1, draw::BORDER);
        canvas.rect(rect.x + rect.w - 1, rect.y, 1, rect.h, draw::BORDER);
        let number_color = if selected || in_month {
            draw::TEXT
        } else {
            draw::rgba(112, 135, 165, 120)
        };
        let mut day_buffer = [0u8; 2];
        let day_label = day_text(date.day, &mut day_buffer);
        canvas.text(day_label, rect.x + 14, rect.y + 12, 2, number_color);

        let mut dots = [Priority::Blue; 3];
        let count = state.store.dots_into(date, &mut dots);
        if count > 0 {
            let total_width = count as i32 * 12 - 4;
            let start_x = rect.x + (rect.w - total_width) / 2;
            for (slot, priority) in dots[..count].iter().enumerate() {
                canvas.ellipse(
                    start_x + slot as i32 * 12 + 4,
                    rect.y + rect.h - 22,
                    3,
                    3,
                    priority.color(),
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
    canvas.round_rect(rect.x, rect.y + 10, 3, rect.h - 20, 2, color);
    let check_color = if task.done { draw::MUTED } else { color };
    draw_check(canvas, rect.x + 15, rect.y + 6, task.done, check_color);
    let text_color = if task.done { draw::MUTED } else { draw::TEXT };
    let title_y = rect.y + if compact { 6 } else { 4 };
    let max_width = rect.w - 44 - 92;
    let title_width = draw_adaptive_title(
        canvas,
        &task.title,
        rect.x + 44,
        title_y,
        max_width,
        text_color,
    );
    if task.done {
        canvas.rect(rect.x + 44, title_y + 8, title_width, 1, draw::MUTED);
    }
    if !compact && task.tag == "Project" {
        let subtitle = format!("{} \u{2022} High Priority", task.tag);
        canvas.text(&subtitle, rect.x + 44, rect.y + 28, 1, draw::MUTED);
    }
    if compact {
        canvas.text(
            &task.date.short_label(),
            rect.x + rect.w - 86,
            rect.y + 8,
            1,
            draw::MUTED,
        );
    } else {
        canvas.text(task.time, rect.x + rect.w - 78, rect.y + 6, 1, draw::MUTED);
    }
}

fn draw_week(canvas: &mut Canvas, state: &AppState, l: &Layout) {
    panel(canvas, l.cal, draw::PANEL);
    for (col, (rect, date)) in week_cells(l.cal, state).iter().enumerate() {
        let selected = date == &state.selected;
        if selected {
            canvas.round_rect(rect.x + 4, l.cal.y + 8, rect.w - 8, 34, 8, draw::BLUE);
        } else if state.hover == Hit::Day(*date) {
            canvas.round_rect(
                rect.x + 4,
                l.cal.y + 8,
                rect.w - 8,
                34,
                8,
                draw::rgba(61, 141, 255, 28),
            );
        }
        centered_text(
            canvas,
            model::weekday_name(col as u32),
            Rect {
                x: rect.x,
                y: l.cal.y + 12,
                w: rect.w,
                h: 24,
            },
            1,
            if selected { draw::TEXT } else { draw::MUTED },
            l.cal.y + 14,
        );
        let mut day_buffer = [0u8; 2];
        let day_label = day_text(date.day, &mut day_buffer);
        canvas.text(
            day_label,
            rect.x + 12,
            rect.y + 8,
            2,
            if selected { draw::TEXT } else { draw::MUTED },
        );
        canvas.round_rect(
            rect.x + 6,
            rect.y + 38,
            rect.w - 12,
            rect.h - 52,
            8,
            draw::PANEL_ALT,
        );
        for (slot, index) in state.store.indices_for(*date).iter().take(5).enumerate() {
            let task = &state.store.tasks[*index];
            let y = rect.y + 50 + slot as i32 * 28;
            canvas.ellipse(rect.x + 18, y + 5, 3, 3, task.priority.color());
            canvas.fit_text(
                &task.title,
                rect.x + 28,
                y,
                rect.w - 40,
                1,
                if task.done { draw::MUTED } else { draw::TEXT },
            );
        }
        canvas.rect(rect.x + rect.w - 1, l.cal.y + 48, 1, rect.h, draw::BORDER);
    }
}

fn draw_day(canvas: &mut Canvas, state: &AppState, l: &Layout) {
    panel(canvas, l.cal, draw::PANEL);
    let date = state.selected;
    canvas.round_rect(
        l.cal.x + 20,
        l.cal.y + 24,
        230,
        l.cal.h - 48,
        12,
        draw::PANEL_ALT,
    );
    canvas.round_rect(l.cal.x + 20, l.cal.y + 24, 230, 6, 3, draw::BLUE);
    let mut day_buffer = [0u8; 2];
    let day_label = day_text(date.day, &mut day_buffer);
    canvas.text(day_label, l.cal.x + 44, l.cal.y + 60, 4, draw::TEXT);
    canvas.text(
        model::weekday_name(date.weekday()),
        l.cal.x + 44,
        l.cal.y + 130,
        2,
        draw::CYAN,
    );
    let subtitle = format!("{} {}", model::month_name(date.month), date.year);
    canvas.text(&subtitle, l.cal.x + 44, l.cal.y + 162, 1, draw::MUTED);

    let list_x = l.cal.x + 272;
    let list_w = l.cal.w - 296;
    canvas.text("Schedule", list_x, l.cal.y + 28, 2, draw::TEXT);
    canvas.rect(list_x, l.cal.y + 54, list_w, 1, draw::BORDER);
    let indices = state.store.indices_for(date);
    if indices.is_empty() {
        canvas.text("No tasks scheduled", list_x, l.cal.y + 72, 2, draw::MUTED);
    }
    for (slot, index) in indices.iter().enumerate().take(6) {
        let rect = Rect {
            x: list_x,
            y: l.cal.y + 66 + slot as i32 * 76,
            w: list_w,
            h: 68,
        };
        draw_task_row(canvas, rect, *index, state, false);
    }
}

fn draw_right(canvas: &mut Canvas, state: &AppState, l: &Layout) {
    panel(canvas, l.right, draw::PANEL);
    let heading = if state.selected == TODAY {
        "Today"
    } else {
        model::weekday_name(state.selected.weekday())
    };
    let title = format!(
        "{heading} \u{2022} {} {}",
        model::short_month(state.selected.month),
        state.selected.day
    );
    canvas.text(&title, l.right.x + 18, l.right.y + 16, 2, draw::TEXT);
    canvas.line(
        l.right.x + 18,
        l.right.y + 54,
        l.right.x + l.right.w - 18,
        l.right.y + 54,
        1,
        draw::BORDER,
    );

    let rows = task_rows(l.right, state);
    if rows.is_empty() {
        canvas.text(
            "No tasks scheduled",
            l.right.x + 18,
            l.right.y + 64,
            1,
            draw::MUTED,
        );
    }
    for (rect, index) in rows {
        draw_task_row(canvas, rect, index, state, false);
    }
    let divider = divider_y(l.right, state);
    canvas.line(
        l.right.x + 18,
        divider,
        l.right.x + l.right.w - 18,
        divider,
        1,
        draw::BORDER,
    );
    canvas.text("Upcoming", l.right.x + 18, divider + 8, 2, draw::TEXT);
    chevron(
        canvas,
        l.right.x + l.right.w - 32,
        divider + 14,
        true,
        draw::MUTED,
    );

    for (rect, index) in upcoming_rows(l.right, state) {
        let task = &state.store.tasks[index];
        canvas.round_rect(
            rect.x,
            rect.y + 10,
            3,
            rect.h - 20,
            2,
            task.priority.color(),
        );
        canvas.ring(rect.x + 22, rect.y + 22, 8, 8, 2, draw::MUTED);
        draw_adaptive_title(
            canvas,
            &task.title,
            rect.x + 42,
            rect.y + 6,
            rect.w - 42 - 90,
            draw::TEXT,
        );
        canvas.text(
            &task.date.short_label(),
            rect.x + rect.w - 84,
            rect.y + 8,
            1,
            draw::MUTED,
        );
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
        h: 92,
    };
    canvas.round_rect(card.x, card.y, card.w, card.h, 10, draw::BORDER);
    canvas.round_rect(
        card.x + 1,
        card.y + 1,
        card.w - 2,
        card.h - 2,
        9,
        draw::PANEL_ALT,
    );
    canvas.text("This week", card.x + 14, card.y + 7, 1, draw::TEXT);
    let summary = format!("{done} of {total} done");
    canvas.text(
        &summary,
        card.x + card.w - Canvas::text_width(&summary, 1) - 14,
        card.y + 10,
        1,
        draw::MUTED,
    );
    for (slot, (count, finished)) in daily.iter().enumerate() {
        let x = card.x + 20 + slot as i32 * 45;
        let bar_height = 34;
        canvas.round_rect(x, card.y + 30, 18, bar_height, 4, draw::BORDER);
        if let Some(filled) = (bar_height as usize)
            .checked_mul(*finished)
            .and_then(|value| value.checked_div(*count))
            .map(|value| value.max(3) as i32)
        {
            canvas.round_rect(
                x,
                card.y + 30 + bar_height - filled,
                18,
                filled,
                4,
                draw::BLUE,
            );
        }
        canvas.text(
            ["M", "T", "W", "T", "F", "S", "S"][slot],
            x + 4,
            card.y + 70,
            1,
            draw::MUTED,
        );
    }
}

fn draw_footer(canvas: &mut Canvas, state: &AppState, l: &Layout) {
    panel(canvas, l.footer, draw::PANEL);
    canvas.text("\"", l.footer.x + 18, l.footer.y + 10, 4, draw::CYAN);
    canvas.text(
        "Small steps. Big progress.",
        l.footer.x + 56,
        l.footer.y + 21,
        2,
        draw::MUTED,
    );
    for index in 0..3 {
        let color = if index == 1 {
            draw::BLUE
        } else {
            draw::rgba(61, 141, 255, 150)
        };
        canvas.round_rect(
            l.footer.x + l.footer.w - 132 + index * 40,
            l.footer.y + 26,
            30,
            5,
            2,
            color,
        );
    }
    let _ = state;
}

fn draw_modal(canvas: &mut Canvas, state: &AppState, width: i32, height: i32) {
    canvas.rect(0, 0, width, height, draw::rgba(2, 8, 18, 190));
    let (base, input, time, priority, save, cancel) = modal_rects(width, height);
    canvas.round_rect(base.x, base.y, base.w, base.h, 16, draw::BLUE);
    canvas.round_rect(
        base.x + 2,
        base.y + 2,
        base.w - 4,
        base.h - 4,
        14,
        draw::PANEL,
    );
    canvas.text("Add Task", base.x + 26, base.y + 22, 3, draw::TEXT);
    canvas.text("Title", base.x + 26, base.y + 66, 1, draw::MUTED);
    canvas.round_rect(input.x, input.y, input.w, input.h, 8, draw::BORDER);
    canvas.round_rect(
        input.x + 1,
        input.y + 1,
        input.w - 2,
        input.h - 2,
        7,
        draw::PANEL_ALT,
    );
    let form = state.add.as_ref().expect("modal is open");
    let blink = state.tick % 28 < 14;
    if form.title.is_empty() && !blink {
        canvas.text(
            "Task title",
            input.x + 12,
            input.y + 12,
            2,
            draw::rgba(112, 135, 165, 150),
        );
    } else {
        let mut title = String::with_capacity(form.title.len() + 1);
        title.push_str(&form.title);
        if blink {
            title.push('|');
        }
        canvas.fit_text_end(
            &title,
            input.x + 12,
            input.y + 12,
            input.w - 24,
            2,
            draw::TEXT,
        );
    }
    canvas.text("Time", time.x, base.y + 132, 1, draw::MUTED);
    canvas.round_rect(time.x, time.y, time.w, time.h, 8, draw::PANEL_ALT);
    canvas.text(
        TIMES[form.time_index],
        time.x + 10,
        time.y + 10,
        2,
        draw::TEXT,
    );
    canvas.text("Priority", priority.x, base.y + 132, 1, draw::MUTED);
    for (index, item) in PRIORITIES.iter().enumerate() {
        let x = priority.x + index as i32 * 56;
        canvas.round_rect(x, priority.y + 4, 44, 28, 7, item.color());
        if *item == form.priority {
            canvas.round_rect(
                x + 3,
                priority.y + 7,
                38,
                22,
                5,
                draw::rgba(255, 255, 255, 70),
            );
        }
    }
    canvas.round_rect(save.x, save.y, save.w, save.h, 9, draw::BLUE);
    centered_text(canvas, "Save", save, 2, draw::TEXT, save.y + 12);
    canvas.round_rect(cancel.x, cancel.y, cancel.w, cancel.h, 9, draw::PANEL_ALT);
    centered_text(canvas, "Cancel", cancel, 2, draw::MUTED, cancel.y + 12);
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
    draw_footer(canvas, state, &l);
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
