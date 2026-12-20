#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Date {
    pub year: i32,
    pub month: u32,
    pub day: u32,
}

impl Date {
    pub const fn new(year: i32, month: u32, day: u32) -> Self {
        Self { year, month, day }
    }

    pub fn serial(self) -> i64 {
        // January and February belong to the previous civil year for this count.
        let y = self.year - if self.month <= 2 { 1 } else { 0 };
        let era = if y >= 0 { y } else { y - 399 } / 400;
        let yoe = y - era * 400;
        let mp = self.month as i32 + if self.month > 2 { -3 } else { 9 };
        let doy = (153 * mp + 2) / 5 + self.day as i32 - 1;
        let doe = yoe * 365 + yoe / 4 - yoe / 100 + doy;
        (era * 146097 + doe - 719468) as i64
    }

    pub fn from_serial(value: i64) -> Self {
        let z = value + 719468;
        let era = if z >= 0 { z } else { z - 146096 } / 146097;
        let doe = z - era * 146097;
        let yoe = (doe - doe / 1460 + doe / 36524 - doe / 146096) / 365;
        let mut year = yoe + era * 400;
        let doy = doe - (365 * yoe + yoe / 4 - yoe / 100);
        let mp = (5 * doy + 2) / 153;
        let day = (doy - (153 * mp + 2) / 5 + 1) as u32;
        let month = (mp + if mp < 10 { 3 } else { -9 }) as u32;
        if month <= 2 {
            year += 1;
        }
        Self {
            year: year as i32,
            month,
            day,
        }
    }

    pub fn add_days(self, amount: i64) -> Self {
        Self::from_serial(self.serial() + amount)
    }

    pub fn weekday(self) -> u32 {
        (self.serial() + 4).rem_euclid(7) as u32
    }

    pub fn short_label(self) -> String {
        format!(
            "{}, {} {}",
            weekday_name(self.weekday()),
            short_month(self.month),
            self.day
        )
    }
}

pub const TODAY: Date = Date::new(2026, 12, 15);

pub fn month_name(month: u32) -> &'static str {
    match month {
        1 => "January",
        2 => "February",
        3 => "March",
        4 => "April",
        5 => "May",
        6 => "June",
        7 => "July",
        8 => "August",
        9 => "September",
        10 => "October",
        11 => "November",
        12 => "December",
        _ => "Unknown",
    }
}

pub fn short_month(month: u32) -> &'static str {
    &month_name(month)[..3]
}

pub fn weekday_name(weekday: u32) -> &'static str {
    match weekday {
        0 => "Sun",
        1 => "Mon",
        2 => "Tue",
        3 => "Wed",
        4 => "Thu",
        5 => "Fri",
        6 => "Sat",
        _ => "???",
    }
}

pub fn days_in_month(year: i32, month: u32) -> u32 {
    match month {
        1 | 3 | 5 | 7 | 8 | 10 | 12 => 31,
        4 | 6 | 9 | 11 => 30,
        2 => {
            let leap = (year % 4 == 0 && year % 100 != 0) || year % 400 == 0;
            if leap {
                29
            } else {
                28
            }
        }
        _ => 30,
    }
}

pub fn month_rows(year: i32, month: u32) -> usize {
    let first = Date::new(year, month, 1);
    (first.weekday() as usize + days_in_month(year, month) as usize).div_ceil(7)
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Priority {
    Blue,
    Purple,
    Green,
    Orange,
}

impl Priority {
    pub fn color(self) -> u32 {
        match self {
            Self::Blue => 0xff3d8dff,
            Self::Purple => 0xffa74dff,
            Self::Green => 0xff2fd07b,
            Self::Orange => 0xffffa321,
        }
    }

    pub fn label(self) -> &'static str {
        match self {
            Self::Blue => "High",
            Self::Purple => "Medium",
            Self::Green => "Low",
            Self::Orange => "Urgent",
        }
    }
}

#[derive(Clone, Debug)]
pub struct Task {
    pub date: Date,
    pub time: &'static str,
    pub title: String,
    pub tag: &'static str,
    pub priority: Priority,
    pub done: bool,
}

impl Task {
    pub fn new(
        date: Date,
        time: &'static str,
        title: &str,
        tag: &'static str,
        priority: Priority,
    ) -> Self {
        Self {
            date,
            time,
            title: title.to_string(),
            tag,
            priority,
            done: false,
        }
    }
}

fn title_matches(title: &str, needle: &str) -> bool {
    if needle.is_empty() {
        return true;
    }
    if needle.is_ascii() && title.is_ascii() {
        title
            .as_bytes()
            .windows(needle.len())
            .any(|window| window.eq_ignore_ascii_case(needle.as_bytes()))
    } else {
        title.to_lowercase().contains(needle)
    }
}

pub struct Store {
    pub tasks: Vec<Task>,
}

impl Store {
    pub fn seeded() -> Self {
        let mut tasks = Vec::new();
        let mut add =
            |day: u32, time: &'static str, title: &str, tag: &'static str, p: Priority| {
                tasks.push(Task::new(Date::new(2026, 12, day), time, title, tag, p));
            };
        add(1, "10:00 AM", "Plan sprint", "Work", Priority::Blue);
        add(4, "9:30 AM", "Design review", "Project", Priority::Green);
        add(4, "3:00 PM", "Ship icons", "Project", Priority::Orange);
        add(6, "7:00 AM", "Morning run", "Personal", Priority::Blue);
        add(6, "8:00 PM", "Read chapter 4", "Personal", Priority::Purple);
        add(8, "9:00 AM", "Standup notes", "Work", Priority::Blue);
        add(11, "1:00 PM", "Client call", "Work", Priority::Green);
        add(
            11,
            "5:00 PM",
            "Refactor parser",
            "Project",
            Priority::Purple,
        );
        add(
            15,
            "9:00 AM",
            "Finish Rust calendar app",
            "Project",
            Priority::Blue,
        );
        add(
            15,
            "11:00 AM",
            "Review design mockups",
            "Project",
            Priority::Purple,
        );
        add(
            15,
            "2:00 PM",
            "Write documentation",
            "Project",
            Priority::Purple,
        );
        add(15, "4:00 PM", "Plan next release", "Work", Priority::Green);
        add(17, "10:00 AM", "Team sync", "Work", Priority::Blue);
        add(18, "11:00 AM", "Deploy v1.2", "Project", Priority::Orange);
        add(19, "2:00 PM", "Design system", "Project", Priority::Purple);
        add(21, "9:00 AM", "Standup", "Work", Priority::Blue);
        add(21, "4:00 PM", "Code review", "Project", Priority::Green);
        add(
            23,
            "10:00 AM",
            "Write release notes",
            "Work",
            Priority::Orange,
        );
        add(23, "2:00 PM", "Update docs", "Project", Priority::Purple);
        add(26, "8:00 AM", "Gym", "Personal", Priority::Green);
        add(29, "1:00 PM", "Plan Q1", "Work", Priority::Blue);
        tasks[9].done = true;
        Self { tasks }
    }

    pub fn indices_for(&self, date: Date) -> Vec<usize> {
        self.tasks
            .iter()
            .enumerate()
            .filter(|(_, task)| task.date == date)
            .map(|(index, _)| index)
            .collect()
    }

    pub fn indices_for_query(&self, date: Date, query: &str) -> Vec<usize> {
        let needle = query.trim().to_lowercase();
        self.tasks
            .iter()
            .enumerate()
            .filter(|(_, task)| task.date == date && title_matches(&task.title, &needle))
            .map(|(index, _)| index)
            .collect()
    }

    pub fn count_for_query(&self, date: Date, query: &str) -> usize {
        let needle = query.trim().to_lowercase();
        self.tasks
            .iter()
            .filter(|task| task.date == date && title_matches(&task.title, &needle))
            .count()
    }

    pub fn dots_into(&self, date: Date, out: &mut [Priority; 3]) -> usize {
        let mut count = 0;
        for task in &self.tasks {
            if count == out.len() {
                break;
            }
            if task.date == date && !task.done {
                out[count] = task.priority;
                count += 1;
            }
        }
        count
    }

    #[cfg(test)]
    pub fn dots_for(&self, date: Date) -> Vec<Priority> {
        let mut dots = [Priority::Blue; 3];
        let count = self.dots_into(date, &mut dots);
        dots[..count].to_vec()
    }

    #[cfg(test)]
    pub fn upcoming(&self, after: Date) -> Vec<usize> {
        self.upcoming_query(after, "")
    }

    pub fn upcoming_query(&self, after: Date, query: &str) -> Vec<usize> {
        let needle = query.trim().to_lowercase();
        let after_serial = after.serial();
        let mut indices: Vec<usize> = self
            .tasks
            .iter()
            .enumerate()
            .filter(|(_, task)| {
                task.date.serial() > after_serial
                    && !task.done
                    && title_matches(&task.title, &needle)
            })
            .map(|(index, _)| index)
            .collect();
        indices.sort_by_key(|index| self.tasks[*index].date.serial());
        indices.truncate(2);
        indices
    }

    pub fn add(&mut self, date: Date, time: &'static str, title: &str, priority: Priority) {
        self.tasks
            .push(Task::new(date, time, title, "Project", priority));
    }

    pub fn toggle(&mut self, index: usize) {
        if let Some(task) = self.tasks.get_mut(index) {
            task.done = !task.done;
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn weekdays_match_the_reference_month() {
        assert_eq!(Date::new(2026, 12, 1).weekday(), 2);
        assert_eq!(TODAY.weekday(), 2);
        assert_eq!(Date::new(2026, 12, 31).weekday(), 4);
    }

    #[test]
    fn serials_round_trip() {
        let date = Date::new(2026, 12, 15);
        assert_eq!(Date::from_serial(date.serial()), date);
        assert_eq!(date.add_days(1), Date::new(2026, 12, 16));
        assert_eq!(date.add_days(-14), Date::new(2026, 12, 1));
    }

    #[test]
    fn month_rows_cover_december() {
        assert_eq!(month_rows(2026, 12), 5);
        assert_eq!(days_in_month(2026, 12), 31);
    }

    #[test]
    fn done_tasks_do_not_make_calendar_dots() {
        let store = Store::seeded();
        assert_eq!(store.dots_for(TODAY).len(), 3);
        assert_eq!(store.indices_for_query(TODAY, "documentation").len(), 1);
    }

    #[test]
    fn leap_years_and_year_rollover_are_correct() {
        assert_eq!(days_in_month(2024, 2), 29);
        assert_eq!(days_in_month(2023, 2), 28);
        assert_eq!(Date::new(2026, 12, 31).add_days(1), Date::new(2027, 1, 1));
        assert_eq!(Date::new(2026, 1, 1).add_days(-1), Date::new(2025, 12, 31));
    }

    #[test]
    fn month_rows_cover_six_week_months() {
        assert_eq!(month_rows(2026, 11), 5);
        assert_eq!(month_rows(2026, 5), 6);
    }

    #[test]
    fn upcoming_query_filters_before_the_limit() {
        let store = Store::seeded();
        let matches = store.upcoming_query(TODAY, "design");
        assert_eq!(matches.len(), 1);
        assert_eq!(store.tasks[matches[0]].title, "Design system");
    }

    #[test]
    fn store_filters_toggles_and_orders_upcoming() {
        let mut store = Store::seeded();
        let green = store
            .tasks
            .iter()
            .position(|task| task.date == TODAY && task.priority == Priority::Green)
            .expect("a green task is seeded on today");
        store.toggle(green);
        assert!(store.tasks[green].done);
        assert!(!store.dots_for(TODAY).contains(&Priority::Green));
        assert!(!store.upcoming(TODAY).contains(&green));
        let before = store.tasks.len();
        store.add(TODAY, "5:00 PM", "Ship tests", Priority::Orange);
        assert_eq!(store.tasks.len(), before + 1);
        let added = store.tasks.len() - 1;
        assert_eq!(store.indices_for_query(TODAY, "SHIP TESTS"), vec![added]);
        let upcoming = store.upcoming(TODAY);
        assert_eq!(upcoming.len(), 2);
        assert!(store.tasks[upcoming[0]].date.serial() <= store.tasks[upcoming[1]].date.serial());
    }
}
