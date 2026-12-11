# TodoFlow - neon calendar dashboard

A native GUI built with the Rust standard library only and direct platform calls, reproducing a calendar/task dashboard: sidebar,
month grid, Today and Upcoming panels, add-task dialog and footer quote.
There are no crates. Text, panels, dots and glow are rasterized into one
pixel buffer by `src/draw.rs`; `src/platform.rs` blits that buffer into a
real window through direct platform calls.

## Run

    cargo run --quiet

Non-interactive demo (renders a PNG and exits 0):

    cargo run --quiet -- --demo

The demo writes `todo-calendar-demo.png` into the system temp directory and
prints its path.

## Controls

- Click the chevrons to move between months; click a day to select it.
- Click a task row or its circle to toggle done.
- Click **Add Task** to open the dialog. Type a title, click the time box
  to cycle times, click a priority swatch, then Save or Cancel.
- Click the search icon and type to filter the tasks in the side panels.
- Arrow keys move the selected day by one day or one week. Enter toggles
  the first open task of the selected day. Escape leaves a dialog.

## Layout

`model.rs` owns dates and tasks, `draw.rs` owns the canvas and stroke font,
`ui.rs` owns layout and hit testing, `platform.rs` owns the three native
backends, and `main.rs` owns the event loop and demo path.

## Platforms

- Windows: Win32 window and GDI `StretchDIBits`.
- macOS: AppKit window, NSImageView and a software bitmap representation.
- Linux: X11 window, GC and `XPutImage`.

Windows was run on the operator's machine; the other two targets are
checked with `cargo clippy --target ... -- -D warnings`.
