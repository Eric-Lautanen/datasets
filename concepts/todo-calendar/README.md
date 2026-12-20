# TodoFlow - neon calendar dashboard

A native GUI built with zero crate dependencies: the Rust standard library plus direct platform FFI, reproducing a calendar/task dashboard: custom
title bar, sidebar, month grid, Today and Upcoming panels, add-task dialog and footer quote.
There are no crates. Text, panels, dots, window chrome and glow are rasterized into one
pixel buffer by `src/draw.rs`; `src/platform.rs` blits that buffer into a
real window through direct platform calls. On Windows the text is drawn with
the system Segoe UI face through GDI; the other platforms use the built-in
stroke font. The window opens centered and carries a generated 32-pixel
checkmark icon.

## Run

    cargo run --quiet

Non-interactive demo (renders a PNG and exits 0):

    cargo run --quiet -- --demo

The demo writes `todo-calendar-demo.png` into the system temp directory and
prints its path. It also writes the generated icon there. Add `--view=week`
or `--view=day` to render the Week or Day view instead.

Windows install and uninstall (copies the exe, writes start-menu and desktop
launchers, and registers an Uninstall entry under HKCU):

    cargo run --quiet -- --install
    cargo run --quiet -- --uninstall

The window buttons in the custom title bar minimize, maximize/restore and
close. Drag the empty part of the title bar to move the window.

## Controls

- Click the chevrons to move between months; click a day to select it.
  Month / Week / Day switches the calendar panel; Week shows seven day
  columns, Day shows a large date card with the day's schedule.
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

`cargo test` covers date math and leap years, task filtering and ordering,
title/sidebar/header/calendar/task hit testing, add-dialog state flow, and
PNG/ICO output, so the behavior does not have to be clicked through by hand.

## Platforms

- Windows: Win32 window and GDI `StretchDIBits`.
- macOS: AppKit window, NSImageView and a software bitmap representation.
- Linux: X11 window, GC and `XPutImage`.

Windows was run on the operator's machine; the other two targets are
checked with `cargo clippy --target ... -- -D warnings`.
