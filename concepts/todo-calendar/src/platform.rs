use crate::draw::Canvas;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Key {
    Left,
    Right,
    Up,
    Down,
    Enter,
    Escape,
    Backspace,
    Other,
}

#[derive(Clone, Debug, PartialEq)]
pub enum Event {
    Close,
    Resize(u32, u32),
    MouseDown(i32, i32),
    MouseUp(i32, i32),
    MouseMove(i32, i32),
    MouseLeave,
    Char(char),
    Key(Key),
    Tick,
}

#[cfg(target_os = "windows")]
mod windows {
    use super::{Canvas, Event, Key};
    use crate::draw::{BG_TOP, TEXT_MEASURE, TEXT_RENDERER};
    use crate::ui::{title_hit, TITLE_H};
    use std::cell::RefCell;
    use std::collections::{HashMap, VecDeque};
    use std::ffi::c_void;
    use std::fs;
    use std::mem;
    use std::path::PathBuf;
    use std::ptr;

    type Handle = *mut c_void;
    type WndProc = unsafe extern "system" fn(Handle, u32, usize, isize) -> isize;

    #[repr(C)]
    struct ClassEx {
        size: u32,
        style: u32,
        proc: Option<WndProc>,
        class_extra: i32,
        window_extra: i32,
        instance: Handle,
        icon: Handle,
        cursor: Handle,
        background: Handle,
        menu_name: *const u16,
        class_name: *const u16,
        small_icon: Handle,
    }

    #[repr(C)]
    struct Message {
        window: Handle,
        message: u32,
        wparam: usize,
        lparam: isize,
        time: u32,
        point_x: i32,
        point_y: i32,
    }

    #[repr(C)]
    struct Point {
        x: i32,
        y: i32,
    }

    #[repr(C)]
    struct Size {
        cx: i32,
        cy: i32,
    }

    struct GdiText {
        dc: Handle,
        fonts: HashMap<usize, (Handle, i32)>,
        dib: Handle,
        old_bitmap: Handle,
        bits: *mut c_void,
        width: usize,
        height: usize,
    }

    impl Drop for GdiText {
        fn drop(&mut self) {
            if self.dc.is_null() {
                return;
            }
            unsafe {
                if !self.dib.is_null() {
                    SelectObject(self.dc, self.old_bitmap);
                    DeleteObject(self.dib);
                }
                for (font, _) in self.fonts.values() {
                    DeleteObject(*font);
                }
                DeleteDC(self.dc);
            }
        }
    }

    #[repr(C)]
    struct TrackMouse {
        size: u32,
        flags: u32,
        window: Handle,
        hover_time: u32,
    }

    #[repr(C)]
    struct BitmapInfo {
        size: u32,
        width: i32,
        height: i32,
        planes: u16,
        bits: u16,
        compression: u32,
        image_size: u32,
        x_pels: i32,
        y_pels: i32,
        colors_used: u32,
        colors_important: u32,
    }

    #[link(name = "user32")]
    unsafe extern "system" {
        fn RegisterClassExW(class: *const ClassEx) -> u16;
        fn CreateWindowExW(
            style_ex: u32,
            class_name: *const u16,
            window_name: *const u16,
            style: u32,
            x: i32,
            y: i32,
            width: i32,
            height: i32,
            parent: Handle,
            menu: Handle,
            instance: Handle,
            param: *mut c_void,
        ) -> Handle;
        fn ShowWindow(window: Handle, command: i32) -> i32;
        fn UpdateWindow(window: Handle) -> i32;
        fn GetMessageW(message: *mut Message, window: Handle, min: u32, max: u32) -> i32;
        fn TranslateMessage(message: *const Message) -> i32;
        fn DispatchMessageW(message: *const Message) -> isize;
        fn DefWindowProcW(window: Handle, message: u32, wparam: usize, lparam: isize) -> isize;
        fn PostQuitMessage(code: i32);
        fn GetModuleHandleW(name: *const u16) -> Handle;
        fn LoadCursorW(instance: Handle, name: usize) -> Handle;
        fn SetWindowLongPtrW(window: Handle, index: i32, value: isize) -> isize;
        fn GetWindowLongPtrW(window: Handle, index: i32) -> isize;
        fn SetTimer(window: Handle, id: usize, interval: u32, proc: Option<WndProc>) -> usize;
        fn KillTimer(window: Handle, id: usize) -> i32;
        fn DestroyWindow(window: Handle) -> i32;
        fn BeginPaint(window: Handle, paint: *mut c_void) -> Handle;
        fn EndPaint(window: Handle, paint: *const c_void) -> i32;
        fn InvalidateRect(window: Handle, rect: *const c_void, erase: i32) -> i32;
        fn ScreenToClient(window: Handle, point: *mut Point) -> i32;
        fn TrackMouseEvent(info: *mut TrackMouse) -> i32;
        fn IsZoomed(window: Handle) -> i32;
        fn GetSystemMetrics(index: i32) -> i32;
        fn LoadImageW(
            instance: Handle,
            name: *const u16,
            kind: u32,
            width: i32,
            height: i32,
            options: u32,
        ) -> Handle;
    }

    #[link(name = "advapi32")]
    unsafe extern "system" {
        fn RegCreateKeyExW(
            root: Handle,
            subkey: *const u16,
            reserved: u32,
            class: *const u16,
            options: u32,
            desired: u32,
            security: *const c_void,
            result: *mut Handle,
            disposition: *mut u32,
        ) -> i32;
        fn RegSetValueExW(
            key: Handle,
            name: *const u16,
            reserved: u32,
            kind: u32,
            data: *const u8,
            size: u32,
        ) -> i32;
        fn RegCloseKey(key: Handle) -> i32;
        fn RegDeleteTreeW(root: Handle, subkey: *const u16) -> i32;
    }

    #[link(name = "dwmapi")]
    unsafe extern "system" {
        fn DwmSetWindowAttribute(
            window: Handle,
            attribute: u32,
            value: *const c_void,
            size: u32,
        ) -> i32;
    }

    #[link(name = "gdi32")]
    unsafe extern "system" {
        fn StretchDIBits(
            dc: Handle,
            x_dest: i32,
            y_dest: i32,
            dest_width: i32,
            dest_height: i32,
            x_src: i32,
            y_src: i32,
            src_width: i32,
            src_height: i32,
            bits: *const c_void,
            info: *const BitmapInfo,
            usage: u32,
            operation: u32,
        ) -> i32;
        fn CreateFontW(
            height: i32,
            width: i32,
            escapement: i32,
            orientation: i32,
            weight: i32,
            italic: u32,
            underline: u32,
            strikeout: u32,
            charset: u32,
            output_precision: u32,
            clip_precision: u32,
            quality: u32,
            pitch_and_family: u32,
            name: *const u16,
        ) -> Handle;
        fn CreateCompatibleDC(dc: Handle) -> Handle;
        fn CreateDIBSection(
            dc: Handle,
            info: *const BitmapInfo,
            usage: u32,
            bits: *mut *mut c_void,
            section: Handle,
            offset: u32,
        ) -> Handle;
        fn SelectObject(dc: Handle, object: Handle) -> Handle;
        fn SetTextColor(dc: Handle, color: u32) -> u32;
        fn SetBkMode(dc: Handle, mode: i32) -> i32;
        fn SetTextAlign(dc: Handle, align: u32) -> u32;
        fn TextOutW(dc: Handle, x: i32, y: i32, text: *const u16, count: i32) -> i32;
        fn GetTextExtentPoint32W(dc: Handle, text: *const u16, count: i32, size: *mut Size) -> i32;
        fn GetTextMetricsW(dc: Handle, metrics: *mut c_void) -> i32;
        fn DeleteObject(object: Handle) -> i32;
        fn DeleteDC(dc: Handle) -> i32;
    }

    const WM_DESTROY: u32 = 2;
    const WM_SIZE: u32 = 5;
    const WM_PAINT: u32 = 15;
    const WM_ERASEBKGND: u32 = 20;
    const WM_KEYDOWN: u32 = 0x100;
    const WM_CHAR: u32 = 0x102;
    const WM_MOUSEMOVE: u32 = 0x200;
    const WM_LBUTTONDOWN: u32 = 0x201;
    const WM_LBUTTONUP: u32 = 0x202;
    const WM_TIMER: u32 = 0x113;
    const WM_NCHITTEST: u32 = 0x84;
    const WM_MOUSELEAVE: u32 = 0x2a3;
    const HTCLIENT: isize = 1;
    const HTCAPTION: isize = 2;
    const TME_LEAVE: u32 = 0x02;
    const LR_LOADFROMFILE: u32 = 0x10;
    const IMAGE_ICON: u32 = 1;
    const HKEY_CURRENT_USER: Handle = 0x8000_0001usize as Handle;
    const KEY_WRITE: u32 = 0x0002_0006;
    const REG_SZ: u32 = 1;
    const FW_NORMAL: i32 = 400;
    const DEFAULT_CHARSET: u32 = 1;
    const OUT_TT_PRECIS: u32 = 4;
    const CLIP_DEFAULT_PRECIS: u32 = 0;
    const ANTIALIASED_QUALITY: u32 = 4;
    const FF_DONTCARE: u32 = 0;
    const TRANSPARENT: i32 = 1;
    const DIB_RGB_COLORS: u32 = 0;
    const SRCCOPY: u32 = 0x00cc_0020;

    struct State {
        events: VecDeque<Event>,
        canvas: Canvas,
        tracking: bool,
    }

    unsafe fn paint(dc: Handle, canvas: &Canvas) {
        unsafe {
            let width = canvas.width as i32;
            let height = canvas.height as i32;
            let info = BitmapInfo {
                size: mem::size_of::<BitmapInfo>() as u32,
                width,
                height: -height,
                planes: 1,
                bits: 32,
                compression: 0,
                image_size: 0,
                x_pels: 0,
                y_pels: 0,
                colors_used: 0,
                colors_important: 0,
            };
            StretchDIBits(
                dc,
                0,
                0,
                width,
                height,
                0,
                0,
                width,
                height,
                canvas.pixels.as_ptr().cast(),
                &info,
                0,
                SRCCOPY,
            );
        }
    }

    unsafe extern "system" fn wndproc(
        window: Handle,
        message: u32,
        wparam: usize,
        lparam: isize,
    ) -> isize {
        unsafe {
            // The window owns the state pointer; WM messages arrive before main can poll.
            let pointer = GetWindowLongPtrW(window, -21) as *mut State;
            if pointer.is_null() {
                return DefWindowProcW(window, message, wparam, lparam);
            }
            let state = &mut *pointer;
            match message {
                WM_DESTROY => {
                    PostQuitMessage(0);
                    0
                }
                WM_ERASEBKGND => 1,
                WM_SIZE => {
                    let width = lparam as u32 & 0xffff;
                    let height = (lparam as u32 >> 16) & 0xffff;
                    state.canvas.resize(width as usize, height as usize);
                    state.events.push_back(Event::Resize(width, height));
                    0
                }
                WM_NCHITTEST => {
                    let mut point = Point {
                        x: (lparam as u32 & 0xffff) as i16 as i32,
                        y: ((lparam as u32 >> 16) & 0xffff) as i16 as i32,
                    };
                    ScreenToClient(window, &mut point);
                    if point.y >= 0
                        && point.y < TITLE_H
                        && title_hit(state.canvas.width as i32, point.x, point.y).is_none()
                    {
                        HTCAPTION
                    } else {
                        HTCLIENT
                    }
                }
                WM_MOUSELEAVE => {
                    state.tracking = false;
                    state.events.push_back(Event::MouseLeave);
                    0
                }
                WM_PAINT => {
                    let mut paint_struct = mem::zeroed();
                    let dc = BeginPaint(window, &mut paint_struct);
                    paint(dc, &state.canvas);
                    EndPaint(window, &paint_struct);
                    0
                }
                WM_MOUSEMOVE => {
                    let x = (lparam as u32 & 0xffff) as i16 as i32;
                    let y = ((lparam as u32 >> 16) & 0xffff) as i16 as i32;
                    if !state.tracking {
                        let mut track = TrackMouse {
                            size: mem::size_of::<TrackMouse>() as u32,
                            flags: TME_LEAVE,
                            window,
                            hover_time: 0,
                        };
                        TrackMouseEvent(&mut track);
                        state.tracking = true;
                    }
                    state.events.push_back(Event::MouseMove(x, y));
                    0
                }
                WM_LBUTTONDOWN => {
                    let x = (lparam as u32 & 0xffff) as i16 as i32;
                    let y = ((lparam as u32 >> 16) & 0xffff) as i16 as i32;
                    state.events.push_back(Event::MouseDown(x, y));
                    0
                }
                WM_LBUTTONUP => {
                    let x = (lparam as u32 & 0xffff) as i16 as i32;
                    let y = ((lparam as u32 >> 16) & 0xffff) as i16 as i32;
                    state.events.push_back(Event::MouseUp(x, y));
                    0
                }
                WM_CHAR => {
                    if let Some(ch) = char::from_u32(wparam as u32) {
                        state.events.push_back(Event::Char(ch));
                    }
                    0
                }
                WM_KEYDOWN => {
                    let key = match wparam {
                        0x25 => Key::Left,
                        0x27 => Key::Right,
                        0x26 => Key::Up,
                        0x28 => Key::Down,
                        0x0d => Key::Enter,
                        0x1b => Key::Escape,
                        0x08 => Key::Backspace,
                        _ => Key::Other,
                    };
                    state.events.push_back(Event::Key(key));
                    0
                }
                WM_TIMER => {
                    state.events.push_back(Event::Tick);
                    0
                }
                _ => DefWindowProcW(window, message, wparam, lparam),
            }
        }
    }

    thread_local! {
        static GDI: RefCell<Option<GdiText>> = const { RefCell::new(None) };
    }

    fn font_for(state: &mut GdiText, pixels: usize) -> (Handle, i32) {
        if let Some(entry) = state.fonts.get(&pixels) {
            return *entry;
        }
        let face: Vec<u16> = "Segoe UI"
            .encode_utf16()
            .chain(std::iter::once(0))
            .collect();
        let font = unsafe {
            CreateFontW(
                pixels as i32,
                0,
                0,
                0,
                FW_NORMAL,
                0,
                0,
                0,
                DEFAULT_CHARSET,
                OUT_TT_PRECIS,
                CLIP_DEFAULT_PRECIS,
                ANTIALIASED_QUALITY,
                FF_DONTCARE,
                face.as_ptr(),
            )
        };
        unsafe {
            SelectObject(state.dc, font);
        }
        let mut metrics = [0u8; 80];
        unsafe {
            GetTextMetricsW(state.dc, metrics.as_mut_ptr().cast());
        }
        let ascent = i32::from_le_bytes([metrics[4], metrics[5], metrics[6], metrics[7]]);
        state.fonts.insert(pixels, (font, ascent));
        (font, ascent)
    }

    fn ensure_dib(state: &mut GdiText, width: usize, height: usize) {
        if !state.dib.is_null() && state.width >= width && state.height >= height {
            return;
        }
        unsafe {
            if !state.dib.is_null() {
                SelectObject(state.dc, state.old_bitmap);
                DeleteObject(state.dib);
                state.dib = ptr::null_mut();
                state.old_bitmap = ptr::null_mut();
                state.bits = ptr::null_mut();
                state.width = 0;
                state.height = 0;
            }
            let info = BitmapInfo {
                size: mem::size_of::<BitmapInfo>() as u32,
                width: width as i32,
                height: -(height as i32),
                planes: 1,
                bits: 32,
                compression: 0,
                image_size: 0,
                x_pels: 0,
                y_pels: 0,
                colors_used: 0,
                colors_important: 0,
            };
            let mut bits = ptr::null_mut();
            let dib = CreateDIBSection(
                state.dc,
                &info,
                DIB_RGB_COLORS,
                &mut bits,
                ptr::null_mut(),
                0,
            );
            if dib.is_null() {
                return;
            }
            state.old_bitmap = SelectObject(state.dc, dib);
            state.dib = dib;
            state.bits = bits;
            state.width = width;
            state.height = height;
        }
    }

    fn gdi_measure(text: &str, scale: u32) -> i32 {
        let pixels = scale as usize * 11;
        let wide: Vec<u16> = text.encode_utf16().collect();
        GDI.with(|cell| {
            let mut guard = cell.borrow_mut();
            let state = guard.as_mut().expect("GDI text state");
            let (font, _) = font_for(state, pixels);
            unsafe {
                SelectObject(state.dc, font);
            }
            let mut size = Size { cx: 0, cy: 0 };
            unsafe {
                GetTextExtentPoint32W(state.dc, wide.as_ptr(), wide.len() as i32, &mut size);
            }
            size.cx
        })
    }

    fn gdi_text(canvas: &mut Canvas, text: &str, x: i32, y: i32, scale: u32, color: u32) {
        if text.is_empty() {
            return;
        }
        let pixels = scale as usize * 11;
        let wide: Vec<u16> = text.encode_utf16().collect();
        GDI.with(|cell| {
            let mut guard = cell.borrow_mut();
            let state = guard.as_mut().expect("GDI text state");
            let (font, _ascent) = font_for(state, pixels);
            let red = (color >> 16) & 0xff;
            let green = (color >> 8) & 0xff;
            let blue = color & 0xff;
            unsafe {
                SelectObject(state.dc, font);
                SetTextColor(state.dc, (blue << 16) | (green << 8) | red);
                SetBkMode(state.dc, TRANSPARENT);
                SetTextAlign(state.dc, 0);
            }
            let mut size = Size { cx: 0, cy: 0 };
            unsafe {
                GetTextExtentPoint32W(state.dc, wide.as_ptr(), wide.len() as i32, &mut size);
            }
            let width = (size.cx as usize + 6).max(1);
            let height = pixels + 16;
            let top = y - 4;
            ensure_dib(state, width, height);
            let bits = state.bits as *mut u32;
            if bits.is_null() {
                return;
            }
            let stride = state.width;
            let canvas_width = canvas.width as i32;
            let canvas_height = canvas.height as i32;
            let clip_start = if x < 0 { (-x) as usize } else { 0 };
            let clip_end = (canvas_width - x).clamp(0, width as i32) as usize;
            for row in 0..height {
                let destination =
                    unsafe { std::slice::from_raw_parts_mut(bits.add(row * stride), width) };
                destination.fill(BG_TOP);
                let source_y = top + row as i32;
                if source_y >= 0 && source_y < canvas_height && clip_end > clip_start {
                    let source_start =
                        source_y as usize * canvas.width + (x + clip_start as i32) as usize;
                    let count = clip_end - clip_start;
                    destination[clip_start..clip_end]
                        .copy_from_slice(&canvas.pixels[source_start..source_start + count]);
                }
            }
            unsafe {
                TextOutW(state.dc, 0, 2, wide.as_ptr(), wide.len() as i32);
            }
            if clip_end > clip_start {
                for row in 0..height {
                    let source_y = top + row as i32;
                    if source_y >= 0 && source_y < canvas_height {
                        let target_start =
                            source_y as usize * canvas.width + (x + clip_start as i32) as usize;
                        let count = clip_end - clip_start;
                        let source = unsafe {
                            std::slice::from_raw_parts(bits.add(row * stride + clip_start), count)
                        };
                        for (target, pixel) in canvas.pixels[target_start..target_start + count]
                            .iter_mut()
                            .zip(source)
                        {
                            *target = *pixel | 0xff00_0000;
                        }
                    }
                }
            }
        });
    }

    pub fn init_text() {
        let _ = TEXT_RENDERER.set(gdi_text);
        let _ = TEXT_MEASURE.set(gdi_measure);
        GDI.with(|cell| {
            let mut state = cell.borrow_mut();
            if state.is_none() {
                let dc = unsafe { CreateCompatibleDC(ptr::null_mut()) };
                *state = Some(GdiText {
                    dc,
                    fonts: HashMap::new(),
                    dib: ptr::null_mut(),
                    old_bitmap: ptr::null_mut(),
                    bits: ptr::null_mut(),
                    width: 0,
                    height: 0,
                });
            }
        });
    }

    fn wide(text: &str) -> Vec<u16> {
        text.encode_utf16().chain(std::iter::once(0)).collect()
    }

    fn install_dir() -> Result<PathBuf, String> {
        let local =
            std::env::var("LOCALAPPDATA").map_err(|_| "LOCALAPPDATA is unavailable".to_string())?;
        Ok(PathBuf::from(local).join("TodoFlow"))
    }

    fn set_registry(key: Handle, name: &str, value: &str) -> Result<(), String> {
        let name = wide(name);
        let value = wide(value);
        let result = unsafe {
            RegSetValueExW(
                key,
                name.as_ptr(),
                0,
                REG_SZ,
                value.as_ptr().cast::<u8>(),
                (value.len() * 2) as u32,
            )
        };
        if result == 0 {
            Ok(())
        } else {
            Err(format!("registry write failed: {result}"))
        }
    }

    pub fn install() -> Result<(), String> {
        let directory = install_dir()?;
        fs::create_dir_all(&directory).map_err(|error| error.to_string())?;
        let executable = std::env::current_exe().map_err(|error| error.to_string())?;
        let target = directory.join("TodoFlow.exe");
        if executable != target {
            fs::copy(&executable, &target).map_err(|error| error.to_string())?;
        }
        crate::draw::write_icon(&directory.join("todoflow.ico"))
            .map_err(|error| error.to_string())?;

        let launcher = format!(
            "@echo off\r\nstart \"\" \"{}\\TodoFlow.exe\"\r\n",
            directory.display()
        );
        let desktop = PathBuf::from(
            std::env::var("USERPROFILE").map_err(|_| "USERPROFILE is unavailable".to_string())?,
        )
        .join("Desktop");
        fs::write(desktop.join("TodoFlow.cmd"), launcher.as_bytes())
            .map_err(|error| error.to_string())?;
        let programs = PathBuf::from(
            std::env::var("APPDATA").map_err(|_| "APPDATA is unavailable".to_string())?,
        )
        .join("Microsoft\\Windows\\Start Menu\\Programs");
        fs::write(programs.join("TodoFlow.cmd"), launcher.as_bytes())
            .map_err(|error| error.to_string())?;

        let subkey = wide("Software\\Microsoft\\Windows\\CurrentVersion\\Uninstall\\TodoFlow");
        let mut key = ptr::null_mut();
        let result = unsafe {
            RegCreateKeyExW(
                HKEY_CURRENT_USER,
                subkey.as_ptr(),
                0,
                ptr::null(),
                0,
                KEY_WRITE,
                ptr::null(),
                &mut key,
                ptr::null_mut(),
            )
        };
        if result != 0 {
            return Err(format!("registry key failed: {result}"));
        }
        let installed = set_registry(key, "DisplayName", "TodoFlow Calendar");
        let icon = set_registry(
            key,
            "DisplayIcon",
            &format!("{}\\todoflow.ico", directory.display()),
        );
        let uninstall = set_registry(
            key,
            "UninstallString",
            &format!("\"{}\\TodoFlow.exe\" --uninstall", directory.display()),
        );
        let location = set_registry(key, "InstallLocation", &directory.to_string_lossy());
        unsafe {
            RegCloseKey(key);
        }
        installed?;
        icon?;
        uninstall?;
        location?;
        println!("TodoFlow installed to {}", directory.display());
        Ok(())
    }

    pub fn uninstall() -> Result<(), String> {
        let directory = install_dir()?;
        if let Ok(profile) = std::env::var("USERPROFILE") {
            let _ = fs::remove_file(PathBuf::from(profile).join("Desktop\\TodoFlow.cmd"));
        }
        if let Ok(appdata) = std::env::var("APPDATA") {
            let launcher = PathBuf::from(appdata)
                .join("Microsoft\\Windows\\Start Menu\\Programs\\TodoFlow.cmd");
            let _ = fs::remove_file(launcher);
        }
        if directory.exists() {
            fs::remove_dir_all(&directory).map_err(|error| error.to_string())?;
        }
        let subkey = wide("Software\\Microsoft\\Windows\\CurrentVersion\\Uninstall\\TodoFlow");
        let result = unsafe { RegDeleteTreeW(HKEY_CURRENT_USER, subkey.as_ptr()) };
        if result != 0 && result != 2 {
            return Err(format!("registry removal failed: {result}"));
        }
        println!("TodoFlow uninstalled");
        Ok(())
    }

    pub struct Platform {
        state: *mut State,
        window: Handle,
    }

    impl Platform {
        pub fn new(title: &str, width: u32, height: u32) -> Result<Self, String> {
            init_text();
            unsafe {
                let state = Box::into_raw(Box::new(State {
                    events: VecDeque::new(),
                    canvas: Canvas::new(width as usize, height as usize),
                    tracking: false,
                }));
                let instance = GetModuleHandleW(ptr::null());
                let icon_path = std::env::temp_dir().join("todoflow-icon.ico");
                let _ = crate::draw::write_icon(&icon_path);
                let icon_name = wide(&icon_path.to_string_lossy());
                let icon = LoadImageW(
                    ptr::null_mut(),
                    icon_name.as_ptr(),
                    IMAGE_ICON,
                    32,
                    32,
                    LR_LOADFROMFILE,
                );
                let class_name: Vec<u16> = "TodoFlowWindow"
                    .encode_utf16()
                    .chain(std::iter::once(0))
                    .collect();
                let class = ClassEx {
                    size: mem::size_of::<ClassEx>() as u32,
                    style: 1 | 2,
                    proc: Some(wndproc),
                    class_extra: 0,
                    window_extra: 0,
                    instance,
                    icon,
                    cursor: LoadCursorW(ptr::null_mut(), 32512),
                    background: ptr::null_mut(),
                    menu_name: ptr::null(),
                    class_name: class_name.as_ptr(),
                    small_icon: icon,
                };
                if RegisterClassExW(&class) == 0 {
                    drop(Box::from_raw(state));
                    return Err("window class registration failed".to_string());
                }
                let wide_title: Vec<u16> = title.encode_utf16().chain(std::iter::once(0)).collect();
                let screen_width = GetSystemMetrics(0);
                let screen_height = GetSystemMetrics(1);
                let start_x = (screen_width - width as i32) / 2;
                let start_y = (screen_height - height as i32) / 2;
                let window = CreateWindowExW(
                    0,
                    class_name.as_ptr(),
                    wide_title.as_ptr(),
                    0x8000_0000,
                    start_x,
                    start_y,
                    width as i32,
                    height as i32,
                    ptr::null_mut(),
                    ptr::null_mut(),
                    instance,
                    ptr::null_mut(),
                );
                if window.is_null() {
                    drop(Box::from_raw(state));
                    return Err("window creation failed".to_string());
                }
                let corner = 2i32;
                DwmSetWindowAttribute(
                    window,
                    33,
                    &corner as *const i32 as *const c_void,
                    mem::size_of::<i32>() as u32,
                );
                SetWindowLongPtrW(window, -21, state as isize);
                SetTimer(window, 1, 60, None);
                ShowWindow(window, 5);
                UpdateWindow(window);
                Ok(Self { state, window })
            }
        }

        pub fn canvas(&self) -> &Canvas {
            unsafe { &(*self.state).canvas }
        }

        pub fn canvas_mut(&mut self) -> &mut Canvas {
            unsafe { &mut (*self.state).canvas }
        }

        pub fn next_event(&mut self) -> Option<Event> {
            loop {
                if let Some(event) = unsafe { (*self.state).events.pop_front() } {
                    return Some(event);
                }
                let mut message = Message {
                    window: ptr::null_mut(),
                    message: 0,
                    wparam: 0,
                    lparam: 0,
                    time: 0,
                    point_x: 0,
                    point_y: 0,
                };
                let result = unsafe { GetMessageW(&mut message, ptr::null_mut(), 0, 0) };
                if result <= 0 {
                    return Some(Event::Close);
                }
                unsafe {
                    TranslateMessage(&message);
                    DispatchMessageW(&message);
                }
            }
        }

        pub fn present(&mut self) {
            unsafe {
                InvalidateRect(self.window, ptr::null(), 0);
                UpdateWindow(self.window);
            }
        }

        pub fn minimize(&mut self) {
            unsafe {
                ShowWindow(self.window, 6);
            }
        }

        pub fn toggle_maximize(&mut self) {
            unsafe {
                if IsZoomed(self.window) != 0 {
                    ShowWindow(self.window, 9);
                } else {
                    ShowWindow(self.window, 3);
                }
            }
        }

        pub fn shutdown(&mut self) {
            if self.state.is_null() {
                return;
            }
            unsafe {
                KillTimer(self.window, 1);
                SetWindowLongPtrW(self.window, -21, 0);
                DestroyWindow(self.window);
                drop(Box::from_raw(self.state));
            }
            self.state = ptr::null_mut();
        }
    }

    impl Drop for Platform {
        fn drop(&mut self) {
            self.shutdown();
        }
    }
}

#[cfg(target_os = "windows")]
pub use windows::{init_text, install, uninstall, Platform};

#[cfg(target_os = "macos")]
mod macos {
    use super::{Canvas, Event, Key};
    use crate::ui::{title_hit, TITLE_H};
    use std::cell::RefCell;
    use std::collections::VecDeque;
    use std::ffi::{c_char, c_void, CStr, CString};
    use std::ptr;

    type Id = *mut c_void;
    type Sel = *const c_void;

    #[repr(C)]
    struct Point {
        x: f64,
        y: f64,
    }

    #[repr(C)]
    struct Rect {
        origin: Point,
        size: Point,
    }

    #[link(name = "objc")]
    unsafe extern "C" {
        fn objc_getClass(name: *const c_char) -> Id;
        fn sel_registerName(name: *const c_char) -> Sel;
        fn objc_msgSend(receiver: Id, selector: Sel, ...) -> Id;
        fn objc_allocateClassPair(superclass: Id, name: *const c_char, extra: usize) -> Id;
        fn class_addMethod(
            class: Id,
            selector: Sel,
            implementation: *const c_void,
            types: *const c_char,
        ) -> u8;
        fn objc_registerClassPair(class: Id);
    }

    #[link(name = "Foundation", kind = "framework")]
    unsafe extern "C" {
        static NSDefaultRunLoopMode: Id;
    }

    #[link(name = "AppKit", kind = "framework")]
    unsafe extern "C" {
        static NSDeviceRGBColorSpace: Id;
    }

    thread_local! {
        static EVENTS: RefCell<VecDeque<Event>> = const { RefCell::new(VecDeque::new()) };
    }

    unsafe fn class(name: &[u8]) -> Id {
        unsafe { objc_getClass(name.as_ptr().cast()) }
    }

    unsafe fn selector(name: &[u8]) -> Sel {
        unsafe { sel_registerName(name.as_ptr().cast()) }
    }

    unsafe fn send(receiver: Id, name: &[u8]) -> Id {
        unsafe { objc_msgSend(receiver, selector(name)) }
    }

    // Small struct returns use the same entry point; only the ABI signature changes.
    unsafe fn send_point(receiver: Id, name: &[u8]) -> Point {
        unsafe {
            let function: unsafe extern "C" fn(Id, Sel) -> Point =
                std::mem::transmute(objc_msgSend as *const ());
            function(receiver, selector(name))
        }
    }

    unsafe fn send_rect(receiver: Id, name: &[u8]) -> Rect {
        unsafe {
            let function: unsafe extern "C" fn(Id, Sel) -> Rect =
                std::mem::transmute(objc_msgSend as *const ());
            function(receiver, selector(name))
        }
    }

    unsafe fn send_u64(receiver: Id, name: &[u8]) -> u64 {
        unsafe {
            let function: unsafe extern "C" fn(Id, Sel) -> u64 =
                std::mem::transmute(objc_msgSend as *const ());
            function(receiver, selector(name))
        }
    }

    pub fn init_text() {}

    pub fn install() -> Result<(), String> {
        Err("install is available on Windows only".to_string())
    }

    pub fn uninstall() -> Result<(), String> {
        Err("uninstall is available on Windows only".to_string())
    }

    pub struct Platform {
        app: Id,
        window: Id,
        view: Id,
        canvas: Canvas,
    }

    unsafe extern "C" fn mouse_down(view: Id, _selector: Sel, event: Id) {
        unsafe {
            let point = send_point(event, b"locationInWindow\0");
            let height = WINDOW_HEIGHT.load(std::sync::atomic::Ordering::Relaxed) as f64;
            let x = point.x as i32;
            let y = (height - point.y) as i32;
            if y < TITLE_H
                && title_hit(
                    WINDOW_WIDTH.load(std::sync::atomic::Ordering::Relaxed) as i32,
                    x,
                    y,
                )
                .is_none()
            {
                let origin = WINDOW_ORIGIN.with(|cell| *cell.borrow());
                DRAG.with(|cell| {
                    *cell.borrow_mut() = Some((point.x, point.y, origin.0, origin.1));
                });
            }
            EVENTS.with(|queue| queue.borrow_mut().push_back(Event::MouseDown(x, y)));
            let _ = view;
        }
    }

    unsafe extern "C" fn mouse_moved(view: Id, _selector: Sel, event: Id) {
        unsafe {
            let point = send_point(event, b"locationInWindow\0");
            let height = WINDOW_HEIGHT.load(std::sync::atomic::Ordering::Relaxed) as f64;
            EVENTS.with(|queue| {
                queue
                    .borrow_mut()
                    .push_back(Event::MouseMove(point.x as i32, (height - point.y) as i32));
            });
            let _ = view;
        }
    }

    unsafe extern "C" fn mouse_dragged(_view: Id, _selector: Sel, event: Id) {
        unsafe {
            let point = send_point(event, b"locationInWindow\0");
            let drag = DRAG.with(|cell| *cell.borrow());
            if let Some((start_x, start_y, origin_x, origin_y)) = drag {
                let x = origin_x + point.x - start_x;
                let y = origin_y - point.y + start_y;
                WINDOW_ORIGIN.with(|cell| *cell.borrow_mut() = (x, y));
                let window = WINDOW.load(std::sync::atomic::Ordering::Relaxed) as Id;
                if !window.is_null() {
                    objc_msgSend(window, selector(b"setFrameOrigin:\0"), x, y);
                }
            }
        }
    }

    unsafe extern "C" fn mouse_exited(_view: Id, _selector: Sel, _event: Id) {
        DRAG.with(|cell| *cell.borrow_mut() = None);
        EVENTS.with(|queue| queue.borrow_mut().push_back(Event::MouseLeave));
    }

    unsafe extern "C" fn mouse_up(_view: Id, _selector: Sel, event: Id) {
        DRAG.with(|cell| *cell.borrow_mut() = None);
        unsafe {
            let point = send_point(event, b"locationInWindow\0");
            let height = WINDOW_HEIGHT.load(std::sync::atomic::Ordering::Relaxed) as f64;
            EVENTS.with(|queue| {
                queue
                    .borrow_mut()
                    .push_back(Event::MouseUp(point.x as i32, (height - point.y) as i32));
            });
        }
    }

    unsafe extern "C" fn did_resize(_view: Id, _selector: Sel, _notification: Id) {
        unsafe {
            let window = WINDOW.load(std::sync::atomic::Ordering::Relaxed) as Id;
            if window.is_null() {
                return;
            }
            let content = send(window, b"contentView\0");
            if content.is_null() {
                return;
            }
            let frame = send_rect(content, b"frame\0");
            let width = frame.size.x.max(1.0) as u32;
            let height = frame.size.y.max(1.0) as u32;
            WINDOW_WIDTH.store(width, std::sync::atomic::Ordering::Relaxed);
            WINDOW_HEIGHT.store(height, std::sync::atomic::Ordering::Relaxed);
            EVENTS.with(|queue| queue.borrow_mut().push_back(Event::Resize(width, height)));
        }
    }

    unsafe extern "C" fn key_down(_view: Id, _selector: Sel, event: Id) {
        unsafe {
            let code = send_u64(event, b"keyCode\0") as u16;
            let key = match code {
                123 => Key::Left,
                124 => Key::Right,
                126 => Key::Up,
                125 => Key::Down,
                36 => Key::Enter,
                53 => Key::Escape,
                51 => Key::Backspace,
                _ => Key::Other,
            };
            if key != Key::Other {
                EVENTS.with(|queue| queue.borrow_mut().push_back(Event::Key(key)));
            }
            let chars = send(event, b"characters\0");
            if !chars.is_null() {
                let text = send(chars, b"UTF8String\0") as *const c_char;
                if !text.is_null() && key == Key::Other {
                    let decoded = CStr::from_ptr(text)
                        .to_str()
                        .ok()
                        .and_then(|value| value.chars().next());
                    if let Some(ch) = decoded {
                        EVENTS.with(|queue| queue.borrow_mut().push_back(Event::Char(ch)));
                    }
                }
            }
        }
    }

    unsafe extern "C" fn tick(_view: Id, _selector: Sel) {
        EVENTS.with(|queue| queue.borrow_mut().push_back(Event::Tick));
    }

    unsafe extern "C" fn will_close(_view: Id, _selector: Sel, _notification: Id) {
        EVENTS.with(|queue| queue.borrow_mut().push_back(Event::Close));
    }

    static WINDOW_WIDTH: std::sync::atomic::AtomicU32 = std::sync::atomic::AtomicU32::new(0);
    static WINDOW_HEIGHT: std::sync::atomic::AtomicU32 = std::sync::atomic::AtomicU32::new(0);
    static WINDOW: std::sync::atomic::AtomicUsize = std::sync::atomic::AtomicUsize::new(0);

    thread_local! {
        static DRAG: RefCell<Option<(f64, f64, f64, f64)>> = const { RefCell::new(None) };
        static WINDOW_ORIGIN: RefCell<(f64, f64)> = const { RefCell::new((0.0, 0.0)) };
    }

    impl Platform {
        pub fn new(title: &str, width: u32, height: u32) -> Result<Self, String> {
            WINDOW_WIDTH.store(width, std::sync::atomic::Ordering::Relaxed);
            WINDOW_HEIGHT.store(height, std::sync::atomic::Ordering::Relaxed);
            unsafe {
                let app = send(class(b"NSApplication\0"), b"sharedApplication\0");
                objc_msgSend(app, selector(b"setActivationPolicy:\0"), 0usize);

                let view_class =
                    objc_allocateClassPair(class(b"NSImageView\0"), c"TodoFlowView".as_ptr(), 0);
                if view_class.is_null() {
                    return Err("view class allocation failed".to_string());
                }
                class_addMethod(
                    view_class,
                    selector(b"mouseDown:\0"),
                    mouse_down as *const c_void,
                    c"v@:@".as_ptr(),
                );
                class_addMethod(
                    view_class,
                    selector(b"mouseMoved:\0"),
                    mouse_moved as *const c_void,
                    c"v@:@".as_ptr(),
                );
                class_addMethod(
                    view_class,
                    selector(b"mouseDragged:\0"),
                    mouse_dragged as *const c_void,
                    c"v@:@".as_ptr(),
                );
                class_addMethod(
                    view_class,
                    selector(b"mouseExited:\0"),
                    mouse_exited as *const c_void,
                    c"v@:@".as_ptr(),
                );
                class_addMethod(
                    view_class,
                    selector(b"mouseUp:\0"),
                    mouse_up as *const c_void,
                    c"v@:@".as_ptr(),
                );
                class_addMethod(
                    view_class,
                    selector(b"windowDidResize:\0"),
                    did_resize as *const c_void,
                    c"v@:@".as_ptr(),
                );
                class_addMethod(
                    view_class,
                    selector(b"keyDown:\0"),
                    key_down as *const c_void,
                    c"v@:@".as_ptr(),
                );
                class_addMethod(
                    view_class,
                    selector(b"tick\0"),
                    tick as *const c_void,
                    c"v@:".as_ptr(),
                );
                class_addMethod(
                    view_class,
                    selector(b"windowWillClose:\0"),
                    will_close as *const c_void,
                    c"v@:@".as_ptr(),
                );
                objc_registerClassPair(view_class);

                let view = objc_msgSend(view_class, selector(b"alloc\0"));
                if view.is_null() {
                    return Err("view allocation failed".to_string());
                }
                let view = objc_msgSend(
                    view,
                    selector(b"initWithFrame:\0"),
                    0.0f64,
                    0.0f64,
                    width as f64,
                    height as f64,
                );
                if view.is_null() {
                    return Err("view creation failed".to_string());
                }
                objc_msgSend(view, selector(b"setAcceptsFirstResponder:\0"), 1);

                let window = objc_msgSend(
                    send(class(b"NSWindow\0"), b"alloc\0"),
                    selector(b"initWithContentRect:styleMask:backing:defer:\0"),
                    0.0f64,
                    0.0f64,
                    width as f64,
                    height as f64,
                    0usize,
                    2usize,
                    0usize,
                );
                if window.is_null() {
                    return Err("window creation failed".to_string());
                }
                let title_text = CString::new(title).unwrap_or_default();
                let ns_title = objc_msgSend(
                    class(b"NSString\0"),
                    selector(b"stringWithUTF8String:\0"),
                    title_text.as_ptr(),
                );
                objc_msgSend(window, selector(b"setTitle:\0"), ns_title);
                objc_msgSend(window, selector(b"setContentView:\0"), view);
                objc_msgSend(window, selector(b"setDelegate:\0"), view);
                objc_msgSend(window, selector(b"center\0"));
                let frame = send_rect(window, b"frame\0");
                WINDOW_ORIGIN.with(|cell| {
                    *cell.borrow_mut() = (frame.origin.x, frame.origin.y);
                });
                WINDOW.store(window as usize, std::sync::atomic::Ordering::Relaxed);
                let tracking = objc_msgSend(
                    objc_msgSend(class(b"NSTrackingArea\0"), selector(b"alloc\0")),
                    selector(b"initWithRect:options:owner:userInfo:\0"),
                    0.0f64,
                    0.0f64,
                    width as f64,
                    height as f64,
                    (0x01 | 0x02 | 0x80) as usize,
                    view,
                    ptr::null::<c_void>(),
                );
                objc_msgSend(view, selector(b"addTrackingArea:\0"), tracking);
                objc_msgSend(
                    window,
                    selector(b"makeKeyAndOrderFront:\0"),
                    ptr::null::<c_void>(),
                );
                objc_msgSend(app, selector(b"activateIgnoringOtherApps:\0"), 1);

                objc_msgSend(
                    class(b"NSTimer\0"),
                    selector(b"scheduledTimerWithTimeInterval:target:selector:userInfo:repeats:\0"),
                    0.07f64,
                    view,
                    selector(b"tick\0"),
                    ptr::null::<c_void>(),
                    1,
                );
                Ok(Self {
                    app,
                    window,
                    view,
                    canvas: Canvas::new(width as usize, height as usize),
                })
            }
        }

        pub fn canvas(&self) -> &Canvas {
            &self.canvas
        }

        pub fn canvas_mut(&mut self) -> &mut Canvas {
            &mut self.canvas
        }

        pub fn next_event(&mut self) -> Option<Event> {
            loop {
                let event = EVENTS.with(|queue| queue.borrow_mut().pop_front());
                if event.is_some() {
                    return event;
                }
                unsafe {
                    let pool = objc_msgSend(class(b"NSAutoreleasePool\0"), selector(b"alloc\0"));
                    objc_msgSend(pool, selector(b"init\0"));
                    let next = objc_msgSend(
                        self.app,
                        selector(b"nextEventMatchingMask:untilDate:inMode:dequeue:\0"),
                        u64::MAX,
                        ptr::null::<c_void>(),
                        NSDefaultRunLoopMode,
                        1,
                    );
                    if !next.is_null() {
                        objc_msgSend(self.app, selector(b"sendEvent:\0"), next);
                    }
                    objc_msgSend(pool, selector(b"release\0"));
                }
            }
        }

        pub fn present(&mut self) {
            let canvas = &self.canvas;
            let width = canvas.width;
            let height = canvas.height;
            unsafe {
                let pool = objc_msgSend(class(b"NSAutoreleasePool\0"), selector(b"alloc\0"));
                objc_msgSend(pool, selector(b"init\0"));
                let representation = objc_msgSend(
                    objc_msgSend(class(b"NSBitmapImageRep\0"), selector(b"alloc\0")),
                    selector(
                        b"initWithBitmapDataPlanes:pixelsWide:pixelsHigh:bitsPerSample:samplesPerPixel:hasAlpha:isPlanar:colorSpaceName:bytesPerRow:bitsPerPixel:\0",
                    ),
                    ptr::null::<*mut u8>(),
                    width,
                    height,
                    8usize,
                    4usize,
                    1,
                    0,
                    NSDeviceRGBColorSpace,
                    width * 4,
                    32usize,
                );
                let data = send(representation, b"bitmapData\0") as *mut u8;
                if !data.is_null() {
                    let bytes = std::slice::from_raw_parts_mut(data, canvas.pixels.len() * 4);
                    for (index, pixel) in canvas.pixels.iter().enumerate() {
                        let target = index * 4;
                        bytes[target] = ((pixel >> 16) & 0xff) as u8;
                        bytes[target + 1] = ((pixel >> 8) & 0xff) as u8;
                        bytes[target + 2] = (pixel & 0xff) as u8;
                        bytes[target + 3] = ((pixel >> 24) & 0xff) as u8;
                    }
                }
                let image = objc_msgSend(
                    objc_msgSend(class(b"NSImage\0"), selector(b"alloc\0")),
                    selector(b"initWithSize:\0"),
                    width as f64,
                    height as f64,
                );
                objc_msgSend(image, selector(b"addRepresentation:\0"), representation);
                objc_msgSend(self.view, selector(b"setImage:\0"), image);
                objc_msgSend(pool, selector(b"release\0"));
            }
        }

        pub fn minimize(&mut self) {
            unsafe {
                objc_msgSend(
                    self.window,
                    selector(b"miniaturize:\0"),
                    ptr::null::<c_void>(),
                );
            }
        }

        pub fn toggle_maximize(&mut self) {
            unsafe {
                objc_msgSend(self.window, selector(b"zoom:\0"), ptr::null::<c_void>());
            }
        }

        pub fn shutdown(&mut self) {
            unsafe {
                objc_msgSend(self.window, selector(b"close\0"));
                objc_msgSend(self.app, selector(b"terminate:\0"), ptr::null::<c_void>());
            }
        }
    }
}

#[cfg(target_os = "macos")]
pub use macos::{init_text, install, uninstall, Platform};

#[cfg(target_os = "linux")]
mod x11 {
    use super::{Canvas, Event, Key};
    use crate::ui::{title_hit, TITLE_H};
    use std::ffi::{c_char, c_int, c_long, c_uint, c_ulong, c_void};
    use std::ptr;

    #[link(name = "X11")]
    unsafe extern "C" {
        fn XOpenDisplay(name: *const c_char) -> *mut c_void;
        fn XCloseDisplay(display: *mut c_void) -> c_int;
        fn XDefaultScreen(display: *mut c_void) -> c_int;
        fn XDefaultRootWindow(display: *mut c_void) -> c_ulong;
        fn XDefaultVisual(display: *mut c_void, screen: c_int) -> *mut c_void;
        fn XCreateSimpleWindow(
            display: *mut c_void,
            parent: c_ulong,
            x: c_int,
            y: c_int,
            width: c_uint,
            height: c_uint,
            border: c_uint,
            border_color: c_ulong,
            background: c_ulong,
        ) -> c_ulong;
        fn XMapWindow(display: *mut c_void, window: c_ulong) -> c_int;
        fn XStoreName(display: *mut c_void, window: c_ulong, name: *const c_char) -> c_int;
        fn XSelectInput(display: *mut c_void, window: c_ulong, mask: c_long) -> c_int;
        fn XCreateGC(
            display: *mut c_void,
            window: c_ulong,
            mask: c_ulong,
            values: *mut c_void,
        ) -> *mut c_void;
        fn XFreeGC(display: *mut c_void, gc: *mut c_void) -> c_int;
        fn XNextEvent(display: *mut c_void, event: *mut u8);
        fn XPending(display: *mut c_void) -> c_int;
        fn XFlush(display: *mut c_void) -> c_int;
        fn XInternAtom(display: *mut c_void, name: *const c_char, only_if_exists: c_int)
            -> c_ulong;
        fn XSetWMProtocols(
            display: *mut c_void,
            window: c_ulong,
            protocols: *const c_ulong,
            count: c_int,
        ) -> c_int;
        fn XLookupString(
            event: *const u8,
            buffer: *mut c_char,
            max: c_int,
            keysym: *mut c_ulong,
            compose: *mut c_void,
        ) -> c_int;
        fn XCreateImage(
            display: *mut c_void,
            visual: *mut c_void,
            depth: c_uint,
            format: c_int,
            offset: c_int,
            data: *mut c_char,
            width: c_uint,
            height: c_uint,
            bitmap_pad: c_int,
            bytes_per_line: c_int,
        ) -> *mut c_void;
        fn XDestroyImage(image: *mut c_void) -> c_int;
        fn XPutImage(
            display: *mut c_void,
            window: c_ulong,
            gc: *mut c_void,
            image: *mut c_void,
            src_x: c_int,
            src_y: c_int,
            dest_x: c_int,
            dest_y: c_int,
            width: c_uint,
            height: c_uint,
        ) -> c_int;
        fn XDestroyWindow(display: *mut c_void, window: c_ulong) -> c_int;
        fn XChangeProperty(
            display: *mut c_void,
            window: c_ulong,
            property: c_ulong,
            kind: c_ulong,
            format: c_int,
            mode: c_int,
            data: *const c_ulong,
            elements: c_int,
        ) -> c_int;
        fn XMoveWindow(display: *mut c_void, window: c_ulong, x: c_int, y: c_int) -> c_int;
        fn XMoveResizeWindow(
            display: *mut c_void,
            window: c_ulong,
            x: c_int,
            y: c_int,
            width: c_uint,
            height: c_uint,
        ) -> c_int;
        fn XIconifyWindow(display: *mut c_void, window: c_ulong, screen: c_int) -> c_int;
        fn XDisplayWidth(display: *mut c_void, screen: c_int) -> c_int;
        fn XDisplayHeight(display: *mut c_void, screen: c_int) -> c_int;
        fn XConnectionNumber(display: *mut c_void) -> c_int;
    }

    #[repr(C)]
    struct PollFd {
        fd: c_int,
        events: i16,
        revents: i16,
    }

    unsafe extern "C" {
        fn poll(fds: *mut PollFd, nfds: c_ulong, timeout: c_int) -> c_int;
    }

    #[repr(C)]
    struct XImageHead {
        width: c_int,
        height: c_int,
        xoffset: c_int,
        format: c_int,
        data: *mut c_char,
    }

    const EXPOSE: c_int = 12;
    const KEY_PRESS: c_int = 2;
    const BUTTON_PRESS: c_int = 4;
    const BUTTON_RELEASE: c_int = 5;
    const MOTION_NOTIFY: c_int = 6;
    const CONFIGURE_NOTIFY: c_int = 22;
    const CLIENT_MESSAGE: c_int = 33;
    const LEAVE_NOTIFY: c_int = 10;
    const BUTTON1_MASK: c_uint = 1 << 8;
    const Z_PIXMAP: c_int = 2;
    const EXPOSURE_MASK: c_long = 1 << 1;
    const KEY_PRESS_MASK: c_long = 1 << 0;
    const BUTTON_PRESS_MASK: c_long = 1 << 2;
    const BUTTON_RELEASE_MASK: c_long = 1 << 3;
    const POINTER_MOTION_MASK: c_long = 1 << 6;
    const STRUCTURE_NOTIFY_MASK: c_long = 1 << 17;

    #[repr(C)]
    struct ConfigureEvent {
        kind: c_int,
        serial: c_ulong,
        send_event: c_int,
        display: *mut c_void,
        event: c_ulong,
        window: c_ulong,
        x: c_int,
        y: c_int,
        width: c_int,
        height: c_int,
        border: c_int,
        above: c_ulong,
        override_redirect: c_int,
    }

    #[repr(C)]
    struct ButtonEvent {
        kind: c_int,
        serial: c_ulong,
        send_event: c_int,
        display: *mut c_void,
        window: c_ulong,
        root: c_ulong,
        subwindow: c_ulong,
        time: c_ulong,
        x: c_int,
        y: c_int,
        x_root: c_int,
        y_root: c_int,
        state: c_uint,
        button: c_uint,
        same_screen: c_int,
    }

    #[repr(C)]
    struct ClientMessage {
        kind: c_int,
        serial: c_ulong,
        send_event: c_int,
        display: *mut c_void,
        window: c_ulong,
        message_type: c_ulong,
        format: c_int,
        data: [c_long; 5],
    }

    pub fn init_text() {}

    pub fn install() -> Result<(), String> {
        Err("install is available on Windows only".to_string())
    }

    pub fn uninstall() -> Result<(), String> {
        Err("uninstall is available on Windows only".to_string())
    }

    pub struct Platform {
        display: *mut c_void,
        window: c_ulong,
        gc: *mut c_void,
        visual: *mut c_void,
        close_atom: c_ulong,
        canvas: Canvas,
        screen: c_int,
        win_x: i32,
        win_y: i32,
        drag: Option<(i32, i32, i32, i32)>,
        restore: Option<(i32, i32, u32, u32)>,
        image: *mut c_void,
        image_w: usize,
        image_h: usize,
        pixels_bgrx: Vec<u8>,
    }

    impl Platform {
        pub fn new(title: &str, width: u32, height: u32) -> Result<Self, String> {
            unsafe {
                let display = XOpenDisplay(ptr::null());
                if display.is_null() {
                    return Err("X display is unavailable".to_string());
                }
                let screen = XDefaultScreen(display);
                let root = XDefaultRootWindow(display);
                let start_x = (XDisplayWidth(display, screen) - width as i32) / 2;
                let start_y = (XDisplayHeight(display, screen) - height as i32) / 2;
                let window = XCreateSimpleWindow(
                    display,
                    root,
                    start_x,
                    start_y,
                    width,
                    height,
                    1,
                    0,
                    0x0008_1020,
                );
                if window == 0 {
                    XCloseDisplay(display);
                    return Err("window creation failed".to_string());
                }
                let name = std::ffi::CString::new(title).unwrap_or_default();
                XStoreName(display, window, name.as_ptr());
                XSelectInput(
                    display,
                    window,
                    EXPOSURE_MASK
                        | KEY_PRESS_MASK
                        | BUTTON_PRESS_MASK
                        | BUTTON_RELEASE_MASK
                        | POINTER_MOTION_MASK
                        | STRUCTURE_NOTIFY_MASK,
                );
                let gc = XCreateGC(display, window, 0, ptr::null_mut());
                let close_atom = XInternAtom(display, c"WM_DELETE_WINDOW".as_ptr(), 0);
                XSetWMProtocols(display, window, &close_atom, 1);
                let motif = XInternAtom(display, c"_MOTIF_WM_HINTS".as_ptr(), 0);
                let hints = [2 as c_ulong, 0, 0, 0, 0];
                XChangeProperty(display, window, motif, motif, 32, 0, hints.as_ptr(), 5);
                XMapWindow(display, window);
                XFlush(display);
                Ok(Self {
                    display,
                    window,
                    gc,
                    visual: XDefaultVisual(display, screen),
                    close_atom,
                    canvas: Canvas::new(width as usize, height as usize),
                    screen,
                    win_x: start_x,
                    win_y: start_y,
                    drag: None,
                    restore: None,
                    image: ptr::null_mut(),
                    image_w: 0,
                    image_h: 0,
                    pixels_bgrx: Vec::new(),
                })
            }
        }

        pub fn canvas(&self) -> &Canvas {
            &self.canvas
        }

        pub fn canvas_mut(&mut self) -> &mut Canvas {
            &mut self.canvas
        }

        pub fn next_event(&mut self) -> Option<Event> {
            loop {
                if unsafe { XPending(self.display) } == 0 {
                    let mut descriptor = PollFd {
                        fd: unsafe { XConnectionNumber(self.display) },
                        events: 1,
                        revents: 0,
                    };
                    unsafe {
                        poll(&mut descriptor, 1, 60);
                    }
                    if unsafe { XPending(self.display) } == 0 {
                        return Some(Event::Tick);
                    }
                }
                let mut buffer = [0u8; 192];
                unsafe { XNextEvent(self.display, buffer.as_mut_ptr()) };
                let kind = unsafe { *(buffer.as_ptr() as *const c_int) };
                match kind {
                    CONFIGURE_NOTIFY => {
                        let event: &ConfigureEvent = unsafe { &*buffer.as_ptr().cast() };
                        if event.width > 0 && event.height > 0 {
                            self.canvas
                                .resize(event.width as usize, event.height as usize);
                            return Some(Event::Resize(event.width as u32, event.height as u32));
                        }
                    }
                    EXPOSE => {
                        self.paint();
                    }
                    BUTTON_PRESS | BUTTON_RELEASE | MOTION_NOTIFY => {
                        let event: &ButtonEvent = unsafe { &*buffer.as_ptr().cast() };
                        let result = match kind {
                            BUTTON_PRESS => {
                                if event.y < TITLE_H
                                    && title_hit(self.canvas.width as i32, event.x, event.y)
                                        .is_none()
                                {
                                    self.drag =
                                        Some((event.x_root, event.y_root, self.win_x, self.win_y));
                                }
                                Event::MouseDown(event.x, event.y)
                            }
                            BUTTON_RELEASE => {
                                self.drag = None;
                                Event::MouseUp(event.x, event.y)
                            }
                            _ => {
                                if let Some((start_x, start_y, origin_x, origin_y)) =
                                    self.drag.filter(|_| event.state & BUTTON1_MASK != 0)
                                {
                                    self.win_x = origin_x + event.x_root - start_x;
                                    self.win_y = origin_y + event.y_root - start_y;
                                    unsafe {
                                        XMoveWindow(
                                            self.display,
                                            self.window,
                                            self.win_x,
                                            self.win_y,
                                        );
                                    }
                                }
                                Event::MouseMove(event.x, event.y)
                            }
                        };
                        return Some(result);
                    }
                    LEAVE_NOTIFY => return Some(Event::MouseLeave),
                    KEY_PRESS => {
                        let mut text = [0i8; 16];
                        let mut keysym = 0 as c_ulong;
                        unsafe {
                            XLookupString(
                                buffer.as_ptr(),
                                text.as_mut_ptr(),
                                text.len() as c_int,
                                &mut keysym,
                                ptr::null_mut(),
                            );
                        }
                        let key = match keysym {
                            0xff51 => Key::Left,
                            0xff53 => Key::Right,
                            0xff52 => Key::Up,
                            0xff54 => Key::Down,
                            0xff0d | 0xff8d => Key::Enter,
                            0xff1b => Key::Escape,
                            0xff08 => Key::Backspace,
                            _ => Key::Other,
                        };
                        if key != Key::Other {
                            return Some(Event::Key(key));
                        }
                        let length = text.iter().take_while(|byte| **byte != 0).count();
                        let bytes = unsafe {
                            std::slice::from_raw_parts(text.as_ptr().cast::<u8>(), length)
                        };
                        if let Some(ch) = std::str::from_utf8(bytes)
                            .ok()
                            .and_then(|value| value.chars().next())
                        {
                            return Some(Event::Char(ch));
                        }
                    }
                    CLIENT_MESSAGE => {
                        let event: &ClientMessage = unsafe { &*buffer.as_ptr().cast() };
                        if event.data[0] as c_ulong == self.close_atom {
                            return Some(Event::Close);
                        }
                    }
                    _ => {}
                }
            }
        }

        fn destroy_image(&mut self) {
            if !self.image.is_null() {
                let head = self.image.cast::<XImageHead>();
                unsafe {
                    (*head).data = ptr::null_mut();
                    XDestroyImage(self.image);
                }
                self.image = ptr::null_mut();
                self.image_w = 0;
                self.image_h = 0;
            }
        }

        fn paint(&mut self) {
            let width = self.canvas.width;
            let height = self.canvas.height;
            let byte_len = width * height * 4;
            if self.pixels_bgrx.len() != byte_len {
                self.pixels_bgrx.resize(byte_len, 0);
            }
            {
                let source = &self.canvas.pixels;
                let target = &mut self.pixels_bgrx;
                for (index, pixel) in source.iter().enumerate() {
                    let offset = index * 4;
                    target[offset] = (pixel & 0xff) as u8;
                    target[offset + 1] = ((pixel >> 8) & 0xff) as u8;
                    target[offset + 2] = ((pixel >> 16) & 0xff) as u8;
                    target[offset + 3] = 0;
                }
            }
            let pixels = self.pixels_bgrx.as_mut_ptr().cast::<c_char>();
            unsafe {
                if self.image.is_null() || self.image_w != width || self.image_h != height {
                    self.destroy_image();
                    let image = XCreateImage(
                        self.display,
                        self.visual,
                        24,
                        Z_PIXMAP,
                        0,
                        pixels,
                        width as c_uint,
                        height as c_uint,
                        32,
                        (width * 4) as c_int,
                    );
                    if image.is_null() {
                        return;
                    }
                    self.image = image;
                    self.image_w = width;
                    self.image_h = height;
                }
                let head = self.image.cast::<XImageHead>();
                (*head).data = pixels;
                XPutImage(
                    self.display,
                    self.window,
                    self.gc,
                    self.image,
                    0,
                    0,
                    0,
                    0,
                    width as c_uint,
                    height as c_uint,
                );
                (*head).data = ptr::null_mut();
                XFlush(self.display);
            }
        }

        pub fn present(&mut self) {
            self.paint();
        }

        pub fn minimize(&mut self) {
            unsafe {
                XIconifyWindow(self.display, self.window, self.screen);
            }
        }

        pub fn toggle_maximize(&mut self) {
            unsafe {
                if let Some((x, y, width, height)) = self.restore.take() {
                    self.win_x = x;
                    self.win_y = y;
                    XMoveResizeWindow(self.display, self.window, x, y, width, height);
                } else {
                    self.restore = Some((
                        self.win_x,
                        self.win_y,
                        self.canvas.width as u32,
                        self.canvas.height as u32,
                    ));
                    self.win_x = 0;
                    self.win_y = 0;
                    XMoveResizeWindow(
                        self.display,
                        self.window,
                        0,
                        0,
                        XDisplayWidth(self.display, self.screen) as u32,
                        XDisplayHeight(self.display, self.screen) as u32,
                    );
                }
            }
        }

        pub fn shutdown(&mut self) {
            if self.display.is_null() {
                return;
            }
            self.destroy_image();
            unsafe {
                XDestroyWindow(self.display, self.window);
                XFreeGC(self.display, self.gc);
                XCloseDisplay(self.display);
            }
            self.display = ptr::null_mut();
            self.window = 0;
            self.gc = ptr::null_mut();
        }
    }

    impl Drop for Platform {
        fn drop(&mut self) {
            self.shutdown();
        }
    }
}

#[cfg(target_os = "linux")]
pub use x11::{init_text, install, uninstall, Platform};
