use std::fs;
use std::path::Path;
use std::sync::OnceLock;

pub type TextRenderFn = fn(&mut Canvas, &str, i32, i32, u32, u32);

pub static TEXT_RENDERER: OnceLock<TextRenderFn> = OnceLock::new();
pub static TEXT_MEASURE: OnceLock<fn(&str, u32) -> i32> = OnceLock::new();

pub const BG_TOP: u32 = 0xff060d1a;
pub const BG_BOTTOM: u32 = 0xff0b1a33;
pub const PANEL: u32 = 0xff0d1a2c;
pub const PANEL_ALT: u32 = 0xff11223b;
pub const BORDER: u32 = 0xff1c3657;
pub const TEXT: u32 = 0xffe8f1ff;
pub const MUTED: u32 = 0xff7087a5;
pub const BLUE: u32 = 0xff3d8dff;
pub const CYAN: u32 = 0xff36d4ff;

pub fn rgba(red: u8, green: u8, blue: u8, alpha: u8) -> u32 {
    ((alpha as u32) << 24) | ((red as u32) << 16) | ((green as u32) << 8) | blue as u32
}

// Source-over against an opaque canvas keeps glow layers from darkening the panel.
fn blend(dst: u32, src: u32) -> u32 {
    let alpha = (src >> 24) & 0xff;
    if alpha == 0xff {
        return src;
    }
    if alpha == 0 {
        return dst;
    }
    let inverse = 0xff - alpha;
    let red = (((src >> 16) & 0xff) * alpha + ((dst >> 16) & 0xff) * inverse) / 0xff;
    let green = (((src >> 8) & 0xff) * alpha + ((dst >> 8) & 0xff) * inverse) / 0xff;
    let blue = ((src & 0xff) * alpha + (dst & 0xff) * inverse) / 0xff;
    0xff000000 | (red << 16) | (green << 8) | blue
}

pub struct Canvas {
    pub width: usize,
    pub height: usize,
    pub pixels: Vec<u32>,
}

impl Canvas {
    pub fn new(width: usize, height: usize) -> Self {
        let width = width.max(1);
        let height = height.max(1);
        Self {
            width,
            height,
            pixels: vec![BG_TOP; width * height],
        }
    }

    pub fn resize(&mut self, width: usize, height: usize) {
        let width = width.max(1);
        let height = height.max(1);
        if width != self.width || height != self.height {
            self.width = width;
            self.height = height;
            self.pixels.resize(width * height, BG_TOP);
        }
    }

    fn put(&mut self, x: i32, y: i32, color: u32) {
        if x < 0 || y < 0 || x >= self.width as i32 || y >= self.height as i32 {
            return;
        }
        let index = y as usize * self.width + x as usize;
        self.pixels[index] = blend(self.pixels[index], color);
    }

    pub fn gradient(&mut self, x: i32, y: i32, width: i32, height: i32, top: u32, bottom: u32) {
        for row in y..y + height {
            if row < 0 || row >= self.height as i32 {
                continue;
            }
            let ratio = if height <= 1 {
                0.0
            } else {
                (row - y) as f32 / (height - 1) as f32
            };
            let color = mix(top, bottom, ratio);
            for col in x..x + width {
                self.put(col, row, color);
            }
        }
    }

    pub fn rect(&mut self, x: i32, y: i32, width: i32, height: i32, color: u32) {
        for row in y..y + height {
            for col in x..x + width {
                self.put(col, row, color);
            }
        }
    }

    pub fn round_rect(&mut self, x: i32, y: i32, width: i32, height: i32, radius: i32, color: u32) {
        let radius = radius.min(width / 2).min(height / 2).max(0);
        let inner_top = y + radius;
        let inner_bottom = y + height - radius;
        for row in y..y + height {
            let span = if row < inner_top {
                let dy = inner_top - row;
                radius - ((radius * radius - dy * dy).max(0) as f64).sqrt() as i32
            } else if row >= inner_bottom {
                let dy = row - inner_bottom + 1;
                radius - ((radius * radius - dy * dy).max(0) as f64).sqrt() as i32
            } else {
                0
            };
            self.rect(x + span, row, width - 2 * span, 1, color);
        }
    }

    pub fn ring(&mut self, cx: i32, cy: i32, rx: i32, ry: i32, thickness: i32, color: u32) {
        let rx = rx.max(1);
        let ry = ry.max(1);
        let outer = (thickness as f64) / 2.0;
        for y in cy - ry - thickness..=cy + ry + thickness {
            for x in cx - rx - thickness..=cx + rx + thickness {
                let dx = (x - cx) as f64 / rx as f64;
                let dy = (y - cy) as f64 / ry as f64;
                let distance = (dx * dx + dy * dy).sqrt();
                let edge = 1.0 - outer / rx.min(ry) as f64;
                if distance <= 1.0 && distance >= edge {
                    self.put(x, y, color);
                }
            }
        }
    }

    pub fn line(&mut self, x0: i32, y0: i32, x1: i32, y1: i32, thickness: i32, color: u32) {
        let dx = (x1 - x0).abs();
        let dy = -(y1 - y0).abs();
        let sx = if x0 < x1 { 1 } else { -1 };
        let sy = if y0 < y1 { 1 } else { -1 };
        let mut error = dx + dy;
        let mut x = x0;
        let mut y = y0;
        let radius = thickness / 2;
        loop {
            self.disk(x, y, radius, color);
            if x == x1 && y == y1 {
                break;
            }
            let twice = 2 * error;
            if twice >= dy {
                if x == x1 {
                    break;
                }
                error += dy;
                x += sx;
            }
            if twice <= dx {
                if y == y1 {
                    break;
                }
                error += dx;
                y += sy;
            }
        }
    }

    fn disk(&mut self, cx: i32, cy: i32, radius: i32, color: u32) {
        if radius <= 0 {
            self.put(cx, cy, color);
            return;
        }
        for y in cy - radius..=cy + radius {
            for x in cx - radius..=cx + radius {
                let dx = x - cx;
                let dy = y - cy;
                if dx * dx + dy * dy <= radius * radius {
                    self.put(x, y, color);
                }
            }
        }
    }

    pub fn ellipse(&mut self, cx: i32, cy: i32, rx: i32, ry: i32, color: u32) {
        let rx = rx.max(1);
        let ry = ry.max(1);
        for y in cy - ry..=cy + ry {
            for x in cx - rx..=cx + rx {
                let dx = (x - cx) as f64 / rx as f64;
                let dy = (y - cy) as f64 / ry as f64;
                if dx * dx + dy * dy <= 1.0 {
                    self.put(x, y, color);
                }
            }
        }
    }

    pub fn text_width(text: &str, scale: u32) -> i32 {
        if let Some(measure) = TEXT_MEASURE.get() {
            return measure(text, scale);
        }
        let mut total = 0;
        for ch in text.chars() {
            total += glyph(ch).map_or(4, |item| item.advance) as i32;
        }
        total * scale as i32 - scale as i32
    }

    pub fn fit_text(
        &mut self,
        text: &str,
        x: i32,
        y: i32,
        max_width: i32,
        scale: u32,
        color: u32,
    ) -> i32 {
        let mut fitted = String::new();
        for ch in text.chars() {
            let next = format!("{fitted}{ch}");
            if Self::text_width(&next, scale) + Self::text_width("..", scale) > max_width {
                fitted.push_str("..");
                break;
            }
            fitted.push(ch);
        }
        let width = Self::text_width(&fitted, scale);
        self.text(&fitted, x, y, scale, color);
        width
    }

    pub fn text(&mut self, text: &str, x: i32, y: i32, scale: u32, color: u32) {
        if let Some(render) = TEXT_RENDERER.get() {
            render(self, text, x, y, scale, color);
            return;
        }
        let mut cursor = x;
        for ch in text.chars() {
            let Some(item) = glyph(ch) else {
                cursor += 4 * scale as i32;
                continue;
            };
            if ch == ' ' {
                cursor += item.advance as i32 * scale as i32;
                continue;
            }
            if ch == '\u{2022}' {
                self.ellipse(
                    cursor + 3 * scale as i32,
                    y + 5 * scale as i32,
                    scale as i32,
                    scale as i32,
                    color,
                );
                cursor += item.advance as i32 * scale as i32;
                continue;
            }
            let thickness = scale.saturating_sub(1).max(1) as i32;
            for &(x0, y0, x1, y1) in item.segs {
                self.line(
                    cursor + x0 as i32 * scale as i32,
                    y + y0 as i32 * scale as i32,
                    cursor + x1 as i32 * scale as i32,
                    y + y1 as i32 * scale as i32,
                    thickness,
                    color,
                );
            }
            cursor += item.advance as i32 * scale as i32;
        }
    }

    pub fn save_png(&self, path: &Path) -> Result<(), std::io::Error> {
        let mut raw = Vec::with_capacity(self.height * (self.width * 3 + 1));
        for row in 0..self.height {
            raw.push(0);
            for col in 0..self.width {
                let pixel = self.pixels[row * self.width + col];
                raw.push(((pixel >> 16) & 0xff) as u8);
                raw.push(((pixel >> 8) & 0xff) as u8);
                raw.push((pixel & 0xff) as u8);
            }
        }
        let mut compressed = vec![0x78, 0x01];
        for (index, chunk) in raw.chunks(0xffff).enumerate() {
            let last = (index + 1) * 0xffff >= raw.len();
            compressed.push(if last { 1 } else { 0 });
            let size = chunk.len() as u16;
            compressed.extend_from_slice(&size.to_le_bytes());
            compressed.extend_from_slice(&(!size).to_le_bytes());
            compressed.extend_from_slice(chunk);
        }
        let mut adler = (1u32, 0u32);
        for byte in raw.iter().copied().enumerate() {
            adler.0 = (adler.0 + byte.1 as u32) % 65521;
            adler.1 = (adler.1 + adler.0) % 65521;
        }
        compressed.extend_from_slice(&((adler.1 << 16) | adler.0).to_be_bytes());

        let mut png = Vec::new();
        png.extend_from_slice(&[137, 80, 78, 71, 13, 10, 26, 10]);
        let mut header = Vec::new();
        header.extend_from_slice(&(self.width as u32).to_be_bytes());
        header.extend_from_slice(&(self.height as u32).to_be_bytes());
        header.extend_from_slice(&[8, 2, 0, 0, 0]);
        push_chunk(&mut png, b"IHDR", &header);
        push_chunk(&mut png, b"IDAT", &compressed);
        push_chunk(&mut png, b"IEND", &[]);
        fs::write(path, png)
    }
}

pub fn write_icon(path: &Path) -> Result<(), std::io::Error> {
    let mut bitmap = Canvas::new(32, 32);
    bitmap.round_rect(0, 0, 32, 32, 7, BLUE);
    bitmap.line(8, 17, 13, 22, 3, TEXT);
    bitmap.line(13, 22, 24, 10, 3, TEXT);

    let mut image = Vec::with_capacity(40 + 32 * 32 * 4 + 128);
    image.extend_from_slice(&40u32.to_le_bytes());
    image.extend_from_slice(&32i32.to_le_bytes());
    image.extend_from_slice(&64i32.to_le_bytes());
    image.extend_from_slice(&1u16.to_le_bytes());
    image.extend_from_slice(&32u16.to_le_bytes());
    image.extend_from_slice(&0u32.to_le_bytes());
    image.extend_from_slice(&0u32.to_le_bytes());
    image.extend_from_slice(&0i32.to_le_bytes());
    image.extend_from_slice(&0i32.to_le_bytes());
    image.extend_from_slice(&0u32.to_le_bytes());
    image.extend_from_slice(&0u32.to_le_bytes());
    for row in (0..32).rev() {
        for col in 0..32 {
            let pixel = bitmap.pixels[row * 32 + col];
            image.push((pixel & 0xff) as u8);
            image.push(((pixel >> 8) & 0xff) as u8);
            image.push(((pixel >> 16) & 0xff) as u8);
            image.push(0xff);
        }
    }
    image.extend_from_slice(&[0u8; 128]);

    let mut icon = Vec::with_capacity(22 + image.len());
    icon.extend_from_slice(&0u16.to_le_bytes());
    icon.extend_from_slice(&1u16.to_le_bytes());
    icon.extend_from_slice(&1u16.to_le_bytes());
    icon.push(32);
    icon.push(32);
    icon.push(0);
    icon.push(0);
    icon.extend_from_slice(&1u16.to_le_bytes());
    icon.extend_from_slice(&32u16.to_le_bytes());
    icon.extend_from_slice(&(image.len() as u32).to_le_bytes());
    icon.extend_from_slice(&22u32.to_le_bytes());
    icon.extend_from_slice(&image);
    fs::write(path, icon)
}

fn push_chunk(output: &mut Vec<u8>, kind: &[u8; 4], data: &[u8]) {
    output.extend_from_slice(&(data.len() as u32).to_be_bytes());
    output.extend_from_slice(kind);
    output.extend_from_slice(data);
    let mut crc_input = Vec::with_capacity(4 + data.len());
    crc_input.extend_from_slice(kind);
    crc_input.extend_from_slice(data);
    output.extend_from_slice(&crc32(&crc_input).to_be_bytes());
}

fn crc32(bytes: &[u8]) -> u32 {
    let mut crc = 0xffff_ffffu32;
    for byte in bytes {
        crc ^= *byte as u32;
        for _ in 0..8 {
            crc = if crc & 1 != 0 {
                (crc >> 1) ^ 0xedb8_8320
            } else {
                crc >> 1
            };
        }
    }
    !crc
}

fn mix(top: u32, bottom: u32, ratio: f32) -> u32 {
    let blend_channel = |shift: u32| {
        let a = ((top >> shift) & 0xff) as f32;
        let b = ((bottom >> shift) & 0xff) as f32;
        (a + (b - a) * ratio) as u32
    };
    0xff000000 | (blend_channel(16) << 16) | (blend_channel(8) << 8) | blend_channel(0)
}

struct Glyph {
    segs: &'static [(u8, u8, u8, u8)],
    advance: u8,
}

fn glyph(ch: char) -> Option<Glyph> {
    let advance = match ch {
        'm' | 'w' | 'M' | 'W' => 9,
        'N' | 'Z' => 8,
        'A'..='Z' => 7,
        'f' | 'j' | 'r' | 't' => 4,
        'i' | 'l' => 3,
        'a'..='z' => 6,
        '0'..='9' => 6,
        ' ' => 3,
        '.' | ',' | ':' | ';' | '\'' => 3,
        _ => 6,
    };
    let segs: &'static [(u8, u8, u8, u8)] = match ch {
        'A' => &[(0, 7, 3, 0), (3, 0, 6, 7), (1, 4, 5, 4)],
        'B' => &[
            (0, 0, 0, 7),
            (0, 0, 4, 0),
            (4, 0, 6, 2),
            (6, 2, 4, 3),
            (4, 3, 0, 3),
            (4, 3, 6, 5),
            (6, 5, 4, 7),
            (4, 7, 0, 7),
        ],
        'C' => &[
            (6, 1, 4, 0),
            (4, 0, 2, 0),
            (2, 0, 0, 2),
            (0, 2, 0, 5),
            (0, 5, 2, 7),
            (2, 7, 4, 7),
            (4, 7, 6, 6),
        ],
        'D' => &[
            (0, 0, 4, 0),
            (4, 0, 6, 2),
            (6, 2, 6, 5),
            (6, 5, 4, 7),
            (4, 7, 0, 7),
            (0, 7, 0, 0),
        ],
        'E' => &[(6, 0, 0, 0), (0, 0, 0, 7), (0, 7, 6, 7), (0, 4, 5, 4)],
        'F' => &[(0, 7, 0, 0), (0, 0, 6, 0), (0, 4, 5, 4)],
        'G' => &[
            (6, 1, 4, 0),
            (4, 0, 2, 0),
            (2, 0, 0, 2),
            (0, 2, 0, 5),
            (0, 5, 2, 7),
            (2, 7, 4, 7),
            (4, 7, 6, 4),
            (6, 4, 4, 4),
        ],
        'H' => &[(0, 0, 0, 7), (6, 0, 6, 7), (0, 4, 6, 4)],
        'I' => &[(1, 0, 5, 0), (3, 0, 3, 7), (1, 7, 5, 7)],
        'J' => &[(5, 0, 5, 5), (5, 5, 4, 7), (4, 7, 2, 7), (2, 7, 0, 5)],
        'K' => &[(0, 0, 0, 7), (6, 0, 0, 4), (0, 4, 6, 7)],
        'L' => &[(0, 0, 0, 7), (0, 7, 6, 7)],
        'M' => &[(0, 7, 0, 0), (0, 0, 4, 4), (4, 4, 8, 0), (8, 0, 8, 7)],
        'N' => &[(0, 7, 0, 0), (0, 0, 7, 7), (7, 7, 7, 0)],
        'O' => &[
            (2, 0, 5, 0),
            (5, 0, 7, 2),
            (7, 2, 7, 5),
            (7, 5, 5, 7),
            (5, 7, 2, 7),
            (2, 7, 0, 5),
            (0, 5, 0, 2),
            (0, 2, 2, 0),
        ],
        'P' => &[
            (0, 7, 0, 0),
            (0, 0, 4, 0),
            (4, 0, 6, 2),
            (6, 2, 4, 4),
            (4, 4, 0, 4),
        ],
        'Q' => &[
            (2, 0, 5, 0),
            (5, 0, 7, 2),
            (7, 2, 7, 5),
            (7, 5, 5, 7),
            (5, 7, 2, 7),
            (2, 7, 0, 5),
            (0, 5, 0, 2),
            (0, 2, 2, 0),
            (4, 4, 7, 7),
        ],
        'R' => &[
            (0, 7, 0, 0),
            (0, 0, 4, 0),
            (4, 0, 6, 2),
            (6, 2, 4, 4),
            (4, 4, 0, 4),
            (4, 4, 7, 7),
        ],
        'S' => &[
            (6, 1, 4, 0),
            (4, 0, 2, 0),
            (2, 0, 0, 2),
            (0, 2, 3, 4),
            (3, 4, 6, 5),
            (6, 5, 6, 6),
            (6, 6, 4, 7),
            (4, 7, 2, 7),
            (2, 7, 0, 6),
        ],
        'T' => &[(0, 0, 7, 0), (4, 0, 4, 7)],
        'U' => &[
            (0, 0, 0, 5),
            (0, 5, 2, 7),
            (2, 7, 5, 7),
            (5, 7, 7, 5),
            (7, 5, 7, 0),
        ],
        'V' => &[(0, 0, 4, 7), (4, 7, 8, 0)],
        'W' => &[(0, 0, 1, 7), (1, 7, 4, 3), (4, 3, 7, 7), (7, 7, 8, 0)],
        'X' => &[(0, 0, 7, 7), (7, 0, 0, 7)],
        'Y' => &[(0, 0, 4, 4), (8, 0, 4, 4), (4, 4, 4, 7)],
        'Z' => &[(0, 0, 7, 0), (7, 0, 0, 7), (0, 7, 7, 7)],
        '0' => &[
            (2, 0, 5, 0),
            (5, 0, 7, 2),
            (7, 2, 7, 5),
            (7, 5, 5, 7),
            (5, 7, 2, 7),
            (2, 7, 0, 5),
            (0, 5, 0, 2),
            (0, 2, 2, 0),
            (1, 6, 6, 1),
        ],
        '1' => &[(2, 2, 4, 0), (4, 0, 4, 7), (1, 7, 7, 7)],
        '2' => &[
            (0, 2, 2, 0),
            (2, 0, 5, 0),
            (5, 0, 7, 2),
            (7, 2, 7, 3),
            (7, 3, 0, 7),
            (0, 7, 7, 7),
        ],
        '3' => &[
            (0, 0, 6, 0),
            (6, 0, 7, 2),
            (7, 2, 5, 4),
            (5, 4, 2, 4),
            (2, 4, 7, 5),
            (7, 5, 6, 7),
            (6, 7, 0, 7),
        ],
        '4' => &[(5, 7, 5, 0), (5, 0, 0, 5), (0, 5, 7, 5)],
        '5' => &[
            (7, 0, 1, 0),
            (1, 0, 0, 4),
            (0, 4, 5, 4),
            (5, 4, 7, 6),
            (7, 6, 5, 7),
            (5, 7, 0, 7),
        ],
        '6' => &[
            (7, 1, 5, 0),
            (5, 0, 2, 0),
            (2, 0, 0, 3),
            (0, 3, 0, 6),
            (0, 6, 2, 7),
            (2, 7, 5, 7),
            (5, 7, 7, 5),
            (7, 5, 7, 3),
            (7, 3, 5, 4),
            (5, 4, 2, 4),
            (2, 4, 0, 5),
        ],
        '7' => &[(0, 0, 7, 0), (7, 0, 3, 7)],
        '8' => &[
            (2, 0, 5, 0),
            (5, 0, 7, 2),
            (7, 2, 7, 3),
            (7, 3, 5, 4),
            (5, 4, 2, 4),
            (2, 4, 0, 3),
            (0, 3, 0, 2),
            (0, 2, 2, 0),
            (2, 4, 0, 5),
            (0, 5, 0, 6),
            (0, 6, 2, 7),
            (2, 7, 5, 7),
            (5, 7, 7, 5),
            (7, 5, 7, 4),
            (7, 4, 5, 4),
        ],
        '9' => &[
            (7, 3, 5, 4),
            (5, 4, 2, 4),
            (2, 4, 0, 3),
            (0, 3, 0, 2),
            (0, 2, 2, 0),
            (2, 0, 5, 0),
            (5, 0, 7, 2),
            (7, 2, 7, 5),
            (7, 5, 5, 7),
            (5, 7, 2, 7),
            (2, 7, 0, 5),
        ],
        'a' => &[
            (6, 3, 1, 3),
            (1, 3, 0, 5),
            (0, 5, 1, 7),
            (1, 7, 6, 7),
            (6, 7, 6, 3),
        ],
        'b' => &[
            (0, 0, 0, 9),
            (0, 3, 4, 3),
            (4, 3, 6, 4),
            (6, 4, 6, 6),
            (6, 6, 4, 7),
            (4, 7, 0, 7),
        ],
        'c' => &[
            (6, 4, 4, 3),
            (4, 3, 1, 3),
            (1, 3, 0, 4),
            (0, 4, 0, 6),
            (0, 6, 1, 7),
            (1, 7, 4, 7),
            (4, 7, 6, 6),
        ],
        'd' => &[
            (6, 0, 6, 9),
            (6, 3, 2, 3),
            (2, 3, 0, 4),
            (0, 4, 0, 6),
            (0, 6, 2, 7),
            (2, 7, 6, 7),
        ],
        'e' => &[
            (0, 5, 6, 5),
            (6, 5, 6, 6),
            (6, 6, 4, 7),
            (4, 7, 1, 7),
            (1, 7, 0, 6),
            (0, 6, 0, 5),
            (0, 5, 1, 3),
            (1, 3, 4, 3),
            (4, 3, 6, 5),
        ],
        'f' => &[(3, 0, 1, 0), (1, 0, 0, 1), (0, 1, 0, 8), (0, 3, 3, 3)],
        'g' => &[
            (6, 3, 2, 3),
            (2, 3, 0, 4),
            (0, 4, 0, 6),
            (0, 6, 2, 7),
            (2, 7, 6, 7),
            (6, 7, 6, 9),
            (6, 9, 4, 10),
            (4, 10, 1, 9),
        ],
        'h' => &[(0, 0, 0, 7), (0, 4, 4, 4), (4, 4, 6, 5), (6, 5, 6, 7)],
        'i' => &[(1, 2, 2, 2), (1, 3, 1, 7)],
        'j' => &[(2, 2, 3, 2), (2, 3, 2, 7), (2, 7, 1, 9)],
        'k' => &[(0, 0, 0, 7), (6, 3, 0, 5), (0, 5, 6, 7)],
        'l' => &[(1, 0, 1, 7)],
        'm' => &[
            (0, 3, 0, 7),
            (0, 3, 2, 5),
            (2, 5, 4, 3),
            (4, 3, 4, 7),
            (4, 3, 6, 5),
            (6, 5, 8, 3),
            (8, 3, 8, 7),
        ],
        'n' => &[(0, 3, 0, 7), (0, 3, 4, 3), (4, 3, 6, 4), (6, 4, 6, 7)],
        'o' => &[
            (1, 3, 5, 3),
            (5, 3, 6, 4),
            (6, 4, 6, 6),
            (6, 6, 5, 7),
            (5, 7, 1, 7),
            (1, 7, 0, 6),
            (0, 6, 0, 4),
            (0, 4, 1, 3),
        ],
        'p' => &[
            (0, 3, 0, 10),
            (0, 3, 4, 3),
            (4, 3, 6, 4),
            (6, 4, 6, 6),
            (6, 6, 4, 7),
            (4, 7, 0, 7),
        ],
        'q' => &[
            (6, 3, 6, 10),
            (6, 3, 2, 3),
            (2, 3, 0, 4),
            (0, 4, 0, 6),
            (0, 6, 2, 7),
            (2, 7, 6, 7),
        ],
        'r' => &[(0, 3, 0, 7), (0, 3, 3, 3), (3, 3, 4, 4)],
        's' => &[
            (6, 4, 4, 3),
            (4, 3, 1, 3),
            (1, 3, 0, 4),
            (0, 4, 3, 5),
            (3, 5, 6, 5),
            (6, 5, 6, 6),
            (6, 6, 4, 7),
            (4, 7, 1, 7),
            (1, 7, 0, 6),
        ],
        't' => &[(1, 0, 1, 7), (1, 7, 2, 8), (0, 3, 3, 3)],
        'u' => &[
            (0, 3, 0, 6),
            (0, 6, 2, 7),
            (2, 7, 5, 7),
            (5, 7, 6, 6),
            (6, 6, 6, 3),
        ],
        'v' => &[(0, 3, 3, 7), (3, 7, 6, 3)],
        'w' => &[(0, 3, 1, 7), (1, 7, 4, 4), (4, 4, 7, 7), (7, 7, 8, 3)],
        'x' => &[(0, 3, 6, 7), (6, 3, 0, 7)],
        'y' => &[(0, 3, 2, 7), (2, 7, 5, 3), (5, 3, 5, 8), (5, 8, 3, 10)],
        'z' => &[(0, 3, 6, 3), (6, 3, 0, 7), (0, 7, 6, 7)],
        '.' => &[(3, 7, 4, 7)],
        ',' => &[(4, 7, 3, 9)],
        ':' => &[(3, 2, 4, 2), (3, 6, 4, 6)],
        ';' => &[(3, 2, 4, 2), (4, 6, 3, 9)],
        '-' => &[(1, 5, 5, 5)],
        '_' => &[(0, 10, 7, 10)],
        '/' => &[(7, 0, 0, 10)],
        '\\' => &[(0, 0, 7, 10)],
        '+' => &[(3, 2, 3, 6), (1, 4, 5, 4)],
        '(' => &[(5, 0, 3, 2), (3, 2, 3, 6), (3, 6, 5, 8)],
        ')' => &[(2, 0, 4, 2), (4, 2, 4, 6), (4, 6, 2, 8)],
        '[' => &[(5, 0, 3, 0), (3, 0, 3, 8), (3, 8, 5, 8)],
        ']' => &[(2, 0, 4, 0), (4, 0, 4, 8), (4, 8, 2, 8)],
        '<' => &[(6, 1, 1, 5), (1, 5, 6, 9)],
        '>' => &[(1, 1, 6, 5), (6, 5, 1, 9)],
        '=' => &[(1, 3, 6, 3), (1, 6, 6, 6)],
        '!' => &[(3, 0, 3, 6), (3, 8, 4, 8)],
        '?' => &[
            (1, 1, 4, 0),
            (4, 0, 6, 2),
            (6, 2, 3, 4),
            (3, 4, 3, 6),
            (3, 8, 4, 8),
        ],
        '\'' => &[(3, 1, 3, 3)],
        '"' => &[(2, 1, 2, 3), (5, 1, 5, 3)],
        '#' => &[(2, 0, 1, 8), (5, 0, 4, 8), (0, 3, 7, 3), (0, 6, 7, 6)],
        '%' => &[
            (6, 0, 1, 8),
            (1, 1, 2, 0),
            (2, 0, 5, 0),
            (5, 0, 6, 1),
            (6, 1, 5, 2),
            (5, 2, 2, 2),
            (2, 2, 1, 3),
            (1, 3, 2, 4),
        ],
        '&' => &[
            (7, 1, 1, 7),
            (1, 7, 6, 4),
            (6, 4, 4, 2),
            (4, 2, 2, 3),
            (2, 3, 6, 8),
        ],
        '*' => &[(3, 1, 3, 7), (0, 3, 6, 5), (6, 3, 0, 5)],
        '@' => &[
            (3, 3, 5, 2),
            (5, 2, 6, 4),
            (6, 4, 6, 6),
            (6, 6, 4, 7),
            (4, 7, 2, 6),
            (2, 6, 2, 4),
            (2, 4, 4, 3),
            (4, 3, 4, 5),
            (3, 5, 5, 5),
        ],
        '\u{b0}' => &[
            (3, 1, 4, 1),
            (4, 1, 5, 2),
            (5, 2, 5, 3),
            (5, 3, 4, 4),
            (4, 4, 3, 4),
            (3, 4, 2, 3),
            (2, 3, 2, 2),
            (2, 2, 3, 1),
        ],
        '\u{2022}' => &[(3, 5, 4, 5)],
        ' ' => &[],
        _ => return None,
    };
    Some(Glyph { segs, advance })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn primitives_text_and_png_are_consistent() {
        let mut canvas = Canvas::new(16, 16);
        canvas.rect(2, 2, 4, 4, 0xff112233);
        assert_eq!(canvas.pixels[2 * 16 + 2], 0xff112233);
        assert!(Canvas::text_width("Hi", 2) > Canvas::text_width("H", 2));
        canvas.fit_text("Long title", 0, 8, 20, 2, TEXT);
        let path = std::env::temp_dir().join("todoflow-canvas-test.png");
        canvas.save_png(&path).expect("png written");
        let bytes = fs::read(&path).expect("png read");
        assert_eq!(&bytes[..8], &[137, 80, 78, 71, 13, 10, 26, 10]);
        fs::remove_file(path).expect("png removed");
    }

    #[test]
    fn rounded_corners_inset_only_the_corner_rows() {
        let mut canvas = Canvas::new(20, 20);
        canvas.round_rect(0, 0, 20, 20, 5, 0xff112233);
        let row = |y: usize| -> usize {
            (0..20)
                .filter(|x| canvas.pixels[y * 20 + x] == 0xff112233)
                .count()
        };
        assert_eq!(row(0), 10);
        assert_eq!(row(5), 20);
        assert_eq!(row(19), 10);
    }

    #[test]
    fn icon_is_a_single_32_pixel_entry() {
        let path = std::env::temp_dir().join("todoflow-icon-test.ico");
        write_icon(&path).expect("icon written");
        let bytes = fs::read(&path).expect("icon read");
        assert_eq!(&bytes[..6], &[0, 0, 1, 0, 1, 0]);
        assert_eq!(bytes[6], 32);
        assert_eq!(bytes[7], 32);
        fs::remove_file(path).expect("icon removed");
    }
}
