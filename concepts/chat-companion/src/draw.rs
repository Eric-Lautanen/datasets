use std::fs;
use std::path::Path;
use std::sync::OnceLock;

pub type TextRenderFn = fn(&mut Canvas, &str, i32, i32, u32, u32);
/// Outlines filled together as one shape.
pub type Rings<'a> = &'a [&'a [(i32, i32)]];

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

// Source-over. Against an opaque canvas this keeps glow layers from darkening
// the panel; against a transparent or partly transparent pixel (the avatar
// sprite) it keeps the alpha so anti-aliased edges do not pick up a dark fringe.
fn blend(dst: u32, src: u32) -> u32 {
    let alpha = (src >> 24) & 0xff;
    if alpha == 0xff {
        return src;
    }
    if alpha == 0 {
        return dst;
    }
    let dst_alpha = (dst >> 24) & 0xff;
    if dst_alpha == 0 {
        return src;
    }
    if dst_alpha == 0xff {
        let inverse = 0xff - alpha;
        let red = (((src >> 16) & 0xff) * alpha + ((dst >> 16) & 0xff) * inverse) / 0xff;
        let green = (((src >> 8) & 0xff) * alpha + ((dst >> 8) & 0xff) * inverse) / 0xff;
        let blue = ((src & 0xff) * alpha + (dst & 0xff) * inverse) / 0xff;
        return 0xff000000 | (red << 16) | (green << 8) | blue;
    }
    // General case: both partly transparent.
    let weight = dst_alpha * (0xff - alpha) / 0xff;
    let out_alpha = alpha + weight;
    let mix = |shift: u32| {
        let s = (src >> shift) & 0xff;
        let d = (dst >> shift) & 0xff;
        (s * alpha + d * weight) / out_alpha.max(1)
    };
    (out_alpha << 24) | (mix(16) << 16) | (mix(8) << 8) | mix(0)
}

/// Half-open pixel rectangle.
#[derive(Clone, Copy, Debug)]
pub struct Region {
    pub x0: usize,
    pub y0: usize,
    pub x1: usize,
    pub y1: usize,
}

/// The source samples (and weights) feeding each destination pixel on one axis.
struct Axis {
    /// `(first source index, offset into weights, sample count)`.
    spans: Vec<(usize, usize, usize)>,
    weights: Vec<f32>,
}

impl Axis {
    fn pair(source: &Canvas, width: usize, height: usize) -> (Axis, Axis) {
        // Bilinear (tent weight) if either axis enlarges, else area average.
        let enlarging = width > source.width || height > source.height;
        (
            Axis::new(source.width, width, enlarging),
            Axis::new(source.height, height, enlarging),
        )
    }

    fn new(source: usize, target: usize, enlarging: bool) -> Axis {
        let step = source as f32 / target as f32;
        let half = step.max(1.0) * 0.5;
        let mut spans = Vec::with_capacity(target);
        let mut weights = Vec::new();
        for index in 0..target {
            let centre = (index as f32 + 0.5) * step;
            let (low, high) = (centre - half, centre + half);
            let end = (high.ceil() as usize).min(source);
            let offset = weights.len();
            let mut first = end;
            for s in low.floor().max(0.0) as usize..end {
                let weight = if enlarging {
                    1.0 - (s as f32 + 0.5 - centre).abs() / step.max(1.0)
                } else {
                    ((s + 1) as f32).min(high) - (s as f32).max(low)
                };
                if weight > 0.0 {
                    first = first.min(s);
                    weights.push(weight);
                }
            }
            spans.push((first, offset, weights.len() - offset));
        }
        Axis { spans, weights }
    }

    fn span(&self, index: usize) -> (usize, &[f32]) {
        let (first, offset, count) = self.spans[index];
        (first, &self.weights[offset..offset + count])
    }

    /// Destination indices that read any source index in `from..to`.
    fn touching(&self, from: usize, to: usize) -> std::ops::Range<usize> {
        let start = self.spans.partition_point(|s| s.0 + s.2 <= from);
        start..self.spans.partition_point(|s| s.0 < to)
    }
}

/// One premultiplied, weighted destination pixel; 0 when nothing is visible.
fn sample(source: &Canvas, (x0, wx): (usize, &[f32]), (y0, wy): (usize, &[f32])) -> u32 {
    if wx.is_empty() || wy.is_empty() {
        return 0;
    }
    let row = |j: usize| &source.pixels[(y0 + j) * source.width + x0..][..wx.len()];
    // Most of the sprite is empty or flat colour, where the average is the pixel itself.
    let first = row(0)[0];
    if (0..wy.len()).all(|j| row(j).iter().all(|&pixel| pixel == first)) {
        return if first >> 24 == 0 { 0 } else { first };
    }
    let (mut sum_a, mut sum_r, mut sum_g, mut sum_b, mut sum_w) = (0f32, 0f32, 0f32, 0f32, 0f32);
    for (j, &weight_y) in wy.iter().enumerate() {
        for (&pixel, &weight_x) in row(j).iter().zip(wx) {
            let weight = weight_x * weight_y;
            let a = (pixel >> 24) as f32 * weight;
            sum_a += a;
            sum_r += ((pixel >> 16) & 0xff) as f32 * a;
            sum_g += ((pixel >> 8) & 0xff) as f32 * a;
            sum_b += (pixel & 0xff) as f32 * a;
            sum_w += weight;
        }
    }
    if sum_w <= 0.0 || sum_a <= 0.0 {
        return 0;
    }
    let alpha = (sum_a / sum_w).round().min(255.0) as u32;
    if alpha == 0 {
        return 0;
    }
    let channel = |sum: f32| (sum / sum_a).round().min(255.0) as u32;
    (alpha << 24) | (channel(sum_r) << 16) | (channel(sum_g) << 8) | channel(sum_b)
}

#[derive(Clone)]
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
            self.rect(x, row, width, 1, mix(top, bottom, ratio));
        }
    }

    pub fn rect(&mut self, x: i32, y: i32, width: i32, height: i32, color: u32) {
        let (x0, x1) = (x.max(0), (x + width).min(self.width as i32));
        let (y0, y1) = (y.max(0), (y + height).min(self.height as i32));
        let alpha = color >> 24;
        if x0 >= x1 || y0 >= y1 || alpha == 0 {
            return;
        }
        for row in y0 as usize..y1 as usize {
            let start = row * self.width;
            let span = &mut self.pixels[start + x0 as usize..start + x1 as usize];
            if alpha == 0xff {
                span.fill(color);
            } else {
                for pixel in span {
                    *pixel = blend(*pixel, color);
                }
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

    /// Scales `source` into the destination rectangle. Shrinking uses an exact
    /// area average and growing uses bilinear sampling, both premultiplied, so
    /// the figure keeps clean edges at every stage size.
    pub fn blit_scaled(&mut self, source: &Canvas, x: i32, y: i32, width: i32, height: i32) {
        if width <= 0 || height <= 0 {
            return;
        }
        if width as usize == source.width && height as usize == source.height {
            let (left, right) = ((-x).max(0), width.min(self.width as i32 - x));
            let (top, bottom) = ((-y).max(0), height.min(self.height as i32 - y));
            if left >= right {
                return;
            }
            let count = (right - left) as usize;
            for row in top..bottom {
                let from = row as usize * source.width + left as usize;
                let to = (y + row) as usize * self.width + (x + left) as usize;
                let pixels = self.pixels[to..to + count].iter_mut();
                for (dst, &src) in pixels.zip(&source.pixels[from..from + count]) {
                    *dst = blend(*dst, src);
                }
            }
            return;
        }
        let (xs, ys) = Axis::pair(source, width as usize, height as usize);
        for row in 0..height {
            if y + row < 0 || y + row >= self.height as i32 {
                continue;
            }
            for col in 0..width {
                if x + col < 0 || x + col >= self.width as i32 {
                    continue;
                }
                let color = sample(source, xs.span(col as usize), ys.span(row as usize));
                self.put(x + col, y + row, color);
            }
        }
    }

    /// Treats the whole of `self` as a scaled copy of `source` and recomputes
    /// only the pixels that read from `region`.
    pub fn rescale_region(&mut self, source: &Canvas, region: Region) {
        let (xs, ys) = Axis::pair(source, self.width, self.height);
        let columns = xs.touching(region.x0, region.x1);
        for row in ys.touching(region.y0, region.y1) {
            for col in columns.clone() {
                self.pixels[row * self.width + col] = sample(source, xs.span(col), ys.span(row));
            }
        }
    }

    // Scanline fill: no rasterizer crate, so pairs of edge crossings are
    // joined row by row and painted with the canvas blend rule.
    pub fn polygon(&mut self, points: &[(i32, i32)], color: u32) {
        if points.len() < 3 {
            return;
        }
        let min_y = points.iter().map(|point| point.1).min().unwrap_or(0);
        let max_y = points.iter().map(|point| point.1).max().unwrap_or(0);
        for y in min_y..=max_y {
            let mut crossings = Vec::new();
            for index in 0..points.len() {
                let (x0, y0) = points[index];
                let (x1, y1) = points[(index + 1) % points.len()];
                if y0 == y1 {
                    continue;
                }
                if (y >= y0 && y < y1) || (y >= y1 && y < y0) {
                    let ratio = (y - y0) as f64 / (y1 - y0) as f64;
                    crossings.push(x0 as f64 + ratio * (x1 - x0) as f64);
                }
            }
            crossings.sort_by(|a, b| a.total_cmp(b));
            for pair in crossings.chunks(2) {
                if pair.len() == 2 {
                    let x0 = pair[0].round() as i32;
                    let x1 = pair[1].round() as i32;
                    self.rect(x0, y, (x1 - x0 + 1).max(1), 1, color);
                }
            }
        }
    }

    pub fn shaded_ellipse(&mut self, cx: i32, cy: i32, rx: i32, ry: i32, top: u32, bottom: u32) {
        let rx = rx.max(1);
        let ry = ry.max(1);
        for y in cy - ry..=cy + ry {
            let dy = (y - cy) as f64 / ry as f64;
            let half = (rx as f64 * (1.0 - dy * dy).max(0.0).sqrt()) as i32;
            let ratio = (y - (cy - ry)) as f32 / (2 * ry) as f32;
            self.rect(cx - half, y, half * 2 + 1, 1, mix(top, bottom, ratio));
        }
    }

    pub fn shaded_polygon(&mut self, points: &[(i32, i32)], top: u32, bottom: u32) {
        if points.len() < 3 {
            return;
        }
        let min_y = points.iter().map(|point| point.1).min().unwrap_or(0);
        let max_y = points.iter().map(|point| point.1).max().unwrap_or(0);
        let span = (max_y - min_y).max(1) as f32;
        for y in min_y..=max_y {
            let mut crossings = Vec::new();
            for index in 0..points.len() {
                let (x0, y0) = points[index];
                let (x1, y1) = points[(index + 1) % points.len()];
                if y0 == y1 {
                    continue;
                }
                if (y >= y0 && y < y1) || (y >= y1 && y < y0) {
                    let ratio = (y - y0) as f64 / (y1 - y0) as f64;
                    crossings.push(x0 as f64 + ratio * (x1 - x0) as f64);
                }
            }
            crossings.sort_by(|a, b| a.total_cmp(b));
            let color = mix(top, bottom, (y - min_y) as f32 / span);
            for pair in crossings.chunks(2) {
                if pair.len() == 2 {
                    let x0 = pair[0].round() as i32;
                    let x1 = pair[1].round() as i32;
                    self.rect(x0, y, (x1 - x0 + 1).max(1), 1, color);
                }
            }
        }
    }

    pub fn curve(
        &mut self,
        p0: (i32, i32),
        p1: (i32, i32),
        p2: (i32, i32),
        thickness: i32,
        color: u32,
    ) {
        let mut previous = p0;
        for step in 1..=16 {
            let t = step as f64 / 16.0;
            let u = 1.0 - t;
            let x = (u * u * p0.0 as f64 + 2.0 * u * t * p1.0 as f64 + t * t * p2.0 as f64).round()
                as i32;
            let y = (u * u * p0.1 as f64 + 2.0 * u * t * p1.1 as f64 + t * t * p2.1 as f64).round()
                as i32;
            self.line(previous.0, previous.1, x, y, thickness, color);
            previous = (x, y);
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

    /// Exact-coverage anti-aliased fill of a set of rings (outer rings wind one
    /// way, holes the other). Ring points are in shape space; `scale` maps them
    /// into this canvas and points sit at pixel centres, hence the +0.5.
    pub fn fill_rings(&mut self, rings: &[&[(i32, i32)]], scale: f32, color: u32) {
        let (mut min_x, mut min_y, mut max_x, mut max_y) = (f32::MAX, f32::MAX, f32::MIN, f32::MIN);
        for ring in rings {
            for &(px, py) in ring.iter() {
                let (fx, fy) = ((px as f32 + 0.5) * scale, (py as f32 + 0.5) * scale);
                min_x = min_x.min(fx);
                max_x = max_x.max(fx);
                min_y = min_y.min(fy);
                max_y = max_y.max(fy);
            }
        }
        if min_x > max_x {
            return;
        }
        let x0 = (min_x.floor() as i32 - 1).max(0);
        let y0 = (min_y.floor() as i32 - 1).max(0);
        let x1 = (max_x.ceil() as i32 + 1).min(self.width as i32 - 1);
        let y1 = (max_y.ceil() as i32 + 1).min(self.height as i32 - 1);
        if x1 < x0 || y1 < y0 {
            return;
        }
        let w = (x1 - x0 + 3) as usize;
        let h = (y1 - y0 + 1) as usize;
        let mut acc = vec![0f32; w * h + 2];
        for ring in rings {
            let n = ring.len();
            for i in 0..n {
                let (ax, ay) = ring[i];
                let (bx, by) = ring[(i + 1) % n];
                accumulate_edge(
                    &mut acc,
                    w,
                    h,
                    (
                        (ax as f32 + 0.5) * scale - x0 as f32,
                        (ay as f32 + 0.5) * scale - y0 as f32,
                    ),
                    (
                        (bx as f32 + 0.5) * scale - x0 as f32,
                        (by as f32 + 0.5) * scale - y0 as f32,
                    ),
                );
            }
        }
        let base_alpha = ((color >> 24) & 0xff) as f32;
        let rgb = color & 0x00ffffff;
        for row in 0..h {
            let mut sum = 0f32;
            for col in 0..w - 1 {
                sum += acc[row * w + col];
                let coverage = sum.abs().min(1.0);
                if coverage < 0.004 {
                    continue;
                }
                let alpha = (coverage * base_alpha).round() as u32;
                if alpha == 0 {
                    continue;
                }
                self.put(x0 + col as i32, y0 + row as i32, (alpha << 24) | rgb);
            }
        }
    }

    /// Composites a nested stack of layers (each mask inside the previous one,
    /// painted light to dark) in one pass. Painting them one by one would
    /// re-apply the edge coverage at every level and darken boundaries, so the
    /// colour is instead the exact coverage-weighted mix
    /// `c0*cov0 + sum((ci - c(i-1)) * covi)`.
    pub fn fill_stack(&mut self, layers: &[(Rings, u32)], scale: f32) {
        let Some((base, _)) = layers.first() else {
            return;
        };
        let (mut min_x, mut min_y, mut max_x, mut max_y) = (f32::MAX, f32::MAX, f32::MIN, f32::MIN);
        for ring in base.iter() {
            for &(px, py) in ring.iter() {
                let (fx, fy) = ((px as f32 + 0.5) * scale, (py as f32 + 0.5) * scale);
                min_x = min_x.min(fx);
                max_x = max_x.max(fx);
                min_y = min_y.min(fy);
                max_y = max_y.max(fy);
            }
        }
        if min_x > max_x {
            return;
        }
        let x0 = (min_x.floor() as i32 - 1).max(0);
        let y0 = (min_y.floor() as i32 - 1).max(0);
        let x1 = (max_x.ceil() as i32 + 1).min(self.width as i32 - 1);
        let y1 = (max_y.ceil() as i32 + 1).min(self.height as i32 - 1);
        if x1 < x0 || y1 < y0 {
            return;
        }
        let w = (x1 - x0 + 3) as usize;
        let h = (y1 - y0 + 1) as usize;
        let channel = |c: u32, shift: u32| ((c >> shift) & 0xff) as f32;
        let mut sum = vec![[0f32; 3]; w * h];
        let mut base_cov = vec![0f32; w * h];
        let mut previous = layers[0].1;
        let mut acc = vec![0f32; w * h + 2];
        for (index, (rings, color)) in layers.iter().enumerate() {
            for v in acc.iter_mut() {
                *v = 0.0;
            }
            for ring in rings.iter() {
                let n = ring.len();
                for i in 0..n {
                    let (ax, ay) = ring[i];
                    let (bx, by) = ring[(i + 1) % n];
                    accumulate_edge(
                        &mut acc,
                        w,
                        h,
                        (
                            (ax as f32 + 0.5) * scale - x0 as f32,
                            (ay as f32 + 0.5) * scale - y0 as f32,
                        ),
                        (
                            (bx as f32 + 0.5) * scale - x0 as f32,
                            (by as f32 + 0.5) * scale - y0 as f32,
                        ),
                    );
                }
            }
            let delta = [
                channel(*color, 16) - channel(previous, 16),
                channel(*color, 8) - channel(previous, 8),
                channel(*color, 0) - channel(previous, 0),
            ];
            for row in 0..h {
                let mut running = 0f32;
                for col in 0..w - 1 {
                    running += acc[row * w + col];
                    let coverage = running.abs().min(1.0);
                    if coverage < 0.002 {
                        continue;
                    }
                    let at = row * w + col;
                    if index == 0 {
                        base_cov[at] = coverage;
                        sum[at] = [
                            channel(*color, 16) * coverage,
                            channel(*color, 8) * coverage,
                            channel(*color, 0) * coverage,
                        ];
                    } else {
                        // Nested layers can never cover more than the base.
                        let c = coverage.min(base_cov[at]);
                        sum[at][0] += delta[0] * c;
                        sum[at][1] += delta[1] * c;
                        sum[at][2] += delta[2] * c;
                    }
                }
            }
            previous = *color;
        }
        for row in 0..h {
            for col in 0..w - 1 {
                let at = row * w + col;
                let coverage = base_cov[at];
                if coverage <= 0.0 {
                    continue;
                }
                let alpha = (coverage * 255.0).round() as u32;
                let pick = |v: f32| (v / coverage).round().clamp(0.0, 255.0) as u32;
                let color = (alpha << 24)
                    | (pick(sum[at][0]) << 16)
                    | (pick(sum[at][1]) << 8)
                    | pick(sum[at][2]);
                self.put(x0 + col as i32, y0 + row as i32, color);
            }
        }
    }

    /// Anti-aliased filled ellipse with an optional vertical gradient.
    pub fn aa_ellipse(&mut self, cx: f32, cy: f32, rx: f32, ry: f32, top: u32, bottom: u32) {
        let (rx, ry) = (rx.max(0.5), ry.max(0.5));
        for y in (cy - ry - 2.0).floor() as i32..=(cy + ry + 2.0).ceil() as i32 {
            for x in (cx - rx - 2.0).floor() as i32..=(cx + rx + 2.0).ceil() as i32 {
                let dx = x as f32 + 0.5 - cx;
                let dy = y as f32 + 0.5 - cy;
                let f = (dx / rx).powi(2) + (dy / ry).powi(2) - 1.0;
                let grad = ((dx / (rx * rx)).powi(2) + (dy / (ry * ry)).powi(2)).sqrt() * 2.0;
                let distance = if grad > 1e-6 { f / grad } else { -1.0 };
                let coverage = (0.5 - distance).clamp(0.0, 1.0);
                if coverage <= 0.0 {
                    continue;
                }
                let ratio = ((dy + ry) / (2.0 * ry)).clamp(0.0, 1.0);
                let color = mix(top, bottom, ratio);
                let alpha = ((top >> 24) as f32 * coverage).round() as u32;
                self.put(x, y, (alpha << 24) | (color & 0x00ffffff));
            }
        }
    }

    /// Anti-aliased round-capped line segment of the given width.
    pub fn aa_line(&mut self, x0: f32, y0: f32, x1: f32, y1: f32, width: f32, color: u32) {
        let radius = width * 0.5;
        let min_x = (x0.min(x1) - radius - 1.0).floor() as i32;
        let max_x = (x0.max(x1) + radius + 1.0).ceil() as i32;
        let min_y = (y0.min(y1) - radius - 1.0).floor() as i32;
        let max_y = (y0.max(y1) + radius + 1.0).ceil() as i32;
        let (vx, vy) = (x1 - x0, y1 - y0);
        let len2 = (vx * vx + vy * vy).max(1e-6);
        for y in min_y..=max_y {
            for x in min_x..=max_x {
                let (px, py) = (x as f32 + 0.5 - x0, y as f32 + 0.5 - y0);
                let t = ((px * vx + py * vy) / len2).clamp(0.0, 1.0);
                let (qx, qy) = (px - t * vx, py - t * vy);
                let distance = (qx * qx + qy * qy).sqrt();
                let coverage = (radius + 0.5 - distance).clamp(0.0, 1.0);
                if coverage > 0.0 {
                    let alpha = ((color >> 24) as f32 * coverage).round() as u32;
                    self.put(x, y, (alpha << 24) | (color & 0x00ffffff));
                }
            }
        }
    }

    /// Anti-aliased quadratic curve drawn as short round-capped segments.
    pub fn aa_curve(
        &mut self,
        p0: (f32, f32),
        p1: (f32, f32),
        p2: (f32, f32),
        width: f32,
        color: u32,
    ) {
        let mut previous = p0;
        for step in 1..=24 {
            let t = step as f32 / 24.0;
            let u = 1.0 - t;
            let point = (
                u * u * p0.0 + 2.0 * u * t * p1.0 + t * t * p2.0,
                u * u * p0.1 + 2.0 * u * t * p1.1 + t * t * p2.1,
            );
            self.aa_line(previous.0, previous.1, point.0, point.1, width, color);
            previous = point;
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
        let ellipsis = Self::text_width("..", scale);
        for ch in text.chars() {
            fitted.push(ch);
            if Self::text_width(&fitted, scale) + ellipsis > max_width {
                fitted.pop();
                fitted.push_str("..");
                break;
            }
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

/// Anti-aliased coverage mask of a shape (values 0..=1) over its own bounding
/// box. Masks can clip each other, which is how an iris is cut off by an eyelid.
pub struct Cov {
    pub x0: i32,
    pub y0: i32,
    pub w: usize,
    pub h: usize,
    pub v: Vec<f32>,
}

impl Cov {
    /// Closed polygon in canvas pixel coordinates (any winding).
    pub fn polygon(points: &[(f32, f32)]) -> Cov {
        if points.len() < 3 {
            return Cov {
                x0: 0,
                y0: 0,
                w: 0,
                h: 0,
                v: Vec::new(),
            };
        }
        let (mut min_x, mut min_y, mut max_x, mut max_y) = (f32::MAX, f32::MAX, f32::MIN, f32::MIN);
        for &(x, y) in points {
            min_x = min_x.min(x);
            max_x = max_x.max(x);
            min_y = min_y.min(y);
            max_y = max_y.max(y);
        }
        let x0 = min_x.floor() as i32 - 1;
        let y0 = min_y.floor() as i32 - 1;
        let w = (max_x.ceil() as i32 - x0 + 3) as usize;
        let h = (max_y.ceil() as i32 - y0 + 2) as usize;
        let mut acc = vec![0f32; w * h + 2];
        for i in 0..points.len() {
            let a = points[i];
            let b = points[(i + 1) % points.len()];
            accumulate_edge(
                &mut acc,
                w,
                h,
                (a.0 - x0 as f32, a.1 - y0 as f32),
                (b.0 - x0 as f32, b.1 - y0 as f32),
            );
        }
        for row in 0..h {
            let mut sum = 0f32;
            for col in 0..w {
                sum += acc[row * w + col];
                acc[row * w + col] = sum.abs().min(1.0);
            }
        }
        acc.truncate(w * h);
        Cov {
            x0,
            y0,
            w,
            h,
            v: acc,
        }
    }

    pub fn ellipse(cx: f32, cy: f32, rx: f32, ry: f32) -> Cov {
        let (rx, ry) = (rx.max(0.3), ry.max(0.3));
        let x0 = (cx - rx).floor() as i32 - 2;
        let y0 = (cy - ry).floor() as i32 - 2;
        let w = ((rx * 2.0).ceil() as i32 + 5) as usize;
        let h = ((ry * 2.0).ceil() as i32 + 5) as usize;
        let mut v = vec![0f32; w * h];
        for row in 0..h {
            for col in 0..w {
                let dx = (x0 + col as i32) as f32 + 0.5 - cx;
                let dy = (y0 + row as i32) as f32 + 0.5 - cy;
                let f = (dx / rx).powi(2) + (dy / ry).powi(2) - 1.0;
                let grad = ((dx / (rx * rx)).powi(2) + (dy / (ry * ry)).powi(2)).sqrt() * 2.0;
                let distance = if grad > 1e-6 { f / grad } else { -1.0 };
                v[row * w + col] = (0.5 - distance).clamp(0.0, 1.0);
            }
        }
        Cov { x0, y0, w, h, v }
    }

    /// Thick polyline with round joins (used for lids, lashes and brows).
    pub fn stroke(points: &[(f32, f32)], width: f32) -> Cov {
        let radius = width * 0.5;
        let (mut min_x, mut min_y, mut max_x, mut max_y) = (f32::MAX, f32::MAX, f32::MIN, f32::MIN);
        for &(x, y) in points {
            min_x = min_x.min(x);
            max_x = max_x.max(x);
            min_y = min_y.min(y);
            max_y = max_y.max(y);
        }
        let x0 = (min_x - radius).floor() as i32 - 2;
        let y0 = (min_y - radius).floor() as i32 - 2;
        let w = ((max_x - min_x + width).ceil() as i32 + 5) as usize;
        let h = ((max_y - min_y + width).ceil() as i32 + 5) as usize;
        let mut v = vec![0f32; w * h];
        for pair in points.windows(2) {
            let (a, b) = (pair[0], pair[1]);
            let (vx, vy) = (b.0 - a.0, b.1 - a.1);
            let len2 = (vx * vx + vy * vy).max(1e-6);
            let sx0 = ((a.0.min(b.0) - radius - 1.0).floor() as i32 - x0).max(0) as usize;
            let sx1 =
                (((a.0.max(b.0) + radius + 1.0).ceil() as i32 - x0).max(0) as usize).min(w - 1);
            let sy0 = ((a.1.min(b.1) - radius - 1.0).floor() as i32 - y0).max(0) as usize;
            let sy1 =
                (((a.1.max(b.1) + radius + 1.0).ceil() as i32 - y0).max(0) as usize).min(h - 1);
            for row in sy0..=sy1 {
                for col in sx0..=sx1 {
                    let px = (x0 + col as i32) as f32 + 0.5 - a.0;
                    let py = (y0 + row as i32) as f32 + 0.5 - a.1;
                    let t = ((px * vx + py * vy) / len2).clamp(0.0, 1.0);
                    let (qx, qy) = (px - t * vx, py - t * vy);
                    let c = (radius + 0.5 - (qx * qx + qy * qy).sqrt()).clamp(0.0, 1.0);
                    let at = &mut v[row * w + col];
                    if c > *at {
                        *at = c;
                    }
                }
            }
        }
        Cov { x0, y0, w, h, v }
    }

    pub fn at(&self, x: i32, y: i32) -> f32 {
        let (col, row) = (x - self.x0, y - self.y0);
        if col < 0 || row < 0 || col as usize >= self.w || row as usize >= self.h {
            0.0
        } else {
            self.v[row as usize * self.w + col as usize]
        }
    }
}

impl Canvas {
    /// Paints a coverage mask. `color(x, y)` supplies the colour (its alpha is
    /// scaled by coverage); `clip` multiplies the coverage by another mask.
    pub fn paint(&mut self, cov: &Cov, clip: Option<&Cov>, color: &dyn Fn(i32, i32) -> u32) {
        for row in 0..cov.h {
            for col in 0..cov.w {
                let mut c = cov.v[row * cov.w + col];
                if c < 0.004 {
                    continue;
                }
                let (x, y) = (cov.x0 + col as i32, cov.y0 + row as i32);
                if let Some(clip) = clip {
                    c *= clip.at(x, y);
                    if c < 0.004 {
                        continue;
                    }
                }
                let base = color(x, y);
                let alpha = ((base >> 24) as f32 * c).round() as u32;
                if alpha > 0 {
                    self.put(x, y, (alpha << 24) | (base & 0x00ffffff));
                }
            }
        }
    }

    pub fn paint_solid(&mut self, cov: &Cov, clip: Option<&Cov>, color: u32) {
        self.paint(cov, clip, &|_, _| color);
    }

    /// Vertical gradient between two colours across the mask's bounding box.
    pub fn paint_gradient(&mut self, cov: &Cov, clip: Option<&Cov>, top: u32, bottom: u32) {
        let (y0, span) = (cov.y0 as f32, (cov.h as f32 - 1.0).max(1.0));
        self.paint(cov, clip, &|_, y| {
            let t = ((y as f32 - y0) / span).clamp(0.0, 1.0);
            lerp_color(top, bottom, t)
        });
    }
}

/// Linear blend of two ARGB colours including alpha.
pub fn lerp_color(a: u32, b: u32, t: f32) -> u32 {
    let ch = |shift: u32| {
        let (x, y) = (((a >> shift) & 0xff) as f32, ((b >> shift) & 0xff) as f32);
        (x + (y - x) * t).round().clamp(0.0, 255.0) as u32
    };
    (ch(24) << 24) | (ch(16) << 16) | (ch(8) << 8) | ch(0)
}

// Signed-area accumulation of one edge into `acc` (rows of width `w`). A running
// sum along each row then yields exact pixel coverage.
fn accumulate_edge(acc: &mut [f32], w: usize, h: usize, p0: (f32, f32), p1: (f32, f32)) {
    if p0.1 == p1.1 {
        return;
    }
    let (dir, p0, p1) = if p0.1 < p1.1 {
        (1.0f32, p0, p1)
    } else {
        (-1.0f32, p1, p0)
    };
    let dxdy = (p1.0 - p0.0) / (p1.1 - p0.1);
    let mut x = p0.0;
    let mut y_start = 0usize;
    if p0.1 > 0.0 {
        y_start = p0.1 as usize;
    } else {
        x -= p0.1 * dxdy;
    }
    let y_end = (p1.1.ceil().max(0.0) as usize).min(h);
    let max_x = (w - 2) as f32;
    for y in y_start..y_end {
        let line = y * w;
        let dy = ((y + 1) as f32).min(p1.1) - (y as f32).max(p0.1);
        let x_next = x + dxdy * dy;
        let d = dy * dir;
        let (a, b) = if x < x_next { (x, x_next) } else { (x_next, x) };
        let a = a.clamp(0.0, max_x);
        let b = b.clamp(0.0, max_x);
        let a_floor = a.floor();
        let a_i = a_floor as usize;
        let b_ceil = b.ceil();
        let b_i = b_ceil as usize;
        if b_i <= a_i + 1 {
            let xmf = 0.5 * (a + b) - a_floor;
            acc[line + a_i] += d - d * xmf;
            acc[line + a_i + 1] += d * xmf;
        } else {
            let s = 1.0 / (b - a);
            let af = a - a_floor;
            let a0 = 0.5 * s * (1.0 - af) * (1.0 - af);
            let bf = b - b_ceil + 1.0;
            let am = 0.5 * s * bf * bf;
            acc[line + a_i] += d * a0;
            if b_i == a_i + 2 {
                acc[line + a_i + 1] += d * (1.0 - a0 - am);
            } else {
                let a1 = s * (1.5 - af);
                acc[line + a_i + 1] += d * (a1 - a0);
                for xi in a_i + 2..b_i - 1 {
                    acc[line + xi] += d * s;
                }
                let a2 = a1 + (b_i - a_i - 3) as f32 * s;
                acc[line + b_i - 1] += d * (1.0 - a2 - am);
            }
            acc[line + b_i] += d * am;
        }
        x = x_next;
    }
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
