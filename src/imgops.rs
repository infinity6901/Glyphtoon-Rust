//! Small image-processing helpers (rectangular morphology, labelling, distance transform,
//! resizing) used across the pipeline. Pixels are RGB everywhere in this crate.

use image::{imageops::FilterType, GrayImage, Luma, RgbImage};

pub type BBox = (i32, i32, i32, i32);

/// Dilate with a solid `kw` x `kh` rectangle (odd sizes, like cv2.dilate with np.ones).
pub fn dilate_rect(m: &GrayImage, kw: usize, kh: usize) -> GrayImage {
    morph_rect(m, kw, kh, true)
}

pub fn erode_rect(m: &GrayImage, kw: usize, kh: usize) -> GrayImage {
    morph_rect(m, kw, kh, false)
}

fn morph_rect(m: &GrayImage, kw: usize, kh: usize, dilate: bool) -> GrayImage {
    let (w, h) = (m.width() as usize, m.height() as usize);
    if w == 0 || h == 0 {
        return m.clone();
    }
    let (rx, ry) = ((kw / 2) as isize, (kh / 2) as isize);
    let src = m.as_raw();
    let mut tmp = vec![0u8; w * h];
    let border = if dilate { 0u8 } else { 255u8 };
    // horizontal pass
    for y in 0..h {
        let row = &src[y * w..(y + 1) * w];
        for x in 0..w {
            let mut acc = if dilate { 0u8 } else { 255u8 };
            for dx in -rx..=rx {
                let xx = x as isize + dx;
                let v = if xx < 0 || xx >= w as isize { border } else { row[xx as usize] };
                acc = if dilate { acc.max(v) } else { acc.min(v) };
            }
            tmp[y * w + x] = acc;
        }
    }
    let mut out = vec![0u8; w * h];
    for y in 0..h {
        for x in 0..w {
            let mut acc = if dilate { 0u8 } else { 255u8 };
            for dy in -ry..=ry {
                let yy = y as isize + dy;
                let v = if yy < 0 || yy >= h as isize { border } else { tmp[yy as usize * w + x] };
                acc = if dilate { acc.max(v) } else { acc.min(v) };
            }
            out[y * w + x] = acc;
        }
    }
    GrayImage::from_raw(w as u32, h as u32, out).unwrap()
}

#[derive(Clone, Copy, Debug)]
pub struct CompStat {
    pub x: i32,
    pub y: i32,
    pub w: i32,
    pub h: i32,
    pub area: i32,
}

/// Connected components of a boolean image. Label 0 is the background. Returns (labels, stats)
/// where stats[0] is unused (filled with zeros) so that stats[label] works like OpenCV.
pub fn connected_components(bin: &[bool], w: usize, h: usize, eight: bool) -> (Vec<u32>, Vec<CompStat>) {
    let mut labels = vec![0u32; w * h];
    let mut stats = vec![CompStat { x: 0, y: 0, w: 0, h: 0, area: 0 }];
    let mut stack: Vec<usize> = Vec::new();
    let mut next = 1u32;
    for start in 0..w * h {
        if !bin[start] || labels[start] != 0 {
            continue;
        }
        let (mut x0, mut y0, mut x1, mut y1, mut area) = (w as i32, h as i32, -1i32, -1i32, 0i32);
        labels[start] = next;
        stack.push(start);
        while let Some(p) = stack.pop() {
            let (px, py) = ((p % w) as i32, (p / w) as i32);
            x0 = x0.min(px);
            y0 = y0.min(py);
            x1 = x1.max(px);
            y1 = y1.max(py);
            area += 1;
            for dy in -1i32..=1 {
                for dx in -1i32..=1 {
                    if (dx == 0 && dy == 0) || (!eight && dx != 0 && dy != 0) {
                        continue;
                    }
                    let (nx, ny) = (px + dx, py + dy);
                    if nx < 0 || ny < 0 || nx >= w as i32 || ny >= h as i32 {
                        continue;
                    }
                    let q = ny as usize * w + nx as usize;
                    if bin[q] && labels[q] == 0 {
                        labels[q] = next;
                        stack.push(q);
                    }
                }
            }
        }
        stats.push(CompStat { x: x0, y: y0, w: x1 - x0 + 1, h: y1 - y0 + 1, area });
        next += 1;
    }
    (labels, stats)
}

/// Exact Euclidean distance from every non-zero pixel to the nearest zero pixel (0 for zero pixels).
pub fn distance_inside(mask: &GrayImage) -> Vec<f32> {
    let (w, h) = (mask.width() as usize, mask.height() as usize);
    const INF: f32 = 1e20;
    let mut f = vec![0f32; w * h];
    for (i, p) in mask.as_raw().iter().enumerate() {
        f[i] = if *p > 0 { INF } else { 0.0 };
    }
    let mut tmp = vec![0f32; w.max(h)];
    // columns
    for x in 0..w {
        let col: Vec<f32> = (0..h).map(|y| f[y * w + x]).collect();
        edt_1d(&col, &mut tmp[..h]);
        for y in 0..h {
            f[y * w + x] = tmp[y];
        }
    }
    for y in 0..h {
        let row: Vec<f32> = f[y * w..(y + 1) * w].to_vec();
        edt_1d(&row, &mut tmp[..w]);
        f[y * w..(y + 1) * w].copy_from_slice(&tmp[..w]);
    }
    f.iter().map(|v| v.sqrt()).collect()
}

fn edt_1d(f: &[f32], d: &mut [f32]) {
    let n = f.len();
    let mut v = vec![0usize; n];
    let mut z = vec![0f32; n + 1];
    let mut k = 0usize;
    z[0] = -1e20;
    z[1] = 1e20;
    for q in 1..n {
        loop {
            let p = v[k];
            let s = ((f[q] + (q * q) as f32) - (f[p] + (p * p) as f32)) / (2.0 * q as f32 - 2.0 * p as f32);
            if s <= z[k] {
                if k == 0 {
                    v[0] = q;
                    z[0] = -1e20;
                    z[1] = 1e20;
                    break;
                }
                k -= 1;
                continue;
            }
            k += 1;
            v[k] = q;
            z[k] = s;
            z[k + 1] = 1e20;
            break;
        }
    }
    k = 0;
    for q in 0..n {
        while z[k + 1] < q as f32 {
            k += 1;
        }
        let dq = q as f32 - v[k] as f32;
        d[q] = dq * dq + f[v[k]];
    }
}

pub fn fill_rect(m: &mut GrayImage, x0: i32, y0: i32, x1: i32, y1: i32, v: u8) {
    let (w, h) = (m.width() as i32, m.height() as i32);
    for y in y0.max(0)..=y1.min(h - 1) {
        for x in x0.max(0)..=x1.min(w - 1) {
            m.put_pixel(x as u32, y as u32, Luma([v]));
        }
    }
}

pub fn crop_rgb(img: &RgbImage, x0: i32, y0: i32, x1: i32, y1: i32) -> RgbImage {
    let (w, h) = (img.width() as i32, img.height() as i32);
    let (x0, y0, x1, y1) = (x0.clamp(0, w), y0.clamp(0, h), x1.clamp(0, w), y1.clamp(0, h));
    if x1 <= x0 || y1 <= y0 {
        return RgbImage::new(0, 0);
    }
    image::imageops::crop_imm(img, x0 as u32, y0 as u32, (x1 - x0) as u32, (y1 - y0) as u32).to_image()
}

pub fn resize_rgb(img: &RgbImage, w: u32, h: u32, down_area: bool) -> RgbImage {
    let filter = if down_area && (w < img.width() || h < img.height()) { FilterType::Triangle } else { FilterType::Triangle };
    image::imageops::resize(img, w.max(1), h.max(1), filter)
}

pub fn resize_gray_nearest(img: &GrayImage, w: u32, h: u32) -> GrayImage {
    image::imageops::resize(img, w.max(1), h.max(1), FilterType::Nearest)
}

/// Percentile (0..100) with linear interpolation, like numpy.
pub fn percentile(vals: &mut [f32], p: f32) -> f32 {
    if vals.is_empty() {
        return 0.0;
    }
    vals.sort_by(|a, b| a.partial_cmp(b).unwrap_or(std::cmp::Ordering::Equal));
    let pos = (vals.len() - 1) as f32 * p / 100.0;
    let lo = pos.floor() as usize;
    let hi = pos.ceil() as usize;
    vals[lo] + (vals[hi] - vals[lo]) * (pos - lo as f32)
}

pub fn median_u8(vals: &mut [u8]) -> f32 {
    if vals.is_empty() {
        return 0.0;
    }
    vals.sort_unstable();
    let n = vals.len();
    if n % 2 == 1 {
        vals[n / 2] as f32
    } else {
        (vals[n / 2 - 1] as f32 + vals[n / 2] as f32) / 2.0
    }
}

pub fn iou(a: BBox, b: BBox) -> f64 {
    let ix = (a.2.min(b.2) - a.0.max(b.0)).max(0) as f64;
    let iy = (a.3.min(b.3) - a.1.max(b.1)).max(0) as f64;
    let inter = ix * iy;
    let ua = ((a.2 - a.0) * (a.3 - a.1)) as f64 + ((b.2 - b.0) * (b.3 - b.1)) as f64 - inter;
    if ua <= 0.0 { 0.0 } else { inter / ua }
}

pub fn vstack(parts: &[&RgbImage]) -> RgbImage {
    let w = parts[0].width();
    let h: u32 = parts.iter().map(|p| p.height()).sum();
    let mut out = RgbImage::new(w, h);
    let mut y = 0;
    for p in parts {
        image::imageops::replace(&mut out, *p, 0, y as i64);
        y += p.height();
    }
    out
}
