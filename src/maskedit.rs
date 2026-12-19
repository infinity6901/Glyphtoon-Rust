//! Manual mask brush: strokes are replayed on top of the detector's mask so undo/reset are exact.

use crate::model::{Block, Stroke};
use base64::Engine;
use image::{GrayImage, Luma, Rgba, RgbaImage};
use serde_json::{json, Value};

pub const MAX_STROKES: usize = 200;
pub const MAX_POINTS: usize = 4000;
pub const MIN_RADIUS: i32 = 1;
pub const MAX_RADIUS: i32 = 150;

pub fn sanitize_stroke(raw: &Value, width: i32, height: i32) -> Result<Stroke, String> {
    if !raw.is_object() {
        return Err("A stroke must be an object.".into());
    }
    let erase = match raw.get("mode").and_then(|v| v.as_str()) {
        Some("add") => false,
        Some("erase") => true,
        _ => return Err("Stroke mode must be 'add' or 'erase'.".into()),
    };
    let r = match raw.get("radius") {
        None | Some(Value::Null) => 8.0,
        Some(v) => v.as_f64().or_else(|| v.as_str().and_then(|s| s.trim().parse().ok())).ok_or("Brush radius must be a number.")?,
    };
    let r = (r.round() as i32).clamp(MIN_RADIUS, MAX_RADIUS);
    let mut pts = Vec::new();
    for p in raw.get("points").and_then(|v| v.as_array()).into_iter().flatten() {
        let (Some(x), Some(y)) = (p.get(0).and_then(|v| v.as_f64()), p.get(1).and_then(|v| v.as_f64())) else { continue };
        if !x.is_finite() || !y.is_finite() {
            continue;
        }
        pts.push((x.clamp(0.0, (width - 1).max(0) as f64).round() as i32, y.clamp(0.0, (height - 1).max(0) as f64).round() as i32));
        if pts.len() >= MAX_POINTS {
            break;
        }
    }
    if pts.is_empty() {
        return Err("A stroke needs at least one point.".into());
    }
    Ok(Stroke { erase, r, pts })
}

/// Seam-stitched halves live in a shifted coordinate space; only whole bubbles can be painted.
pub fn can_edit(b: &Block) -> bool {
    b.mask.is_some() && b.seam.is_empty()
}

fn stamp(layer: &mut GrayImage, cx: i32, cy: i32, r: i32) {
    let (w, h) = (layer.width() as i32, layer.height() as i32);
    for y in (cy - r).max(0)..=(cy + r).min(h - 1) {
        for x in (cx - r).max(0)..=(cx + r).min(w - 1) {
            let (dx, dy) = (x - cx, y - cy);
            if dx * dx + dy * dy <= r * r {
                layer.put_pixel(x as u32, y as u32, Luma([255]));
            }
        }
    }
}

fn capture_base(b: &mut Block) {
    if b.base_roi.is_none() {
        b.base_roi = Some(if b.roi != (0, 0, 0, 0) { b.roi } else { b.bbox });
        b.base_mask = b.mask.clone();
    }
}

pub fn rebuild(b: &mut Block, page_w: i32, page_h: i32) {
    capture_base(b);
    let base_roi = b.base_roi.unwrap();
    if b.strokes.is_empty() {
        b.roi = base_roi;
        b.mask = b.base_mask.clone();
        b.keep = None;
        return;
    }
    let (bx0, by0, bx1, by1) = base_roi;
    let (mut x0, mut y0, mut x1, mut y1) = base_roi;
    for st in &b.strokes {
        let xs = st.pts.iter().map(|p| p.0);
        let ys = st.pts.iter().map(|p| p.1);
        x0 = x0.min(xs.clone().min().unwrap() - st.r);
        y0 = y0.min(ys.clone().min().unwrap() - st.r);
        x1 = x1.max(xs.max().unwrap() + st.r + 1);
        y1 = y1.max(ys.max().unwrap() + st.r + 1);
    }
    let (x0, y0, x1, y1) = (x0.max(0), y0.max(0), x1.min(page_w), y1.min(page_h));
    let (w, h) = ((x1 - x0).max(1) as u32, (y1 - y0).max(1) as u32);
    let mut canvas = GrayImage::new(w, h);
    let mut keep = GrayImage::new(w, h);
    if let Some(base) = &b.base_mask {
        if base.width() > 0 && base.height() > 0 {
            let (rw, rh) = ((bx1 - bx0).max(1) as u32, (by1 - by0).max(1) as u32);
            let base = if base.width() != rw || base.height() != rh { image::imageops::resize(base, rw, rh, image::imageops::FilterType::Nearest) } else { base.clone() };
            for y in y0.max(by0)..y1.min(by1) {
                for x in x0.max(bx0)..x1.min(bx1) {
                    canvas.put_pixel((x - x0) as u32, (y - y0) as u32, *base.get_pixel((x - bx0) as u32, (y - by0) as u32));
                }
            }
        }
    }
    for st in &b.strokes {
        let mut layer = GrayImage::new(w, h);
        let pts: Vec<(i32, i32)> = st.pts.iter().map(|p| (p.0 - x0, p.1 - y0)).collect();
        for pair in pts.windows(2) {
            let ((ax, ay), (cx, cy)) = (pair[0], pair[1]);
            let steps = (cx - ax).abs().max((cy - ay).abs()).max(1);
            for s in 0..=steps {
                stamp(&mut layer, ax + (cx - ax) * s / steps, ay + (cy - ay) * s / steps, st.r);
            }
        }
        for p in &pts {
            stamp(&mut layer, p.0, p.1, st.r);
        }
        for (x, y, v) in layer.enumerate_pixels() {
            if v.0[0] > 0 {
                canvas.put_pixel(x, y, Luma([if st.erase { 0 } else { 255 }]));
                keep.put_pixel(x, y, Luma([if st.erase { 255 } else { 0 }]));
            }
        }
    }
    b.roi = (x0, y0, x1, y1);
    b.mask = Some(canvas);
    b.keep = if keep.as_raw().iter().any(|&v| v > 0) { Some(keep) } else { None };
}

pub fn apply_op(b: &mut Block, op: &str, req: &Value, page_w: i32, page_h: i32) -> Result<(), String> {
    match op {
        "stroke" => {
            if b.strokes.len() >= MAX_STROKES {
                return Err(format!("Too many strokes on one bubble (max {MAX_STROKES}). Reset and start over."));
            }
            b.strokes.push(sanitize_stroke(req, page_w, page_h)?);
        }
        "undo" => {
            b.strokes.pop();
        }
        "reset" => b.strokes.clear(),
        _ => return Err("Unknown mask operation.".into()),
    }
    rebuild(b, page_w, page_h);
    Ok(())
}

pub fn overlay(b: &Block) -> Value {
    let one = GrayImage::new(1, 1);
    let mask = b.mask.as_ref().unwrap_or(&one);
    let mut rgba = RgbaImage::new(mask.width(), mask.height());
    for (x, y, v) in mask.enumerate_pixels() {
        if v.0[0] > 0 {
            rgba.put_pixel(x, y, Rgba([255, 40, 60, 150]));
        }
    }
    let mut buf = Vec::new();
    let ok = image::DynamicImage::ImageRgba8(rgba).write_to(&mut std::io::Cursor::new(&mut buf), image::ImageFormat::Png).is_ok();
    let roi = if b.roi != (0, 0, 0, 0) { b.roi } else { b.bbox };
    json!({"roi": [roi.0, roi.1, roi.2, roi.3],
           "png": if ok { base64::engine::general_purpose::STANDARD.encode(&buf) } else { String::new() },
           "strokes": b.strokes.len()})
}
