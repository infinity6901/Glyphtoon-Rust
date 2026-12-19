//! PP-OCR pipeline (text detector + angle classifier + CTC recognizer) on `tract`,
//! following RapidOCR's pre- and post-processing.

use crate::config::{is_model_ready, model_file_path, Settings, Cfg};
use crate::engine::Net;
use image::{imageops, GrayImage, Luma, Rgb, RgbImage};
use imageproc::contours::{find_contours, BorderType};
use imageproc::geometric_transformations::{warp_into, Interpolation, Projection};
use once_cell::sync::Lazy;
use parking_lot::Mutex;
use std::collections::HashMap;
use std::sync::Arc;

pub type Quad = [(f32, f32); 4];

pub struct RapidOcr {
    det: Arc<Net>,
    cls: Arc<Net>,
    rec: Arc<Net>,
    chars: Vec<String>,
}

static CACHE: Lazy<Mutex<HashMap<String, Arc<RapidOcr>>>> = Lazy::new(|| Mutex::new(HashMap::new()));

pub fn clear_cache() {
    CACHE.lock().clear();
}

/// The recognizer for `rec_key` (rapidocr_v4 | ppocr_v5_en | ppocr_v5_ko), downloading models on first use.
pub fn get_ocr(rec_key: &str, cfg: &Settings) -> Result<Arc<RapidOcr>, String> {
    let key = match rec_key {
        "ppocr_v5_en" | "ppocr_v5_ko" => rec_key.to_string(),
        _ => "rapidocr_v4".to_string(),
    };
    if let Some(o) = CACHE.lock().get(&key) {
        return Ok(o.clone());
    }
    if !is_model_ready("rapidocr") {
        crate::config::download_model("rapidocr", cfg)?;
    }
    let det = Net::open(&model_file_path("rapidocr", "det.onnx"))?;
    let cls = Net::open(&model_file_path("rapidocr", "cls.onnx"))?;
    let (rec, chars) = if key == "rapidocr_v4" {
        let rec = Net::open(&model_file_path("rapidocr", "rec.onnx"))?;
        let list = rec.meta.get("character").cloned().ok_or("The recognizer model has no character list.")?;
        (rec, list.lines().map(|l| l.trim_end_matches('\r').to_string()).collect::<Vec<_>>())
    } else {
        if !is_model_ready(&key) {
            crate::config::download_model(&key, cfg)?;
        }
        let rec = Net::open(&model_file_path(&key, "rec.onnx"))?;
        let dict = std::fs::read_to_string(model_file_path(&key, "dict.txt")).map_err(|e| e.to_string())?;
        (rec, dict.lines().map(|l| l.trim_end_matches('\r').to_string()).collect::<Vec<_>>())
    };
    let mut table = vec!["blank".to_string()];
    table.extend(chars);
    table.push(" ".to_string());
    let ocr = Arc::new(RapidOcr { det, cls, rec, chars: table });
    CACHE.lock().insert(key, ocr.clone());
    Ok(ocr)
}

fn round_to_32(v: f32) -> u32 {
    (((v / 32.0).round() * 32.0) as u32).max(32)
}

fn order_points_clockwise(p: [(f32, f32); 4]) -> Quad {
    let mut s = p;
    s.sort_by(|a, b| a.0.partial_cmp(&b.0).unwrap_or(std::cmp::Ordering::Equal));
    let mut left = [s[0], s[1]];
    left.sort_by(|a, b| a.1.partial_cmp(&b.1).unwrap_or(std::cmp::Ordering::Equal));
    let mut right = [s[2], s[3]];
    right.sort_by(|a, b| a.1.partial_cmp(&b.1).unwrap_or(std::cmp::Ordering::Equal));
    [left[0], right[0], right[1], left[1]]
}

fn dist(a: (f32, f32), b: (f32, f32)) -> f32 {
    ((a.0 - b.0).powi(2) + (a.1 - b.1).powi(2)).sqrt()
}

fn mini_box(corners: [(f32, f32); 4]) -> (Quad, f32) {
    let mut pts = corners;
    pts.sort_by(|a, b| a.0.partial_cmp(&b.0).unwrap_or(std::cmp::Ordering::Equal));
    let (i1, i4) = if pts[1].1 > pts[0].1 { (0, 1) } else { (1, 0) };
    let (i2, i3) = if pts[3].1 > pts[2].1 { (2, 3) } else { (3, 2) };
    let q = [pts[i1], pts[i2], pts[i3], pts[i4]];
    let w = dist(q[0], q[1]);
    let h = dist(q[0], q[3]);
    (q, w.min(h))
}

fn in_quad(q: &Quad, x: f32, y: f32) -> bool {
    let mut pos = false;
    let mut neg = false;
    for i in 0..4 {
        let (a, b) = (q[i], q[(i + 1) % 4]);
        let c = (b.0 - a.0) * (y - a.1) - (b.1 - a.1) * (x - a.0);
        if c > 0.0 {
            pos = true;
        } else if c < 0.0 {
            neg = true;
        }
    }
    !(pos && neg)
}

fn box_score(pred: &[f32], w: usize, h: usize, q: &Quad) -> f32 {
    let xmin = q.iter().map(|p| p.0).fold(f32::MAX, f32::min).floor().clamp(0.0, w as f32 - 1.0) as usize;
    let xmax = q.iter().map(|p| p.0).fold(f32::MIN, f32::max).ceil().clamp(0.0, w as f32 - 1.0) as usize;
    let ymin = q.iter().map(|p| p.1).fold(f32::MAX, f32::min).floor().clamp(0.0, h as f32 - 1.0) as usize;
    let ymax = q.iter().map(|p| p.1).fold(f32::MIN, f32::max).ceil().clamp(0.0, h as f32 - 1.0) as usize;
    let (mut sum, mut n) = (0f32, 0f32);
    for y in ymin..=ymax {
        for x in xmin..=xmax {
            if in_quad(q, x as f32 + 0.5, y as f32 + 0.5) {
                sum += pred[y * w + x];
                n += 1.0;
            }
        }
    }
    if n == 0.0 { 0.0 } else { sum / n }
}

fn to_chw(img: &RgbImage, mean: [f32; 3], std: [f32; 3], scale: f32) -> Vec<f32> {
    let (w, h) = (img.width() as usize, img.height() as usize);
    let mut out = vec![0f32; 3 * w * h];
    for (x, y, p) in img.enumerate_pixels() {
        for c in 0..3 {
            out[c * w * h + y as usize * w + x as usize] = (p.0[c] as f32 * scale - mean[c]) / std[c];
        }
    }
    out
}

impl RapidOcr {
    /// DB text detector: quads in the coordinates of `img`.
    pub fn detect(&self, img: &RgbImage) -> Result<Vec<Quad>, String> {
        let (h, w) = (img.height() as f32, img.width() as f32);
        let limit = 736.0f32;
        let ratio = if h.min(w) < limit { limit / h.min(w) } else { 1.0 };
        let (rh, rw) = (round_to_32(h * ratio), round_to_32(w * ratio));
        let resized = imageops::resize(img, rw, rh, imageops::FilterType::Triangle);
        let data = to_chw(&resized, [0.485, 0.456, 0.406], [0.229, 0.224, 0.225], 1.0 / 255.0);
        let outs = self.det.run(&[1, 3, rh as usize, rw as usize], data)?;
        let pred = &outs[0].1;
        let (ph, pw) = (rh as usize, rw as usize);
        if pred.len() < ph * pw {
            return Ok(vec![]);
        }
        // threshold, then dilate with a 2x2 kernel (OpenCV anchor in the middle: shifts down/right)
        let thresh = 0.3f32;
        let seg: Vec<bool> = pred[..ph * pw].iter().map(|&v| v > thresh).collect();
        let mut bitmap = GrayImage::new(pw as u32, ph as u32);
        for y in 0..ph {
            for x in 0..pw {
                let mut on = seg[y * pw + x];
                if !on && x > 0 { on = seg[y * pw + x - 1]; }
                if !on && y > 0 { on = seg[(y - 1) * pw + x]; }
                if !on && x > 0 && y > 0 { on = seg[(y - 1) * pw + x - 1]; }
                if on {
                    bitmap.put_pixel(x as u32, y as u32, Luma([255]));
                }
            }
        }
        let contours = find_contours::<i32>(&bitmap);
        let (box_thresh, unclip_ratio, min_size) = (0.5f32, 1.6f32, 3.0f32);
        let mut quads = Vec::new();
        for c in contours.iter().filter(|c| c.border_type == BorderType::Outer).take(1000) {
            if c.points.len() < 4 {
                continue;
            }
            let rect = imageproc::geometry::min_area_rect(&c.points);
            let corners = [
                (rect[0].x as f32, rect[0].y as f32),
                (rect[1].x as f32, rect[1].y as f32),
                (rect[2].x as f32, rect[2].y as f32),
                (rect[3].x as f32, rect[3].y as f32),
            ];
            let (q, sside) = mini_box(corners);
            if sside < min_size {
                continue;
            }
            if box_score(&pred[..ph * pw], pw, ph, &q) < box_thresh {
                continue;
            }
            // unclip: grow the rectangle by d = area * ratio / perimeter on every side
            let lu = dist(q[0], q[1]);
            let lv = dist(q[0], q[3]);
            if lu < 1.0 || lv < 1.0 {
                continue;
            }
            let d = (lu * lv * unclip_ratio) / (2.0 * (lu + lv));
            let eu = ((q[1].0 - q[0].0) / lu, (q[1].1 - q[0].1) / lu);
            let ev = ((q[3].0 - q[0].0) / lv, (q[3].1 - q[0].1) / lv);
            let cx = (q[0].0 + q[2].0) / 2.0;
            let cy = (q[0].1 + q[2].1) / 2.0;
            let (hu, hv) = (lu / 2.0 + d, lv / 2.0 + d);
            let grown = [
                (cx - eu.0 * hu - ev.0 * hv, cy - eu.1 * hu - ev.1 * hv),
                (cx + eu.0 * hu - ev.0 * hv, cy + eu.1 * hu - ev.1 * hv),
                (cx + eu.0 * hu + ev.0 * hv, cy + eu.1 * hu + ev.1 * hv),
                (cx - eu.0 * hu + ev.0 * hv, cy - eu.1 * hu + ev.1 * hv),
            ];
            let (g, gs) = mini_box(grown);
            if gs < min_size + 2.0 {
                continue;
            }
            let mut out = [(0f32, 0f32); 4];
            for (i, p) in g.iter().enumerate() {
                let x = (p.0 / pw as f32 * w).round().clamp(0.0, w);
                let y = (p.1 / ph as f32 * h).round().clamp(0.0, h);
                out[i] = (x, y);
            }
            let q2 = order_points_clockwise(out);
            let q2 = q2.map(|p| (p.0.min(w - 1.0).max(0.0), p.1.min(h - 1.0).max(0.0)));
            if dist(q2[0], q2[1]) as i32 <= 3 || dist(q2[0], q2[3]) as i32 <= 3 {
                continue;
            }
            quads.push(q2);
        }
        Ok(quads)
    }

    fn crop_quad(&self, img: &RgbImage, q: &Quad) -> RgbImage {
        let cw = dist(q[0], q[1]).max(dist(q[2], q[3])) as u32;
        let ch = dist(q[0], q[3]).max(dist(q[1], q[2])) as u32;
        let (cw, ch) = (cw.max(1), ch.max(1));
        let tilted = (q[0].1 - q[1].1).abs() > 0.02 * dist(q[0], q[1]).max(1.0);
        let crop = if !tilted {
            let x0 = q.iter().map(|p| p.0).fold(f32::MAX, f32::min).floor().max(0.0) as i32;
            let y0 = q.iter().map(|p| p.1).fold(f32::MAX, f32::min).floor().max(0.0) as i32;
            let x1 = q.iter().map(|p| p.0).fold(f32::MIN, f32::max).ceil() as i32;
            let y1 = q.iter().map(|p| p.1).fold(f32::MIN, f32::max).ceil() as i32;
            crate::imgops::crop_rgb(img, x0, y0, x1.max(x0 + 1), y1.max(y0 + 1))
        } else {
            let dst = [(0.0, 0.0), (cw as f32, 0.0), (cw as f32, ch as f32), (0.0, ch as f32)];
            let mut out = RgbImage::new(cw, ch);
            match Projection::from_control_points(*q, dst) {
                Some(p) => warp_into(img, &p, Interpolation::Bicubic, Rgb([255, 255, 255]), &mut out),
                None => return crate::imgops::crop_rgb(img, 0, 0, img.width() as i32, img.height() as i32),
            }
            out
        };
        if crop.height() as f32 / crop.width().max(1) as f32 >= 1.5 {
            imageops::rotate270(&crop)
        } else {
            crop
        }
    }

    /// Rotate upside-down crops (angle classifier).
    fn classify(&self, crop: RgbImage) -> RgbImage {
        let (h, w) = (crop.height() as f32, crop.width() as f32);
        let ratio = w / h.max(1.0);
        let rw = ((48.0 * ratio).ceil() as u32).clamp(1, 192);
        let resized = imageops::resize(&crop, rw, 48, imageops::FilterType::Triangle);
        let mut data = vec![0f32; 3 * 48 * 192];
        let norm = to_chw(&resized, [0.5; 3], [0.5; 3], 1.0 / 255.0);
        for c in 0..3 {
            for y in 0..48usize {
                for x in 0..rw as usize {
                    data[c * 48 * 192 + y * 192 + x] = norm[c * 48 * rw as usize + y * rw as usize + x];
                }
            }
        }
        match self.cls.run(&[1, 3, 48, 192], data) {
            Ok(o) if o[0].1.len() >= 2 && o[0].1[1] > 0.9 && o[0].1[1] > o[0].1[0] => imageops::rotate180(&crop),
            _ => crop,
        }
    }

    /// CTC recognizer on one text-line crop.
    pub fn recognize(&self, crop: &RgbImage) -> Result<(String, f64), String> {
        let (h, w) = (crop.height().max(1) as f32, crop.width().max(1) as f32);
        let ratio = w / h;
        let img_w = ((48.0 * ratio) as u32).max(8);
        let resized_w = ((48.0 * ratio).ceil() as u32).min(img_w).max(1);
        let resized = imageops::resize(crop, resized_w, 48, imageops::FilterType::Triangle);
        let norm = to_chw(&resized, [0.5; 3], [0.5; 3], 1.0 / 255.0);
        let mut data = vec![0f32; 3 * 48 * img_w as usize];
        for c in 0..3 {
            for y in 0..48usize {
                for x in 0..resized_w as usize {
                    data[c * 48 * img_w as usize + y * img_w as usize + x] = norm[c * 48 * resized_w as usize + y * resized_w as usize + x];
                }
            }
        }
        let outs = self.rec.run(&[1, 3, 48, img_w as usize], data)?;
        let (shape, probs) = &outs[0];
        if shape.len() < 3 {
            return Ok((String::new(), 0.0));
        }
        let (t, c) = (shape[1], shape[2]);
        let (mut text, mut conf, mut n) = (String::new(), 0f64, 0f64);
        let mut prev = usize::MAX;
        for i in 0..t {
            let row = &probs[i * c..(i + 1) * c];
            let (mut best, mut bv) = (0usize, f32::MIN);
            for (j, &v) in row.iter().enumerate() {
                if v > bv {
                    bv = v;
                    best = j;
                }
            }
            if best != 0 && best != prev {
                if let Some(ch) = self.chars.get(best) {
                    text.push_str(ch);
                    conf += bv as f64;
                    n += 1.0;
                }
            }
            prev = best;
        }
        // numpy.mean(conf_list + [1e-50]) in RapidOCR
        let score = if n == 0.0 { 0.0 } else { conf / (n + 1.0) };
        Ok((text, score))
    }

    /// Full pipeline on an image: [(quad, text, score)] with score >= 0.5, in reading order.
    pub fn run(&self, img: &RgbImage) -> Result<Vec<(Quad, String, f64)>, String> {
        let (h, w) = (img.height(), img.width());
        let no_det = h <= 30 || (w as f32 / h.max(1) as f32) > 8.0;
        let quads: Vec<Quad> = if no_det {
            vec![[(0.0, 0.0), (w as f32, 0.0), (w as f32, h as f32), (0.0, h as f32)]]
        } else {
            let mut q = self.detect(img)?;
            q.sort_by(|a, b| (a[0].1, a[0].0).partial_cmp(&(b[0].1, b[0].0)).unwrap_or(std::cmp::Ordering::Equal));
            for i in 0..q.len().saturating_sub(1) {
                if (q[i + 1][0].1 - q[i][0].1).abs() < 10.0 && q[i + 1][0].0 < q[i][0].0 {
                    q.swap(i, i + 1);
                }
            }
            q
        };
        let mut out = Vec::new();
        for q in quads {
            let crop = if no_det { img.clone() } else { self.crop_quad(img, &q) };
            let crop = self.classify(crop);
            let (text, score) = self.recognize(&crop)?;
            if score >= 0.5 {
                out.push((q, text, score));
            }
        }
        Ok(out)
    }
}

#[allow(dead_code)]
pub fn want_rapid(cfg: &Settings) -> bool {
    matches!(cfg.s("ocr_recognizer").as_str(), "rapidocr_v4" | "ppocr_v5_en" | "ppocr_v5_ko")
}
