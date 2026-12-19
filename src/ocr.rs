//! Page scanning: detect text boxes, read them, group them into bubbles, analyze each bubble
//! (background, text colour, erase mask, free space) and stitch bubbles across page seams.

use crate::config::{find_ysgyolo_model, is_model_ready, model_file_path, Cfg, Settings};
use crate::engine::Net;
use crate::imgops::{
    connected_components, crop_rgb, dilate_rect, fill_rect, iou, median_u8, percentile, BBox,
};
use crate::model::{Block, DetBox, Line, Page};
use crate::rapid::{get_ocr, RapidOcr};
use crate::sfx;
use image::{imageops, GrayImage, Luma, Rgb, RgbImage};
use imageproc::contours::{find_contours, BorderType};
use once_cell::sync::Lazy;
use parking_lot::Mutex;
use regex::Regex;
use std::collections::HashMap;
use std::sync::Arc;

pub static OCR_LOCK: Mutex<()> = Mutex::new(());
pub const SEAM_OVL: i32 = 500;

pub fn is_rapid_rec(rec: &str) -> bool {
    matches!(rec, "rapidocr_v4" | "ppocr_v5_en" | "ppocr_v5_ko")
}

fn is_noise_text(text: &str) -> bool {
    let t = text.trim();
    if t.is_empty() {
        return true;
    }
    if t.chars().any(|c| c.is_alphanumeric()) {
        return false;
    }
    !(t.chars().count() >= 2 && t.chars().all(|c| "!?….".contains(c)))
}

// ---------------------------------------------------------------------------
// Helpers on pixels
// ---------------------------------------------------------------------------

fn edge_median(sub: &RgbImage) -> [f32; 3] {
    let (w, h) = (sub.width(), sub.height());
    let mut chans: [Vec<u8>; 3] = [vec![], vec![], vec![]];
    let mut push = |p: &Rgb<u8>| {
        for c in 0..3 {
            chans[c].push(p.0[c]);
        }
    };
    for x in 0..w {
        push(sub.get_pixel(x, 0));
        push(sub.get_pixel(x, h - 1));
    }
    for y in 0..h {
        push(sub.get_pixel(0, y));
        push(sub.get_pixel(w - 1, y));
    }
    [median_u8(&mut chans[0]), median_u8(&mut chans[1]), median_u8(&mut chans[2])]
}

fn max_diff(p: &[u8; 3], bg: &[f32; 3]) -> f32 {
    (0..3).map(|c| (p[c] as f32 - bg[c]).abs()).fold(0.0, f32::max)
}

/// Split a box holding several stacked text lines into one box per line.
pub fn split_multiline_boxes(img: &RgbImage, bx: BBox) -> Vec<BBox> {
    let (x0, y0, x1, y1) = bx;
    let (bh, bw) = (y1 - y0, x1 - x0);
    if bh < 34 || bw < 16 {
        return vec![bx];
    }
    let sub = crop_rgb(img, x0, y0, x1, y1);
    if sub.width() == 0 || sub.height() == 0 {
        return vec![bx];
    }
    let (sw, sh) = (sub.width() as usize, sub.height() as usize);
    let bg = edge_median(&sub);
    let diff: Vec<f32> = sub.pixels().map(|p| max_diff(&p.0, &bg)).collect();
    let min_row_px = 2.max((bw as f32 * 0.015) as usize);
    let has_ink: Vec<bool> = (0..sh).map(|r| (0..sw).filter(|&c| diff[r * sw + c] > 42.0).count() >= min_row_px).collect();
    let mut bands: Vec<[i32; 2]> = Vec::new();
    let (mut in_band, mut start) = (false, 0i32);
    for (r, &v) in has_ink.iter().enumerate() {
        let r = r as i32;
        if v && !in_band {
            start = r;
            in_band = true;
        } else if !v && in_band {
            if r - start >= 6 {
                bands.push([start, r]);
            }
            in_band = false;
        }
    }
    if in_band && bh - start >= 6 {
        bands.push([start, bh]);
    }
    if bands.len() <= 1 {
        return vec![bx];
    }
    let mut merged = vec![bands[0]];
    for b in &bands[1..] {
        let last = merged.last().unwrap();
        let prev_h = last[1] - last[0];
        let gap = b[0] - last[1];
        if gap <= 3.max((0.14 * prev_h.min(b[1] - b[0]) as f32) as i32) {
            merged.last_mut().unwrap()[1] = b[1];
        } else {
            merged.push(*b);
        }
    }
    if merged.len() <= 1 {
        return vec![bx];
    }
    let (ih, iw) = (img.height() as i32, img.width() as i32);
    let mut out = Vec::new();
    for [b0, b1] in merged {
        let lh = b1 - b0;
        if lh < 8 {
            continue;
        }
        let py = 2.max(8.min((0.15 * lh as f32) as i32));
        let ny0 = (y0 + b0 - py).max(0);
        let ny1 = (y0 + b1 + py).min(ih);
        let cols: Vec<i32> = (0..sw as i32)
            .filter(|&c| (b0..b1).any(|r| diff[r as usize * sw + c as usize] > 42.0))
            .collect();
        let (nx0, nx1) = if cols.len() >= 4 {
            let px = 3.max(12.min((0.22 * lh as f32) as i32));
            ((x0 + cols[0] - px).max(0), (x0 + cols[cols.len() - 1] + 1 + px).min(iw))
        } else {
            (x0, x1)
        };
        if nx1 - nx0 >= 10 && ny1 - ny0 >= 8 {
            out.push((nx0, ny0, nx1, ny1));
        }
    }
    if out.len() >= 2 { out } else { vec![bx] }
}

// ---------------------------------------------------------------------------
// Detection
// ---------------------------------------------------------------------------

fn letterbox(crop: &RgbImage, s: u32, fill: u8) -> (Vec<f32>, f32, u32, u32) {
    let (w, h) = (crop.width() as f32, crop.height() as f32);
    let scale = (s as f32 / w).min(s as f32 / h);
    let (nw, nh) = (((w * scale).round() as u32).max(1), ((h * scale).round() as u32).max(1));
    let resized = imageops::resize(crop, nw, nh, imageops::FilterType::Triangle);
    let su = s as usize;
    let mut data = vec![fill as f32 / 255.0; 3 * su * su];
    for (x, y, p) in resized.enumerate_pixels() {
        for c in 0..3 {
            data[c * su * su + y as usize * su + x as usize] = p.0[c] as f32 / 255.0;
        }
    }
    (data, scale, nw, nh)
}

fn bounding_boxes_of_mask(mask: &GrayImage) -> Vec<(i32, i32, i32, i32)> {
    find_contours::<i32>(mask)
        .iter()
        .filter(|c| c.border_type == BorderType::Outer && !c.points.is_empty())
        .map(|c| {
            let x0 = c.points.iter().map(|p| p.x).min().unwrap();
            let x1 = c.points.iter().map(|p| p.x).max().unwrap();
            let y0 = c.points.iter().map(|p| p.y).min().unwrap();
            let y1 = c.points.iter().map(|p| p.y).max().unwrap();
            (x0, y0, x1 - x0 + 1, y1 - y0 + 1)
        })
        .collect()
}

fn ctd_detect_boxes(crop: &RgbImage, cfg: &Settings) -> Result<Vec<BBox>, String> {
    if !is_model_ready("ctd") {
        crate::config::download_model("ctd", cfg)?;
    }
    let net = Net::open(&model_file_path("ctd", "comictextdetector.pt.onnx"))?;
    let conf = cfg.f("det_conf_thresh") as f32;
    let (data, scale, nw, nh) = letterbox(crop, 1024, 0);
    let outs = net.run(&[1, 3, 1024, 1024], data)?;
    let det = outs.last().ok_or("empty detector output")?;
    let (shape, prob) = det;
    if shape.len() < 4 {
        return Err("unexpected detector output".into());
    }
    let (ph, pw) = (shape[2], shape[3]);
    let mut mask = GrayImage::new(nw, nh);
    for y in 0..(nh as usize).min(ph) {
        for x in 0..(nw as usize).min(pw) {
            if prob[y * pw + x] > conf {
                mask.put_pixel(x as u32, y as u32, Luma([255]));
            }
        }
    }
    let (w, h) = (crop.width() as i32, crop.height() as i32);
    let mut boxes = Vec::new();
    for (x, y, bw, bh) in bounding_boxes_of_mask(&mask) {
        if bw < 6 || bh < 5 {
            continue;
        }
        let pad_y = 2.max(14.min((0.18 * bh as f32) as i32));
        let pad_x = 3.max(18.min((0.25 * bh as f32) as i32));
        let x0 = (((x - pad_x) as f32 / scale) as i32).max(0);
        let y0 = (((y - pad_y) as f32 / scale) as i32).max(0);
        let x1 = (((x + bw + pad_x) as f32 / scale) as i32).min(w);
        let y1 = (((y + bh + pad_y) as f32 / scale) as i32).min(h);
        if x1 - x0 < 12 || y1 - y0 < 10 {
            continue;
        }
        boxes.extend(split_multiline_boxes(crop, (x0, y0, x1, y1)));
    }
    boxes.sort_by_key(|b| (b.1, b.0));
    Ok(boxes)
}

fn nms(boxes: &[BBox], scores: &[f32], thresh: f64) -> Vec<usize> {
    let mut order: Vec<usize> = (0..boxes.len()).collect();
    order.sort_by(|&a, &b| scores[b].partial_cmp(&scores[a]).unwrap_or(std::cmp::Ordering::Equal));
    let mut keep = Vec::new();
    while let Some(i) = order.first().copied() {
        keep.push(i);
        order = order[1..].iter().copied().filter(|&j| iou(boxes[i], boxes[j]) <= thresh).collect();
    }
    keep
}

fn ysgyolo_detect_bubbles(crop: &RgbImage, model_path: &std::path::Path) -> Result<Vec<BBox>, String> {
    let net = Net::open(model_path)?;
    let s = 640u32;
    let (data, scale, _, _) = letterbox(crop, s, 114);
    let outs = net.run(&[1, 3, s as usize, s as usize], data)?;
    let (shape, v) = &outs[0];
    if shape.len() < 3 {
        return Err("unexpected YOLO output".into());
    }
    let (mut rows, mut cols) = (shape[1], shape[2]);
    let transpose = rows < cols;
    if transpose {
        std::mem::swap(&mut rows, &mut cols);
    }
    let (w, h) = (crop.width() as f32, crop.height() as f32);
    let at = |r: usize, c: usize| if transpose { v[c * rows + r] } else { v[r * cols + c] };
    let (mut boxes, mut scores) = (Vec::new(), Vec::new());
    for r in 0..rows {
        if cols < 5 {
            break;
        }
        let (cx, cy, bw, bh) = (at(r, 0), at(r, 1), at(r, 2), at(r, 3));
        let conf = (4..cols).map(|c| at(r, c)).fold(f32::MIN, f32::max);
        if conf < 0.35 || bw < 6.0 || bh < 6.0 {
            continue;
        }
        let x0 = (((cx - bw / 2.0) / scale) as i32).max(0);
        let y0 = (((cy - bh / 2.0) / scale) as i32).max(0);
        let x1 = (((cx + bw / 2.0) / scale) as i32).min(w as i32);
        let y1 = (((cy + bh / 2.0) / scale) as i32).min(h as i32);
        if x1 > x0 + 6 && y1 > y0 + 6 {
            boxes.push((x0, y0, x1, y1));
            scores.push(conf);
        }
    }
    Ok(nms(&boxes, &scores, 0.45).into_iter().map(|i| boxes[i]).collect())
}

fn tiles(h: i32, w: i32) -> Vec<(i32, i32, i32, i32)> {
    let tile = 1400.min(1000.max((w as f32 * 1.5) as i32));
    let ovl = 360;
    if h <= tile + ovl {
        return vec![(0, h, i32::MIN / 2, i32::MAX / 2)];
    }
    let mut out = Vec::new();
    let mut y = 0;
    loop {
        let y1 = h.min(y + tile);
        out.push((y, y1, if y == 0 { i32::MIN / 2 } else { y + 4 }, if y1 == h { i32::MAX / 2 } else { y1 - 4 }));
        if y1 == h {
            return out;
        }
        y += tile - ovl;
    }
}

fn overlap_of_smaller(a: BBox, b: BBox) -> f64 {
    let ix = (a.2.min(b.2) - a.0.max(b.0)).max(0) as f64;
    let iy = (a.3.min(b.3) - a.1.max(b.1)).max(0) as f64;
    let smaller = (((a.2 - a.0) * (a.3 - a.1)).min((b.2 - b.0) * (b.3 - b.1))).max(1) as f64;
    ix * iy / smaller
}

/// Boxes clipped by a tile edge: drop those another tile saw whole, join the rest.
pub fn join_cut_boxes(cut: &[DetBox], accepted: &[DetBox]) -> Vec<DetBox> {
    let mut pieces: Vec<DetBox> = Vec::new();
    for c in cut {
        let area = ((c.2 - c.0) * (c.3 - c.1)).max(1) as f64;
        let covered = accepted.iter().any(|a| {
            a.4 == c.4 && {
                let ix = (a.2.min(c.2) - a.0.max(c.0)).max(0) as f64;
                let iy = (a.3.min(c.3) - a.1.max(c.1)).max(0) as f64;
                ix * iy >= 0.6 * area
            }
        });
        if !covered {
            pieces.push(c.clone());
        }
    }
    'outer: loop {
        for i in 0..pieces.len() {
            for j in i + 1..pieces.len() {
                let (a, b) = (pieces[i].clone(), pieces[j].clone());
                if a.4 == b.4 && overlap_of_smaller((a.0, a.1, a.2, a.3), (b.0, b.1, b.2, b.3)) >= 0.5 {
                    pieces[i] = (a.0.min(b.0), a.1.min(b.1), a.2.max(b.2), a.3.max(b.3), a.4.clone());
                    pieces.remove(j);
                    continue 'outer;
                }
            }
        }
        break;
    }
    pieces
}

pub fn detect_boxes(img: &RgbImage, cfg: &Settings, hulls_out: &mut Vec<BBox>) -> Result<Vec<DetBox>, String> {
    let det_mode = cfg.s("ocr_detector");
    let rec_mode = cfg.s("ocr_recognizer");
    let use_rapid = is_rapid_rec(&rec_mode);
    let (h, w) = (img.height() as i32, img.width() as i32);
    let mut boxes: Vec<DetBox> = Vec::new();
    let mut cut: Vec<DetBox> = Vec::new();

    let mut add = |boxes: &mut Vec<DetBox>, b: BBox, kind: &str, lo: i32, hi: i32| {
        if b.2 - b.0 < 10 || b.3 - b.1 < 8 {
            return;
        }
        if b.1 < lo || b.3 > hi {
            cut.push((b.0, b.1, b.2, b.3, kind.to_string()));
            return;
        }
        if boxes.iter().any(|e| e.4 == kind && iou((e.0, e.1, e.2, e.3), b) >= 0.45) {
            return;
        }
        boxes.push((b.0, b.1, b.2, b.3, kind.to_string()));
    };

    for (ys, ye, lo, hi) in tiles(h, w) {
        let crop = crop_rgb(img, 0, ys, w, ye);
        match det_mode.as_str() {
            "ctd" => {
                for b in ctd_detect_boxes(&crop, cfg)? {
                    add(&mut boxes, (b.0, b.1 + ys, b.2, b.3 + ys), "line", lo, hi);
                }
            }
            "koharu" => {
                return Err("The Koharu layout detector is not available in the Rust build yet. Pick RapidOCR, Comic-Text-Detector or YSGYolo.".into());
            }
            "ysgyolo" => {
                let mp = find_ysgyolo_model(cfg)
                    .ok_or("YSGYolo detector selected, but no .onnx model is configured in Settings.")?;
                let kind = if use_rapid { "bubble" } else { "line" };
                for b in ysgyolo_detect_bubbles(&crop, &mp)? {
                    add(&mut boxes, (b.0, b.1 + ys, b.2, b.3 + ys), kind, lo, hi);
                }
            }
            _ => {
                let rapid = get_ocr(if use_rapid { &rec_mode } else { "rapidocr_v4" }, cfg)?;
                for q in rapid.detect(&crop)? {
                    let x0 = q.iter().map(|p| p.0).fold(f32::MAX, f32::min).max(0.0) as i32;
                    let y0 = q.iter().map(|p| p.1).fold(f32::MAX, f32::min).max(0.0) as i32;
                    let x1 = (q.iter().map(|p| p.0).fold(f32::MIN, f32::max) as i32).min(crop.width() as i32);
                    let y1 = (q.iter().map(|p| p.1).fold(f32::MIN, f32::max) as i32).min(crop.height() as i32);
                    add(&mut boxes, (x0, y0 + ys, x1, y1 + ys), "line", lo, hi);
                }
            }
        }
    }
    let joined = join_cut_boxes(&cut, &boxes);
    boxes.extend(joined);
    let _ = hulls_out;
    boxes.sort_by_key(|b| (b.1, b.0));
    Ok(boxes)
}

// ---------------------------------------------------------------------------
// Recognition
// ---------------------------------------------------------------------------

fn vlm_recognize(crop: &RgbImage, cfg: &Settings) -> Result<(String, f64), String> {
    use base64::Engine;
    let base = {
        let b = cfg.s("vlm_base_url");
        if b.trim().is_empty() { "http://127.0.0.1:11434/v1".to_string() } else { b.trim().trim_end_matches('/').to_string() }
    };
    let model = {
        let m = cfg.s("vlm_model");
        if m.trim().is_empty() { "qwen2.5vl:7b".to_string() } else { m.trim().to_string() }
    };
    let key = std::env::var("GLYPHT_VLM_API_KEY").ok().filter(|k| !k.trim().is_empty()).unwrap_or_else(|| cfg.s("vlm_api_key")).trim().to_string();
    let mut png = Vec::new();
    crop.write_to(&mut std::io::Cursor::new(&mut png), image::ImageFormat::Png).map_err(|e| e.to_string())?;
    let b64 = base64::engine::general_purpose::STANDARD.encode(&png);
    let payload = serde_json::json!({
        "model": model, "temperature": 0.0, "max_tokens": 128,
        "messages": [{"role": "user", "content": [
            {"type": "text", "text": "Transcribe the exact comic text in this image. Return ONLY the text, preserving punctuation and spacing. No explanation."},
            {"type": "image_url", "image_url": {"url": format!("data:image/png;base64,{b64}")}}
        ]}]
    });
    let agent = ureq::AgentBuilder::new().timeout(std::time::Duration::from_secs(60)).build();
    let mut req = agent.post(&format!("{base}/chat/completions")).set("User-Agent", "GlyphToon/1.0");
    if !key.is_empty() {
        req = req.set("Authorization", &format!("Bearer {key}"));
    }
    let resp: serde_json::Value = req.send_json(payload).map_err(|e| e.to_string())?.into_json().map_err(|e| e.to_string())?;
    let txt = resp["choices"][0]["message"]["content"].as_str().unwrap_or("").trim().to_string();
    let txt = txt.lines().collect::<Vec<_>>().join(" ").trim().to_string();
    let score = if txt.is_empty() { 0.0 } else { 0.95 };
    Ok((txt, score))
}

fn recognize_box_crop(crop: &RgbImage, cfg: &Settings, rapid: Option<&RapidOcr>) -> Result<(String, f64), String> {
    match cfg.s("ocr_recognizer").as_str() {
        "manga_ocr" => Err("Manga-OCR needs a Python runtime and is not available in the Rust build. Use RapidOCR or the VLM recognizer.".into()),
        "vlm" => vlm_recognize(crop, cfg),
        _ => match rapid {
            Some(r) => r.recognize(crop),
            None => Ok((String::new(), 0.0)),
        },
    }
}

fn enclosing_bubble(b: BBox, hulls: &[BBox]) -> Option<BBox> {
    let area = ((b.2 - b.0) * (b.3 - b.1)).max(1) as f64;
    let mut best: Option<(BBox, i64)> = None;
    for hb in hulls {
        let ix = (b.2.min(hb.2) - b.0.max(hb.0)).max(0) as f64;
        let iy = (b.3.min(hb.3) - b.1.max(hb.1)).max(0) as f64;
        if ix * iy / area >= 0.60 {
            let ha = ((hb.2 - hb.0) * (hb.3 - hb.1)) as i64;
            if best.map(|(_, a)| ha < a).unwrap_or(true) {
                best = Some((*hb, ha));
            }
        }
    }
    best.map(|b| b.0)
}

// -- word-level refinement ---------------------------------------------------

fn word_spans(img: &RgbImage, b: BBox, min_frac: f32) -> Option<(Vec<(i32, i32)>, [u8; 3])> {
    let (w, h) = (img.width() as i32, img.height() as i32);
    let (x0, y0, x1, y1) = (b.0.max(0), b.1.max(0), b.2.min(w), b.3.min(h));
    let hh = y1 - y0;
    if x1 - x0 < 8 || hh < 6 {
        return None;
    }
    let crop = crop_rgb(img, x0, y0, x1, y1);
    let bg = edge_median(&crop);
    let (cw, ch) = (crop.width() as usize, crop.height() as usize);
    // share of border pixels close to the background colour
    let mut near = 0usize;
    let mut total = 0usize;
    for x in 0..cw {
        for y in [0, ch - 1] {
            total += 1;
            near += (max_diff(&crop.get_pixel(x as u32, y as u32).0, &bg) < 35.0) as usize;
        }
    }
    for y in 0..ch {
        for x in [0, cw - 1] {
            total += 1;
            near += (max_diff(&crop.get_pixel(x as u32, y as u32).0, &bg) < 35.0) as usize;
        }
    }
    if (near as f32) / (total as f32) < 0.75 {
        return None;
    }
    let ink: Vec<bool> = (0..cw).map(|x| (0..ch).any(|y| max_diff(&crop.get_pixel(x as u32, y as u32).0, &bg) > 55.0)).collect();
    let cols: Vec<i32> = ink.iter().enumerate().filter(|(_, &v)| v).map(|(i, _)| i as i32).collect();
    if cols.len() < 4 {
        return None;
    }
    let thresh = 4.max((min_frac * hh as f32) as i32);
    let mut spans = Vec::new();
    let (mut start, mut prev) = (cols[0], cols[0]);
    for &c in &cols[1..] {
        if c - prev - 1 >= thresh {
            spans.push((x0 + start, x0 + prev + 1));
            start = c;
        }
        prev = c;
    }
    spans.push((x0 + start, x0 + prev + 1));
    Some((spans, [bg[0] as u8, bg[1] as u8, bg[2] as u8]))
}

fn ink_gaps(img: &RgbImage, b: BBox, min_frac: f32) -> i32 {
    let (w, h) = (img.width() as i32, img.height() as i32);
    let (x0, y0, x1, y1) = (b.0.max(0), b.1.max(0), b.2.min(w), b.3.min(h));
    if x1 - x0 < 8 || y1 - y0 < 6 {
        return 0;
    }
    let crop = crop_rgb(img, x0, y0, x1, y1);
    let bg = edge_median(&crop);
    let (cw, ch) = (crop.width() as usize, crop.height() as usize);
    let ink: Vec<bool> = (0..cw).map(|x| (0..ch).any(|y| max_diff(&crop.get_pixel(x as u32, y as u32).0, &bg) > 60.0)).collect();
    let first = ink.iter().position(|&v| v);
    let last = ink.iter().rposition(|&v| v);
    let (Some(f), Some(l)) = (first, last) else { return 0 };
    if ink.iter().filter(|&&v| v).count() < 4 {
        return 0;
    }
    let thresh = 4.max((min_frac * (y1 - y0) as f32) as i32);
    let (mut gaps, mut run) = (0, 0);
    for &v in &ink[f..=l] {
        if v {
            if run >= thresh {
                gaps += 1;
            }
            run = 0;
        } else {
            run += 1;
        }
    }
    gaps
}

fn refine_line(img: &RgbImage, line: &mut Line, ocr: &RapidOcr) {
    let (x0, y0, x1, y1) = line.bbox;
    let (ih, h) = (img.height() as i32, y1 - y0);
    if h < 6 || x1 - x0 < 8 {
        return;
    }
    let Some((spans, bg)) = word_spans(img, line.bbox, 0.24) else { return };
    if spans.len() == 1 && h >= 44 {
        return;
    }
    let pad = 4.max(10.min((0.25 * h as f32) as i32));
    let (sy0, sy1) = ((y0 - 2).max(0), (y1 + 2).min(ih));
    let scale = if h < 44 { 2.5f32.min(1.5f32.max(44.0 / h as f32)) } else { 1.0 };
    let (mut words, mut scores) = (Vec::new(), Vec::new());
    for (wx0, wx1) in &spans {
        let sub = crop_rgb(img, *wx0, sy0, *wx1, sy1);
        if sub.width() == 0 || sub.height() == 0 {
            continue;
        }
        let mut padded = RgbImage::from_pixel(sub.width() + 2 * pad as u32, sub.height() + 2 * pad as u32, Rgb(bg));
        imageops::replace(&mut padded, &sub, pad as i64, pad as i64);
        if scale > 1.0 {
            padded = imageops::resize(&padded, (padded.width() as f32 * scale) as u32, (padded.height() as f32 * scale) as u32, imageops::FilterType::CatmullRom);
        }
        let Ok((t, s)) = ocr.recognize(&padded) else { return };
        let t = t.trim().to_string();
        if t.is_empty() {
            return;
        }
        words.push(t);
        scores.push(s);
    }
    if words.is_empty() {
        return;
    }
    let avg = scores.iter().sum::<f64>() / scores.len() as f64;
    let min_req = if spans.len() == 1 { line.score } else { 0.55f64.max(line.score - 0.15) };
    if avg >= min_req {
        line.text = words.join(" ");
        line.score = avg;
    }
}

fn restore_spaces(img: &RgbImage, line: &mut Line) {
    let mut missing = ink_gaps(img, line.bbox, 0.22) - line.text.matches(' ').count() as i32;
    if missing <= 0 {
        return;
    }
    static SPLIT: Lazy<Regex> = Lazy::new(|| Regex::new(r"[.!?,;:…]").unwrap());
    let mut out: Vec<String> = Vec::new();
    for t in line.text.split(' ') {
        let chars: Vec<char> = t.chars().collect();
        let mut pieces: Vec<String> = Vec::new();
        if missing > 0 && chars.len() > 4 {
            // sentence punctuation glued to the next word: "GROWN!FEELS"
            let mut cur = String::new();
            for (i, &c) in chars.iter().enumerate() {
                cur.push(c);
                let next_two_alpha = chars.get(i + 1).map(|c| c.is_ascii_alphabetic()).unwrap_or(false)
                    && chars.get(i + 2).map(|c| c.is_ascii_alphabetic()).unwrap_or(false);
                if SPLIT.is_match(&c.to_string()) && next_two_alpha {
                    pieces.push(std::mem::take(&mut cur));
                }
            }
            pieces.push(cur);
        } else {
            pieces.push(t.to_string());
        }
        let short_head = pieces.len() > 1
            && pieces[..pieces.len() - 1].iter().any(|p| p.trim_matches(|c| ".!?,;:…".contains(c)).chars().count() < 2);
        if short_head {
            pieces = vec![t.to_string()];
        }
        let n_use = ((pieces.len() as i32 - 1).min(missing.max(0))) as usize;
        if n_use < pieces.len() - 1 {
            let tail = pieces.split_off(n_use).concat();
            pieces.push(tail);
        }
        missing -= n_use as i32;
        out.extend(pieces);
    }
    line.text = out.join(" ");
}

pub fn clean_ocr_text(text: &str) -> String {
    static DOTS: Lazy<Regex> = Lazy::new(|| Regex::new(r"\.{2,}").unwrap());
    let text = DOTS.replace_all(text, "...").to_string();
    let alpha: Vec<char> = text.chars().filter(|c| c.is_alphabetic()).collect();
    let mut text = text;
    if alpha.len() >= 6 && alpha.iter().filter(|c| c.is_uppercase()).count() as f32 / alpha.len() as f32 >= 0.62 {
        text = text
            .split(' ')
            .map(|t| {
                let letters: Vec<char> = t.chars().filter(|c| c.is_alphabetic()).collect();
                let lower = letters.iter().filter(|c| c.is_lowercase()).count();
                let upper = letters.iter().filter(|c| c.is_uppercase()).count();
                if (1..=5).contains(&letters.len()) && lower > upper { t.to_uppercase() } else { t.to_string() }
            })
            .collect::<Vec<_>>()
            .join(" ");
    }
    text.split(' ')
        .map(|t| {
            let letters: Vec<char> = t.chars().filter(|c| c.is_alphabetic()).collect();
            if letters.len() >= 3
                && letters[0].is_uppercase()
                && letters.iter().filter(|c| c.is_uppercase()).count() as f32 / letters.len() as f32 >= 0.65
            {
                t.to_uppercase()
            } else {
                t.to_string()
            }
        })
        .collect::<Vec<_>>()
        .join(" ")
}

pub fn recognize_boxes(img: &RgbImage, boxes: &[DetBox], cfg: &Settings, hulls: &[BBox]) -> Result<Vec<Line>, String> {
    let rec_mode = cfg.s("ocr_recognizer");
    let min_score = cfg.f("ocr_min_score");
    let sfx_min = min_score.min(0.20);
    let use_rapid = is_rapid_rec(&rec_mode);
    let rapid = get_ocr(if use_rapid { &rec_mode } else { "rapidocr_v4" }, cfg)?;
    let (h, w) = (img.height() as i32, img.width() as i32);
    let mut lines: Vec<Line> = Vec::new();

    let add_line = |lines: &mut Vec<Line>, b: BBox, text: &str, score: f64, is_sfx: bool| {
        let text = text.trim();
        let thresh = if is_sfx { sfx_min } else { min_score };
        if text.is_empty() || score < thresh || is_noise_text(text) {
            return;
        }
        if b.2 - b.0 < 10 || b.3 - b.1 < 8 {
            return;
        }
        let bubble = if is_sfx { None } else { enclosing_bubble(b, hulls) };
        for idx in 0..lines.len() {
            if iou(lines[idx].bbox, b) >= 0.45 {
                let ex = lines[idx].clone();
                if score > ex.score || (is_sfx && !ex.is_sfx) {
                    lines[idx] = Line { bbox: b, text: text.to_string(), score, is_sfx: is_sfx || ex.is_sfx, bubble_box: bubble.or(ex.bubble_box) };
                }
                return;
            }
        }
        lines.push(Line { bbox: b, text: text.to_string(), score, is_sfx, bubble_box: bubble });
    };

    for (bx0, by0, bx1, by1, kind) in boxes {
        let (x0, y0, x1, y1) = ((*bx0).max(0), (*by0).max(0), (*bx1).min(w), (*by1).min(h));
        if x1 <= x0 || y1 <= y0 {
            continue;
        }
        let sub = crop_rgb(img, x0, y0, x1, y1);
        if kind == "sfx" {
            let subs = if use_rapid { split_multiline_boxes(img, (x0, y0, x1, y1)) } else { vec![(x0, y0, x1, y1)] };
            let (mut texts, mut scores) = (Vec::new(), Vec::new());
            for b in subs {
                let c = crop_rgb(img, b.0, b.1, b.2, b.3);
                if c.width() == 0 {
                    continue;
                }
                let (t, s) = recognize_box_crop(&c, cfg, Some(&rapid))?;
                if !t.trim().is_empty() && s >= sfx_min {
                    texts.push(t.trim().to_string());
                    scores.push(s);
                }
            }
            if texts.is_empty() && use_rapid {
                for (_q, t, s) in rapid.run(&sub)? {
                    if !t.trim().is_empty() && s >= sfx_min {
                        texts.push(t.trim().to_string());
                        scores.push(s);
                    }
                }
            }
            if !texts.is_empty() {
                add_line(&mut lines, (x0, y0, x1, y1), &texts.join(" "), scores.iter().sum::<f64>() / scores.len() as f64, true);
            }
            continue;
        }
        if kind == "bubble" && use_rapid {
            for (q, t, s) in rapid.run(&sub)? {
                let lx0 = q.iter().map(|p| p.0).fold(f32::MAX, f32::min);
                let ly0 = q.iter().map(|p| p.1).fold(f32::MAX, f32::min);
                let lx1 = q.iter().map(|p| p.0).fold(f32::MIN, f32::max);
                let ly1 = q.iter().map(|p| p.1).fold(f32::MIN, f32::max);
                add_line(&mut lines, (x0 + lx0 as i32, y0 + ly0 as i32, x0 + lx1 as i32, y0 + ly1 as i32), &t, s, false);
            }
            continue;
        }
        let padded = crop_rgb(img, x0 - 2, y0 - 2, x1 + 2, y1 + 2);
        let (t, s) = recognize_box_crop(&padded, cfg, Some(&rapid))?;
        add_line(&mut lines, (x0, y0, x1, y1), &t, s, false);
    }

    let do_refine = cfg.b("ocr_word_refine") && use_rapid && rec_mode != "ppocr_v5_ko";
    let do_clean = cfg.b("ocr_clean_text") && !matches!(rec_mode.as_str(), "ppocr_v5_ko" | "manga_ocr");
    for l in lines.iter_mut() {
        if do_refine {
            refine_line(img, l, &rapid);
            restore_spaces(img, l);
        }
        if do_clean {
            l.text = clean_ocr_text(&l.text);
        }
    }
    lines.sort_by_key(|l| (l.bbox.1, l.bbox.0));
    Ok(lines)
}

/// OCR of a user-drawn box.
pub fn ocr_region(img: &RgbImage, bx: BBox, cfg: &Settings) -> Result<(String, f64), String> {
    let (w, h) = (img.width() as i32, img.height() as i32);
    let (mut x0, mut x1) = (bx.0.clamp(0, w), bx.2.clamp(0, w));
    let (mut y0, mut y1) = (bx.1.clamp(0, h), bx.3.clamp(0, h));
    if x0 > x1 { std::mem::swap(&mut x0, &mut x1); }
    if y0 > y1 { std::mem::swap(&mut y0, &mut y1); }
    if x1 - x0 < 8 || y1 - y0 < 6 {
        return Ok((String::new(), 0.0));
    }
    let rec_mode = cfg.s("ocr_recognizer");
    let use_rapid = is_rapid_rec(&rec_mode);
    let _g = OCR_LOCK.lock();
    let rapid = get_ocr(if use_rapid { &rec_mode } else { "rapidocr_v4" }, cfg)?;
    let subs = if use_rapid { split_multiline_boxes(img, (x0, y0, x1, y1)) } else { vec![(x0, y0, x1, y1)] };
    let (mut texts, mut scores) = (Vec::new(), Vec::new());
    for b in subs {
        let sub = crop_rgb(img, b.0, b.1, b.2, b.3);
        if sub.width() == 0 {
            continue;
        }
        let (t, s) = recognize_box_crop(&sub, cfg, Some(&rapid))?;
        if !t.trim().is_empty() {
            texts.push(t.trim().to_string());
            scores.push(s);
        }
    }
    if texts.is_empty() && use_rapid {
        for (_q, t, s) in rapid.run(&crop_rgb(img, x0, y0, x1, y1))? {
            if !t.trim().is_empty() {
                texts.push(t.trim().to_string());
                scores.push(s);
            }
        }
    }
    let mut joined = texts.join(" ").trim().to_string();
    if !joined.is_empty() && cfg.b("ocr_clean_text") && !matches!(rec_mode.as_str(), "ppocr_v5_ko" | "manga_ocr") {
        joined = clean_ocr_text(&joined);
    }
    let avg = if scores.is_empty() { 0.0 } else { scores.iter().sum::<f64>() / scores.len() as f64 };
    Ok((joined, avg))
}

// ---------------------------------------------------------------------------
// Grouping and analysis
// ---------------------------------------------------------------------------

pub fn group_lines(lines: &[Line]) -> Vec<Block> {
    let n = lines.len();
    let mut parent: Vec<usize> = (0..n).collect();
    fn find(p: &mut Vec<usize>, mut a: usize) -> usize {
        while p[a] != a {
            p[a] = p[p[a]];
            a = p[a];
        }
        a
    }
    for i in 0..n {
        let a = lines[i].bbox;
        let (ha, wa) = ((a.3 - a.1) as f64, (a.2 - a.0) as f64);
        for j in i + 1..n {
            if lines[i].is_sfx != lines[j].is_sfx {
                continue;
            }
            if let (Some(bi), Some(bj)) = (lines[i].bubble_box, lines[j].bubble_box) {
                if bi != bj {
                    continue;
                }
            }
            let b = lines[j].bbox;
            let (hb, wb) = ((b.3 - b.1) as f64, (b.2 - b.0) as f64);
            if ha <= 0.0 || hb <= 0.0 || !(0.55 < ha / hb && ha / hb < 1.8) {
                continue;
            }
            let vgap = (a.1.max(b.1) - a.3.min(b.3)) as f64;
            let hov = (a.2.min(b.2) - a.0.max(b.0)) as f64;
            let vov = (a.3.min(b.3) - a.1.max(b.1)) as f64;
            let hgap = (a.0.max(b.0) - a.2.min(b.2)) as f64;
            let mn = ha.min(hb);
            let stacked = (vgap <= 0.8 * mn && hov > 0.25 * wa.min(wb)) || (vgap <= 1.05 * mn && hov > 0.45 * wa.min(wb));
            let same_row = vov > 0.5 * mn && hgap <= 0.8 * mn;
            if stacked || same_row {
                let (ri, rj) = (find(&mut parent, i), find(&mut parent, j));
                parent[ri] = rj;
            }
        }
    }
    let mut groups: Vec<(usize, Vec<Line>)> = Vec::new();
    for i in 0..n {
        let r = find(&mut parent, i);
        match groups.iter_mut().find(|g| g.0 == r) {
            Some(g) => g.1.push(lines[i].clone()),
            None => groups.push((r, vec![lines[i].clone()])),
        }
    }
    struct Tmp {
        y0: i32,
        x0: i32,
        bbox: BBox,
        text: String,
        lh: f64,
        lines: Vec<Line>,
    }
    let mut blocks: Vec<Tmp> = Vec::new();
    for (_, mut g) in groups {
        g.sort_by(|a, b| ((a.bbox.1 + a.bbox.3) as f64).partial_cmp(&((b.bbox.1 + b.bbox.3) as f64)).unwrap());
        let mut rows: Vec<Vec<Line>> = Vec::new();
        let mut cur = vec![g[0].clone()];
        for l in g.iter().skip(1) {
            let c0 = (cur[0].bbox.1 + cur[0].bbox.3) as f64 / 2.0;
            let c1 = (l.bbox.1 + l.bbox.3) as f64 / 2.0;
            if (c1 - c0).abs() < 0.5 * (cur[0].bbox.3 - cur[0].bbox.1) as f64 {
                cur.push(l.clone());
            } else {
                rows.push(std::mem::take(&mut cur));
                cur = vec![l.clone()];
            }
        }
        rows.push(cur);
        let mut ordered: Vec<Line> = Vec::new();
        for mut r in rows {
            r.sort_by_key(|l| l.bbox.0);
            ordered.extend(r);
        }
        let x0 = ordered.iter().map(|l| l.bbox.0).min().unwrap();
        let y0 = ordered.iter().map(|l| l.bbox.1).min().unwrap();
        let x1 = ordered.iter().map(|l| l.bbox.2).max().unwrap();
        let y1 = ordered.iter().map(|l| l.bbox.3).max().unwrap();
        let mut hs: Vec<f64> = ordered.iter().map(|l| (l.bbox.3 - l.bbox.1) as f64).collect();
        hs.sort_by(|a, b| a.partial_cmp(b).unwrap());
        let m = hs.len();
        let lh = if m % 2 == 1 { hs[m / 2] } else { (hs[m / 2 - 1] + hs[m / 2]) / 2.0 };
        let text = ordered.iter().map(|l| l.text.clone()).collect::<Vec<_>>().join(" ");
        blocks.push(Tmp { y0, x0, bbox: (x0, y0, x1, y1), text, lh, lines: ordered });
    }
    blocks.sort_by_key(|b| (b.y0, b.x0));
    blocks
        .into_iter()
        .enumerate()
        .map(|(i, b)| {
            let is_sfx = b.lines.iter().any(|l| l.is_sfx);
            let bubble = b.lines.iter().find_map(|l| l.bubble_box);
            let mut blk = Block::new(i as i32, b.bbox, b.text.clone(), b.lh, b.lines);
            blk.bubble_box = bubble;
            if is_sfx {
                let c = sfx::classify_sfx(&b.text, None);
                blk.sfx_cat = if c == "dialogue" { "impact".into() } else { c };
            }
            blk
        })
        .collect()
}

fn fill_poly_rect(m: &mut GrayImage, a: i32, b: i32, c: i32, d: i32) {
    fill_rect(m, a, b, c, d, 255);
}

pub fn analyze_block(img: &RgbImage, blk: &mut Block, cfg: &Settings) {
    let (iw, ih) = (img.width() as i32, img.height() as i32);
    let (x0, y0, x1, y1) = blk.bbox;
    let flat_thresh = cfg.f("inpaint_flat_thresh");
    let lh = blk.line_h;
    let pad = 8.max(22.min((0.4 * lh) as i32));
    let (rx0, ry0) = ((x0 - pad).max(0), (y0 - pad).max(0));
    let (rx1, ry1) = ((x1 + pad).min(iw), (y1 + pad).min(ih));
    let roi = crop_rgb(img, rx0, ry0, rx1, ry1);
    let (rw, rh) = (roi.width() as usize, roi.height() as usize);
    if rw == 0 || rh == 0 {
        blk.mask = Some(GrayImage::new(1, 1));
        blk.roi = (rx0, ry0, rx1.max(rx0 + 1), ry1.max(ry0 + 1));
        blk.avail = blk.bbox;
        return;
    }

    let mut tm = GrayImage::new(rw as u32, rh as u32);
    for l in &blk.lines {
        let (a, b, c, d) = l.bbox;
        fill_poly_rect(&mut tm, a - rx0 - 6, b - ry0 - 6, c - rx0 + 6, d - ry0 + 6);
    }
    if blk.lines.is_empty() {
        fill_poly_rect(&mut tm, x0 - rx0 - 6, y0 - ry0 - 6, x1 - rx0 + 6, y1 - ry0 + 6);
    }
    let ring_pad = 5.max(12.min((0.25 * lh) as usize as i32)) as usize;
    let near = dilate_rect(&tm, ring_pad * 2 + 1, ring_pad * 2 + 1);
    let pix = |i: usize| roi.get_pixel((i % rw) as u32, (i / rw) as u32).0;
    let collect = |pred: &dyn Fn(usize) -> bool| -> Vec<[u8; 3]> { (0..rw * rh).filter(|&i| pred(i)).map(pix).collect() };
    let mut ring = collect(&|i| near.as_raw()[i] > 0 && tm.as_raw()[i] == 0);
    if ring.len() < 40 {
        ring = collect(&|i| tm.as_raw()[i] == 0);
    }
    if ring.len() < 40 {
        blk.flat = false;
        ring = collect(&|_| true);
    }
    let mut bg = [0f32; 3];
    for c in 0..3 {
        let mut v: Vec<u8> = ring.iter().map(|p| p[c]).collect();
        bg[c] = median_u8(&mut v);
    }
    let d_ring: Vec<f32> = ring.iter().map(|p| max_diff(p, &bg)).collect();
    let ring_span = if ring.len() >= 40 {
        (0..3)
            .map(|c| {
                let mut v: Vec<f32> = ring.iter().map(|p| p[c] as f32).collect();
                let hi = percentile(&mut v, 95.0);
                let lo = percentile(&mut v, 5.0);
                hi - lo
            })
            .fold(0.0, f32::max)
    } else {
        999.0
    };
    let frac_close = d_ring.iter().filter(|&&d| d < 16.0).count() as f64 / d_ring.len().max(1) as f64;
    blk.flat = ring.len() >= 40 && frac_close >= flat_thresh && ring_span < 14.0;
    let bg_rgb = [bg[0] as u8, bg[1] as u8, bg[2] as u8];
    blk.bg = bg_rgb;
    let bg_lum = 0.299 * bg_rgb[0] as f64 + 0.587 * bg_rgb[1] as f64 + 0.114 * bg_rgb[2] as f64;
    blk.auto = blk.flat && (bg_lum > 200.0 || bg_lum < 60.0);

    let diff: Vec<f32> = (0..rw * rh).map(|i| max_diff(&pix(i), &bg)).collect();
    let tmb: Vec<bool> = tm.as_raw().iter().map(|&v| v > 0).collect();
    let mut core: Vec<bool> = if blk.flat { (0..rw * rh).map(|i| diff[i] > 40.0 && tmb[i]).collect() } else { tmb.clone() };
    if blk.flat {
        let m = (0.5 * lh) as i32;
        let nonbg: Vec<bool> = diff.iter().map(|&d| d > 40.0).collect();
        let (labels, stats) = connected_components(&nonbg, rw, rh, true);
        let (lx0, ly0, lx1, ly1) = (x0 - rx0 - m, y0 - ry0 - m, x1 - rx0 + m, y1 - ry0 + m);
        let mut take = vec![false; stats.len()];
        for (c, st) in stats.iter().enumerate().skip(1) {
            if st.x >= lx0 && st.y >= ly0 && st.x + st.w <= lx1 && st.y + st.h <= ly1 && (st.w as f64) < 2.5 * lh && (st.h as f64) < 2.5 * lh {
                take[c] = true;
            }
        }
        for i in 0..rw * rh {
            if labels[i] > 0 && take[labels[i] as usize] {
                core[i] = true;
            }
        }
    }
    let core_img = GrayImage::from_fn(rw as u32, rh as u32, |x, y| Luma([if core[y as usize * rw + x as usize] { 255 } else { 0 }]));
    let mut mask = dilate_rect(&core_img, 5, 5); // two 3x3 iterations
    if !blk.flat {
        let td = dilate_rect(&tm, 3, 3);
        for (m, t) in mask.iter_mut().zip(td.as_raw().iter()) {
            if *t == 0 {
                *m = 0;
            }
        }
    }
    blk.mask = Some(mask);
    blk.roi = (rx0, ry0, rx1, ry1);

    // original text colour
    let sel: Vec<usize> = (0..rw * rh).filter(|&i| diff[i] > 40.0 && tmb[i]).collect();
    if sel.len() > 10 {
        let mut d_sel: Vec<f32> = sel.iter().map(|&i| diff[i]).collect();
        let thr = percentile(&mut d_sel, 60.0);
        let px: Vec<[u8; 3]> = sel.iter().filter(|&&i| diff[i] >= thr).map(|&i| pix(i)).collect();
        let mut col = [0u8; 3];
        for c in 0..3 {
            let mut v: Vec<u8> = px.iter().map(|p| p[c]).collect();
            col[c] = median_u8(&mut v) as u8;
        }
        blk.color = col;
    } else {
        blk.color = if bg_lum > 140.0 { [0, 0, 0] } else { [255, 255, 255] };
    }

    // free space
    let (ex, ey) = ((0.2 * (x1 - x0) as f64) as i32 + 4, (0.2 * (y1 - y0) as f64) as i32 + 4);
    let (cx0, cy0, cx1, cy1) = ((x0 - ex).max(0), (y0 - ey).max(0), (x1 + ex).min(iw), (y1 + ey).min(ih));
    let crop = crop_rgb(img, cx0, cy0, cx1, cy1);
    let (cw, ch) = (crop.width() as usize, crop.height() as usize);
    let similar: Vec<bool> = crop.pixels().map(|p| max_diff(&p.0, &bg) < 30.0).collect();
    let (labels, stats) = connected_components(&similar, cw, ch, false);
    let mut avail = (x0, y0, x1, y1);
    if stats.len() > 1 {
        let mut counts = vec![0usize; stats.len()];
        for y in 0..ch as i32 {
            for x in 0..cw as i32 {
                let (gx, gy) = (x + cx0, y + cy0);
                let in_outer = gx >= x0 - 4 && gx <= x1 + 4 && gy >= y0 - 4 && gy <= y1 + 4;
                let in_inner = gx >= x0 && gx <= x1 && gy >= y0 && gy <= y1;
                let i = y as usize * cw + x as usize;
                if in_outer && !in_inner && similar[i] && labels[i] > 0 {
                    counts[labels[i] as usize] += 1;
                }
            }
        }
        if let Some((lab, &n)) = counts.iter().enumerate().skip(1).max_by_key(|(_, &n)| n) {
            if n > 0 {
                let st = stats[lab];
                avail = (x0.min(cx0 + st.x), y0.min(cy0 + st.y), x1.max(cx0 + st.x + st.w), y1.max(cy0 + st.y + st.h));
            }
        }
    }
    if blk.sfx_cat != "dialogue" {
        blk.flat = false;
    }
    if let Some((bx0, by0, bx1, by1)) = blk.bubble_box {
        let inset_x = 6.max((0.08 * (bx1 - bx0) as f64) as i32);
        let inset_y = 6.max((0.08 * (by1 - by0) as f64) as i32);
        let (ibx0, iby0) = (x0.min(bx0 + inset_x), y0.min(by0 + inset_y));
        let (ibx1, iby1) = (x1.max(bx1 - inset_x), y1.max(by1 - inset_y));
        if ibx1 > ibx0 && iby1 > iby0 {
            avail = (ibx0.max(avail.0.min(x0)), iby0.max(avail.1.min(y0)), ibx1.min(avail.2.max(x1)), iby1.min(avail.3.max(y1)));
            if avail == (x0, y0, x1, y1) {
                avail = (ibx0, iby0, ibx1, iby1);
            }
        }
    }
    blk.avail = avail;
}

// ---------------------------------------------------------------------------
// Seams and scanning
// ---------------------------------------------------------------------------

type SeamEntry = (i32, Vec<Block>);
static SEAM_CACHE: Lazy<Mutex<HashMap<(String, String), SeamEntry>>> = Lazy::new(|| Mutex::new(HashMap::new()));

pub fn clear_seam_cache() {
    SEAM_CACHE.lock().clear();
}

pub fn drop_seams_of(page_id: &str) {
    SEAM_CACHE.lock().retain(|(a, b), _| a != page_id && b != page_id);
}

fn boxes_overlap(a: BBox, b: BBox, min_ratio: f64) -> bool {
    let ix = (a.2.min(b.2) - a.0.max(b.0)).max(0);
    let iy = (a.3.min(b.3) - a.1.max(b.1)).max(0);
    if ix <= 0 || iy <= 0 {
        return false;
    }
    let inter = (ix * iy) as f64;
    let aa = ((a.2 - a.0) * (a.3 - a.1)).max(1) as f64;
    let ba = ((b.2 - b.0) * (b.3 - b.1)).max(1) as f64;
    inter / aa.min(ba) >= min_ratio
}

fn shift_block(b: &Block, dy: i32, side: &str, key: &str) -> Block {
    let mv = |x: BBox| (x.0, x.1 + dy, x.2, x.3 + dy);
    let mut n = b.clone();
    n.bbox = mv(b.bbox);
    n.lines = b
        .lines
        .iter()
        .map(|l| Line { bbox: mv(l.bbox), bubble_box: l.bubble_box.map(mv), ..l.clone() })
        .collect();
    n.avail = mv(b.avail);
    n.roi = mv(b.roi);
    n.bubble_box = b.bubble_box.map(mv);
    n.strokes = Vec::new();
    n.seam = side.to_string();
    n.seam_key = key.to_string();
    n
}

fn detect_lines(img: &RgbImage, cfg: &Settings) -> Result<Vec<Line>, String> {
    let mut hulls = Vec::new();
    let boxes = detect_boxes(img, cfg, &mut hulls)?;
    recognize_boxes(img, &boxes, cfg, &hulls)
}

fn get_seam_blocks(prev: &Arc<Page>, next: &Arc<Page>, force: bool, cfg: &Settings) -> Result<(i32, Vec<Block>), String> {
    if prev.width != next.width {
        return Ok((0, vec![]));
    }
    let ovl = SEAM_OVL.min(prev.height as i32).min(next.height as i32);
    if ovl < 40 {
        return Ok((0, vec![]));
    }
    let key = (prev.id.clone(), next.id.clone());
    if !force {
        if let Some(e) = SEAM_CACHE.lock().get(&key) {
            return Ok(e.clone());
        }
    }
    let (pi, ni) = (prev.img(), next.img());
    let top = crop_rgb(&pi, 0, pi.height() as i32 - ovl, pi.width() as i32, pi.height() as i32);
    let bot = crop_rgb(&ni, 0, 0, ni.width() as i32, ovl);
    let seam = crate::imgops::vstack(&[&top, &bot]);
    let lines = detect_lines(&seam, cfg)?;
    let blocks = group_lines(&lines);
    let mut crossing = Vec::new();
    for mut b in blocks {
        if b.bbox.1 < ovl + 8 && b.bbox.3 > ovl - 8 {
            analyze_block(&seam, &mut b, cfg);
            crossing.push(b);
        }
    }
    SEAM_CACHE.lock().insert(key, (ovl, crossing.clone()));
    Ok((ovl, crossing))
}

/// OCR + analyze a page. `force` re-runs detection; otherwise an existing scan is reused.
pub fn scan_page(page: &Arc<Page>, force: bool, prev: Option<&Arc<Page>>, next: Option<&Arc<Page>>, cfg: &Settings) -> Result<(), String> {
    let neighbors = (prev.map(|p| p.id.clone()), next.map(|p| p.id.clone()));
    let mut st = page.state.lock();
    if st.blocks.is_some() && !force {
        return Ok(());
    }
    let img = page.img();
    let lines = {
        let _g = OCR_LOCK.lock();
        if st.det_boxes.is_none() || force {
            let mut hulls = Vec::new();
            st.det_boxes = Some(detect_boxes(&img, cfg, &mut hulls)?);
            st.bubble_hulls = Some(hulls);
        }
        recognize_boxes(&img, st.det_boxes.as_ref().unwrap(), cfg, st.bubble_hulls.as_deref().unwrap_or(&[]))?
    };
    let mut blocks = group_lines(&lines);
    for b in blocks.iter_mut() {
        analyze_block(&img, b, cfg);
    }
    if cfg.b("stitch_seams") {
        let (w, h) = (page.width, page.height as i32);
        let mut seam_blocks: Vec<Block> = Vec::new();
        if let Some(p) = prev {
            if p.width == w {
                let _g = OCR_LOCK.lock();
                let (ovl, sb) = get_seam_blocks(p, page, force, cfg)?;
                for (idx, b) in sb.iter().enumerate() {
                    seam_blocks.push(shift_block(b, -ovl, "top", &format!("{}:{}:{}", p.id, page.id, idx)));
                }
            }
        }
        if let Some(n) = next {
            if n.width == w {
                let _g = OCR_LOCK.lock();
                let (ovl, sb) = get_seam_blocks(page, n, force, cfg)?;
                for (idx, b) in sb.iter().enumerate() {
                    seam_blocks.push(shift_block(b, h - ovl, "bottom", &format!("{}:{}:{}", page.id, n.id, idx)));
                }
            }
        }
        if !seam_blocks.is_empty() {
            let mut kept: Vec<Block> = blocks.into_iter().filter(|b| !seam_blocks.iter().any(|s| boxes_overlap(b.bbox, s.bbox, 0.12))).collect();
            kept.extend(seam_blocks);
            kept.sort_by_key(|b| (b.bbox.1, b.bbox.0));
            for (i, b) in kept.iter_mut().enumerate() {
                b.id = i as i32;
            }
            blocks = kept;
        }
    }
    sfx::sync_blocks_sfx(&mut blocks);
    for b in blocks.iter_mut() {
        if b.sfx_cat != sfx::DEFAULT_SFX_CAT {
            b.auto = cfg.b("det_include_sfx");
        }
    }
    st.blocks = Some(blocks);
    st.seam_neighbors = Some(neighbors);
    st.manual.clear();
    st.erase_cache = None;
    Ok(())
}

pub fn detect_page(page: &Arc<Page>, force: bool, cfg: &Settings) -> Result<Vec<DetBox>, String> {
    let mut st = page.state.lock();
    if let Some(b) = &st.det_boxes {
        if !force {
            return Ok(b.clone());
        }
    }
    let img = page.img();
    let mut hulls = Vec::new();
    let boxes = {
        let _g = OCR_LOCK.lock();
        detect_boxes(&img, cfg, &mut hulls)?
    };
    st.det_boxes = Some(boxes.clone());
    st.bubble_hulls = Some(hulls);
    if force {
        st.blocks = None;
        st.manual.clear();
        st.erase_cache = None;
    }
    Ok(boxes)
}
