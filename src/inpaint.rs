//! Cleaning a bubble off a page: mask preparation, flat fill / Telea, optional neural
//! inpainting (LaMa or MI-GAN through tract), feathered compositing and a byte-bounded cache.

use crate::config::{is_model_ready, model_file_path, Cfg, Settings};
use crate::engine::Net;
use crate::imgops::{crop_rgb, distance_inside, dilate_rect};
use crate::model::Block;
use crate::telea::inpaint_telea;
use image::{imageops, GrayImage, Luma, RgbImage};
use once_cell::sync::Lazy;
use parking_lot::Mutex;
use sha2::{Digest, Sha256};
use std::collections::VecDeque;
use std::sync::Arc;
use tract_onnx::prelude::*;

const MAX_CACHE_ENTRIES: usize = 96;
const MAX_CACHE_BYTES: usize = 256 * 1024 * 1024;

type CacheVal = (Arc<RgbImage>, String);
static CACHE: Lazy<Mutex<VecDeque<(String, CacheVal)>>> = Lazy::new(|| Mutex::new(VecDeque::new()));

pub fn clear_inpaint_cache() {
    CACHE.lock().clear();
}

fn cache_get(key: &str) -> Option<CacheVal> {
    CACHE.lock().iter().find(|(k, _)| k == key).map(|(_, v)| v.clone())
}

fn cache_put(key: String, v: CacheVal) {
    let mut c = CACHE.lock();
    c.retain(|(k, _)| *k != key);
    c.push_back((key, v));
    let mut total: usize = c.iter().map(|(_, v)| v.0.as_raw().len()).sum();
    while c.len() > 1 && (c.len() > MAX_CACHE_ENTRIES || total > MAX_CACHE_BYTES) {
        if let Some((_, v)) = c.pop_front() {
            total -= v.0.as_raw().len();
        }
    }
}

pub fn dilate_mask(m: &GrayImage, px: i32) -> GrayImage {
    if px <= 0 {
        return m.clone();
    }
    let k = (px * 2 + 1) as usize;
    dilate_rect(m, k, k)
}

pub fn feather_alpha(m: &GrayImage, px: i32) -> Vec<f32> {
    if px <= 0 {
        return m.as_raw().iter().map(|&v| if v > 0 { 1.0 } else { 0.0 }).collect();
    }
    distance_inside(m).iter().zip(m.as_raw()).map(|(d, &v)| if v > 0 { (d / px as f32).clamp(0.0, 1.0) } else { 0.0 }).collect()
}

fn neural_net(engine_key: &str, file: &str) -> Option<Arc<Net>> {
    if !is_model_ready(engine_key) {
        return None;
    }
    Net::open(&model_file_path(engine_key, file)).ok()
}

fn lama(crop: &RgbImage, mask: &GrayImage, size: u32, strength: f32) -> Option<RgbImage> {
    let net = neural_net("lama_onnx", "lama_fp32.onnx")?;
    let (w, h) = (crop.width(), crop.height());
    if w == 0 || h == 0 {
        return None;
    }
    let scale = size as f32 / w.max(h) as f32;
    let (nw, nh) = (((w as f32 * scale).round() as u32).max(1), ((h as f32 * scale).round() as u32).max(1));
    let img = imageops::resize(crop, nw, nh, imageops::FilterType::Triangle);
    let msk = imageops::resize(mask, nw, nh, imageops::FilterType::Nearest);
    let (y0, x0) = ((size - nh) / 2, (size - nw) / 2);
    let s = size as usize;
    let mut image_in = vec![0f32; 3 * s * s];
    let mut mask_in = vec![0f32; s * s];
    for y in 0..s as i64 {
        for x in 0..s as i64 {
            // reflect-101 padding around the letterboxed picture
            let rx = reflect101(x - x0 as i64, nw as i64);
            let ry = reflect101(y - y0 as i64, nh as i64);
            let p = img.get_pixel(rx as u32, ry as u32).0;
            for c in 0..3 {
                image_in[c * s * s + y as usize * s + x as usize] = p[c] as f32 / 255.0;
            }
        }
    }
    for y in 0..nh {
        for x in 0..nw {
            if msk.get_pixel(x, y).0[0] > 0 {
                mask_in[(y + y0) as usize * s + (x + x0) as usize] = 1.0;
            }
        }
    }
    let ti = Tensor::from_shape(&[1, 3, s, s], &image_in).ok()?;
    let tm = Tensor::from_shape(&[1, 1, s, s], &mask_in).ok()?;
    let outs = net.run_tensors(vec![ti, tm]).ok()?;
    let (shape, data) = outs.first()?;
    if shape.len() < 4 || data.len() < 3 * s * s {
        return None;
    }
    let maxv = data.iter().cloned().fold(f32::MIN, f32::max);
    let minv = data.iter().cloned().fold(f32::MAX, f32::min);
    let scale255 = maxv <= 1.5 && minv >= -0.1;
    let mut res = RgbImage::new(nw, nh);
    for y in 0..nh {
        for x in 0..nw {
            let mut px = [0u8; 3];
            for c in 0..3 {
                let v = data[c * s * s + (y + y0) as usize * s + (x + x0) as usize];
                px[c] = (if scale255 { v * 255.0 } else { v }).round().clamp(0.0, 255.0) as u8;
            }
            res.put_pixel(x, y, image::Rgb(px));
        }
    }
    let mut out = imageops::resize(&res, w, h, imageops::FilterType::Triangle);
    blend_strength(&mut out, crop, mask, strength);
    Some(out)
}

fn reflect101(i: i64, n: i64) -> i64 {
    if n <= 1 {
        return 0;
    }
    let period = 2 * (n - 1);
    let mut m = i.rem_euclid(period);
    if m >= n {
        m = period - m;
    }
    m
}

fn blend_strength(out: &mut RgbImage, orig: &RgbImage, mask: &GrayImage, strength: f32) {
    if strength >= 1.0 {
        return;
    }
    for (x, y, p) in out.enumerate_pixels_mut() {
        let a = if mask.get_pixel(x, y).0[0] > 0 { strength } else { 0.0 };
        let o = orig.get_pixel(x, y).0;
        for c in 0..3 {
            p.0[c] = (o[c] as f32 * (1.0 - a) + p.0[c] as f32 * a).round() as u8;
        }
    }
}

fn migan(crop: &RgbImage, mask: &GrayImage, strength: f32) -> Option<RgbImage> {
    let net = neural_net("migan_onnx", "migan_pipeline_v2.onnx")?;
    let (w, h) = (crop.width() as usize, crop.height() as usize);
    let mut img = vec![0u8; 3 * w * h];
    for (x, y, p) in crop.enumerate_pixels() {
        for c in 0..3 {
            img[c * w * h + y as usize * w + x as usize] = p.0[c];
        }
    }
    let msk: Vec<u8> = mask.as_raw().iter().map(|&v| if v > 0 { 0 } else { 255 }).collect();
    let ti = Tensor::from_shape(&[1, 3, h, w], &img).ok()?;
    let tm = Tensor::from_shape(&[1, 1, h, w], &msk).ok()?;
    let outs = net.run_tensors(vec![ti, tm]).ok()?;
    let (_, data) = outs.first()?;
    if data.len() < 3 * w * h {
        return None;
    }
    let mut out = RgbImage::new(w as u32, h as u32);
    for y in 0..h {
        for x in 0..w {
            let mut px = [0u8; 3];
            for c in 0..3 {
                px[c] = data[c * w * h + y * w + x].round().clamp(0.0, 255.0) as u8;
            }
            out.put_pixel(x as u32, y as u32, image::Rgb(px));
        }
    }
    blend_strength(&mut out, crop, mask, strength);
    Some(out)
}

pub fn neural_available(engine: &str) -> bool {
    let lama_ok = is_model_ready("lama_onnx");
    let migan_ok = is_model_ready("migan_onnx");
    match engine {
        "lama_onnx" => lama_ok || migan_ok,
        "migan_onnx" => migan_ok || lama_ok,
        _ => lama_ok || migan_ok,
    }
}

pub struct Cleaned {
    pub image: RgbImage,
    pub mask: GrayImage,
    pub engine: String,
}

/// Clean one bubble off `page` (RGB). Returns a new full-page image.
pub fn clean_bubble(page: &RgbImage, block: &Block, clean_mode: Option<&str>, cfg: &Settings) -> Cleaned {
    let engine = cfg.s("inpaint_engine");
    let engine = if engine.is_empty() { "auto_hybrid".to_string() } else { engine };
    let mode = clean_mode
        .map(|s| s.to_string())
        .or_else(|| if block.clean_mode.is_empty() { None } else { Some(block.clean_mode.clone()) })
        .unwrap_or_else(|| cfg.s("inpaint_clean_mode"));
    let (w, h) = (page.width() as i32, page.height() as i32);
    if mode == "floating" {
        return Cleaned { image: page.clone(), mask: GrayImage::new(page.width(), page.height()), engine: "opencv".into() };
    }
    let mut dilate = cfg.i("inpaint_mask_dilate") as i32;
    if !block.flat || !matches!(block.sfx_cat.as_str(), "" | "dialogue") {
        dilate = (dilate + 8).max(13);
    }
    let feather = cfg.i("inpaint_feather") as i32;
    let pad = cfg.i("inpaint_crop_pad") as i32;
    let size = (cfg.i("inpaint_size") as u32).clamp(128, 1024);
    let strength = cfg.f("inpaint_strength") as f32;

    let mut use_neural = match mode.as_str() {
        "flat" => false,
        "neural" => true,
        _ => matches!(engine.as_str(), "lama_onnx" | "migan_onnx") || (engine == "auto_hybrid" && !block.flat),
    };
    if engine == "auto_hybrid" && block.flat && mode != "neural" {
        use_neural = false;
    }
    if use_neural && !neural_available(&engine) {
        use_neural = false;
    }

    let (x0, y0, x1, y1) = block.bbox;
    let roi = if block.roi == (0, 0, 0, 0) { block.bbox } else { block.roi };
    let (rx0, ry0, rx1, ry1) = roi;
    let (mut cx0, mut cy0, mut cx1, mut cy1) = ((x0 - pad).max(0), (y0 - pad).max(0), (x1 + pad).min(w), (y1 + pad).min(h));
    if !block.strokes.is_empty() {
        cx0 = cx0.min((rx0 - dilate).max(0));
        cy0 = cy0.min((ry0 - dilate).max(0));
        cx1 = cx1.max((rx1 + dilate).min(w));
        cy1 = cy1.max((ry1 + dilate).min(h));
    }
    let crop = crop_rgb(page, cx0, cy0, cx1, cy1);
    let (cw, ch) = (crop.width(), crop.height());
    let mut mask = GrayImage::new(cw.max(1), ch.max(1));
    if let Some(bm) = &block.mask {
        if bm.width() > 0 && bm.height() > 0 {
            let (rw, rh) = ((rx1 - rx0).max(1) as u32, (ry1 - ry0).max(1) as u32);
            let bm = if bm.width() != rw || bm.height() != rh { imageops::resize(bm, rw, rh, imageops::FilterType::Nearest) } else { bm.clone() };
            let (ix0, iy0, ix1, iy1) = (rx0.max(cx0), ry0.max(cy0), rx1.min(cx1), ry1.min(cy1));
            if ix1 > ix0 && iy1 > iy0 {
                for y in iy0..iy1 {
                    for x in ix0..ix1 {
                        let v = bm.get_pixel((x - rx0) as u32, (y - ry0) as u32).0[0];
                        if v > 0 {
                            mask.put_pixel((x - cx0) as u32, (y - cy0) as u32, Luma([v]));
                        }
                    }
                }
            }
        }
    }
    let mut mask_d = dilate_mask(&mask, dilate);
    if let Some(keep) = &block.keep {
        if keep.width() as i32 == rx1 - rx0 && keep.height() as i32 == ry1 - ry0 {
            let (ix0, iy0, ix1, iy1) = (rx0.max(cx0), ry0.max(cy0), rx1.min(cx1), ry1.min(cy1));
            for y in iy0..iy1 {
                for x in ix0..ix1 {
                    if keep.get_pixel((x - rx0) as u32, (y - ry0) as u32).0[0] > 0 {
                        mask_d.put_pixel((x - cx0) as u32, (y - cy0) as u32, Luma([0]));
                    }
                }
            }
        }
    }
    let alpha = feather_alpha(&mask_d, feather);

    let mut hasher = Sha256::new();
    hasher.update(block.id.to_le_bytes());
    hasher.update(crop.as_raw());
    hasher.update(mask_d.as_raw());
    hasher.update(format!("{engine}|{mode}|{dilate}|{feather}|{pad}|{size}|{strength}").as_bytes());
    let key = crate::config::hex(&hasher.finalize());
    let paste = |composited: &RgbImage| {
        let mut out = page.clone();
        imageops::replace(&mut out, composited, cx0 as i64, cy0 as i64);
        out
    };
    if let Some((cached, eng)) = cache_get(&key) {
        if cached.width() == cw && cached.height() == ch {
            return Cleaned { image: paste(&cached), mask: mask_d, engine: eng };
        }
    }

    let mut engine_used = "opencv".to_string();
    let mut result: Option<RgbImage> = None;
    if use_neural {
        let prefer_migan = engine == "migan_onnx" || (engine == "auto_hybrid" && is_model_ready("migan_onnx"));
        let order: [&str; 2] = if prefer_migan { ["migan_onnx", "lama_onnx"] } else { ["lama_onnx", "migan_onnx"] };
        for e in order {
            let r = if e == "migan_onnx" { migan(&crop, &mask_d, strength) } else { lama(&crop, &mask_d, size, strength) };
            if let Some(r) = r {
                result = Some(r);
                engine_used = e.to_string();
                break;
            }
        }
    }
    let result = result.unwrap_or_else(|| {
        let m = GrayImage::from_fn(mask_d.width(), mask_d.height(), |x, y| Luma([if mask_d.get_pixel(x, y).0[0] > 0 { 255 } else { 0 }]));
        inpaint_telea(&crop, &m, 3)
    });
    let mut composited = crop.clone();
    for (x, y, p) in composited.enumerate_pixels_mut() {
        let a = alpha[y as usize * cw as usize + x as usize];
        if a > 0.0 {
            let r = result.get_pixel(x, y).0;
            for c in 0..3 {
                p.0[c] = (p.0[c] as f32 * (1.0 - a) + r[c] as f32 * a).round() as u8;
            }
        }
    }
    cache_put(key, (Arc::new(composited.clone()), engine_used.clone()));
    Cleaned { image: paste(&composited), mask: mask_d, engine: engine_used }
}
