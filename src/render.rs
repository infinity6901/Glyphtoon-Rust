//! Text layout, page erasing, lettering, per-bubble health inspection and the font library.

use crate::config::{load_app_settings, Cfg, Settings, PATHS};
use crate::imgops::BBox;
use crate::inpaint::clean_bubble;
use crate::model::{Block, Line, Page};
use crate::ocr::{analyze_block, scan_page, SEAM_OVL};
use crate::sfx;
use crate::telea::inpaint_telea;
use crate::text::{self, load_font, text_width};
use ab_glyph::FontArc;
use image::{imageops, GrayImage, Rgb, RgbImage, RgbaImage};
use once_cell::sync::Lazy;
use parking_lot::Mutex;
use serde_json::{json, Value};
use sha2::{Digest, Sha256};
use std::collections::{HashMap, HashSet};
use std::path::{Path, PathBuf};
use std::sync::Arc;

// ---------------------------------------------------------------------------------------------
// Layout
// ---------------------------------------------------------------------------------------------

fn break_long(cur: &mut String, font: &FontArc, px: f32, width: f32, lines: &mut Vec<String>) {
    while text_width(font, px, cur) > width && cur.chars().count() > 1 {
        let chars: Vec<char> = cur.chars().collect();
        let mut k = chars.len();
        while k > 1 && text_width(font, px, &chars[..k].iter().collect::<String>()) > width {
            k -= 1;
        }
        lines.push(chars[..k].iter().collect());
        *cur = chars[k..].iter().collect();
    }
}

pub fn wrap_words(words: &[&str], font: &FontArc, px: f32, width: f32) -> Vec<String> {
    let mut lines = Vec::new();
    let mut cur = String::new();
    for w in words {
        let trial = if cur.is_empty() { w.to_string() } else { format!("{cur} {w}") };
        if cur.is_empty() || text_width(font, px, &trial) <= width {
            cur = trial;
            break_long(&mut cur, font, px, width, &mut lines);
        } else {
            lines.push(std::mem::take(&mut cur));
            cur = w.to_string();
            break_long(&mut cur, font, px, width, &mut lines);
        }
    }
    if !cur.is_empty() {
        lines.push(cur);
    }
    lines
}

pub struct Layout {
    pub px: i32,
    pub sw: i32,
    pub lines: Vec<String>,
    pub lh: f32,
}

pub fn layout_text(text: &str, font: &str, start_px: f64, w_pref: f64, w_lim: f64, h_lim: f64, spacing: f64, bold: f64) -> Option<Layout> {
    let words: Vec<&str> = text.split_whitespace().collect();
    if words.is_empty() {
        return None;
    }
    let f = load_font(font).ok()?;
    let start_px = (start_px as i32).max(7);
    let fit = |width: f64| -> (i32, i32, Vec<String>, f32, f64) {
        let mut px = start_px;
        loop {
            let sw = (px as f64 * bold).round() as i32;
            let lines = wrap_words(&words, &f, px as f32, ((width - 2.0 * sw as f64).max(10.0)) as f32);
            let lh = px as f32 * 1.1 * spacing as f32;
            let widest = words.iter().map(|w| text_width(&f, px as f32, w)).fold(0.0f32, f32::max);
            if (lh as f64 * lines.len() as f64 <= h_lim && widest as f64 <= width - 2.0 * sw as f64) || px <= 7 {
                return (px, sw, lines, lh, width);
            }
            px -= 1;
        }
    };
    let mut best = fit(w_pref.min(w_lim));
    if (best.0 as f64) < 0.85 * start_px as f64 && w_lim > w_pref {
        let alt = fit(w_lim);
        if alt.0 > best.0 {
            best = alt;
        }
    }
    let (px, sw, mut lines, lh, width) = best;
    let n = lines.len();
    if n > 1 {
        let mut lo = words.iter().map(|w| text_width(&f, px as f32, w)).fold(0.0f32, f32::max) as i64 + 1;
        let mut hi = (width - 2.0 * sw as f64) as i64;
        while lo < hi {
            let mid = (lo + hi) / 2;
            if wrap_words(&words, &f, px as f32, mid as f32).len() <= n {
                hi = mid;
            } else {
                lo = mid + 1;
            }
        }
        lines = wrap_words(&words, &f, px as f32, hi as f32);
    }
    Some(Layout { px, sw, lines, lh })
}

// ---------------------------------------------------------------------------------------------
// Render settings
// ---------------------------------------------------------------------------------------------

pub fn parse_color(s: &str) -> [u8; 3] {
    let s = s.trim().trim_start_matches('#');
    let s: String = if s.len() == 3 { s.chars().flat_map(|c| [c, c]).collect() } else { s.to_string() };
    if s.len() != 6 {
        return [0, 0, 0];
    }
    let p = |i: usize| u8::from_str_radix(&s[i..i + 2], 16).ok();
    match (p(0), p(2), p(4)) {
        (Some(r), Some(g), Some(b)) => [r, g, b],
        _ => [0, 0, 0],
    }
}

#[derive(Clone, Debug)]
pub struct RenderSettings {
    pub font_path: String,
    pub size: f64,
    pub spacing: f64,
    pub bold: f64,
    pub upper: bool,
    pub color_mode: String,
    pub color: [u8; 3],
    pub clean_mode: String,
    pub clean_engine: String,
}

fn num(v: Option<&Value>, lo: f64, hi: f64, d: f64) -> f64 {
    let x = match v {
        Some(Value::Number(n)) => n.as_f64(),
        Some(Value::String(s)) => s.trim().parse().ok(),
        _ => None,
    };
    x.filter(|x| x.is_finite()).map(|x| x.clamp(lo, hi)).unwrap_or(d)
}

fn pick(v: Option<&Value>, allowed: &[&str], d: &str) -> String {
    match v.and_then(|v| v.as_str()) {
        Some(s) if allowed.contains(&s) => s.to_string(),
        _ => d.to_string(),
    }
}

pub fn sanitize_render_settings(raw: &Value, font_path: &str, cfg: &Settings) -> RenderSettings {
    let g = |k: &str| raw.get(k);
    RenderSettings {
        font_path: font_path.to_string(),
        size: num(g("size"), 30.0, 300.0, 100.0),
        spacing: num(g("spacing"), 50.0, 200.0, 100.0),
        bold: num(g("bold"), 0.0, 12.0, 0.0),
        upper: g("upper").and_then(|v| v.as_bool()).unwrap_or(false),
        color_mode: pick(g("color_mode"), &["auto", "black", "white", "custom"], "auto"),
        color: parse_color(g("color").and_then(|v| v.as_str()).unwrap_or("#000000")),
        clean_mode: pick(g("clean_mode"), &["auto", "flat", "neural", "floating"], &cfg.s("inpaint_clean_mode")),
        clean_engine: pick(g("clean_engine"), &["opencv", "lama_onnx", "migan_onnx", "auto_hybrid"], &cfg.s("inpaint_engine")),
    }
}

// ---------------------------------------------------------------------------------------------
// Blocks
// ---------------------------------------------------------------------------------------------

pub struct Item {
    pub b: Block,
    pub text: String,
    pub on: bool,
}

fn json_i(v: &Value) -> Option<i64> {
    v.as_i64().or_else(|| v.as_f64().map(|f| f as i64)).or_else(|| v.as_str().and_then(|s| s.trim().parse().ok()))
}

fn apply_sfx_fields(b: &mut Block, e: &Value) {
    for k in ["sfx_cat", "sfx_style"] {
        if let Some(s) = e.get(k).and_then(|v| v.as_str()) {
            if k == "sfx_cat" {
                b.sfx_cat = s.to_string();
            } else {
                b.sfx_style = s.to_string();
            }
        }
    }
    if let Some(t) = e.get("sfx_tilt").and_then(|v| v.as_f64()) {
        b.sfx_tilt = Some(t);
    }
    if let Some(t) = e.get("sfx_outline").and_then(|v| v.as_f64()) {
        b.sfx_outline = Some(t);
    }
    if let Some(s) = e.get("sfx_shadow").and_then(|v| v.as_bool()) {
        b.sfx_shadow = Some(s);
    }
}

/// Analyzed Block for a bubble the person drew by hand.
pub fn build_manual_block(page: &Arc<Page>, spec: &Value, cfg: &Settings) -> Result<Block, String> {
    let bx = spec.get("box").and_then(|v| v.as_array()).ok_or("A drawn bubble needs a box.")?;
    if bx.len() != 4 {
        return Err("A drawn bubble needs a box.".into());
    }
    let n: Vec<i64> = bx.iter().map(|v| json_i(v).ok_or("A drawn bubble box must be numbers.")).collect::<Result<_, _>>()?;
    let (w, h) = (page.width as i64, page.height as i64);
    let (mut x0, mut x1) = (n[0].clamp(0, w), n[2].clamp(0, w));
    if x0 > x1 {
        std::mem::swap(&mut x0, &mut x1);
    }
    let (mut y0, mut y1) = (n[1].clamp(0, h), n[3].clamp(0, h));
    if y0 > y1 {
        std::mem::swap(&mut y0, &mut y1);
    }
    if x1 - x0 < 8 || y1 - y0 < 6 {
        return Err("That drawn bubble is too small.".into());
    }
    let key: BBox = (x0 as i32, y0 as i32, x1 as i32, y1 as i32);
    let text = spec.get("text").and_then(|v| v.as_str()).unwrap_or("").to_string();
    let existing = page.state.lock().manual.get(&key).cloned();
    let mut blk = match existing {
        Some(b) => b,
        None => {
            let hh = (y1 - y0) as f64;
            let line_h = if hh > 44.0 { (hh / 2.0).max(10.0) } else { hh };
            let mut mid = spec.get("id").and_then(json_i).unwrap_or(-1) as i32;
            let count = page.state.lock().manual.len() as i32;
            if mid >= 0 {
                mid = -1 - count;
            }
            let mut b = Block::new(mid, key, text.clone(), line_h, vec![Line { bbox: key, text: text.clone(), score: 1.0, is_sfx: false, bubble_box: None }]);
            analyze_block(&page.img(), &mut b, cfg);
            b.auto = true;
            b
        }
    };
    blk.text = text;
    apply_sfx_fields(&mut blk, spec);
    if let Some(i) = spec.get("id").and_then(json_i) {
        if i < 0 {
            blk.id = i as i32;
        }
    }
    page.state.lock().manual.insert(key, blk.clone());
    Ok(blk)
}

pub fn combined_blocks(page: &Arc<Page>, edits: &Value, extra: &[Value], deleted: &[i32], cfg: &Settings) -> Result<Vec<Item>, String> {
    let deleted: HashSet<i32> = deleted.iter().copied().collect();
    let mut out = Vec::new();
    {
        let mut st = page.state.lock();
        for b in st.blocks.iter_mut().flatten() {
            if deleted.contains(&b.id) {
                continue;
            }
            let none = Value::Null;
            let e = edits.get(b.id.to_string()).unwrap_or(&none);
            if let Some(m) = e.get("clean_mode").and_then(|v| v.as_str()) {
                b.clean_mode = m.to_string();
            }
            apply_sfx_fields(b, e);
            let text = e.get("text").and_then(|v| v.as_str()).map(|s| s.to_string()).unwrap_or_else(|| b.text.clone());
            let on = e.get("enabled").and_then(|v| v.as_bool()).unwrap_or(b.auto);
            out.push(Item { b: b.clone(), text, on });
        }
    }
    for spec in extra {
        let blk = build_manual_block(page, spec, cfg)?;
        if deleted.contains(&blk.id) {
            continue;
        }
        let on = spec.get("enabled").and_then(|v| v.as_bool()).unwrap_or(true);
        let text = spec.get("text").and_then(|v| v.as_str()).unwrap_or(&blk.text).to_string();
        out.push(Item { b: blk, text, on });
    }
    Ok(out)
}

fn block_limits(b: &Block) -> (f64, f64, f64, f64) {
    let (x0, y0, x1, y1) = b.bbox;
    let (ax0, ay0, ax1, ay1) = b.avail;
    let (cx, cy) = ((x0 + x1) as f64 / 2.0, (y0 + y1) as f64 / 2.0);
    let mut w_lim = 2.0 * (cx - ax0 as f64).min(ax1 as f64 - cx) * 0.94;
    let mut h_lim = 2.0 * (cy - ay0 as f64).min(ay1 as f64 - cy) * 0.94;
    w_lim = w_lim.max((x1 - x0) as f64 * 1.02);
    h_lim = h_lim.max((y1 - y0) as f64 * 1.02);
    (cx, cy, w_lim, h_lim)
}

fn layout_for_block(b: &Block, text: &str, s: &RenderSettings, font: &str) -> (Option<Layout>, (f64, f64, f64, f64)) {
    let text = if s.upper { text.to_uppercase() } else { text.to_string() };
    let (x0, _, x1, _) = b.bbox;
    let lim = block_limits(b);
    let start = b.line_h * 0.88 * (s.size / 100.0);
    (layout_text(&text, font, start, (x1 - x0) as f64 * 1.08, lim.2, lim.3, s.spacing / 100.0, s.bold / 100.0), lim)
}

fn cut(a: &Option<GrayImage>, x: i32, y: i32, w: i32, h: i32) -> Option<GrayImage> {
    a.as_ref().map(|m| imageops::crop_imm(m, x.max(0) as u32, y.max(0) as u32, w as u32, h as u32).to_image())
}

/// Copy of `b` shifted down by `dy` and clipped to the canvas, or None when nothing is left.
pub fn place_on_canvas(b: &Block, dy: i32, height: i32, width: i32) -> Option<Block> {
    let (x0, y0, x1, y1) = b.roi;
    let (cx0, cy0, cx1, cy1) = (x0.max(0), (y0 + dy).max(0), x1.min(width), (y1 + dy).min(height));
    if cx1 <= cx0 || cy1 <= cy0 {
        return None;
    }
    let (ox, oy, w, h) = (cx0 - x0, cy0 - (y0 + dy), cx1 - cx0, cy1 - cy0);
    let mut nb = b.clone();
    let (bx0, by0, bx1, by1) = b.bbox;
    nb.bbox = (bx0.max(0), (by0 + dy).clamp(0, height), bx1.min(width), (by1 + dy).clamp(0, height));
    nb.roi = (cx0, cy0, cx1, cy1);
    nb.mask = cut(&b.mask, ox, oy, w, h);
    nb.keep = cut(&b.keep, ox, oy, w, h);
    Some(nb)
}

fn telea_in_place(img: &mut RgbImage, b: &Block) {
    let (x0, y0, x1, y1) = b.roi;
    let Some(mask) = &b.mask else { return };
    if (x1 - x0) as u32 != mask.width() || (y1 - y0) as u32 != mask.height() {
        return;
    }
    let region = imageops::crop_imm(img, x0 as u32, y0 as u32, mask.width(), mask.height()).to_image();
    let filled = inpaint_telea(&region, mask, 3);
    imageops::replace(img, &filled, x0 as i64, y0 as i64);
}

pub fn erase_page(page: &Arc<Page>, enabled: &HashSet<i32>, manual: &[Block]) -> Arc<RgbImage> {
    let mut ids: Vec<i32> = enabled.iter().copied().collect();
    ids.sort();
    let mkey: Vec<(i32, BBox)> = manual.iter().map(|b| (b.id, b.bbox)).collect();
    if let Some((k1, k2, img)) = &page.state.lock().erase_cache {
        if *k1 == ids && *k2 == mkey {
            return img.clone();
        }
    }
    let src = page.img();
    let mut out = (*src).clone();
    let (h, w) = (out.height() as i32, out.width() as i32);
    let todo: Vec<Block> = {
        let st = page.state.lock();
        st.blocks.iter().flatten().filter(|b| enabled.contains(&b.id)).cloned().chain(manual.iter().cloned()).collect()
    };
    for b in todo {
        if b.mask.is_none() {
            continue;
        }
        if let Some(p) = place_on_canvas(&b, 0, h, w) {
            telea_in_place(&mut out, &p);
        }
    }
    let arc = Arc::new(out);
    page.state.lock().erase_cache = Some((ids, mkey, arc.clone()));
    arc
}

// ---------------------------------------------------------------------------------------------
// Rendering
// ---------------------------------------------------------------------------------------------

pub struct Rendered {
    pub clean: RgbImage,
    pub layer: RgbaImage,
    pub image: RgbImage,
}

pub fn composite(base: &RgbImage, layer: &RgbaImage) -> RgbImage {
    let mut out = base.clone();
    for (x, y, p) in out.enumerate_pixels_mut() {
        let t = layer.get_pixel(x, y).0;
        if t[3] == 0 {
            continue;
        }
        let a = t[3] as f32 / 255.0;
        for c in 0..3 {
            p.0[c] = (p.0[c] as f32 * (1.0 - a) + t[c] as f32 * a).round() as u8;
        }
    }
    out
}

#[allow(clippy::too_many_arguments)]
pub fn render_page(
    page: &Arc<Page>,
    settings: &Value,
    edits: &Value,
    extra: &[Value],
    deleted: &[i32],
    prev: Option<&Arc<Page>>,
    next: Option<&Arc<Page>>,
) -> Result<Rendered, String> {
    let mut cfg = load_app_settings();
    scan_page(page, false, prev, next, &cfg)?;
    let font_path = settings.get("font_path").and_then(|v| v.as_str()).unwrap_or("").to_string();
    let rs = sanitize_render_settings(settings, &font_path, &cfg);
    if rs.font_path.is_empty() || !Path::new(&rs.font_path).is_file() {
        return Err("Pick a font first.".into());
    }
    cfg.insert("inpaint_engine".into(), Value::String(rs.clean_engine.clone()));
    let combined = combined_blocks(page, edits, extra, deleted, &cfg)?;
    let enabled_detected: HashSet<i32> = combined.iter().filter(|i| i.on && i.b.id >= 0).map(|i| i.b.id).collect();
    let enabled_manual: Vec<Block> = combined.iter().filter(|i| i.on && i.b.id < 0).map(|i| i.b.clone()).collect();

    let src = page.img();
    let (h, w) = (src.height() as i32, src.width() as i32);
    let has_top = combined.iter().any(|i| i.on && i.b.seam == "top");
    let has_bot = combined.iter().any(|i| i.on && i.b.seam == "bottom");
    let prev_img = prev.map(|p| p.img());
    let next_img = next.map(|p| p.img());
    let top_pad = match (&prev_img, has_top) {
        (Some(p), true) if p.width() as i32 == w => SEAM_OVL.min(p.height() as i32),
        _ => 0,
    };
    let bot_pad = match (&next_img, has_bot) {
        (Some(p), true) if p.width() as i32 == w => SEAM_OVL.min(p.height() as i32),
        _ => 0,
    };

    let effective = |b: &Block| -> String {
        let bm = if b.clean_mode.is_empty() { "auto" } else { b.clean_mode.as_str() };
        if bm == "auto" { rs.clean_mode.clone() } else { bm.to_string() }
    };
    let engine = rs.clean_engine.as_str();

    // Sample SFX styles from the original, un-erased page.
    let mut sfx_styles: HashMap<i32, sfx::SfxStyle> = HashMap::new();
    for it in combined.iter().filter(|i| i.on) {
        let role = sfx::classify_sfx(&it.text, Some(it.b.sfx_cat.as_str()).filter(|s| !s.is_empty()));
        if sfx::SFX_ROLES.contains(&role.as_str()) {
            let (rx0, ry0, rx1, ry1) = if it.b.roi != (0, 0, 0, 0) { it.b.roi } else { it.b.bbox };
            let (rx0, ry0, rx1, ry1) = (rx0.max(0), ry0.max(0), rx1.min(w), ry1.min(h));
            let crop = if rx1 > rx0 && ry1 > ry0 { Some(imageops::crop_imm(&*src, rx0 as u32, ry0 as u32, (rx1 - rx0) as u32, (ry1 - ry0) as u32).to_image()) } else { None };
            sfx_styles.insert(it.b.id, sfx::resolve_style(&it.b, crop.as_ref()));
        }
    }

    let use_inpaint = combined.iter().any(|i| {
        let m = effective(&i.b);
        i.on && i.b.mask.is_some()
            && (m == "neural" || m == "floating"
                || (m == "auto" && matches!(engine, "lama_onnx" | "migan_onnx"))
                || (m == "auto" && engine == "auto_hybrid" && !i.b.flat))
    });

    let base: RgbImage = if top_pad == 0 && bot_pad == 0 && !use_inpaint {
        (*erase_page(page, &enabled_detected, &enabled_manual)).clone()
    } else {
        let mut parts: Vec<RgbImage> = Vec::new();
        if let (true, Some(p)) = (top_pad > 0, &prev_img) {
            parts.push(imageops::crop_imm(&**p, 0, p.height() - top_pad as u32, p.width(), top_pad as u32).to_image());
        }
        parts.push((*src).clone());
        if let (true, Some(n)) = (bot_pad > 0, &next_img) {
            parts.push(imageops::crop_imm(&**n, 0, 0, n.width(), bot_pad as u32).to_image());
        }
        let refs: Vec<&RgbImage> = parts.iter().collect();
        let mut base = crate::imgops::vstack(&refs);
        drop(parts);
        for it in combined.iter().filter(|i| i.on && i.b.mask.is_some()) {
            let mode = effective(&it.b);
            if mode == "floating" {
                continue;
            }
            let Some(placed) = place_on_canvas(&it.b, top_pad, base.height() as i32, base.width() as i32) else { continue };
            if use_inpaint {
                base = clean_bubble(&base, &placed, Some(&mode), &cfg).image;
            } else {
                telea_in_place(&mut base, &placed);
            }
        }
        base
    };

    let mut layer = text::transparent(base.width(), base.height());
    for it in combined.iter().filter(|i| i.on) {
        let b = &it.b;
        let role = sfx::classify_sfx(&it.text, Some(b.sfx_cat.as_str()).filter(|s| !s.is_empty()));
        let is_sfx = sfx::SFX_ROLES.contains(&role.as_str());
        let mut font_path = rs.font_path.clone();
        if is_sfx {
            let r = sfx::resolve_sfx_font(&role, &font_path, &PATHS.font_dir);
            if !r.is_empty() {
                font_path = r;
            }
        }
        let (res, (cx, cy, _wl, _hl)) = layout_for_block(b, &it.text, &rs, &font_path);
        let Some(lay) = res else { continue };
        let Ok(font) = load_font(&font_path) else { continue };
        let col = match rs.color_mode.as_str() {
            "black" => [0, 0, 0],
            "white" => [255, 255, 255],
            "custom" => rs.color,
            _ => b.color,
        };
        let n = lay.lines.len() as f32;
        if effective(b) == "floating" {
            let (x0, y0, x1, y1) = b.bbox;
            let (lh, sw) = (lay.lh, lay.sw as f32);
            let cands = [
                (cx as f32, y1 as f32 + lh * 0.6 + 6.0),
                (cx as f32, y0 as f32 - lh * 0.6 - 6.0),
                (x1 as f32 + sw + 6.0, cy as f32),
                (x0 as f32 - sw - 6.0, cy as f32),
            ];
            for (fx, fy) in cands {
                if fx >= 0.0 && fx < w as f32 && fy >= 0.0 && fy < h as f32 {
                    let top = fy + top_pad as f32 - lh * n / 2.0;
                    for (i, ln) in lay.lines.iter().enumerate() {
                        text::draw_line(&mut layer, &font, lay.px as f32, ln, fx, top + lh * (i as f32 + 0.5), col, lay.sw, col);
                    }
                    break;
                }
            }
        } else if is_sfx {
            let style = sfx_styles.get(&b.id).cloned().unwrap_or_else(|| sfx::resolve_style(b, None));
            if let Some(img) = sfx::render_sfx_image(&lay.lines, &font, lay.px as f32, &style) {
                sfx::paste_sfx(&mut layer, &img, (cx as f32, cy as f32 + top_pad as f32), style.shadow);
            }
        } else {
            let top = cy as f32 + top_pad as f32 - lay.lh * n / 2.0;
            for (i, ln) in lay.lines.iter().enumerate() {
                text::draw_line(&mut layer, &font, lay.px as f32, ln, cx as f32, top + lay.lh * (i as f32 + 0.5), col, lay.sw, col);
            }
        }
    }
    let (mut clean, mut layer) = (base, layer);
    if top_pad > 0 || bot_pad > 0 {
        clean = imageops::crop_imm(&clean, 0, top_pad as u32, w as u32, h as u32).to_image();
        layer = imageops::crop_imm(&layer, 0, top_pad as u32, w as u32, h as u32).to_image();
    }
    let image = composite(&clean, &layer);
    Ok(Rendered { clean, layer, image })
}

pub fn inspect_page(page: &Arc<Page>, settings: &Value, edits: &Value, extra: &[Value], deleted: &[i32]) -> Result<Vec<Value>, String> {
    let cfg = load_app_settings();
    scan_page(page, false, None, None, &cfg)?;
    let font_path = settings.get("font_path").and_then(|v| v.as_str()).unwrap_or("").to_string();
    let rs = sanitize_render_settings(settings, &font_path, &cfg);
    let mut out = Vec::new();
    for it in combined_blocks(page, edits, extra, deleted, &cfg)? {
        let empty = it.text.trim().is_empty();
        let (mut overflow, mut px, mut lines) = (false, 0, 0);
        if it.on && !empty {
            let (res, lim) = layout_for_block(&it.b, &it.text, &rs, &rs.font_path);
            match res {
                None => overflow = true,
                Some(l) => {
                    px = l.px;
                    lines = l.lines.len();
                    let start = it.b.line_h * 0.88 * (rs.size / 100.0);
                    overflow = l.px <= 8 || l.lh as f64 * l.lines.len() as f64 > lim.3 + 1.0 || (start > 0.0 && (l.px as f64) < 0.55 * start);
                }
            }
        }
        out.push(json!({"id": it.b.id, "enabled": it.on, "empty": empty, "overflow": overflow, "px": px, "lines": lines, "manual": it.b.id < 0}));
    }
    Ok(out)
}

// ---------------------------------------------------------------------------------------------
// Fonts
// ---------------------------------------------------------------------------------------------

#[derive(Clone, Debug)]
pub struct FontEntry {
    pub path: String,
    pub name: String,
    pub style: String,
    pub mine: bool,
    pub id: u64,
}

pub fn font_id(path: &str) -> u64 {
    let d = Sha256::digest(path.as_bytes());
    u64::from_str_radix(&crate::config::hex(&d)[..12], 16).unwrap_or(0)
}

fn font_dirs() -> Vec<PathBuf> {
    let home = std::env::var_os("HOME").map(PathBuf::from).unwrap_or_default();
    let mut dirs = vec![PATHS.font_dir.clone()];
    if cfg!(target_os = "windows") {
        let windir = std::env::var("WINDIR").unwrap_or_else(|_| r"C:\Windows".into());
        dirs.push(Path::new(&windir).join("Fonts"));
        if let Some(l) = std::env::var_os("LOCALAPPDATA") {
            dirs.push(Path::new(&l).join("Microsoft").join("Windows").join("Fonts"));
        }
    } else if cfg!(target_os = "macos") {
        dirs.extend(["/System/Library/Fonts".into(), "/Library/Fonts".into(), home.join("Library/Fonts")]);
    } else {
        dirs.extend(["/usr/share/fonts".into(), "/usr/local/share/fonts".into(), home.join(".fonts"), home.join(".local/share/fonts")]);
    }
    dirs.into_iter().filter(|d| d.is_dir()).collect()
}

fn walk(dir: &Path, out: &mut Vec<PathBuf>, depth: usize) {
    if depth > 8 {
        return;
    }
    let Ok(rd) = std::fs::read_dir(dir) else { return };
    for e in rd.flatten() {
        let p = e.path();
        let Ok(ft) = e.file_type() else { continue };
        if ft.is_dir() {
            walk(&p, out, depth + 1);
        } else if ft.is_file() {
            out.push(p);
        }
    }
}

const MAX_FONT_ZIP_TOTAL: u64 = 100 * 1024 * 1024;
const MAX_FONT_FILE: u64 = 60 * 1024 * 1024;

/// Zip-slip safe, size-capped unpack of the .ttf/.otf files of a font pack.
pub fn extract_font_zip(zip_path: &Path, dest: Option<&Path>) -> Vec<PathBuf> {
    let stem: String = zip_path
        .file_stem()
        .map(|s| s.to_string_lossy().chars().map(|c| if c.is_alphanumeric() || matches!(c, '_' | '.' | '-' | ' ') { c } else { '_' }).collect())
        .unwrap_or_default();
    let stem = if stem.trim().is_empty() { "fontpack".to_string() } else { stem.trim().to_string() };
    let dest = dest.map(|d| d.to_path_buf()).unwrap_or_else(|| zip_path.parent().unwrap_or(Path::new(".")).join(stem));
    let mut out = Vec::new();
    let Ok(file) = std::fs::File::open(zip_path) else { return out };
    let Ok(mut zf) = zip::ZipArchive::new(file) else { return out };
    let mut total = 0u64;
    for i in 0..zf.len() {
        let Ok(mut f) = zf.by_index(i) else { continue };
        let name = f.name().replace('\\', "/");
        let lower = name.to_lowercase();
        if f.is_dir() || !(lower.ends_with(".ttf") || lower.ends_with(".otf")) {
            continue;
        }
        if f.size() > MAX_FONT_FILE {
            continue;
        }
        total += f.size();
        if total > MAX_FONT_ZIP_TOTAL {
            break;
        }
        if f.unix_mode().map(|m| m & 0o170000 == 0o120000).unwrap_or(false) {
            continue;
        }
        let parts: Vec<&str> = name.split('/').filter(|p| !matches!(*p, "" | "." | "..") && !p.contains(':')).collect();
        if parts.is_empty() {
            continue;
        }
        let parts = &parts[parts.len().saturating_sub(5)..];
        let mut target = dest.clone();
        parts.iter().for_each(|p| target.push(p));
        if !target.starts_with(&dest) {
            continue;
        }
        if target.is_file() && std::fs::metadata(&target).map(|m| m.len() == f.size()).unwrap_or(false) {
            out.push(target);
            continue;
        }
        let mut data = Vec::with_capacity(f.size() as usize);
        if std::io::Read::read_to_end(&mut f, &mut data).is_err() || text::font_names(&data).is_none() {
            continue;
        }
        if let Some(parent) = target.parent() {
            let _ = std::fs::create_dir_all(parent);
        }
        if std::fs::write(&target, &data).is_ok() {
            out.push(target);
        }
    }
    out
}

static FONT_LIST: Lazy<Mutex<Option<Vec<FontEntry>>>> = Lazy::new(|| Mutex::new(None));

pub fn list_fonts(refresh: bool) -> Vec<FontEntry> {
    let mut guard = FONT_LIST.lock();
    if let (Some(l), false) = (&*guard, refresh) {
        return l.clone();
    }
    let _ = std::fs::create_dir_all(&PATHS.font_dir);
    if let Ok(rd) = std::fs::read_dir(&PATHS.font_dir) {
        for e in rd.flatten() {
            let p = e.path();
            if p.extension().map(|x| x.eq_ignore_ascii_case("zip")).unwrap_or(false) {
                extract_font_zip(&p, None);
            }
        }
    }
    let mut found = Vec::new();
    for d in font_dirs() {
        let mine = d == PATHS.font_dir;
        let mut files = Vec::new();
        walk(&d, &mut files, 0);
        for p in files {
            let ext = p.extension().map(|x| x.to_string_lossy().to_lowercase()).unwrap_or_default();
            if ext != "ttf" && ext != "otf" {
                continue;
            }
            let Ok(data) = std::fs::read(&p) else { continue };
            let Some((name, style)) = text::font_names(&data) else { continue };
            let path = p.to_string_lossy().to_string();
            found.push(FontEntry { id: font_id(&path), path, name, style, mine });
        }
    }
    let mut seen = HashSet::new();
    let mut uniq: Vec<FontEntry> = found.into_iter().filter(|f| seen.insert((f.name.clone(), f.style.clone()))).collect();
    uniq.sort_by(|a, b| (!a.mine, a.name.to_lowercase(), a.style.clone()).cmp(&(!b.mine, b.name.to_lowercase(), b.style.clone())));
    *guard = Some(uniq.clone());
    uniq
}

#[allow(dead_code)]
pub fn rgb(c: [u8; 3]) -> Rgb<u8> {
    Rgb(c)
}
