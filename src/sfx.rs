//! Sound effects: offline classification, style sampling from the original mask, drawing the
//! re-lettered effect, and automatic SFX font selection.

use crate::imgops::{dilate_rect, erode_rect};
use crate::model::Block;
use crate::sfx_data::{EN_SFX, KO_SFX};
use crate::text;
use ab_glyph::FontArc;
use image::{GrayImage, Luma, Rgb, RgbImage, RgbaImage};
use imageproc::contours::{find_contours, BorderType};
use imageproc::geometric_transformations::{rotate_about_center, Interpolation};
use regex::Regex;
use std::fs;
use std::path::{Path, PathBuf};

pub const SFX_ROLES: [&str; 6] = ["impact", "slash", "motion", "soft", "mech", "horror"];
pub const DEFAULT_SFX_CAT: &str = "dialogue";

pub fn is_role(s: &str) -> bool {
    SFX_ROLES.contains(&s)
}

fn norm_tokens(text: &str) -> Vec<String> {
    let t: String = text.to_uppercase().chars().filter(|c| c.is_alphanumeric() || c.is_whitespace()).collect();
    t.split_whitespace().map(|s| s.to_string()).collect()
}

fn squash_repeats(tok: &str) -> Vec<String> {
    if tok.is_empty() {
        return vec![];
    }
    let chars: Vec<char> = tok.chars().collect();
    let collapse = |keep: usize| -> String {
        // collapse runs longer than `keep` (3+ -> 2 when keep == 2, 2+ -> 1 when keep == 1)
        let mut out = String::new();
        let mut i = 0;
        while i < chars.len() {
            let mut j = i;
            while j < chars.len() && chars[j] == chars[i] {
                j += 1;
            }
            let run = j - i;
            let n = if keep == 2 { if run >= 3 { 2 } else { run } } else { 1 };
            for _ in 0..n {
                out.push(chars[i]);
            }
            i = j;
        }
        out
    };
    let mut cands = vec![tok.to_string()];
    for s in [collapse(2), collapse(1)] {
        if !cands.contains(&s) {
            cands.push(s);
        }
    }
    for base in cands.clone() {
        let b: Vec<char> = base.chars().collect();
        let n = b.len();
        if n >= 2 && n.is_multiple_of(2) && b[..n / 2] == b[n / 2..] {
            let half: String = b[..n / 2].iter().collect();
            if !cands.contains(&half) {
                cands.push(half);
            }
        }
    }
    cands
}

fn lookup(tok: &str) -> Option<&'static str> {
    EN_SFX.iter().chain(KO_SFX.iter()).find(|(k, _)| *k == tok).map(|(_, v)| *v)
}

fn token_role(tok: &str) -> Option<&'static str> {
    for cand in squash_repeats(tok) {
        if let Some(r) = lookup(&cand) {
            return Some(r);
        }
    }
    let tlen = tok.chars().count();
    for (stem, role) in KO_SFX {
        if stem.chars().count() >= 2 && tok.contains(stem) && tlen <= stem.chars().count() + 2 {
            return Some(role);
        }
    }
    None
}

/// "dialogue" or one of SFX_ROLES. A valid tag wins.
pub fn classify_sfx(text: &str, llm_tag: Option<&str>) -> String {
    if let Some(t) = llm_tag {
        if is_role(t) || t == DEFAULT_SFX_CAT {
            return t.to_string();
        }
    }
    let toks = norm_tokens(text);
    if toks.is_empty() {
        return DEFAULT_SFX_CAT.into();
    }
    let roles: Vec<Option<&str>> = toks.iter().map(|t| token_role(t)).collect();
    if roles.iter().all(|r| r.is_some()) {
        return roles[0].unwrap().to_string();
    }
    DEFAULT_SFX_CAT.into()
}

pub fn sync_blocks_sfx(blocks: &mut [Block]) {
    for b in blocks {
        let val = classify_sfx(&b.text, None);
        if val == DEFAULT_SFX_CAT && is_role(&b.sfx_cat) {
            continue;
        }
        b.sfx_cat = val;
    }
}

// ---------------------------------------------------------------------------
// Style
// ---------------------------------------------------------------------------

#[derive(Clone, Debug)]
pub struct SfxStyle {
    pub fill: [u8; 3],
    pub outline: [u8; 3],
    pub outline_width: i32,
    pub tilt: i32,
    pub shadow: bool,
}

impl Default for SfxStyle {
    fn default() -> Self {
        SfxStyle { fill: [0, 0, 0], outline: [255, 255, 255], outline_width: 2, tilt: 0, shadow: false }
    }
}

fn preset(name: &str) -> Option<SfxStyle> {
    match name {
        "action" => Some(SfxStyle { outline_width: 6, ..Default::default() }),
        "soft" => Some(SfxStyle::default()),
        _ => None,
    }
}

fn ring_width(ring: &[bool], w: usize, h: usize) -> i32 {
    let mut vals = Vec::new();
    for y in 0..h {
        let (mut run, mut best) = (0, 0);
        for x in 0..w {
            if ring[y * w + x] {
                run += 1;
                best = best.max(run);
            } else {
                run = 0;
            }
        }
        if best > 0 {
            vals.push(best);
        }
    }
    if vals.is_empty() {
        return 1;
    }
    vals.sort_unstable();
    let n = vals.len();
    let med = if n % 2 == 1 { vals[n / 2] as f64 } else { (vals[n / 2 - 1] + vals[n / 2]) as f64 / 2.0 };
    med.round() as i32
}

fn polygon_area(pts: &[(i32, i32)]) -> f64 {
    let mut a = 0.0;
    for i in 0..pts.len() {
        let (x0, y0) = pts[i];
        let (x1, y1) = pts[(i + 1) % pts.len()];
        a += x0 as f64 * y1 as f64 - x1 as f64 * y0 as f64;
    }
    (a / 2.0).abs()
}

pub fn tilt_from_mask(mask: &GrayImage) -> i32 {
    let bin = GrayImage::from_fn(mask.width(), mask.height(), |x, y| Luma([if mask.get_pixel(x, y).0[0] > 0 { 255 } else { 0 }]));
    let contours = find_contours::<i32>(&bin);
    let best = contours
        .iter()
        .filter(|c| c.border_type == BorderType::Outer && c.points.len() >= 3)
        .max_by(|a, b| {
            let pa: Vec<(i32, i32)> = a.points.iter().map(|p| (p.x, p.y)).collect();
            let pb: Vec<(i32, i32)> = b.points.iter().map(|p| (p.x, p.y)).collect();
            polygon_area(&pa).partial_cmp(&polygon_area(&pb)).unwrap_or(std::cmp::Ordering::Equal)
        });
    let Some(c) = best else { return 0 };
    let rect = imageproc::geometry::min_area_rect(&c.points);
    let e0 = ((rect[1].x - rect[0].x) as f64, (rect[1].y - rect[0].y) as f64);
    let e1 = ((rect[2].x - rect[1].x) as f64, (rect[2].y - rect[1].y) as f64);
    let (long, _) = if e0.0.hypot(e0.1) >= e1.0.hypot(e1.1) { (e0, e1) } else { (e1, e0) };
    let mut ang = long.1.atan2(long.0).to_degrees();
    while ang > 90.0 {
        ang -= 180.0;
    }
    while ang <= -90.0 {
        ang += 180.0;
    }
    if ang.abs() <= 4.0 || ang.abs() > 35.0 {
        return 0;
    }
    ang.round() as i32
}

fn median_color(px: &[[u8; 3]]) -> [f64; 3] {
    let mut out = [0.0; 3];
    for c in 0..3 {
        let mut v: Vec<u8> = px.iter().map(|p| p[c]).collect();
        out[c] = crate::imgops::median_u8(&mut v) as f64;
    }
    out
}

fn background_color(img: &RgbImage) -> [f64; 3] {
    let (w, h) = (img.width(), img.height());
    let pts = [
        img.get_pixel(0, 0).0,
        img.get_pixel(w - 1, 0).0,
        img.get_pixel(0, h - 1).0,
        img.get_pixel(w - 1, h - 1).0,
    ];
    median_color(&pts)
}

fn has_shadow(stroke: &[bool], w: usize, h: usize, img: Option<&RgbImage>) -> bool {
    if !stroke.iter().any(|&s| s) {
        return false;
    }
    let sm = GrayImage::from_fn(w as u32, h as u32, |x, y| Luma([if stroke[y as usize * w + x as usize] { 255 } else { 0 }]));
    let dil = dilate_rect(&sm, 5, 5);
    let mut halo = Vec::new();
    for y in 0..h {
        for x in 0..w {
            if dil.get_pixel(x as u32, y as u32).0[0] > 0 && !stroke[y * w + x] {
                halo.push((x, y));
            }
        }
    }
    if halo.is_empty() {
        return false;
    }
    let Some(img) = img else { return true };
    let bg = background_color(img);
    halo.iter().any(|&(x, y)| {
        let p = img.get_pixel(x as u32, y as u32).0;
        (0..3).map(|c| (p[c] as f64 - bg[c]).abs()).fold(0.0, f64::max) > 40.0
    })
}

pub fn sample_style(mask: &GrayImage, img: Option<&RgbImage>) -> SfxStyle {
    let (w, h) = (mask.width() as usize, mask.height() as usize);
    let stroke: Vec<bool> = mask.as_raw().iter().map(|&m| m > 0).collect();
    if !stroke.iter().any(|&s| s) {
        return SfxStyle::default();
    }
    let img = img.map(|i| {
        if i.width() as usize != w || i.height() as usize != h {
            image::imageops::resize(i, w as u32, h as u32, image::imageops::FilterType::Triangle)
        } else {
            i.clone()
        }
    });
    let er = erode_rect(mask, 3, 3);
    let core: Vec<bool> = er.as_raw().iter().map(|&m| m > 0).collect();
    let ring: Vec<bool> = (0..w * h).map(|i| stroke[i] && !core[i]).collect();
    let mut fill = [0u8; 3];
    let mut outline = [255u8; 3];
    let use_core = core.iter().any(|&c| c);
    if let Some(im) = &img {
        let sel: Vec<[u8; 3]> = (0..w * h)
            .filter(|&i| if use_core { core[i] } else { stroke[i] })
            .map(|i| im.get_pixel((i % w) as u32, (i / w) as u32).0)
            .collect();
        if !sel.is_empty() {
            let m = median_color(&sel);
            fill = [m[0] as u8, m[1] as u8, m[2] as u8];
        }
        let dil = dilate_rect(mask, 5, 5);
        let halo: Vec<[u8; 3]> = (0..w * h)
            .filter(|&i| dil.as_raw()[i] > 0 && !stroke[i])
            .map(|i| im.get_pixel((i % w) as u32, (i / w) as u32).0)
            .collect();
        if !halo.is_empty() {
            let hm = median_color(&halo);
            let diff = (0..3).map(|c| (hm[c] - fill[c] as f64).abs()).fold(0.0, f64::max);
            if diff > 35.0 {
                outline = [hm[0] as u8, hm[1] as u8, hm[2] as u8];
            } else {
                let lum = 0.299 * fill[0] as f64 + 0.587 * fill[1] as f64 + 0.114 * fill[2] as f64;
                outline = if lum > 140.0 { [0, 0, 0] } else { [255, 255, 255] };
            }
        }
    }
    SfxStyle {
        fill,
        outline,
        outline_width: ring_width(&ring, w, h),
        tilt: tilt_from_mask(mask),
        shadow: has_shadow(&stroke, w, h, img.as_ref()),
    }
}

pub fn resolve_style(b: &Block, img: Option<&RgbImage>) -> SfxStyle {
    let mode = if matches!(b.sfx_style.as_str(), "auto" | "action" | "soft") { b.sfx_style.as_str() } else { "auto" };
    let mut style = match preset(mode) {
        Some(s) => s,
        None => match &b.mask {
            Some(m) => sample_style(m, img),
            None => SfxStyle::default(),
        },
    };
    if let Some(t) = b.sfx_tilt {
        style.tilt = t as i32;
    }
    if let Some(o) = b.sfx_outline {
        style.outline_width = o as i32;
    }
    if let Some(s) = b.sfx_shadow {
        style.shadow = s;
    }
    style
}

// ---------------------------------------------------------------------------
// Drawing
// ---------------------------------------------------------------------------

pub fn render_sfx_image(lines: &[String], font: &FontArc, px: f32, style: &SfxStyle) -> Option<RgbaImage> {
    let lines: Vec<&String> = lines.iter().filter(|l| !l.trim().is_empty()).collect();
    if lines.is_empty() {
        return None;
    }
    let pad = (style.outline_width + 4).max(4);
    let widths: Vec<i32> = lines.iter().map(|l| text::text_width(font, px, l).round() as i32).collect();
    let line_h = ((px * 1.25).round() as i32).max(1);
    let w = widths.iter().copied().max().unwrap_or(1) + 2 * pad;
    let h = line_h * lines.len() as i32 + 2 * pad;
    let mut img = text::transparent(w as u32, h as u32);
    let cx = w as f32 / 2.0;
    for (i, l) in lines.iter().enumerate() {
        text::draw_line(&mut img, font, px, l, cx, pad as f32 + line_h as f32 * (i as f32 + 0.5), style.fill, style.outline_width, style.outline);
    }
    if style.tilt != 0 {
        img = rotate_expand(&img, style.tilt as f32);
    }
    Some(img)
}

/// Rotate counter-clockwise by `deg` degrees onto a canvas big enough to hold the result (PIL `rotate(expand=True)`).
fn rotate_expand(img: &RgbaImage, deg: f32) -> RgbaImage {
    let rad = deg.to_radians();
    let (w, h) = (img.width() as f32, img.height() as f32);
    let nw = (w * rad.cos().abs() + h * rad.sin().abs()).ceil() as u32 + 2;
    let nh = (w * rad.sin().abs() + h * rad.cos().abs()).ceil() as u32 + 2;
    let mut canvas = text::transparent(nw, nh);
    image::imageops::replace(&mut canvas, img, ((nw - img.width()) / 2) as i64, ((nh - img.height()) / 2) as i64);
    // imageproc rotates clockwise for positive angles
    rotate_about_center(&canvas, -rad, Interpolation::Bicubic, image::Rgba([0, 0, 0, 0]))
}

pub fn paste_sfx(layer: &mut RgbaImage, image: &RgbaImage, center: (f32, f32), shadow: bool) {
    let (w, h) = (image.width() as i32, image.height() as i32);
    let (cx, cy) = (center.0.round() as i32, center.1.round() as i32);
    let (x, y) = (cx - w / 2, cy - h / 2);
    if shadow {
        let mut sh = RgbaImage::new(w as u32, h as u32);
        for (px, py, p) in image.enumerate_pixels() {
            sh.put_pixel(px, py, image::Rgba([0, 0, 0, (p.0[3] as f32 * 0.55) as u8]));
        }
        let sh = image::imageops::blur(&sh, 2.0);
        text::paste_rgba(layer, &sh, x + 3, y + 3);
    }
    text::paste_rgba(layer, image, x, y);
}

// ---------------------------------------------------------------------------
// Automatic SFX font selection (fonts/sfx/ + keyword matching)
// ---------------------------------------------------------------------------

fn keywords(role: &str) -> &'static [&'static str] {
    match role {
        "horror" => &["beelzebrush", "horror", "creepy", "terror", "eerie", "scratch", "haunt", "dread", "zombie", "monster"],
        "mech" => &["mecheffects", "mech", "cyber", "robot", "tech", "pixel", "digital", "metal", "sci", "future"],
        "slash" => &["brushzerker", "slash", "blade", "katana", "sharp", "cut", "slice", "brush", "shing", "sword"],
        "impact" => &["mightmakesright", "impact", "boom", "smash", "heavy", "kaboom", "bang", "crash", "slam", "biffbamboom"],
        "motion" => &["blambastic", "motion", "speed", "whoosh", "zoom", "dash", "fast", "action", "swoosh", "whip"],
        "soft" => &["biffbamboom", "soft", "hand", "cute", "whisper", "sketch", "gentle", "light", "heart", "blush"],
        _ => &[],
    }
}

fn norm_key(p: &Path) -> String {
    let stem = p.file_stem().and_then(|s| s.to_str()).unwrap_or("").to_lowercase();
    Regex::new(r"[^a-z0-9]+").unwrap().replace_all(&stem, "").to_string()
}

fn collect_fonts(root: &Path) -> Vec<PathBuf> {
    let mut out = Vec::new();
    fn walk(dir: &Path, out: &mut Vec<PathBuf>) {
        let Ok(rd) = fs::read_dir(dir) else { return };
        let mut entries: Vec<_> = rd.flatten().map(|e| e.path()).collect();
        entries.sort();
        for p in entries {
            if p.is_dir() {
                walk(&p, out);
            } else if let Some(ext) = p.extension().and_then(|e| e.to_str()) {
                let name = p.file_name().and_then(|n| n.to_str()).unwrap_or("");
                if matches!(ext.to_lowercase().as_str(), "ttf" | "otf") && !name.starts_with("._") {
                    out.push(p);
                }
            }
        }
    }
    walk(root, &mut out);
    out
}

fn pick_variant(paths: &[PathBuf], role: &str) -> Option<PathBuf> {
    if paths.len() <= 1 {
        return paths.first().cloned();
    }
    let italic = matches!(role, "motion" | "slash");
    let score = |p: &PathBuf| {
        let k = norm_key(p);
        let mut s = 0i32;
        let it = k.contains("ital") || k.contains("obliq");
        if (italic && it) || (!italic && !it) {
            s += 3;
        }
        if k.contains("reg") || k.contains("bold") {
            s += 1;
        }
        (-s, k.len(), p.clone())
    };
    let mut v = paths.to_vec();
    v.sort_by_key(|p| score(p));
    v.into_iter().next()
}

/// Pick a font for an SFX role from `<font_dir>/sfx/` (or `<font_dir>`), else `fallback`.
pub fn resolve_sfx_font(role: &str, fallback: &str, font_dir: &Path) -> String {
    if !is_role(role) {
        return fallback.to_string();
    }
    let sfx_dir = font_dir.join("sfx");
    for ext in ["ttf", "otf"] {
        let direct = sfx_dir.join(format!("{role}.{ext}"));
        if direct.is_file() {
            return direct.to_string_lossy().to_string();
        }
    }
    let sub = collect_fonts(&sfx_dir.join(role));
    if let Some(p) = pick_variant(&sub, role) {
        return p.to_string_lossy().to_string();
    }
    let sfx_fonts = collect_fonts(&sfx_dir);
    let all_fonts = collect_fonts(font_dir);
    for pool in [&sfx_fonts, &all_fonts] {
        for kw in keywords(role) {
            let m: Vec<PathBuf> = pool
                .iter()
                .filter(|p| norm_key(p).contains(kw) || p.parent().map(|d| norm_key(d).contains(kw)).unwrap_or(false))
                .cloned()
                .collect();
            if let Some(p) = pick_variant(&m, role) {
                return p.to_string_lossy().to_string();
            }
        }
    }
    for ext in ["ttf", "otf"] {
        let d = sfx_dir.join(format!("default.{ext}"));
        if d.is_file() {
            return d.to_string_lossy().to_string();
        }
    }
    if let Some(p) = pick_variant(&sfx_fonts, role) {
        return p.to_string_lossy().to_string();
    }
    fallback.to_string()
}

#[allow(dead_code)]
pub fn rgb_of(p: Rgb<u8>) -> [u8; 3] {
    p.0
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn dictionary_words_and_dialogue() {
        assert_eq!(classify_sfx("BOOM", None), "impact");
        assert_eq!(classify_sfx("BOOOOM!!", None), "impact");
        assert_eq!(classify_sfx("LOCK", None), "mech");
        assert_eq!(classify_sfx("LOCK THE DOOR", None), "dialogue");
        assert_eq!(classify_sfx("쾅쾅", None), "impact");
        assert_eq!(classify_sfx("", None), "dialogue");
        assert_eq!(classify_sfx("hello", Some("soft")), "soft");
    }
}
