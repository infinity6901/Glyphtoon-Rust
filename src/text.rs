//! Font loading, text measuring and text drawing (fill + round stroke) on RGBA layers.

use crate::imgops::distance_inside;
use ab_glyph::{point, Font, FontArc, ScaleFont};
use image::{GrayImage, Luma, Rgba, RgbaImage};
use once_cell::sync::Lazy;
use parking_lot::Mutex;
use std::collections::HashMap;
use std::sync::Arc;

static FONTS: Lazy<Mutex<HashMap<String, Arc<FontArc>>>> = Lazy::new(|| Mutex::new(HashMap::new()));

pub fn load_font(path: &str) -> Result<Arc<FontArc>, String> {
    if let Some(f) = FONTS.lock().get(path) {
        return Ok(f.clone());
    }
    let data = std::fs::read(path).map_err(|e| format!("{path}: {e}"))?;
    let font = FontArc::try_from_vec(data).map_err(|e| format!("{path}: {e}"))?;
    let arc = Arc::new(font);
    let mut g = FONTS.lock();
    if g.len() > 256 {
        g.clear();
    }
    g.insert(path.to_string(), arc.clone());
    Ok(arc)
}

pub fn font_from_bytes(data: Vec<u8>) -> Result<FontArc, String> {
    FontArc::try_from_vec(data).map_err(|e| e.to_string())
}

/// Family and style names of a font file (like PIL's `getname()`).
pub fn font_names(data: &[u8]) -> Option<(String, String)> {
    let face = ttf_parser::Face::parse(data, 0).ok()?;
    let mut family = None;
    let mut style = None;
    for n in face.names() {
        let Some(s) = n.to_string() else { continue };
        match n.name_id {
            ttf_parser::name_id::TYPOGRAPHIC_FAMILY if family.is_none() => family = Some(s),
            ttf_parser::name_id::FAMILY if family.is_none() => family = Some(s),
            ttf_parser::name_id::SUBFAMILY if style.is_none() => style = Some(s),
            _ => {}
        }
    }
    Some((family?, style.unwrap_or_else(|| "Regular".into())))
}

fn scale(font: &FontArc, px: f32) -> ab_glyph::PxScale {
    font.pt_to_px_scale(px).unwrap_or(ab_glyph::PxScale::from(px))
}

/// Advance width of `text` in pixels at em size `px` (includes kerning).
pub fn text_width(font: &FontArc, px: f32, text: &str) -> f32 {
    let sf = font.as_scaled(scale(font, px));
    let mut w = 0.0;
    let mut prev = None;
    for ch in text.chars() {
        let id = sf.glyph_id(ch);
        if let Some(p) = prev {
            w += sf.kern(p, id);
        }
        w += sf.h_advance(id);
        prev = Some(id);
    }
    w
}

pub fn ascent_descent(font: &FontArc, px: f32) -> (f32, f32) {
    let sf = font.as_scaled(scale(font, px));
    (sf.ascent(), sf.descent())
}

fn composite(layer: &mut RgbaImage, x: i32, y: i32, rgb: [u8; 3], a: f32) {
    if a <= 0.0 || x < 0 || y < 0 || x >= layer.width() as i32 || y >= layer.height() as i32 {
        return;
    }
    let dst = layer.get_pixel_mut(x as u32, y as u32);
    let da = dst.0[3] as f32 / 255.0;
    let out_a = a + da * (1.0 - a);
    if out_a <= 0.0 {
        return;
    }
    for c in 0..3 {
        let v = (rgb[c] as f32 * a + dst.0[c] as f32 * da * (1.0 - a)) / out_a;
        dst.0[c] = v.round().clamp(0.0, 255.0) as u8;
    }
    dst.0[3] = (out_a * 255.0).round().clamp(0.0, 255.0) as u8;
}

/// Draw one line of text centred horizontally on `cx` and vertically (ascender/descender middle) on `cy`.
/// `stroke` > 0 adds a round outline of that width in `stroke_fill`.
#[allow(clippy::too_many_arguments)]
pub fn draw_line(
    layer: &mut RgbaImage,
    font: &FontArc,
    px: f32,
    text: &str,
    cx: f32,
    cy: f32,
    fill: [u8; 3],
    stroke: i32,
    stroke_fill: [u8; 3],
) {
    if text.is_empty() {
        return;
    }
    let sc = scale(font, px);
    let sf = font.as_scaled(sc);
    let width = text_width(font, px, text);
    let (asc, desc) = (sf.ascent(), sf.descent());
    let baseline = cy + (asc + desc) / 2.0;
    let x_start = cx - width / 2.0;
    let pad = stroke.max(0) + 2;
    let ox = (x_start.floor() as i32) - pad;
    let oy = ((baseline - asc).floor() as i32) - pad;
    let bw = (width.ceil() as i32 + 2 * pad + 4).max(1) as usize;
    let bh = ((asc - desc).ceil() as i32 + 2 * pad + 4).max(1) as usize;
    let mut cov = vec![0f32; bw * bh];
    let mut pen = x_start;
    let mut prev = None;
    for ch in text.chars() {
        let id = sf.glyph_id(ch);
        if let Some(p) = prev {
            pen += sf.kern(p, id);
        }
        let glyph = id.with_scale_and_position(sc, point(pen - ox as f32, baseline - oy as f32));
        if let Some(outlined) = font.outline_glyph(glyph) {
            let b = outlined.px_bounds();
            outlined.draw(|gx, gy, c| {
                let x = b.min.x as i32 + gx as i32;
                let y = b.min.y as i32 + gy as i32;
                if x >= 0 && y >= 0 && (x as usize) < bw && (y as usize) < bh {
                    let i = y as usize * bw + x as usize;
                    cov[i] = (cov[i] + c).min(1.0);
                }
            });
        }
        pen += sf.h_advance(id);
        prev = Some(id);
    }
    if stroke > 0 {
        // round outline: distance from the glyph shape
        let solid = GrayImage::from_fn(bw as u32, bh as u32, |x, y| {
            Luma([if cov[y as usize * bw + x as usize] > 0.5 { 0 } else { 255 }])
        });
        let dist = distance_inside(&solid); // distance of background pixels to the nearest glyph pixel
        for y in 0..bh {
            for x in 0..bw {
                let d = dist[y * bw + x];
                let a = (stroke as f32 + 0.5 - d).clamp(0.0, 1.0);
                if a > 0.0 {
                    composite(layer, ox + x as i32, oy + y as i32, stroke_fill, a);
                }
            }
        }
    }
    for y in 0..bh {
        for x in 0..bw {
            let a = cov[y * bw + x];
            if a > 0.0 {
                composite(layer, ox + x as i32, oy + y as i32, fill, a);
            }
        }
    }
}

/// Alpha-over `top` onto `base` (both RGBA, `top` placed at x, y; may hang over the edges).
pub fn paste_rgba(base: &mut RgbaImage, top: &RgbaImage, x: i32, y: i32) {
    for ty in 0..top.height() as i32 {
        for tx in 0..top.width() as i32 {
            let p = top.get_pixel(tx as u32, ty as u32).0;
            if p[3] > 0 {
                composite(base, x + tx, y + ty, [p[0], p[1], p[2]], p[3] as f32 / 255.0);
            }
        }
    }
}

pub fn transparent(w: u32, h: u32) -> RgbaImage {
    RgbaImage::from_pixel(w.max(1), h.max(1), Rgba([0, 0, 0, 0]))
}
