//! Minimal layered PSD writer: original (hidden), cleaned page and lettering as three RGBA layers.

use image::{RgbImage, RgbaImage};

pub const PSD_MAX_SIDE: u32 = 30000;

fn be16(v: &mut Vec<u8>, x: u16) {
    v.extend_from_slice(&x.to_be_bytes());
}
fn be32(v: &mut Vec<u8>, x: u32) {
    v.extend_from_slice(&x.to_be_bytes());
}

struct Layer<'a> {
    name: &'a str,
    visible: bool,
    pixels: RgbaImage,
}

fn pascal_name(name: &str) -> Vec<u8> {
    let bytes: Vec<u8> = name.bytes().take(255).collect();
    let mut v = vec![bytes.len() as u8];
    v.extend(&bytes);
    while v.len() % 4 != 0 {
        v.push(0);
    }
    v
}

/// `original` / `cleaned` / `text` all share one size; `merged` is the flattened preview.
pub fn build_psd(original: &RgbImage, cleaned: &RgbImage, text: &RgbaImage, merged: &RgbImage) -> Result<Vec<u8>, String> {
    let (w, h) = (cleaned.width(), cleaned.height());
    if w.max(h) > PSD_MAX_SIDE {
        return Err(format!("This page is {w}x{h}px; PSD files are limited to {PSD_MAX_SIDE}px per side. Use PNG instead."));
    }
    let opaque = |im: &RgbImage| image::DynamicImage::ImageRgb8(im.clone()).to_rgba8();
    let layers = [
        Layer { name: "Original", visible: false, pixels: opaque(original) },
        Layer { name: "Cleaned page", visible: true, pixels: opaque(cleaned) },
        Layer { name: "Lettering", visible: true, pixels: text.clone() },
    ];
    let plane = (w * h) as usize;

    let mut records = Vec::new();
    let mut data = Vec::new();
    for l in &layers {
        be32(&mut records, 0); // top
        be32(&mut records, 0); // left
        be32(&mut records, h);
        be32(&mut records, w);
        be16(&mut records, 4);
        for id in [-1i16, 0, 1, 2] {
            be16(&mut records, id as u16);
            be32(&mut records, 2 + plane as u32);
        }
        records.extend_from_slice(b"8BIMnorm");
        records.push(255);
        records.push(0);
        records.push(if l.visible { 0 } else { 2 });
        records.push(0);
        let name = pascal_name(l.name);
        be32(&mut records, (4 + 4 + name.len()) as u32);
        be32(&mut records, 0); // layer mask
        be32(&mut records, 0); // blending ranges
        records.extend(name);
        for ch in [3usize, 0, 1, 2] {
            be16(&mut data, 0); // raw
            data.extend(l.pixels.as_raw().chunks_exact(4).map(|p| p[ch]));
        }
    }
    let mut layer_info = Vec::new();
    be16(&mut layer_info, layers.len() as u16);
    layer_info.extend(records);
    layer_info.extend(data);
    if layer_info.len() % 2 == 1 {
        layer_info.push(0);
    }

    let mut out = Vec::with_capacity(layer_info.len() + plane * 3 + 64);
    out.extend_from_slice(b"8BPS");
    be16(&mut out, 1);
    out.extend_from_slice(&[0; 6]);
    be16(&mut out, 3);
    be32(&mut out, h);
    be32(&mut out, w);
    be16(&mut out, 8);
    be16(&mut out, 3); // RGB
    be32(&mut out, 0); // color mode data
    be32(&mut out, 0); // image resources
    be32(&mut out, (4 + layer_info.len() + 4) as u32);
    be32(&mut out, layer_info.len() as u32);
    out.extend(layer_info);
    be32(&mut out, 0); // global layer mask info
    be16(&mut out, 0); // merged image, raw
    for ch in 0..3 {
        out.extend(merged.as_raw().chunks_exact(3).map(|p| p[ch]));
    }
    Ok(out)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn header_and_size() {
        let a = RgbImage::from_pixel(4, 3, image::Rgb([10, 20, 30]));
        let t = RgbaImage::from_pixel(4, 3, image::Rgba([0, 0, 0, 0]));
        let p = build_psd(&a, &a, &t, &a).unwrap();
        assert_eq!(&p[..4], b"8BPS");
        assert_eq!(u32::from_be_bytes(p[14..18].try_into().unwrap()), 3);
        assert_eq!(u32::from_be_bytes(p[18..22].try_into().unwrap()), 4);
    }
}
