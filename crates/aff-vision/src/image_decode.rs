//! Pure-Rust base64 & image decoding + Rayon-parallel bilinear resize & RGB normalization.

use base64::engine::general_purpose::STANDARD;
use base64::Engine;
use rayon::prelude::*;
use thiserror::Error;

#[derive(Debug, Error)]
pub enum ImageDecodeError {
    #[error("base64 decode error: {0}")]
    Base64(String),
    #[error("image decode error: {0}")]
    Image(#[from] image::ImageError),
    #[error("{0}")]
    Invalid(String),
}

#[derive(Clone, Debug, Default, PartialEq)]
pub struct DecodedImage {
    pub width: i32,
    pub height: i32,
    pub h_patches: i32,
    pub w_patches: i32,
    pub h_down: i32,
    pub w_down: i32,
    pub data: Vec<f32>,
}

const K_PATCH: i64 = 14;
const K_DOWN: i64 = 3;
const K_MIN_PIXELS: i64 = 544 * 544;
const K_MAX_TOKENS: i64 = 1024;

#[inline]
fn ceil_div(a: i64, b: i64) -> i64 {
    (a + b - 1) / b
}

#[inline]
fn llm_dim(patches: i64) -> i64 {
    ceil_div(patches, K_DOWN)
}

#[inline]
fn num_tokens(nh: i64, nw: i64) -> i64 {
    nh * (nw + 1) + 2
}

fn solve_resize_ratio(height: f64, width: f64) -> (i64, i64) {
    let r = height / width;
    let max_wf = ((K_MAX_TOKENS - 2) as f64 / r + 0.25).sqrt() - 0.5;
    let max_hf = max_wf * r;
    let cell = K_PATCH * K_DOWN;
    if max_wf < 1.0 {
        return ((K_MAX_TOKENS - 2) / 2 * cell, cell);
    }
    if max_hf < 1.0 {
        return (cell, (K_MAX_TOKENS - 3) * cell);
    }
    let beta = (max_wf.floor() * (cell as f64) / width)
        .min(max_hf.floor() * (cell as f64) / height);
    let best_h = (height * beta / (K_PATCH as f64)).floor() as i64 * K_PATCH;
    let best_w = (width * beta / (K_PATCH as f64)).floor() as i64 * K_PATCH;
    (best_h, best_w)
}

fn plan_image_grid(sw: i32, sh: i32) -> (i32, i32) {
    let mut w = sw as f64;
    let mut h = sh as f64;
    if w * h > 0.0 && w * h < K_MIN_PIXELS as f64 {
        let ratio = (K_MIN_PIXELS as f64 / (w * h)).sqrt();
        w = ((w * ratio) as i64) as f64;
        h = ((h * ratio) as i64) as f64;
    }
    let mut best_w = ceil_div((w / (K_PATCH as f64)).ceil() as i64, 1) * K_PATCH;
    let mut best_h = ceil_div((h / (K_PATCH as f64)).ceil() as i64, 1) * K_PATCH;
    let nh = llm_dim(best_h / K_PATCH);
    let nw = llm_dim(best_w / K_PATCH);
    if num_tokens(nh, nw) > K_MAX_TOKENS {
        let (bh, bw) = solve_resize_ratio(h, w);
        best_h = bh;
        best_w = bw;
    }
    (best_w as i32, best_h as i32)
}

/// Decodes base64 string (handles `data:image/...;base64,` prefix and ASCII whitespace).
pub fn base64_decode(input: &str) -> Result<Vec<u8>, ImageDecodeError> {
    let slice = if input.starts_with("data:") {
        match input.find(',') {
            Some(comma) => &input[comma + 1..],
            None => input,
        }
    } else {
        input
    };

    let out = if slice.bytes().any(|b| matches!(b, b' ' | b'\n' | b'\r' | b'\t')) {
        let cleaned: Vec<u8> = slice
            .bytes()
            .filter(|b| !matches!(b, b' ' | b'\n' | b'\r' | b'\t'))
            .collect();
        STANDARD
            .decode(&cleaned)
            .map_err(|e| ImageDecodeError::Base64(e.to_string()))?
    } else {
        STANDARD
            .decode(slice.as_bytes())
            .map_err(|e| ImageDecodeError::Base64(e.to_string()))?
    };

    if out.is_empty() {
        return Err(ImageDecodeError::Invalid("empty base64 payload".into()));
    }
    Ok(out)
}

/// Decodes raw image bytes (PNG, JPEG, WebP, BMP, GIF), resizes with aspect-preserving pad,
/// and normalizes RGB to `[-1.0, 1.0]` in parallel via Rayon.
pub fn decode_image_bytes(
    raw_data: &[u8],
    _max_tokens: i32,
) -> Result<DecodedImage, ImageDecodeError> {
    if raw_data.is_empty() {
        return Err(ImageDecodeError::Invalid("empty image buffer".into()));
    }

    let img = image::load_from_memory(raw_data)?.to_rgb8();
    let sw = img.width() as i32;
    let sh = img.height() as i32;
    if sw <= 0 || sh <= 0 {
        return Err(ImageDecodeError::Invalid("invalid image dimensions".into()));
    }
    let pixels = img.as_raw();

    let (cw, chh) = plan_image_grid(sw, sh);
    let ratio = if sw > sh {
        (cw as f64) / (sw as f64)
    } else {
        (chh as f64) / (sh as f64)
    };
    let (mut nw, mut nh) = if (sw as f64) > (sh as f64) {
        (cw, ((sh as f64) * ratio).round() as i32)
    } else {
        (((sw as f64) * ratio).round() as i32, chh)
    };
    nw = nw.clamp(1, cw);
    nh = nh.clamp(1, chh);
    let off_x = (cw - nw) / 2;
    let off_y = (chh - nh) / 2;

    let bg = (127.0f32 / 255.0f32) * 2.0f32 - 1.0f32;
    let cw_u = cw as usize;
    let ch_u = chh as usize;
    let mut data = vec![bg; cw_u * ch_u * 3];

    let sw_u = sw as usize;
    let nw_u = nw as usize;
    let ox_u = off_x as usize;
    let oy_u = off_y as usize;
    let nh_u = nh as usize;
    let row_stride = cw_u * 3;

    let active_rows = &mut data[oy_u * row_stride..(oy_u + nh_u) * row_stride];
    active_rows
        .par_chunks_exact_mut(row_stride)
        .enumerate()
        .for_each(|(dy, dst_row)| {
            let sy = ((dy as f32 + 0.5) * (sh as f32) / (nh as f32)) - 0.5;
            let y0_raw = sy.floor() as i32;
            let y1_raw = y0_raw + 1;
            let fy = sy - (y0_raw as f32);
            let y0 = y0_raw.clamp(0, sh - 1) as usize;
            let y1 = y1_raw.clamp(0, sh - 1) as usize;

            for dx in 0..nw_u {
                let sx = ((dx as f32 + 0.5) * (sw as f32) / (nw as f32)) - 0.5;
                let x0_raw = sx.floor() as i32;
                let x1_raw = x0_raw + 1;
                let fx = sx - (x0_raw as f32);
                let x0 = x0_raw.clamp(0, sw - 1) as usize;
                let x1 = x1_raw.clamp(0, sw - 1) as usize;

                let w00 = (1.0 - fx) * (1.0 - fy);
                let w01 = fx * (1.0 - fy);
                let w10 = (1.0 - fx) * fy;
                let w11 = fx * fy;

                let p00 = (y0 * sw_u + x0) * 3;
                let p01 = (y0 * sw_u + x1) * 3;
                let p10 = (y1 * sw_u + x0) * 3;
                let p11 = (y1 * sw_u + x1) * 3;

                let dst = (ox_u + dx) * 3;
                for c in 0..3 {
                    let v = (pixels[p00 + c] as f32) * w00
                        + (pixels[p01 + c] as f32) * w01
                        + (pixels[p10 + c] as f32) * w10
                        + (pixels[p11 + c] as f32) * w11;
                    dst_row[dst + c] = (v / 255.0f32) * 2.0f32 - 1.0f32;
                }
            }
        });

    let h_patches = chh / (K_PATCH as i32);
    let w_patches = cw / (K_PATCH as i32);
    Ok(DecodedImage {
        width: cw,
        height: chh,
        h_patches,
        w_patches,
        h_down: llm_dim(h_patches as i64) as i32,
        w_down: llm_dim(w_patches as i64) as i32,
        data,
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use image::{ImageFormat, RgbImage};
    use std::io::Cursor;

    #[test]
    fn base64_with_data_uri_and_whitespace() {
        let b64 = "data:image/png;base64, SGVs\nbG8= ";
        assert_eq!(base64_decode(b64).unwrap(), b"Hello");
    }

    #[test]
    fn png_decode_and_resize_normalize() {
        let mut img = RgbImage::new(64, 48);
        for p in img.pixels_mut() {
            *p = image::Rgb([255, 0, 127]);
        }
        let mut png_bytes = Vec::new();
        img.write_to(&mut Cursor::new(&mut png_bytes), ImageFormat::Png)
            .unwrap();

        let dec = decode_image_bytes(&png_bytes, 1024).unwrap();
        assert_eq!(dec.width % 14, 0);
        assert_eq!(dec.height % 14, 0);
        assert_eq!(dec.data.len(), (dec.width * dec.height * 3) as usize);
        // Check center pixel is normalized ~[1.0, -1.0, ~0.0]
        let cy = (dec.height / 2) as usize;
        let cx = (dec.width / 2) as usize;
        let idx = (cy * (dec.width as usize) + cx) * 3;
        assert!((dec.data[idx] - 1.0).abs() < 1e-3);
        assert!((dec.data[idx + 1] + 1.0).abs() < 1e-3);
    }
}
