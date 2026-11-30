use aff_tools::{run_tool, ToolFailure};
use aff_vision::{decode_image_bytes, DecodedImage, ViT};
use std::fs;
use std::io::{BufWriter, Write};
use std::time::Instant;

const USAGE: &str = "usage: aff-vitcheck [model_dir [image_file [out.bin]]]";

fn main() -> ! {
    run_tool(USAGE, |args| {
        let env_dir = std::env::var("HF_MODEL_DIR").ok();
        let mut model_dir = env_dir
            .unwrap_or_else(|| "/models/DeepSeek-V4.1-Flash-UNCENSORED-FP8".to_string());
        if let Some(first) = args.first() {
            model_dir = first.clone();
        }

        aff_ui::out(&format!("aff-vitcheck: loading ViT from {model_dir}\n"));
        let t0 = Instant::now();
        let vit = ViT::load(&model_dir).map_err(|e| {
            aff_ui::err(&format!("failed to load ViT: {e}\n"));
            ToolFailure::Fatal(format!("failed to load ViT: {e}"))
        })?;
        let load_ms = t0.elapsed().as_secs_f64() * 1e3;
        aff_ui::out(&format!("ViT loaded successfully in {load_ms:.1} ms\n"));

        if let Some(img_path) = args.get(1) {
            let raw = fs::read(img_path).map_err(|_| {
                let msg = format!("cannot read image {img_path}\n");
                aff_ui::err(&msg);
                ToolFailure::Fatal(msg)
            })?;
            if raw.is_empty() {
                let msg = format!("cannot read image {img_path}\n");
                aff_ui::err(&msg);
                return Err(ToolFailure::Fatal(msg));
            }
            let img = decode_image_bytes(&raw, 1024).map_err(|e| {
                let msg = format!("image decode failed: {e}\n");
                aff_ui::err(&msg);
                ToolFailure::Fatal(msg)
            })?;
            aff_ui::out(&format!(
                "image {}x{} -> {}x{} patches, {}x{} token grid\n",
                img.width, img.height, img.h_patches, img.w_patches, img.h_down, img.w_down
            ));
            let f0 = Instant::now();
            let (emb, nt) = vit.forward(&img).map_err(|e| {
                let msg = format!("ViT forward failed: {e}\n");
                aff_ui::err(&msg);
                ToolFailure::Fatal(msg)
            })?;
            let fwd = f0.elapsed().as_secs_f64() * 1e3;
            aff_ui::out(&format!(
                "forward {fwd:.1} ms, {nt} tokens, {} elements\n",
                emb.len()
            ));
            if let Some(out_path) = args.get(2) {
                let f = fs::File::create(out_path).map_err(|e| {
                    ToolFailure::Fatal(format!("cannot write {out_path}: {e}"))
                })?;
                let mut w = BufWriter::new(f);
                for &v in &emb {
                    w.write_all(&v.to_le_bytes())
                        .map_err(|e| ToolFailure::Fatal(format!("write {out_path}: {e}")))?;
                }
                w.flush()
                    .map_err(|e| ToolFailure::Fatal(format!("flush {out_path}: {e}")))?;
                aff_ui::out(&format!("wrote {out_path}\n"));
            }
            return Ok(());
        }

        // Synthetic 378x378 gradient image (9x9 downsampled tokens)
        let width = 378i32;
        let height = 378i32;
        let h_patches = height / 14;
        let w_patches = width / 14;
        let h_down = h_patches / 3;
        let w_down = w_patches / 3;
        let mut data = vec![0.0f32; (width * height * 3) as usize];
        for y in 0..height {
            for x in 0..width {
                let idx = ((y * width + x) * 3) as usize;
                data[idx] = (x as f32) / (width as f32) * 2.0 - 1.0;
                data[idx + 1] = (y as f32) / (height as f32) * 2.0 - 1.0;
                data[idx + 2] = 0.5;
            }
        }
        let img = DecodedImage {
            width,
            height,
            h_patches,
            w_patches,
            h_down,
            w_down,
            data,
        };

        aff_ui::out(&format!(
            "Running ViT forward pass for {}x{} image ({} patches, {}x{} downsampled tokens)...\n",
            img.width,
            img.height,
            img.h_patches * img.w_patches,
            img.h_down,
            img.w_down
        ));

        let f0 = Instant::now();
        let (embeddings, n_tokens) = vit.forward(&img).map_err(|e| {
            let msg = format!("ViT forward failed: {e}\n");
            aff_ui::err(&msg);
            ToolFailure::Fatal(msg)
        })?;
        let fwd_ms = f0.elapsed().as_secs_f64() * 1e3;

        aff_ui::out(&format!("ViT forward completed in {fwd_ms:.1} ms!\n"));
        aff_ui::out(&format!(
            "Produced {n_tokens} visual tokens (dim 5120, total elements {})\n",
            embeddings.len()
        ));

        let expected_tokens = (1 + img.h_down * (img.w_down + 1) + 1) as u32;
        if n_tokens != expected_tokens {
            let msg = format!("token count mismatch: expected {expected_tokens}, got {n_tokens}\n");
            aff_ui::err(&msg);
            return Err(ToolFailure::Fatal(msg));
        }

        let mut nan_count = 0usize;
        let mut min_val = f32::MAX;
        let mut max_val = f32::MIN;
        let mut sum = 0.0f64;
        for &v in &embeddings {
            if !v.is_finite() {
                nan_count += 1;
            }
            if v < min_val {
                min_val = v;
            }
            if v > max_val {
                max_val = v;
            }
            sum += v as f64;
        }
        let mean_val = (sum / (embeddings.len() as f64)) as f32;

        if nan_count > 0 {
            let msg = format!("FATAL: {nan_count} NaN or Inf values detected in embeddings!\n");
            aff_ui::err(&msg);
            return Err(ToolFailure::Fatal(msg));
        }

        aff_ui::out(&format!(
            "Sanity check PASSED: 0 NaNs, min={min_val:.4}, max={max_val:.4}, mean={mean_val:.4}\n"
        ));
        Ok(())
    })
}
