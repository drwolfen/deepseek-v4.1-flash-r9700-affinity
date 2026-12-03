use aff_tools::quantize::{run_quantize, QuantizeOptions};
use aff_tools::{atoi_i32, run_tool, ArgCursor, ToolFailure};
use std::path::PathBuf;

const USAGE: &str = "\
aff-quantize --src <ckpt-dir> --out model.aff [--imatrix f.dat] [--layers N]
aff-quantize --src <ckpt-dir> --out model.dspark.aff --dspark --codebook model.aff

  --src DIR        checkpoint directory: config.json and the safetensors shards
  --out FILE       container to write (default model.aff)
  --imatrix FILE   importance weights, in llama.cpp's imatrix format. Also supplies the
                   expert popularity profile the placement engine reads at load
  --layers N       quantise only the first N layers. A truncated container loads and
                   decodes fluent nonsense; it is for exercising the pipeline, not for
                   inference
  --threads N      worker threads (default: one per core). Does not affect the output
  --dspark         quantise the mtp.* draft stages instead of the model
  --hadamard       apply block-32 randomized Walsh-Hadamard transform to expert weights
  --codebook FILE  read the expert codebook from this container rather than fitting
                   one. Required under --dspark
  --mxfp4-layers SPEC
                   comma/range layer list (e.g. 24-30,32) keeping gate/up/down in MXFP4
  --mxfp4-down-layers SPEC
                   comma/range layer list keeping down projection in MXFP4
  --reuse-aff FILE incremental builder: copy dense tensors, codebook, profile, and
                   unchanged experts from FILE; stream MXFP4 layers from --src

Distributed (amdnas fork):
  --codebook-out FILE  fit the codebook, save it raw, and exit
  --codebook-raw FILE  use a raw codebook from --codebook-out instead of fitting
  --cb-spread          fit from experts spread over all layers, not layer 0 only
  --experts-dir DIR    encode experts only, one DIR/L###.affx per layer (resumable)
  --layer-range A:B    with --experts-dir: layers A..B-1 only
  --experts-from DIR   write the container, taking every expert from DIR's blobs

The container is a pure function of the checkpoint and the imatrix: the same inputs
give a byte-identical file. Thread count, the order the shards are read in, and
whether the host CPU has AVX-512 do not enter into it.";

fn main() -> ! {
    run_tool(USAGE, |args| {
        let mut opts = QuantizeOptions::default();
        let mut cur = ArgCursor::new(args);
        while let Some(a) = cur.next_arg() {
            match a {
                "--src" => opts.src = PathBuf::from(cur.next_value()),
                "--out" => opts.out = PathBuf::from(cur.next_value()),
                "--layers" => opts.want_layers = cur.next_i32(-1),
                "--imatrix" => opts.imat_path = Some(PathBuf::from(cur.next_value())),
                "--threads" => opts.nthread = cur.next_i32(1).max(1) as usize,
                "--dspark" => opts.dspark = true,
                "--hadamard" => opts.use_hadamard = true,
                "--codebook" => opts.cb_from = Some(PathBuf::from(cur.next_value())),
                "--codebook-out" => opts.cb_out = Some(PathBuf::from(cur.next_value())),
                "--codebook-raw" => opts.cb_raw = Some(PathBuf::from(cur.next_value())),
                "--cb-spread" => opts.cb_spread = true,
                "--experts-dir" => opts.ex_dir = Some(PathBuf::from(cur.next_value())),
                "--experts-from" => opts.ex_from = Some(PathBuf::from(cur.next_value())),
                "--mxfp4-layers" => {
                    opts.mxfp4_layers = Some(cur.next_value().to_owned());
                }
                "--mxfp4-down-layers" => {
                    opts.mxfp4_down_layers = Some(cur.next_value().to_owned());
                }
                "--reuse-aff" => opts.reuse_aff = Some(PathBuf::from(cur.next_value())),
                "--layer-range" => {
                    let r = cur.next_value();
                    let Some((a_s, b_s)) = r.split_once(':') else {
                        return Err(ToolFailure::Usage(
                            "error: --layer-range wants A:B".into(),
                        ));
                    };
                    opts.lr_begin = atoi_i32(a_s);
                    opts.lr_end = atoi_i32(b_s);
                }
                other => {
                    return Err(ToolFailure::Usage(format!(
                        "error: unrecognised argument '{other}'. Try --help."
                    )));
                }
            }
        }
        run_quantize(&opts)
    })
}
