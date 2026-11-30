use aff_format::AffReader;
use aff_tools::{format_aff_info, run_tool, ArgCursor, ToolFailure};
use std::hint::black_box;
use std::time::Instant;

const USAGE: &str = "usage: aff-info <file.aff> [--experts] [--bench N] [--topk K]";

struct SplitMix64(u64);

impl SplitMix64 {
    fn next_u64(&mut self) -> u64 {
        self.0 = self.0.wrapping_add(0x9E37_79B9_7F4A_7C15);
        let mut z = self.0;
        z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        z ^ (z >> 31)
    }
}

fn bench_access(r: &AffReader, steps: usize, topk: usize) {
    let layers = r.layer_count() as usize;
    if layers == 0 {
        return;
    }
    let mut rng = SplitMix64(20_260_729);
    let mut sink = 0u64;
    let mut bytes = 0u64;

    for l in 0..layers {
        let desc = r.layer(l);
        for _ in 0..topk {
            let e = (rng.next_u64() % (desc.n_experts as u64)) as u32;
            let slice = r.expert_slice(l as u32, e);
            for o in (0..slice.len()).step_by(4096) {
                sink = sink.wrapping_add(slice[o] as u64);
            }
        }
    }

    let t0 = Instant::now();
    for _ in 0..steps {
        for l in 0..layers {
            let desc = r.layer(l);
            for _ in 0..topk {
                let e = (rng.next_u64() % (desc.n_experts as u64)) as u32;
                let slice = r.expert_slice(l as u32, e);
                for o in (0..slice.len()).step_by(64) {
                    sink = sink.wrapping_add(slice[o] as u64);
                }
                bytes += desc.stride;
            }
        }
    }
    let sec = t0.elapsed().as_secs_f64();
    black_box(sink);

    println!("\naccess benchmark ({steps} steps x {layers} layers x top-{topk})");
    println!(
        "  read        {:.2} GiB in {sec:.3} s",
        (bytes as f64) / 1_073_741_824.0
    );
    println!("  bandwidth   {:.1} GB/s", (bytes as f64) / sec / 1e9);
    println!(
        "  per step    {:.2} ms  -> {:.1} tok/s if this were the only cost",
        sec / (steps as f64) * 1e3,
        (steps as f64) / sec
    );
}

fn main() -> ! {
    run_tool(USAGE, |args| {
        if args.is_empty() {
            return Err(ToolFailure::Usage(USAGE.into()));
        }
        let path = &args[0];
        let mut show_experts = false;
        let mut bench_steps = 0i32;
        let mut topk = 6i32;

        let mut cur = ArgCursor::new(&args[1..]);
        while let Some(a) = cur.next_arg() {
            match a {
                "--experts" => show_experts = true,
                "--bench" => bench_steps = cur.next_i32(10),
                "--topk" => topk = cur.next_i32(6),
                _ => {}
            }
        }
        if topk < 1 {
            topk = 1;
        }

        let r = AffReader::open(path).map_err(|e| ToolFailure::Fatal(format!("error: {e}")))?;
        print!("{}", format_aff_info(&r, path, show_experts));

        if bench_steps > 0 {
            bench_access(&r, bench_steps as usize, topk as usize);
        }
        Ok(())
    })
}
