use aff_engram::{EngramConsts, EngramHash, EngramTables};
use aff_tools::{run_tool, ArgCursor, ToolFailure};
use std::fs::{self, File};
use std::io::{self, BufWriter, Write};
use std::sync::Arc;

const USAGE: &str = "usage: aff-engramcheck <model.engram> <ids.txt> [--decode | --resume K | --resume-noseed K] [--gather <ckpt-dir> <out.bin>]";

fn main() -> ! {
    run_tool(USAGE, |args| {
        if args.len() < 2 {
            return Err(ToolFailure::Usage(
                "usage: aff-engramcheck <model.engram> <ids.txt> [--decode]".into(),
            ));
        }
        let engram_path = &args[0];
        let ids_path = &args[1];

        let mut decode = false;
        let mut resume = false;
        let mut noseed = false;
        let mut resume_at = 0usize;
        let mut gather_dir: Option<String> = None;
        let mut gather_out: Option<String> = None;

        let mut cur = ArgCursor::new(&args[2..]);
        while let Some(a) = cur.next_arg() {
            match a {
                "--decode" => decode = true,
                "--resume" | "--resume-noseed" => {
                    resume = true;
                    noseed = a == "--resume-noseed";
                    let Some(k_str) = cur.next_arg() else {
                        return Err(ToolFailure::Usage(format!(
                            "fatal: {a} requires K"
                        )));
                    };
                    resume_at = k_str.parse::<usize>().unwrap_or(0);
                }
                "--gather" => {
                    let Some(d) = cur.next_arg() else {
                        return Err(ToolFailure::Usage(
                            "fatal: --gather requires <ckpt-dir> <out.bin>".into(),
                        ));
                    };
                    let Some(o) = cur.next_arg() else {
                        return Err(ToolFailure::Usage(
                            "fatal: --gather requires <ckpt-dir> <out.bin>".into(),
                        ));
                    };
                    gather_dir = Some(d.to_owned());
                    gather_out = Some(o.to_owned());
                }
                other => {
                    return Err(ToolFailure::Usage(format!(
                        "fatal: unrecognised argument '{other}'"
                    )));
                }
            }
        }

        let c = Arc::new(
            EngramConsts::load(engram_path).map_err(|e| ToolFailure::Fatal(format!("fatal: {e}")))?,
        );
        eprintln!(
            "engram: {} layers, {}-gram, {} heads, head_dim {}, {} cols/layer; vocab {} -> {}, pad {}; rows {}/{}",
            c.n_layer,
            c.max_ngram,
            c.n_heads,
            c.head_dim,
            c.n_cols,
            c.vocab,
            c.cvocab,
            c.pad,
            c.rows.first().copied().unwrap_or(0),
            c.rows.get(1).copied().unwrap_or(0)
        );

        let ids_text = fs::read_to_string(ids_path)
            .map_err(|_| ToolFailure::Fatal(format!("fatal: cannot open {ids_path}")))?;
        let ids: Vec<u32> = ids_text
            .split_whitespace()
            .filter_map(|tok| tok.parse::<i64>().ok().map(|v| v as u32))
            .collect();
        if ids.is_empty() {
            return Err(ToolFailure::Fatal("fatal: no ids".into()));
        }

        let n_layer = c.n_layer as usize;
        let n_cols = c.n_cols as usize;
        let row = n_layer * n_cols;

        let mut h = EngramHash::new(Arc::clone(&c), (ids.len() + 8) as u64);
        let mut out = vec![0i64; ids.len() * row];
        if decode {
            for t in 0..ids.len() {
                h.push(
                    &ids[t..t + 1],
                    t as u64,
                    &mut out[t * row..(t + 1) * row],
                    None,
                );
            }
        } else {
            h.push(&ids, 0, &mut out, None);
        }

        if resume {
            if resume_at == 0 || resume_at >= ids.len() {
                return Err(ToolFailure::Usage(format!(
                    "fatal: --resume K needs 0 < K < {}",
                    ids.len()
                )));
            }
            let other: Vec<u32> = ids.iter().copied().rev().collect();
            let mut scratch = vec![0i64; other.len() * row];
            let mut r = EngramHash::new(Arc::clone(&c), (ids.len() + 8) as u64);
            r.push(&other, 0, &mut scratch, None);
            if !noseed {
                let k = resume_at.min(r.lookback() as usize);
                r.seed(&ids[resume_at - k..resume_at], (resume_at - k) as u64);
            }
            r.push(&ids[resume_at..], resume_at as u64, &mut out[resume_at * row..], None);
        }

        if let (Some(gdir), Some(gout)) = (gather_dir.as_deref(), gather_out.as_deref()) {
            let t = EngramTables::open(Arc::clone(&c), gdir)
                .map_err(|e| ToolFailure::Fatal(format!("fatal: {e}")))?;
            eprintln!(
                "engram tables: {:.1} GiB mapped",
                (t.bytes() as f64) / (1024.0 * 1024.0 * 1024.0)
            );
            let row_elems = n_cols * (c.head_dim as usize);
            let mut gather_row = vec![0.0f32; row_elems];
            let gf = File::create(gout)
                .map_err(|_| ToolFailure::Fatal(format!("fatal: cannot write {gout}")))?;
            let mut gw = BufWriter::new(gf);
            for tt in 0..ids.len() {
                for l in 0..n_layer {
                    let id_slice = &out[(tt * n_layer + l) * n_cols..(tt * n_layer + l + 1) * n_cols];
                    t.gather(l as u32, id_slice, &mut gather_row);
                    for &val in &gather_row {
                        gw.write_all(&val.to_le_bytes())
                            .map_err(|e| ToolFailure::Fatal(format!("fatal: write {gout}: {e}")))?;
                    }
                }
            }
            gw.flush()
                .map_err(|e| ToolFailure::Fatal(format!("fatal: flush {gout}: {e}")))?;
            eprintln!(
                "wrote {} x {} x {} f32 to {gout}",
                ids.len(),
                n_layer,
                row_elems
            );
        }

        let stdout = io::stdout();
        let mut sout = BufWriter::new(stdout.lock());
        for t in 0..ids.len() {
            for l in 0..n_layer {
                let r = &out[(t * n_layer + l) * n_cols..(t * n_layer + l + 1) * n_cols];
                let _ = write!(sout, "{t} {l}");
                for &v in r {
                    let _ = write!(sout, " {v}");
                }
                let _ = writeln!(sout);
            }
        }
        let _ = sout.flush();
        Ok(())
    })
}
