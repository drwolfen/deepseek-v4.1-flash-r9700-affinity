use aff_format::AffReader;
use aff_tools::{atoi_i32, compute_exphash, run_tool, ToolFailure};
use std::io::{self, BufWriter, Write};

const USAGE: &str = "usage: aff-exphash model.aff [layers]";

fn main() -> ! {
    run_tool(USAGE, |args| {
        let Some(path) = args.first() else {
            return Err(ToolFailure::Usage("aff-exphash model.aff [layers]".into()));
        };
        let max_layers = args.get(1).map(|s| atoi_i32(s) as u32);
        let r = AffReader::open(path).map_err(|e| ToolFailure::Fatal(e.to_string()))?;
        let hashes = compute_exphash(&r, max_layers);
        let stdout = io::stdout();
        let mut out = BufWriter::new(stdout.lock());
        for (l, e, h) in hashes {
            let _ = writeln!(out, "{l} {e} {h:016x}");
        }
        let _ = out.flush();
        Ok(())
    })
}
