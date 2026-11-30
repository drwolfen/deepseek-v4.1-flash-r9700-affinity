use aff_format::AffReader;
use aff_tools::{run_tool, verify_fp8_container, ToolFailure};

const USAGE: &str = "usage: aff-fp8check model.aff <ckpt-dir>";

fn main() -> ! {
    run_tool(USAGE, |args| {
        if args.len() < 2 {
            return Err(ToolFailure::Usage("aff-fp8check model.aff <ckpt-dir>".into()));
        }
        let r = AffReader::open(&args[0]).map_err(|e| ToolFailure::Fatal(e.to_string()))?;
        let rep = verify_fp8_container(&r, &args[1])?;
        for line in &rep.lines {
            println!("{line}");
        }
        println!(
            "fp8check: {} tensors, worst rel {:.2e}, {} bad",
            rep.checked, rep.worst_rel, rep.bad
        );
        if rep.bad > 0 {
            std::process::exit(1);
        }
        Ok(())
    })
}
