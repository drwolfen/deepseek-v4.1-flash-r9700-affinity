use aff_core::ModelConfig;
use aff_format::AffReader;
use aff_tools::{format_cfgcheck, run_tool, ToolFailure};

const USAGE: &str = "usage: aff-cfgcheck model.aff";

fn main() -> ! {
    run_tool(USAGE, |args| {
        let Some(path) = args.first() else {
            return Err(ToolFailure::Usage("aff-cfgcheck model.aff".into()));
        };
        let r = AffReader::open(path).map_err(|e| ToolFailure::Fatal(e.to_string()))?;
        let meta = r.meta().map_err(|e| ToolFailure::Fatal(e.to_string()))?;
        let c = ModelConfig::from_json(meta)
            .map_err(|e| ToolFailure::Fatal(format!("config: {e}")))?;
        print!("{}", format_cfgcheck(&c));
        Ok(())
    })
}
