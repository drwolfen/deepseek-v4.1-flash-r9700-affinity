//! DeepSeek-V4 / V4.1 chat prompt encoding, DSML repair, completion parsing, and streaming tool scanning.

pub mod encode;
pub mod json;
pub mod parse;

pub use encode::{
    encode_messages, ChatMsg, EncodeOpts, ReasoningEffort, ThinkingMode, ToolCall, ToolDef, K_BOS,
    K_DSML, K_EOS_STR, K_REMINDER, K_SYSTEM, K_THINK_END, K_THINK_START, K_TOOL_CALLS_OPEN,
    K_TOOL_CALLS_OPEN_V41, K_USER, K_ASSISTANT,
};
pub use parse::{
    parse_completion, repair_bare_dsml, split_thinking_fallback, tool_block_close_end,
    ParsedMessage, ToolBlockScanState,
};

#[cfg(test)]
mod tests {
    use super::*;
    use std::borrow::Cow;

    #[test]
    fn test_tool_namespace_and_dsml_parity() {
        let opts = EncodeOpts {
            v41: true,
            thinking_mode: ThinkingMode::Thinking,
            effort_budget: 75,
            ..Default::default()
        };
        let mut sys = ChatMsg::new("system", "You are a helpful assistant.");
        sys.tools.push(ToolDef::borrowed(
            r#"{"name":"search","description":"Search files","parameters":{"type":"object"},"namespace":{"name":"mcp","description":"MCP server"}}"#,
            "",
            "",
        ));
        let usr = ChatMsg::new("user", "Find main.cpp");
        let prompt = encode_messages(&[sys.clone(), usr.clone()], &opts);
        assert!(prompt.contains(r#""name": "mcp::search""#));
        assert!(prompt.contains(r#""description": "MCP server\nSearch files""#));
        assert!(!prompt.contains(r#""namespace""#));

        let raw = "Thinking...</think>\n\n<｜DSML｜ calls>\n\
            <｜DSML｜ invoke name=\"mcp::search\">\n\
            <｜DSML｜ parameter name=\"query\" string=\"true\">main.cpp</｜DSML｜ parameter>\n\
            </｜DSML｜ invoke>\n\
            </｜DSML｜ calls><｜end▁of▁sentence｜>";
        let pm = parse_completion(raw, ThinkingMode::Thinking);
        assert!(pm.ok);
        assert_eq!(pm.tool_calls.len(), 1);
        assert_eq!(pm.tool_calls[0].ns, "mcp");
        assert_eq!(pm.tool_calls[0].name, "search");
        assert_eq!(pm.tool_calls[0].arguments, r#"{"query": "main.cpp"}"#);

        let asst = ChatMsg {
            role: Cow::Borrowed("assistant"),
            reasoning_content: Cow::Borrowed(&pm.reasoning_content),
            tool_calls: pm.tool_calls.clone(),
            ..Default::default()
        };
        let tool_res = ChatMsg::new("tool", "src/main.cpp");
        let prompt2 = encode_messages(&[sys, usr, asst, tool_res], &opts);
        assert!(prompt2.contains(r#"<｜DSML｜ invoke name="mcp::search">"#));
        assert!(prompt2.contains(r#"string="true">main.cpp</｜DSML｜ parameter>"#));
    }

    #[test]
    fn test_repair_zero_copy_and_embedded_dsml() {
        let clean = "reason</think>hello world";
        let rep = repair_bare_dsml(clean, ThinkingMode::Thinking);
        assert!(matches!(rep, Cow::Borrowed(_)));

        let literal_dsml = "<｜DSML｜ calls>\n<｜DSML｜ invoke name=\"inner\">\n<｜DSML｜ parameter name=\"x\" string=\"true\">hello world</｜DSML｜ parameter>\n</｜DSML｜ invoke>\n</｜DSML｜ calls>";
        let v41_embedded = format!(
            "Thinking of code...</think>\n\n<｜DSML｜ calls>\n\
             <｜DSML｜ invoke name=\"bash\">\n\
             <｜DSML｜ parameter name=\"command\" string=\"true\">cat <<'EOF'\n{literal_dsml}\nEOF\n</｜DSML｜ parameter>\n\
             </｜DSML｜ invoke>\n\
             </｜DSML｜ calls><｜end▁of▁sentence｜>"
        );
        let pm = parse_completion(&v41_embedded, ThinkingMode::Thinking);
        assert!(pm.ok);
        assert_eq!(pm.tool_calls.len(), 1);
        assert_eq!(pm.tool_calls[0].name, "bash");
        assert!(pm.tool_calls[0].arguments.contains("hello world"));
        assert!(pm.tool_calls[0].arguments.contains("inner"));

        // Reordered string="false" before name=
        let reordered = "ok</think>\n\n<｜DSML｜ calls>\n\
            <｜DSML｜ invoke name=\"lookup\">\n\
            <｜DSML｜ parameter string=\"false\" name=\"limit\">42</｜DSML｜ parameter>\n\
            </｜DSML｜ invoke>\n\
            </｜DSML｜ calls>";
        let pm_r = parse_completion(reordered, ThinkingMode::Thinking);
        assert!(pm_r.ok);
        assert_eq!(pm_r.tool_calls[0].arguments, r#"{"limit": 42}"#);
    }

    #[test]
    fn test_streaming_tool_block_scanner_and_parallel_encode() {
        let prefix = "<｜DSML｜ calls>\n<｜DSML｜ invoke name=\"bash\">\n\
            <｜DSML｜ parameter name=\"cmd\" string=\"true\">grep '</｜DSML｜ calls>' a.cpp</｜DSML｜ parameter>";
        let full = format!("{prefix}\n</｜DSML｜ invoke>\n</｜DSML｜ calls>");
        let with_ramble = format!("{full}\nsome trailing ramble");
        let mut st = ToolBlockScanState::default();
        for len in 1..full.len() {
            if with_ramble.is_char_boundary(len) {
                assert_eq!(tool_block_close_end(&with_ramble[..len], 0), None);
                assert_eq!(st.scan(&with_ramble[..len], 0), None);
            }
        }
        assert_eq!(tool_block_close_end(&full, 0), Some(full.len()));
        assert_eq!(st.scan(&full, 0), Some(full.len()));
        assert_eq!(tool_block_close_end(&with_ramble, 0), Some(full.len()));

        // Large multi-turn transcript exercising Rayon parallel per-message formatting.
        let mut msgs = Vec::with_capacity(40);
        msgs.push(ChatMsg::new("system", "Sys prompt."));
        for i in 0..18 {
            msgs.push(ChatMsg::new("user", format!("User question {i}")));
            msgs.push(ChatMsg {
                role: Cow::Borrowed("assistant"),
                reasoning_content: Cow::Owned(format!("Thought {i}")),
                content: Cow::Owned(format!("Answer {i}")),
                ..Default::default()
            });
        }
        msgs.push(ChatMsg::new("user", "Final question"));
        let opts = EncodeOpts::default();
        let big = encode_messages(&msgs, &opts);
        assert!(big.contains("<｜User｜>Final question<｜Assistant｜><think>"));
        assert!(big.contains("<｜Assistant｜></think>Answer 17"));

        let opts_keep = EncodeOpts {
            drop_thinking: false,
            ..Default::default()
        };
        let big_keep = encode_messages(&msgs, &opts_keep);
        assert!(big_keep.contains("<｜Assistant｜><think>Thought 17</think>Answer 17"));
    }

    #[test]
    fn test_quoted_think_end_inside_tool_parameter_preserved() {
        // Quoted </think> inside an active DSML parameter must not trigger Case 4 pruning, even if
        // followed by a quoted <｜DSML｜ calls> string inside the parameter body (lucebox #1020).
        let quoted_payload = "grep '</think>\n<｜DSML｜ calls>' src/main.rs";
        let raw = format!(
            "Reasoning carefully</think>\n\n<｜DSML｜ calls>\n\
             <｜DSML｜ invoke name=\"bash\">\n\
             <｜DSML｜ parameter name=\"command\" string=\"true\">{quoted_payload}</｜DSML｜ parameter>\n\
             </｜DSML｜ invoke>\n\
             </｜DSML｜ calls>"
        );
        let pm = parse_completion(&raw, ThinkingMode::Thinking);
        assert!(pm.ok, "err: {}", pm.error);
        assert_eq!(pm.reasoning_content, "Reasoning carefully");
        assert_eq!(pm.tool_calls.len(), 1);
        assert_eq!(pm.tool_calls[0].name, "bash");
        let expected = format!(r#"{{"command": {}}}"#, crate::json::json_quote(quoted_payload));
        assert_eq!(pm.tool_calls[0].arguments, expected);

        // Abandoned unclosed draft followed by a real </think>\n\n<｜DSML｜ calls> still recovers.
        let abandoned = "Draft reasoning</think>\n<｜DSML｜ calls>\n<｜DSML｜ invoke name=\"old\">\n\
            <｜DSML｜ parameter name=\"x\" string=\"true\">partial</｜DSML｜ parameter>\n\
            Actually wait</think>\n\n<｜DSML｜ calls>\n\
            <｜DSML｜ invoke name=\"real\">\n\
            <｜DSML｜ parameter name=\"x\" string=\"true\">final</｜DSML｜ parameter>\n\
            </｜DSML｜ invoke>\n</｜DSML｜ calls>";
        let pm_ab = parse_completion(abandoned, ThinkingMode::Thinking);
        assert!(pm_ab.ok, "abandoned err: {}", pm_ab.error);
        assert_eq!(pm_ab.tool_calls.len(), 1);
        assert_eq!(pm_ab.tool_calls[0].name, "real");
    }
}
