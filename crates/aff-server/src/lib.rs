//! Bounded-threadpool OpenAI-compatible HTTP/1.1 + SSE server.

pub mod http;
pub mod json;

pub use http::{
    dechunk_http_body, fd_alive, make_sse_keepalive_chunk, ChunkedDecoder, Delta, GenResult,
    GenerateFn, Server, ServerContext, ServerError,
};
pub use json::{
    json_escape, json_escape_bytes, json_escape_into, parse_completion_request, sanitize_utf8,
    utf8_safe_end, ChatMessage, CompletionRequest, ToolCallIO,
};

#[cfg(test)]
mod tests {
    use super::*;
    use aff_core::{set_cpu_isa_override, VramElasticDeviceStatus, VramElasticStatus};
    use std::io::{Read, Write};
    use std::net::TcpStream;
    use std::sync::atomic::{AtomicBool, Ordering};
    use std::sync::{Arc, Mutex};

    #[test]
    fn json_escape_utf8_and_dechunk_parity() {
        let clean = b"hello world 0123456789 abcdefghijklmnopqrstuvwxyz";
        set_cpu_isa_override(0);
        let ref_clean = json_escape_bytes(clean);
        let dirty = format!(
            "{}\"hello\"\n\\world\\{}",
            "x".repeat(40),
            "z".repeat(45)
        );
        let ref_dirty = json_escape(&dirty);
        for isa in 1..=4 {
            set_cpu_isa_override(isa);
            assert_eq!(json_escape_bytes(clean), ref_clean);
            assert_eq!(json_escape(&dirty), ref_dirty);
        }
        set_cpu_isa_override(-1);

        // Surrogate / invalid UTF-8 sanitization
        assert_eq!(sanitize_utf8(b"ab\xFFcd\xE0\x80ef"), "ab\u{FFFD}cd\u{FFFD}\u{FFFD}ef");
        assert_eq!(utf8_safe_end("a😀b".as_bytes(), 3), 1);

        // Chunked body with embedded \r\n0\r\n
        let payload = b"{\"messages\":[{\"role\":\"user\",\"content\":\"a\r\n0\r\nb\"}]}";
        let half = payload.len() / 2;
        let mut chunked = Vec::new();
        chunked.extend_from_slice(format!("{:x}\r\n", half).as_bytes());
        chunked.extend_from_slice(&payload[..half]);
        chunked.extend_from_slice(b"\r\n");
        chunked.extend_from_slice(format!("{:x}\r\n", payload.len() - half).as_bytes());
        chunked.extend_from_slice(&payload[half..]);
        chunked.extend_from_slice(b"\r\n0\r\n\r\n");
        assert_eq!(dechunk_http_body(&chunked).as_deref(), Some(&payload[..]));
    }

    #[test]
    fn parse_completion_edge_cases() {
        let big = "x".repeat(70000);
        let body = format!(
            "{{\"model\":\"m\",\"messages\":[{{\"role\":\"user\",\"content\":\"{big}\\n\\t\\r\\\"\\\\\\u0041\\uD83D\\uDE00\\a\"}}]}}"
        );
        let req = parse_completion_request(body.as_bytes(), true).unwrap();
        assert_eq!(req.messages.len(), 1);
        assert_eq!(
            req.messages[0].content,
            format!("{big}\n\t\r\"\\A😀a")
        );
    }

    #[test]
    fn server_http_sse_vram_fifo_roundtrip() {
        let mut srv = Server::new();
        srv.set_model_name("DeepSeek-V4.1-Flash");
        srv.set_slots(1);
        srv.set_max_workers(8);

        let busy_flag = Arc::new(AtomicBool::new(false));
        let busy_clone = busy_flag.clone();
        let elastic_state = Arc::new(Mutex::new((256i64, 4000u64)));
        let es_resize = elastic_state.clone();
        let es_status = elastic_state.clone();

        let ctx = ServerContext {
            resize_vram: Some(Arc::new(move |reserve_mib, device| {
                let mut st = es_resize.lock().unwrap();
                let cur_res = if reserve_mib < 0 { 256 } else { reserve_mib };
                let cur_slots = if reserve_mib < 0 {
                    4000
                } else if reserve_mib >= 4096 {
                    if device >= 0 { 3500 } else { 3000 }
                } else {
                    4000
                };
                *st = (cur_res, cur_slots);
                Ok(VramElasticStatus {
                    enabled: true,
                    reserve_mib: cur_res,
                    device,
                    expert_slots: cur_slots,
                    expert_slots_full: 4000,
                    expert_cache_mib: cur_slots * 8,
                    expert_cache_full_mib: 32000,
                    vram_free_mib: cur_res as u64,
                    vram_free_on_device_mib: if device >= 0 { cur_res as u64 } else { 0 },
                    per_device: vec![VramElasticDeviceStatus {
                        device: 0,
                        mapped_mib: cur_slots * 4,
                        full_mib: 16000,
                        free_mib: cur_res as u64,
                        slots: cur_slots,
                        slots_full: 4000,
                    }],
                    note: String::new(),
                })
            })),
            get_vram_elastic_status: Some(Arc::new(move || {
                let (cur_res, cur_slots) = *es_status.lock().unwrap();
                VramElasticStatus {
                    enabled: true,
                    reserve_mib: cur_res,
                    device: -1,
                    expert_slots: cur_slots,
                    expert_slots_full: 4000,
                    expert_cache_mib: cur_slots * 8,
                    expert_cache_full_mib: 32000,
                    vram_free_mib: cur_res as u64,
                    vram_free_on_device_mib: 0,
                    per_device: vec![],
                    note: String::new(),
                }
            })),
            ..ServerContext::default()
        };
        srv.set_context(ctx);

        let gen: GenerateFn = Arc::new(move |req, sink, _slot| {
            let mut r = GenResult::new();
            let txt = &req.messages.last().unwrap().content;
            if txt == "hold" {
                busy_clone.store(true, Ordering::Release);
                std::thread::sleep(std::time::Duration::from_millis(80));
                busy_clone.store(false, Ordering::Release);
            }
            if txt == "err" {
                r.error = "bad prompt".into();
                return r;
            }
            sink("ok", Delta::Content, false);
            r.content = format!("echo:{txt}");
            r.prompt_tokens = 10;
            r.completion_tokens = 25;
            r.cached_tokens = 4;
            r.reasoning_tokens = 18;
            r
        });
        srv.start("127.0.0.1", 0, gen).unwrap();
        let port = srv.port();

        let send_http = |raw: &str| -> String {
            let mut s = TcpStream::connect(("127.0.0.1", port)).unwrap();
            s.write_all(raw.as_bytes()).unwrap();
            let mut out = String::new();
            s.read_to_string(&mut out).unwrap();
            out
        };

        let models = send_http("GET /v1/models HTTP/1.1\r\nHost: localhost\r\n\r\n");
        assert!(models.starts_with("HTTP/1.1 200 OK"));
        assert!(models.contains("DeepSeek-V4.1-Flash"));

        let health = send_http("GET /health HTTP/1.1\r\nHost: localhost\r\n\r\n");
        assert!(health.contains("\"vram_elastic\":{\"enabled\":true"));

        let sse_body = "{\"stream\":true,\"stream_options\":{\"include_usage\":true},\"messages\":[{\"role\":\"user\",\"content\":\"hi\"}]}";
        let sse = send_http(&format!(
            "POST /v1/chat/completions HTTP/1.1\r\nHost: localhost\r\nContent-Length: {}\r\n\r\n{}",
            sse_body.len(),
            sse_body
        ));
        assert!(sse.contains("text/event-stream"));
        assert!(sse.contains("\"reasoning_tokens\":18"));
        assert!(sse.contains("data: [DONE]"));

        let err_body = "{\"stream\":true,\"messages\":[{\"role\":\"user\",\"content\":\"err\"}]}";
        let err_sse = send_http(&format!(
            "POST /v1/chat/completions HTTP/1.1\r\nHost: localhost\r\nContent-Length: {}\r\n\r\n{}",
            err_body.len(),
            err_body
        ));
        assert!(err_sse.contains("text/event-stream"));
        assert!(err_sse.contains("\"error\""));
        assert!(err_sse.contains("bad prompt"));
        assert!(!err_sse.contains("data: [DONE]"));

        // 409 model_busy while holding slot
        let jh = std::thread::spawn(move || {
            let b = "{\"messages\":[{\"role\":\"user\",\"content\":\"hold\"}]}";
            let mut s = TcpStream::connect(("127.0.0.1", port)).unwrap();
            s.write_all(
                format!(
                    "POST /v1/chat/completions HTTP/1.1\r\nHost: localhost\r\nContent-Length: {}\r\n\r\n{}",
                    b.len(),
                    b
                )
                .as_bytes(),
            )
            .unwrap();
            let mut out = String::new();
            s.read_to_string(&mut out).unwrap();
            out
        });
        while !busy_flag.load(Ordering::Acquire) {
            std::thread::sleep(std::time::Duration::from_millis(2));
        }
        let vb = "{\"reserve_mib\":4096}";
        let busy_resp = send_http(&format!(
            "POST /v1/vram HTTP/1.1\r\nHost: localhost\r\nContent-Type: application/json\r\nContent-Length: {}\r\n\r\n{}",
            vb.len(),
            vb
        ));
        assert!(busy_resp.contains("HTTP/1.1 409 Conflict"));
        assert!(busy_resp.contains("\"type\":\"model_busy\""));
        let _ = jh.join().unwrap();

        let ok_vram = send_http(&format!(
            "POST /v1/vram HTTP/1.1\r\nHost: localhost\r\nContent-Type: application/json\r\nContent-Length: {}\r\n\r\n{}",
            vb.len(),
            vb
        ));
        assert!(ok_vram.contains("HTTP/1.1 200 OK"));
        assert!(ok_vram.contains("\"expert_slots\":3000"));

        srv.stop();
    }

    #[test]
    fn parse_tool_images_and_repeat_penalty() {
        let body = r#"{
            "model": "DeepSeek-V4.1-Flash",
            "repeat_penalty": 1.0,
            "messages": [
                {"role": "user", "content": "check these screenshots"},
                {"role": "tool", "tool_call_id": "c1", "content": [
                    {"type": "text", "text": "first image"},
                    {"type": "image_url", "image_url": {"url": "data:image/png;base64,AAA"}},
                    {"type": "image_url", "image_url": {"url": "data:image/png;base64,BBB"}}
                ]},
                {"role": "tool", "tool_call_id": "c2", "content": [
                    {"type": "text", "text": "second tool"},
                    {"type": "image_url", "image_url": {"url": "data:image/png;base64,CCC"}}
                ]}
            ]
        }"#;
        let req = parse_completion_request(body.as_bytes(), true).unwrap();
        assert!(req.has_repeat_penalty);
        assert_eq!(req.repeat_penalty, 1.0);
        assert_eq!(req.messages.len(), 3);

        assert!(!req.messages[0].has_image);
        assert!(req.messages[0].images.is_empty());

        assert_eq!(req.messages[1].role, "tool");
        assert!(req.messages[1].has_image);
        assert_eq!(req.messages[1].content, "first image");
        assert_eq!(req.messages[1].image_data, "data:image/png;base64,AAA");
        assert_eq!(
            req.messages[1].images,
            vec!["data:image/png;base64,AAA", "data:image/png;base64,BBB"]
        );

        assert_eq!(req.messages[2].role, "tool");
        assert!(req.messages[2].has_image);
        assert_eq!(req.messages[2].images, vec!["data:image/png;base64,CCC"]);
    }
}
