//! HTTP/1.1 + SSE transport, chunked transfer decoder, socket liveness, and bounded worker pool.

use crate::json::{
    find_field, json_escape, json_escape_into, parse_completion_request, scan_top_level_object,
    CompletionRequest, JsonSpan, ToolCallIO,
};
use aff_core::{pin_thread_numa0, VramElasticDeviceStatus, VramElasticStatus};
use crossbeam_channel::bounded;
use parking_lot::{Condvar, Mutex};
use serde::Serialize;
use std::collections::VecDeque;
use std::fmt::Write as _;
use std::io::Read;
use std::net::{SocketAddr, TcpListener, TcpStream};
use std::os::fd::{AsRawFd, RawFd};
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::sync::Arc;
use std::thread::JoinHandle;
use std::time::{Duration, Instant, SystemTime, UNIX_EPOCH};
use thiserror::Error;

#[derive(Debug, Error)]
pub enum ServerError {
    #[error("{0}")]
    Msg(String),
}

#[repr(u8)]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Delta {
    Content = 0,
    Reasoning = 1,
}

#[derive(Default)]
pub struct GenResult {
    pub content: String,
    pub reasoning_content: String,
    pub tool_calls: Vec<ToolCallIO>,
    pub finish_reason: String,
    pub prompt_tokens: u32,
    pub completion_tokens: u32,
    pub cached_tokens: u32,
    pub reasoning_tokens: u32,
    pub post_send: Option<Box<dyn FnOnce() + Send>>,
    pub error: String,
}

impl GenResult {
    pub fn new() -> Self {
        Self {
            finish_reason: "stop".into(),
            ..Self::default()
        }
    }
}

pub type GenerateFn = Arc<
    dyn Fn(&CompletionRequest, &mut dyn FnMut(&str, Delta, bool) -> bool, u32) -> GenResult
        + Send
        + Sync,
>;

#[derive(Clone)]
pub struct ServerContext {
    pub status: String,
    pub version: String,
    pub git_sha: String,
    pub build_stamp: String,
    pub get_resident_experts: Option<Arc<dyn Fn() -> i64 + Send + Sync>>,
    pub get_free_vram_mib: Option<Arc<dyn Fn() -> Vec<u64> + Send + Sync>>,
    pub preflight_check: Option<Arc<dyn Fn(&mut CompletionRequest) -> String + Send + Sync>>,
    pub resize_vram:
        Option<Arc<dyn Fn(i64, i32) -> Result<VramElasticStatus, String> + Send + Sync>>,
    pub get_vram_elastic_status: Option<Arc<dyn Fn() -> VramElasticStatus + Send + Sync>>,
    pub vram_wait_ms: u32,
}

impl Default for ServerContext {
    fn default() -> Self {
        Self {
            status: "ok".into(),
            version: "v6.0.0".into(),
            git_sha: "unknown".into(),
            build_stamp: String::new(),
            get_resident_experts: None,
            get_free_vram_mib: None,
            preflight_check: None,
            resize_vram: None,
            get_vram_elastic_status: None,
            vram_wait_ms: 0,
        }
    }
}

#[derive(Default)]
pub struct ChunkedDecoder {
    pos: usize,
    done: bool,
    error: bool,
    out: Vec<u8>,
}

impl ChunkedDecoder {
    pub fn feed(&mut self, buf: &[u8]) -> bool {
        while !self.done && self.pos < buf.len() {
            let Some(rel_eol) = buf[self.pos..].windows(2).position(|w| w == b"\r\n") else {
                break;
            };
            let eol = self.pos + rel_eol;
            let header = &buf[self.pos..eol];
            let hex_len = header
                .iter()
                .take_while(|b| b.is_ascii_hexdigit())
                .count();
            if hex_len == 0 {
                self.error = true;
                return false;
            }
            let Ok(hex_str) = std::str::from_utf8(&header[..hex_len]) else {
                self.error = true;
                return false;
            };
            let Ok(len) = usize::from_str_radix(hex_str, 16) else {
                self.error = true;
                return false;
            };
            for &b in &header[hex_len..] {
                if b == b';' {
                    break;
                }
                if b != b' ' && b != b'\t' {
                    self.error = true;
                    return false;
                }
            }
            if len == 0 {
                if buf.len() >= eol + 4 && &buf[eol + 2..eol + 4] == b"\r\n" {
                    self.pos = eol + 4;
                    self.done = true;
                    return true;
                }
                if let Some(tr_rel) = buf[eol..].windows(4).position(|w| w == b"\r\n\r\n") {
                    self.pos = eol + tr_rel + 4;
                    self.done = true;
                    return true;
                }
                break;
            }
            if buf.len() < eol + 2 + len + 2 {
                break;
            }
            if buf[eol + 2 + len] != b'\r' || buf[eol + 2 + len + 1] != b'\n' {
                self.error = true;
                return false;
            }
            self.out.extend_from_slice(&buf[eol + 2..eol + 2 + len]);
            self.pos = eol + 2 + len + 2;
        }
        self.done
    }
}

pub fn dechunk_http_body(input: &[u8]) -> Option<Vec<u8>> {
    let mut dec = ChunkedDecoder::default();
    let complete = dec.feed(input);
    if dec.error || !complete {
        return None;
    }
    Some(dec.out)
}

pub fn fd_alive(fd: RawFd) -> bool {
    if fd < 0 {
        return false;
    }
    let mut pfd = libc::pollfd {
        fd,
        events: libc::POLLRDHUP,
        revents: 0,
    };
    let mut pr: libc::c_int;
    loop {
        pr = unsafe { libc::poll(&mut pfd as *mut libc::pollfd, 1, 0) };
        if pr < 0 && std::io::Error::last_os_error().raw_os_error() == Some(libc::EINTR) {
            continue;
        }
        break;
    }
    if pr < 0 {
        return false;
    }
    if (pfd.revents & (libc::POLLERR | libc::POLLHUP | libc::POLLRDHUP)) != 0 {
        return false;
    }
    let mut b: u8 = 0;
    let mut n: libc::ssize_t;
    loop {
        n = unsafe {
            libc::recv(
                fd,
                &mut b as *mut u8 as *mut libc::c_void,
                1,
                libc::MSG_PEEK | libc::MSG_DONTWAIT,
            )
        };
        if n < 0 && std::io::Error::last_os_error().raw_os_error() == Some(libc::EINTR) {
            continue;
        }
        break;
    }
    if n == 0 {
        return false;
    }
    if n < 0 {
        let err = std::io::Error::last_os_error().raw_os_error().unwrap_or(0);
        if err != libc::EAGAIN && err != libc::EWOULDBLOCK {
            return false;
        }
    }
    true
}

fn send_all(fd: RawFd, mut data: &[u8]) -> bool {
    while !data.is_empty() {
        let w = unsafe {
            libc::send(
                fd,
                data.as_ptr() as *const libc::c_void,
                data.len(),
                libc::MSG_NOSIGNAL,
            )
        };
        if w < 0 {
            if std::io::Error::last_os_error().raw_os_error() == Some(libc::EINTR) {
                continue;
            }
            return false;
        }
        if w == 0 {
            return false;
        }
        data = &data[w as usize..];
    }
    true
}

pub fn make_sse_keepalive_chunk(
    envelope: &str,
    obj: &str,
    model_name: &str,
    is_chat: bool,
) -> String {
    let mut out = String::with_capacity(256);
    out.push_str("data: {");
    out.push_str(envelope);
    out.push_str(obj);
    out.push_str("\",\"model\":\"");
    json_escape_into(model_name.as_bytes(), &mut out);
    out.push_str("\",\"choices\":[{\"index\":0,");
    out.push_str(if is_chat {
        "\"delta\":{}"
    } else {
        "\"text\":\"\""
    });
    out.push_str("}]}\n\n");
    out
}

fn append_usage_json(out: &mut String, g: &GenResult) {
    let total = (g.prompt_tokens as u64) + (g.completion_tokens as u64);
    let _ = write!(
        out,
        "\"usage\":{{\"prompt_tokens\":{},\"completion_tokens\":{},\"total_tokens\":{},\"prompt_tokens_details\":{{\"cached_tokens\":{}}},\"completion_tokens_details\":{{\"reasoning_tokens\":{}}}}}",
        g.prompt_tokens, g.completion_tokens, total, g.cached_tokens, g.reasoning_tokens
    );
}

#[derive(Serialize)]
struct HealthElastic<'a> {
    enabled: bool,
    reserve_mib: i64,
    expert_slots: u64,
    expert_slots_full: u64,
    expert_cache_mib: u64,
    expert_cache_full_mib: u64,
    vram_free_mib: u64,
    per_device: &'a [VramElasticDeviceStatus],
}

#[derive(Serialize)]
struct HealthBody<'a> {
    status: &'a str,
    version: &'a str,
    git_sha: &'a str,
    build_stamp: &'a str,
    resident_experts: i64,
    free_vram_mib: Vec<u64>,
    #[serde(skip_serializing_if = "Option::is_none")]
    vram_elastic: Option<HealthElastic<'a>>,
}

#[derive(Serialize)]
struct VramResizeBody<'a> {
    status: &'a str,
    reserve_mib: i64,
    expert_slots: u64,
    expert_slots_full: u64,
    expert_cache_mib: u64,
    expert_cache_full_mib: u64,
    vram_free_mib: u64,
    per_device: &'a [VramElasticDeviceStatus],
    #[serde(skip_serializing_if = "Option::is_none")]
    device: Option<i32>,
    #[serde(skip_serializing_if = "Option::is_none")]
    vram_free_on_device_mib: Option<u64>,
    #[serde(skip_serializing_if = "Option::is_none")]
    note: Option<&'a str>,
}

struct SlotState {
    slot_busy: u64,
    vram_busy: bool,
    wait_queue: VecDeque<u64>,
    next_ticket: u64,
}

struct SharedState {
    running: AtomicBool,
    n_slots: u32,
    model_name: String,
    ctx: ServerContext,
    gen: GenerateFn,
    slot_mu: Mutex<SlotState>,
    slot_cv: Condvar,
    seq: AtomicU64,
}

impl SharedState {
    fn acquire_slot(
        &self,
        fd: RawFd,
        stream: bool,
        envelope: &str,
        obj: &str,
        is_chat: bool,
        mut last_send: Option<&mut Instant>,
    ) -> Option<u32> {
        let all_busy = if self.n_slots >= 64 {
            u64::MAX
        } else {
            (1u64 << self.n_slots) - 1
        };
        const WAKE_INTERVAL: Duration = Duration::from_secs(1);
        const KEEP_ALIVE: Duration = Duration::from_secs(15);

        let mut lk = self.slot_mu.lock();
        let ticket = lk.next_ticket;
        lk.next_ticket += 1;
        lk.wait_queue.push_back(ticket);

        let remove_ticket = |st: &mut SlotState, cv: &Condvar| {
            if let Some(pos) = st.wait_queue.iter().position(|&t| t == ticket) {
                st.wait_queue.remove(pos);
            }
            cv.notify_all();
        };

        loop {
            if !self.running.load(Ordering::Acquire) {
                remove_ticket(&mut lk, &self.slot_cv);
                return None;
            }
            if fd >= 0 && !fd_alive(fd) {
                remove_ticket(&mut lk, &self.slot_cv);
                return None;
            }
            if lk.wait_queue.front() == Some(&ticket) && lk.slot_busy != all_busy && !lk.vram_busy
            {
                for i in 0..self.n_slots {
                    if (lk.slot_busy & (1u64 << i)) == 0 {
                        lk.slot_busy |= 1u64 << i;
                        lk.wait_queue.pop_front();
                        self.slot_cv.notify_all();
                        return Some(i);
                    }
                }
            }
            if stream && fd >= 0 {
                if let Some(ref mut ls) = last_send {
                    let now = Instant::now();
                    if now.duration_since(**ls) >= KEEP_ALIVE {
                        let ka = make_sse_keepalive_chunk(envelope, obj, &self.model_name, is_chat);
                        let ok = parking_lot::MutexGuard::unlocked(&mut lk, || {
                            send_all(fd, ka.as_bytes())
                        });
                        if !ok {
                            remove_ticket(&mut lk, &self.slot_cv);
                            return None;
                        }
                        **ls = now;
                        continue;
                    }
                }
            }
            let _ = self.slot_cv.wait_for(&mut lk, WAKE_INTERVAL);
        }
    }

    fn release_slot(&self, s: u32) {
        {
            let mut lk = self.slot_mu.lock();
            lk.slot_busy &= !(1u64 << s);
        }
        self.slot_cv.notify_all();
    }
}

struct SlotGuard<'a> {
    shared: &'a SharedState,
    slot: u32,
}

impl Drop for SlotGuard<'_> {
    fn drop(&mut self) {
        self.shared.release_slot(self.slot);
    }
}

struct VramBusyGuard<'a> {
    shared: &'a SharedState,
}

impl Drop for VramBusyGuard<'_> {
    fn drop(&mut self) {
        {
            let mut lk = self.shared.slot_mu.lock();
            lk.vram_busy = false;
        }
        self.shared.slot_cv.notify_all();
    }
}

pub struct Server {
    port: u16,
    model_name: String,
    n_slots: u32,
    ctx: ServerContext,
    max_workers: Option<usize>,
    shared: Option<Arc<SharedState>>,
    wake_tx: Option<RawFd>,
    accept_thread: Option<JoinHandle<()>>,
    workers: Vec<JoinHandle<()>>,
}

impl Default for Server {
    fn default() -> Self {
        Self::new()
    }
}

impl Drop for Server {
    fn drop(&mut self) {
        self.stop();
    }
}

impl Server {
    pub fn new() -> Self {
        Self {
            port: 0,
            model_name: "DeepSeek-V4-Flash".into(),
            n_slots: 1,
            ctx: ServerContext::default(),
            max_workers: None,
            shared: None,
            wake_tx: None,
            accept_thread: None,
            workers: Vec::new(),
        }
    }

    pub fn set_model_name(&mut self, name: impl Into<String>) {
        self.model_name = name.into();
    }

    pub fn set_slots(&mut self, n: u32) {
        self.n_slots = n.max(1);
    }

    pub fn set_context(&mut self, ctx: ServerContext) {
        self.ctx = ctx;
    }

    pub fn context(&self) -> &ServerContext {
        &self.ctx
    }

    pub fn set_max_workers(&mut self, n: usize) {
        self.max_workers = Some(n.max(1));
    }

    pub fn port(&self) -> u16 {
        self.port
    }

    pub fn start(&mut self, host: &str, port: u16, gen: GenerateFn) -> Result<(), ServerError> {
        self.stop();
        let addr_str = format!("{host}:{port}");
        let addr: SocketAddr = addr_str
            .parse()
            .map_err(|e| ServerError::Msg(format!("invalid bind address {addr_str}: {e}")))?;
        let listener =
            TcpListener::bind(addr).map_err(|e| ServerError::Msg(format!("bind failed: {e}")))?;
        let local_port = listener
            .local_addr()
            .map_err(|e| ServerError::Msg(format!("getsockname failed: {e}")))?
            .port();
        listener
            .set_nonblocking(true)
            .map_err(|e| ServerError::Msg(format!("set_nonblocking failed: {e}")))?;

        let mut pipe_fds = [-1 as libc::c_int; 2];
        if unsafe { libc::pipe(pipe_fds.as_mut_ptr()) } != 0 {
            return Err(ServerError::Msg("pipe failed".into()));
        }
        let wake_rx = pipe_fds[0];
        let wake_tx = pipe_fds[1];

        let shared = Arc::new(SharedState {
            running: AtomicBool::new(true),
            n_slots: self.n_slots.max(1),
            model_name: self.model_name.clone(),
            ctx: self.ctx.clone(),
            gen,
            slot_mu: Mutex::new(SlotState {
                slot_busy: 0,
                vram_busy: false,
                wait_queue: VecDeque::new(),
                next_ticket: 0,
            }),
            slot_cv: Condvar::new(),
            seq: AtomicU64::new(0),
        });

        let n_workers = self
            .max_workers
            .unwrap_or_else(|| (self.n_slots.max(1) as usize * 16).clamp(32, 128));
        let (conn_tx, conn_rx) = bounded::<TcpStream>(256);

        let mut workers = Vec::with_capacity(n_workers);
        for wi in 0..n_workers {
            let rx = conn_rx.clone();
            let sh = shared.clone();
            let jh = std::thread::Builder::new()
                .name(format!("aff-http-{wi}"))
                .spawn(move || {
                    let _ = pin_thread_numa0();
                    while let Ok(stream) = rx.recv() {
                        serve_one(&sh, stream);
                    }
                })
                .map_err(|e| ServerError::Msg(format!("spawn worker failed: {e}")))?;
            workers.push(jh);
        }

        let sh_acc = shared.clone();
        let accept_thread = std::thread::Builder::new()
            .name("aff-accept".into())
            .spawn(move || {
                let _ = pin_thread_numa0();
                let lfd = listener.as_raw_fd();
                while sh_acc.running.load(Ordering::Acquire) {
                    let mut pfds = [
                        libc::pollfd {
                            fd: lfd,
                            events: libc::POLLIN,
                            revents: 0,
                        },
                        libc::pollfd {
                            fd: wake_rx,
                            events: libc::POLLIN,
                            revents: 0,
                        },
                    ];
                    let pr = unsafe { libc::poll(pfds.as_mut_ptr(), 2, -1) };
                    if pr < 0 {
                        if std::io::Error::last_os_error().raw_os_error() == Some(libc::EINTR) {
                            continue;
                        }
                        break;
                    }
                    if !sh_acc.running.load(Ordering::Acquire)
                        || (pfds[1].revents & libc::POLLIN) != 0
                    {
                        break;
                    }
                    if (pfds[0].revents & libc::POLLIN) != 0 {
                        loop {
                            match listener.accept() {
                                Ok((stream, _)) => {
                                    let _ = stream.set_nonblocking(false);
                                    if conn_tx.send(stream).is_err() {
                                        return;
                                    }
                                }
                                Err(ref e) if e.kind() == std::io::ErrorKind::WouldBlock => break,
                                Err(ref e) if e.kind() == std::io::ErrorKind::Interrupted => {
                                    continue
                                }
                                Err(_) => return,
                            }
                        }
                    }
                }
                unsafe { libc::close(wake_rx) };
            })
            .map_err(|e| ServerError::Msg(format!("spawn accept failed: {e}")))?;

        self.port = local_port;
        self.shared = Some(shared);
        self.wake_tx = Some(wake_tx);
        self.accept_thread = Some(accept_thread);
        self.workers = workers;
        Ok(())
    }

    pub fn stop(&mut self) {
        if let Some(ref shared) = self.shared {
            shared.running.store(false, Ordering::Release);
            shared.slot_cv.notify_all();
        }
        if let Some(wfd) = self.wake_tx.take() {
            let b = [1u8; 1];
            unsafe {
                let _ = libc::write(wfd, b.as_ptr() as *const libc::c_void, 1);
                libc::close(wfd);
            }
        }
        if let Some(jh) = self.accept_thread.take() {
            let _ = jh.join();
        }
        for jh in self.workers.drain(..) {
            let _ = jh.join();
        }
        self.shared = None;
    }
}

fn unix_timestamp_secs() -> i64 {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|d| d.as_secs() as i64)
        .unwrap_or(0)
}

fn parse_nonneg_int(tok: &[u8]) -> Option<i64> {
    if tok.is_empty() || (tok.len() > 1 && tok[0] == b'0') {
        return None;
    }
    let mut val = 0i64;
    for &c in tok {
        if !c.is_ascii_digit() {
            return None;
        }
        let d = (c - b'0') as i64;
        if val > (i64::MAX - d) / 10 {
            return None;
        }
        val = val * 10 + d;
    }
    Some(val)
}

fn find_header_end(buf: &[u8]) -> Option<usize> {
    buf.windows(4).position(|w| w == b"\r\n\r\n")
}

fn parse_http_headers(head: &[u8]) -> (usize, bool) {
    let lower: Vec<u8> = head.iter().map(|b| b.to_ascii_lowercase()).collect();
    let mut content_len = 0usize;
    let mut chunked = false;
    if let Some(cl) = lower.windows(17).position(|w| w == b"\r\ncontent-length:") {
        let mut p = cl + 17;
        while p < head.len() && (head[p] == b' ' || head[p] == b'\t') {
            p += 1;
        }
        let start = p;
        while p < head.len() && head[p].is_ascii_digit() {
            p += 1;
        }
        if p > start {
            content_len = std::str::from_utf8(&head[start..p])
                .ok()
                .and_then(|s| s.parse::<usize>().ok())
                .unwrap_or(0);
        }
    }
    if let Some(te) = lower
        .windows(20)
        .position(|w| w == b"\r\ntransfer-encoding:")
    {
        let te_start = te + 20;
        let te_end = lower[te_start..]
            .windows(2)
            .position(|w| w == b"\r\n")
            .map(|r| te_start + r)
            .unwrap_or(lower.len());
        chunked = lower[te_start..te_end]
            .windows(7)
            .any(|w| w == b"chunked");
    }
    (content_len, chunked)
}

fn extract_content_type_media(head: &[u8]) -> String {
    let lower: Vec<u8> = head.iter().map(|b| b.to_ascii_lowercase()).collect();
    let Some(ct_pos) = lower.windows(15).position(|w| w == b"\r\ncontent-type:") else {
        return String::new();
    };
    let v0 = ct_pos + 15;
    let v1 = lower[v0..]
        .windows(2)
        .position(|w| w == b"\r\n")
        .map(|r| v0 + r)
        .unwrap_or(lower.len());
    let mut raw = &lower[v0..v1];
    if let Some(semi) = raw.iter().position(|&b| b == b';') {
        raw = &raw[..semi];
    }
    let trimmed = String::from_utf8_lossy(raw).trim().to_string();
    trimmed
}

fn send_reply(fd: RawFd, ctype: &str, payload: &[u8]) {
    let hdr = format!(
        "HTTP/1.1 200 OK\r\nContent-Type: {ctype}\r\nContent-Length: {}\r\nAccess-Control-Allow-Origin: *\r\nConnection: close\r\n\r\n",
        payload.len()
    );
    send_all(fd, hdr.as_bytes());
    send_all(fd, payload);
}

fn send_error_json(fd: RawFd, code: i32, reason: &str, err_type: &str, msg: &str, extra_hdr: &str) {
    let body = format!(
        "{{\"error\":{{\"message\":\"{}\",\"type\":\"{}\"}}}}",
        json_escape(msg),
        json_escape(err_type)
    );
    let hdr = format!(
        "HTTP/1.1 {code} {reason}\r\nContent-Type: application/json\r\nContent-Length: {}\r\nAccess-Control-Allow-Origin: *\r\n{extra_hdr}Connection: close\r\n\r\n",
        body.len()
    );
    send_all(fd, hdr.as_bytes());
    send_all(fd, body.as_bytes());
}

fn serve_one(shared: &SharedState, mut stream: TcpStream) {
    let _ = stream.set_nodelay(true);
    let fd = stream.as_raw_fd();

    let mut req = Vec::with_capacity(4096);
    let mut buf = [0u8; 8192];
    let mut header_end: Option<usize> = None;
    let mut content_len = 0usize;
    let mut chunked = false;
    let mut chunk_dec = ChunkedDecoder::default();

    loop {
        let n = match stream.read(&mut buf) {
            Ok(0) => return,
            Ok(n) => n,
            Err(ref e) if e.kind() == std::io::ErrorKind::Interrupted => continue,
            Err(_) => return,
        };
        req.extend_from_slice(&buf[..n]);
        if header_end.is_none() {
            if let Some(hend) = find_header_end(&req) {
                header_end = Some(hend);
                let (cl, ch) = parse_http_headers(&req[..hend]);
                content_len = cl;
                chunked = ch;
                if chunked {
                    chunk_dec.pos = hend + 4;
                }
            }
        }
        let Some(hend) = header_end else {
            continue;
        };
        if chunked {
            if chunk_dec.feed(&req) {
                break;
            }
            if chunk_dec.error {
                return;
            }
            continue;
        }
        if req.len() >= hend + 4 + content_len {
            break;
        }
    }

    let hend = header_end.unwrap();
    let head = &req[..hend];
    let body: &[u8] = if chunked {
        &chunk_dec.out
    } else {
        &req[hend + 4..]
    };

    let head_str = String::from_utf8_lossy(head);
    let line = head_str.split("\r\n").next().unwrap_or("");
    let mut method = "";
    let mut path = "";
    if let Some(sp1) = line.find(' ') {
        method = &line[..sp1];
        let rest = &line[sp1 + 1..];
        let target = match rest.find(' ') {
            Some(sp2) => &rest[..sp2],
            None => rest,
        };
        path = match target.find('?') {
            Some(qm) => &target[..qm],
            None => target,
        };
    }

    if head.starts_with(b"OPTIONS ") {
        let h = b"HTTP/1.1 204 No Content\r\nAccess-Control-Allow-Origin: *\r\nAccess-Control-Allow-Methods: GET, POST, OPTIONS\r\nAccess-Control-Allow-Headers: *\r\nAccess-Control-Max-Age: 86400\r\nContent-Length: 0\r\nConnection: close\r\n\r\n";
        send_all(fd, h);
        return;
    }

    let is_vram = path == "/v1/vram";
    let is_chat =
        !is_vram && (path == "/v1/chat/completions" || head_str.contains("/v1/chat/completions"));
    let is_comp = !is_vram
        && !is_chat
        && (path == "/v1/completions" || head_str.contains("/v1/completions"));
    let is_models = !is_vram && (path == "/v1/models" || head_str.contains("/v1/models"));
    let is_health = !is_vram && (path == "/health" || head_str.contains("/health"));

    if is_vram {
        handle_vram(shared, fd, method, head, body);
        return;
    }

    if is_health {
        let vram_vec = shared
            .ctx
            .get_free_vram_mib
            .as_ref()
            .map(|f| f())
            .unwrap_or_default();
        let elastic_opt = shared
            .ctx
            .get_vram_elastic_status
            .as_ref()
            .map(|f| f())
            .filter(|v| v.enabled);
        let resident = shared
            .ctx
            .get_resident_experts
            .as_ref()
            .map(|f| f())
            .unwrap_or(0);
        let status = if shared.ctx.status.is_empty() {
            "ok"
        } else {
            &shared.ctx.status
        };
        let ver = if shared.ctx.version.is_empty() {
            "v6.0.0"
        } else {
            &shared.ctx.version
        };
        let sha = if shared.ctx.git_sha.is_empty() {
            "unknown"
        } else {
            &shared.ctx.git_sha
        };
        let body_struct = HealthBody {
            status,
            version: ver,
            git_sha: sha,
            build_stamp: &shared.ctx.build_stamp,
            resident_experts: resident,
            free_vram_mib: vram_vec,
            vram_elastic: elastic_opt.as_ref().map(|vst| HealthElastic {
                enabled: true,
                reserve_mib: vst.reserve_mib,
                expert_slots: vst.expert_slots,
                expert_slots_full: vst.expert_slots_full,
                expert_cache_mib: vst.expert_cache_mib,
                expert_cache_full_mib: vst.expert_cache_full_mib,
                vram_free_mib: vst.vram_free_mib,
                per_device: &vst.per_device,
            }),
        };
        let payload = serde_json::to_vec(&body_struct).unwrap_or_default();
        send_reply(fd, "application/json", &payload);
        return;
    }

    if is_models {
        let payload = serde_json::json!({
            "object": "list",
            "data": [{
                "id": shared.model_name,
                "object": "model",
                "created": unix_timestamp_secs(),
                "owned_by": "affinity"
            }]
        });
        let bytes = serde_json::to_vec(&payload).unwrap_or_default();
        send_reply(fd, "application/json", &bytes);
        return;
    }

    if !is_chat && !is_comp {
        let j = b"{\"error\":{\"message\":\"not found\",\"type\":\"invalid_request_error\"}}";
        let h = format!(
            "HTTP/1.1 404 Not Found\r\nContent-Type: application/json\r\nContent-Length: {}\r\n\r\n",
            j.len()
        );
        send_all(fd, h.as_bytes());
        send_all(fd, j);
        return;
    }

    let Some(mut r) = parse_completion_request(body, is_chat) else {
        send_error_json(fd, 400, "Bad Request", "invalid_request_error", "bad request", "");
        return;
    };
    if let Some(ref preflight) = shared.ctx.preflight_check {
        let err_msg = preflight(&mut r);
        if !err_msg.is_empty() {
            send_error_json(fd, 400, "Bad Request", "invalid_request_error", &err_msg, "");
            return;
        }
    }

    let seq_id = shared.seq.fetch_add(1, Ordering::Relaxed);
    let now_ts = unix_timestamp_secs();
    let cmpl_id = format!("chatcmpl-{seq_id}-{now_ts}");
    let envelope = format!("\"id\":\"{cmpl_id}\",\"created\":{now_ts},\"object\":\"");

    if r.stream {
        let obj = if is_chat {
            "chat.completion.chunk"
        } else {
            "text_completion"
        };
        let hdr = b"HTTP/1.1 200 OK\r\nContent-Type: text/event-stream\r\nCache-Control: no-cache\r\nAccess-Control-Allow-Origin: *\r\nConnection: close\r\n\r\n";
        if !send_all(fd, hdr) {
            return;
        }
        let mut alive = true;
        let mut last_send = Instant::now();
        let Some(slot) = shared.acquire_slot(
            fd,
            true,
            &envelope,
            obj,
            is_chat,
            Some(&mut last_send),
        ) else {
            return;
        };
        let _slot_guard = SlotGuard { shared, slot };
        let mut opened = false;
        let mut chunk_buf = String::with_capacity(512);
        let mut model_escaped = String::with_capacity(shared.model_name.len() + 8);
        json_escape_into(shared.model_name.as_bytes(), &mut model_escaped);

        let mut sink = |piece: &str, chan: Delta, done: bool| -> bool {
            if !alive || done {
                return alive;
            }
            if piece.is_empty() {
                if !fd_alive(fd) {
                    alive = false;
                    return false;
                }
                let now = Instant::now();
                if now.duration_since(last_send) >= Duration::from_secs(15) {
                    let ka =
                        make_sse_keepalive_chunk(&envelope, obj, &shared.model_name, is_chat);
                    alive = send_all(fd, ka.as_bytes());
                    last_send = now;
                }
                return alive;
            }
            last_send = Instant::now();
            chunk_buf.clear();
            chunk_buf.push_str("data: {");
            chunk_buf.push_str(&envelope);
            chunk_buf.push_str(obj);
            chunk_buf.push_str("\",\"model\":\"");
            chunk_buf.push_str(&model_escaped);
            chunk_buf.push_str("\",\"choices\":[{\"index\":0,");
            if is_chat {
                let role = if opened { "" } else { "\"role\":\"assistant\"," };
                opened = true;
                match chan {
                    Delta::Reasoning => {
                        chunk_buf.push_str("\"delta\":{");
                        chunk_buf.push_str(role);
                        chunk_buf.push_str("\"reasoning_content\":\"");
                        json_escape_into(piece.as_bytes(), &mut chunk_buf);
                        chunk_buf.push_str("\"}");
                    }
                    Delta::Content => {
                        chunk_buf.push_str("\"delta\":{");
                        chunk_buf.push_str(role);
                        chunk_buf.push_str("\"content\":\"");
                        json_escape_into(piece.as_bytes(), &mut chunk_buf);
                        chunk_buf.push_str("\"}");
                    }
                }
                chunk_buf.push_str(",\"finish_reason\":null");
            } else {
                if chan == Delta::Reasoning {
                    return alive;
                }
                chunk_buf.push_str("\"text\":\"");
                json_escape_into(piece.as_bytes(), &mut chunk_buf);
                chunk_buf.push_str("\",\"finish_reason\":null");
            }
            chunk_buf.push_str("}]}\n\n");
            alive = send_all(fd, chunk_buf.as_bytes());
            alive
        };

        let mut res = (shared.gen)(&r, &mut sink, slot);

        if alive && !res.error.is_empty() {
            chunk_buf.clear();
            chunk_buf.push_str("data: {\"error\":{\"message\":\"");
            json_escape_into(res.error.as_bytes(), &mut chunk_buf);
            chunk_buf.push_str("\",\"type\":\"invalid_request_error\"}}\n\n");
            send_all(fd, chunk_buf.as_bytes());
            send_all(fd, b"data: [DONE]\n\n");
            drop(stream);
            return;
        }

        if alive && is_chat && !res.tool_calls.is_empty() {
            chunk_buf.clear();
            chunk_buf.push_str("data: {");
            chunk_buf.push_str(&envelope);
            chunk_buf.push_str(obj);
            chunk_buf.push_str("\",\"model\":\"");
            chunk_buf.push_str(&model_escaped);
            chunk_buf.push_str("\",\"choices\":[{\"index\":0,\"delta\":{\"tool_calls\":[");
            for (i, tc) in res.tool_calls.iter().enumerate() {
                if i > 0 {
                    chunk_buf.push(',');
                }
                let _ = write!(chunk_buf, "{{\"index\":{i},\"id\":\"");
                json_escape_into(tc.id.as_bytes(), &mut chunk_buf);
                chunk_buf.push_str("\",\"type\":\"function\"");
                if !tc.ns.is_empty() {
                    chunk_buf.push_str(",\"namespace\":\"");
                    json_escape_into(tc.ns.as_bytes(), &mut chunk_buf);
                    chunk_buf.push('"');
                }
                chunk_buf.push_str(",\"function\":{\"name\":\"");
                json_escape_into(tc.name.as_bytes(), &mut chunk_buf);
                chunk_buf.push_str("\",\"arguments\":\"");
                json_escape_into(tc.arguments.as_bytes(), &mut chunk_buf);
                chunk_buf.push_str("\"}}");
            }
            chunk_buf.push_str("]},\"finish_reason\":null}]}\n\n");
            alive = send_all(fd, chunk_buf.as_bytes());
        }

        if alive {
            chunk_buf.clear();
            chunk_buf.push_str("data: {");
            chunk_buf.push_str(&envelope);
            chunk_buf.push_str(obj);
            chunk_buf.push_str("\",\"model\":\"");
            chunk_buf.push_str(&model_escaped);
            chunk_buf.push_str("\",\"choices\":[{\"index\":0,");
            chunk_buf.push_str(if is_chat {
                "\"delta\":{}"
            } else {
                "\"text\":\"\""
            });
            let fr = if res.finish_reason.is_empty() {
                "stop"
            } else {
                &res.finish_reason
            };
            chunk_buf.push_str(",\"finish_reason\":\"");
            chunk_buf.push_str(fr);
            chunk_buf.push_str("\"}]}\n\n");
            alive = send_all(fd, chunk_buf.as_bytes());
        }

        if alive && r.include_usage {
            chunk_buf.clear();
            chunk_buf.push_str("data: {");
            chunk_buf.push_str(&envelope);
            chunk_buf.push_str(obj);
            chunk_buf.push_str("\",\"model\":\"");
            chunk_buf.push_str(&model_escaped);
            chunk_buf.push_str("\",\"choices\":[],");
            append_usage_json(&mut chunk_buf, &res);
            chunk_buf.push_str("}\n\n");
            alive = send_all(fd, chunk_buf.as_bytes());
        }
        if alive {
            send_all(fd, b"data: [DONE]\n\n");
        }
        // Close client socket BEFORE running post_send while slot lock is still held.
        drop(stream);
        if res.error.is_empty() {
            if let Some(post) = res.post_send.take() {
                post();
            }
        }
        return;
    }

    let Some(slot) = shared.acquire_slot(fd, false, &envelope, "", is_chat, None) else {
        return;
    };
    let _slot_guard = SlotGuard { shared, slot };
    let mut sink = |_: &str, _: Delta, _: bool| -> bool { fd_alive(fd) };
    let mut res = (shared.gen)(&r, &mut sink, slot);
    if !res.error.is_empty() {
        send_error_json(fd, 400, "Bad Request", "invalid_request_error", &res.error, "");
        return;
    }

    let mut out = String::with_capacity(512 + res.content.len() + res.reasoning_content.len());
    out.push('{');
    out.push_str(&envelope);
    out.push_str(if is_chat {
        "chat.completion"
    } else {
        "text_completion"
    });
    out.push_str("\",\"model\":\"");
    json_escape_into(shared.model_name.as_bytes(), &mut out);
    out.push_str("\",\"choices\":[{\"index\":0,");
    if is_chat {
        out.push_str("\"message\":{\"role\":\"assistant\",\"content\":\"");
        json_escape_into(res.content.as_bytes(), &mut out);
        out.push('"');
        if !res.reasoning_content.is_empty() {
            out.push_str(",\"reasoning_content\":\"");
            json_escape_into(res.reasoning_content.as_bytes(), &mut out);
            out.push('"');
        }
        if !res.tool_calls.is_empty() {
            out.push_str(",\"tool_calls\":[");
            for (i, tc) in res.tool_calls.iter().enumerate() {
                if i > 0 {
                    out.push(',');
                }
                out.push_str("{\"id\":\"");
                json_escape_into(tc.id.as_bytes(), &mut out);
                out.push_str("\",\"type\":\"function\"");
                if !tc.ns.is_empty() {
                    out.push_str(",\"namespace\":\"");
                    json_escape_into(tc.ns.as_bytes(), &mut out);
                    out.push('"');
                }
                out.push_str(",\"function\":{\"name\":\"");
                json_escape_into(tc.name.as_bytes(), &mut out);
                out.push_str("\",\"arguments\":\"");
                json_escape_into(tc.arguments.as_bytes(), &mut out);
                out.push_str("\"}}");
            }
            out.push(']');
        }
        out.push('}');
    } else {
        out.push_str("\"text\":\"");
        json_escape_into(res.content.as_bytes(), &mut out);
        out.push('"');
    }
    let fr = if res.finish_reason.is_empty() {
        "stop"
    } else {
        &res.finish_reason
    };
    out.push_str(",\"finish_reason\":\"");
    out.push_str(fr);
    out.push_str("\"}],");
    append_usage_json(&mut out, &res);
    out.push('}');

    send_reply(fd, "application/json", out.as_bytes());
    drop(stream);
    if let Some(post) = res.post_send.take() {
        post();
    }
}

fn handle_vram(shared: &SharedState, fd: RawFd, method: &str, head: &[u8], body: &[u8]) {
    if method != "POST" {
        send_error_json(
            fd,
            405,
            "Method Not Allowed",
            "invalid_request_error",
            "POST required for /v1/vram",
            "Allow: POST\r\n",
        );
        return;
    }
    let ctype_media = extract_content_type_media(head);
    if ctype_media != "application/json" {
        send_error_json(
            fd,
            415,
            "Unsupported Media Type",
            "invalid_request_error",
            "Content-Type must be application/json",
            "",
        );
        return;
    }

    let Some(fields) = scan_top_level_object(body) else {
        send_error_json(fd, 400, "Bad Request", "invalid_request_error", "invalid JSON object", "");
        return;
    };
    let count_key = |key: &str| fields.iter().filter(|(k, _)| k == key).count();
    if count_key("reserve_mib") != 1 || count_key("device") > 1 {
        send_error_json(
            fd,
            400,
            "Bad Request",
            "invalid_request_error",
            "reserve_mib is required once (integer >= 0 or null)",
            "",
        );
        return;
    }

    let r_sp: JsonSpan = find_field(&fields, "reserve_mib").unwrap();
    let r_tok = &body[r_sp.start..r_sp.end];
    let mut reserve_is_null = false;
    let reserve_mib: i64 = if r_tok == b"null" {
        reserve_is_null = true;
        -1
    } else if let Some(v) = parse_nonneg_int(r_tok) {
        v
    } else {
        send_error_json(
            fd,
            400,
            "Bad Request",
            "invalid_request_error",
            "reserve_mib: expected a whole number of MiB (0 or more), or null",
            "",
        );
        return;
    };

    let mut device: i32 = -1;
    if let Some(d_sp) = find_field(&fields, "device") {
        let d_tok = &body[d_sp.start..d_sp.end];
        let Some(dv) = parse_nonneg_int(d_tok).filter(|&v| v <= i32::MAX as i64) else {
            send_error_json(
                fd,
                400,
                "Bad Request",
                "invalid_request_error",
                "device: expected a non-negative integer",
                "",
            );
            return;
        };
        if reserve_is_null {
            send_error_json(
                fd,
                400,
                "Bad Request",
                "invalid_request_error",
                "device cannot be specified when reserve_mib is null",
                "",
            );
            return;
        }
        device = dv as i32;
    }

    let Some(ref resize_cb) = shared.ctx.resize_vram else {
        send_error_json(
            fd,
            400,
            "Bad Request",
            "invalid_request_error",
            "VRAM needs an engine started with --vram-elastic",
            "",
        );
        return;
    };

    {
        let mut lk = shared.slot_mu.lock();
        if shared.ctx.vram_wait_ms > 0 {
            let deadline = Instant::now() + Duration::from_millis(shared.ctx.vram_wait_ms as u64);
            while shared.running.load(Ordering::Acquire)
                && (lk.slot_busy != 0 || lk.vram_busy || !lk.wait_queue.is_empty())
            {
                let res = shared.slot_cv.wait_until(&mut lk, deadline);
                if res.timed_out() {
                    break;
                }
            }
        }
        if !shared.running.load(Ordering::Acquire) {
            drop(lk);
            send_error_json(
                fd,
                503,
                "Service Unavailable",
                "server_error",
                "server is stopping",
                "",
            );
            return;
        }
        if lk.slot_busy != 0 || lk.vram_busy || !lk.wait_queue.is_empty() {
            drop(lk);
            send_error_json(
                fd,
                409,
                "Conflict",
                "model_busy",
                "a request is still running; try again when it has finished",
                "",
            );
            return;
        }
        lk.vram_busy = true;
    }
    let _vram_guard = VramBusyGuard { shared };

    let vst = match resize_cb(reserve_mib, device) {
        Ok(v) => v,
        Err(rerr) => {
            let msg = if rerr.is_empty() {
                "VRAM resize refused"
            } else {
                &rerr
            };
            send_error_json(fd, 400, "Bad Request", "invalid_request_error", msg, "");
            return;
        }
    };

    let resp = VramResizeBody {
        status: "ok",
        reserve_mib: vst.reserve_mib,
        expert_slots: vst.expert_slots,
        expert_slots_full: vst.expert_slots_full,
        expert_cache_mib: vst.expert_cache_mib,
        expert_cache_full_mib: vst.expert_cache_full_mib,
        vram_free_mib: vst.vram_free_mib,
        per_device: &vst.per_device,
        device: (vst.device >= 0).then_some(vst.device),
        vram_free_on_device_mib: (vst.device >= 0).then_some(vst.vram_free_on_device_mib),
        note: (!vst.note.is_empty()).then_some(vst.note.as_str()),
    };
    let payload = serde_json::to_vec(&resp).unwrap_or_default();
    send_reply(fd, "application/json", &payload);
}
