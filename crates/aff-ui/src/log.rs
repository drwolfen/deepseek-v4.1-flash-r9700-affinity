//! Bounded non-blocking `crossbeam-channel` log sink + C ABI callbacks.

use crossbeam_channel::{bounded, Receiver, Sender};
use std::ffi::{c_char, CStr};
use std::io::Write;
use std::sync::{OnceLock, RwLock};

#[repr(u8)]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Level {
    Info = 0,
    Note = 1,
    Warn = 2,
    Error = 3,
    Token = 4,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct LogMsg {
    pub level: Level,
    pub text: String,
}

const LOG_CHANNEL_CAP: usize = 4096;

static SINK_TX: RwLock<Option<Sender<LogMsg>>> = RwLock::new(None);
static TEARDOWN: RwLock<Option<fn()>> = RwLock::new(None);

pub fn install_channel_sink() -> Receiver<LogMsg> {
    let (tx, rx) = bounded(LOG_CHANNEL_CAP);
    if let Ok(mut guard) = SINK_TX.write() {
        *guard = Some(tx);
    }
    rx
}

pub fn clear_channel_sink() {
    if let Ok(mut guard) = SINK_TX.write() {
        *guard = None;
    }
}

pub fn set_teardown(t: Option<fn()>) {
    if let Ok(mut guard) = TEARDOWN.write() {
        *guard = t;
    }
}

#[inline]
pub fn dashboard_active() -> bool {
    SINK_TX
        .read()
        .ok()
        .is_some_and(|guard| guard.is_some())
}

fn send_nonblocking(level: Level, text: &str) -> bool {
    if let Ok(guard) = SINK_TX.read() {
        if let Some(tx) = guard.as_ref() {
            let _ = tx.try_send(LogMsg {
                level,
                text: text.to_owned(),
            });
            return true;
        }
    }
    false
}

pub fn out(msg: &str) {
    if !send_nonblocking(Level::Info, msg) {
        let mut stdout = std::io::stdout().lock();
        let _ = stdout.write_all(msg.as_bytes());
        let _ = stdout.flush();
    }
}

pub fn err(msg: &str) {
    if !send_nonblocking(Level::Note, msg) {
        let mut stderr = std::io::stderr().lock();
        let _ = stderr.write_all(msg.as_bytes());
    }
}

pub fn tok(piece: &str) {
    if !send_nonblocking(Level::Token, piece) {
        let mut stdout = std::io::stdout().lock();
        let _ = stdout.write_all(piece.as_bytes());
        let _ = stdout.flush();
    }
}

pub fn fatal(msg: &str) {
    let td = TEARDOWN.read().ok().and_then(|g| *g);
    if let Some(f) = td {
        f();
    }
    let mut stderr = std::io::stderr().lock();
    let _ = stderr.write_all(msg.as_bytes());
    let _ = stderr.flush();
}

/// Optional test hook so `aff-ui` tests can serialize global sink installation.
pub fn sink_test_lock() -> &'static std::sync::Mutex<()> {
    static LOCK: OnceLock<std::sync::Mutex<()>> = OnceLock::new();
    LOCK.get_or_init(|| std::sync::Mutex::new(()))
}

unsafe fn cstr_to_lossy<'a>(ptr: *const c_char) -> Option<std::borrow::Cow<'a, str>> {
    if ptr.is_null() {
        return None;
    }
    Some(CStr::from_ptr(ptr).to_string_lossy())
}

#[no_mangle]
pub unsafe extern "C" fn aff_rust_log_out(msg: *const c_char) {
    if let Some(s) = cstr_to_lossy(msg) {
        out(&s);
    }
}

#[no_mangle]
pub unsafe extern "C" fn aff_rust_log_err(msg: *const c_char) {
    if let Some(s) = cstr_to_lossy(msg) {
        err(&s);
    }
}

#[no_mangle]
pub unsafe extern "C" fn aff_rust_log_fatal(msg: *const c_char) {
    if let Some(s) = cstr_to_lossy(msg) {
        fatal(&s);
    }
}

#[no_mangle]
pub unsafe extern "C" fn aff_rust_log_tok(ptr: *const c_char, len: usize) {
    if ptr.is_null() || len == 0 {
        return;
    }
    let bytes = std::slice::from_raw_parts(ptr as *const u8, len);
    let s = String::from_utf8_lossy(bytes);
    tok(&s);
}

#[no_mangle]
pub extern "C" fn aff_rust_log_dashboard_active() -> bool {
    dashboard_active()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn bounded_channel_sink_is_nonblocking() {
        let _g = sink_test_lock().lock().unwrap();
        assert!(!dashboard_active());
        let rx = install_channel_sink();
        assert!(dashboard_active());

        // Fill beyond LOG_CHANNEL_CAP without blocking.
        for i in 0..(LOG_CHANNEL_CAP + 32) {
            out(&format!("line {i}"));
        }
        let mut count = 0;
        while rx.try_recv().is_ok() {
            count += 1;
        }
        assert_eq!(count, LOG_CHANNEL_CAP);

        clear_channel_sink();
        assert!(!dashboard_active());
    }
}
