//! Terminal grid canvas, ANSI diffing flush, and raw/alt-screen mode management.

use std::fmt::Write as _;
use std::io::Write as _;
use std::sync::atomic::{AtomicBool, AtomicI32, Ordering};

pub type Rgb = u32;
pub const K_KEEP: Rgb = 0xFF00_0000;

pub const ATTR_BOLD: u8 = 1;
pub const ATTR_DIM: u8 = 2;
pub const ATTR_UNDERLINE: u8 = 4;

#[inline]
pub const fn rgb(r: u8, g: u8, b: u8) -> Rgb {
    ((r as u32) << 16) | ((g as u32) << 8) | (b as u32)
}

#[inline]
pub fn mix(a: Rgb, b: Rgb, t: f64) -> Rgb {
    if t <= 0.0 {
        return a;
    }
    if t >= 1.0 {
        return b;
    }
    let ch = |sh: u32| -> u8 {
        let x = ((a >> sh) & 255) as f64;
        let y = ((b >> sh) & 255) as f64;
        (x + (y - x) * t + 0.5) as u8
    };
    rgb(ch(16), ch(8), ch(0))
}

#[inline]
pub fn ramp(stops: &[Rgb], t: f64) -> Rgb {
    if stops.is_empty() {
        return 0;
    }
    if stops.len() == 1 || t <= 0.0 {
        return stops[0];
    }
    if t >= 1.0 {
        return stops[stops.len() - 1];
    }
    let p = t * ((stops.len() - 1) as f64);
    let i = p as usize;
    mix(stops[i], stops[i + 1], p - (i as f64))
}

#[inline]
pub fn char_width(c: char) -> usize {
    let u = c as u32;
    if u == 0 || u < 32 || (0x7F..0xA0).contains(&u) {
        return 0;
    }
    if (0x0300..=0x036F).contains(&u)
        || (0x1AB0..=0x1AFF).contains(&u)
        || (0x20D0..=0x20FF).contains(&u)
        || (0xFE00..=0xFE0F).contains(&u)
        || (0xFE20..=0xFE2F).contains(&u)
    {
        return 0;
    }
    if (0x1100..=0x115F).contains(&u)
        || (0x2E80..=0xA4CF).contains(&u)
        || (0xA960..=0xA97F).contains(&u)
        || (0xAC00..=0xD7A3).contains(&u)
        || (0xF900..=0xFAFF).contains(&u)
        || (0xFE30..=0xFE6F).contains(&u)
        || (0xFF00..=0xFF60).contains(&u)
        || (0xFFE0..=0xFFE6).contains(&u)
        || (0x1F300..=0x1F64F).contains(&u)
        || (0x1F900..=0x1F9FF).contains(&u)
        || (0x20000..=0x3FFFD).contains(&u)
    {
        return 2;
    }
    1
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Cell {
    pub ch: char,
    pub fg: Rgb,
    pub bg: Rgb,
    pub attr: u8,
}

impl Default for Cell {
    fn default() -> Self {
        Self {
            ch: ' ',
            fg: rgb(200, 200, 200),
            bg: 0,
            attr: 0,
        }
    }
}

fn to256(c: Rgb) -> u8 {
    let r = ((c >> 16) & 255) as i32;
    let g = ((c >> 8) & 255) as i32;
    let b = (c & 255) as i32;
    let mx = r.max(g).max(b);
    let mn = r.min(g).min(b);
    if mx - mn < 10 {
        let lvl = (r + g + b) / 3;
        if lvl < 8 {
            return 16;
        }
        if lvl > 248 {
            return 231;
        }
        return (232 + (lvl - 8) * 24 / 240) as u8;
    }
    let q = |v: i32| if v < 48 { 0 } else if v < 114 { 1 } else { (v - 35) / 40 };
    (16 + 36 * q(r) + 6 * q(g) + q(b)) as u8
}

fn append_sgr_color(out: &mut String, c: Rgb, fg: bool, truecolor: bool) {
    out.push_str(if fg { "\x1b[38;" } else { "\x1b[48;" });
    if truecolor {
        let _ = write!(
            out,
            "2;{};{};{}m",
            (c >> 16) & 255,
            (c >> 8) & 255,
            c & 255
        );
    } else {
        let _ = write!(out, "5;{}m", to256(c));
    }
}

pub struct Canvas {
    w: usize,
    h: usize,
    cur: Vec<Cell>,
    prev: Vec<Cell>,
    dirty_all: bool,
    truecolor: bool,
}

impl Default for Canvas {
    fn default() -> Self {
        Self::new()
    }
}

impl Canvas {
    pub fn new() -> Self {
        Self {
            w: 0,
            h: 0,
            cur: Vec::new(),
            prev: Vec::new(),
            dirty_all: true,
            truecolor: true,
        }
    }

    pub fn w(&self) -> i32 {
        self.w as i32
    }

    pub fn h(&self) -> i32 {
        self.h as i32
    }

    pub fn set_truecolor(&mut self, t: bool) {
        self.truecolor = t;
    }

    pub fn invalidate(&mut self) {
        self.dirty_all = true;
    }

    pub fn resize(&mut self, w: i32, h: i32) {
        let w = w.max(0) as usize;
        let h = h.max(0) as usize;
        if w == self.w && h == self.h {
            return;
        }
        self.w = w;
        self.h = h;
        self.cur.clear();
        self.cur.resize(w * h, Cell::default());
        self.prev.clear();
        self.prev.resize(w * h, Cell::default());
        self.dirty_all = true;
    }

    pub fn clear(&mut self, bg: Rgb) {
        for c in &mut self.cur {
            *c = Cell {
                ch: ' ',
                fg: rgb(200, 200, 200),
                bg,
                attr: 0,
            };
        }
    }

    pub fn put(&mut self, x: i32, y: i32, ch: char, fg: Rgb, bg: Rgb, attr: u8) {
        if x < 0 || y < 0 || x >= self.w as i32 || y >= self.h as i32 {
            return;
        }
        let c = &mut self.cur[(y as usize) * self.w + (x as usize)];
        c.ch = ch;
        if fg != K_KEEP {
            c.fg = fg;
        }
        if bg != K_KEEP {
            c.bg = bg;
        }
        c.attr = attr;
    }

    pub fn text(&mut self, mut x: i32, y: i32, s: &str, fg: Rgb, bg: Rgb, attr: u8) -> i32 {
        for cp in s.chars() {
            if x >= self.w as i32 {
                break;
            }
            if cp == '\0' {
                continue;
            }
            let cw = char_width(cp) as i32;
            if cw == 0 {
                continue;
            }
            if x + cw > self.w as i32 {
                break;
            }
            self.put(x, y, cp, fg, bg, attr);
            if cw == 2 {
                self.put(x + 1, y, '\0', fg, bg, attr);
            }
            x += cw;
        }
        x
    }

    pub fn text_clip(
        &mut self,
        mut x: i32,
        y: i32,
        max_w: i32,
        s: &str,
        fg: Rgb,
        bg: Rgb,
        attr: u8,
    ) -> i32 {
        if max_w <= 0 {
            return x;
        }
        let end = (x + max_w).min(self.w as i32);
        for cp in s.chars() {
            if x >= end || x >= self.w as i32 {
                break;
            }
            if cp == '\0' {
                continue;
            }
            let cw = char_width(cp) as i32;
            if cw == 0 {
                continue;
            }
            if x + cw > end {
                self.put(end - 1, y, '…', fg, bg, attr);
                return end;
            }
            self.put(x, y, cp, fg, bg, attr);
            if cw == 2 {
                self.put(x + 1, y, '\0', fg, bg, attr);
            }
            x += cw;
        }
        x
    }

    pub fn fill(&mut self, x: i32, y: i32, w: i32, h: i32, ch: char, fg: Rgb, bg: Rgb) {
        for j in y..(y + h) {
            for i in x..(x + w) {
                self.put(i, j, ch, fg, bg, 0);
            }
        }
    }

    pub fn flush(&mut self, out: &mut String) {
        out.clear();
        if self.w == 0 || self.h == 0 {
            return;
        }
        let mut pf: Rgb = 0xDEAD_BEEF;
        let mut pb: Rgb = 0xDEAD_BEEF;
        let mut pa: u8 = 0xFF;
        let mut cx: i32 = -1;
        let mut cy: i32 = -1;

        for y in 0..self.h {
            for x in 0..self.w {
                let k = y * self.w + x;
                let c = self.cur[k];
                if !self.dirty_all && c == self.prev[k] {
                    continue;
                }
                if c.ch == '\0' {
                    continue;
                }
                let xi = x as i32;
                let yi = y as i32;
                if cy != yi || cx != xi {
                    let _ = write!(out, "\x1b[{};{}H", y + 1, x + 1);
                    cy = yi;
                    cx = xi;
                }
                if c.attr != pa {
                    out.push_str("\x1b[0m");
                    if (c.attr & ATTR_BOLD) != 0 {
                        out.push_str("\x1b[1m");
                    }
                    if (c.attr & ATTR_DIM) != 0 {
                        out.push_str("\x1b[2m");
                    }
                    if (c.attr & ATTR_UNDERLINE) != 0 {
                        out.push_str("\x1b[4m");
                    }
                    pa = c.attr;
                    pf = 0xDEAD_BEEF;
                    pb = 0xDEAD_BEEF;
                }
                if c.fg != pf {
                    append_sgr_color(out, c.fg, true, self.truecolor);
                    pf = c.fg;
                }
                if c.bg != pb {
                    append_sgr_color(out, c.bg, false, self.truecolor);
                    pb = c.bg;
                }
                out.push(c.ch);
                cx += char_width(c.ch) as i32;
            }
        }
        out.push_str("\x1b[0m");
        self.prev.copy_from_slice(&self.cur);
        self.dirty_all = false;
    }
}

static G_WINCH: AtomicBool = AtomicBool::new(false);
static G_QUIT: AtomicBool = AtomicBool::new(false);
static G_ACTIVE: AtomicBool = AtomicBool::new(false);
static G_SAVED_TIO_OK: AtomicI32 = AtomicI32::new(0);
static mut G_SAVED_TIO: Option<libc::termios> = None;

const K_RESTORE: &[u8] = b"\x1b[0m\x1b[?25h\x1b[?1049l";

fn restore_now() {
    if !G_ACTIVE.swap(false, Ordering::SeqCst) {
        return;
    }
    unsafe {
        let _ = libc::write(
            libc::STDOUT_FILENO,
            K_RESTORE.as_ptr() as *const libc::c_void,
            K_RESTORE.len(),
        );
        if G_SAVED_TIO_OK.load(Ordering::Acquire) != 0 {
            let saved = std::ptr::addr_of!(G_SAVED_TIO);
            if let Some(tio) = (*saved).as_ref() {
                libc::tcsetattr(libc::STDIN_FILENO, libc::TCSANOW, tio);
            }
        }
    }
}

extern "C" fn on_winch(_sig: libc::c_int) {
    G_WINCH.store(true, Ordering::Relaxed);
}

extern "C" fn on_quit(sig: libc::c_int) {
    if G_QUIT.swap(true, Ordering::Relaxed) {
        restore_now();
        unsafe {
            libc::signal(sig, libc::SIG_DFL);
            libc::raise(sig);
        }
    }
}

extern "C" fn on_fatal(sig: libc::c_int) {
    restore_now();
    unsafe {
        libc::signal(sig, libc::SIG_DFL);
        libc::raise(sig);
    }
}

pub struct Terminal {
    active: bool,
    raw: bool,
}

impl Default for Terminal {
    fn default() -> Self {
        Self::new()
    }
}

impl Terminal {
    pub fn new() -> Self {
        Self {
            active: false,
            raw: false,
        }
    }

    pub fn is_tty() -> bool {
        unsafe { libc::isatty(libc::STDOUT_FILENO) == 1 }
    }

    pub fn truecolor() -> bool {
        if let Ok(c) = std::env::var("COLORTERM") {
            if c.contains("truecolor") || c.contains("24bit") {
                return true;
            }
        }
        if let Ok(t) = std::env::var("TERM") {
            return t.contains("256color") || t.contains("kitty") || t.contains("alacritty");
        }
        false
    }

    pub fn enter(&mut self) -> bool {
        if self.active {
            return true;
        }
        if !Self::is_tty() {
            return false;
        }
        unsafe {
            if libc::isatty(libc::STDIN_FILENO) == 1 {
                let mut tio: libc::termios = std::mem::zeroed();
                if libc::tcgetattr(libc::STDIN_FILENO, &mut tio) == 0 {
                    G_SAVED_TIO = Some(tio);
                    G_SAVED_TIO_OK.store(1, Ordering::Release);
                    tio.c_lflag &= !(libc::ICANON | libc::ECHO);
                    tio.c_cc[libc::VMIN] = 0;
                    tio.c_cc[libc::VTIME] = 0;
                    if libc::tcsetattr(libc::STDIN_FILENO, libc::TCSANOW, &tio) == 0 {
                        self.raw = true;
                    }
                }
            }

            let mut sa: libc::sigaction = std::mem::zeroed();
            libc::sigemptyset(&mut sa.sa_mask);
            sa.sa_flags = libc::SA_RESTART;
            sa.sa_sigaction = on_winch as *const () as usize;
            libc::sigaction(libc::SIGWINCH, &sa, std::ptr::null_mut());

            sa.sa_sigaction = on_quit as *const () as usize;
            libc::sigaction(libc::SIGINT, &sa, std::ptr::null_mut());
            libc::sigaction(libc::SIGTERM, &sa, std::ptr::null_mut());

            sa.sa_sigaction = on_fatal as *const () as usize;
            sa.sa_flags = libc::SA_RESETHAND;
            for sig in [
                libc::SIGSEGV,
                libc::SIGABRT,
                libc::SIGBUS,
                libc::SIGFPE,
                libc::SIGILL,
            ] {
                libc::sigaction(sig, &sa, std::ptr::null_mut());
            }

            let seq = b"\x1b[?1049h\x1b[?25l\x1b[2J";
            if libc::write(
                libc::STDOUT_FILENO,
                seq.as_ptr() as *const libc::c_void,
                seq.len(),
            ) < 0
            {
                return false;
            }
        }
        self.active = true;
        G_ACTIVE.store(true, Ordering::SeqCst);
        let _ = std::io::stdout().flush();
        true
    }

    pub fn leave(&mut self) {
        if !self.active {
            return;
        }
        self.active = false;
        restore_now();
        self.raw = false;
    }

    pub fn size(&self) -> (i32, i32) {
        unsafe {
            let mut ws: libc::winsize = std::mem::zeroed();
            if libc::ioctl(libc::STDOUT_FILENO, libc::TIOCGWINSZ, &mut ws) == 0
                && ws.ws_col > 0
                && ws.ws_row > 0
            {
                return (ws.ws_col as i32, ws.ws_row as i32);
            }
        }
        (80, 24)
    }

    pub fn take_resize(&self) -> bool {
        G_WINCH.swap(false, Ordering::Relaxed)
    }

    pub fn quit_requested() -> bool {
        G_QUIT.load(Ordering::Relaxed)
    }

    pub fn read_key(&self) -> Option<u8> {
        if !self.raw {
            return None;
        }
        let mut c = 0u8;
        let n = unsafe {
            libc::read(
                libc::STDIN_FILENO,
                (&mut c as *mut u8) as *mut libc::c_void,
                1,
            )
        };
        if n == 1 {
            Some(c)
        } else {
            None
        }
    }
}

impl Drop for Terminal {
    fn drop(&mut self) {
        self.leave();
    }
}
