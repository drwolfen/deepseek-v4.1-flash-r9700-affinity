//! ANSI TUI `Dashboard` consuming the lock-free `Bus`, `SysProbeThread`, and `crossbeam_channel` log sink.

use crate::log::{clear_channel_sink, install_channel_sink, set_teardown, Level, LogMsg};
use crate::sysprobe::{DeviceInfo, DeviceSample, Probe};
use crate::telemetry::{
    stage_name, Bus, Snapshot, Stage, K_TIER_POOL, K_TIER_SSD,
};
use crate::term::{
    ramp, rgb, Canvas, Rgb, Terminal, ATTR_BOLD,
};
use crossbeam_channel::Receiver;
use std::collections::VecDeque;
use std::io::Write as _;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Mutex, OnceLock};
use std::thread::{self, JoinHandle};
use std::time::{Duration, Instant};

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum UiMode {
    Auto,
    Dash,
    Plain,
}

pub fn parse_ui_mode(s: &str) -> Result<UiMode, String> {
    match s {
        "auto" => Ok(UiMode::Auto),
        "dash" | "dashboard" => Ok(UiMode::Dash),
        "plain" | "off" => Ok(UiMode::Plain),
        other => Err(format!(
            "unknown --ui '{other}' (want auto, dash or plain)"
        )),
    }
}

const K_BG: Rgb = rgb(0x0d, 0x11, 0x17);
const K_PANEL: Rgb = rgb(0x11, 0x16, 0x1e);
const K_FRAME: Rgb = rgb(0x27, 0x31, 0x3d);
const K_TEXT: Rgb = rgb(0xc9, 0xd4, 0xe3);
const K_MUTED: Rgb = rgb(0x6b, 0x7a, 0x8d);
const K_FAINT: Rgb = rgb(0x44, 0x50, 0x5e);
const K_CYAN: Rgb = rgb(0x4d, 0xd0, 0xe1);
const K_AMBER: Rgb = rgb(0xff, 0xb7, 0x4d);
const K_GREEN: Rgb = rgb(0x66, 0xbb, 0x6a);
const K_RED: Rgb = rgb(0xef, 0x53, 0x50);
const K_VIOLET: Rgb = rgb(0xb3, 0x88, 0xff);

const K_METER: [Rgb; 3] = [
    rgb(0x2e, 0x7d, 0xff),
    rgb(0x4d, 0xd0, 0xe1),
    rgb(0x9c, 0xff, 0xa0),
];
const K_HOT: [Rgb; 4] = [
    rgb(0x1e, 0x88, 0xe5),
    rgb(0x66, 0xbb, 0x6a),
    rgb(0xff, 0xb7, 0x4d),
    rgb(0xef, 0x53, 0x50),
];

const K_VRAM_RAMP: [Rgb; 5] = [
    rgb(0x14, 0x20, 0x1a),
    rgb(0x1a, 0x33, 0x26),
    rgb(0x20, 0x6b, 0x41),
    rgb(0x35, 0xb5, 0x66),
    rgb(0x7d, 0xf0, 0xa8),
];
const K_POOL_RAMP: [Rgb; 5] = [
    rgb(0x24, 0x1a, 0x12),
    rgb(0x40, 0x26, 0x12),
    rgb(0x8a, 0x4a, 0x10),
    rgb(0xe0, 0x91, 0x2a),
    rgb(0xff, 0xd7, 0x82),
];
const K_SSD_RAMP: [Rgb; 5] = [
    rgb(0x2e, 0x10, 0x16),
    rgb(0x7a, 0x18, 0x30),
    rgb(0xd0, 0x2a, 0x4a),
    rgb(0xff, 0x64, 0x78),
    rgb(0xff, 0xc0, 0xc8),
];

fn commas(v: u64) -> String {
    let s = v.to_string();
    let bytes = s.as_bytes();
    let mut out = String::with_capacity(s.len() + s.len() / 3);
    for (i, &b) in bytes.iter().enumerate() {
        if i > 0 && (bytes.len() - i).is_multiple_of(3) {
            out.push('\u{2009}');
        }
        out.push(b as char);
    }
    out
}

fn hhmmss(sec: f64) -> String {
    let t = sec.max(0.0) as i32;
    format!("{:02}:{:02}:{:02}", t / 3600, (t / 60) % 60, t % 60)
}

fn rate_bytes(bps: f64) -> String {
    if bps >= 1e9 {
        format!("{:.2} GB/s", bps / 1e9)
    } else if bps >= 1e6 {
        format!("{:.0} MB/s", bps / 1e6)
    } else if bps >= 1e3 {
        format!("{:.0} kB/s", bps / 1e3)
    } else {
        format!("{:.0} B/s", bps)
    }
}

struct Ring {
    v: Vec<f32>,
    head: usize,
    n: usize,
}

impl Ring {
    fn new(cap: usize) -> Self {
        Self {
            v: vec![0.0; cap],
            head: 0,
            n: 0,
        }
    }

    fn push(&mut self, x: f32) {
        self.v[self.head] = x;
        self.head = (self.head + 1) % self.v.len();
        if self.n < self.v.len() {
            self.n += 1;
        }
    }

    fn tail(&self, mut k: usize, out: &mut Vec<f32>) {
        if k > self.n {
            k = self.n;
        }
        out.resize(k, 0.0);
        for (i, slot) in out.iter_mut().enumerate() {
            *slot = self.v[(self.head + self.v.len() - k + i) % self.v.len()];
        }
    }

    fn max(&self) -> f32 {
        self.v[..self.n].iter().copied().fold(0.0f32, f32::max)
    }

    fn last(&self) -> f32 {
        if self.n == 0 {
            0.0
        } else {
            self.v[(self.head + self.v.len() - 1) % self.v.len()]
        }
    }
}

fn draw_box(
    c: &mut Canvas,
    x: i32,
    y: i32,
    w: i32,
    h: i32,
    title: &str,
    accent: Rgb,
    right: &str,
) {
    if w < 2 || h < 2 {
        return;
    }
    let f = K_FRAME;
    c.put(x, y, '╭', f, K_PANEL, 0);
    c.put(x + w - 1, y, '╮', f, K_PANEL, 0);
    c.put(x, y + h - 1, '╰', f, K_PANEL, 0);
    c.put(x + w - 1, y + h - 1, '╯', f, K_PANEL, 0);
    for i in 1..(w - 1) {
        c.put(x + i, y, '─', f, K_PANEL, 0);
        c.put(x + i, y + h - 1, '─', f, K_PANEL, 0);
    }
    for j in 1..(h - 1) {
        c.put(x, y + j, '│', f, K_PANEL, 0);
        c.put(x + w - 1, y + j, '│', f, K_PANEL, 0);
        for i in 1..(w - 1) {
            c.put(x + i, y + j, ' ', K_TEXT, K_PANEL, 0);
        }
    }
    if !title.is_empty() && w > 6 {
        let mut tx = x + 2;
        c.put(tx - 1, y, ' ', f, K_PANEL, 0);
        tx = c.text_clip(tx, y, w - 6, title, accent, K_PANEL, ATTR_BOLD);
        c.put(tx, y, ' ', f, K_PANEL, 0);
    }
    let rlen = right.chars().count() as i32;
    if !right.is_empty() && w > rlen + 8 {
        let rx = x + w - 2 - rlen;
        c.put(rx - 1, y, ' ', f, K_PANEL, 0);
        c.text_clip(rx, y, rlen, right, K_MUTED, K_PANEL, 0);
        c.put(x + w - 2, y, ' ', f, K_PANEL, 0);
    }
}

fn hbar(c: &mut Canvas, x: i32, y: i32, w: i32, frac: f64, stops: &[Rgb], track: Rgb) {
    if w <= 0 {
        return;
    }
    let frac = frac.clamp(0.0, 1.0);
    let cells = frac * (w as f64);
    let full = cells as i32;
    let part = ((cells - (full as f64)) * 8.0) as usize;
    const EIGHTH: [char; 8] = [' ', '▏', '▎', '▍', '▌', '▋', '▊', '▉'];
    for i in 0..w {
        let col = ramp(
            stops,
            if w > 1 {
                (i as f64) / ((w - 1) as f64)
            } else {
                0.0
            },
        );
        if i < full {
            c.put(x + i, y, '█', col, K_PANEL, 0);
        } else if i == full && part > 0 {
            c.put(x + i, y, EIGHTH[part.min(7)], col, K_PANEL, 0);
        } else {
            c.put(x + i, y, '░', track, K_PANEL, 0);
        }
    }
}

fn graph(c: &mut Canvas, x: i32, y: i32, w: i32, h: i32, v: &[f32], mut vmax: f32, stops: &[Rgb]) {
    if w <= 0 || h <= 0 {
        return;
    }
    let cols = (w * 2) as usize;
    let rows = h * 4;
    if vmax <= 0.0 {
        for &f in v {
            vmax = vmax.max(f);
        }
    }
    if vmax <= 0.0 {
        vmax = 1.0;
    }

    let mut lvl = vec![-1i32; cols];
    let have = v.len();
    for i in 0..have.min(cols) {
        let s = v[have - 1 - i];
        let t = ((s as f64) / (vmax as f64)).clamp(0.0, 1.0);
        lvl[cols - 1 - i] = (t * (rows as f64)).round() as i32;
    }
    const DOT: [[u8; 2]; 4] = [[0x01, 0x08], [0x02, 0x10], [0x04, 0x20], [0x40, 0x80]];
    for cy in 0..h {
        let col = ramp(
            stops,
            if h > 1 {
                ((h - 1 - cy) as f64) / ((h - 1) as f64)
            } else {
                1.0
            },
        );
        for cx in 0..w {
            let mut mask = 0u8;
            for sub in 0..2 {
                let l = lvl[(cx as usize) * 2 + sub];
                if l < 0 {
                    continue;
                }
                for (r, row_dots) in DOT.iter().enumerate() {
                    let dot_from_bottom = rows - (cy * 4 + r as i32);
                    if dot_from_bottom <= l {
                        mask |= row_dots[sub];
                    }
                }
            }
            if mask != 0 {
                if let Some(ch) = char::from_u32(0x2800 + mask as u32) {
                    c.put(x + cx, y + cy, ch, col, K_PANEL, 0);
                }
            }
        }
    }
}

fn heatplane(
    c: &mut Canvas,
    x: i32,
    y: i32,
    w: i32,
    h: i32,
    heat: &[f32],
    tier: &[u8],
    l_cnt: i32,
    e_cnt: i32,
) -> i32 {
    if w <= 0 || h <= 0 || l_cnt <= 0 || e_cnt <= 0 || (tier.len() as i32) < l_cnt * e_cnt {
        return 0;
    }
    let has_heat = (heat.len() as i32) >= l_cnt * e_cnt;
    let mut hmax = heat.iter().copied().fold(0.0f32, f32::max);
    if hmax <= 0.0 {
        hmax = 1.0;
    }
    let strips = (e_cnt + w - 1) / w;
    let cols = (e_cnt + strips - 1) / strips;
    let half_rows = h * 2;

    let cell = |hrow: i32, col: i32| -> Option<Rgb> {
        let l = hrow / strips;
        if l >= l_cnt {
            return None;
        }
        let e = (hrow % strips) * cols + col;
        if e >= e_cnt {
            return None;
        }
        let k = (l as usize) * (e_cnt as usize) + (e as usize);
        let t = if has_heat {
            (((heat[k] as f64) / (hmax as f64)).min(1.0)).powf(0.7)
        } else {
            0.5
        };
        let r = match tier[k] {
            K_TIER_SSD => &K_SSD_RAMP,
            K_TIER_POOL => &K_POOL_RAMP,
            _ => &K_VRAM_RAMP,
        };
        Some(ramp(r, t))
    };

    for cy in 0..h {
        for cx in 0..cols {
            let up = cell(cy * 2, cx);
            let dn = cell(cy * 2 + 1, cx);
            if up.is_none() && dn.is_none() {
                continue;
            }
            c.put(
                x + cx,
                y + cy,
                '▀',
                up.unwrap_or(K_PANEL),
                dn.unwrap_or(K_PANEL),
                0,
            );
        }
    }
    l_cnt.min(half_rows / strips)
}

#[derive(Clone, Debug)]
struct ConsoleLine {
    lvl: Level,
    s: String,
}

fn level_colour(l: Level) -> Rgb {
    match l {
        Level::Note => K_MUTED,
        Level::Warn => K_AMBER,
        Level::Error => K_RED,
        Level::Token => K_TEXT,
        Level::Info => rgb(0x93, 0xa4, 0xb8),
    }
}

struct RenderState {
    term: Terminal,
    canvas: Canvas,
    probe: Probe,
    dsamp: Vec<DeviceSample>,
    log_buf: VecDeque<ConsoleLine>,
    token_open: bool,
    snap: Snapshot,
    snap_seq: u64,
    t0: Instant,
    g_tok: Ring,
    g_block: Ring,
    g_link: Ring,
    g_busy: Vec<Ring>,
    last_link_bytes: u64,
    last_link_t: f64,
    tab: usize,
    frame: String,
    quit: Arc<AtomicBool>,
}

impl RenderState {
    fn drain_logs(&mut self, rx: &Receiver<LogMsg>) {
        while let Ok(msg) = rx.try_recv() {
            if msg.level == Level::Token {
                for (idx, part) in msg.text.split('\n').enumerate() {
                    if idx > 0 {
                        self.token_open = false;
                    }
                    if !self.token_open {
                        self.log_buf.push_back(ConsoleLine {
                            lvl: Level::Token,
                            s: String::new(),
                        });
                        self.token_open = true;
                    }
                    if let Some(back) = self.log_buf.back_mut() {
                        back.s.push_str(part);
                    }
                }
            } else {
                self.token_open = false;
                for part in msg.text.split('\n') {
                    if !part.is_empty() {
                        self.log_buf.push_back(ConsoleLine {
                            lvl: msg.level,
                            s: part.to_owned(),
                        });
                    }
                }
            }
            while self.log_buf.len() > 600 {
                self.log_buf.pop_front();
            }
        }
    }

    fn render(&mut self, up: f64) {
        let (w, h) = self.term.size();
        self.canvas.resize(w, h);
        self.canvas.clear(K_BG);

        if w < 72 || h < 18 {
            let m = format!("terminal is {w}x{h}; the dashboard needs 72x18");
            let x = ((w - m.len() as i32) / 2).max(0);
            self.canvas.text(x, h / 2, &m, K_AMBER, K_BG, 0);
            return;
        }

        let mut y = 0;
        self.panel_header(0, y, w, up);
        y += 4;

        let ndev = self.probe.devices() as i32;
        let cards = ndev + 1;
        let dev_h = 6;
        if cards > 0 && w / cards >= 34 {
            let cw = w / cards;
            for i in 0..ndev {
                self.panel_device(i * cw, y, cw, dev_h, i as usize);
            }
            self.panel_host(ndev * cw, y, w - ndev * cw, dev_h);
        } else {
            for i in 0..ndev {
                self.panel_device(0, y + i * dev_h, w, dev_h, i as usize);
            }
            self.panel_host(0, y + ndev * dev_h, w, dev_h);
            y += ndev * dev_h;
        }
        y += dev_h;

        let rest = h - y - 1;
        let (graph_h, console_h) = if rest >= 26 {
            (9, 8)
        } else if rest >= 20 {
            (8, 6)
        } else if rest >= 14 {
            (0, 6)
        } else {
            (0, (rest - 6).max(4))
        };

        if graph_h > 0 {
            let half = w / 2;
            self.panel_speed(0, y, half, graph_h);
            self.panel_spec(half, y, w - half, graph_h);
            y += graph_h;
        }

        let tab_h = h - 1 - console_h - y;
        if tab_h >= 4 {
            self.panel_tab(0, y, w, tab_h);
            y += tab_h;
        }
        self.panel_console(0, y, w, h - 1 - y);
        self.panel_footer(h - 1, w);
    }

    fn panel_header(&mut self, x: i32, y: i32, w: i32, up: f64) {
        draw_box(
            &mut self.canvas,
            x,
            y,
            w,
            4,
            "AFFINITY",
            K_CYAN,
            &hhmmss(up),
        );
        let s = &self.snap;
        let mut id = if s.model.is_empty() {
            "no container".to_owned()
        } else {
            s.model.clone()
        };
        if s.n_layer > 0 {
            id.push_str(&format!(
                "  ·  {}L × {}E top-{}",
                s.n_layer, s.n_expert, s.top_k
            ));
            if !s.quant.is_empty() {
                id.push_str("  ·  ");
                id.push_str(&s.quant);
            }
            if s.ranks > 0 {
                id.push_str(&format!("  ·  TP{}", s.ranks));
            }
        }
        self.canvas
            .text_clip(x + 2, y + 1, w - 4, &id, K_TEXT, K_PANEL, 0);

        let mut cx = x + 2;
        let busy = s.stage != Stage::Ready && s.stage != Stage::Done;
        cx = self.canvas.text(
            cx,
            y + 2,
            stage_name(s.stage),
            if busy { K_AMBER } else { K_GREEN },
            K_PANEL,
            ATTR_BOLD,
        );
        if !s.detail.is_empty() {
            cx = self.canvas.text(cx, y + 2, " ", K_TEXT, K_PANEL, 0);
            cx = self
                .canvas
                .text_clip(cx, y + 2, 28, &s.detail, K_MUTED, K_PANEL, 0);
        }
        if s.stage_frac >= 0.0 && cx + 14 < x + w - 2 {
            hbar(
                &mut self.canvas,
                cx + 1,
                y + 2,
                12,
                s.stage_frac,
                &K_METER,
                K_FAINT,
            );
            cx += 14;
        }

        let right = x + w - 2;
        let mut slot = (cx + 2).max(right - 62);
        let mut stat = |at: i32, label: &str, v: &str, col: Rgb| {
            if at + 8 > right {
                return;
            }
            let p = self.canvas.text(at, y + 2, label, K_MUTED, K_PANEL, 0);
            self.canvas
                .text_clip(p + 1, y + 2, right - p, v, col, K_PANEL, ATTR_BOLD);
        };
        let tok_str = if s.decode_tok_s > 0.0 {
            format!("{:.2}", s.decode_tok_s)
        } else if s.prefill_tok_s > 0.0 {
            format!("{:.0}", s.prefill_tok_s)
        } else {
            "—".into()
        };
        stat(
            slot,
            "tok/s",
            &tok_str,
            if s.decode_tok_s > 0.0 { K_CYAN } else { K_MUTED },
        );
        slot += 14;
        let blk_str = if s.ms_per_block > 0.0 {
            format!("{:.1}", s.ms_per_block)
        } else {
            "—".into()
        };
        stat(slot, "ms/blk", &blk_str, K_VIOLET);
        slot += 14;
        let acc_str = if s.drafted > 0 {
            format!("{:.1}%", 100.0 * (s.accepted as f64) / (s.drafted as f64))
        } else {
            "—".into()
        };
        stat(slot, "accept", &acc_str, K_GREEN);
        slot += 15;
        let ctx_str = if s.kv_capacity > 0 {
            format!("{}/{}", commas(s.pos), commas(s.kv_capacity))
        } else {
            commas(s.pos)
        };
        stat(slot, "ctx", &ctx_str, K_AMBER);
    }

    fn panel_device(&mut self, x: i32, y: i32, w: i32, h: i32, i: usize) {
        let d = self.probe.info(i).clone();
        let v = self.dsamp.get(i).copied().unwrap_or_default();
        draw_box(
            &mut self.canvas,
            x,
            y,
            w,
            h,
            &format!("GPU{i} {}", d.name),
            K_CYAN,
            &d.arch,
        );
        let ix = x + 2;
        let iw = w - 4;
        if iw < 14 {
            return;
        }
        let gw = (iw / 4).clamp(6, 16);
        let mut hist = Vec::new();
        if i < self.g_busy.len() {
            self.g_busy[i].tail((gw as usize) * 2, &mut hist);
        }
        graph(&mut self.canvas, ix, y + 1, gw, 2, &hist, 100.0, &K_METER);

        let rx = x + w - 2;
        let lx = ix + gw + 1;
        let bx = lx + 5;
        let bw = (rx - bx - 12).max(4);
        self.canvas.text(lx, y + 1, "busy", K_MUTED, K_PANEL, 0);
        if v.busy >= 0.0 {
            hbar(
                &mut self.canvas,
                bx,
                y + 1,
                bw,
                v.busy / 100.0,
                &K_METER,
                K_FAINT,
            );
            self.canvas.text_clip(
                bx + bw + 1,
                y + 1,
                rx - bx - bw - 1,
                &format!("{:3.0}%", v.busy),
                K_TEXT,
                K_PANEL,
                ATTR_BOLD,
            );
        } else {
            self.canvas.text_clip(
                bx,
                y + 1,
                rx - bx,
                "no amdgpu sysfs node",
                K_MUTED,
                K_PANEL,
                0,
            );
        }

        let used = v.vram_used_gib.max(0.0);
        let tot = if d.vram_total_gib > 0.0 {
            d.vram_total_gib
        } else {
            1.0
        };
        const VRAM_COLS: [Rgb; 3] = [K_GREEN, K_AMBER, K_RED];
        self.canvas.text(lx, y + 2, "vram", K_MUTED, K_PANEL, 0);
        hbar(
            &mut self.canvas,
            bx,
            y + 2,
            bw,
            used / tot,
            &VRAM_COLS,
            K_FAINT,
        );
        self.canvas.text_clip(
            bx + bw + 1,
            y + 2,
            rx - bx - bw - 1,
            &format!("{used:.1}/{:.0}", d.vram_total_gib),
            K_TEXT,
            K_PANEL,
            0,
        );

        let mut parts = Vec::new();
        if v.sclk_mhz > 0.0 {
            parts.push(format!("{:.0} MHz", v.sclk_mhz));
        }
        if v.temp_c > 0.0 {
            parts.push(format!("{:.0} °C", v.temp_c));
        }
        if v.power_w > 0.0 {
            parts.push(format!("{:.0} W", v.power_w));
        }
        if h >= 5 {
            self.canvas
                .text_clip(ix, y + h - 2, iw, &parts.join("  ·  "), K_MUTED, K_PANEL, 0);
        }
    }

    fn panel_host(&mut self, x: i32, y: i32, w: i32, h: i32) {
        draw_box(&mut self.canvas, x, y, w, h, "Host", K_AMBER, "");
        let ix = x + 2;
        let iw = w - 4;
        if iw < 10 {
            return;
        }
        let hs = self.probe.host();
        let bw = (iw - 20).max(4);
        let tot = if hs.mem_total_gib > 0.0 {
            hs.mem_total_gib
        } else {
            1.0
        };
        const POOL_COLS: [Rgb; 3] = [K_AMBER, K_AMBER, K_RED];
        self.canvas.text(ix, y + 1, "pool", K_MUTED, K_PANEL, 0);
        hbar(
            &mut self.canvas,
            ix + 5,
            y + 1,
            bw,
            self.snap.pool_gib / tot,
            &POOL_COLS,
            K_FAINT,
        );
        self.canvas.text_clip(
            ix + 6 + bw,
            y + 1,
            iw - bw - 6,
            &format!("{:.1} GiB", self.snap.pool_gib),
            K_TEXT,
            K_PANEL,
            0,
        );

        const RSS_COLS: [Rgb; 3] = [K_GREEN, K_AMBER, K_RED];
        self.canvas.text(ix, y + 2, "rss ", K_MUTED, K_PANEL, 0);
        hbar(
            &mut self.canvas,
            ix + 5,
            y + 2,
            bw,
            hs.rss_gib / tot,
            &RSS_COLS,
            K_FAINT,
        );
        self.canvas.text_clip(
            ix + 6 + bw,
            y + 2,
            iw - bw - 6,
            &format!("{:.1} GiB", hs.rss_gib),
            K_TEXT,
            K_PANEL,
            0,
        );

        self.canvas.text_clip(
            ix,
            y + 3,
            iw,
            &format!(
                "{:.1} of {:.0} GiB free  ·  peak {:.1}",
                hs.mem_avail_gib, hs.mem_total_gib, hs.rss_peak_gib
            ),
            K_MUTED,
            K_PANEL,
            0,
        );
    }

    fn panel_speed(&mut self, x: i32, y: i32, w: i32, h: i32) {
        let s = &self.snap;
        let dec = s.decode_tok_s > 0.0 || s.stage == Stage::Decode;
        let peak = self.g_tok.max().max(0.001);
        let right = if dec {
            format!("peak {peak:.2} tok/s")
        } else {
            String::new()
        };
        draw_box(
            &mut self.canvas,
            x,
            y,
            w,
            h,
            if dec { "Decode" } else { "Throughput" },
            K_CYAN,
            &right,
        );
        let ix = x + 2;
        let iw = w - 4;
        let gh = h - 4;
        if iw < 10 || gh < 1 {
            return;
        }
        let mut hist = Vec::new();
        self.g_tok.tail((iw as usize) * 2, &mut hist);
        graph(&mut self.canvas, ix, y + 1, iw, gh, &hist, 0.0, &K_METER);

        let ly = y + 1 + gh;
        let mut cx = self.canvas.text(ix, ly, "now ", K_MUTED, K_PANEL, 0);
        let tok_txt = if s.decode_tok_s > 0.0 {
            format!("{:.2} tok/s", s.decode_tok_s)
        } else {
            "—".into()
        };
        cx = self
            .canvas
            .text(cx, ly, &tok_txt, K_CYAN, K_PANEL, ATTR_BOLD);
        cx = self
            .canvas
            .text(cx + 2, ly, "block ", K_MUTED, K_PANEL, 0);
        let blk_txt = if s.ms_per_block > 0.0 {
            format!("{:.1} ms", s.ms_per_block)
        } else {
            "—".into()
        };
        cx = self
            .canvas
            .text(cx, ly, &blk_txt, K_VIOLET, K_PANEL, ATTR_BOLD);
        if s.prefill_tok_s > 0.0 {
            cx = self
                .canvas
                .text(cx + 2, ly, "prefill ", K_MUTED, K_PANEL, 0);
            self.canvas.text_clip(
                cx,
                ly,
                x + w - 2 - cx,
                &format!("{:.0} tok/s", s.prefill_tok_s),
                K_AMBER,
                K_PANEL,
                0,
            );
        }
        let tgt = if s.target > 0 {
            commas(s.target)
        } else {
            "∞".into()
        };
        self.canvas.text_clip(
            ix,
            ly + 1,
            iw,
            &format!(
                "{} generated of {}  ·  {} prompt",
                commas(s.generated),
                tgt,
                commas(s.prompt_tokens)
            ),
            K_MUTED,
            K_PANEL,
            0,
        );
    }

    fn panel_spec(&mut self, x: i32, y: i32, w: i32, h: i32) {
        let s = &self.snap;
        let acc = if s.drafted > 0 {
            (s.accepted as f64) / (s.drafted as f64)
        } else {
            0.0
        };
        let right = if s.spec_width > 0 {
            format!("block {}", s.spec_width)
        } else {
            "off".into()
        };
        draw_box(&mut self.canvas, x, y, w, h, "Speculation", K_GREEN, &right);
        let ix = x + 2;
        let iw = w - 4;
        if iw < 12 {
            return;
        }
        if s.spec_width == 0 {
            self.canvas.text(
                ix,
                y + 2,
                "draft disabled — every token is a full forward pass",
                K_MUTED,
                K_PANEL,
                0,
            );
            return;
        }
        let bw = (iw - 16).max(6);
        let n = (s.pos_valid as i32).min((h - 4).max(0)) as usize;
        const ACC_COLS: [Rgb; 3] = [K_RED, K_AMBER, K_GREEN];
        for j in 0..n {
            let py = y + 1 + j as i32;
            self.canvas
                .text(ix, py, &format!("pos {j}"), K_MUTED, K_PANEL, 0);
            hbar(
                &mut self.canvas,
                ix + 6,
                py,
                bw,
                s.pos_rate[j],
                &ACC_COLS,
                K_FAINT,
            );
            self.canvas.text(
                ix + 7 + bw,
                py,
                &format!("{:3.0}%", 100.0 * s.pos_rate[j]),
                K_TEXT,
                K_PANEL,
                0,
            );
        }
        let blk_avg = if s.blocks > 0 {
            ((s.accepted + s.blocks) as f64) / (s.blocks as f64)
        } else {
            0.0
        };
        self.canvas.text_clip(
            ix,
            y + h - 2,
            iw,
            &format!(
                "{} blocks  ·  {} drafted  ·  {} accepted ({:.1}%, {:.2} a block)",
                commas(s.blocks),
                commas(s.drafted),
                commas(s.accepted),
                100.0 * acc,
                blk_avg
            ),
            K_MUTED,
            K_PANEL,
            0,
        );
    }

    fn panel_tab(&mut self, x: i32, y: i32, w: i32, h: i32) {
        const NAMES: [&str; 4] = ["Experts", "Layers", "Timing", "Link"];
        let ix = x + 2;
        let iw = w - 4;
        let ih = h - 2;
        draw_box(&mut self.canvas, x, y, w, h, "", K_CYAN, "");

        let mut tx = x + 2;
        for (i, &name) in NAMES.iter().enumerate() {
            let on = i == self.tab;
            self.canvas.put(tx, y, ' ', K_FRAME, K_PANEL, 0);
            tx += 1;
            let fg = if on { K_BG } else { K_MUTED };
            let bg = if on { K_CYAN } else { K_PANEL };
            tx = self
                .canvas
                .text(tx, y, &format!("{}", i + 1), fg, bg, ATTR_BOLD);
            self.canvas.put(tx, y, ' ', fg, bg, 0);
            tx += 1;
            tx = self
                .canvas
                .text(tx, y, name, fg, bg, if on { ATTR_BOLD } else { 0 });
            self.canvas.put(tx, y, ' ', K_FRAME, bg, 0);
            tx += 1;
        }
        if iw < 12 || ih < 2 {
            return;
        }

        let s = &self.snap;
        match self.tab {
            0 => {
                if s.tier.is_empty() || s.n_layer == 0 {
                    self.canvas.text(
                        ix,
                        y + 1,
                        "placement has not reported a plane yet",
                        K_MUTED,
                        K_PANEL,
                        0,
                    );
                    return;
                }
                let shown = heatplane(
                    &mut self.canvas,
                    ix,
                    y + 1,
                    iw,
                    ih - 1,
                    &s.heat,
                    &s.tier,
                    s.n_layer as i32,
                    s.n_expert as i32,
                );
                let clipped = shown < s.n_layer as i32;
                let ly = y + ih;
                let mut cx = self.canvas.text(ix, ly, "layer 0", K_MUTED, K_PANEL, 0);
                cx = self.canvas.text(cx + 1, ly, "→", K_FAINT, K_PANEL, 0);
                cx = self.canvas.text(
                    cx + 1,
                    ly,
                    &format!("{}", if shown > 0 { shown - 1 } else { 0 }),
                    if clipped { K_AMBER } else { K_MUTED },
                    K_PANEL,
                    0,
                );
                cx += 3;
                for (r, lbl) in [
                    (&K_VRAM_RAMP, " vram  "),
                    (&K_POOL_RAMP, " host ram  "),
                    (&K_SSD_RAMP, " ssd"),
                ] {
                    for step in 0..3 {
                        cx = self.canvas.text(
                            cx,
                            ly,
                            "█",
                            ramp(r, 0.15 + 0.425 * (step as f64)),
                            K_PANEL,
                            0,
                        );
                    }
                    cx = self.canvas.text(cx, ly, lbl, K_MUTED, K_PANEL, 0);
                }
                let note = if clipped {
                    format!(
                        "{shown} of {} layers fit; a taller or wider terminal shows the rest",
                        s.n_layer
                    )
                } else if s.heat.is_empty() {
                    "static placement: no heat plane, so only the tier is shown".into()
                } else {
                    "brightness is how often the router picked it".into()
                };
                self.canvas.text_clip(
                    cx + 3,
                    ly,
                    x + w - 2 - cx - 3,
                    &note,
                    if clipped { K_AMBER } else { K_FAINT },
                    K_PANEL,
                    0,
                );
            }
            1 => {
                if s.resident_per_layer.is_empty() {
                    self.canvas.text(
                        ix,
                        y + 1,
                        "placement has not reported a per-layer census",
                        K_MUTED,
                        K_PANEL,
                        0,
                    );
                    return;
                }
                let l_cnt = s.resident_per_layer.len() as i32;
                self.canvas.text_clip(
                    ix,
                    y + 1,
                    iw,
                    &format!(
                        "experts resident in VRAM, per layer  ·  {l_cnt} layers  ·  {} experts each",
                        s.n_expert
                    ),
                    K_FAINT,
                    K_PANEL,
                    0,
                );
                let cols = ih - 1;
                if cols < 1 {
                    return;
                }
                let per = (l_cnt + cols - 1) / cols.max(1);
                let colw = iw / per.max(1);
                const RES_COLS: [Rgb; 3] = [K_RED, K_AMBER, K_GREEN];
                for i in 0..l_cnt {
                    let c = i / cols;
                    let r = i % cols;
                    let px = ix + c * colw;
                    let py = y + 2 + r;
                    if colw < 24 || px + colw > x + w - 2 {
                        break;
                    }
                    let cnt = s.resident_per_layer[i as usize];
                    let f = if s.n_expert > 0 {
                        ((cnt as f64) / (s.n_expert as f64)).clamp(0.0, 1.0)
                    } else {
                        0.0
                    };
                    self.canvas
                        .text(px, py, &format!("L{i:<2}"), K_FAINT, K_PANEL, 0);
                    hbar(
                        &mut self.canvas,
                        px + 4,
                        py,
                        colw - 17,
                        f,
                        &RES_COLS,
                        K_FAINT,
                    );
                    self.canvas.text_clip(
                        px + colw - 12,
                        py,
                        10,
                        &format!("{cnt:4} {:3.0}%", 100.0 * f),
                        K_MUTED,
                        K_PANEL,
                        0,
                    );
                }
            }
            2 => {
                if s.phases.is_empty() {
                    self.canvas.text(
                        ix,
                        y + 1,
                        "phase timing needs AFF_PROFILE=1",
                        K_MUTED,
                        K_PANEL,
                        0,
                    );
                    return;
                }
                let mut tot: f64 = s.phases.iter().map(|p| p.ms).sum();
                if tot <= 0.0 {
                    tot = 1.0;
                }
                self.canvas.text(ix, y + 1, "phase", K_FAINT, K_PANEL, 0);
                self.canvas
                    .text(ix + 20, y + 1, "ms/token", K_FAINT, K_PANEL, 0);
                self.canvas
                    .text(ix + 32, y + 1, "share", K_FAINT, K_PANEL, 0);
                self.canvas
                    .text(ix + iw - 10, y + 1, "of it wait", K_FAINT, K_PANEL, 0);
                let rows = s.phases.len().min((ih - 2).max(0) as usize);
                const SH_COLS: [Rgb; 3] = [K_CYAN, K_VIOLET, K_AMBER];
                for i in 0..rows {
                    let p = &s.phases[i];
                    let py = y + 2 + i as i32;
                    self.canvas
                        .text_clip(ix, py, 18, &p.name, K_TEXT, K_PANEL, 0);
                    self.canvas
                        .text(ix + 20, py, &format!("{:8.3}", p.ms), K_CYAN, K_PANEL, 0);
                    hbar(
                        &mut self.canvas,
                        ix + 32,
                        py,
                        (iw - 46).max(4),
                        p.ms / tot,
                        &SH_COLS,
                        K_FAINT,
                    );
                    self.canvas.text(
                        ix + iw - 10,
                        py,
                        &format!("{:6.0}%", 100.0 * p.wait_frac),
                        if p.wait_frac > 0.5 { K_AMBER } else { K_MUTED },
                        K_PANEL,
                        0,
                    );
                }
            }
            _ => {
                let cx0 = self
                    .canvas
                    .text(ix, y + 1, "mover traffic", K_TEXT, K_PANEL, ATTR_BOLD);
                let cx0 = self.canvas.text(
                    cx0,
                    y + 1,
                    "  PCIe bytes/s, VRAM ⇄ host RAM",
                    K_FAINT,
                    K_PANEL,
                    0,
                );
                let peak = format!("full scale {}", rate_bytes(self.g_link.max() as f64));
                if (peak.len() as i32) + cx0 + 2 < ix + iw {
                    self.canvas.text(
                        ix + iw - (peak.len() as i32),
                        y + 1,
                        &peak,
                        K_MUTED,
                        K_PANEL,
                        0,
                    );
                }
                let gh = (ih - 6).max(2);
                let mut hist = Vec::new();
                self.g_link.tail((iw as usize) * 2, &mut hist);
                graph(&mut self.canvas, ix, y + 2, iw, gh, &hist, 0.0, &K_HOT);
                let mut ly = y + 2 + gh;
                let cx1 = self.canvas.text(
                    ix,
                    ly,
                    &format!(
                        "now {}  ·  peak {}",
                        rate_bytes(self.g_link.last() as f64),
                        rate_bytes(self.g_link.max() as f64)
                    ),
                    K_TEXT,
                    K_PANEL,
                    0,
                );
                self.canvas.text_clip(
                    cx1 + 2,
                    ly,
                    ix + iw - cx1 - 2,
                    "·  excludes the hybrid tier, which the GEMM reads in place",
                    K_FAINT,
                    K_PANEL,
                    0,
                );
                ly += 1;
                self.canvas.text_clip(
                    ix,
                    ly,
                    iw,
                    &format!(
                        "placement  {} promotions  ·  {} demotions  ·  {} readmits  ·  {:.2} GiB h2d / {:.2} GiB d2h",
                        commas(s.promotions),
                        commas(s.demotions),
                        commas(s.readmits),
                        (s.h2d_bytes as f64) / 1_073_741_824.0,
                        (s.d2h_bytes as f64) / 1_073_741_824.0
                    ),
                    K_MUTED,
                    K_PANEL,
                    0,
                );
                ly += 1;
                let rf = if s.experts_total > 0 {
                    (s.resident as f64) / (s.experts_total as f64)
                } else {
                    0.0
                };
                let mut cx = self.canvas.text(ix, ly, "resident ", K_MUTED, K_PANEL, 0);
                const RES_COLS: [Rgb; 3] = [K_RED, K_AMBER, K_GREEN];
                let bw = (iw / 3).max(6);
                hbar(&mut self.canvas, cx, ly, bw, rf, &RES_COLS, K_FAINT);
                cx += bw + 1;
                let mut res = format!(
                    "{} / {} experts ({:.1}%)",
                    commas(s.resident),
                    commas(s.experts_total),
                    100.0 * rf
                );
                if s.ssd_staged > 0 {
                    res.push_str(&format!("  ·  {} ssd reads", commas(s.ssd_staged)));
                }
                self.canvas
                    .text_clip(cx, ly, x + w - 2 - cx, &res, K_TEXT, K_PANEL, 0);
            }
        }
    }

    fn panel_console(&mut self, x: i32, y: i32, w: i32, h: i32) {
        if h < 3 {
            return;
        }
        draw_box(&mut self.canvas, x, y, w, h, "Console", K_VIOLET, "");
        let ix = x + 2;
        let iw = w - 4;
        let ih = h - 2;
        if iw < 8 || ih < 1 {
            return;
        }
        let mut rows: Vec<(Rgb, String)> = Vec::new();
        for line in self.log_buf.iter().rev() {
            if rows.len() >= ih as usize {
                break;
            }
            let mut wrapped = Vec::new();
            let mut cur = String::new();
            let mut col = 0i32;
            for ch in line.s.chars() {
                let cw = crate::term::char_width(ch) as i32;
                if col + cw > iw {
                    wrapped.push(std::mem::take(&mut cur));
                    col = 0;
                }
                cur.push(ch);
                col += cw;
            }
            wrapped.push(cur);
            let col_rgb = level_colour(line.lvl);
            for wline in wrapped.into_iter().rev() {
                if rows.len() >= ih as usize {
                    break;
                }
                rows.push((col_rgb, wline));
            }
        }
        for (i, (col, text)) in rows.iter().enumerate() {
            let py = y + ih - (i as i32);
            if py <= y {
                break;
            }
            self.canvas.text_clip(ix, py, iw, text, *col, K_PANEL, 0);
        }
    }

    fn panel_footer(&mut self, y: i32, w: i32) {
        self.canvas.fill(0, y, w, 1, ' ', K_MUTED, K_BG);
        let mut cx = 1;
        for (k, what) in [
            (" 1-4 ", "pane"),
            (" tab ", "next"),
            (" q ", "stop after this block"),
        ] {
            cx = self.canvas.text(cx, y, k, K_BG, K_CYAN, ATTR_BOLD);
            cx = self.canvas.text(cx, y, " ", K_MUTED, K_BG, 0);
            cx = self.canvas.text(cx, y, what, K_MUTED, K_BG, 0);
            cx += 2;
        }
    }
}

pub struct Dashboard {
    bus: Arc<Bus>,
    pending: Mutex<Vec<DeviceInfo>>,
    running: AtomicBool,
    stop: Arc<AtomicBool>,
    quit: Arc<AtomicBool>,
    handle: Mutex<Option<JoinHandle<()>>>,
    replay: Arc<Mutex<Vec<ConsoleLine>>>,
}

impl Default for Dashboard {
    fn default() -> Self {
        Self::new()
    }
}

impl Dashboard {
    pub fn new() -> Self {
        Self {
            bus: Arc::new(Bus::new()),
            pending: Mutex::new(Vec::new()),
            running: AtomicBool::new(false),
            stop: Arc::new(AtomicBool::new(false)),
            quit: Arc::new(AtomicBool::new(false)),
            handle: Mutex::new(None),
            replay: Arc::new(Mutex::new(Vec::new())),
        }
    }

    pub fn global() -> &'static Dashboard {
        static DASH: OnceLock<Dashboard> = OnceLock::new();
        DASH.get_or_init(Dashboard::new)
    }

    pub fn add_device(&self, d: DeviceInfo) {
        if let Ok(mut p) = self.pending.lock() {
            p.push(d);
        }
    }

    pub fn running(&self) -> bool {
        self.running.load(Ordering::Relaxed)
    }

    pub fn bus(&self) -> &Bus {
        &self.bus
    }

    pub fn stage(&self, s: Stage, detail: &str, frac: f64) {
        self.bus.publish_sync(|w| {
            w.stage = s;
            w.detail.clear();
            w.detail.push_str(detail);
            w.stage_frac = frac;
        });
    }

    pub fn quit_requested(&self) -> bool {
        self.quit.load(Ordering::Relaxed) || Terminal::quit_requested()
    }

    pub fn start(&self, mode: UiMode) -> bool {
        if self.running.load(Ordering::Acquire) {
            return true;
        }
        if mode == UiMode::Plain || !Terminal::is_tty() {
            return false;
        }
        let mut term = Terminal::new();
        if !term.enter() {
            return false;
        }

        let mut probe = Probe::new();
        if let Ok(p) = self.pending.lock() {
            for d in p.iter() {
                probe.add_device(d.clone());
            }
        }
        let g_busy = (0..probe.devices()).map(|_| Ring::new(512)).collect();
        let mut canvas = Canvas::new();
        canvas.set_truecolor(Terminal::truecolor());

        self.stop.store(false, Ordering::Release);
        self.quit.store(false, Ordering::Release);
        let log_rx = install_channel_sink();
        set_teardown(Some(|| Dashboard::global().stop()));
        self.running.store(true, Ordering::Release);

        let bus = Arc::clone(&self.bus);
        let stop = Arc::clone(&self.stop);
        let quit = Arc::clone(&self.quit);
        let replay = Arc::clone(&self.replay);

        let jh = thread::Builder::new()
            .name("aff-ui".into())
            .spawn(move || {
                let mut st = RenderState {
                    term,
                    canvas,
                    probe,
                    dsamp: Vec::new(),
                    log_buf: VecDeque::new(),
                    token_open: false,
                    snap: Snapshot::default(),
                    snap_seq: 0,
                    t0: Instant::now(),
                    g_tok: Ring::new(512),
                    g_block: Ring::new(512),
                    g_link: Ring::new(512),
                    g_busy,
                    last_link_bytes: 0,
                    last_link_t: 0.0,
                    tab: 0,
                    frame: String::new(),
                    quit,
                };
                let probe_period = Duration::from_millis(20);
                let frame_every = Duration::from_millis(100);
                let mut next_frame = Instant::now();

                while !stop.load(Ordering::Acquire) {
                    st.probe.tick();
                    thread::sleep(probe_period);
                    let now = Instant::now();
                    if now < next_frame {
                        continue;
                    }
                    next_frame += frame_every;
                    if next_frame < now {
                        next_frame = now + frame_every;
                    }

                    for _ in 0..32 {
                        let Some(k) = st.term.read_key() else {
                            break;
                        };
                        match k {
                            b'q' | b'Q' => st.quit.store(true, Ordering::Relaxed),
                            b'1'..=b'4' => st.tab = (k - b'1') as usize,
                            b'\t' => st.tab = (st.tab + 1) % 4,
                            _ => {}
                        }
                    }
                    if st.term.take_resize() {
                        st.canvas.invalidate();
                    }

                    st.probe.roll(&mut st.dsamp);
                    for (i, ds) in st.dsamp.iter().enumerate() {
                        if i < st.g_busy.len() {
                            st.g_busy[i].push(if ds.busy > 0.0 { ds.busy as f32 } else { 0.0 });
                        }
                    }

                    let changed = bus.read(&mut st.snap, &mut st.snap_seq);
                    let up = st.t0.elapsed().as_secs_f64();
                    if changed {
                        st.g_tok.push(st.snap.decode_tok_s as f32);
                        st.g_block.push(st.snap.ms_per_block as f32);
                    }
                    if up > st.last_link_t + 0.2 {
                        let b = st.snap.h2d_bytes + st.snap.d2h_bytes;
                        let dt = up - st.last_link_t;
                        if st.last_link_bytes > 0 && b >= st.last_link_bytes {
                            st.g_link
                                .push(((b - st.last_link_bytes) as f64 / dt) as f32);
                        } else if st.last_link_bytes > 0 {
                            st.g_link.push(0.0);
                        }
                        st.last_link_bytes = b;
                        st.last_link_t = up;
                    }

                    st.drain_logs(&log_rx);
                    st.render(up);
                    st.canvas.flush(&mut st.frame);
                    if !st.frame.is_empty() {
                        let mut stdout = std::io::stdout().lock();
                        let _ = stdout.write_all(st.frame.as_bytes());
                        let _ = stdout.flush();
                    }
                }
                st.drain_logs(&log_rx);
                st.term.leave();
                if let Ok(mut rep) = replay.lock() {
                    rep.extend(st.log_buf.drain(..));
                }
            })
            .ok();

        if let Ok(mut h) = self.handle.lock() {
            *h = jh;
        }
        true
    }

    pub fn stop(&self) {
        if !self.running.swap(false, Ordering::AcqRel) {
            return;
        }
        clear_channel_sink();
        set_teardown(None);
        self.stop.store(true, Ordering::Release);
        if let Ok(mut h) = self.handle.lock() {
            if let Some(jh) = h.take() {
                let _ = jh.join();
            }
        }
        if let Ok(mut rep) = self.replay.lock() {
            let mut stdout = std::io::stdout().lock();
            let mut stderr = std::io::stderr().lock();
            for line in rep.drain(..) {
                if line.lvl == Level::Token {
                    continue;
                }
                if line.lvl == Level::Info {
                    let _ = writeln!(stdout, "{}", line.s);
                } else {
                    let _ = writeln!(stderr, "{}", line.s);
                }
            }
            let _ = stdout.flush();
            let _ = stderr.flush();
        }
    }
}

impl Drop for Dashboard {
    fn drop(&mut self) {
        self.stop();
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn canvas_diff_flush_and_mode_parse() {
        assert_eq!(parse_ui_mode("auto").unwrap(), UiMode::Auto);
        assert_eq!(parse_ui_mode("dashboard").unwrap(), UiMode::Dash);
        assert_eq!(parse_ui_mode("off").unwrap(), UiMode::Plain);
        assert!(parse_ui_mode("bad").is_err());

        let mut c = Canvas::new();
        c.resize(20, 4);
        c.clear(K_BG);
        draw_box(&mut c, 0, 0, 20, 4, "TEST", K_CYAN, "00:00:01");
        let mut out = String::new();
        c.flush(&mut out);
        assert!(out.contains("TEST"));
        assert!(out.contains("00:00:01"));
        // Unchanged second flush emits only SGR reset.
        c.flush(&mut out);
        assert_eq!(out, "\x1b[0m");
    }
}
