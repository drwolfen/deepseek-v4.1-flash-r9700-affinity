//! Buffered text routing-trace writer (`--route-trace`), matching `route_trace.cpp`.

use std::fs::File;
use std::io::{self, Write};
use std::path::Path;

const K_BUF: usize = 4 << 20; // 4 MiB

pub struct RouteTrace {
    file: Option<File>,
    buf: Vec<u8>,
    seq: u64,
}

impl Default for RouteTrace {
    fn default() -> Self {
        Self::new()
    }
}

impl RouteTrace {
    pub fn new() -> Self {
        Self {
            file: None,
            buf: Vec::new(),
            seq: 0,
        }
    }

    pub fn open<P: AsRef<Path>>(
        &mut self,
        path: P,
        n_layer: u32,
        n_expert: u32,
        k: u32,
    ) -> io::Result<()> {
        self.close()?;
        let f = File::create(path)?;
        self.file = Some(f);
        if self.buf.capacity() < K_BUF {
            self.buf.reserve(K_BUF - self.buf.capacity());
        }
        self.buf.clear();
        self.seq = 0;
        let hdr = format!("# aff-route-trace 1 layers={n_layer} experts={n_expert} k={k}\n");
        self.put(hdr.as_bytes());
        Ok(())
    }

    #[inline]
    pub fn on(&self) -> bool {
        self.file.is_some()
    }

    #[inline]
    pub fn records(&self) -> u64 {
        self.seq
    }

    pub fn resident(&mut self, layer: u32, experts: &[u32]) {
        if self.file.is_none() {
            return;
        }
        self.put(b"R ");
        self.putu(layer);
        for &e in experts {
            self.putu(e);
        }
        self.put(b"\n");
    }

    pub fn gate(&mut self, handle: u32, q: &[u32]) {
        if self.file.is_none() {
            return;
        }
        self.put(b"G ");
        self.putu(handle);
        for &v in q {
            self.putu(v);
        }
        self.put(b"\n");
    }

    pub fn dispatch(&mut self, tag: u8, layer: u32, nb_tok: u32, sel: &[u32], miss: &[u32]) {
        if self.file.is_none() {
            return;
        }
        let seq = self.seq;
        self.seq += 1;
        self.put(&[tag, b' ']);
        self.putu(seq as u32);
        self.putu(layer);
        self.putu(nb_tok);
        for &s in sel {
            self.putu(s);
        }
        self.put(b"| ");
        for &m in miss {
            self.putu(m);
        }
        self.put(b"\n");
    }

    pub fn flush(&mut self) -> io::Result<()> {
        if let Some(f) = self.file.as_mut() {
            if !self.buf.is_empty() {
                f.write_all(&self.buf)?;
                self.buf.clear();
            }
        }
        Ok(())
    }

    pub fn close(&mut self) -> io::Result<()> {
        if self.file.is_some() {
            let res = self.flush();
            self.file = None;
            return res;
        }
        Ok(())
    }

    fn put(&mut self, s: &[u8]) {
        let Some(f) = self.file.as_mut() else {
            return;
        };
        if self.buf.len() + s.len() > K_BUF {
            let _ = f.write_all(&self.buf);
            self.buf.clear();
        }
        if s.len() > K_BUF {
            let _ = f.write_all(s);
            return;
        }
        self.buf.extend_from_slice(s);
    }

    fn putu(&mut self, mut v: u32) {
        let mut t = [0u8; 12];
        let mut i = 0usize;
        loop {
            t[i] = b'0' + (v % 10) as u8;
            i += 1;
            v /= 10;
            if v == 0 {
                break;
            }
        }
        let mut out = [0u8; 13];
        let mut j = 0usize;
        while i > 0 {
            i -= 1;
            out[j] = t[i];
            j += 1;
        }
        out[j] = b' ';
        self.put(&out[..j + 1]);
    }
}

impl Drop for RouteTrace {
    fn drop(&mut self) {
        let _ = self.close();
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn route_trace_formats_lines() {
        let dir = std::env::temp_dir();
        let path = dir.join(format!("aff_rt_test_{}.txt", std::process::id()));
        let mut rt = RouteTrace::new();
        rt.open(&path, 43, 256, 6).unwrap();
        rt.resident(0, &[1, 2, 3]);
        rt.gate(7, &[1000, 500]);
        rt.dispatch(b'D', 0, 2, &[1, 2, 3, 4], &[9]);
        assert_eq!(rt.records(), 1);
        rt.close().unwrap();

        let text = std::fs::read_to_string(&path).unwrap();
        let _ = std::fs::remove_file(&path);
        assert_eq!(
            text,
            "# aff-route-trace 1 layers=43 experts=256 k=6\nR 0 1 2 3 \nG 7 1000 500 \nD 0 0 2 1 2 3 4 | 9 \n"
        );
    }
}
