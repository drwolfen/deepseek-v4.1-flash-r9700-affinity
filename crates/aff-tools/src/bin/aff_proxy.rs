//! Zero-dependency multithreaded TCP proxy replacing `r9v-proxy-8080.py`.

use std::io::{self, ErrorKind, Read, Write};
use std::net::{Shutdown, TcpListener, TcpStream};
use std::sync::Arc;
use std::thread;

const DEFAULT_LISTEN: &str = "0.0.0.0:8080";
const DEFAULT_TARGET: &str = "127.0.0.1:8000";
const USAGE: &str = "usage: aff-proxy [--listen <host:port>] [--target <host:port>]";
const COPY_BUF_BYTES: usize = 65536;

#[derive(Debug, PartialEq, Eq)]
struct ProxyConfig {
    listen: String,
    target: String,
}

enum ParseOutcome {
    Run(ProxyConfig),
    Help,
}

fn parse_args<I, S>(args: I) -> Result<ParseOutcome, String>
where
    I: IntoIterator<Item = S>,
    S: AsRef<str>,
{
    let mut listen = DEFAULT_LISTEN.to_owned();
    let mut target = DEFAULT_TARGET.to_owned();
    let mut it = args.into_iter();
    while let Some(arg) = it.next() {
        let a = arg.as_ref();
        match a {
            "-h" | "--help" => return Ok(ParseOutcome::Help),
            "--listen" => {
                let Some(val) = it.next() else {
                    return Err("--listen requires a <host:port> argument".into());
                };
                listen = val.as_ref().to_owned();
            }
            "--target" => {
                let Some(val) = it.next() else {
                    return Err("--target requires a <host:port> argument".into());
                };
                target = val.as_ref().to_owned();
            }
            _ if a.starts_with("--listen=") => {
                listen = a["--listen=".len()..].to_owned();
            }
            _ if a.starts_with("--target=") => {
                target = a["--target=".len()..].to_owned();
            }
            _ => return Err(format!("unknown argument: {a}")),
        }
    }
    Ok(ParseOutcome::Run(ProxyConfig { listen, target }))
}

fn copy_half(mut reader: TcpStream, mut writer: TcpStream) {
    let mut buf = [0u8; COPY_BUF_BYTES];
    loop {
        match reader.read(&mut buf) {
            Ok(0) => {
                let _ = writer.shutdown(Shutdown::Write);
                break;
            }
            Ok(n) => {
                if writer.write_all(&buf[..n]).is_err() {
                    let _ = reader.shutdown(Shutdown::Read);
                    let _ = writer.shutdown(Shutdown::Write);
                    break;
                }
            }
            Err(ref e) if e.kind() == ErrorKind::Interrupted => continue,
            Err(_) => {
                let _ = writer.shutdown(Shutdown::Write);
                break;
            }
        }
    }
}

fn proxy_connection(client: TcpStream, target: &str) {
    let _ = client.set_nodelay(true);
    let Ok(upstream) = TcpStream::connect(target) else {
        let _ = client.shutdown(Shutdown::Both);
        return;
    };
    let _ = upstream.set_nodelay(true);

    let (Ok(client_rx), Ok(upstream_rx)) = (client.try_clone(), upstream.try_clone()) else {
        let _ = client.shutdown(Shutdown::Both);
        let _ = upstream.shutdown(Shutdown::Both);
        return;
    };

    let c2u = thread::spawn(move || copy_half(client_rx, upstream));
    copy_half(upstream_rx, client);
    let _ = c2u.join();
}

fn run_proxy(cfg: ProxyConfig) -> io::Result<()> {
    // `TcpListener::bind` enables `SO_REUSEADDR` on Unix.
    let listener = TcpListener::bind(&cfg.listen)?;
    let target: Arc<str> = Arc::from(cfg.target.as_str());
    println!("Proxy {} -> {} running", cfg.listen, target);
    for conn in listener.incoming() {
        match conn {
            Ok(client) => {
                let t = Arc::clone(&target);
                thread::spawn(move || proxy_connection(client, &t));
            }
            Err(ref e) if e.kind() == ErrorKind::Interrupted => continue,
            Err(e) => return Err(e),
        }
    }
    Ok(())
}

fn main() {
    let cfg = match parse_args(std::env::args().skip(1)) {
        Ok(ParseOutcome::Help) => {
            println!("{USAGE}");
            std::process::exit(0);
        }
        Ok(ParseOutcome::Run(cfg)) => cfg,
        Err(msg) => {
            eprintln!("error: {msg}\n{USAGE}");
            std::process::exit(2);
        }
    };
    if let Err(e) = run_proxy(cfg) {
        eprintln!("aff-proxy error: {e}");
        std::process::exit(1);
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn parse_args_defaults_and_overrides() {
        match parse_args(std::iter::empty::<&str>()).unwrap() {
            ParseOutcome::Run(cfg) => assert_eq!(
                cfg,
                ProxyConfig {
                    listen: "0.0.0.0:8080".into(),
                    target: "127.0.0.1:8000".into(),
                }
            ),
            ParseOutcome::Help => panic!("unexpected help"),
        }
        match parse_args(["--listen", "127.0.0.1:9000", "--target=127.0.0.1:9001"]).unwrap() {
            ParseOutcome::Run(cfg) => assert_eq!(
                cfg,
                ProxyConfig {
                    listen: "127.0.0.1:9000".into(),
                    target: "127.0.0.1:9001".into(),
                }
            ),
            ParseOutcome::Help => panic!("unexpected help"),
        }
        assert!(matches!(parse_args(["--help"]).unwrap(), ParseOutcome::Help));
        assert!(parse_args(["--bogus"]).is_err());
        assert!(parse_args(["--listen"]).is_err());
    }

    #[test]
    fn bidirectional_tcp_roundtrip_and_eof_propagation() {
        // Upstream waits for half-close EOF via `read_to_end` before replying,
        // proving `Shutdown::Write` propagates cleanly across the proxy.
        let upstream_listener = TcpListener::bind("127.0.0.1:0").unwrap();
        let upstream_addr = upstream_listener.local_addr().unwrap().to_string();
        let upstream_jh = thread::spawn(move || {
            let (mut sock, _) = upstream_listener.accept().unwrap();
            let mut req = Vec::new();
            sock.read_to_end(&mut req).unwrap();
            let mut resp = b"ECHO:".to_vec();
            resp.extend_from_slice(&req);
            sock.write_all(&resp).unwrap();
            let _ = sock.shutdown(Shutdown::Write);
        });

        let proxy_listener = TcpListener::bind("127.0.0.1:0").unwrap();
        let proxy_addr = proxy_listener.local_addr().unwrap();
        let target_clone = upstream_addr.clone();
        let proxy_jh = thread::spawn(move || {
            let (client, _) = proxy_listener.accept().unwrap();
            proxy_connection(client, &target_clone);
        });

        let mut client = TcpStream::connect(proxy_addr).unwrap();
        client.set_nodelay(true).unwrap();
        client.write_all(b"hello-").unwrap();
        client.write_all(b"proxy").unwrap();
        client.shutdown(Shutdown::Write).unwrap();

        let mut resp = Vec::new();
        client.read_to_end(&mut resp).unwrap();
        assert_eq!(resp, b"ECHO:hello-proxy");

        upstream_jh.join().unwrap();
        proxy_jh.join().unwrap();
    }

    #[test]
    fn bidirectional_interactive_frames_before_eof() {
        let upstream_listener = TcpListener::bind("127.0.0.1:0").unwrap();
        let upstream_addr = upstream_listener.local_addr().unwrap().to_string();
        let upstream_jh = thread::spawn(move || {
            let (mut sock, _) = upstream_listener.accept().unwrap();
            sock.set_nodelay(true).unwrap();
            let mut buf = [0u8; 16];
            for expected in [b"ping1", b"ping2"] {
                sock.read_exact(&mut buf[..5]).unwrap();
                assert_eq!(&buf[..5], expected);
                sock.write_all(b"pong!").unwrap();
            }
            let mut tail = [0u8; 8];
            assert_eq!(sock.read(&mut tail).unwrap(), 0);
            sock.write_all(b"bye").unwrap();
            let _ = sock.shutdown(Shutdown::Write);
        });

        let proxy_listener = TcpListener::bind("127.0.0.1:0").unwrap();
        let proxy_addr = proxy_listener.local_addr().unwrap();
        let proxy_jh = thread::spawn(move || {
            let (client, _) = proxy_listener.accept().unwrap();
            proxy_connection(client, &upstream_addr);
        });

        let mut client = TcpStream::connect(proxy_addr).unwrap();
        client.set_nodelay(true).unwrap();
        let mut buf = [0u8; 16];
        for msg in [b"ping1", b"ping2"] {
            client.write_all(msg).unwrap();
            client.read_exact(&mut buf[..5]).unwrap();
            assert_eq!(&buf[..5], b"pong!");
        }
        client.shutdown(Shutdown::Write).unwrap();
        let mut tail = Vec::new();
        client.read_to_end(&mut tail).unwrap();
        assert_eq!(tail, b"bye");

        upstream_jh.join().unwrap();
        proxy_jh.join().unwrap();
    }
}
