//! Live on Hyprland uses a private socket and all physical outputs.

mod apps;
mod layout;
mod seat;
mod video;

use crate::{CLIENT_NAME, input, linux, proc};
use freefall_client_core::backend::{Backends, Input};
use freefall_client_core::protocol::{BrainEvent, Mode, Point, brain::Speaker};
use freefall_client_core::session::{Client, ClientConfig};
use freefall_client_core::transport::WsTransport;
use layout::{Compositor, err};
use serde_json::json;
use std::io::{BufRead, Read};
use std::process::{Child, Command, Stdio};
use std::sync::{
    Arc,
    atomic::{AtomicBool, Ordering},
    mpsc,
};
use std::time::{Duration, Instant};

struct Mic(Child, mpsc::Receiver<Vec<u8>>);
impl Drop for Mic {
    fn drop(&mut self) {
        let _ = self.0.kill();
        let _ = self.0.wait();
    }
}

fn microphone(source: Option<&str>) -> Result<Mic, String> {
    let (tx, rx) = mpsc::sync_channel(20);
    let mut command = Command::new("pw-record");
    if let Some(name) = source {
        command.arg(format!("--target={name}"));
    }
    let mut child = Mic(
        command
            .args([
                "--raw",
                "--rate=24000",
                "--channels=1",
                "--format=s16",
                "--latency=20ms",
                "-",
            ])
            .stdin(Stdio::null())
            .stdout(Stdio::piped())
            .spawn()
            .map_err(err)?,
        rx,
    );
    let mut audio = child.0.stdout.take().ok_or("no microphone pipe")?;
    std::thread::spawn(move || {
        let mut block = vec![0; 960];
        while audio.read_exact(&mut block).is_ok() {
            if tx.send(block.clone()).is_err() {
                break;
            }
        }
    });
    Ok(child)
}

pub fn run(args: &[String]) -> Result<(), String> {
    let path = args.first().ok_or("missing Live socket")?;
    if args[1..]
        .iter()
        .any(|a| !matches!(a.as_str(), "--drive" | "--mic") && !a.starts_with("--mic-source="))
    {
        return Err("unknown Live option".into());
    }
    let drive = args[1..].iter().any(|a| a == "--drive");
    let source = args[1..].iter().find_map(|arg| arg.strip_prefix("--mic-source="));
    let mic = source.is_some() || args[1..].iter().any(|a| a == "--mic");
    let stop = Arc::new(AtomicBool::new(false));
    for signal in [signal_hook::consts::SIGINT, signal_hook::consts::SIGTERM] {
        signal_hook::flag::register(signal, stop.clone()).map_err(err)?;
    }
    let (send, lines) = mpsc::sync_channel(8);
    let quit = stop.clone();
    std::thread::spawn(move || {
        for line in std::io::stdin().lock().lines().map_while(Result::ok) {
            if line.trim() == "/quit" {
                quit.store(true, Ordering::Relaxed);
                break;
            }
            if send.send(line).is_err() {
                break;
            }
        }
    });
    let hypr = Compositor::connect()?;
    let layout = hypr.layout()?;
    let capture = video::Desktop::start(layout.clone())?;
    let mut cfg = ClientConfig::new(CLIENT_NAME);
    let mut monitor = None;
    let input: Box<dyn Input> = if drive {
        cfg.mode = Mode::Drive;
        cfg.drive_consent = true;
        let seat = seat::Seat::new(hypr.clone(), layout.clone(), stop.clone())?;
        monitor = Some(seat.monitor());
        Box::new(seat)
    } else {
        Box::new(input::ElementsOnly)
    };
    let b = Backends {
        capture: Box::new(capture),
        input,
        ax: linux::ax_backend(None),
        probe: Box::new(proc::ProcProbe),
    };
    let mut c = Client::new(cfg, WsTransport::local(path.as_ref())?, b);
    if let Some(m) = monitor {
        c.set_user_monitor(m);
    }
    c.start(Duration::from_secs(8))?;
    c.capture_once()?;
    c.start_live()?;
    let limit = Instant::now() + Duration::from_secs(90);
    loop {
        if stop.load(Ordering::Relaxed) {
            return Ok(());
        }
        if Instant::now() >= limit {
            return Err("Live startup timed out".into());
        }
        match c.pump(Duration::from_millis(100))? {
            Some(BrainEvent::LiveState(s))
                if s.on && s.provider.as_deref().is_some_and(|p| p.starts_with("minicpm:")) =>
            {
                break;
            }
            Some(BrainEvent::LiveState(s)) => return Err(s.error.unwrap_or_else(|| "unexpected Live backend".into())),
            Some(BrainEvent::Error(e)) => return Err(e.message),
            _ => {}
        }
    }
    if stop.load(Ordering::Relaxed) {
        return Ok(());
    }
    let mut device = if mic { Some(microphone(source)?) } else { None };
    let mut apps = Some(apps::catalog());
    let mut seq = 0;
    let mut next = Instant::now();
    let mut eof = false;
    let mut pending = false;
    println!(
        "{}",
        json!({"event":"live","mode":c.cfg.mode.as_str(),"mic":mic,"displays":layout.displays()})
    );
    while !c.stopped() && !stop.load(Ordering::Relaxed) {
        c.poll_user()?;
        if c.stopped() {
            break;
        }
        if Instant::now() >= next {
            next = Instant::now() + Duration::from_millis(75);
            let mut desktop = hypr.desktop(&layout)?;
            desktop.applications = apps.take();
            let (x, y) = hypr.cursor()?;
            c.report_state(
                vec![],
                Point {
                    x: x as f64,
                    y: y as f64,
                },
                None,
                desktop,
            )?;
            c.capture_once()?;
        }
        if let Some(device) = &device {
            loop {
                match device.1.try_recv() {
                    Ok(block) => {
                        seq += 1;
                        c.send_pcm(seq, &block)?;
                    }
                    Err(mpsc::TryRecvError::Empty) => break,
                    Err(mpsc::TryRecvError::Disconnected) => return Err("microphone disconnected".into()),
                }
            }
        }
        if !eof {
            match lines.try_recv() {
                Ok(line) if line.trim() == "/stop" => {
                    pending = false;
                    c.interrupt_live()?;
                }
                Ok(line) if line.trim() == "/mic on" => {
                    if device.is_none() {
                        device = Some(microphone(source)?);
                    }
                    c.send_text("/mic on")?;
                    println!("{}", json!({"event":"mic","active":true}));
                }
                Ok(line) if line.trim() == "/mic off" => {
                    device = None;
                    c.send_text("/mic off")?;
                    println!("{}", json!({"event":"mic","active":false}));
                }
                Ok(line) if !line.trim().is_empty() => {
                    c.send_text(&line)?;
                    pending = true;
                }
                Err(mpsc::TryRecvError::Disconnected) => {
                    eof = true;
                }
                _ => {}
            }
        }
        match c.pump(Duration::from_millis(8))? {
            Some(BrainEvent::LiveState(s)) if !s.on => return Err(s.error.unwrap_or_else(|| "Live closed".into())),
            Some(BrainEvent::LiveTranscript(t)) => {
                let who = if t.is_final != Some(true) {
                    "partial"
                } else if t.role == Speaker::User {
                    "user"
                } else {
                    "agent"
                };
                println!("{}", json!({"event":who,"text":t.text}));
            }
            Some(BrainEvent::LiveActivity(a)) => {
                if a.who == Speaker::Agent && !a.active && a.interrupted != Some(true) {
                    pending = false;
                }
                println!("{}", json!({"event":"activity","data":a}));
            }
            Some(BrainEvent::Error(e)) => return Err(e.message),
            _ => {}
        }
        for r in c.results.drain(..) {
            println!("{}", json!({"event":"action","result":r}));
        }
        if eof && device.is_none() && !pending {
            break;
        }
        c.log.clear();
        c.labels.clear();
        c.said.clear();
    }
    c.release_input();
    c.stop_live()
}
