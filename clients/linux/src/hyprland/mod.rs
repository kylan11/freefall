//! Live on Hyprland uses a private socket and all physical outputs.

mod apps;
mod layout;
mod seat;
mod video;

use crate::{CLIENT_NAME, input, linux, proc};
use freefall_client_core::backend::{Backends, Input};
use freefall_client_core::protocol::{BrainEvent, Mode, Point, brain::Speaker};
use freefall_client_core::safety::ConfirmPolicy;
use freefall_client_core::session::{Client, ClientConfig};
use freefall_client_core::transport::{SharedTransport, WsTransport};
use layout::{Compositor, err};
use serde_json::json;
use std::io::{BufRead, Read};
use std::process::{Child, Command, Stdio};
use std::sync::{
    Arc, Mutex,
    atomic::{AtomicBool, Ordering},
    mpsc,
};
use std::time::{Duration, Instant};

fn local_provider(provider: &str) -> bool {
    matches!(provider.split_once(':'), Some(("minicpm" | "omni", model)) if !model.trim().is_empty())
}

fn transcript_event(role: Speaker, is_final: Option<bool>) -> &'static str {
    match (role, is_final) {
        (Speaker::User, _) => "user",
        (Speaker::Agent, Some(true)) => "agent",
        (Speaker::Agent, _) => "partial",
    }
}

fn ts_ms() -> f64 {
    gio::glib::monotonic_time() as f64 / 1000.0
}

fn emit(mut event: serde_json::Value) {
    let mut out = std::io::stdout().lock();
    event["ts_ms"] = json!(ts_ms());
    use std::io::Write;
    writeln!(out, "{event}").expect("Live event stream closed");
}

const BLOCK_BYTES: usize = 24_000 * 2 * 20 / 1000;

#[derive(Default)]
struct CommandStops {
    cancel_cmd: Arc<AtomicBool>,
    pending: Mutex<usize>,
}

impl CommandStops {
    fn request(&self) {
        let mut pending = self.pending.lock().unwrap();
        self.cancel_cmd.store(true, Ordering::Release);
        *pending += 1;
    }

    fn handled(&self) {
        // A second /stop may already be queued behind the one we just handled.
        let mut pending = self.pending.lock().unwrap();
        *pending -= 1;
        if *pending == 0 {
            self.cancel_cmd.store(false, Ordering::Release);
        }
    }
}

fn stream_pcm(
    mut audio: impl Read,
    mut send: impl FnMut(&[u8]) -> Result<u32, String>,
    muted: &AtomicBool,
    trace: bool,
) -> Result<(), String> {
    let mut block = [0; BLOCK_BYTES];
    loop {
        audio
            .read_exact(&mut block)
            .map_err(|e| format!("microphone disconnected: {e}"))?;
        if muted.load(Ordering::Acquire) {
            return Ok(());
        }
        let captured = ts_ms();
        let seq = send(&block)?;
        if trace {
            emit(json!({"event":"audio","seq":seq,"captured_ms":captured}));
        }
    }
}

struct Mic {
    child: Child,
    worker: Option<std::thread::JoinHandle<Result<(), String>>>,
    muted: Arc<AtomicBool>,
}

impl Mic {
    fn check(&mut self) -> Result<(), String> {
        if self.worker.as_ref().is_some_and(|worker| worker.is_finished()) {
            self.worker
                .take()
                .unwrap()
                .join()
                .map_err(|_| "microphone worker failed")??;
        }
        Ok(())
    }
}

impl Drop for Mic {
    fn drop(&mut self) {
        self.muted.store(true, Ordering::Release);
        let _ = self.child.kill();
        let _ = self.child.wait();
        if let Some(worker) = self.worker.take() {
            let _ = worker.join();
        }
    }
}

fn microphone(
    source: Option<&str>,
    send: impl FnMut(&[u8]) -> Result<u32, String> + Send + 'static,
    trace: bool,
) -> Result<Mic, String> {
    let mut command = Command::new("pw-record");
    if let Some(name) = source {
        command.arg(format!("--target={name}"));
    }
    let mut child = command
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
        .map_err(err)?;
    let audio = child.stdout.take().ok_or("no microphone pipe")?;
    let muted = Arc::new(AtomicBool::new(false));
    let stop = muted.clone();
    let worker = std::thread::spawn(move || stream_pcm(audio, send, &stop, trace));
    Ok(Mic {
        child,
        worker: Some(worker),
        muted,
    })
}

pub fn run(args: &[String]) -> Result<(), String> {
    let path = args.first().ok_or("missing Live socket")?;
    if args[1..]
        .iter()
        .any(|a| !matches!(a.as_str(), "--drive" | "--mic" | "--json") && !a.starts_with("--mic-source="))
    {
        return Err("unknown Live option".into());
    }
    let trace = args[1..].iter().any(|a| a == "--json");
    let drive = args[1..].iter().any(|a| a == "--drive");
    let source = args[1..].iter().find_map(|arg| arg.strip_prefix("--mic-source="));
    let mic = source.is_some() || args[1..].iter().any(|a| a == "--mic");
    let stop = Arc::new(AtomicBool::new(false));
    for signal in [signal_hook::consts::SIGINT, signal_hook::consts::SIGTERM] {
        signal_hook::flag::register(signal, stop.clone()).map_err(err)?;
    }
    let (send, lines) = mpsc::sync_channel(8);
    let quit = stop.clone();
    let stops = Arc::new(CommandStops::default());
    let reader_stops = stops.clone();
    std::thread::spawn(move || {
        for line in std::io::stdin().lock().lines().map_while(Result::ok) {
            if line.trim() == "/quit" {
                quit.store(true, Ordering::Relaxed);
                break;
            }
            if line.trim() == "/stop" {
                reader_stops.request();
            }
            if send.send(line).is_err() {
                break;
            }
        }
    });
    let hypr = Compositor::connect()?;
    let layout = hypr.layout()?;
    let capture = video::Desktop::start(layout.clone(), trace)?;
    let mut cfg = ClientConfig::new(CLIENT_NAME);
    let mut monitor = None;
    let input: Box<dyn Input> = if drive {
        cfg.mode = Mode::Drive;
        cfg.confirm = ConfirmPolicy::Interactive;
        cfg.drive_consent = true;
        let seat = seat::Seat::new(hypr.clone(), layout.clone(), stop.clone(), stops.cancel_cmd.clone())?;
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
    let transport = SharedTransport::new(WsTransport::local(path.as_ref())?);
    let mut c = Client::new(cfg, transport, b);
    let session_start_ms = ts_ms() - c.now() * 1000.;
    if trace {
        c.on_dispatch = Some(|id| emit(json!({"event":"action_dispatch","cmd_id":id})));
    }
    if let Some(m) = monitor {
        c.set_user_monitor(m);
    }
    c.start(Duration::from_secs(8))?;
    c.start_live()?;
    let limit = Instant::now() + Duration::from_secs(120);
    let provider = loop {
        if stop.load(Ordering::Relaxed) {
            return Ok(());
        }
        if Instant::now() >= limit {
            return Err("Live startup timed out".into());
        }
        match c.pump(Duration::from_millis(100))? {
            Some(BrainEvent::LiveState(s)) if s.on && s.provider.as_deref().is_some_and(local_provider) => {
                break s.provider;
            }
            Some(BrainEvent::LiveState(s)) => return Err(s.error.unwrap_or_else(|| "unexpected Live backend".into())),
            Some(BrainEvent::Error(e)) => return Err(e.message),
            _ => {}
        }
    };
    if stop.load(Ordering::Relaxed) {
        return Ok(());
    }
    let sender = c.pcm_sender();
    let mut apps = Some(apps::catalog());
    let mut device = if mic {
        Some(microphone(source, sender.clone(), trace)?)
    } else {
        None
    };
    emit(json!({
        "event":"live", "mode":c.cfg.mode.as_str(), "provider":provider, "mic":mic,
        "displays":layout.displays(), "session_start_ms":session_start_ms
    }));
    let mut next = Instant::now();
    let mut eof = false;
    let mut pending = false;
    let mut prompt = None;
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
        }
        c.capture_once()?;
        if let Some(device) = &mut device {
            device.check()?;
        }
        if !eof {
            match lines.try_recv() {
                Ok(line) if line.trim() == "/stop" => {
                    pending = false;
                    c.interrupt_live()?;
                    stops.handled();
                }
                Ok(line) if line.starts_with("/approve ") || line.starts_with("/deny ") => {
                    let (action, id) = line.split_once(' ').unwrap();
                    if !c.answer_confirmation(id.trim(), action == "/approve")? {
                        emit(json!({"event":"rejected","error":"Confirmation expired or cancelled"}));
                    }
                }
                Ok(line) if line.trim() == "/mic on" => {
                    c.send_text("/mic on")?;
                    if device.is_none() {
                        device = Some(microphone(source, sender.clone(), trace)?);
                    }
                    emit(json!({"event":"mic","active":true}));
                }
                Ok(line) if line.trim() == "/mic off" => {
                    drop(device.take());
                    c.send_text("/mic off")?;
                    emit(json!({"event":"mic","active":false}));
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
            Some(BrainEvent::LiveState(s)) if !s.on || s.provider.as_deref().is_some_and(|p| !local_provider(p)) => {
                return Err(s.error.unwrap_or_else(|| "Live closed or changed backend".into()));
            }
            Some(BrainEvent::LiveTranscript(t)) => {
                let who = transcript_event(t.role, t.is_final);
                emit(json!({"event":who,"text":t.text}));
            }
            Some(BrainEvent::LiveActivity(a)) => {
                if a.who == Speaker::Agent && !a.active && a.interrupted != Some(true) {
                    pending = false;
                }
                emit(json!({"event":"activity","data":a}));
            }
            Some(BrainEvent::Error(e)) if e.code == "action_rejected" => {
                pending = false;
                emit(json!({"event":"rejected","error":e.message}));
            }
            Some(BrainEvent::Error(e)) => return Err(e.message),
            _ => {}
        }
        if eof && let Some(request) = c.confirmation() {
            c.answer_confirmation(&request.confirm_id.clone(), false)?;
        }
        let current = c.confirmation().map(|r| r.confirm_id.clone());
        if current != prompt {
            emit(json!({"event":"confirmation","request":c.confirmation()}));
            prompt = current;
        }
        for r in c.results.drain(..) {
            emit(json!({"event":"action","result":r,"completed_ms":session_start_ms + r.at * 1000.}));
        }
        if eof && device.is_none() && !pending {
            break;
        }
        c.log.clear();
        c.labels.clear();
        c.said.clear();
    }
    drop(device);
    c.release_input();
    c.stop_live()
}

#[cfg(test)]
mod tests {
    use super::*;
    use freefall_client_core::{
        fakes, media,
        transport::{Incoming, Transport, mem_pair},
    };

    #[test]
    fn a_stop_remains_latched_until_its_own_line_is_handled() {
        let stops = CommandStops::default();
        stops.request();
        stops.request();
        stops.handled();
        assert!(stops.cancel_cmd.load(Ordering::Acquire));
        stops.handled();
        assert!(!stops.cancel_cmd.load(Ordering::Acquire));
    }

    #[test]
    fn only_agent_transcripts_can_be_partial_replies() {
        for flag in [None, Some(false), Some(true)] {
            assert_eq!(transcript_event(Speaker::User, flag), "user");
        }
        assert_eq!(transcript_event(Speaker::Agent, None), "partial");
        assert_eq!(transcript_event(Speaker::Agent, Some(false)), "partial");
        assert_eq!(transcript_event(Speaker::Agent, Some(true)), "agent");
    }

    #[test]
    fn only_named_local_live_models_are_accepted() {
        assert!(local_provider("minicpm:MiniCPM-o-4_5"));
        assert!(local_provider("omni:local"));
        for other in ["minicpm", "omni:", "omni: ", "remote:omni:x", "omnibus:y"] {
            assert!(!local_provider(other));
        }
    }

    #[test]
    fn repeated_socket_polls_do_not_starve_the_microphone() {
        let (transport, mut brain) = mem_pair();
        let mut client = Client::new(
            ClientConfig::new("test"),
            SharedTransport::new(transport),
            fakes::backends(None).0,
        );
        let mut send = client.pcm_sender();
        let worker = std::thread::spawn(move || {
            for _ in 0..15 {
                std::thread::sleep(Duration::from_millis(20));
                send(&[0; BLOCK_BYTES]).unwrap();
            }
        });
        let start = Instant::now();
        let mut count = 0;
        while start.elapsed() < Duration::from_secs(2) && count < 15 {
            client.pump(Duration::from_millis(8)).unwrap();
            while let Some(Incoming::Binary(block)) = brain.recv(Duration::ZERO).unwrap() {
                let (_, _, seq, _) = media::decode(&block).unwrap();
                count += 1;
                assert_eq!(seq, count);
            }
        }
        worker.join().unwrap();
        assert_eq!(count, 15);
    }

    #[test]
    fn silent_live_keeps_the_configured_provider_and_pcm_sequence_across_restarts() {
        let (transport, mut brain) = mem_pair();
        let mut client = Client::new(
            ClientConfig::new("test"),
            SharedTransport::new(transport),
            fakes::backends(None).0,
        );
        client.start_live().unwrap();
        let Incoming::Text(request) = brain.recv(Duration::ZERO).unwrap().unwrap() else {
            panic!()
        };
        let request: serde_json::Value = serde_json::from_str(&request).unwrap();
        assert_eq!(request["type"], "live.start");
        assert_eq!(request["data"], json!({"speak":false}));
        let sender = client.pcm_sender();
        let mut previous = 0.;
        for restart in 0..2 {
            let payload = vec![restart; 2 * 960 + 17];
            let fragments = payload[..409].chain(&payload[409..]);
            let error = stream_pcm(fragments, sender.clone(), &AtomicBool::new(false), false).unwrap_err();
            assert!(error.contains("microphone disconnected"));
            for offset in 1..=2 {
                let Incoming::Binary(block) = brain.recv(Duration::ZERO).unwrap().unwrap() else {
                    panic!()
                };
                let (kind, ts, seq, bytes) = media::decode(&block).unwrap();
                assert_eq!(kind, media::MediaKind::AudioIn);
                assert_eq!(seq, 2 * u32::from(restart) + offset);
                assert_eq!(bytes, &[restart; 960]);
                assert!(ts >= previous);
                previous = ts;
            }
            stream_pcm(&payload[..], sender.clone(), &AtomicBool::new(true), false).unwrap();
            assert!(brain.recv(Duration::ZERO).unwrap().is_none());
        }
    }
}
