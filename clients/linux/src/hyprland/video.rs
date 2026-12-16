use super::layout::{Layout, err};
use freefall_client_core::backend::{Capture, Frame};
use freefall_client_core::privacy::{CapturePlan, WindowInfo};
use freefall_client_core::protocol::DisplayInfo;
use memmap2::Mmap;
use std::os::fd::AsFd;
use std::sync::mpsc::{self, Receiver, SyncSender, TryRecvError, TrySendError};
use std::sync::{Arc, Mutex};
use std::time::{Duration, Instant};
use turbojpeg::{Compressor, Image, PixelFormat, Subsamp};
use wayland_client::globals::{GlobalListContents, registry_queue_init};
use wayland_client::protocol::{wl_buffer, wl_output, wl_registry, wl_shm, wl_shm_pool};
use wayland_client::{Connection, Dispatch, Proxy, QueueHandle, WEnum, delegate_noop};
use wayland_protocols_wlr::screencopy::v1::client::{
    zwlr_screencopy_frame_v1::{self as copy, ZwlrScreencopyFrameV1},
    zwlr_screencopy_manager_v1::ZwlrScreencopyManagerV1,
};

struct Snapshot {
    captured: Instant,
    jpeg: Vec<u8>,
    displays: Vec<Instant>,
}

type Latest = Mutex<Option<Snapshot>>;

fn presentation(hi: u32, lo: u32, ns: u32, now: Instant, clock: Duration) -> Instant {
    // Screencopy allows an arbitrary clock epoch. Only use plausible monotonic times.
    let stamp = Duration::new((u64::from(hi) << 32) | u64::from(lo), ns);
    clock
        .checked_sub(stamp)
        .filter(|age| *age < Duration::from_secs(5))
        .and_then(|age| now.checked_sub(age))
        .unwrap_or(now)
}

fn row_offset(layout: &Layout, id: usize, row: usize) -> usize {
    let output = &layout.outputs[id];
    let x = (output.x - layout.x) as usize;
    let y = (output.y - layout.y) as usize + row;
    4 * (y * layout.width as usize + x)
}

struct Buffer {
    object: wl_buffer::WlBuffer,
    data: Mmap,
    format: wl_shm::Format,
    stride: usize,
}

struct Head {
    output: wl_output::WlOutput,
    name: String,
    buffer: Option<Buffer>,
    inverted: bool,
    captured: Option<Instant>,
}

struct Stream {
    layout: Layout,
    heads: Vec<Head>,
    manager: ZwlrScreencopyManagerV1,
    shm: wl_shm::WlShm,
    pixels: Vec<u8>,
    changed: bool,
    error: Option<String>,
}

impl Dispatch<wl_registry::WlRegistry, GlobalListContents> for Stream {
    fn event(
        s: &mut Self,
        _: &wl_registry::WlRegistry,
        event: wl_registry::Event,
        _: &GlobalListContents,
        _: &Connection,
        _: &QueueHandle<Self>,
    ) {
        if let wl_registry::Event::Global { interface, .. } = event
            && interface == "wl_output"
        {
            s.error = Some("display layout changed, restart Live".into());
        }
    }
}

impl Dispatch<wl_output::WlOutput, usize> for Stream {
    fn event(
        s: &mut Self,
        _: &wl_output::WlOutput,
        event: wl_output::Event,
        id: &usize,
        _: &Connection,
        _: &QueueHandle<Self>,
    ) {
        if let wl_output::Event::Name { name } = event {
            s.heads[*id].name = name;
        }
    }
}

delegate_noop!(Stream: ignore wl_buffer::WlBuffer);
delegate_noop!(Stream: ignore wl_shm::WlShm);
delegate_noop!(Stream: ignore wl_shm_pool::WlShmPool);
delegate_noop!(Stream: ignore ZwlrScreencopyManagerV1);

impl Stream {
    fn request(&self, id: usize, q: &QueueHandle<Self>) {
        self.manager.capture_output(0, &self.heads[id].output, q, id);
    }

    fn allocate(
        &mut self,
        id: usize,
        q: &QueueHandle<Self>,
        format: wl_shm::Format,
        width: u32,
        height: u32,
        stride: u32,
    ) -> Result<(), String> {
        let out = &self.layout.outputs[id];
        if width != out.width as u32 || height != out.height as u32 || stride < 4 * width || stride > 4 * width + 4096 {
            return Err("display geometry changed, restart Live".into());
        }
        let head = &mut self.heads[id];
        if head
            .buffer
            .as_ref()
            .is_some_and(|b| b.format == format && b.stride == stride as usize)
        {
            return Ok(());
        }
        if let Some(old) = head.buffer.take() {
            old.object.destroy();
        }
        let size = (stride * height) as i32;
        let f = tempfile::tempfile().map_err(err)?;
        f.set_len(size as u64).map_err(err)?;
        let pool = self.shm.create_pool(f.as_fd(), size, q, ());
        let object = pool.create_buffer(0, width as i32, height as i32, stride as i32, format, q, ());
        pool.destroy();
        // Our private SHM is read only after ready and before the next copy.
        let data = unsafe { Mmap::map(&f) }.map_err(err)?;
        head.buffer = Some(Buffer {
            object,
            data,
            format,
            stride: stride as usize,
        });
        Ok(())
    }

    fn copy_pixels(&mut self, id: usize) -> Result<(), String> {
        use wl_shm::Format::*;
        let head = &self.heads[id];
        let b = head.buffer.as_ref().ok_or("no buffer")?;
        let out = &self.layout.outputs[id];
        for row in 0..out.height as usize {
            let at = (if head.inverted {
                out.height as usize - 1 - row
            } else {
                row
            }) * b.stride;
            let src = &b.data[at..at + out.width as usize * 4];
            let dst = row_offset(&self.layout, id, row);
            let dst = &mut self.pixels[dst..dst + src.len()];
            match b.format {
                Xrgb8888 | Argb8888 => dst.copy_from_slice(src),
                Xbgr8888 | Abgr8888 => {
                    for (d, s) in dst.chunks_exact_mut(4).zip(src.chunks_exact(4)) {
                        d.copy_from_slice(&[s[2], s[1], s[0], 255]);
                    }
                }
                Xrgb2101010 | Argb2101010 | Xbgr2101010 | Abgr2101010 => {
                    let flip = matches!(b.format, Xbgr2101010 | Abgr2101010);
                    for (d, s) in dst.chunks_exact_mut(4).zip(src.chunks_exact(4)) {
                        let p = u32::from_ne_bytes(s.try_into().unwrap());
                        d.copy_from_slice(&[(p >> 2) as u8, (p >> 12) as u8, (p >> 22) as u8, 255]);
                        if flip {
                            d.swap(0, 2);
                        }
                    }
                }
                _ => return Err(format!("unsupported screencopy pixel format {:?}", b.format)),
            }
        }
        self.changed = true;
        Ok(())
    }

    fn event_copy(
        &mut self,
        id: usize,
        frame: &ZwlrScreencopyFrameV1,
        event: copy::Event,
        q: &QueueHandle<Self>,
    ) -> Result<(), String> {
        match event {
            copy::Event::Buffer {
                format: WEnum::Value(fmt),
                width,
                height,
                stride,
            } => self.allocate(id, q, fmt, width, height, stride)?,
            copy::Event::BufferDone => {
                let head = &self.heads[id];
                let buf = &head.buffer.as_ref().ok_or("compositor does not offer SHM")?.object;
                if head.captured.is_some() {
                    frame.copy_with_damage(buf);
                } else {
                    frame.copy(buf);
                }
            }
            copy::Event::Flags {
                flags: WEnum::Value(flags),
            } => self.heads[id].inverted = flags.contains(copy::Flags::YInvert),
            copy::Event::Ready {
                tv_sec_hi,
                tv_sec_lo,
                tv_nsec,
            } => {
                let now = Instant::now();
                let clock = Duration::from_micros(gio::glib::monotonic_time() as u64);
                self.heads[id].captured = Some(presentation(tv_sec_hi, tv_sec_lo, tv_nsec, now, clock));
                self.copy_pixels(id)?;
                frame.destroy();
                self.request(id, q);
            }
            copy::Event::Failed => return Err("screen capture stopped".into()),
            _ => {}
        }
        Ok(())
    }

    fn run(layout: Layout, latest: &Latest, tx: &SyncSender<Result<(), String>>) -> Result<(), String> {
        let conn = Connection::connect_to_env().map_err(err)?;
        let (globals, mut queue) = registry_queue_init::<Self>(&conn).map_err(err)?;
        let q = queue.handle();
        let size = (layout.width * layout.height * 4) as usize;
        let mut s = Stream {
            layout,
            heads: vec![],
            manager: globals.bind(&q, 3..=3, ()).map_err(err)?,
            shm: globals.bind(&q, 1..=1, ()).map_err(err)?,
            pixels: vec![0; size],
            changed: false,
            error: None,
        };
        for g in globals.contents().clone_list() {
            if g.interface == wl_output::WlOutput::interface().name && g.version >= 4 {
                let output = globals.registry().bind(g.name, 4, &q, s.heads.len());
                s.heads.push(Head {
                    output,
                    name: String::new(),
                    buffer: None,
                    inverted: false,
                    captured: None,
                });
            }
        }
        queue.roundtrip(&mut s).map_err(err)?;
        s.heads
            .sort_by_key(|h| s.layout.outputs.iter().position(|o| o.name == h.name));
        if !s
            .heads
            .iter()
            .map(|h| &h.name)
            .eq(s.layout.outputs.iter().map(|o| &o.name))
        {
            return Err("could not match Wayland outputs to the desktop".into());
        }
        for i in 0..s.heads.len() {
            s.request(i, &q);
        }
        let mut encoder = Compressor::new().map_err(err)?;
        encoder.set_quality(89).map_err(err)?;
        encoder.set_subsamp(Subsamp::Sub2x2).map_err(err)?;
        loop {
            queue.blocking_dispatch(&mut s).map_err(err)?;
            if let Some(e) = s.error.take() {
                return Err(e);
            }
            if !s.changed || s.heads.iter().any(|h| h.captured.is_none()) {
                continue;
            }
            s.changed = false;
            let due = Instant::now() + Duration::from_millis(75);
            let displays: Vec<_> = s.heads.iter().filter_map(|h| h.captured).collect();
            let captured = *displays.iter().max().unwrap();
            let width = s.layout.width as usize;
            let image = Image {
                pixels: &s.pixels[..],
                width,
                pitch: 4 * width,
                height: s.layout.height as usize,
                format: PixelFormat::BGRX,
            };
            let jpeg = encoder.compress_to_vec(image).map_err(err)?;
            *latest.lock().map_err(err)? = Some(Snapshot {
                captured,
                jpeg,
                displays,
            });
            match tx.try_send(Ok(())) {
                Ok(()) | Err(TrySendError::Full(_)) => {}
                Err(TrySendError::Disconnected(_)) => return Ok(()),
            }
            std::thread::sleep(due.saturating_duration_since(Instant::now()));
        }
    }
}

impl Dispatch<ZwlrScreencopyFrameV1, usize> for Stream {
    fn event(
        s: &mut Self,
        frame: &ZwlrScreencopyFrameV1,
        event: copy::Event,
        id: &usize,
        _: &Connection,
        q: &QueueHandle<Self>,
    ) {
        if let Err(e) = s.event_copy(*id, frame, event, q) {
            s.error = Some(e);
        }
    }
}

pub struct Desktop {
    layout: Layout,
    video: Receiver<Result<(), String>>,
    trace: bool,
    seq: u32,
    latest: Arc<Latest>,
}

impl Desktop {
    pub fn start(layout: Layout, trace: bool) -> Result<Self, String> {
        let (tx, rx) = mpsc::sync_channel(1);
        let target = layout.clone();
        let latest = Arc::new(Mutex::new(None));
        let pixels = latest.clone();
        std::thread::spawn(move || {
            if let Err(e) = Stream::run(target, &pixels, &tx) {
                let _ = tx.send(Err(e));
            }
        });
        rx.recv_timeout(Duration::from_secs(5)).map_err(err)??;
        Ok(Self {
            layout,
            video: rx,
            trace,
            seq: 0,
            latest,
        })
    }
}

impl Capture for Desktop {
    fn displays(&self) -> Vec<DisplayInfo> {
        self.layout.displays()
    }
    fn display_bounds(&self, _: u32) -> Option<[f64; 4]> {
        let l = &self.layout;
        Some([l.x as f64, l.y as f64, l.width as f64, l.height as f64])
    }
    fn windows(&self) -> Vec<WindowInfo> {
        vec![]
    }
    fn grab(&mut self, display: u32, plan: &CapturePlan) -> Result<Frame, String> {
        self.try_grab(display, plan)?
            .map(|(_, f)| f)
            .ok_or_else(|| "no new frame".into())
    }
    fn try_grab(&mut self, _: u32, plan: &CapturePlan) -> Result<Option<(Instant, Frame)>, String> {
        if plan.keep.is_some() {
            return Err("Live desktop capture does not support private mode".into());
        }
        match self.video.try_recv() {
            Ok(result) => result?,
            Err(TryRecvError::Empty) => {}
            Err(TryRecvError::Disconnected) => return Err("video stream disconnected".into()),
        }
        let snapshot = self.latest.lock().map_err(err)?.take();
        Ok(snapshot.map(|snapshot| {
            if self.trace {
                self.seq += 1;
                let now = Instant::now();
                let clock = super::ts_ms();
                let captured_ms: Vec<_> = snapshot
                    .displays
                    .iter()
                    .map(|at| clock - now.duration_since(*at).as_secs_f64() * 1000.)
                    .collect();
                super::emit(serde_json::json!({"event":"frame","seq":self.seq,"display_captured_ms":captured_ms}));
            }
            (
                snapshot.captured,
                Frame {
                    jpeg: snapshot.jpeg,
                    width: self.layout.width,
                    height: self.layout.height,
                    owner: None,
                },
            )
        }))
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn rows_align_with_the_signed_input_map() {
        let layout = super::super::layout::dual_layout();
        let displays = layout.displays();
        assert_eq!(displays[0].origin, [760., -1080.]);
        assert_eq!(displays[1].origin, [0., 0.]);
        assert_eq!(row_offset(&layout, 0, 0), 4 * 760);
        assert_eq!(row_offset(&layout, 0, 1079) + 4 * 1920, 4 * (1079 * 3440 + 2680));
        assert_eq!(row_offset(&layout, 1, 0), 4 * 1080 * 3440);
        assert_eq!(row_offset(&layout, 1, 1439) + 4 * 3440, 4 * 2520 * 3440);
    }

    #[test]
    fn presentation_excludes_copy_and_encode_delays_and_rejects_foreign_clocks() {
        let now = Instant::now();
        let clock = Duration::from_secs(60);
        let stamp = presentation(0, 59, 980_000_000, now, clock);
        assert_eq!(now - stamp, Duration::from_millis(20));
        assert_eq!(presentation(0, 0, 0, now, clock), now);
        assert_eq!(presentation(1, 60, 0, now, clock), now);
    }

    #[test]
    fn a_capture_cannot_be_submitted_twice_or_disguise_a_disconnected_stream() {
        let (tx, rx) = mpsc::sync_channel(1);
        let stamp = Instant::now();
        let latest = Arc::new(Mutex::new(Some(Snapshot {
            captured: stamp,
            jpeg: vec![1, 2],
            displays: vec![stamp],
        })));
        let layout = Layout {
            outputs: vec![],
            x: 0,
            y: 0,
            width: 40,
            height: 30,
        };
        let plan = CapturePlan {
            region: [0., 0., 40., 30.],
            keep: None,
            windows: None,
        };
        let mut desktop = Desktop {
            layout,
            video: rx,
            trace: false,
            seq: 0,
            latest,
        };
        let (captured, image) = desktop.try_grab(1, &plan).unwrap().unwrap();
        assert_eq!(captured, stamp);
        assert_eq!(image.jpeg, vec![1, 2]);
        tx.send(Ok(())).unwrap();
        assert!(desktop.try_grab(1, &plan).unwrap().is_none());
        drop(tx);
        assert!(desktop.try_grab(1, &plan).is_err());
    }
}
