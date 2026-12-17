use super::layout::{Compositor, Cursor, Layout, err};
use crate::{
    input::{self, Op},
    keysyms, monitor,
};
use freefall_client_core::backend::Input;
use freefall_client_core::plan::{Held, PlannedEvent};
use freefall_client_core::privacy::TargetBinding;
use freefall_client_core::protocol::Mode;
use freefall_client_core::safety::{UserEvent, UserEventKind};
use freefall_client_core::session::UserMonitor;
use std::collections::BTreeMap;
use std::io::Write;
use std::os::fd::AsFd;
use std::rc::Rc;
use std::sync::{
    Arc,
    atomic::{AtomicBool, Ordering},
};
use std::time::{Duration, Instant};
use wayland_client::globals::{GlobalListContents, registry_queue_init};
use wayland_client::protocol::{
    wl_pointer::{Axis, ButtonState},
    wl_registry, wl_seat,
};
use wayland_client::{Connection, Dispatch, EventQueue, QueueHandle, delegate_noop};
use wayland_protocols_misc::zwp_input_method_v2::client::{
    zwp_input_method_manager_v2::ZwpInputMethodManagerV2,
    zwp_input_method_v2::{Event, ZwpInputMethodV2},
};
use wayland_protocols_misc::zwp_virtual_keyboard_v1::client::{
    zwp_virtual_keyboard_manager_v1::ZwpVirtualKeyboardManagerV1, zwp_virtual_keyboard_v1::ZwpVirtualKeyboardV1,
};
use wayland_protocols_wlr::virtual_pointer::v1::client::{
    zwlr_virtual_pointer_manager_v1::ZwlrVirtualPointerManagerV1, zwlr_virtual_pointer_v1::ZwlrVirtualPointerV1,
};

#[derive(Default)]
struct Events {
    serial: u32,
    active: bool,
    ready: bool,
    sensitive: bool,
    unavailable: bool,
}

impl Dispatch<ZwpInputMethodV2, ()> for Events {
    fn event(s: &mut Self, _: &ZwpInputMethodV2, event: Event, _: &(), _: &Connection, _: &QueueHandle<Self>) {
        match event {
            Event::Activate => {
                s.active = true;
                s.ready = false;
            }
            Event::Deactivate => {
                s.active = false;
                s.ready = false;
            }
            Event::Unavailable => s.unavailable = true,
            Event::ContentType { hint, purpose } => {
                s.sensitive |= u32::from(hint) & 0xc0 != 0 || matches!(u32::from(purpose), 8 | 9);
            }
            Event::Done => {
                s.serial += 1;
                s.ready = s.active;
            }
            _ => {}
        }
    }
}
impl Dispatch<wl_registry::WlRegistry, GlobalListContents> for Events {
    fn event(
        _: &mut Self,
        _: &wl_registry::WlRegistry,
        _: wl_registry::Event,
        _: &GlobalListContents,
        _: &Connection,
        _: &QueueHandle<Self>,
    ) {
    }
}
delegate_noop!(Events: ignore wl_seat::WlSeat);
delegate_noop!(Events: ignore ZwpInputMethodManagerV2);
delegate_noop!(Events: ignore ZwpVirtualKeyboardManagerV1);
delegate_noop!(Events: ignore ZwpVirtualKeyboardV1);
delegate_noop!(Events: ignore ZwlrVirtualPointerManagerV1);
delegate_noop!(Events: ignore ZwlrVirtualPointerV1);

pub struct Seat {
    queue: EventQueue<Events>,
    seat: wl_seat::WlSeat,
    im: Option<ZwpInputMethodManagerV2>,
    keyboard: ZwpVirtualKeyboardV1,
    pointer: ZwlrVirtualPointerV1,
    compositor: Compositor,
    layout: Layout,
    cursor: Rc<Cursor>,
    held: Held,
    mods: u32,
    symbols: BTreeMap<u32, u32>,
    start: Instant,
    stop: Arc<AtomicBool>,
    cancel_cmd: Arc<AtomicBool>,
}

fn check_command(stop: &AtomicBool, cancel_cmd: &AtomicBool) -> Result<(), String> {
    if stop.load(Ordering::Relaxed) || cancel_cmd.load(Ordering::Acquire) {
        return Err("stopped by the user".into());
    }
    Ok(())
}

fn dispatch_ops(
    ops: &[Op],
    stop: &AtomicBool,
    cancel_cmd: &AtomicBool,
    releasing: bool,
    mut send: impl FnMut(Op) -> Result<(), String>,
) -> Result<(), String> {
    for (i, op) in ops.iter().enumerate() {
        if !releasing && let Err(reason) = check_command(stop, cancel_cmd) {
            // Unicode key pairs share one planned event and are invisible to Held.
            if i > 0 && matches!(op, Op::Key { press: false, .. }) {
                send(op.clone())?;
            }
            return Err(reason);
        }
        send(op.clone())?;
        if let Op::Sleep { mut ms } = *op {
            while ms > 0 {
                let slice = ms.min(4);
                std::thread::sleep(Duration::from_millis(slice));
                ms -= slice;
                check_command(stop, cancel_cmd)?;
            }
        }
    }
    Ok(())
}

fn observed_motion(cursor: &Cursor, point: (i32, i32)) -> Option<UserEventKind> {
    let interrupted = cursor.interrupted.replace(false);
    if point == cursor.last.get() && !interrupted {
        return None;
    }
    if cursor.dragging.get() {
        // Keep the commanded point until release checks whether it is safe to move back.
        return Some(UserEventKind::PointerTakeover);
    }
    cursor.last.set(point);
    Some(if interrupted {
        UserEventKind::PointerTakeover
    } else {
        UserEventKind::MouseMove
    })
}

fn modifier(sym: u32) -> Option<u32> {
    match sym {
        0xffe1 | 0xffe2 => Some(1),
        0xffe3 | 0xffe4 => Some(4),
        0xffe9 | 0xffea => Some(8),
        0xffeb | 0xffec => Some(64),
        _ => None,
    }
}

// Some apps interpret the physical evdev code even with a custom keymap (e.g. KEY_AGAIN).
const LETTER_KEYS: [u32; 48] = [
    2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 16, 17, 18, 19, 20, 21, 22, 23, 24, 25, 26, 27, 30, 31, 32, 33, 34, 35, 36,
    37, 38, 39, 40, 41, 43, 44, 45, 46, 47, 48, 49, 50, 51, 52, 53, 57,
];

fn key_slots(keys: impl IntoIterator<Item = u32>) -> Result<BTreeMap<u32, u32>, String> {
    let mut keys: Vec<_> = keys.into_iter().filter(|k| modifier(*k).is_none()).collect();
    keys.sort_unstable();
    keys.dedup();
    let mut slots = BTreeMap::new();
    let mut rest = Vec::new();
    for sym in keys {
        let keyboard = b"1234567890-=qwertyuiop[]asdfghjkl;'\x60\\zxcvbnm,./ ";
        if let Some(i) = keyboard.iter().position(|&b| u32::from(b) == sym) {
            slots.insert(sym, LETTER_KEYS[i]);
        } else {
            rest.push(sym);
        }
    }
    let free: Vec<_> = LETTER_KEYS
        .into_iter()
        .filter(|key| !slots.values().any(|k| k == key))
        .collect();
    if free.len() < rest.len() {
        return Err("too many key symbols".into());
    }
    slots.extend(rest.into_iter().zip(free));
    Ok(slots)
}

impl Seat {
    pub fn new(
        compositor: Compositor,
        layout: Layout,
        stop: Arc<AtomicBool>,
        cancel_cmd: Arc<AtomicBool>,
    ) -> Result<Self, String> {
        let conn = Connection::connect_to_env().map_err(err)?;
        let (globals, queue) = registry_queue_init::<Events>(&conn).map_err(err)?;
        let q = queue.handle();
        let k: ZwpVirtualKeyboardManagerV1 = globals.bind(&q, 1..=1, ()).map_err(err)?;
        let p: ZwlrVirtualPointerManagerV1 = globals.bind(&q, 1..=2, ()).map_err(err)?;
        let seat: wl_seat::WlSeat = globals.bind(&q, 1..=7, ()).map_err(err)?;
        let keyboard = k.create_virtual_keyboard(&seat, &q, ());
        let pointer = p.create_virtual_pointer(Some(&seat), &q, ());
        let cursor = Rc::new(Cursor::default());
        cursor.last.set(compositor.cursor()?);
        let mut s = Self {
            queue,
            seat,
            im: globals.bind(&q, 1..=1, ()).ok(),
            keyboard,
            pointer,
            compositor,
            layout,
            cursor,
            held: Held::default(),
            mods: 0,
            symbols: BTreeMap::new(),
            start: Instant::now(),
            stop,
            cancel_cmd,
        };
        s.keymap([0x20])?;
        Ok(s)
    }

    pub fn monitor(&self) -> UserMonitor {
        let start = self.start;
        let cursor = self.cursor.clone();
        let c = self.compositor.clone();
        let stop = self.stop.clone();
        let layout = self.layout.clone();
        let mut previous = Instant::now();
        Box::new(move || {
            let now = start.elapsed().as_secs_f64();
            if stop.load(Ordering::Relaxed) {
                return monitor::stop_events(now).to_vec();
            }
            if !cursor.interrupted.get() && previous.elapsed() < Duration::from_millis(16) {
                return vec![];
            }
            previous = Instant::now();
            let Ok(point) = c.cursor() else {
                return monitor::stop_events(now).to_vec();
            };
            let Some(kind) = observed_motion(&cursor, point) else {
                return vec![];
            };
            if layout
                .outputs
                .iter()
                .any(|o| (point.0 - o.x).abs() <= 2 && (point.1 - o.y).abs() <= 2)
            {
                return monitor::stop_events(now).to_vec();
            }
            vec![UserEvent { kind, tag: 0, t: now }]
        })
    }

    fn keymap(&mut self, keys: impl IntoIterator<Item = u32>) -> Result<(), String> {
        let symbols = key_slots(keys)?;
        let mut codes = String::new();
        let mut mapping = String::new();
        for (sym, code) in &symbols {
            let n = *code + 8;
            codes.push_str(&format!("<K{n}> = {n};\n"));
            mapping.push_str(&format!("key <K{n}> {{ [ 0x{sym:x} ] }};\n"));
        }
        let map = format!(
            r#"xkb_keymap {{
            xkb_keycodes {{ minimum=8; maximum=255; {codes} }};
            xkb_types {{ include "complete" }};
            xkb_compatibility {{ include "complete" }};
            xkb_symbols {{ {mapping} }};
        }};"#
        );
        let mut file = tempfile::tempfile().map_err(err)?;
        file.write_all(map.as_bytes()).map_err(err)?;
        file.write_all(&[0]).map_err(err)?;
        self.keyboard.keymap(1, file.as_fd(), map.len() as u32 + 1);
        self.queue.roundtrip(&mut Events::default()).map_err(err)?;
        self.symbols = symbols;
        Ok(())
    }

    fn insert(&mut self, text: &str) -> Result<bool, String> {
        let Some(manager) = &self.im else { return Ok(false) };
        if text.is_empty() || text.len() > 4000 || text.contains('\0') || !self.held.is_empty() {
            return Ok(false);
        }
        let focus = self.compositor.active()?;
        let method = manager.get_input_method(&self.seat, &self.queue.handle(), ());
        let mut state = Events::default();
        let result = (|| {
            let deadline = Instant::now() + Duration::from_millis(32);
            loop {
                self.queue.roundtrip(&mut state).map_err(err)?;
                check_command(&self.stop, &self.cancel_cmd)?;
                if state.unavailable || state.ready || Instant::now() >= deadline {
                    break;
                }
                std::thread::sleep(Duration::from_millis(2));
            }
            self.cursor.check(self.compositor.cursor()?)?;
            if self.compositor.active()? != focus {
                return Err("focus changed before text insertion".into());
            }
            if state.sensitive {
                return Err("cannot insert text in a sensitive field".into());
            }
            if !state.ready || state.unavailable {
                return Ok(false);
            }
            check_command(&self.stop, &self.cancel_cmd)?;
            method.commit_string(text.to_owned());
            method.commit(state.serial);
            // The protocol has no insertion receipt. Never retype after committing.
            self.queue.roundtrip(&mut state).map_err(err)?;
            Ok(true)
        })();
        method.destroy();
        self.queue.roundtrip(&mut state).map_err(err)?;
        result
    }

    fn apply(&mut self, event: &PlannedEvent, releasing: bool) -> Result<(), String> {
        let ops = input::ops(std::slice::from_ref(event))?;
        if matches!(event, PlannedEvent::Unicode { .. }) {
            for part in ops.chunks(2 * LETTER_KEYS.len()) {
                self.prepare_keys(part)?;
                self.dispatch(part, releasing)?;
            }
        } else {
            self.dispatch(&ops, releasing)?;
        }
        self.held.apply(event);
        self.cursor.dragging.set(self.held.button_held());
        Ok(())
    }

    fn prepare_keys(&mut self, ops: &[Op]) -> Result<(), String> {
        let keys: Vec<_> = ops
            .iter()
            .filter_map(|op| match op {
                Op::Key { keysym, .. } if modifier(*keysym).is_none() => Some(*keysym),
                _ => None,
            })
            .collect();
        if keys.iter().all(|key| self.symbols.contains_key(key)) {
            return Ok(());
        }
        if !self.held.is_empty() {
            return Err("cannot change the keymap during a chord".into());
        }
        self.keymap(keys)
    }

    fn dispatch(&mut self, ops: &[Op], releasing: bool) -> Result<(), String> {
        dispatch_ops(ops, &self.stop, &self.cancel_cmd, releasing, |op| {
            let t = self.start.elapsed().as_millis() as u32;
            match op {
                Op::Motion { x, y } => {
                    let (u, v) = self.layout.relative(x, y)?;
                    if !releasing {
                        self.cursor.check(self.compositor.cursor()?)?;
                    }
                    // Aim at pixel centers so normalized coordinates cannot round down a pixel.
                    self.pointer.motion_absolute(
                        t,
                        2 * u + 1,
                        2 * v + 1,
                        2 * self.layout.width,
                        2 * self.layout.height,
                    );
                    self.pointer.frame();
                    self.queue.roundtrip(&mut Events::default()).map_err(err)?;
                    self.cursor
                        .motion((x.floor() as i32, y.floor() as i32), self.compositor.cursor()?)?;
                }
                Op::Button { button, press } => {
                    if !releasing {
                        self.cursor.check(self.compositor.cursor()?)?;
                    }
                    self.pointer.button(
                        t,
                        keysyms::evdev_button(button) as u32,
                        if press {
                            ButtonState::Pressed
                        } else {
                            ButtonState::Released
                        },
                    );
                    self.pointer.frame();
                }
                Op::Scroll { x_button, count } => {
                    self.cursor.check(self.compositor.cursor()?)?;
                    let axis = if x_button < 6 {
                        Axis::VerticalScroll
                    } else {
                        Axis::HorizontalScroll
                    };
                    let delta = if x_button == 4 || x_button == 6 {
                        -(count as i32)
                    } else {
                        count as i32
                    };
                    self.pointer.axis_discrete(t, axis, 15.0 * delta as f64, delta);
                    self.pointer.frame();
                }
                Op::Key { keysym, press } => {
                    if let Some(bit) = modifier(keysym) {
                        if press {
                            self.mods |= bit;
                        } else {
                            self.mods &= !bit;
                        }
                        self.keyboard.modifiers(self.mods, 0, 0, 0);
                    } else {
                        let code = *self.symbols.get(&keysym).ok_or("unmapped key")?;
                        self.keyboard.key(t, code, u32::from(press));
                    }
                }
                Op::Sleep { .. } => self.queue.flush().map_err(err)?,
            }
            Ok(())
        })
    }

    fn release(&mut self, back: bool) -> Result<Vec<String>, String> {
        let names = self.held.names();
        if names.is_empty() {
            return Ok(names);
        }
        // Do not pull the pointer away from a user who has taken over.
        let events = if back
            && self.held.button_held()
            && !self.cursor.interrupted.get()
            && self.compositor.cursor().ok() == Some(self.cursor.last.get())
        {
            self.held.let_go_events()
        } else {
            self.held.release_events()
        };
        let mut failure = None;
        for event in &events {
            if let Err(e) = self.apply(event, true) {
                failure = Some(e);
            }
        }
        self.keyboard.modifiers(0, 0, 0, 0);
        self.mods = 0;
        self.held.clear();
        self.cursor.dragging.set(false);
        self.queue.roundtrip(&mut Events::default()).map_err(err)?;
        failure.map_or(Ok(names), Err)
    }
}

impl Input for Seat {
    fn open(&mut self, name: &str) -> Result<String, String> {
        check_command(&self.stop, &self.cancel_cmd)?;
        if !self.held.is_empty() {
            return Err("desktop navigation interrupted".into());
        }
        self.cursor.check(self.compositor.cursor()?)?;
        self.compositor.open(&self.cursor, &self.layout, name)
    }

    fn close_window(&mut self, handle: &str) -> Result<(), String> {
        check_command(&self.stop, &self.cancel_cmd)?;
        if !self.held.is_empty() {
            return Err("window close interrupted".into());
        }
        self.compositor.close_window(&self.cursor, &self.layout, handle)
    }

    fn prepare_keyboard(&mut self, target: &freefall_client_core::protocol::KeyboardTarget) -> Result<(), String> {
        check_command(&self.stop, &self.cancel_cmd)?;
        if !self.held.is_empty() {
            return Err("keyboard input interrupted".into());
        }
        self.cursor.check(self.compositor.cursor()?)?;
        self.compositor.focus(&self.cursor, &self.layout, target)
    }

    fn name(&self) -> &'static str {
        "wayland"
    }
    fn post(
        &mut self,
        events: &[PlannedEvent],
        mode: Mode,
        target: Option<TargetBinding>,
    ) -> Result<&'static str, String> {
        if mode != Mode::Drive || target.is_some() {
            return Err("full-screen Drive only".into());
        }
        check_command(&self.stop, &self.cancel_cmd)?;
        if self.compositor.layout()? != self.layout {
            return Err("display layout changed, restart Live".into());
        }
        self.cursor.check(self.compositor.cursor()?)?;
        if let [PlannedEvent::Unicode { text }] = events {
            input::ops(events)?;
            if self.insert(text)? {
                return Ok("wayland-input-method");
            }
        }
        let paced;
        let events = if events.iter().any(|e| {
            matches!(
                e,
                PlannedEvent::MouseMove { .. } | PlannedEvent::MouseDown { .. } | PlannedEvent::MouseUp { .. }
            )
        }) {
            paced = input::paced_pointer(events, &self.held, self.cursor.last.get());
            &paced[..]
        } else {
            events
        };
        for e in events {
            if let PlannedEvent::MouseMove { x, y } = e {
                self.layout.relative(*x, *y)?;
            }
        }
        if events.iter().any(|e| matches!(e, PlannedEvent::KeyDown { .. })) {
            self.prepare_keys(&input::ops(events)?)?;
        }
        for e in events {
            if let Err(e) = self.apply(e, false) {
                let _ = self.release(true);
                let _ = self.queue.flush();
                return Err(e);
            }
        }
        self.queue.roundtrip(&mut Events::default()).map_err(err)?;
        Ok("wayland")
    }
    fn held(&self) -> Vec<String> {
        self.held.names()
    }
    fn release_all(&mut self) -> Result<Vec<String>, String> {
        self.release(false)
    }
    fn let_go(&mut self) -> Result<Vec<String>, String> {
        self.release(true)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use freefall_client_core::lines::Button;
    use freefall_client_core::safety::{Decision, InputArbiter};

    #[test]
    fn stop_interrupts_drag_sleep_and_allows_release() {
        let stop = AtomicBool::new(false);
        let stops = super::super::CommandStops::default();
        let (started, sleeping) = std::sync::mpsc::channel();
        let mut sent = Vec::new();
        let button = Button::Left;
        let down = Op::Button { button, press: true };
        let pause = Op::Sleep { ms: 1000 };
        let ops = [down.clone(), pause.clone(), Op::Motion { x: 30., y: 30. }];
        std::thread::scope(|scope| {
            let requests = &stops;
            scope.spawn(move || {
                sleeping.recv_timeout(Duration::from_secs(2)).unwrap();
                std::thread::sleep(Duration::from_millis(20));
                requests.request();
            });
            let start = Instant::now();
            let result = dispatch_ops(&ops, &stop, &stops.cancel_cmd, false, |op| {
                if matches!(op, Op::Sleep { .. }) {
                    started.send(()).unwrap();
                }
                sent.push(op);
                Ok(())
            });
            assert_eq!(result.unwrap_err(), "stopped by the user");
            assert!(start.elapsed() < Duration::from_millis(500));
        });
        assert_eq!(sent, [down, pause]);
        let up = Op::Button { button, press: false };
        dispatch_ops(std::slice::from_ref(&up), &stop, &stops.cancel_cmd, true, |op| {
            sent.push(op);
            Ok(())
        })
        .unwrap();
        assert_eq!(sent.last(), Some(&up));
    }

    #[test]
    fn stop_between_unicode_key_events_releases_only_the_pressed_key() {
        let ops = input::ops(&[PlannedEvent::Unicode { text: "ab".into() }]).unwrap();
        let stop = AtomicBool::new(false);
        let cancel_cmd = AtomicBool::new(false);
        let mut sent = Vec::new();
        let result = dispatch_ops(&ops, &stop, &cancel_cmd, false, |op| {
            sent.push(op);
            cancel_cmd.store(true, Ordering::Release);
            Ok(())
        });
        assert_eq!(result.unwrap_err(), "stopped by the user");
        assert_eq!(sent, ops[..2]);
    }

    #[test]
    fn drag_checks_every_step_and_latches_a_one_pixel_takeover() {
        let cursor = Cursor::default();
        cursor.dragging.set(true);
        for x in 1..=12 {
            cursor.check((x - 1, 0)).unwrap();
            cursor.motion((x, 0), (x, 0)).unwrap();
            assert_eq!(observed_motion(&cursor, (x, 0)), None);
        }
        assert!(cursor.check((13, 0)).is_err());
        assert!(cursor.check((12, 0)).is_err());
        cursor.dragging.set(false);
        let kind = observed_motion(&cursor, (12, 0)).unwrap();
        let event = UserEvent { kind, tag: 0, t: 1.0 };
        assert_eq!(InputArbiter::new().observe(event, true), Decision::Interrupt);
        assert_eq!(observed_motion(&cursor, (12, 0)), None);
        assert!(cursor.motion((14, 0), (15, 0)).is_err());
        assert_eq!(cursor.last.get(), (14, 0));
    }

    #[test]
    fn movement_between_hold_and_release_preserves_the_commanded_point() {
        let cursor = Cursor::default();
        cursor.dragging.set(true);
        assert_eq!(observed_motion(&cursor, (1, 0)), Some(UserEventKind::PointerTakeover));
        assert_ne!(cursor.last.get(), (1, 0));
    }

    #[test]
    fn text_does_not_trigger_media_or_editing_keys() {
        let keys = key_slots("Caffè e tè, perché sì! € →".chars().map(u32::from)).unwrap();
        assert_eq!(keys[&u32::from('a')], 30);
        assert!(keys.values().all(|key| LETTER_KEYS.contains(key)));
        assert_eq!(key_slots(0x100..0x130).unwrap().len(), 48);
        assert!(key_slots(0x100..0x131).is_err());
    }
}
