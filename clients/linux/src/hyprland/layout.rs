use freefall_client_core::protocol::{DesktopState, DisplayInfo, KeyboardTarget, VisibleWindow, WorkspaceInfo};
use serde::Deserialize;
use std::cell::Cell;
use std::hash::{DefaultHasher, Hash, Hasher};
use std::io::{Read, Write};
use std::os::unix::net::UnixStream;
use std::path::PathBuf;
use std::time::Duration;

#[derive(Default)]
pub struct Cursor {
    pub last: Cell<(i32, i32)>,
    pub dragging: Cell<bool>,
    pub interrupted: Cell<bool>,
}

impl Cursor {
    pub fn check(&self, point: (i32, i32)) -> Result<(), String> {
        if self.interrupted.get() || self.last.get() != point {
            self.interrupted.set(true);
            return Err("user moved pointer".into());
        }
        Ok(())
    }

    pub fn motion(&self, expected: (i32, i32), observed: (i32, i32)) -> Result<(), String> {
        self.last.set(expected);
        self.check(observed)
    }
}

#[derive(Clone, Debug)]
pub struct Compositor(PathBuf);

impl Compositor {
    pub fn connect() -> Result<Self, String> {
        let runtime = std::env::var_os("XDG_RUNTIME_DIR").ok_or("no Wayland runtime directory")?;
        let instance = std::env::var_os("HYPRLAND_INSTANCE_SIGNATURE").ok_or("no active Hyprland instance")?;
        Ok(Self(
            PathBuf::from(runtime).join("hypr").join(instance).join(".socket.sock"),
        ))
    }

    fn request(&self, request: &[u8]) -> Result<Vec<u8>, String> {
        let mut sock = UnixStream::connect(&self.0).map_err(err)?;
        sock.set_read_timeout(Some(Duration::from_millis(250))).map_err(err)?;
        sock.write_all(request).map_err(err)?;
        let mut result = Vec::new();
        sock.take(1 << 20).read_to_end(&mut result).map_err(err)?;
        Ok(result)
    }

    fn query<T: serde::de::DeserializeOwned>(&self, request: &[u8]) -> Result<T, String> {
        serde_json::from_slice(&self.request(request)?).map_err(err)
    }

    pub fn layout(&self) -> Result<Layout, String> {
        Layout::new(self.query(b"j/monitors")?)
    }

    fn snapshot(&self, layout: &Layout) -> Result<(Vec<Monitor>, Vec<Window>), String> {
        let monitors: Vec<Monitor> = self.query(b"j/monitors")?;
        if Layout::new(monitors.iter().map(|m| m.output.clone()).collect())? != *layout {
            return Err("display layout changed, restart Live".into());
        }
        let windows: Vec<Window> = self.query(b"j/clients")?;
        Ok((monitors, windows))
    }

    pub fn desktop(&self, layout: &Layout) -> Result<DesktopState, String> {
        #[derive(Deserialize)]
        struct Space {
            name: String,
            monitor: String,
        }
        let (monitors, mut windows) = self.snapshot(layout)?;
        let visible_windows = visible(layout, &monitors, &windows);
        windows.sort_by_key(|w| w.history as u32);
        let spaces: Vec<Space> = self.query(b"j/workspaces")?;
        let workspaces = spaces
            .into_iter()
            .filter_map(|space| {
                let display = layout.outputs.iter().position(|o| o.name == space.monitor)? as u32 + 1;
                let m = monitors.iter().find(|m| m.output.name == space.monitor)?;
                let active = if m.special_workspace.name.is_empty() {
                    &m.active_workspace
                } else {
                    &m.special_workspace
                };
                let visible = active.name == space.name;
                let windows = windows
                    .iter()
                    .filter(|w| w.mapped && !w.hidden && w.monitor == m.id && w.workspace.name == space.name)
                    .map(|w| (w.class.chars().take(128).collect(), w.handle()))
                    .collect();
                Some(WorkspaceInfo {
                    name: space.name,
                    display,
                    visible,
                    focused: visible && m.focused,
                    windows,
                })
            })
            .collect();
        Ok(DesktopState {
            applications: None,
            visible_windows,
            workspaces,
        })
    }

    fn dispatch(&self, cursor: &Cursor, action: String) -> Result<(), String> {
        cursor.check(self.cursor()?)?;
        if self.request(format!("/dispatch {action}").as_bytes())? != b"ok" {
            return Err("workspace or window unavailable".into());
        }
        // Only a successful focus dispatch may warp the cursor.
        cursor.last.set(self.cursor()?);
        Ok(())
    }

    fn activate(&self, cursor: &Cursor, layout: &Layout, space: &WorkspaceInfo) -> Result<(), String> {
        if space.focused {
            return Ok(());
        }
        let output = &layout.outputs[space.display as usize - 1].name;
        if !identifier(output) || !identifier(&space.name) {
            return Err("unsupported workspace name".into());
        }
        self.dispatch(cursor, format!(r#"hl.dsp.focus({{ monitor = "{output}" }})"#))?;
        let now = self.desktop(layout)?;
        if let Some(active) = now.workspaces.iter().find(|s| s.focused) {
            if active.name == space.name && active.display == space.display {
                return Ok(());
            }
            if let Some(special) = active.name.strip_prefix("special:") {
                if !identifier(special) {
                    return Err("unsupported special workspace".into());
                }
                self.dispatch(cursor, format!(r#"hl.dsp.workspace.toggle_special("{special}")"#))?;
                if self
                    .desktop(layout)?
                    .workspaces
                    .iter()
                    .any(|s| s.focused && s.name == space.name && s.display == space.display)
                {
                    return Ok(());
                }
            }
        }
        if let Ok(n) = space.name.parse::<u32>() {
            self.dispatch(cursor, format!("hl.dsp.focus({{ workspace = {n} }})"))?;
        } else if space.name.starts_with("special:") {
            self.dispatch(cursor, format!(r#"hl.dsp.focus({{ workspace = "{}" }})"#, space.name))?;
        } else {
            self.dispatch(
                cursor,
                format!(r#"hl.dsp.focus({{ workspace = "name:{}" }})"#, space.name),
            )?;
        }
        if !self
            .desktop(layout)?
            .workspaces
            .iter()
            .any(|s| s.focused && s.name == space.name && s.display == space.display)
        {
            return Err("workspace focus changed".into());
        }
        Ok(())
    }

    pub fn open(&self, cursor: &Cursor, layout: &Layout, name: &str) -> Result<String, String> {
        let desktop = self.desktop(layout)?;
        if let Some(space) = name.strip_prefix("workspace ") {
            let wanted = desktop
                .workspaces
                .iter()
                .find(|s| s.name == space)
                .ok_or("unknown workspace")?;
            self.activate(cursor, layout, wanted)?;
            return Ok(name.to_string());
        }
        if let Some(handle) = name.strip_prefix("window ") {
            let wanted = desktop
                .workspaces
                .iter()
                .find(|s| s.windows.iter().any(|(_, h)| h == handle))
                .ok_or("window closed")?;
            self.activate(cursor, layout, wanted)?;
            let (_, windows) = self.snapshot(layout)?;
            let window = windows
                .iter()
                .find(|w| w.mapped && !w.hidden && w.handle() == handle)
                .ok_or("window changed")?;
            self.focus_window(cursor, window)?;
            return Ok(window.class.to_string());
        }
        super::apps::launch(name)
    }

    fn focus_window(&self, cursor: &Cursor, window: &Window) -> Result<(), String> {
        if self.active()? == window.address {
            return Ok(());
        }
        let address = window.address.strip_prefix("0x").ok_or("unknown window")?;
        let address = u64::from_str_radix(address, 16).map_err(err)?;
        self.dispatch(
            cursor,
            format!(r#"hl.dsp.focus({{ window = "address:0x{address:x}" }})"#),
        )?;
        if self.active()? != window.address {
            return Err("could not focus the requested window".into());
        }
        Ok(())
    }

    pub fn focus(&self, cursor: &Cursor, layout: &Layout, target: &KeyboardTarget) -> Result<(), String> {
        if !self
            .desktop(layout)?
            .visible_windows
            .iter()
            .any(|w| w.handle == target.handle)
        {
            return Err("target window is no longer visible".into());
        }
        let windows: Vec<Window> = self.query(b"j/clients")?;
        let window = windows
            .iter()
            .find(|w| w.handle() == target.handle)
            .ok_or("target window changed")?;
        if self.active()? == window.address {
            return Ok(());
        }
        if !target.activate {
            return Err("keyboard focus changed".into());
        }
        self.focus_window(cursor, window)
    }

    pub fn cursor(&self) -> Result<(i32, i32), String> {
        #[derive(Deserialize)]
        struct Position {
            x: i32,
            y: i32,
        }
        let c: Position = self.query(b"j/cursorpos")?;
        Ok((c.x, c.y))
    }

    pub fn active(&self) -> Result<String, String> {
        #[derive(Deserialize)]
        struct Active {
            #[serde(default)]
            address: String,
        }
        Ok(self.query::<Active>(b"j/activewindow")?.address)
    }
}

fn identifier(name: &str) -> bool {
    !name.is_empty() && name.bytes().all(|c| c.is_ascii_alphanumeric() || b"-_.:".contains(&c))
}

pub fn err(e: impl std::fmt::Display) -> String {
    format!("Wayland Live: {e}")
}

#[derive(Deserialize)]
struct Workspace {
    name: String,
}

#[derive(Deserialize)]
#[serde(rename_all = "camelCase")]
struct Monitor {
    #[serde(flatten)]
    output: Output,
    id: i32,
    focused: bool,
    active_workspace: Workspace,
    special_workspace: Workspace,
}

#[derive(Deserialize)]
struct Window {
    address: String,
    pid: i32,
    at: [i32; 2],
    size: [i32; 2],
    monitor: i32,
    workspace: Workspace,
    mapped: bool,
    hidden: bool,
    class: String,
    title: String,
    #[serde(rename = "focusHistoryID")]
    history: i32,
}

impl Window {
    fn handle(&self) -> String {
        let mut h = DefaultHasher::new();
        (&self.address, self.pid, self.monitor, &self.workspace.name, &self.class).hash(&mut h);
        format!("{:016x}", h.finish())
    }
}

fn visible(layout: &Layout, monitors: &[Monitor], windows: &[Window]) -> Vec<VisibleWindow> {
    layout
        .outputs
        .iter()
        .enumerate()
        .filter_map(|(i, output)| {
            let monitor = monitors.iter().find(|m| m.output.name == output.name)?;
            let workspace = if monitor.special_workspace.name.is_empty() {
                &monitor.active_workspace
            } else {
                &monitor.special_workspace
            };
            let window = windows
                .iter()
                .filter(|w| w.monitor == monitor.id && w.mapped && !w.hidden && w.workspace.name == workspace.name)
                .min_by_key(|w| w.history as u32)?;
            Some(VisibleWindow {
                display: i as u32 + 1,
                handle: window.handle(),
                focused: window.history == 0,
                app: window.class.chars().take(128).collect(),
                title: window.title.chars().take(240).collect(),
                bounds: [
                    window.at[0] - layout.x,
                    window.at[1] - layout.y,
                    window.size[0],
                    window.size[1],
                ],
            })
        })
        .collect()
}

#[derive(Deserialize, Debug, Clone, PartialEq)]
pub struct Output {
    pub name: String,
    pub x: i32,
    pub y: i32,
    pub width: i32,
    pub height: i32,
    scale: f64,
    transform: i32,
}

#[derive(Debug, Clone, PartialEq)]
pub struct Layout {
    pub outputs: Vec<Output>,
    pub x: i32,
    pub y: i32,
    pub width: u32,
    pub height: u32,
}

impl Layout {
    fn new(mut outputs: Vec<Output>) -> Result<Self, String> {
        if outputs.is_empty()
            || outputs.iter().any(|o| {
                o.scale != 1.0
                    || o.transform != 0
                    || !(1..=16384).contains(&o.width)
                    || !(1..=16384).contains(&o.height)
                    || o.x.unsigned_abs() > 65536
                    || o.y.unsigned_abs() > 65536
            })
        {
            return Err("Live currently requires unrotated displays at scale 1".into());
        }
        outputs.sort_by_key(|o| (o.y, o.x));
        let x = outputs.iter().map(|o| o.x).min().unwrap();
        let y = outputs.iter().map(|o| o.y).min().unwrap();
        let width = (outputs.iter().map(|o| o.x + o.width).max().unwrap() - x) as u32;
        let height = (outputs.iter().map(|o| o.y + o.height).max().unwrap() - y) as u32;
        if u64::from(width) * u64::from(height) > 16_000_000 {
            return Err("desktop exceeds the 16 MP Freefall frame limit".into());
        }
        for (i, a) in outputs.iter().enumerate() {
            if outputs[..i]
                .iter()
                .any(|b| a.x < b.x + b.width && b.x < a.x + a.width && a.y < b.y + b.height && b.y < a.y + a.height)
            {
                return Err("overlapping outputs are not supported".into());
            }
        }
        Ok(Self {
            outputs,
            x,
            y,
            width,
            height,
        })
    }

    pub fn displays(&self) -> Vec<DisplayInfo> {
        self.outputs
            .iter()
            .enumerate()
            .map(|(i, o)| DisplayInfo {
                id: i as u32 + 1,
                width_pt: o.width as f64,
                height_pt: o.height as f64,
                origin: [o.x as f64, o.y as f64],
                scale: 1.0,
            })
            .collect()
    }

    pub fn relative(&self, x: f64, y: f64) -> Result<(u32, u32), String> {
        if !self
            .outputs
            .iter()
            .any(|o| x >= o.x as f64 && y >= o.y as f64 && x < (o.x + o.width) as f64 && y < (o.y + o.height) as f64)
        {
            return Err("target is outside the visible outputs".into());
        }
        Ok(((x - self.x as f64) as u32, (y - self.y as f64) as u32))
    }
}

#[cfg(test)]
pub fn dual_layout() -> Layout {
    Layout::new(
        serde_json::from_str(
            r#"[{"name":"DP-3","x":0,"y":0,"width":3440,"height":1440,"transform":0,"scale":1},
            {"name":"DP-1","x":760,"y":-1080,"width":1920,"height":1080,"transform":0,"scale":1}]"#,
        )
        .unwrap(),
    )
    .unwrap()
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn focus_dispatch_resyncs_only_its_own_warp() {
        use std::os::unix::net::UnixListener;
        let temp = tempfile::tempdir().unwrap();
        let c = Compositor(temp.path().join("mock.sock"));
        let socket = UnixListener::bind(&c.0).unwrap();
        let mock = std::thread::spawn(move || {
            for (request, response) in [
                ("j/cursorpos", r#"{"x":0,"y":0}"#),
                (r#"/dispatch hl.dsp.focus({ monitor = "DP-1" })"#, "ok"),
                ("j/cursorpos", r#"{"x":1000,"y":-540}"#),
                ("j/cursorpos", r#"{"x":1001,"y":-540}"#),
            ] {
                let (mut stream, _) = socket.accept().unwrap();
                let mut bytes = vec![0; request.len()];
                stream.read_exact(&mut bytes).unwrap();
                assert_eq!(bytes, request.as_bytes());
                stream.write_all(response.as_bytes()).unwrap();
            }
        });
        let cursor = Cursor::default();
        c.dispatch(&cursor, r#"hl.dsp.focus({ monitor = "DP-1" })"#.into())
            .unwrap();
        cursor.check((1000, -540)).unwrap();
        assert_eq!(
            c.dispatch(&cursor, "unexpected".into()).unwrap_err(),
            "user moved pointer"
        );
        mock.join().unwrap();
    }

    #[test]
    fn drag_across_a_gap_is_rejected_even_with_two_valid_ends() {
        use freefall_client_core::plan::{Held, PlannedEvent::*};
        let layout = dual_layout();
        let mut held = Held::default();
        held.apply(&MouseDown {
            button: freefall_client_core::lines::Button::Left,
        });
        let steps = crate::input::paced_pointer(&[MouseMove { x: 1.5, y: 1.5 }], &held, (800, -500));
        assert!(layout.relative(800.5, -499.5).is_ok());
        assert!(layout.relative(1.5, 1.5).is_ok());
        assert!(
            steps
                .iter()
                .any(|e| matches!(e, MouseMove { x, y } if layout.relative(*x, *y).is_err()))
        );
    }

    #[test]
    fn signed_layout_keeps_gaps_out_of_input() {
        let layout = dual_layout();
        assert_eq!((layout.width, layout.height), (3440, 2520));
        assert_eq!(layout.relative(760.5, -1079.5).unwrap(), (760, 0));
        assert_eq!(layout.relative(0.5, 0.5).unwrap(), (0, 1080));
        assert_eq!(layout.relative(3439.5, 1439.5).unwrap(), (3439, 2519));
        assert!(layout.relative(759.5, -1.).is_err());
        assert!(layout.relative(2680.5, -10.).is_err());
        assert!(layout.relative(f64::NAN, 0.).is_err());
    }

    #[test]
    fn only_a_visible_window_on_the_active_workspace_can_describe_the_screen() {
        let mut monitors: Vec<Monitor> = serde_json::from_str(
            r#"[{"name":"output","x":0,"y":0,"width":1000,"height":700,"transform":0,"scale":1,
            "id":4,"focused":true,"activeWorkspace":{"name":"20"},"specialWorkspace":{"name":""}}]"#,
        )
        .unwrap();
        let layout = Layout::new(vec![monitors[0].output.clone()]).unwrap();
        let windows:Vec<Window>=serde_json::from_str(
            r#"[{"monitor":4,"address":"0xacd","pid":315,"at":[10,25],"size":[980,660],"workspace":{"name":"20"},"mapped":true,"hidden":true,"class":"hidden","title":"Hidden","focusHistoryID":0},
            {"monitor":4,"address":"0xacd","pid":315,"at":[10,25],"size":[980,660],"workspace":{"name":"21"},"mapped":true,"hidden":false,"class":"other","title":"Other","focusHistoryID":1},
            {"monitor":4,"address":"0xacd","pid":315,"at":[10,25],"size":[980,660],"workspace":{"name":"20"},"mapped":true,"hidden":false,"class":"editor","title":"Current","focusHistoryID":2},
            {"monitor":4,"address":"0xacd","pid":315,"at":[10,25],"size":[980,660],"workspace":{"name":"special:test"},"mapped":true,"hidden":false,"class":"reader","title":"Overlay","focusHistoryID":3}]"#
        ).unwrap();
        let shown = visible(&layout, &monitors, &windows);
        assert_eq!(shown.len(), 1);
        assert_eq!(shown[0].title, "Current");
        assert!(!shown[0].focused);
        assert_eq!(shown[0].bounds, [10, 25, 980, 660]);
        monitors[0].special_workspace.name = "special:test".into();
        assert_eq!(visible(&layout, &monitors, &windows)[0].title, "Overlay");
    }
}
