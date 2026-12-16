use super::layout::err;
use freefall_client_core::protocol::Application;
use gio::glib::SpawnFlags;
use gio::prelude::*;
use gio::{AppInfo, AppLaunchContext, DesktopAppInfo};

fn permitted(id: &str) -> bool {
    id.ends_with(".desktop")
        && id.len() <= 240
        && !id.starts_with(['-', '.'])
        && !id.contains(['/', '\\'])
        && !id.chars().any(char::is_control)
}

pub fn catalog() -> Vec<Application> {
    let defaults = [
        ("browser", AppInfo::default_for_uri_scheme("https")),
        ("email", AppInfo::default_for_uri_scheme("mailto")),
        ("file manager", AppInfo::default_for_type("inode/directory", false)),
        ("text editor", AppInfo::default_for_type("text/plain", false)),
        ("PDF viewer", AppInfo::default_for_type("application/pdf", false)),
        ("image viewer", AppInfo::default_for_type("image/png", false)),
    ];
    let mut entries: Vec<_> = AppInfo::all()
        .into_iter()
        .filter_map(|entry| {
            let app = entry.downcast::<DesktopAppInfo>().ok()?;
            let id = app.id()?;
            if !app.should_show() || !permitted(&id) {
                return None;
            }
            Some(Application {
                defaults: defaults
                    .iter()
                    .filter(|(_, other)| other.as_ref().and_then(|a| a.id()).as_ref() == Some(&id))
                    .map(|(role, _)| role.to_string())
                    .collect(),
                id: id.into(),
                name: app.name().chars().take(128).collect(),
                generic: app.generic_name().unwrap_or_default().chars().take(128).collect(),
                class: app.startup_wm_class().unwrap_or_default().chars().take(128).collect(),
                categories: app.categories().unwrap_or_default().chars().take(192).collect(),
            })
        })
        .collect();
    entries.sort_by_cached_key(|app| app.name.to_lowercase());
    entries
}

pub fn launch(id: &str) -> Result<String, String> {
    if !permitted(id) {
        return Err("select an installed desktop application".into());
    }
    let app = DesktopAppInfo::new(id)
        .filter(|app| app.should_show() && app.id().as_deref() == Some(id))
        .ok_or("application no longer available")?;
    // A launched application must not keep the Live protocol pipes open.
    app.launch_uris_as_manager(
        &[],
        None::<&AppLaunchContext>,
        SpawnFlags::SEARCH_PATH | SpawnFlags::STDOUT_TO_DEV_NULL | SpawnFlags::STDERR_TO_DEV_NULL,
        None,
        None,
    )
    .map_err(err)?;
    Ok(app.name().into())
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn only_desktop_ids() {
        assert!(permitted("org.example.Test.desktop"));
        for bad in [
            "../bad.desktop",
            "/tmp/file.desktop",
            "env",
            "--bad.desktop",
            "x.desktop\n",
        ] {
            assert!(!permitted(bad));
        }
    }
}
