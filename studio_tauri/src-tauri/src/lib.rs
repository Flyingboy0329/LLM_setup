use serde::Serialize;
use std::io::{Read, Write};
use std::net::{SocketAddr, TcpListener, TcpStream};
use std::path::PathBuf;
use std::process::{Child, Command, Stdio};
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Mutex};
use std::time::{Duration, Instant};
use sysinfo::{Disks, System};
use tauri::menu::{Menu, MenuItem};
use tauri::tray::{MouseButton, MouseButtonState, TrayIconBuilder, TrayIconEvent};
use tauri::{LogicalSize, Manager, RunEvent, Size, State, WebviewWindow, WindowEvent};

#[cfg(target_os = "windows")]
use std::os::windows::process::CommandExt;

const SIDECAR_PORT: u16 = 18770;
const SENTINEL_PORT: u16 = 18779;
const SENTINEL_REQ: &[u8] = b"AI_DIRECTOR_SHOW\n";
const SENTINEL_ACK: &[u8] = b"AI_DIRECTOR_OK\n";
const DISK_REFRESH_INTERVAL: Duration = Duration::from_secs(12);
const NVIDIA_SMI_TIMEOUT: Duration = Duration::from_millis(2500);

static SHUTDOWN_SENT: AtomicBool = AtomicBool::new(false);

struct AtomicFlagGuard(Arc<AtomicBool>);

impl Drop for AtomicFlagGuard {
    fn drop(&mut self) {
        self.0.store(false, Ordering::SeqCst);
    }
}

#[derive(Serialize, Clone)]
pub struct GpuInfo {
    pub index: usize,
    pub name: String,
    pub util_pct: f32,
    pub vram_used_gb: f32,
    pub vram_total_gb: f32,
    pub temp_c: Option<f32>,
}

#[derive(Serialize, Clone)]
pub struct DiskInfo {
    pub mount: String,
    pub free_gb: f64,
    pub total_gb: f64,
    pub used_pct: f64,
}

#[derive(Serialize, Clone)]
pub struct SystemTelemetry {
    pub cpu_pct: f32,
    pub ram_used_gb: f64,
    pub ram_total_gb: f64,
    pub ram_pct: f64,
    pub gpus: Vec<GpuInfo>,
    pub disks: Vec<DiskInfo>,
}

struct DiskCache {
    disks: Disks,
    last_refresh: Option<Instant>,
    cached: Vec<DiskInfo>,
}

pub struct TelemetryState {
    sys: Arc<Mutex<System>>,
    disks: Arc<Mutex<DiskCache>>,
    gpu_in_flight: Arc<AtomicBool>,
    cached_gpus: Arc<Mutex<Vec<GpuInfo>>>,
}

pub struct SidecarState(Mutex<Option<Child>>);

fn localhost_addr(port: u16) -> SocketAddr {
    SocketAddr::from(([127, 0, 0, 1], port))
}

fn find_in_ancestors(rel_paths: &[&str]) -> Option<PathBuf> {
    let mut seeds: Vec<PathBuf> = Vec::new();
    if let Ok(exe) = std::env::current_exe() {
        if let Some(dir) = exe.parent() {
            seeds.push(dir.to_path_buf());
        }
    }
    if let Ok(cwd) = std::env::current_dir() {
        seeds.push(cwd);
    }
    for seed in seeds {
        let mut cur: Option<&std::path::Path> = Some(seed.as_path());
        for _ in 0..7 {
            let Some(dir) = cur else { break };
            for rel in rel_paths {
                let cand = dir.join(rel);
                if cand.exists() {
                    return Some(cand);
                }
            }
            cur = dir.parent();
        }
    }
    None
}

fn strip_verbatim_prefix(path: PathBuf) -> PathBuf {
    #[cfg(target_os = "windows")]
    {
        let raw = path.to_string_lossy();
        if let Some(rest) = raw.strip_prefix(r"\\?\UNC\") {
            return PathBuf::from(format!(r"\\{}", rest));
        }
        if let Some(rest) = raw.strip_prefix(r"\\?\") {
            return PathBuf::from(rest);
        }
    }
    path
}

fn resolve_python_exe(extra_roots: &[PathBuf]) -> String {
    for root in extra_roots {
        for rel in [
            ".venv-cpu-sensor/Scripts/python.exe",
            "../.venv-cpu-sensor/Scripts/python.exe",
        ] {
            let cand = root.join(rel);
            if cand.exists() {
                let abs = strip_verbatim_prefix(std::fs::canonicalize(&cand).unwrap_or(cand));
                return abs.to_string_lossy().to_string();
            }
        }
    }
    if let Some(found) = find_in_ancestors(&[".venv-cpu-sensor/Scripts/python.exe"]) {
        let abs = strip_verbatim_prefix(std::fs::canonicalize(&found).unwrap_or(found));
        return abs.to_string_lossy().to_string();
    }
    "python".to_string()
}

fn is_sidecar_listening() -> bool {
    TcpStream::connect_timeout(&localhost_addr(SIDECAR_PORT), Duration::from_millis(200)).is_ok()
}

fn spawn_python_sidecar() -> Option<Child> {
    if is_sidecar_listening() {
        eprintln!(
            "[sidecar] 127.0.0.1:{} already listening; skipping duplicate spawn.",
            SIDECAR_PORT
        );
        return None;
    }

    let raw_script = find_in_ancestors(&["sidecar/server.py", "studio_tauri/sidecar/server.py"])?;
    let script = strip_verbatim_prefix(std::fs::canonicalize(&raw_script).unwrap_or(raw_script));
    let sidecar_dir = script.parent()?;
    let studio_dir = strip_verbatim_prefix(sidecar_dir.parent()?.to_path_buf());
    let roots = [studio_dir.clone()];
    let py_exe = strip_verbatim_prefix(PathBuf::from(resolve_python_exe(&roots)))
        .to_string_lossy()
        .to_string();

    eprintln!(
        "[sidecar] spawning {} {} (cwd={})",
        py_exe,
        script.display(),
        studio_dir.display()
    );

    let mut cmd = Command::new(&py_exe);
    cmd.arg(&script);
    cmd.current_dir(&studio_dir);
    #[cfg(target_os = "windows")]
    {
        const CREATE_NO_WINDOW: u32 = 0x0800_0000;
        cmd.creation_flags(CREATE_NO_WINDOW);
    }
    match cmd.spawn() {
        Ok(child) => Some(child),
        Err(err) => {
            eprintln!(
                "[sidecar] failed to spawn {} {}: {}",
                py_exe,
                script.display(),
                err
            );
            None
        }
    }
}

fn notify_sidecar_shutdown_once() {
    if SHUTDOWN_SENT.swap(true, Ordering::SeqCst) {
        return;
    }
    if let Ok(mut stream) =
        TcpStream::connect_timeout(&localhost_addr(SIDECAR_PORT), Duration::from_millis(350))
    {
        let _ = stream.set_write_timeout(Some(Duration::from_millis(500)));
        let _ = stream.set_read_timeout(Some(Duration::from_millis(500)));
        let _ = stream.write_all(
            b"POST /api/shutdown HTTP/1.1\r\nHost: 127.0.0.1:18770\r\nContent-Length: 2\r\nContent-Type: application/json\r\nConnection: close\r\n\r\n{}",
        );
        let _ = stream.flush();
    }
}

fn shutdown_sidecar_child(child: &mut Child) {
    let deadline = Instant::now() + Duration::from_secs(3);
    while Instant::now() < deadline {
        match child.try_wait() {
            Ok(Some(_)) => return,
            Ok(None) => std::thread::sleep(Duration::from_millis(100)),
            Err(_) => break,
        }
    }

    #[cfg(target_os = "windows")]
    {
        const CREATE_NO_WINDOW: u32 = 0x0800_0000;
        let pid = child.id().to_string();
        let _ = Command::new("taskkill")
            .args(["/T", "/F", "/PID", &pid])
            .creation_flags(CREATE_NO_WINDOW)
            .stdout(Stdio::null())
            .stderr(Stdio::null())
            .status();
    }

    let _ = child.kill();
    let _ = child.wait();
}

fn read_minimize_to_tray_setting() -> bool {
    if let Some(cfg_path) = find_in_ancestors(&["config/settings.json"]) {
        if let Ok(raw) = std::fs::read_to_string(&cfg_path) {
            if let Ok(val) = serde_json::from_str::<serde_json::Value>(&raw) {
                if let Some(b) = val.get("minimize_to_tray").and_then(|v| v.as_bool()) {
                    return b;
                }
            }
        }
    }
    false
}

fn parse_nvidia_smi_output(text: &str) -> Vec<GpuInfo> {
    text.lines()
        .enumerate()
        .filter_map(|(idx, line)| {
            let parts: Vec<&str> = line.split(',').map(|s| s.trim()).collect();
            if parts.len() < 5 {
                return None;
            }
            let name = parts[0].replace("NVIDIA GeForce ", "");
            let util_pct = parts[1].parse::<f32>().unwrap_or(0.0);
            let used_mb = parts[2].parse::<f32>().unwrap_or(0.0);
            let total_mb = parts[3].parse::<f32>().unwrap_or(1.0).max(1.0);
            let temp_c = parts[4].parse::<f32>().ok();
            Some(GpuInfo {
                index: idx,
                name,
                util_pct,
                vram_used_gb: used_mb / 1024.0,
                vram_total_gb: total_mb / 1024.0,
                temp_c,
            })
        })
        .collect()
}

fn query_nvidia_gpus_bounded(
    gpu_in_flight: Arc<AtomicBool>,
    cached_gpus: Arc<Mutex<Vec<GpuInfo>>>,
) -> Vec<GpuInfo> {
    if gpu_in_flight
        .compare_exchange(false, true, Ordering::SeqCst, Ordering::SeqCst)
        .is_err()
    {
        return cached_gpus
            .lock()
            .map(|g| g.clone())
            .unwrap_or_default();
    }
    let _guard = AtomicFlagGuard(gpu_in_flight);

    let mut cmd = Command::new("nvidia-smi");
    cmd.args([
        "--query-gpu=name,utilization.gpu,memory.used,memory.total,temperature.gpu",
        "--format=csv,noheader,nounits",
    ]);
    cmd.stdout(Stdio::piped());
    cmd.stderr(Stdio::null());
    #[cfg(target_os = "windows")]
    {
        const CREATE_NO_WINDOW: u32 = 0x0800_0000;
        cmd.creation_flags(CREATE_NO_WINDOW);
    }

    let Ok(mut child) = cmd.spawn() else {
        return cached_gpus
            .lock()
            .map(|g| g.clone())
            .unwrap_or_default();
    };

    let deadline = Instant::now() + NVIDIA_SMI_TIMEOUT;
    let exited_status = loop {
        match child.try_wait() {
            Ok(Some(status)) => break Some(status),
            Ok(None) => {
                if Instant::now() >= deadline {
                    let _ = child.kill();
                    let _ = child.wait();
                    break None;
                }
                std::thread::sleep(Duration::from_millis(40));
            }
            Err(_) => {
                let _ = child.kill();
                let _ = child.wait();
                break None;
            }
        }
    };

    let Some(status) = exited_status else {
        return cached_gpus
            .lock()
            .map(|g| g.clone())
            .unwrap_or_default();
    };
    if !status.success() {
        return cached_gpus
            .lock()
            .map(|g| g.clone())
            .unwrap_or_default();
    }

    let mut stdout_buf = String::new();
    if let Some(mut out) = child.stdout.take() {
        let _ = out.read_to_string(&mut stdout_buf);
    }
    let parsed = parse_nvidia_smi_output(&stdout_buf);
    if let Ok(mut guard) = cached_gpus.lock() {
        *guard = parsed.clone();
    }
    parsed
}

fn collect_disks(disks: &Disks) -> Vec<DiskInfo> {
    disks
        .list()
        .iter()
        .filter_map(|d| {
            let total = d.total_space() as f64 / 1_073_741_824.0;
            if total < 1.0 {
                return None;
            }
            let free = d.available_space() as f64 / 1_073_741_824.0;
            let used_pct = ((total - free) / total) * 100.0;
            let mount = d.mount_point().to_string_lossy().replace('\\', "");
            Some(DiskInfo {
                mount,
                free_gb: free,
                total_gb: total,
                used_pct,
            })
        })
        .collect()
}

#[tauri::command]
async fn get_telemetry(state: State<'_, TelemetryState>) -> Result<SystemTelemetry, String> {
    let sys_arc = Arc::clone(&state.sys);
    let disks_arc = Arc::clone(&state.disks);
    let gpu_in_flight = Arc::clone(&state.gpu_in_flight);
    let cached_gpus = Arc::clone(&state.cached_gpus);

    let sys_handle = tauri::async_runtime::spawn_blocking(move || -> Result<_, String> {
        let (cpu_pct, ram_used_gb, ram_total_gb, ram_pct) = {
            let mut sys = sys_arc.lock().map_err(|e| e.to_string())?;
            sys.refresh_cpu_usage();
            sys.refresh_memory();

            let cpu_pct = sys.global_cpu_usage();
            let ram_total_gb = sys.total_memory() as f64 / 1_073_741_824.0;
            let ram_used_gb = sys.used_memory() as f64 / 1_073_741_824.0;
            let ram_pct = if ram_total_gb > 0.0 {
                (ram_used_gb / ram_total_gb) * 100.0
            } else {
                0.0
            };
            (cpu_pct, ram_used_gb, ram_total_gb, ram_pct)
        };

        let disks = {
            let mut dc = disks_arc.lock().map_err(|e| e.to_string())?;
            let needs_refresh = dc
                .last_refresh
                .map(|t| t.elapsed() >= DISK_REFRESH_INTERVAL)
                .unwrap_or(true);
            if needs_refresh {
                dc.disks.refresh(true);
                dc.cached = collect_disks(&dc.disks);
                dc.last_refresh = Some(Instant::now());
            }
            dc.cached.clone()
        };

        Ok((cpu_pct, ram_used_gb, ram_total_gb, ram_pct, disks))
    });

    let gpu_handle = tauri::async_runtime::spawn_blocking(move || {
        query_nvidia_gpus_bounded(gpu_in_flight, cached_gpus)
    });

    let (cpu_pct, ram_used_gb, ram_total_gb, ram_pct, disks) = sys_handle
        .await
        .map_err(|e| e.to_string())??;
    let gpus = gpu_handle.await.unwrap_or_default();

    Ok(SystemTelemetry {
        cpu_pct,
        ram_used_gb,
        ram_total_gb,
        ram_pct,
        gpus,
        disks,
    })
}

#[tauri::command]
fn set_compact_mode(window: WebviewWindow, compact: bool) -> Result<(), String> {
    if window.is_maximized().unwrap_or(false) {
        let _ = window.unmaximize();
    }
    let size = if compact {
        LogicalSize::new(480.0, 510.0)
    } else {
        LogicalSize::new(1340.0, 840.0)
    };
    window
        .set_size(Size::Logical(size))
        .map_err(|e| e.to_string())
}

fn probe_existing_instance() -> bool {
    let Ok(mut stream) =
        TcpStream::connect_timeout(&localhost_addr(SENTINEL_PORT), Duration::from_millis(300))
    else {
        return false;
    };
    let _ = stream.set_write_timeout(Some(Duration::from_millis(500)));
    let _ = stream.set_read_timeout(Some(Duration::from_millis(500)));
    if stream.write_all(SENTINEL_REQ).is_err() || stream.flush().is_err() {
        return false;
    }
    let mut ack = [0u8; 32];
    match stream.read(&mut ack) {
        Ok(n) if n > 0 => ack[..n].starts_with(b"AI_DIRECTOR_OK"),
        _ => false,
    }
}

#[cfg_attr(mobile, tauri::mobile_entry_point)]
pub fn run() {
    // Single-instance sentinel on localhost:18779 with handshake verification
    let single_listener = match TcpListener::bind(localhost_addr(SENTINEL_PORT)) {
        Ok(l) => Some(l),
        Err(_) => {
            if probe_existing_instance() {
                return;
            }
            eprintln!(
                "[single-instance] port {} occupied by another service; continuing startup.",
                SENTINEL_PORT
            );
            None
        }
    };

    let mut sys = System::new_all();
    sys.refresh_cpu_usage();
    let disks = Disks::new_with_refreshed_list();
    let initial_disks = collect_disks(&disks);
    let sidecar = spawn_python_sidecar();

    let app = tauri::Builder::default()
        .manage(TelemetryState {
            sys: Arc::new(Mutex::new(sys)),
            disks: Arc::new(Mutex::new(DiskCache {
                disks,
                last_refresh: Some(Instant::now()),
                cached: initial_disks,
            })),
            gpu_in_flight: Arc::new(AtomicBool::new(false)),
            cached_gpus: Arc::new(Mutex::new(Vec::new())),
        })
        .manage(SidecarState(Mutex::new(sidecar)))
        .invoke_handler(tauri::generate_handler![get_telemetry, set_compact_mode])
        .setup(move |app| {
            let handle = app.handle().clone();
            if let Some(listener) = single_listener {
                let h = handle.clone();
                std::thread::spawn(move || {
                    for mut stream in listener.incoming().flatten() {
                        let _ = stream.set_read_timeout(Some(Duration::from_millis(500)));
                        let _ = stream.set_write_timeout(Some(Duration::from_millis(500)));
                        let mut buf = [0u8; 64];
                        if let Ok(n) = stream.read(&mut buf) {
                            if buf[..n].starts_with(b"AI_DIRECTOR_SHOW") {
                                let _ = stream.write_all(SENTINEL_ACK);
                                let _ = stream.flush();
                                if let Some(win) = h.get_webview_window("main") {
                                    let _ = win.show();
                                    let _ = win.unminimize();
                                    let _ = win.set_focus();
                                }
                            }
                        }
                    }
                });
            }

            let show_i = MenuItem::with_id(app, "show", "顯示主視窗", true, None::<&str>)?;
            let quit_i =
                MenuItem::with_id(app, "quit", "結束程式 (含後端與 MCP)", true, None::<&str>)?;
            let menu = Menu::with_items(app, &[&show_i, &quit_i])?;
            let mut tray_builder = TrayIconBuilder::new()
                .menu(&menu)
                .tooltip("AI Director Studio 2.0")
                .on_menu_event(|app_h, event| match event.id.as_ref() {
                    "show" => {
                        if let Some(w) = app_h.get_webview_window("main") {
                            let _ = w.show();
                            let _ = w.unminimize();
                            let _ = w.set_focus();
                        }
                    }
                    "quit" => {
                        app_h.exit(0);
                    }
                    _ => {}
                })
                .on_tray_icon_event(|tray, event| {
                    if let TrayIconEvent::Click {
                        button: MouseButton::Left,
                        button_state: MouseButtonState::Up,
                        ..
                    } = event
                    {
                        let app_h = tray.app_handle();
                        if let Some(w) = app_h.get_webview_window("main") {
                            let _ = w.show();
                            let _ = w.unminimize();
                            let _ = w.set_focus();
                        }
                    }
                });
            if let Some(icon) = app.default_window_icon().cloned() {
                tray_builder = tray_builder.icon(icon);
            }
            let _ = tray_builder.build(app)?;
            Ok(())
        })
        .on_window_event(|window, event| {
            if let WindowEvent::CloseRequested { api, .. } = event {
                if read_minimize_to_tray_setting() {
                    api.prevent_close();
                    let _ = window.hide();
                }
            }
        })
        .build(tauri::generate_context!())
        .expect("error while building AI Director Studio");

    app.run(|app_handle, event| {
        if let RunEvent::Exit = event {
            notify_sidecar_shutdown_once();
            if let Some(state) = app_handle.try_state::<SidecarState>() {
                if let Ok(mut guard) = state.0.lock() {
                    if let Some(mut child) = guard.take() {
                        shutdown_sidecar_child(&mut child);
                    }
                }
            }
        }
    });
}
