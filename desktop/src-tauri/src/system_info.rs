use serde::Serialize;

#[derive(Serialize)]
#[serde(rename_all = "camelCase")]
pub struct SystemSnapshot {
    chip: Option<String>,
    memory_bytes: Option<u64>,
    logical_cores: Option<usize>,
    renderer: Option<RendererSample>,
}

#[derive(Default, Serialize)]
#[serde(rename_all = "camelCase")]
struct RendererSample {
    cpu_percent: f64,
    resident_bytes: u64,
}

pub fn sample(worker_pid: Option<u32>) -> SystemSnapshot {
    let mut snapshot = SystemSnapshot {
        chip: None,
        memory_bytes: None,
        logical_cores: std::thread::available_parallelism().ok().map(usize::from),
        renderer: None,
    };

    #[cfg(target_os = "macos")]
    {
        if let Some(info) = command_output(
            "/usr/sbin/sysctl",
            &["-n", "machdep.cpu.brand_string", "hw.memsize"],
        ) {
            let mut lines = info.lines();
            snapshot.chip = lines.next().map(str::to_owned);
            snapshot.memory_bytes = lines.next().and_then(|size| size.parse().ok());
        }
        snapshot.renderer = worker_pid.and_then(renderer_sample);
    }

    #[cfg(not(target_os = "macos"))]
    let _ = worker_pid;

    snapshot
}

#[cfg(target_os = "macos")]
fn command_output(path: &str, args: &[&str]) -> Option<String> {
    let output = std::process::Command::new(path).args(args).output().ok()?;
    if !output.status.success() {
        return None;
    }
    String::from_utf8(output.stdout).ok()
}

#[cfg(target_os = "macos")]
fn renderer_sample(root: u32) -> Option<RendererSample> {
    struct Process {
        pid: u32,
        parent: u32,
        cpu: f64,
        resident_kib: u64,
    }

    let output = command_output("/bin/ps", &["-ax", "-o", "pid=,ppid=,%cpu=,rss="])?;
    let processes: Vec<_> = output
        .lines()
        .filter_map(|line| {
            let mut columns = line.split_whitespace();
            Some(Process {
                pid: columns.next()?.parse().ok()?,
                parent: columns.next()?.parse().ok()?,
                cpu: columns.next()?.parse().ok()?,
                resident_kib: columns.next()?.parse().ok()?,
            })
        })
        .collect();

    let renderer = processes.iter().find(|process| process.pid == root)?;
    let mut sample = RendererSample {
        cpu_percent: renderer.cpu,
        resident_bytes: renderer.resident_kib * 1024,
    };
    // Stable Audio runs in a child of the Python bridge. Include its CPU and RSS.
    let mut parents = vec![root];
    while let Some(pid) = parents.pop() {
        for child in processes.iter().filter(|process| process.parent == pid) {
            sample.cpu_percent += child.cpu;
            sample.resident_bytes += child.resident_kib * 1024;
            parents.push(child.pid);
        }
    }
    Some(sample)
}
