use anyhow::{Context, Result, bail};
use serde::Deserialize;
use std::{env, path::Path, process::Command};

#[derive(Debug, Deserialize)]
struct RuntimeResult {
    python: String,
    action: String,
    #[serde(default)]
    report: String,
}

pub fn setup(root: &Path, demucs_python: Option<&Path>) -> Result<PathBuf> {
    let configured = env::var_os("MADMOM_PYTHON").map(std::path::PathBuf::from);
    let bootstrap = configured
        .as_deref()
        .filter(|path| path.is_file())
        .or(demucs_python)
        .ok_or_else(|| anyhow::anyhow!("Python 3 is required to provision madmom-infer"))?;
    let script = root.join("scripts/setup_madmom_runtime.py");
    let mut command = Command::new(bootstrap);
    command
        .arg(&script)
        .arg("--ensure")
        .arg("--json")
        .arg("--app-root")
        .arg(root);
    if let Some(python) = demucs_python {
        command.arg("--candidate-python").arg(python);
    }
    let output = command
        .current_dir(root)
        .output()
        .context("Could not execute madmom-infer runtime setup")?;
    if !output.status.success() {
        bail!(
            "madmom-infer runtime setup failed:\n{}{}",
            String::from_utf8_lossy(&output.stdout),
            String::from_utf8_lossy(&output.stderr)
        );
    }
    let result: RuntimeResult = serde_json::from_slice(&output.stdout)
        .context("Invalid JSON returned by madmom-infer runtime setup")?;
    if !Path::new(&result.python).is_file() {
        bail!(
            "Selected madmom-infer Python does not exist: {}",
            result.python
        );
    }
    println!("madmom-infer runtime action: {}", result.action);
    println!("Selected madmom-infer Python: {}", result.python);
    if !result.report.is_empty() {
        println!("{}", result.report);
    }
    Ok(result.python.into())
}

use std::path::PathBuf;
