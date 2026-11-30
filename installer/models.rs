use anyhow::{Context, Result, bail};
use std::{path::Path, process::Command};

fn download_htdemucs(python: &Path) -> Result<()> {
    println!("\nHTDemucs model");

    let code = r#"
from pathlib import Path
import yaml
from huggingface_hub import snapshot_download, try_to_load_from_cache

repo = "adefossez/HTDemucs"
snapshot = snapshot_download(repo_id=repo)
config = try_to_load_from_cache(repo, "htdemucs.yaml")
if not isinstance(config, str) or not Path(config).is_file():
    raise RuntimeError("HTDemucs config missing after download")
data = yaml.safe_load(Path(config).read_text(encoding="utf-8"))
signatures = data.get("models", [])
if not signatures:
    raise RuntimeError("No model signatures in HTDemucs config")
for signature in signatures:
    checkpoint = try_to_load_from_cache(repo, f"{signature}.safetensors")
    if not isinstance(checkpoint, str) or not Path(checkpoint).is_file():
        raise RuntimeError(f"HTDemucs checkpoint missing: {signature}")
print(f"HTDemucs snapshot: {snapshot}")
print(f"Verified checkpoints: {len(signatures)}")
"#;

    let output = Command::new(python)
        .arg("-c")
        .arg(code)
        .output()
        .context("Could not launch Hugging Face model downloader")?;

    if !output.status.success() {
        bail!(
            "HTDemucs download failed:\n{}{}",
            String::from_utf8_lossy(&output.stdout),
            String::from_utf8_lossy(&output.stderr)
        );
    }

    println!("{}", String::from_utf8_lossy(&output.stdout));
    Ok(())
}

pub async fn setup(root: &Path) -> Result<()> {
    let runtime = super::runtime::setup(root)?;
    setup_with_python(root, Path::new(&runtime.python)).await
}

pub async fn setup_with_python(_root: &Path, python: &Path) -> Result<()> {
    if !python.is_file() {
        bail!("Demucs Python interpreter not found: {}", python.display());
    }
    download_htdemucs(python)?;
    println!(
        "\nHTDemucs model is ready. Beat analysis checkpoints are managed and verified by madmom-infer in its runtime cache."
    );
    Ok(())
}
