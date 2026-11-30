import subprocess
import tempfile
import unittest
from pathlib import Path

from setup_madmom_runtime import CHECK, MARKER, ensure_runtime


class MadmomRuntimeSetupTests(unittest.TestCase):
    def test_reuses_a_compatible_existing_interpreter_without_installing(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            python = root / "custom/bin/python"
            python.parent.mkdir(parents=True)
            python.touch()
            calls = []

            def run(command, **kwargs):
                calls.append(command)
                return subprocess.CompletedProcess(command, 0, "MADMOM_INFER_FOUND\n", "")

            result = ensure_runtime(
                root,
                configured_python=str(python),
                which=lambda _name: None,
                run=run,
            )
            self.assertEqual(result["action"], "reused")
            self.assertEqual(Path(result["python"]), python)
            self.assertIn(CHECK, calls[0])
            self.assertEqual(len(calls), 1)
            self.assertFalse((root / "data/runtime/madmom").exists())

    def test_installs_only_in_a_new_managed_runtime_when_no_candidate_matches(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            created = []

            def create_venv(path):
                created.append(path)
                (path / "bin").mkdir(parents=True)
                (path / "bin/python").touch()

            def run(command, **kwargs):
                if command[1:3] == ["-m", "pip"]:
                    return subprocess.CompletedProcess(command, 0, "installed", "")
                return subprocess.CompletedProcess(command, 0, "MADMOM_INFER_FOUND", "")

            result = ensure_runtime(
                root,
                runtime_dir=Path("data/runtime/madmom"),
                which=lambda _name: None,
                run=run,
                create_venv=create_venv,
            )
            runtime = root / "data/runtime/madmom"
            self.assertEqual(result["action"], "created")
            self.assertEqual(created, [runtime])
            self.assertTrue((runtime / MARKER).is_file())
            self.assertIn("Installed and verified madmom-infer 0.2.0", result["report"])

    def test_does_not_touch_unmanaged_runtime_directory(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            runtime = root / "existing"
            runtime.mkdir()
            sentinel = runtime / "keep.txt"
            sentinel.write_text("untouched", encoding="utf-8")
            with self.assertRaisesRegex(RuntimeError, "left untouched"):
                ensure_runtime(root, runtime_dir=runtime, which=lambda _name: None)
            self.assertEqual(sentinel.read_text(encoding="utf-8"), "untouched")


if __name__ == "__main__":
    unittest.main()
