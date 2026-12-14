import base64
import hashlib
import json
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
import unittest


class DocImageTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)
        self.tools = self.root / "plugin/validate"
        self.tools.mkdir(parents=True)
        self.plots = self.root / "docs/plots"
        self.plots.mkdir(parents=True)
        for name in ("check_doc_images.py", "bump_chart.py", "publish_doc_images.py"):
            shutil.copyfile(Path(__file__).with_name(name), self.tools / name)
        self.png = base64.b64decode(
            "iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAQAAAC1HAwCAAAAC0lEQVR42mP8/x8AAwMCAO+jRZkAAAAASUVORK5CYII="
        )
        self.names = ("dsv4_baseline_emr_gnr_v1.png", "dsv4_socket_walltime_v1.png")
        for name in self.names:
            (self.plots / name).write_bytes(self.png)
        self.readme = self.root / "README.md"
        self.page = self.root / "docs/e2e-wall-time.md"
        for path, prefix in ((self.readme, "docs/plots/"), (self.page, "plots/")):
            path.write_text(
                "<!-- dsv4-comparison:start -->\n"
                + "\n".join(f"![chart]({prefix}{name})" for name in self.names)
                + "\n<!-- dsv4-comparison:end -->\n"
            )
        self.manifest = self.plots / ".image-manifest.json"

    def run_tool(self, name="check_doc_images.py", *args):
        return subprocess.run(
            [sys.executable, str(self.tools / name), *args],
            cwd=self.root, capture_output=True, text=True,
        )

    def test_shared_charts_pass_and_readme_only_drift_fails(self):
        self.assertEqual(self.run_tool().returncode, 0)
        newer = self.names[0].replace("v1", "v2")
        (self.plots / newer).write_bytes(self.png)
        self.readme.write_text(self.readme.read_text().replace(self.names[0], newer))
        result = self.run_tool()
        self.assertNotEqual(result.returncode, 0)
        self.assertIn("different comparison charts", result.stdout)

    def test_missing_duplicate_and_reversed_markers_fail(self):
        original = self.readme.read_text()
        start, end = "<!-- dsv4-comparison:start -->", "<!-- dsv4-comparison:end -->"
        for text in (original.replace(start, ""), start + original, end + original.replace(end, "")):
            with self.subTest(text=text):
                self.readme.write_text(text)
                self.assertNotEqual(self.run_tool().returncode, 0)

    def test_readme_image_validation_and_reject_without_manifest_write(self):
        self.assertEqual(self.run_tool("check_doc_images.py", "--update").returncode, 0)
        before = self.manifest.read_bytes()
        self.readme.write_text(self.readme.read_text() + "\n![extra](docs/plots/extra.svg)\n")
        (self.plots / "extra.svg").write_text('<svg xmlns="http://www.w3.org/2000/svg"/>')
        result = self.run_tool("check_doc_images.py", "--update")
        self.assertNotEqual(result.returncode, 0)
        self.assertIn("SVG", result.stdout)
        self.assertEqual(self.manifest.read_bytes(), before)

    def test_update_cannot_bypass_version_bump(self):
        self.assertEqual(self.run_tool("check_doc_images.py", "--update").returncode, 0)
        before = self.manifest.read_bytes()
        (self.plots / self.names[0]).write_bytes(self.png + b"changed")
        result = self.run_tool("check_doc_images.py", "--update")
        self.assertNotEqual(result.returncode, 0)
        self.assertIn("STALE-CACHE", result.stdout)
        self.assertEqual(self.manifest.read_bytes(), before)

    def test_bump_updates_both_pages_and_propagates_failures(self):
        result = self.run_tool("bump_chart.py", str(self.plots / self.names[0]))
        self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
        newer = self.names[0].replace("v1", "v2")
        for path in (self.readme, self.page):
            self.assertIn(newer, path.read_text())
            self.assertNotIn(self.names[0], path.read_text())
        self.assertIn(f"docs/plots/{newer}", json.loads(self.manifest.read_text()))
        self.assertEqual(self.run_tool().returncode, 0)
        self.assertNotEqual(self.run_tool("bump_chart.py", str(self.plots / "missing.png")).returncode, 0)
        self.readme.write_text(self.readme.read_text() + "\n![broken](missing.png)\n")
        result = self.run_tool("bump_chart.py", str(self.plots / self.names[1]))
        self.assertNotEqual(result.returncode, 0)
        self.assertIn("missing file", result.stdout)

    def test_pages_urls_keep_local_integrity_checks(self):
        result = self.run_tool("publish_doc_images.py", "rewrite")
        self.assertEqual(result.returncode, 0, result.stderr)
        url = "https://bharat-kaul.github.io/sglang-cpu-opt/images/"
        digest = hashlib.sha256(self.png).hexdigest()
        self.assertIn(url + digest + "/docs/plots/", self.readme.read_text())
        self.assertEqual(self.run_tool("check_doc_images.py", "--update").returncode, 0)
        before = self.manifest.read_bytes()
        original = self.page.read_text()
        for replacement in ("0" * 64, digest + "/.."):
            self.page.write_text(original.replace(digest, replacement))
            result = self.run_tool("check_doc_images.py", "--update")
            self.assertNotEqual(result.returncode, 0)
            self.assertEqual(self.manifest.read_bytes(), before)
        self.page.write_text(original)
        (self.plots / self.names[0]).write_bytes(self.png + b"changed")
        self.assertNotEqual(self.run_tool().returncode, 0)
        # Refreshing hosted hashes must not bypass the filename-version invariant.
        self.assertEqual(self.run_tool("publish_doc_images.py", "rewrite").returncode, 0)
        self.assertIn("STALE-CACHE", self.run_tool().stdout)
        result = self.run_tool("bump_chart.py", str(self.plots / self.names[0]))
        self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
        self.assertEqual(self.run_tool().returncode, 0)

    def test_hosted_rewrite_is_idempotent_and_atomic_on_missing_source(self):
        self.assertEqual(self.run_tool("publish_doc_images.py", "rewrite").returncode, 0)
        before = self.readme.read_bytes()
        self.assertEqual(self.run_tool("publish_doc_images.py", "rewrite").returncode, 0)
        self.assertEqual(before, self.readme.read_bytes())
        self.page.write_text(self.page.read_text() + "\n![missing](plots/missing.png)\n")
        self.assertNotEqual(self.run_tool("publish_doc_images.py", "rewrite").returncode, 0)
        self.assertEqual(before, self.readme.read_bytes())

    def test_build_preserves_png_bytes_and_rejects_missing_before_writing(self):
        for command in (
            ["git", "init", "-q"], ["git", "add", "."],
            ["git", "-c", "user.name=Test", "-c", "user.email=test@example.invalid",
             "commit", "-qm", "fixture"],
        ):
            subprocess.run(command, cwd=self.root, check=True, capture_output=True)
        site = self.root / "site"
        site.mkdir()
        result = self.run_tool("publish_doc_images.py", "build", "--output", str(site), "--refs", "HEAD")
        self.assertEqual(result.returncode, 0, result.stderr)
        digest = hashlib.sha256(self.png).hexdigest()
        self.assertEqual((site / "images" / digest / "docs/plots" / self.names[0]).read_bytes(), self.png)
        self.assertTrue((site / ".nojekyll").exists())
        self.readme.write_text(self.readme.read_text() + "\n![missing](docs/plots/missing.png)\n")
        subprocess.run(["git", "add", "README.md"], cwd=self.root, check=True)
        subprocess.run(["git", "-c", "user.name=Test", "-c", "user.email=test@example.invalid",
                        "commit", "-qm", "broken"], cwd=self.root, check=True)
        empty = self.root / "rejected"
        empty.mkdir()
        result = self.run_tool("publish_doc_images.py", "build", "--output", str(empty), "--refs", "HEAD")
        self.assertNotEqual(result.returncode, 0)
        self.assertEqual(list(empty.iterdir()), [])


if __name__ == "__main__":
    unittest.main()
