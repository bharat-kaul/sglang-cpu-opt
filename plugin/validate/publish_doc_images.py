#!/usr/bin/env python3
"""Publish unchanged doc rasters on GitHub Pages; rewrite embeds to immutable URLs.

Build from pinned Git revisions, never uncommitted data. The output directory must
already exist (e.g. the gh-pages worktree). Existing content-addressed images stay
available for historical links. No model, benchmark or chart generator runs.
"""
import argparse
import hashlib
import html
import json
import os
from pathlib import Path, PurePosixPath
import re
import subprocess

from check_doc_images import (
    PAGES_ROOT, REPO, _HTML_IMG, _MD_IMG, _classify, _is_external,
    _iter_md_files, _local_image, _sha,
)


def git(*args):
    return subprocess.check_output(["git", "-C", REPO, *args])


def source_path(document, ref):
    if ref.startswith(PAGES_ROOT):
        match = re.fullmatch(re.escape(PAGES_ROOT) + r"images/([0-9a-f]{64})/([^?#]+)", ref)
        if not match:
            raise ValueError(f"Invalid Pages URL: {ref}")
        digest, path = match.groups()
    elif _is_external(ref):
        return None
    else:
        digest = None
        path = os.path.normpath(str(PurePosixPath(document).parent / ref.split("#")[0].split("?")[0]))
    if path.startswith("/") or "\\" in path or "%" in path or any(p in ("", ".", "..") for p in path.split("/")):
        raise ValueError(f"Unsafe image source: {ref}")
    return digest, path


def collect(refs):
    images, documents, sources = {}, {}, {}
    for ref in refs:
        commit = git("rev-parse", "--verify", ref + "^{commit}").decode().strip()
        sources[ref] = commit
        names = git("ls-tree", "-r", "--name-only", commit).decode().splitlines()
        pages = [name for name in names if name == "README.md" or (
            name.startswith("docs/") and name.endswith(".md") and "archive" not in PurePosixPath(name).parts)]
        for name in pages:
            text = git("show", f"{commit}:{name}").decode()
            used = []
            for pattern in (_MD_IMG, _HTML_IMG):
                for match in pattern.finditer(text):
                    source = source_path(name, match[1])
                    if source is None:
                        continue
                    expected, path = source
                    data = git("show", f"{commit}:{path}")
                    digest = hashlib.sha256(data).hexdigest()
                    if expected is not None and expected != digest:
                        raise ValueError(f"{ref}:{name}: hosted digest does not match {path}")
                    target = f"images/{digest}/{path}"
                    images[target] = data
                    used.append(target)
            if used:
                documents[f"{ref}:{name}"] = {"commit": commit, "page": name, "images": sorted(set(used))}
    return images, documents, sources


def build(output, refs):
    images, documents, sources = collect(refs)
    if not output.is_dir():
        raise ValueError("Output must be an existing site directory")
    # Validate every input before writing the publication.
    import tempfile
    with tempfile.TemporaryDirectory() as tmp:
        for target, data in images.items():
            candidate = Path(tmp) / "image"
            candidate.write_bytes(data)
            error = _classify(str(candidate))
            if error:
                raise ValueError(f"{target}: {error}")
            destination = output / target
            if destination.exists() and destination.read_bytes() != data:
                raise ValueError(f"Immutable asset conflict: {destination}")
    for target, data in images.items():
        destination = output / target
        destination.parent.mkdir(parents=True, exist_ok=True)
        destination.write_bytes(data)
    (output / ".nojekyll").write_text("")
    manifest = {"sources": sources, "documents": documents}
    (output / "publication.json").write_text(json.dumps(manifest, indent=2, sort_keys=True) + "\n")
    gallery = ['<!doctype html><html lang="en"><meta charset="utf-8">',
               '<meta name="viewport" content="width=device-width,initial-scale=1">',
               '<title>CPU optimization charts</title>',
               '<style>body{font:16px system-ui;max-width:1200px;margin:2rem auto;padding:1rem}'
               'img{max-width:100%;height:auto}summary{cursor:pointer}figure{margin:1rem 0}</style>',
               '<h1>CPU optimization charts</h1>',
               '<p>Unmodified repository images, hosted on GitHub Pages. '
               'Expand a report to view its charts. Source revisions are pinned.</p>']
    for key, item in documents.items():
        gallery.append(f'<details><summary>{html.escape(key)}</summary>')
        url = f"https://github.com/bharat-kaul/sglang-cpu-opt/blob/{item['commit']}/{item['page']}"
        gallery.append(f'<p><a href="{html.escape(url)}">Read source report</a></p>')
        for target in item["images"]:
            escaped = html.escape(target)
            gallery.append(f'<figure><img loading="lazy" src="{escaped}" alt="{html.escape(Path(target).name)}">'
                           f'<figcaption><a href="{escaped}">{html.escape(Path(target).name)}</a></figcaption></figure>')
        gallery.append("</details>")
    gallery.append("</html>")
    (output / "index.html").write_text("\n".join(gallery) + "\n")
    print(f"Built {len(images)} images across {len(documents)} report/branch pairs")


def rewrite(hosted_only=False):
    updates = {}
    for md in _iter_md_files():
        original = Path(md).read_text()

        def replace(match):
            if hosted_only and not match[1].startswith(PAGES_ROOT):
                return match[0]
            if match[1].startswith(PAGES_ROOT):
                _, relative = source_path(os.path.relpath(md, REPO), match[1])
                local = str(Path(REPO) / relative)
            else:
                local = _local_image(md, match[1])
            if local is None:
                return match[0]
            error = _classify(local)
            if error:
                raise ValueError(f"{md}: {match[1]}: {error}")
            relative = Path(local).relative_to(REPO).as_posix()
            url = PAGES_ROOT + f"images/{_sha(local)}/{relative}"
            return match[0].replace(match[1], url, 1)

        text = _MD_IMG.sub(replace, original)
        text = _HTML_IMG.sub(replace, text)
        if text != original:
            updates[md] = text
    for md, text in updates.items():
        Path(md).write_text(text)
    print(f"Updated image embeds in {len(updates)} documents; source rasters unchanged")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="action", required=True)
    command = sub.add_parser("build")
    command.add_argument("--output", type=Path, required=True)
    command.add_argument("--refs", nargs="+", required=True)
    sub.add_parser("rewrite")
    args = parser.parse_args()
    if args.action == "build":
        build(args.output, args.refs)
    else:
        rewrite()
