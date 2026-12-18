#!/usr/bin/env python3
"""Content-hashed object cache for reproducible Docker wheel builds.

`git archive` stamps every extracted source file with the commit timestamp, which defeats
plain `make` mtime incremental builds across releases. This helper keys each `.o` file by
the SHA-256 of: compile flags + source file + every local header listed in its `.d` dep file.

Modes:
  restore <cache_dir> <obj_dir> <key_salt>
      Copies any cached `.o` / `.d` files whose source+header+flag hash matches current tree,
      and touches `.o` newer than sources so `make` skips recompiling unchanged TUs.
  save <cache_dir> <obj_dir> <key_salt>
      Saves newly compiled `.o` / `.d` files and their hash manifests into `<cache_dir>`.
"""
from __future__ import annotations

import hashlib
import os
import re
import shutil
import sys
from pathlib import Path


def _parse_deps(d_path: Path, root: Path) -> list[Path]:
    if not d_path.is_file():
        return []
    txt = d_path.read_text(encoding="utf-8", errors="ignore")
    txt = txt.replace("\\\n", " ")
    if ":" not in txt:
        return []
    rhs = txt.split(":", 1)[1]
    deps: list[Path] = []
    for tok in re.split(r"\s+", rhs.strip()):
        if not tok:
            continue
        p = Path(tok)
        if p.is_absolute():
            # Only hash repo-local headers (system headers are pinned by the Docker image tag).
            try:
                rel = p.resolve().relative_to(root)
                deps.append(rel)
            except ValueError:
                continue
        else:
            deps.append(p)
    return sorted(set(deps))


def _hash_files(root: Path, rel_paths: list[Path], salt: str) -> str | None:
    h = hashlib.sha256()
    h.update(salt.encode("utf-8"))
    h.update(b"\0")
    for rel in rel_paths:
        full = root / rel
        if not full.is_file():
            return None
        h.update(rel.as_posix().encode("utf-8"))
        h.update(b"\0")
        h.update(full.read_bytes())
        h.update(b"\0")
    return h.hexdigest()


def main() -> int:
    if len(sys.argv) != 5 or sys.argv[1] not in ("restore", "save"):
        print("usage: obj_cache.py <restore|save> <cache_dir> <obj_dir> <key_salt>", file=sys.stderr)
        return 2
    mode, cache_s, obj_s, salt = sys.argv[1:]
    root = Path.cwd().resolve()
    cache_dir = Path(cache_s)
    obj_dir = Path(obj_s)
    cache_dir.mkdir(parents=True, exist_ok=True)
    obj_dir.mkdir(parents=True, exist_ok=True)

    # Also key on Makefile itself so flag changes invalidate everything safely.
    mf_hash = hashlib.sha256((root / "Makefile").read_bytes()).hexdigest() if (root / "Makefile").is_file() else ""
    full_salt = f"{salt}|makefile={mf_hash}"

    if mode == "restore":
        hits = 0
        misses = 0
        for meta in sorted(cache_dir.rglob("*.meta")):
            rel = meta.relative_to(cache_dir).with_suffix("")
            c_obj = cache_dir / (rel.as_posix() + ".o")
            c_dep = cache_dir / (rel.as_posix() + ".d")
            if not c_obj.is_file() or not c_dep.is_file():
                continue
            lines = meta.read_text(encoding="utf-8").splitlines()
            if len(lines) < 2:
                continue
            saved_hash = lines[0].strip()
            dep_rels = [Path(x) for x in lines[1:] if x.strip()]
            cur_hash = _hash_files(root, dep_rels, full_salt)
            if cur_hash == saved_hash:
                dst_obj = obj_dir / (rel.as_posix() + ".o")
                dst_dep = obj_dir / (rel.as_posix() + ".d")
                dst_obj.parent.mkdir(parents=True, exist_ok=True)
                shutil.copy2(c_obj, dst_obj)
                shutil.copy2(c_dep, dst_dep)
                os.utime(dst_obj, None)  # ensure newer than git-archive source mtimes
                hits += 1
            else:
                misses += 1
        print(f"[obj-cache] restore {obj_dir}: {hits} hit(s), {misses} invalidated")
        return 0

    saved = 0
    for d_path in sorted(obj_dir.rglob("*.d")):
        o_path = d_path.with_suffix(".o")
        if not o_path.is_file():
            continue
        rel = o_path.relative_to(obj_dir).with_suffix("")
        deps = _parse_deps(d_path, root)
        if not deps:
            continue
        h = _hash_files(root, deps, full_salt)
        if h is None:
            continue
        c_obj = cache_dir / (rel.as_posix() + ".o")
        c_dep = cache_dir / (rel.as_posix() + ".d")
        c_meta = cache_dir / (rel.as_posix() + ".meta")
        c_obj.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(o_path, c_obj)
        shutil.copy2(d_path, c_dep)
        c_meta.write_text("\n".join([h] + [p.as_posix() for p in deps]) + "\n", encoding="utf-8")
        saved += 1
    print(f"[obj-cache] save {obj_dir}: {saved} object(s) cached")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
