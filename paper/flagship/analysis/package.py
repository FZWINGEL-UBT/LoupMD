"""Package the flagship LoupMD manuscript for arXiv and archival verification.

Fixes the email regex trap from the earlier draft: confirmed institutional
corresponding-author emails (e.g., @uni-bayreuth.de) are explicitly permitted
while accidental personal machine paths, credentials, private files, and any
unresolved \\pending{} markers are strictly blocked.
"""
from __future__ import annotations

import argparse
import gzip
import hashlib
import io
from pathlib import Path
import re
import subprocess
import tarfile


ROOT = Path(__file__).resolve().parent.parent
BUILD_TEX = ROOT / "build" / "tex"
OUT_DIR = ROOT / "output"

TITLE = "LoupMD: High-Throughput, Multi-Million-Atom Molecular Dynamics for Pretrained MACE Foundation Models on a Single GPU"
AUTHORS = "Fabian Zwingel"
ALLOWED_EMAIL_DOMAINS = ("uni-bayreuth.de",)
EPOCH = 1797292800


def sha256_bytes(b: bytes) -> str:
    return hashlib.sha256(b).hexdigest()


def validate_entry(name: str, data: bytes) -> None:
    if (
        re.search(r"[^-a-zA-Z0-9._/]", name)
        or Path(name).is_absolute()
        or ".." in Path(name).parts
        or name.startswith(".")
        or not data
    ):
        raise ValueError(f"Invalid archive member path: {name}")

    deny_ext = (".dll", ".exe", ".so", ".cubin", ".whl", ".model", ".loup", ".cif", ".log", ".pem", ".key")
    if name.endswith(deny_ext):
        raise ValueError(f"Disallowed binary/private attachment: {name}")

    if name.endswith(".pdf"):
        if not data.startswith(b"%PDF-") or b"/JavaScript" in data:
            raise ValueError(f"Suspicious PDF content: {name}")
        return

    if name.endswith(".npz"):
        return

    text = data.decode("utf-8")

    # Block private filesystem paths, URLs, and credentials
    secret_or_path = re.compile(
        r"(/(?:home|mnt)/|[A-Za-z]:[\\/](?:Users|Margraf)|file:/{2}|github_pat_|ghp_[A-Za-z0-9]|"
        r"AKIA[A-Z0-9]{16}|Bearer [A-Za-z0-9]|-{5}BEGIN )",
        re.IGNORECASE,
    )
    m = secret_or_path.search(text)
    if m is not None:
        line = text.count("\n", 0, m.start()) + 1
        raise ValueError(f"Non-public path or credential {m.group(0)!r} in {name}:{line}")

    # Allow institutional corresponding-author emails; block unexpected personal emails
    for em in re.finditer(r"([a-z0-9_.-]+)@([a-z0-9_.-]+\.[a-z]{2,})", text, re.IGNORECASE):
        domain = em.group(2).lower()
        if not any(domain == d or domain.endswith("." + d) for d in ALLOWED_EMAIL_DOMAINS):
            line = text.count("\n", 0, em.start()) + 1
            raise ValueError(f"Unapproved email address {em.group(0)!r} in {name}:{line}")


def add_member(archive: dict[str, bytes], name: str, content: Path | str | bytes) -> None:
    if name in archive:
        raise ValueError(f"Duplicate archive member: {name}")
    if isinstance(content, Path):
        if content.is_symlink() or not content.is_file():
            raise ValueError(f"Not a regular file: {content}")
        raw = content.read_bytes()
    elif isinstance(content, str):
        raw = content.encode("utf-8")
    else:
        raw = content
    validate_entry(name, raw)
    archive[name] = raw


def plain_abstract() -> str:
    raw = (ROOT / "tex" / "abstract.tex").read_text(encoding="utf-8")
    text = raw.replace(r"\par\smallskip", "\n")
    text = " ".join(text.split())
    # Thin-space thousands separator (5\,000 -> 5,000) before unit thin spaces (80\,GB -> 80 GB)
    text = re.sub(r"(?<=\d)\\,(?=\d{3}\b)", ",", text)
    replacements = [
        (r"\textbf{LoupMD}", "LoupMD"),
        (r"\loupmd{}", "LoupMD"),
        (r"\loupmd", "LoupMD"),
        (r"\sto{}", "SrTiO3"),
        (r"\sto", "SrTiO3"),
        (r"\water{}", "H2O"),
        (r"\uatom{}", "us/atom-step"),
        (r"\nsday{}", "ns/day"),
        (r"\msunit{}", "meV/Angstrom^3"),
        (r"\sunit{}", "eV/Angstrom^3"),
        (r"\mfunit{}", "meV/Angstrom"),
        (r"\funit{}", "eV/Angstrom"),
        (r"\runit{}", "meV/(atom*ps)"),
        (r"\AA{}", "Angstrom"),
        (r"\%", "%"),
        (r"\,", " "),
        ("~", " "),
        ("---", " -- "),
        ("--", "-"),
        (r"$10^4$--$10^5$", "10^4-10^5"),
        (r"$10^4$-$10^5$", "10^4-10^5"),
        (r"$O(N^{2/3})$", "O(N^(2/3))"),
        (r"$O(\Delta t^2)$", "O(dt^2)"),
        (r"$8.86\times 10^{-5}$", "8.86 x 10^-5"),
    ]
    for k, v in replacements:
        text = text.replace(k, v)
    text = re.sub(r"\$([\d.]+)\\times\s*10\^\{(-?\d+)\}\$", r"\1 x 10^\2", text)
    text = re.sub(r"\$([\d.]+)\$-\$([\d.]+)\\times\$", r"\1-\2x", text)
    text = re.sub(r"\$([\d.]+)-([\d.]+)\\times\$", r"\1-\2x", text)
    text = re.sub(r"\$\\le\s*([\d.]+)\\times\$", r"<= \1x", text)
    text = re.sub(r"\$<([\d.]+)\\times\$", r"<\1x", text)
    text = re.sub(r"\$([\d.]+)\\times\$", r"\1x", text)
    text = text.replace(r"$\times$", "x")
    text = re.sub(r"\$([\d.]+)\$", r"\1", text)
    text = re.sub(r"\s+", " ", text).strip()
    if re.search(r"\\pending\{|\bTBD\b|placeholder", text, re.IGNORECASE):
        raise ValueError("Unresolved placeholder in abstract.tex")
    if not text.isascii() or re.search(r"[\\{}$]", text) or len(text) > 1920:
        raise ValueError(f"Abstract fails arXiv plain-text rules (len={len(text)}): {text}")
    return text


def build_arxiv_sources() -> dict[str, bytes]:
    archive: dict[str, bytes] = {}
    seen_tex: set[str] = set()

    def inline_table(match: re.Match[str]) -> str:
        rel = match.group(1)
        src = ROOT / (rel if rel.endswith(".tex") else f"{rel}.tex")
        return src.read_text(encoding="utf-8").rstrip()

    def collect_tex(rel_path: str) -> None:
        if rel_path in seen_tex:
            return
        seen_tex.add(rel_path)
        src = ROOT / rel_path
        text = src.read_text(encoding="utf-8")
        text = re.sub(r"\\tabinput\{([^}]+)\}", inline_table, text)
        if r"\csname @@input\endcsname" in text:
            raise ValueError(f"Raw \\csname @@input\\endcsname found in {rel_path}; use \\tabinput{{...}}")
        if re.search(r"\\pending\{|\bTBD\b|\bTODO\b|placeholder|\\write18", text, re.IGNORECASE):
            raise ValueError(f"Unresolved placeholder or unsafe command in {rel_path}")
        if rel_path == "tex/main.tex":
            text = re.sub(r"\\makeatletter\n\\newcommand\{\\tabinput\}.*?\n\\makeatother\n", "", text)
            text = text.replace(r"\input{tex/abstract}", (ROOT / "tex" / "abstract.tex").read_text(encoding="utf-8").strip())
        for part in re.findall(r"\\input\{([^}]+)\}", text):
            child = part if part.endswith(".tex") else f"{part}.tex"
            collect_tex(child)
        for fig in re.findall(r"\\includegraphics(?:\[.*?\])?\{([^}]+)\}", text):
            if fig not in archive:
                add_member(archive, fig, ROOT / fig)
        # Place main.tex at root of arXiv tarball
        out_name = "main.tex" if rel_path == "tex/main.tex" else rel_path
        add_member(archive, out_name, text)

    collect_tex("tex/main.tex")
    add_member(archive, "main.bbl", BUILD_TEX / "main.bbl")
    add_member(archive, "bib/references.bib", ROOT / "bib" / "references.bib")

    # Include compact public CSV summary data under anc/ (excludes internal billing/session logs)
    anc_members: dict[str, bytes] = {}
    for p in sorted((ROOT / "data").glob("**/*_summary.csv")):
        if p.is_file():
            rel = p.relative_to(ROOT).as_posix()
            add_member(anc_members, rel, p)
    for rel, raw in anc_members.items():
        add_member(archive, f"anc/{rel}", raw)
    if anc_members:
        anc_sums = "".join(f"{sha256_bytes(b)}  {k}\n" for k, b in sorted(anc_members.items()))
        add_member(archive, "anc/SHA256SUMS", anc_sums)
    return archive


def make_tar_gz(members: dict[str, bytes]) -> bytes:
    buf = io.BytesIO()
    with gzip.GzipFile(filename="", fileobj=buf, mode="wb", mtime=0, compresslevel=9) as gz:
        with tarfile.open(fileobj=gz, mode="w", format=tarfile.USTAR_FORMAT) as tar:
            for name, raw in sorted(members.items()):
                ti = tarfile.TarInfo(name)
                ti.mode = 0o644
                ti.mtime = EPOCH
                ti.size = len(raw)
                tar.addfile(ti, io.BytesIO(raw))
    return buf.getvalue()


def main() -> int:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--dry-run", action="store_true", help="Skip archive creation (check metadata/log only).")
    args = p.parse_args()

    pdf = BUILD_TEX / "main.pdf"
    if not pdf.is_file():
        raise FileNotFoundError(f"Compiled PDF not found at {pdf}; run `make article` first.")
    info = subprocess.check_output(["pdfinfo", str(pdf)], text=True)
    pages = int(re.search(r"Pages:\s*(\d+)", info)[1])

    arxiv_src = build_arxiv_sources()
    n_figs = sum(1 for k in arxiv_src if k.endswith(".pdf"))
    n_tabs = sum(
        b.count(rb"\begin{table}") + b.count(rb"\begin{longtable}")
        for k, b in arxiv_src.items()
        if k.endswith(".tex")
    )
    abs_txt = plain_abstract()

    submission = (
        f"Title\n{TITLE}\n\n"
        f"Authors (confirm full byline, affiliations, email, and ORCID in AUTHOR_REVIEW.md)\n{AUTHORS}\n\n"
        f"Abstract\n{abs_txt}\n\n"
        f"Comments\n{pages} pages, {n_figs} figures, {n_tabs} tables. "
        "Public benchmark summary CSV datasets and SHA-256 checksums included in ancillary files.\n\n"
        "Primary category\nphysics.comp-ph (Computational Physics)\n\n"
        "Cross-list categories\n"
        "cond-mat.mtrl-sci (Materials Science)\n"
        "physics.chem-ph (Chemical Physics)\n"
    )

    if args.dry_run:
        print(f"[package] Dry-run OK: {pages} pp, {n_figs} figs, {n_tabs} tables, {len(abs_txt)} abstract chars.")
        return 0

    outputs = {
        "pdf/LoupMD-flagship.pdf": pdf.read_bytes(),
        "LoupMD-flagship-arXiv.tar.gz": make_tar_gz(arxiv_src),
        "SUBMISSION.txt": submission.encode("utf-8"),
    }
    manifest = "".join(f"{sha256_bytes(b)}  {k}\n" for k, b in sorted(outputs.items())).encode("utf-8")
    outputs["SHA256SUMS"] = manifest

    (OUT_DIR / "pdf").mkdir(parents=True, exist_ok=True)
    for rel, raw in sorted(outputs.items()):
        (OUT_DIR / rel).write_bytes(raw)
        print(f"output/{rel:34s} {len(raw):10d} bytes  {sha256_bytes(raw)[:16]}")
    print(f"[package] Packaged {len(arxiv_src)} files into output/LoupMD-flagship-arXiv.tar.gz ({pages} pp).")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
