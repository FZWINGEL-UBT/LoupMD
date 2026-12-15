# Author Review & Pre-Submission Governance Checklist (Path A Flagship Manuscript)

> **Working note — excluded from public arXiv delivery tarball.**
> Complete every `[confirmation needed]` item below before uploading `output/LoupMD-flagship-arXiv.tar.gz` or submitting to a peer-reviewed journal (JCTC / CPC / Nature Comput. Sci.).

---

## 1. Authorship, Affiliations, Email & Credit

- **[Author/Affiliation/Email confirmation needed — Byline]:** The current title page lists `Fabian Zwingel` (`University of Bayreuth, Bayreuth, Germany`, `fabian.zwingel@uni-bayreuth.de`) based on repository commit/package metadata. Confirm:
  - Full final co-author list, exact spelling, author order, and written consent of every co-author, including PI **Johannes Margraf** and benchmark contributors **Nils Goennheimer** and **Karlo Sovic** (whose names appear in the ecosystem benchmark history; commit history does not determine authorship).
  - Exact department / institute name(s), postal address(es), ORCID identifier(s), and corresponding-author email(s).
  - Note: `analysis/package.py` now permits `@uni-bayreuth.de` emails (fixing the earlier regex trap that blocked all emails); if a co-author uses another institutional domain, add that domain to `ALLOWED_EMAIL_DOMAINS` in `analysis/package.py`.

## 2. Funding, Compute Acknowledgements & Licensing

- **[Grant confirmation needed]:** Replace the `\pending{CONFIRM_ACKNOWLEDGMENTS}` block in `tex/discussion.tex` with exact funding agency names, grant numbers, institutional HPC/workstation acknowledgements, and any required conflict-of-interest statements.
- **[License confirmation needed]:** Select the arXiv submission license (e.g., CC BY 4.0 or arXiv non-exclusive perpetual license) and confirm license headers for the accompanying benchmark scripts and CSV/JSON supplement (the compiled `loupmd` runtime library itself is licensed under `GPL-2.0-only`, with component licenses documented in `NOTICE.md`).

## 3. Data Provenance & Zero Private-Redistribution Risk

- **Zero private `Benchmark_loup` tables or Materials Project CIFs:** Unlike the earlier `paper/arxiv/` draft, this flagship Path A manuscript uses **exclusively self-built periodic structures** (`ase.build` \sto{}, \nacl{}, and self-built/equilibrated liquid water) and **exclusively fresh benchmarks** executed on ONE immutable SHA-256-pinned fixed `loupmd` wheel across exclusive datacenter and workstation GPUs. No redistribution clearance for private `MargrafGroup/Benchmark_loup` data or Materials Project CIFs is required.
- **Exact binary & checkpoint provenance:** Confirm the pinned wheel SHA-256, git commit SHA, and model checkpoint digests in `tables/tabs2_provenance.tex` match the final released tag before journal/arXiv upload.

## 4. Generative AI Disclosure & Human Responsibility

- `tex/discussion.tex` includes a compliant human-responsibility disclosure stating that generative AI coding assistants (OpenAI Codex and Google Antigravity agents) assisted with software engineering, mathematical verification, benchmark scripting, figure generation, and drafting, while the human authors independently reviewed, verified, and retain full responsibility for all scientific claims, proofs, code, data, and text (per arXiv, ACS, Elsevier, and Nature Portfolio guidelines). Confirm wording matches institutional and target-venue policy before signing off.

## 5. Final Verification & Packaging Commands (WSL)

```bash
cd /mnt/d/Margraf/LoupMD-manuscript/paper/flagship
make deliver
```

Verify before submission:
1. `analysis/verify_paper.py` prints `ALL CHECKS PASSED.` (`0` LaTeX errors, `0` BibTeX warnings, `0` overfull `\hbox`es, `0` NaN/Inf cells, `0` unresolved `\pending{}` markers, single pinned wheel SHA-256, and verified `output/SHA256SUMS`).
2. Visually inspect `output/pdf/LoupMD-flagship.pdf` and every generated figure PDF.
3. Confirm `output/SUBMISSION.txt` lists primary category `physics.comp-ph` and cross-lists `cond-mat.mtrl-sci` and `physics.chem-ph`, with abstract length $\le 1\,920$ ASCII characters.
