# Maintainers: making a release

This page is for whoever publishes a version. It builds on [development](development.md) (the wheel and the
release files) and does not repeat it.

## Version numbers

The version is written in two places that must agree: `__version__` in `loupmd/__init__.py` and `LOUP_VERSION` in
`include/loupmd.h`. `CHANGELOG.md` has a section per version.

## Release files

```bash
tools/release/make_release.sh            # the release files of HEAD
tools/release/make_release.sh v0.0.9     # of a tag or a commit
```

This writes `dist/release-<version>-<commit>/` with the wheel, a source tarball (`git archive` of the commit) and
`SHA256SUMS`, and runs `twine check --strict` on the wheel. It never uploads. There is no source distribution: an
sdist could not build the CUDA library on a user's machine, so the wheel is the package.

Two builds of one commit give libraries of different bytes; the build is not reproducible bit for bit. Test the
wheel you upload: install it into a new environment and run `loupmd doctor`, `loupmd bench --quick` and
`loupmd validate`.

## Publishing

Publishing a version takes four steps, in this order. PyPI never accepts a second file with the name of one it
has had, so a mistake found after the upload needs a new version number.

1. Tag the commit the wheel was built from: `git tag -a v0.0.9 -m "LoupMD 0.0.9"`.
2. Upload the wheel to PyPI with an API token of the project:
   `python -m twine upload dist/release-<version>-<commit>/loupmd-<version>-*.whl`.
3. Push the branch and the tag. The tag is where the source of the LGPL library is offered (`NOTICE.md`). A push of
   the release branch that touches the documentation sources rebuilds the site
   ([development](development.md#build-this-site)); a tag push does not.
4. Make the GitHub release from the same folder, so that it holds the file that is on PyPI:

    ```bash
    gh release create v0.0.9 --verify-tag --title "LoupMD 0.0.9" --notes-file notes.md \
        dist/release-<version>-<commit>/*
    ```

Then install by name into a new environment (`pip install "loupmd[export]"`) and run the checks above once more.
