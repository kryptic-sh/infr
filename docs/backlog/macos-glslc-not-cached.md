# CI's macOS `glslc` install has no cached fallback

2026-11-11.

`.github/actions/install-glslc` retries on every OS and keeps a cached copy on
Linux and Windows. On macOS a Homebrew or GitHub Packages outage longer than the
retries fails the job, and with it a release. `brew install` fetches its formula
index even with the bottle on disk, so the thing to try is caching the installed
`shaderc`, `glslang` and `spirv-tools` kegs and relinking them.

Also never run: the two fallback paths on Linux and Windows (feed down with an
older entry; a cached copy that does not install).

Known issue:
[A package-feed outage fails the `glslc` install, and the run](../known-issues.md#a-package-feed-outage-fails-the-glslc-install-and-the-run).
