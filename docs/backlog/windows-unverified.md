# Windows: checks nobody has made

2026-09-23.

Nothing here is known to be broken.

- **Closing the console window during a long generation** should drain and
  exit 143. `CTRL_CLOSE_EVENT` cannot be generated from a program, so only the
  mapping is tested (`infr_plat::signal`). Do it by hand.
- **The f16 rounding probe on NVIDIA and Intel.** `arm_f16_rounding` armed on
  RDNA2 under AMD's Windows driver only. No other vendor's driver is recorded as
  having armed it, so none has compiled a patched kernel. Look for its log line.
- **Nested job objects.** `windows_job::probe` reads the immediate job; a
  tighter job around it is not counted. Needs a design and a test.
- **The page file.** Whether the host budget should also clamp `ullAvailPhys` by
  `ullAvailPageFile` is undecided.
- **Application Verifier** needs elevation and was not run; the job tests passed
  under AddressSanitizer, which does not check Win32 handle use.
- **Emoji typed at the console:** whether the model gets the right bytes. The
  console's screen buffer cannot show them, so check the prompt's token ids.
- **Broader Q4_K performance and portability coverage.** The packed-word
  `native_gemm_mmq_q4_k.comp` optimization has only been measured on cached
  Qwen3-0.6B Q4_K_M with the Windows AMD RDNA2 iGPU. Other small models,
  drivers, vendors and Linux GPU execution remain unverified. The whole ignored
  GPU suite was not run, since its dGPU-sized probes can exceed the iGPU
  watchdog, and the selected parity suites do not cover every tile variant.
  Decode results were mixed, so no decode improvement is established. Figures:
  `docs/perf/devices/raphael-amdwin-ddr5-6000-64gb.md` at `8922bc0a9~1`, "Packed
  Q4_K follow-up (2026-10-08)".

- **`%Z` in `strftime_now` under a non-English display language.** From the
  UCRT's source, a localized zone name that is not ASCII makes `%Z` fail, and a
  template that uses it does not render (`crates/infr-plat/src/localtime.rs`).
  CI runs it only with an ASCII `TZ`; no cached template is known to use it. If
  it fails, take the name from `wcsftime` or `GetTimeZoneInformation` and
  convert it to UTF-8 in Rust.
