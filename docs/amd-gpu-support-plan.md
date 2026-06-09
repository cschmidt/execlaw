# Plan: AMD GPU (ROCm) support in execlaw

> Status: **draft / not started** — design approved, implementation deferred.

## Context

execlaw runs all inference on operator hardware via vendor-aware backends, but
v1 ships only NVIDIA (vLLM/CUDA), Intel Arc (OpenVINO), and Apple (Ollama/Metal)
paths. AMD GPUs are **detected** today but deliberately routed to CPU — there are
no ROCm presets, no device passthrough, and a test that locks the CPU fallback in.

The operator has a **Radeon RX 7900 XT (Navi 31, gfx1100/RDNA3, 24 GB, PCI
`1002:744c`)** with a working host ROCm stack (`rocminfo`/`rocm-smi` respond,
`/dev/kfd` + `/dev/dri/renderD128` present, `amdgpu` loaded). Goal: make **LLM +
full voice (STT + TTS)** run on this card end-to-end.

**Why this is mostly additive:** the control plane is GPU-agnostic; the voice
backends speak OpenAI-compatible HTTP (`/v1/audio/transcriptions`,
`/v1/audio/speech`), so a ROCm image that exposes the same endpoint drops in with
**zero Rust client changes**. Detection (`GpuVendor::Amd`, PCI `0x1002`) and vendor
parsing (`parse_gpu_vendor("amd")`) already exist. The work is: container
passthrough + env, presets, and three in-repo inference images.

## Decisions (locked with operator)

- **Scope:** end-to-end working now, not placeholders.
- **Images:** author in-repo Dockerfiles under the `execlaw/` namespace.
- **STT:** `whisper.cpp` built with `WHISPER_HIPBLAS=1`, fronting its native
  OpenAI-compatible server. Chosen because the operator's own prior benchmark
  (`~/projects/whisperx-test/AMD_GPU_RESULTS.md`) proved **CTranslate2/faster-whisper
  — the engine the current CUDA preset uses — is broken on ROCm**, while low-latency
  short-utterance serving favors whisper.cpp over the heavier PyTorch path.
  Smoke-test the HIP build first; fall back to a PyTorch-ROCm + HF-transformers
  server (the operator's proven `rocm6.4`-wheel recipe) if the build fights gfx1100.

## Workstream 1 — Enable AMD detection feature

- `vendor/hardware-query/Cargo.toml:54` — add `amd` to the `default` feature
  (currently `["nvidia","monitoring"]`). ROCm detection there is via system calls;
  no new deps. Verify `detect()` in `crates/container-manager/src/hardware.rs`
  still maps the 7900 XT to `GpuVendor::Amd` with this feature on.

## Workstream 2 — Container passthrough + env (`crates/container-manager/src/service.rs`)

- **Passthrough arm** at the `match (spec.gpu_vendor, spec.gpu_id)` (`service.rs:489`,
  the `_ => {}` at `:526`): add an `(Some(GpuVendor::Amd), _)` arm that binds both
  ROCm device nodes via `DeviceMapping` (mirroring the existing Intel `/dev/dri`
  arm at `:520`):
  - `/dev/kfd` (compute) — `rwm`
  - `/dev/dri` (render nodes, incl. `renderD128`) — `rwm`
- **`group_add`** — `HostConfig` (`service.rs:569`) currently sets no `group_add`;
  add `group_add: Some(vec!["video".into(), "render".into()])` when the AMD arm is
  active. `/dev/kfd` + `renderD128` are owned by the `render`/`video` groups, so
  without this every ROCm container fails permission-denied on the GPU. (Resolve
  to GIDs if names don't work inside the image.)
- **Env injection** — in `spec_from_row` (`crates/server/src/backend_supervisor.rs`,
  where `env` is built before the `ServiceSpec` at `:382`): when
  `gpu_vendor == Some(GpuVendor::Amd)`, push `HSA_OVERRIDE_GFX_VERSION=11.0.0`.
  Harmless on gfx1100 (already 11.0.0) and future-proofs other RDNA3 SKUs
  (7800/7700/7600) that masquerade as 11.0.0. `ServiceSpec.env` already flows to
  the container (`service.rs:588`).
- Update the existing test alongside the NVIDIA spawn test (`service.rs:~1490`)
  with an AMD spawn case asserting the device binds + `group_add`.

## Workstream 3 — Backend presets (`crates/server/src/backend_presets.rs`)

- Add `Amd` to `PresetVendor` (`:49`) + its `as_str()` (`"amd"`, `:57`).
- Add ROCm preset rows in `all_presets()` (`:217`) for all four slots, reusing the
  existing field helpers (`vllm_model_field`, `whisper_model_size_field`):
  - **Standard / Small (LLM):** `service-vllm`, image `execlaw/service-vllm-rocm:v1`
    (see WS4 on why local-built rather than upstream). Keep the `qwen3_coder`
    tool-parser + prefix-caching args; drop/relax `--gpu-memory-utilization` only
    if RDNA3 needs it.
  - **VoiceStt:** `service-whisper-stt`, image `execlaw/service-whisper-rocm:v1`.
  - **VoiceTts:** `service-kokoro-tts`, image `execlaw/service-kokoro-rocm:v1`.
- **Recommendation logic** (`presets_for`, `:415`): add `GpuVendor::Amd` to the
  `has_supported_gpu` check (`:424`) and add an `"amd"` arm to the per-preset
  `recommended` match (`:431`).
- **Flip the locked test** `presets_for_recommends_cpu_on_amd_only_host` (`:595`):
  an AMD-only host must now recommend the AMD preset, not CPU. Update its comment.

## Workstream 4 — In-repo inference images (built on the gfx1100 host)

Pattern: one Dockerfile per backend at repo root (mirrors `Dockerfile.runner`),
each exposing the OpenAI-compatible endpoint the existing Rust client already calls.
All run on system ROCm 7.x; `HSA_OVERRIDE_GFX_VERSION` is injected by WS2.

- **`Dockerfile.vllm-rocm` → `execlaw/service-vllm-rocm:v1`** — start from the
  prebuilt `rocm/vllm` image and smoke-test on gfx1100. RDNA3 has no flash-attn;
  set the appropriate attention backend env (e.g. disable Triton/CK FA) per the
  vLLM ROCm docs. **Gate:** if the prebuilt image lacks gfx1100, build from vLLM's
  `Dockerfile.rocm` with `BUILD_FA="0"` (documented RDNA3 path). Serves
  `/v1/chat/completions` on container port 8000 (unchanged client contract).
- **`Dockerfile.whisper-rocm` → `execlaw/service-whisper-rocm:v1`** — build
  `whisper.cpp` with `WHISPER_HIPBLAS=1`, run `whisper-server` exposing
  `POST /v1/audio/transcriptions` (multipart) to match
  `crates/server/src/voice_clients/whisper.rs:110`. **Smoke-test gate:** if the HIP
  build fails on gfx1100, fall back to a thin FastAPI server over the operator's
  proven `torch==2.8.0+rocm6.4` + HF-transformers recipe (no diarization needed —
  voice mode is short single-speaker utterances, which sidesteps the pyannote/cuDNN
  patches in the whisperx-test notes).
- **`Dockerfile.kokoro-rocm` → `execlaw/service-kokoro-rocm:v1`** — Kokoro-FastAPI
  on ONNX Runtime's ROCm execution provider (`onnxruntime-rocm`), serving
  `POST /v1/audio/speech` `{input, voice}` to match
  `crates/server/src/voice_clients/kokoro.rs:151`. This is already the exact
  contract execlaw expects (it's modeled on Kokoro-FastAPI).

## Workstream 5 — Docs

- `README.md` GPU table (~`:158`): add an **AMD ROCm** row (RX 7000-series / RDNA3,
  ≥16 GB, `service-*-rocm`).
- Brief `docs/` note on the ROCm host prerequisites (`amdgpu`/`/dev/kfd`, user in
  `render`/`video` groups) and building the three images.

## Verification

1. **Unit/build:** `cargo test -p execlaw-container-manager -p execlaw-server`
   — new AMD spawn test (device binds + `group_add`) and the flipped
   `presets_for` AMD-recommendation test pass. `cargo build` with the
   `hardware-query` `amd` feature on.
2. **Detection:** run the setup preflight; confirm the 7900 XT surfaces as
   `GpuVendor::Amd` and the wizard now recommends the ROCm preset (not CPU).
3. **Images, per backend** — build each Dockerfile on the host, then `docker run`
   with `--device=/dev/kfd --device=/dev/dri --group-add video --group-add render
   -e HSA_OVERRIDE_GFX_VERSION=11.0.0` and curl the endpoint:
   - vLLM: `curl /v1/chat/completions` returns a completion; `rocm-smi` shows GPU%.
   - Whisper: `curl -F file=@clip.wav /v1/audio/transcriptions` returns a transcript.
   - Kokoro: `curl -d '{"input":"hello","voice":...}' /v1/audio/speech` returns audio.
4. **End-to-end:** through execlaw — pick the AMD presets in Settings → Runners,
   confirm the supervisor spawns each container with GPU passthrough (no
   CrashLooping), then run a chat turn and a full voice round-trip (mic → STT →
   LLM → TTS). Watch `rocm-smi` to confirm all three hit the GPU.

## Risks / open items

- **vLLM on RDNA3** is the least-certain piece (FA disabled; prebuilt image may not
  target gfx1100) — gated with a `BUILD_FA=0` local-build fallback.
- **whisper.cpp HIP build** on gfx1100 — gated with the transformers-ROCm fallback.
- `--batch-size`/VRAM tuning per the whisperx-test notes (24 OOMs a 20 GB card;
  the 7900 XT has 24 GB but keep batch conservative).
- No GPU CI exists (tests are opt-in via `EXECLAW_E2E_DOCKER=1`); image validation
  stays manual on the host.
