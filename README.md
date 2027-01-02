# chopin-apusys

Compile and run neural graphs and quantized LLMs on the MediaTek MT6891 (`chopin`) APUSYS (`MDLA_1_5` and `VPU`) and `Cortex-A78` (`ARMv8.2-A SDOT` + `NEON`) directly from Linux or on-device, with no NDK and no proprietary binaries distributed.

[![License: GPL v3](https://img.shields.io/badge/License-GPL_3.0-0060DF?style=flat&logo=gnu&logoColor=white&labelColor=202124)](https://www.gnu.org/licenses/gpl-3.0)

`apudrv` is a freestanding ARM64 C11 binary linked only against `/system/lib64/libc.so` and `/system/lib64/libdl.so`, loading `/vendor/lib64/libneuron_adapter.so` and `/vendor/lib64/mt6893/libneuron_runtime.5.so` at runtime when using the NPU or VPU.

## Tested Hardware & Runtime

- Device: Poco X3 GT (`chopin`, MT6891, MIUI 14 `V14.0.6.0.TKPMIXM` with AOSP, kernel `4.14.357-openela`)
- Neuron devices: `dev[0]=mtk-gpu`, `dev[1]=mtk-dsp` (`VPU`), `dev[2]=mtk-mdla` (`MDLA_1_5`)
- Runtime version: `libneuron_runtime.5.so` `5.1.2`
- Probed `mtk-mdla` ops: `conv2d_f16`, `conv2d_u8`, `conv2d_perch`, `dwconv_f16`, `fc_f16`, `fc_u8`, `add_f16`, `mul_f16`, `logistic_u8`, `relu_f16`, `maxpool_f16`, `avgpool_f16`
- Probed `mtk-dsp` ops: `conv2d_u8`, `conv2d_perch`, `fc_f16`, `fc_u8`, `add_f16`, `mul_f16`, `logistic_u8`, `softmax_u8`

## Files

- `apusys.py`: Python 3 CLI (`--mode auto|adb|host`), `APUG0001` graph packer, `safetensors` (`BF16`/`F16`/`F32`/`I8`) to `CHOP0001` (`fp16`/`int8`) and `CHOP0002` (`q4` / `MoE`) converter (`numpy` only), and remote or local driver runner
- `apudrv.c`: freestanding ARM64 C11 driver implementing `probe`, `selftest`, `compile`, `run`, and `llm` (paired 2-row `A78 SDOT` kernels for `Q4_0` and `INT8`, `NEON` `FP16`/`FP32` GQA attention, `pthread` + `futex` worker pool, `pread` LRU expert cache with `POSIX_FADV_DONTNEED`, and `MDLA_1_5` offload with LRU layer cache)

## Build & Probe

Requires `clang`, `ld.lld`, and `adb` (for `--mode adb`). On first build in `adb` mode, `libc.so` and `libdl.so` are pulled from `/system/lib64/` automatically. In `--mode host`, `apusys.py` links against `/system/lib64/` directly and sets `LD_LIBRARY_PATH=/vendor/lib64:/vendor/lib64/mt6893` when invoking `apudrv`.

```sh
python3 apusys.py build
python3 apusys.py probe
python3 apusys.py selftest
```

When running directly on the device (`--mode host`, such as from Termux), CPU inference works unprivileged, while `probe`, the NPU/VPU phase of `selftest`, `compile`, `run`, and `--backend mdla` require root (`sudo`) so Bionic allows loading `/vendor/lib64/libneuron_adapter.so`.

## General Graphs (Compile & Run)

Single-input, single-output graphs expressed in JSON over the supported operators compile into binary networks and execute directly on `mtk-mdla` or `mtk-dsp`:

```json
{
  "device": "mdla",
  "operands": [
    {"name": "x", "type": "fp16", "dims": [1, 4, 4, 2]},
    {"name": "w", "type": "fp16", "dims": [2, 3, 3, 2], "values": [0.25]},
    {"name": "b", "type": "fp16", "dims": [2], "values": [0.5, -0.25]},
    {"name": "y", "type": "fp16", "dims": [1, 2, 2, 2]}
  ],
  "ops": [
    {"op": "conv2d", "inputs": ["x", "w", "b"], "outputs": ["y"], "pad": [0, 0, 0, 0], "stride": [1, 1], "act": 0}
  ],
  "inputs": ["x"],
  "outputs": ["y"]
}
```

```sh
python3 apusys.py compile --graph model.json --out model.dla --l1Kb 1024
python3 apusys.py run --dla model.dla --input in.bin --output out.bin --outBytes 16 --iters 20
```

Supported JSON operand types: `fp16`, `u8`, `s8`, `perch`, `i32`, `f32`, `tensor_i32`, `tensor_f32`.
Supported JSON ops: `conv2d`, `dwconv2d`, `fc`, `add`, `mul`, `logistic`, `relu`, `maxpool2d`, `avgpool2d`, `softmax`, `concat`, `reshape`, `transpose`.

## LLM Inference (Export & Run)

Converts HuggingFace `safetensors` directories (`Llama`, `Qwen2`, `SmolLM2`, `Mistral`, `Mixtral`, `OLMoE`, `Qwen3` `QK-Norm`, `Gemma 2`/`3` `GeGLU` + sub-norms + dual `RoPE`, and `Phi-3`/`4` fused `qkv_proj`/`gate_up_proj`) into `CHOP0001` (`fp16`, `int8`) or `CHOP0002` (`q4` block-32 quantization, `MoE`, full-width `QK-Norm`). Execution supports `cpu` (with `--threads N`, pinned to the four `Cortex-A78` cores for `N <= 4`), `mdla` (`MDLA_1_5` for dense `fp16`/`int8`), or hybrid (`--offload` bitmask: `1=qkv`, `2=o`, `4=ffn`, `8=lm_head`). `bpeEncode` uses a hash table over BPE merges and handles both byte-level and SentencePiece (`tokenizer.json` with `▁` and `<0xHH>`) vocabularies as well as special chat tokens (`<|...|>`).

For `MoE` models, the shared base tensors stay `mmap`-resident while routed expert blocks are streamed on demand via `pread` into a fixed-size LRU arena bounded by `--expertCacheMb` and evicted from kernel page cache with `POSIX_FADV_DONTNEED`.

```sh
python3 apusys.py export --model ./smol135m --out ./smol135m_q4.chop --dtype q4 --maxSeq 1024
python3 apusys.py --mode host llm --model ./smol135m_q4.chop --threads 4 --tokens 64 --prompt $'<|im_start|>user\nWhat is the capital of France?<|im_end|>\n<|im_start|>assistant\n'

python3 apusys.py export --model ./tinymoe --out ./tinymoe_q4.chop --dtype q4 --maxSeq 1024
python3 apusys.py --mode host llm --model ./tinymoe_q4.chop --threads 4 --expertCacheMb 128 --tokens 64 --prompt "Once upon a time,"

python3 apusys.py export --model ./smol135m --out ./smol135m_i8.chop --dtype int8 --calibPct 100.0
python3 apusys.py llm --model ./smol135m_i8.chop --prompt "The capital of France is" --tokens 24 --backend mdla --cacheDir /data/local/tmp/chopin_apusys/cache
```

When offloading dense `fp16`/`int8` models to `MDLA_1_5`, bound resident compiled layers with `--maxNpuLayers K` (LRU eviction).

## Observed Results

- `selftest` `A78` kernels: `sdot=45314 q4Err=0.00000 guErr=0.00000 i8Err=0.00000 dotF16=20.500 axpy=ok`
- `selftest` `cnn_mdla` (`conv2d 3x3 FP16`, `5408` bytes): `avgMs=0.392` over 20 iterations, `maxErr=0.00000`
- `selftest` `softmax_dsp` (`softmax U8`, `2377` bytes): `avgMs=0.692` over 20 iterations, `argmax=4 sum=255`
- `SmolLM2-135M-Instruct` (`30L H=576 I=1536 heads=9/3 hd=64 V=49152`, `kv@1024=22.5 MiB`, 17-token `Instruct` prompt, 64 tokens):
  - `q4` `cpu` (`73.2 MiB`, `--threads 4`): prefill `177.36 tok/s` (`95.9 ms`), decode `127.44 tok/s` (`502.2 ms`, `7.73 ms/tok`: `qkv=1.00`, `o=0.79`, `ffn=4.19`, `lm=0.92`, `rest=0.83`)
  - `q4` `cpu` (`73.2 MiB`, `--threads 1`): prefill `48.39 tok/s` (`351.3 ms`), decode `72.47 tok/s` (`883.2 ms`, `13.71 ms/tok`)
  - `int8` `cpu` (`157.0 MiB`, `--threads 1`): prefill `48.20 tok/s` (`352.7 ms`), decode `106.44 tok/s` (`601.3 ms`, `9.31 ms/tok`)
  - `int8` `cpu` (`157.0 MiB`, `--threads 4`): prefill `51.51 tok/s` (`330.0 ms`), decode `80.58 tok/s` (`794.2 ms`, `12.24 ms/tok`)
  - `int8` `mdla` (`MDLA_1_5` per-channel `CONV_2D`, `offload=0xf`, 6-token prompt, 24 tokens): prefill `7.88 tok/s` (`761.0 ms`), decode `8.73 tok/s` (`2748.1 ms`, `114.04 ms/tok` across 92 sequential dispatches/token)
- `TinyMoE-100m-2x8-retrained` (`10L H=384 I=768 heads=8/4 hd=48 V=32000`, `moe=2/8 mi=768`, `54.6 MiB` `q4` file, `16.6 MiB` mapped base, `kv@1024=7.5 MiB`, 6-token prompt, 64 tokens):
  - `q4` `cpu` (`--threads 4 --expertCacheMb 128`): prefill `107.86 tok/s` (`55.6 ms`), decode `296.09 tok/s` (`216.1 ms`, `3.28 ms/tok`: `qkv=0.37`, `o=0.23`, `ffn=1.84`, `lm=0.59`, `rest=0.26`), `slots=80 cache=38.0MiB hit=1254 miss=26 ioMs=17.6`

## Notes & Limits

- No proprietary vendor libraries, firmware, or model weights are distributed in this repository; `libc.so` and `libdl.so` are pulled from the target device during `adb` builds, while `libneuron_adapter.so` and `libneuron_runtime.5.so` are loaded from `/vendor/lib64/` at runtime.
- `run` binds a single input operand (`index=0`) and single output operand (`index=0`); raw `.dla` files load through `libneuron_runtime.5.so`, whereas serialized `NeuronCompilation_storeCompiledNetwork` outputs (`0x00033ced`) restore via `NeuronModel_restoreFromCompiledNetwork` and expect `--outBytes` when output size differs from `65536` bytes.
- `export` targets dense and `MoE` decoder-only `safetensors` models with `tokenizer.json` BPE (byte-level or SentencePiece `▁`/`<0xHH>`); `GGUF`, stacked 3D expert tensors, multimodal vision towers, and `Unigram` tokenizers without `merges` are outside current scope.
- `MDLA_1_5` offload targets dense `fp16`/`int8` layers; `q4` and `MoE` graphs execute on `cpu`.
- `Qwen3`, `OLMoE`, `Gemma 2/3`, and `Phi-3/4` paths implement the published tensor layouts and math (`QK-Norm`, `GeGLU`, sub-norms, dual `RoPE`, split `QKV`/`GateUp`), while live on-device measurements above were recorded on `SmolLM2-135M-Instruct`, `TinyMoE-100m-2x8-retrained`, and `selftest`.