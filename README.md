# chopin-apusys

Compile and run neural graphs and quantized LLMs on the MediaTek MT6891 (`chopin`) APUSYS (`MDLA_1_5` and `VPU`) and `Cortex-A78` (`ARMv8.2-A SDOT` + `NEON`) directly from Linux, with no NDK and no proprietary binaries distributed.

[![License: GPL v3](https://img.shields.io/badge/License-GPL_3.0-0060DF?style=flat&logo=gnu&logoColor=white&labelColor=202124)](https://www.gnu.org/licenses/gpl-3.0)

`apudrv` is a freestanding ARM64 C11 binary linked only against `/system/lib64/libc.so` and `/system/lib64/libdl.so`, loading `/vendor/lib64/libneuron_adapter.so` and `/vendor/lib64/mt6893/libneuron_runtime.5.so` at runtime.

## Tested Hardware & Runtime

- Device: Poco X3 GT (`chopin`, MT6891, MIUI 14 `V14.0.6.0.TKPMIXM` with AOSP, kernel `4.14.357-openela`)
- Neuron devices: `dev[0]=mtk-gpu`, `dev[1]=mtk-dsp` (`VPU`), `dev[2]=mtk-mdla` (`MDLA_1_5`)
- Runtime version: `libneuron_runtime.5.so` `5.1.2`
- Probed `mtk-mdla` ops: `conv2d_f16`, `conv2d_u8`, `conv2d_perch`, `dwconv_f16`, `fc_f16`, `fc_u8`, `add_f16`, `mul_f16`, `logistic_u8`, `relu_f16`, `maxpool_f16`, `avgpool_f16`
- Probed `mtk-dsp` ops: `conv2d_u8`, `conv2d_perch`, `fc_f16`, `fc_u8`, `add_f16`, `mul_f16`, `logistic_u8`, `softmax_u8`

## Files

- `apusys.py`: Python 3 CLI (`--mode auto|adb|host`), `APUG0001` graph packer, `safetensors` (`BF16`/`F16`/`F32`) to `CHOP0001` converter (`numpy` only), and remote/local driver runner
- `apudrv.c`: freestanding ARM64 C11 driver implementing `probe`, `selftest`, `compile`, `run`, and `llm` (`A78 SDOT` + `NEON` `FP16` GQA attention + `MDLA_1_5` offload with LRU layer cache)

## Build & Probe

Requires `clang`, `ld.lld`, and `adb` (for `--mode adb`). On first build in `adb` mode, `libc.so` and `libdl.so` are pulled from `/system/lib64/` automatically.

```sh
python3 apusys.py build
python3 apusys.py probe
python3 apusys.py selftest
```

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

Converts HuggingFace `safetensors` directories (`Llama`, `Qwen2`, `SmolLM2`, `Mistral`, `Qwen3` `QK-Norm`, `Gemma 2`/`3` `GeGLU` + sub-norms + dual `RoPE`, and `Phi-3`/`4` fused `qkv_proj`/`gate_up_proj`) into `CHOP0001` and executes on `cpu` (`A78 SDOT` + `NEON`), `mdla` (`MDLA_1_5`), or hybrid (`--offload` bitmask: `1=qkv`, `2=o`, `4=ffn`, `8=lm_head`). `bpeEncode` matches special chat tokens (`<|...|>`).

```sh
python3 apusys.py export --model ./smol135m --out ./smol135m_i8.chop --dtype int8 --calibPct 100.0
python3 apusys.py llm --model ./smol135m_i8.chop --prompt $'<|im_start|>user\nWhat is the capital of France?<|im_end|>\n<|im_start|>assistant\n' --tokens 48 --backend cpu
python3 apusys.py llm --model ./smol135m_i8.chop --prompt "The capital of France is" --tokens 24 --backend mdla --cacheDir /data/local/tmp/chopin_apusys/cache
```

For models exceeding comfortable RAM when offloading to `MDLA_1_5`, bound resident compiled layers with `--maxNpuLayers K` (LRU eviction).

## Observed Results

- `selftest` `A78` kernels: `sdot=45314 dotF16=20.500 axpy=ok`
- `selftest` `cnn_mdla` (`conv2d 3x3 FP16`, `5408` bytes): `avgMs=1.020` over 20 iterations, `maxErr=0.00000`
- `selftest` `softmax_dsp` (`softmax U8`, `2377` bytes): `avgMs=1.732` over 20 iterations, `argmax=4 sum=255`
- `SmolLM2-135M-Instruct` (`30L H=576 I=1536 heads=9/3 hd=64 V=49152`, `157.0 MiB` `INT8`, `kv@1024=22.5 MiB`):
  - `cpu` (`A78 SDOT` + `NEON` `GQA`, 17-token `Instruct` prompt): prefill `123.64 tok/s` (`137.5 ms`), decode `139.82 tok/s` (`343.3 ms` for 48 tokens, `7.03 ms/tok`: `qkv=0.89`, `o=0.50`, `ffn=3.82`, `lm=1.25`, `rest=0.57`)
  - `mdla` (`MDLA_1_5` `INT8` per-channel `CONV_2D`, `offload=0xf`, 6-token prompt): prefill `7.88 tok/s` (`761.0 ms`), decode `8.73 tok/s` (`2748.1 ms` for 24 tokens, `114.04 ms/tok` across 92 sequential dispatches/token)

## Notes & Limits

- No proprietary vendor libraries, firmware, or model weights are distributed in this repository; `libc.so` and `libdl.so` are pulled from the target device at build time, while `libneuron_adapter.so` and `libneuron_runtime.5.so` are loaded from `/vendor/lib64/` at runtime.
- `run` binds a single input operand (`index=0`) and single output operand (`index=0`); raw `.dla` files load through `libneuron_runtime.5.so`, whereas serialized `NeuronCompilation_storeCompiledNetwork` outputs (`0x00033ced`) restore via `NeuronModel_restoreFromCompiledNetwork` and expect `--outBytes` when output size differs from `65536` bytes.
- `export` targets dense decoder-only `safetensors` models with `tokenizer.json` byte-level BPE; `GGUF`, `MoE`, multimodal vision towers, and legacy `SentencePiece`-only tokenizers without BPE merges are outside current scope.
- `Qwen3`, `Gemma 2/3`, and `Phi-3/4` paths in `export` and `apudrv.c` implement the published tensor layouts and math (`QK-Norm`, `GeGLU`, sub-norms, dual `RoPE`, split `QKV`/`GateUp`), while live on-device measurements above were recorded on `SmolLM2-135M-Instruct` and `selftest` CNchopin-apusys