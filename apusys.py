import argparse
import glob
import json
import os
import pathlib
import shutil
import struct
import subprocess
import sys
import tempfile

typeMap = {
    "f32": 0,
    "i32": 1,
    "tensor_f32": 3,
    "tensor_i32": 4,
    "u8": 5,
    "fp16": 8,
    "perch": 11,
    "s8": 14,
}

opMap = {
    "add": 0,
    "avgpool2d": 1,
    "concat": 2,
    "conv2d": 3,
    "dwconv2d": 4,
    "fc": 9,
    "logistic": 14,
    "maxpool2d": 17,
    "mul": 18,
    "relu": 19,
    "reshape": 22,
    "softmax": 25,
    "transpose": 37,
}

devMap = {"mdla": 0, "dsp": 1, "gpu": 2}
remoteDir = "/data/local/tmp/chopin_apusys"


def scriptDir() -> pathlib.Path:
    return pathlib.Path(__file__).resolve().parent


def findAdb() -> str:
    envAdb = os.environ.get("ADB")
    if envAdb and os.path.exists(envAdb):
        return envAdb
    homeAdb = pathlib.Path.home() / "platform-tools" / "adb"
    if homeAdb.exists():
        return str(homeAdb)
    found = shutil.which("adb")
    if found:
        return found
    raise RuntimeError("adb not found")


def resolveMode(mode: str) -> str:
    if mode != "auto":
        return mode
    if os.path.exists("/vendor/lib64/libneuron_adapter.so"):
        return "host"
    return "adb"


def runCmd(args, check=True, capture=False):
    if capture:
        r = subprocess.run(args, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
        if check and r.returncode != 0:
            raise RuntimeError(r.stdout.strip() or f"rc={r.returncode}")
        return r.stdout
    r = subprocess.run(args)
    if check and r.returncode != 0:
        raise RuntimeError(f"cmd rc={r.returncode}")
    return ""


def ensureBinary(mode: str) -> pathlib.Path:
    base = scriptDir()
    src = base / "apudrv.c"
    binPath = base / "apudrv"
    objPath = base / "apudrv.o"
    if binPath.exists() and binPath.stat().st_mtime >= src.stat().st_mtime:
        return binPath
    libcPath = base / "libc.so"
    libdlPath = base / "libdl.so"
    if mode == "host":
        libcArg = "/system/lib64/libc.so"
        libdlArg = "/system/lib64/libdl.so"
    else:
        adb = findAdb()
        if not libcPath.exists():
            runCmd([adb, "pull", "/system/lib64/libc.so", str(libcPath)])
        if not libdlPath.exists():
            runCmd([adb, "pull", "/system/lib64/libdl.so", str(libdlPath)])
        libcArg = str(libcPath)
        libdlArg = str(libdlPath)
    runCmd([
        "clang", "-target", "aarch64-linux-android",
        "-march=armv8.2-a+fp16+dotprod", "-O3", "-std=c11",
        "-ffreestanding", "-fno-stack-protector", "-fno-builtin",
        "-c", str(src), "-o", str(objPath),
    ])
    runCmd([
        "ld.lld", "-pie", "-dynamic-linker", "/system/bin/linker64",
        "-o", str(binPath), str(objPath), libcArg, libdlArg,
    ])
    return binPath


def ensureRemote(mode: str, binPath: pathlib.Path):
    if mode == "host":
        return str(binPath)
    adb = findAdb()
    runCmd([adb, "shell", f"mkdir -p {remoteDir}"])
    runCmd([adb, "push", str(binPath), f"{remoteDir}/apudrv"], capture=True)
    runCmd([adb, "shell", f"chmod +x {remoteDir}/apudrv"])
    return f"{remoteDir}/apudrv"


def execDriver(mode: str, remoteBin: str, drvArgs, capture=False):
    if mode == "host":
        return runCmd([remoteBin] + drvArgs, capture=capture)
    adb = findAdb()
    quoted = " ".join("'" + a.replace("'", "'\\''") + "'" for a in drvArgs)
    return runCmd([adb, "shell", f"{remoteBin} {quoted}"], capture=capture)


def packValues(tName: str, vals) -> bytes:
    if tName == "fp16":
        return struct.pack(f"<{len(vals)}e", *[float(v) for v in vals])
    if tName == "u8":
        return bytes(max(0, min(255, int(v))) for v in vals)
    if tName in ("s8", "perch"):
        return struct.pack(f"<{len(vals)}b", *[max(-128, min(127, int(v))) for v in vals])
    if tName in ("i32", "tensor_i32"):
        return struct.pack(f"<{len(vals)}i", *[int(v) for v in vals])
    if tName in ("f32", "tensor_f32"):
        return struct.pack(f"<{len(vals)}f", *[float(v) for v in vals])
    raise ValueError(f"unsupported type {tName}")


def packGraph(spec: dict, baseDir: pathlib.Path) -> bytes:
    devId = devMap[spec.get("device", "mdla")]
    operands = []
    nameToId = {}

    def addOpnd(tId, dims, scale=0.0, zp=0, perChDim=0, scales=None, data=b""):
        oid = len(operands)
        operands.append((tId, dims, float(scale), int(zp), int(perChDim), scales or [], data))
        return oid

    def addScalarI32(val: int):
        return addOpnd(typeMap["i32"], [], 0.0, 0, 0, None, struct.pack("<i", int(val)))

    def addScalarF32(val: float):
        return addOpnd(typeMap["f32"], [], 0.0, 0, 0, None, struct.pack("<f", float(val)))

    for opnd in spec["operands"]:
        tName = opnd["type"]
        tId = typeMap[tName]
        dims = [int(d) for d in opnd.get("dims", [])]
        data = b""
        if "file" in opnd:
            data = (baseDir / opnd["file"]).read_bytes()
        elif "values" in opnd:
            data = packValues(tName, opnd["values"])
        oid = addOpnd(
            tId, dims,
            opnd.get("scale", 0.0), opnd.get("zp", 0),
            opnd.get("perChDim", 0), opnd.get("scales", []),
            data,
        )
        nameToId[opnd["name"]] = oid

    ops = []
    for node in spec["ops"]:
        opName = node["op"]
        opId = opMap[opName]
        ins = [nameToId[x] for x in node["inputs"]]
        outs = [nameToId[x] for x in node["outputs"]]
        if opName == "conv2d":
            pad = node.get("pad", [0, 0, 0, 0])
            st = node.get("stride", [1, 1])
            act = node.get("act", 0)
            ins += [addScalarI32(pad[0]), addScalarI32(pad[1]), addScalarI32(pad[2]), addScalarI32(pad[3]),
                    addScalarI32(st[0]), addScalarI32(st[1]), addScalarI32(act)]
        elif opName == "dwconv2d":
            pad = node.get("pad", [0, 0, 0, 0])
            st = node.get("stride", [1, 1])
            dm = node.get("depthMult", 1)
            act = node.get("act", 0)
            ins += [addScalarI32(pad[0]), addScalarI32(pad[1]), addScalarI32(pad[2]), addScalarI32(pad[3]),
                    addScalarI32(st[0]), addScalarI32(st[1]), addScalarI32(dm), addScalarI32(act)]
        elif opName in ("fc", "add", "mul"):
            ins.append(addScalarI32(node.get("act", 0)))
        elif opName in ("maxpool2d", "avgpool2d"):
            pad = node.get("pad", [0, 0, 0, 0])
            st = node.get("stride", [2, 2])
            flt = node.get("filter", [2, 2])
            act = node.get("act", 0)
            ins += [addScalarI32(pad[0]), addScalarI32(pad[1]), addScalarI32(pad[2]), addScalarI32(pad[3]),
                    addScalarI32(st[0]), addScalarI32(st[1]), addScalarI32(flt[0]), addScalarI32(flt[1]),
                    addScalarI32(act)]
        elif opName == "softmax":
            ins.append(addScalarF32(node.get("beta", 1.0)))
        elif opName == "concat":
            ins.append(addScalarI32(node.get("axis", 3)))
        ops.append((opId, ins, outs))

    gIns = [nameToId[x] for x in spec["inputs"]]
    gOuts = [nameToId[x] for x in spec["outputs"]]

    buf = bytearray()
    buf += struct.pack("<8s6I", b"APUG0001", devId, len(operands), len(ops), len(gIns), len(gOuts), 0)
    for tId, dims, scale, zp, perChDim, scales, data in operands:
        d4 = (dims + [0, 0, 0, 0])[:4]
        buf += struct.pack("<i5If4I", tId, len(dims), d4[0], d4[1], d4[2], d4[3],
                           scale, zp, perChDim, len(scales), len(data))
        if scales:
            buf += struct.pack(f"<{len(scales)}f", *[float(s) for s in scales])
        if data:
            buf += data
    for opId, ins, outs in ops:
        buf += struct.pack("<i2I", opId, len(ins), len(outs))
        if ins:
            buf += struct.pack(f"<{len(ins)}I", *ins)
        if outs:
            buf += struct.pack(f"<{len(outs)}I", *outs)
    buf += struct.pack(f"<{len(gIns)}I", *gIns)
    buf += struct.pack(f"<{len(gOuts)}I", *gOuts)
    return bytes(buf)


def cmdProbe(mode: str, remoteBin: str):
    execDriver(mode, remoteBin, ["probe"])


def cmdCompile(mode: str, remoteBin: str, graphPath: str, outPath: str, l1Kb: int):
    gp = pathlib.Path(graphPath).resolve()
    spec = json.loads(gp.read_text(encoding="utf-8"))
    blob = packGraph(spec, gp.parent)
    with tempfile.NamedTemporaryFile(suffix=".apug", delete=False) as tf:
        tf.write(blob)
        localApug = tf.name
    try:
        if mode == "host":
            execDriver(mode, remoteBin, ["compile", localApug, outPath, str(l1Kb)])
        else:
            adb = findAdb()
            rApug = f"{remoteDir}/in.apug"
            rDla = f"{remoteDir}/out.dla"
            runCmd([adb, "push", localApug, rApug], capture=True)
            execDriver(mode, remoteBin, ["compile", rApug, rDla, str(l1Kb)])
            runCmd([adb, "pull", rDla, outPath], capture=True)
    finally:
        if os.path.exists(localApug):
            os.unlink(localApug)


def cmdRun(mode: str, remoteBin: str, dlaPath: str, inPath: str, outPath: str, iters: int, outBytes: int = 0):
    if mode == "host":
        execDriver(mode, remoteBin, ["run", dlaPath, inPath, outPath, str(iters), str(outBytes)])
        return
    adb = findAdb()
    rDla = f"{remoteDir}/run.dla"
    rIn = "-" if inPath == "-" else f"{remoteDir}/run.in"
    rOut = "-" if outPath == "-" else f"{remoteDir}/run.out"
    runCmd([adb, "push", dlaPath, rDla], capture=True)
    if inPath != "-":
        runCmd([adb, "push", inPath, rIn], capture=True)
    execDriver(mode, remoteBin, ["run", rDla, rIn, rOut, str(iters), str(outBytes)])
    if outPath != "-":
        runCmd([adb, "pull", rOut, outPath], capture=True)


def cmdSelftest(mode: str, remoteBin: str):
    execDriver(mode, remoteBin, ["selftest"])

    inVals = [float(((i * 3) % 7) - 3) * 0.25 for i in range(4 * 4 * 2)]
    wVals = [float(((i * 5) % 9) - 4) * 0.25 for i in range(2 * 3 * 3 * 2)]
    bVals = [0.5, -0.25]
    refOut = []
    for oy in range(2):
        for ox in range(2):
            for oc in range(2):
                acc = bVals[oc]
                for ky in range(3):
                    for kx in range(3):
                        for ic in range(2):
                            iv = inVals[((oy + ky) * 4 + (ox + kx)) * 2 + ic]
                            wv = wVals[(((oc * 3 + ky) * 3 + kx) * 2) + ic]
                            acc += iv * wv
                refOut.append(acc)

    cnnSpec = {
        "device": "mdla",
        "operands": [
            {"name": "x", "type": "fp16", "dims": [1, 4, 4, 2]},
            {"name": "w", "type": "fp16", "dims": [2, 3, 3, 2], "values": wVals},
            {"name": "b", "type": "fp16", "dims": [2], "values": bVals},
            {"name": "y", "type": "fp16", "dims": [1, 2, 2, 2]},
        ],
        "ops": [
            {"op": "conv2d", "inputs": ["x", "w", "b"], "outputs": ["y"], "pad": [0, 0, 0, 0], "stride": [1, 1], "act": 0}
        ],
        "inputs": ["x"],
        "outputs": ["y"],
    }

    with tempfile.TemporaryDirectory() as td:
        tdp = pathlib.Path(td)
        gFile = tdp / "cnn.json"
        dlaFile = tdp / "cnn.dla"
        inFile = tdp / "cnn.in"
        outFile = tdp / "cnn.out"
        gFile.write_text(json.dumps(cnnSpec), encoding="utf-8")
        inFile.write_bytes(struct.pack(f"<{len(inVals)}e", *inVals))
        cmdCompile(mode, remoteBin, str(gFile), str(dlaFile), 1024)
        cmdRun(mode, remoteBin, str(dlaFile), str(inFile), str(outFile), 20, len(refOut) * 2)
        got = struct.unpack(f"<{len(refOut)}e", outFile.read_bytes())
        maxErr = max(abs(a - b) for a, b in zip(got, refOut))
        print(f"cnn_mdla maxErr={maxErr:.5f}")
        if maxErr > 0.05:
            raise RuntimeError(f"cnn_mdla mismatch maxErr={maxErr}")

        vpuSpec = {
            "device": "dsp",
            "operands": [
                {"name": "x", "type": "u8", "dims": [1, 8], "scale": 0.05, "zp": 128},
                {"name": "y", "type": "u8", "dims": [1, 8], "scale": 1.0 / 256.0, "zp": 0},
            ],
            "ops": [
                {"op": "softmax", "inputs": ["x"], "outputs": ["y"], "beta": 1.0}
            ],
            "inputs": ["x"],
            "outputs": ["y"],
        }
        vgFile = tdp / "vpu.json"
        vdlaFile = tdp / "vpu.dla"
        vinFile = tdp / "vpu.in"
        voutFile = tdp / "vpu.out"
        vgFile.write_text(json.dumps(vpuSpec), encoding="utf-8")
        vinFile.write_bytes(bytes([128, 138, 148, 158, 168, 128, 118, 108]))
        cmdCompile(mode, remoteBin, str(vgFile), str(vdlaFile), 1024)
        cmdRun(mode, remoteBin, str(vdlaFile), str(vinFile), str(voutFile), 20, 8)
        vGot = list(voutFile.read_bytes())
        argmaxIdx = vGot.index(max(vGot))
        print(f"softmax_dsp argmax={argmaxIdx} sum={sum(vGot)}")
        if argmaxIdx != 4:
            raise RuntimeError(f"softmax_dsp bad argmax={argmaxIdx}")


class RawSt:
    def __init__(self, path: str):
        self.f = open(path, "rb")
        hlen = struct.unpack("<Q", self.f.read(8))[0]
        self.hdr = json.loads(self.f.read(hlen).decode("utf-8"))
        self.base = 8 + hlen

    def keys(self):
        return [k for k in self.hdr if k != "__metadata__"]

    def getTensor(self, np, name: str):
        m = self.hdr[name]
        s, e = m["data_offsets"]
        self.f.seek(self.base + s)
        raw = self.f.read(e - s)
        dt, sh = m["dtype"], m["shape"]
        if dt == "BF16":
            return (np.frombuffer(raw, dtype=np.uint16).astype(np.uint32) << 16).view(np.float32).reshape(sh)
        if dt == "F16":
            return np.frombuffer(raw, dtype=np.float16).astype(np.float32).reshape(sh)
        if dt == "F32":
            return np.frombuffer(raw, dtype=np.float32).reshape(sh).copy()
        if dt == "I8":
            return np.frombuffer(raw, dtype=np.int8).astype(np.float32).reshape(sh)
        raise ValueError(f"unsupported dtype {dt}")


def align64(n: int) -> int:
    return (n + 63) & ~63


def pad64(f):
    pos = f.tell()
    rem = align64(pos) - pos
    if rem:
        f.write(b"\x00" * rem)


def gpt2BytesToUnicode():
    bs = (
        list(range(ord("!"), ord("~") + 1))
        + list(range(ord("\xa1"), ord("\xac") + 1))
        + list(range(ord("\xae"), ord("\xff") + 1))
    )
    cs = bs[:]
    n = 0
    for b in range(256):
        if b not in bs:
            bs.append(b)
            cs.append(256 + n)
            n += 1
    return dict(zip(bs, (chr(c) for c in cs)))


def cmdExport(args):
    import numpy as np
    modelDir = args.model
    rawCfg = json.loads((pathlib.Path(modelDir) / "config.json").read_text(encoding="utf-8"))
    cfg = rawCfg.get("text_config", rawCfg)
    files = sorted(glob.glob(os.path.join(modelDir, "*.safetensors")))
    if not files:
        raise FileNotFoundError(f"no safetensors in {modelDir}")
    idx = {}
    for fp in files:
        h = RawSt(fp)
        for k in h.keys():
            nk = k[15:] if k.startswith("language_model.") else k
            idx[nk] = (h, k)
    def rawF32(name: str):
        h, orig = idx[name]
        return h.getTensor(np, orig).astype(np.float32)
    hSz = int(cfg["hidden_size"])
    iSz = int(cfg["intermediate_size"])
    nLay = int(cfg["num_hidden_layers"])
    nH = int(cfg["num_attention_heads"])
    nKv = int(cfg.get("num_key_value_heads", nH))
    hd = int(cfg.get("head_dim", hSz // nH))
    vSz = int(cfg["vocab_size"])
    eps = float(cfg.get("rms_norm_eps", 1e-5))
    theta = float(cfg.get("rope_theta", 10000.0))
    qd, kvd = nH * hd, nKv * hd
    def getMat(name: str):
        if name in idx:
            return rawF32(name)
        if name.endswith("self_attn.q_proj.weight"):
            return rawF32(name[:-13] + "qkv_proj.weight")[:qd]
        if name.endswith("self_attn.k_proj.weight"):
            return rawF32(name[:-13] + "qkv_proj.weight")[qd:qd + kvd]
        if name.endswith("self_attn.v_proj.weight"):
            return rawF32(name[:-13] + "qkv_proj.weight")[qd + kvd:qd + 2 * kvd]
        if name.endswith("mlp.gate_proj.weight"):
            return rawF32(name[:-16] + "gate_up_proj.weight")[:iSz]
        if name.endswith("mlp.up_proj.weight"):
            return rawF32(name[:-14] + "gate_up_proj.weight")[iSz:2 * iSz]
        raise KeyError(name)
    def quantPerChS8(w):
        mx = np.max(np.abs(w), axis=1)
        sc = np.where(mx > 1e-12, mx / 127.0, 1.0 / 127.0).astype(np.float32)
        return np.clip(np.rint(w / sc[:, None]), -127, 127).astype(np.int8), sc
    def calcU8Qp(arrList, pct: float):
        flat = np.concatenate([a.reshape(-1) for a in arrList])
        if pct < 100.0 and flat.size > 64:
            loP = (100.0 - pct) * 0.5
            lo, hi = np.percentile(flat, [loP, 100.0 - loP])
        else:
            lo, hi = float(np.min(flat)), float(np.max(flat))
        lo, hi = min(float(lo), 0.0), max(float(hi), 0.0)
        if hi - lo < 1e-8:
            return (1.0 / 256.0, 0)
        sc = (hi - lo) / 255.0
        return (float(sc), int(np.clip(np.rint(-lo / sc), 0, 255)))
    bosRaw = cfg.get("bos_token_id", rawCfg.get("bos_token_id", None))
    bosId = int(bosRaw) if isinstance(bosRaw, int) else 0xFFFFFFFF
    eosRaw = cfg.get("eos_token_id", rawCfg.get("eos_token_id", 2))
    if isinstance(eosRaw, list):
        eos1 = int(eosRaw[0]) if len(eosRaw) > 0 else 0
        eos2 = int(eosRaw[1]) if len(eosRaw) > 1 else 0xFFFFFFFF
    else:
        eos1, eos2 = int(eosRaw or 0), 0xFFFFFFFF
    mType = str(cfg.get("model_type", rawCfg.get("model_type", ""))).lower()
    isGemma = mType in ("gemma2", "gemma3", "gemma3_text")
    normOff = 1.0 if isGemma else 0.0
    hasQkNorm = "model.layers.0.self_attn.q_norm.weight" in idx
    hasSubNorms = "model.layers.0.post_feedforward_layernorm.weight" in idx
    actStr = str(cfg.get("hidden_act", cfg.get("hidden_activation", "silu"))).lower()
    isGeglu = ("gelu" in actStr)
    embScale = isGemma
    localTheta = int(cfg.get("rope_local_base_freq", 0) or 0)
    hasDualRope = localTheta > 0
    tied = bool(cfg.get("tie_word_embeddings", rawCfg.get("tie_word_embeddings", True))) or ("lm_head.weight" not in idx)
    hasBias = "model.layers.0.self_attn.q_proj.bias" in idx
    flags = (1 if tied else 0) | (2 if hasBias else 0) | (4 if hasQkNorm else 0) | (8 if isGeglu else 0) | (16 if embScale else 0) | (32 if hasSubNorms else 0) | (64 if hasDualRope else 0)
    dtypeId = 0 if args.dtype == "fp16" else 1
    tokPath = os.path.join(modelDir, "tokenizer.json")
    byteIds = np.full(256, 0, dtype=np.uint32)
    tokBytes = [b"" for _ in range(vSz)]
    merges = []
    if os.path.exists(tokPath):
        tj = json.loads(pathlib.Path(tokPath).read_text(encoding="utf-8"))
        mdl = tj.get("model", {})
        vocab = mdl.get("vocab", {})
        u2b = {v: k for k, v in gpt2BytesToUnicode().items()}
        for st, tid in vocab.items():
            if 0 <= tid < vSz:
                outB = bytearray()
                ok = True
                for ch in st:
                    if ch in u2b: outB.append(u2b[ch])
                    else: ok = False; break
                bb = bytes(outB) if ok else st.encode("utf-8")
                tokBytes[tid] = bb
                if len(bb) == 1: byteIds[bb[0]] = tid
        for at in tj.get("added_tokens", []):
            tid = at.get("id", -1)
            if 0 <= tid < vSz: tokBytes[tid] = at.get("content", "").encode("utf-8")
        for mm in mdl.get("merges", []):
            if isinstance(mm, str):
                parts = mm.split(" ")
                if len(parts) != 2: continue
                aa, bb = parts
            elif isinstance(mm, list) and len(mm) == 2: aa, bb = mm
            else: continue
            ab = aa + bb
            if aa in vocab and bb in vocab and ab in vocab: merges.append((int(vocab[aa]), int(vocab[bb]), int(vocab[ab])))
    mergeArr = np.array(merges, dtype=np.uint32).reshape(-1, 3)
    def layerNorms(l: int):
        pr = f"model.layers.{l}."
        inN = rawF32(pr + "input_layernorm.weight") + normOff
        postN = rawF32(pr + ("pre_feedforward_layernorm.weight" if hasSubNorms else "post_attention_layernorm.weight")) + normOff
        subA = (rawF32(pr + "post_attention_layernorm.weight") + normOff) if hasSubNorms else None
        subF = (rawF32(pr + "post_feedforward_layernorm.weight") + normOff) if hasSubNorms else None
        qn = (rawF32(pr + "self_attn.q_norm.weight") + normOff) if hasQkNorm else None
        kn = (rawF32(pr + "self_attn.k_norm.weight") + normOff) if hasQkNorm else None
        return inN, postN, subA, subF, qn, kn
    layerQp, lmQp = None, None
    if dtypeId == 1:
        mergeMap = {(int(aa), int(bb)): (rr, int(oo)) for rr, (aa, bb, oo) in enumerate(mergeArr)}
        samples = [
            "The capital of France is Paris, a city known for the Eiffel Tower and the Seine river.",
            "Question: How does a CPU execute an instruction? Answer: Fetch, decode, execute, writeback.",
            "def fib(n): return n if n <= 1 else fib(n - 1) + fib(n - 2)",
            "Water boils at 100 degrees Celsius and freezes at 0 degrees at standard pressure.",
        ]
        seqs = []
        for st in samples:
            ids = [int(byteIds[bb]) for bb in st.encode("utf-8")]
            while len(ids) >= 2 and mergeMap:
                bestR, bestI, bestO = None, -1, 0
                for ii in range(len(ids) - 1):
                    hit = mergeMap.get((ids[ii], ids[ii + 1]))
                    if hit is not None and (bestR is None or hit[0] < bestR): bestR, bestI, bestO = hit[0], ii, hit[1]
                if bestI < 0: break
                ids[bestI:bestI + 2] = [bestO]
            if bosId < vSz: ids = [bosId] + ids
            seqs.append(np.array(ids[:args.calibTok], dtype=np.int32))
        embed = rawF32("model.embed_tokens.weight")
        hsList = [embed[seq] * (np.sqrt(float(hSz)) if embScale else 1.0) for seq in seqs]
        kvRep, half = nH // nKv, hd // 2
        freqsG = 1.0 / (theta ** (np.arange(0, hd, 2, dtype=np.float32) / hd))
        freqsL = 1.0 / ((float(localTheta) if localTheta else 10000.0) ** (np.arange(0, hd, 2, dtype=np.float32) / hd))
        def rmsNp(x, w): return (x / np.sqrt(np.mean(x * x, axis=-1, keepdims=True) + eps)) * w
        def ropeNp(x, nh, fr):
            tLen = x.shape[0]; y = x.reshape(tLen, nh, hd).copy()
            for tt in range(tLen):
                ang = tt * fr; cc, ss = np.cos(ang)[None, :], np.sin(ang)[None, :]
                x0, x1 = y[tt, :, :half], y[tt, :, half:]
                y[tt, :, :half] = x0 * cc - x1 * ss; y[tt, :, half:] = x0 * ss + x1 * cc
            return y
        def ensureMul(aS, bS, outQp):
            os_, oz_ = outQp; minS = aS * bS * 1.01
            if os_ <= minS: os_ = minS
            return (float(os_), int(np.clip(oz_, 0, 255)))
        layerQp = []
        for l in range(nLay):
            pr = f"model.layers.{l}."
            inN, postN, subA, subF, qn, kn = layerNorms(l)
            wq, wk, wv = getMat(pr + "self_attn.q_proj.weight"), getMat(pr + "self_attn.k_proj.weight"), getMat(pr + "self_attn.v_proj.weight")
            wo = getMat(pr + "self_attn.o_proj.weight")
            wg, wu, wd = getMat(pr + "mlp.gate_proj.weight"), getMat(pr + "mlp.up_proj.weight"), getMat(pr + "mlp.down_proj.weight")
            bq = rawF32(pr + "self_attn.q_proj.bias") if (pr + "self_attn.q_proj.bias") in idx else 0.0
            bk = rawF32(pr + "self_attn.k_proj.bias") if (pr + "self_attn.k_proj.bias") in idx else 0.0
            bv = rawF32(pr + "self_attn.v_proj.bias") if (pr + "self_attn.v_proj.bias") in idx else 0.0
            fr = freqsL if (hasDualRope and (l + 1) % 6 != 0) else freqsG
            xnL, qL, kL, vL, oiL, ooL, fnL, gL, siL, uL, hiL, dL, nextHs = [], [], [], [], [], [], [], [], [], [], [], [], []
            for x in hsList:
                tLen = x.shape[0]
                xn = rmsNp(x, inN)
                q_, k_, v_ = xn @ wq.T + bq, xn @ wk.T + bk, xn @ wv.T + bv
                if hasQkNorm:
                    qr = ropeNp(rmsNp(q_.reshape(tLen, nH, hd), qn), nH, fr)
                    kr = ropeNp(rmsNp(k_.reshape(tLen, nKv, hd), kn), nKv, fr)
                else:
                    qr, kr = ropeNp(q_, nH, fr), ropeNp(k_, nKv, fr)
                vr = v_.reshape(tLen, nKv, hd)
                attn = np.zeros((tLen, nH, hd), dtype=np.float32); sc = 1.0 / np.sqrt(float(hd))
                for hi in range(nH):
                    kvh = hi // kvRep; scores = (qr[:, hi, :] @ kr[:, kvh, :].T) * sc
                    scores += np.triu(np.full((tLen, tLen), -1e9, dtype=np.float32), k=1)
                    scores -= np.max(scores, axis=-1, keepdims=True); probs = np.exp(scores); probs /= np.sum(probs, axis=-1, keepdims=True)
                    attn[:, hi, :] = probs @ vr[:, kvh, :]
                oin = attn.reshape(tLen, nH * hd); oout = oin @ wo.T
                x2 = x + (rmsNp(oout, subA) if subA is not None else oout)
                fn = rmsNp(x2, postN); g_ = fn @ wg.T
                actG = g_ * (1.0 / (1.0 + np.exp(-np.clip((1.702 if isGeglu else 1.0) * g_, -30.0, 30.0))))
                u_ = fn @ wu.T; hid = actG * u_; d_ = hid @ wd.T
                xnL.append(xn); qL.append(q_); kL.append(k_); vL.append(v_); oiL.append(oin); ooL.append(oout)
                fnL.append(fn); gL.append(g_ * (1.702 if isGeglu else 1.0)); siL.append(actG * (1.702 if isGeglu else 1.0)); uL.append(u_); hiL.append(hid * (1.702 if isGeglu else 1.0)); dL.append(d_ / (1.702 if isGeglu else 1.0))
                nextHs.append(x2 + (rmsNp(d_, subF) if subF is not None else d_))
            pct = args.calibPct; qpG = calcU8Qp(gL, pct); qpSi = ensureMul(qpG[0], 1.0 / 256.0, calcU8Qp(siL, pct)); qpU = calcU8Qp(uL, pct); qpHi = ensureMul(qpSi[0], qpU[0], calcU8Qp(hiL, pct))
            layerQp.append([calcU8Qp(xnL, pct), calcU8Qp(qL, pct), calcU8Qp(kL, pct), calcU8Qp(vL, pct), calcU8Qp(oiL, pct), calcU8Qp(ooL, pct), calcU8Qp(fnL, pct), qpG, qpSi, qpU, qpHi, calcU8Qp(dL, pct)])
            hsList = nextHs
        fNorm = rawF32("model.norm.weight") + normOff; fnAll = [rmsNp(x, fNorm) for x in hsList]
        lmW = rawF32("lm_head.weight") if "lm_head.weight" in idx else embed
        lmQp = [calcU8Qp(fnAll, args.calibPct), calcU8Qp([aa @ lmW.T for aa in fnAll], 100.0)]
    def writeMat(f, name: str):
        w = getMat(name)
        if dtypeId == 0: f.write(w.astype(np.float16).tobytes())
        else:
            qq, ss = quantPerChS8(w); f.write(qq.tobytes()); pad64(f); f.write(ss.tobytes())
        pad64(f)
    with open(args.out, "wb") as f:
        hdr = struct.pack("<8s11I2f5I", b"CHOP0001", 1, dtypeId, vSz, hSz, iSz, nLay, nH, nKv, hd, args.maxSeq, flags, eps, theta, min(args.lmChunk, vSz), bosId, eos1, eos2, localTheta)
        f.write(hdr); pad64(f)
        f.write(byteIds.tobytes()); f.write(struct.pack("<I", mergeArr.shape[0]))
        f.write(np.array([len(bb) for bb in tokBytes], dtype=np.uint16).tobytes())
        for bb in tokBytes: f.write(bb)
        pad64(f)
        if mergeArr.shape[0] > 0: f.write(mergeArr.tobytes())
        pad64(f)
        f.write(rawF32("model.embed_tokens.weight").astype(np.float16).tobytes()); pad64(f)
        f.write((rawF32("model.norm.weight") + normOff).tobytes()); pad64(f)
        if dtypeId == 1:
            for sc, zp in lmQp: f.write(struct.pack("<fi", sc, zp))
            pad64(f)
        for l in range(nLay):
            pr = f"model.layers.{l}."
            inN, postN, subA, subF, qn, kn = layerNorms(l)
            f.write(inN.tobytes()); pad64(f); f.write(postN.tobytes()); pad64(f)
            if hasSubNorms: f.write(subA.tobytes()); pad64(f); f.write(subF.tobytes()); pad64(f)
            if hasQkNorm: f.write(qn.tobytes()); pad64(f); f.write(kn.tobytes()); pad64(f)
            if hasBias:
                f.write(np.concatenate([rawF32(pr+"self_attn.q_proj.bias"), rawF32(pr+"self_attn.k_proj.bias"), rawF32(pr+"self_attn.v_proj.bias")]).tobytes()); pad64(f)
            if dtypeId == 1:
                for sc, zp in layerQp[l]: f.write(struct.pack("<fi", sc, zp))
                pad64(f)
            for suf in ["self_attn.q_proj.weight","self_attn.k_proj.weight","self_attn.v_proj.weight","self_attn.o_proj.weight","mlp.gate_proj.weight","mlp.up_proj.weight","mlp.down_proj.weight"]:
                writeMat(f, pr + suf)
        if not tied: writeMat(f, "lm_head.weight")
    print(f"export {args.out} {os.path.getsize(args.out) / 1048576.0:.1f}MiB")


def cmdLlm(mode: str, remoteBin: str, args):
    modelArg = args.model
    cacheArg = args.cacheDir
    if mode != "host":
        adb = findAdb()
        if not modelArg.startswith("/data/"):
            rModel = f"{remoteDir}/{os.path.basename(modelArg)}"
            runCmd([adb, "push", modelArg, rModel], capture=True)
            modelArg = rModel
        if cacheArg:
            runCmd([adb, "shell", f"mkdir -p {cacheArg}"])
    drvArgs = ["llm", "-m", modelArg, "-n", str(args.tokens), "--backend", args.backend,
               "--offload", str(args.offload), "--boost", str(args.boost),
               "--maxNpuLayers", str(args.maxNpuLayers), "--temp", str(args.temp),
               "--topP", str(args.topP), "--seed", str(args.seed)]
    if args.prompt is not None:
        drvArgs += ["-p", args.prompt]
    if args.tokCsv is not None:
        drvArgs += ["-t", args.tokCsv]
    if cacheArg:
        drvArgs += ["--cacheDir", cacheArg]
    if args.noBos:
        drvArgs.append("--noBos")
    execDriver(mode, remoteBin, drvArgs)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", choices=["auto", "adb", "host"], default="auto")
    sub = ap.add_subparsers(dest="cmd", required=True)

    sub.add_parser("build")
    sub.add_parser("probe")
    sub.add_parser("selftest")

    pComp = sub.add_parser("compile")
    pComp.add_argument("--graph", required=True)
    pComp.add_argument("--out", required=True)
    pComp.add_argument("--l1Kb", type=int, default=1024)

    pRun = sub.add_parser("run")
    pRun.add_argument("--dla", required=True)
    pRun.add_argument("--input", default="-")
    pRun.add_argument("--output", default="-")
    pRun.add_argument("--iters", type=int, default=10)
    pRun.add_argument("--outBytes", type=int, default=0)

    pExp = sub.add_parser("export")
    pExp.add_argument("--model", required=True)
    pExp.add_argument("--out", required=True)
    pExp.add_argument("--dtype", choices=["fp16", "int8"], default="int8")
    pExp.add_argument("--lmChunk", type=int, default=32768)
    pExp.add_argument("--maxSeq", type=int, default=1024)
    pExp.add_argument("--calibPct", type=float, default=100.0)
    pExp.add_argument("--calibTok", type=int, default=48)

    pLlm = sub.add_parser("llm")
    pLlm.add_argument("--model", required=True)
    pLlm.add_argument("--prompt", default=None)
    pLlm.add_argument("--tokCsv", default=None)
    pLlm.add_argument("--tokens", type=int, default=48)
    pLlm.add_argument("--backend", choices=["cpu", "mdla"], default="cpu")
    pLlm.add_argument("--offload", type=int, default=15)
    pLlm.add_argument("--boost", type=int, default=0)
    pLlm.add_argument("--maxNpuLayers", type=int, default=0)
    pLlm.add_argument("--cacheDir", default=None)
    pLlm.add_argument("--temp", type=float, default=0.0)
    pLlm.add_argument("--topP", type=float, default=0.9)
    pLlm.add_argument("--seed", type=int, default=1)
    pLlm.add_argument("--noBos", action="store_true")

    args = ap.parse_args()
    mode = resolveMode(args.mode)

    if args.cmd == "export":
        cmdExport(args)
        return
    binPath = ensureBinary(mode)
    if args.cmd == "build":
        print(f"built {binPath}")
        return
    remoteBin = ensureRemote(mode, binPath)
    if args.cmd == "probe":
        cmdProbe(mode, remoteBin)
    elif args.cmd == "selftest":
        cmdSelftest(mode, remoteBin)
    elif args.cmd == "compile":
        cmdCompile(mode, remoteBin, args.graph, args.out, args.l1Kb)
    elif args.cmd == "run":
        cmdRun(mode, remoteBin, args.dla, args.input, args.output, args.iters, args.outBytes)
    elif args.cmd == "llm":
        cmdLlm(mode, remoteBin, args)


if __name__ == "__main__":
    main()
