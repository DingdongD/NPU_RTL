#!/usr/bin/env python3
"""Compile a model + prompt into a flat NPU instruction stream + memory images,
and compute the matching golden via the verified block models (so npu_top
running the stream reproduces it bit-exactly).

Supports multi-token prefill (seq>1): embed each token, per-position RMSNorm/RoPE,
M=seq matmuls, head-major KV cache, causal per-(position,head) attention, then
final RMSNorm + LM head + argmax on the last position.
Writes test_vectors/npu_*.{hex,bin} + npu_params.vh.
"""
import argparse
import json
import os
import numpy as np
import npu_fp as fp
from npu_fp import u16, u32, to_fp16
from gen_rmsnorm import rmsnorm_model
from gen_layernorm import layernorm_model
from gen_rope import rope_model, cos_sin
from gen_attention import attn_model, build_exp_lut
from gen_silu import build_silu_lut, build_gelu_lut

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.join(SCRIPT_DIR, "..")
OUT = os.path.join(ROOT, "test_vectors")
OP = dict(NOP=0, EMBED=1, MATMUL=2, RMSNORM=3, ROPE=4, ATTN=5,
          SILU=6, EMUL=7, EADD=8, ARGMAX=9, LAYERNORM=10, DONE=15)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", choices=["tiny", "real", "gpt2", "gpt2tiny"], default="tiny")
    ap.add_argument("--layers", type=int, default=999)
    ap.add_argument("--full", action="store_true", help="also run final norm + lm_head + argmax")
    ap.add_argument("--tid", type=int, default=1, help="single-token id (when not --prompt)")
    ap.add_argument("--prompt", action="store_true", help="use golden/golden.npz input_ids (multi-token)")
    ap.add_argument("--tokens", default="", help="comma-separated token ids (overrides --prompt/--tid)")
    ap.add_argument("--upto", default="", help="debug: stop after a layer-0 milestone")
    ap.add_argument("--gen", type=int, default=0, help="incremental decode: generate N tokens after prefill")
    a = ap.parse_args()

    MODELS = {"tiny": ("tiny_int8.npz", "tiny_config.json"),
              "real": ("qwen2_int8.npz", "config.json"),
              "gpt2": ("gpt2_int8.npz", "gpt2_config.json"),
              "gpt2tiny": ("gpt2tiny_int8.npz", "gpt2tiny_config.json")}
    mfile, cfile = MODELS[a.model]
    npz = np.load(os.path.join(ROOT, "model", mfile))
    cfg = json.load(open(os.path.join(ROOT, "model", cfile)))
    arch = cfg.get("arch", "llama")                # "gpt2" (LayerNorm/GELU/learned-pos) vs "llama" (RMSNorm/RoPE/SwiGLU)
    H, FF, V = cfg["hidden_size"], cfg["intermediate_size"], cfg["vocab_size"]
    Hq, Hkv, hd = cfg["num_attention_heads"], cfg["num_key_value_heads"], cfg["head_dim"]
    L = cfg["num_hidden_layers"]
    eps = np.float32(cfg.get("rms_norm_eps", cfg.get("layer_norm_epsilon", 1e-5)))
    theta = cfg.get("rope_theta", 10000.0)
    grp = Hq // Hkv
    has_qkv_bias = cfg.get("has_qkv_bias", True)   # Qwen2/GPT-2: True; Llama/Mistral: False

    if a.tokens:
        token_ids = [int(x) for x in a.tokens.split(",")]
    elif a.prompt:
        token_ids = [int(x) for x in np.load(os.path.join(ROOT, "golden", "golden.npz"))["input_ids"]]
    else:
        token_ids = [a.tid]
    seq = len(token_ids)
    nlayers = min(L, a.layers)
    do_head = a.full and (nlayers == L)

    # activation SRAM (working set) + persistent KV address space. For incremental
    # decode the KV cache must survive across decode steps *and* layers, so it gets
    # its own range >= WORK; the RTL maps addresses >= WORK to a writable KV DRAM
    # (the act SRAM is only WORK words). Decode reuses working slot 0 each step.
    gen = a.gen
    MAXT = seq + gen
    if gen > 0 and not do_head:
        raise SystemExit("--gen requires --full with all layers")
    QD, KD = Hq * hd, Hkv * hd
    region = [("HID", seq*H), ("XN", seq*H), ("Q", seq*QD), ("KP", seq*KD), ("VP", seq*KD),
              ("QR", seq*QD), ("ATTN", seq*QD), ("TMP", seq*H), ("XN2", seq*H),
              ("GATE", seq*FF), ("UP", seq*FF), ("ACTM", seq*FF), ("LOGITS", V)]
    base, b = {}, 0
    for nm, sz in region:
        base[nm] = b; b += sz
    WORK = b                                   # working act words (== RTL act SRAM size)
    KVSZ = nlayers * Hkv * MAXT * hd            # K total (== V total)
    KC, VC = WORK, WORK + KVSZ                  # KV cache lives here -> KV DRAM in RTL
    KVHEAD = MAXT * hd                          # one head's max K|V prefetch
    ACTSZ = WORK
    act = np.zeros(VC + KVSZ, np.float16)       # golden array includes the KV region
    def kc(l, h, p): return KC + (l*Hkv + h)*MAXT*hd + p*hd
    def vc(l, h, p): return VC + (l*Hkv + h)*MAXT*hd + p*hd
    HID, XN, Q, KP, VP, QR, ATTN, TMP, XN2, GATE, UP, ACTM, LOG = (base[k] for k in
        ["HID","XN","Q","KP","VP","QR","ATTN","TMP","XN2","GATE","UP","ACTM","LOGITS"])
    emb_toks = []                               # tokens actually embedded (for emem dump size)

    wblocks, woff, pmem, instrs = [], [0], [], []
    if arch == "gpt2":
        wte, wpe = npz["wte_f16"], npz["wpe_f16"]    # token + learned position emb
        emem = np.zeros((MAXT, H), np.float16)       # per-position wte+wpe, filled in forward
        silu_lut = build_gelu_lut()                  # GPT-2 MLP activation (via the SILU LUT op)
    else:
        emem = npz["embed_f16"]
        silu_lut = build_silu_lut()
    exp_lut = build_exp_lut()
    inv_sqrt = np.float32(1.0 / np.sqrt(hd))

    def add_w(q):
        off = woff[0]
        wblocks.append(np.ascontiguousarray(q).reshape(-1).astype(np.uint8))
        woff[0] += q.size
        return off

    def add_p(vec16):
        off = len(pmem)
        pmem.extend(u16(v) for v in np.asarray(vec16).ravel())
        return off

    def emit(op, M=0, N=0, K=0, flags=0, s0=0, s1=0, d=0, a0=0, a1=0):
        instrs.append((op << 248) | (flags << 240) | ((M & 0xFFFF) << 224)
                      | ((N & 0xFFFFFFFF) << 192)
                      | ((s0 & 0xFFFFFFFF) << 160) | ((s1 & 0xFFFFFFFF) << 128)
                      | ((d & 0xFFFFFFFF) << 96) | ((a0 & 0xFFFFFFFF) << 64)
                      | ((a1 & 0xFFFFFFFF) << 32) | (K & 0xFFFFFFFF))

    # cos/sin tables for every position touched (prefill 0..seq-1 + decode seq..MAXT-1)
    cos_all, sin_all, cs = [], [], []
    for pos in range(MAXT):
        c, s = cos_sin(pos, hd)
        cos_all.append(c); sin_all.append(s)
        cs.append((add_p(c), add_p(s)))

    # Register every weight ONCE in forward order (keeps the weight image identical
    # to a pure-prefill build); decode replays the same layers, so weights are
    # added once and matmuls just reference the recorded offsets.
    wt, nrm = {}, {}
    def reg(name, q, s, bias=None):
        hasb = bias is not None
        wo = add_w(q); so = add_p(to_fp16(s)); bo = add_p(to_fp16(bias)) if hasb else 0
        wt[name] = (wo, so, bo, hasb, q, s, bias, q.shape)
    if arch == "gpt2":
        for l in range(nlayers):
            reg((l,'q'), npz["L%d.q.q"%l], npz["L%d.q.s"%l], npz["L%d.q.b"%l])
            reg((l,'k'), npz["L%d.k.q"%l], npz["L%d.k.s"%l], npz["L%d.k.b"%l])
            reg((l,'v'), npz["L%d.v.q"%l], npz["L%d.v.s"%l], npz["L%d.v.b"%l])
            reg((l,'o'), npz["L%d.o.q"%l], npz["L%d.o.s"%l], npz["L%d.o.b"%l])
            reg((l,'fc'), npz["L%d.fc.q"%l], npz["L%d.fc.s"%l], npz["L%d.fc.b"%l])     # H->4H
            reg((l,'proj'), npz["L%d.proj.q"%l], npz["L%d.proj.s"%l], npz["L%d.proj.b"%l])  # 4H->H
            nrm[(l,'ln1g')] = add_p(npz["L%d.ln1"%l]); nrm[(l,'ln1b')] = add_p(npz["L%d.ln1_b"%l])
            nrm[(l,'ln2g')] = add_p(npz["L%d.ln2"%l]); nrm[(l,'ln2b')] = add_p(npz["L%d.ln2_b"%l])
        if do_head:
            reg('lm', npz["lm_head.q"], npz["lm_head.s"])      # tied, no bias
            nrm['lnfg'] = add_p(npz["lnf"]); nrm['lnfb'] = add_p(npz["lnf_b"])
    else:
        for l in range(nlayers):
            p = "L%d." % l
            reg((l,'q'), npz[p+"q_proj.q"], npz[p+"q_proj.s"], npz[p+"q_proj.b"] if has_qkv_bias else None)
            reg((l,'k'), npz[p+"k_proj.q"], npz[p+"k_proj.s"], npz[p+"k_proj.b"] if has_qkv_bias else None)
            reg((l,'v'), npz[p+"v_proj.q"], npz[p+"v_proj.s"], npz[p+"v_proj.b"] if has_qkv_bias else None)
            reg((l,'o'), npz[p+"o_proj.q"], npz[p+"o_proj.s"])
            reg((l,'g'), npz[p+"gate_proj.q"], npz[p+"gate_proj.s"])
            reg((l,'u'), npz[p+"up_proj.q"], npz[p+"up_proj.s"])
            reg((l,'d'), npz[p+"down_proj.q"], npz[p+"down_proj.s"])
            nrm[(l,'in')] = add_p(npz[p+"input_ln"]); nrm[(l,'post')] = add_p(npz[p+"post_ln"])
        if do_head:
            reg('lm', npz["lm_head.q"], npz["lm_head.s"]); nrm['final'] = add_p(npz["final_norm"])

    def mm(xb, name, db, M):
        wo, so, bo, hasb, q, s, bias, (N, Kd) = wt[name]
        emit(OP["MATMUL"], M=M, N=N, K=Kd, flags=(1 if hasb else 0), s0=xb, s1=wo, d=db, a0=so, a1=bo)
        X = act[xb:xb+M*Kd].reshape(M, Kd)
        act[db:db+M*N] = fp.matmul_f16(X, fp.dequant_f16(q, s), to_fp16(bias) if hasb else None).reshape(-1)

    def finalize(cb, cl, ht, gt):
        emit(OP["DONE"])
        os.makedirs(OUT, exist_ok=True)
        maxtid = max(emb_toks)                 # covers prompt + generated tokens
        EMSZ = (maxtid + 1) * H

        def dump(name, it):
            with open(os.path.join(OUT, name), "w") as f:
                f.write("\n".join(it) + "\n")
        wbuf = np.concatenate(wblocks) if wblocks else np.zeros(1, np.uint8)
        wbuf.tofile(os.path.join(OUT, "npu_wmem.bin"))
        if len(wbuf) <= 50_000_000:
            hexlut = np.array(['%02x' % i for i in range(256)], dtype='U2')
            with open(os.path.join(OUT, "npu_wmem.hex"), "w") as f:
                for i in range(0, len(wbuf), 4000000):
                    f.write('\n'.join(hexlut[wbuf[i:i+4000000]])); f.write('\n')
        dump("npu_pmem.hex", ("%04x" % v for v in pmem))
        dump("npu_emem.hex", ("%04x" % u16(emem[t, dd]) for t in range(maxtid+1) for dd in range(H)))
        dump("npu_slut.hex", ("%04x" % int(v) for v in silu_lut))
        dump("npu_elut.hex", ("%04x" % int(v) for v in exp_lut))
        dump("npu_imem.hex", ("%064x" % w for w in instrs))      # iverilog (256-bit/word)
        # ucode in DRAM as 64-bit AXI beats, 4 beats/instr, LSW first (beat0=instr[63:0]).
        # The sequencer fetches 4 beats at pc*4 via the AXI reader and reassembles.
        dump("npu_ucode.hex", ("%016x" % ((w >> (64*b)) & 0xFFFFFFFFFFFFFFFF)
                               for w in instrs for b in range(4)))
        dump("npu_chk.hex", ("%04x" % u16(act[cb+i]) for i in range(cl)))
        with open(os.path.join(OUT, "npu_params.vh"), "w") as f:
            f.write("`define NPU_ACTSZ %d\n`define NPU_WSZ %d\n`define NPU_PSZ %d\n"
                    "`define NPU_EMSZ %d\n`define NPU_NINST %d\n`define NPU_CHK_BASE %d\n"
                    "`define NPU_CHK_LEN %d\n`define NPU_HAS_TOK %d\n`define NPU_EXP_TOK %d\n"
                    "`define NPU_KC %d\n`define NPU_VC %d\n`define NPU_KVSZ %d\n`define NPU_KVHEAD %d\n"
                    "`define NPU_INVK 32'h%08x\n`define NPU_EPS 32'h%08x\n`define NPU_INVSQRT 32'h%08x\n"
                    % (ACTSZ, max(woff[0], 1), max(len(pmem), 1), EMSZ, len(instrs), cb, cl, ht, gt,
                       KC, VC, KVSZ, KVHEAD,
                       u32(np.float32(1.0/H)), u32(np.float32(eps)), u32(np.float32(1.0/np.sqrt(hd)))))
        print("compiled[%s seq=%d gen=%d]: %d instrs, wmem=%d, chk=[%d,+%d] tok=%s"
              % (a.model, seq, gen, len(instrs), woff[0], cb, cl, gt if ht else "-"))
        raise SystemExit(0)

    # ---------------- per-layer forward over (working slot, absolute position) ----------------
    def decoder_layer(l, pairs):
        M, s0 = len(pairs), pairs[0][0]
        for (slot, pos) in pairs:                                 # input RMSNorm
            emit(OP["RMSNORM"], K=H, s0=HID+slot*H, d=XN+slot*H, a0=nrm[(l,'in')])
            act[XN+slot*H:XN+slot*H+H] = rmsnorm_model(act[HID+slot*H:HID+slot*H+H], npz["L%d.input_ln"%l], H)[0]
        mm(XN+s0*H, (l,'q'), Q+s0*QD, M)                          # QKV projections
        mm(XN+s0*H, (l,'k'), KP+s0*KD, M)
        mm(XN+s0*H, (l,'v'), VP+s0*KD, M)
        for (slot, pos) in pairs:                                 # RoPE q; RoPE k & copy v -> KV DRAM
            (co, si) = cs[pos]; (c0, s0o) = cs[0]
            for i in range(Hq):
                so, do_ = Q+slot*QD+i*hd, QR+slot*QD+i*hd
                emit(OP["ROPE"], M=hd, s0=so, d=do_, a0=co, a1=si)
                act[do_:do_+hd] = rope_model(act[so:so+hd], cos_all[pos], sin_all[pos], hd)
            for h in range(Hkv):
                so = KP+slot*KD+h*hd
                emit(OP["ROPE"], M=hd, s0=so, d=kc(l,h,pos), a0=co, a1=si)
                act[kc(l,h,pos):kc(l,h,pos)+hd] = rope_model(act[so:so+hd], cos_all[pos], sin_all[pos], hd)
                sv = VP+slot*KD+h*hd                              # copy v (identity RoPE at pos 0)
                emit(OP["ROPE"], M=hd, s0=sv, d=vc(l,h,pos), a0=c0, a1=s0o)
                act[vc(l,h,pos):vc(l,h,pos)+hd] = rope_model(act[sv:sv+hd], cos_all[0], sin_all[0], hd)
        for (slot, pos) in pairs:                                 # causal attention (keys 0..pos)
            Lk = pos + 1
            for i in range(Hq):
                h = i // grp
                qo, ao = QR+slot*QD+i*hd, ATTN+slot*QD+i*hd
                emit(OP["ATTN"], M=hd, N=Lk, s0=qo, s1=kc(l,h,0), d=ao, a0=vc(l,h,0))
                qv = act[qo:qo+hd]
                kcache = act[kc(l,h,0):kc(l,h,0)+Lk*hd].reshape(Lk, hd)
                vcache = act[vc(l,h,0):vc(l,h,0)+Lk*hd].reshape(Lk, hd)
                act[ao:ao+hd] = attn_model(qv, kcache, vcache, Lk, hd, inv_sqrt, exp_lut)
        mm(ATTN+s0*QD, (l,'o'), TMP+s0*H, M)                      # o_proj + residual
        emit(OP["EADD"], K=M*H, s0=HID+s0*H, s1=TMP+s0*H, d=HID+s0*H)
        act[HID+s0*H:HID+s0*H+M*H] = fp.f16_add(act[HID+s0*H:HID+s0*H+M*H], act[TMP+s0*H:TMP+s0*H+M*H])
        for (slot, pos) in pairs:                                 # post-attn RMSNorm
            emit(OP["RMSNORM"], K=H, s0=HID+slot*H, d=XN2+slot*H, a0=nrm[(l,'post')])
            act[XN2+slot*H:XN2+slot*H+H] = rmsnorm_model(act[HID+slot*H:HID+slot*H+H], npz["L%d.post_ln"%l], H)[0]
        mm(XN2+s0*H, (l,'g'), GATE+s0*FF, M)                      # SwiGLU MLP + residual
        emit(OP["SILU"], K=M*FF, s0=GATE+s0*FF, d=GATE+s0*FF)
        gb = np.ascontiguousarray(act[GATE+s0*FF:GATE+s0*FF+M*FF]).view(np.uint16)
        act[GATE+s0*FF:GATE+s0*FF+M*FF] = silu_lut.view(np.float16)[gb]
        mm(XN2+s0*H, (l,'u'), UP+s0*FF, M)
        emit(OP["EMUL"], K=M*FF, s0=GATE+s0*FF, s1=UP+s0*FF, d=ACTM+s0*FF)
        act[ACTM+s0*FF:ACTM+s0*FF+M*FF] = fp.f16_mul(act[GATE+s0*FF:GATE+s0*FF+M*FF], act[UP+s0*FF:UP+s0*FF+M*FF])
        mm(ACTM+s0*FF, (l,'d'), TMP+s0*H, M)
        emit(OP["EADD"], K=M*H, s0=HID+s0*H, s1=TMP+s0*H, d=HID+s0*H)
        act[HID+s0*H:HID+s0*H+M*H] = fp.f16_add(act[HID+s0*H:HID+s0*H+M*H], act[TMP+s0*H:TMP+s0*H+M*H])

    def head(slot):                                               # final norm + lm_head + argmax
        emit(OP["RMSNORM"], K=H, s0=HID+slot*H, d=XN+slot*H, a0=nrm['final'])
        act[XN+slot*H:XN+slot*H+H] = rmsnorm_model(act[HID+slot*H:HID+slot*H+H], npz["final_norm"], H)[0]
        mm(XN+slot*H, 'lm', LOG, 1)
        emit(OP["ARGMAX"], N=V, s0=LOG)
        return int(np.argmax(act[LOG:LOG+V].astype(np.float32)))

    # ---------------- GPT-2 forward (LayerNorm, learned pos, MHA, GELU MLP) ----------------
    def gpt2_embed(slot, gp, token):                              # wte[token] + wpe[gp], folded into emem
        comb = (wte[token].astype(np.float32) + wpe[gp].astype(np.float32)).astype(np.float16)
        emem[gp] = comb
        emit(OP["EMBED"], M=H, s0=gp, d=HID+slot*H, a0=0); emb_toks.append(gp)
        act[HID+slot*H:HID+slot*H+H] = comb

    def gpt2_layer(l, pairs):
        M, s0 = len(pairs), pairs[0][0]
        (c0, s0o) = cs[0]                                         # identity RoPE = plain copy
        for (slot, pos) in pairs:                                 # LN1
            emit(OP["LAYERNORM"], K=H, s0=HID+slot*H, d=XN+slot*H, a0=nrm[(l,'ln1g')], a1=nrm[(l,'ln1b')])
            act[XN+slot*H:XN+slot*H+H] = layernorm_model(act[HID+slot*H:HID+slot*H+H],
                npz["L%d.ln1"%l], npz["L%d.ln1_b"%l], H, eps)[0]
        mm(XN+s0*H, (l,'q'), Q+s0*QD, M)                          # fused QKV (split at extract)
        mm(XN+s0*H, (l,'k'), KP+s0*KD, M)
        mm(XN+s0*H, (l,'v'), VP+s0*KD, M)
        for (slot, pos) in pairs:                                 # copy K,V -> KV DRAM (no RoPE)
            for h in range(Hkv):
                sk = KP+slot*KD+h*hd
                emit(OP["ROPE"], M=hd, s0=sk, d=kc(l,h,pos), a0=c0, a1=s0o)
                act[kc(l,h,pos):kc(l,h,pos)+hd] = rope_model(act[sk:sk+hd], cos_all[0], sin_all[0], hd)
                sv = VP+slot*KD+h*hd
                emit(OP["ROPE"], M=hd, s0=sv, d=vc(l,h,pos), a0=c0, a1=s0o)
                act[vc(l,h,pos):vc(l,h,pos)+hd] = rope_model(act[sv:sv+hd], cos_all[0], sin_all[0], hd)
        for (slot, pos) in pairs:                                 # MHA (q read directly, no RoPE)
            Lk = pos + 1
            for i in range(Hq):
                h = i // grp
                qo, ao = Q+slot*QD+i*hd, ATTN+slot*QD+i*hd
                emit(OP["ATTN"], M=hd, N=Lk, s0=qo, s1=kc(l,h,0), d=ao, a0=vc(l,h,0))
                qv = act[qo:qo+hd]
                kcache = act[kc(l,h,0):kc(l,h,0)+Lk*hd].reshape(Lk, hd)
                vcache = act[vc(l,h,0):vc(l,h,0)+Lk*hd].reshape(Lk, hd)
                act[ao:ao+hd] = attn_model(qv, kcache, vcache, Lk, hd, inv_sqrt, exp_lut)
        mm(ATTN+s0*QD, (l,'o'), TMP+s0*H, M)                      # c_proj + residual
        emit(OP["EADD"], K=M*H, s0=HID+s0*H, s1=TMP+s0*H, d=HID+s0*H)
        act[HID+s0*H:HID+s0*H+M*H] = fp.f16_add(act[HID+s0*H:HID+s0*H+M*H], act[TMP+s0*H:TMP+s0*H+M*H])
        for (slot, pos) in pairs:                                 # LN2
            emit(OP["LAYERNORM"], K=H, s0=HID+slot*H, d=XN2+slot*H, a0=nrm[(l,'ln2g')], a1=nrm[(l,'ln2b')])
            act[XN2+slot*H:XN2+slot*H+H] = layernorm_model(act[HID+slot*H:HID+slot*H+H],
                npz["L%d.ln2"%l], npz["L%d.ln2_b"%l], H, eps)[0]
        mm(XN2+s0*H, (l,'fc'), GATE+s0*FF, M)                     # c_fc -> GELU -> c_proj (non-gated)
        emit(OP["SILU"], K=M*FF, s0=GATE+s0*FF, d=GATE+s0*FF)
        gb = np.ascontiguousarray(act[GATE+s0*FF:GATE+s0*FF+M*FF]).view(np.uint16)
        act[GATE+s0*FF:GATE+s0*FF+M*FF] = silu_lut.view(np.float16)[gb]
        mm(GATE+s0*FF, (l,'proj'), TMP+s0*H, M)
        emit(OP["EADD"], K=M*H, s0=HID+s0*H, s1=TMP+s0*H, d=HID+s0*H)
        act[HID+s0*H:HID+s0*H+M*H] = fp.f16_add(act[HID+s0*H:HID+s0*H+M*H], act[TMP+s0*H:TMP+s0*H+M*H])

    def gpt2_head(slot):
        emit(OP["LAYERNORM"], K=H, s0=HID+slot*H, d=XN+slot*H, a0=nrm['lnfg'], a1=nrm['lnfb'])
        act[XN+slot*H:XN+slot*H+H] = layernorm_model(act[HID+slot*H:HID+slot*H+H], npz["lnf"], npz["lnf_b"], H, eps)[0]
        mm(XN+slot*H, 'lm', LOG, 1)
        emit(OP["ARGMAX"], N=V, s0=LOG)
        return int(np.argmax(act[LOG:LOG+V].astype(np.float32)))

    # ---------------- run: embed prompt -> prefill -> incremental decode ----------------
    if arch == "gpt2":
        for pos in range(seq):
            gpt2_embed(pos, pos, token_ids[pos])
        for l in range(nlayers):
            gpt2_layer(l, [(i, i) for i in range(seq)])
        if not do_head:
            finalize(HID, seq*H, 0, 0)
        toks = list(token_ids)
        toks.append(gpt2_head(seq-1))
        for step in range(gen):
            t = seq + step
            gpt2_embed(0, t, toks[t])
            for l in range(nlayers):
                gpt2_layer(l, [(0, t)])
            toks.append(gpt2_head(0))
        finalize(LOG, V, 1, toks[-1])

    # ---------------- run (Llama/Qwen): embed prompt -> prefill -> incremental decode --------
    for pos in range(seq):
        emit(OP["EMBED"], M=H, s0=token_ids[pos], d=HID+pos*H, a0=0); emb_toks.append(token_ids[pos])
        act[HID+pos*H:HID+pos*H+H] = emem[token_ids[pos]]
    for l in range(nlayers):
        decoder_layer(l, [(i, i) for i in range(seq)])
    if not do_head:
        finalize(HID, seq*H, 0, 0)
    toks = list(token_ids)
    toks.append(head(seq-1))                                      # first generated token
    for step in range(gen):                                       # single-token decode steps
        t = seq + step
        emit(OP["EMBED"], M=H, s0=toks[t], d=HID, a0=0); emb_toks.append(toks[t])
        act[HID:HID+H] = emem[toks[t]]
        for l in range(nlayers):
            decoder_layer(l, [(0, t)])
        toks.append(head(0))
    finalize(LOG, V, 1, toks[-1])


if __name__ == "__main__":
    main()
