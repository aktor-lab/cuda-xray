"""Deterministic parser inputs. These are text samples, never assembled or run."""
import random


PTX_OPS = """
ld.local.u32 st.local.u8 bar.sync barrier.cta.sync bar.warp.sync membar.gl fence.sc.sys
createpolicy.fractional.L2::evict_last.b64 createpolicy.L2::evict_first
ld.global.L1::no_allocate.L2::evict_first.v4.u32 st.global.L2::evict_last.b64
cp.async.bulk.tensor cp.async.bulk.commit_group cp.async.bulk.prefetch.L2.global
cp.async.bulk.wait_group cp.async.cg.shared.global cp.async.wait_group cp.async.wait_all
cp.async.commit_group shfl.sync.idx.b32 atom.global.add.u32 red.global.max.s32
griddepcontrol.wait mma.sync.aligned.kind::mxf4nvf4.e2m1.ue4m3
mma.sync.aligned.e4m3.e5m2 wgmma.mma_async tcgen05.mma cvt.e2m1x2 cvt.e5m2
ld.acquire.gpu.global.u32 st.release.cta.shared::cta.u16 ld.volatile.local.b32 add.u32 bra.uni ret
""".split()
SASS_OPS = """
BAR BAR.SYNC BAR.CTA.SYNC BSYNC DEPBAR WARPSYNC MEMBAR.SC FENCE LDL STL
LDGSTS.EF UTMAFENCE UTMAPF UTMACMDFLUSH TMAWAIT UTMALDG UTMASTG
LDG.E.128.EF.NA STG.EL.CS LDG.EVICT_FIRST STG.EVICT_LAST.NO_ALLOCATE
SHFL ATOM RED GRIDDEPCONTROL.WAIT HMMA IMMA QMMA OMMA.FP4.UE4M3 OMMA.E4M3
DMMA GMMA WGMMA TCGEN05 UTCMMA F2FP.F8 CVT.E2M1 CVT.MXF4 CVT.E5M2 NOP EXIT
""".split()
for family in ("ld.global", "st.global", "ld.shared", "st.shared"):
    for width in ("u8", "s16", "bf16", "b32", "f64", "b128", "b256", "v2.b32", "v4.u8", "v8.f32"):
        PTX_OPS.append(f"{family}.{width}")
for family in ("LDG", "STG", "LDS", "STS"):
    for width in ("U8", "S16", "32", "64", "128", "256", "V2", "V4", "V8"):
        SASS_OPS.append(f"{family}.{width}")


def fixture(kind, *, seed=417, functions=8, instructions=2048):
    rng = random.Random(seed)
    ptx = kind == "ptx"
    lines = [".version 8.7\n.target sm_120a" if ptx else "code for sm_120a"]
    ops = PTX_OPS if ptx else SASS_OPS
    for i in range(functions):
        lines.append(f".visible .entry sample_{i}() {{" if ptx else f"Function : sample_{i}")
        for j in range(instructions):
            op = rng.choice(ops)
            if ptx:
                guard = rng.choice(["", "@!%p0 ", "@%active ", "L: ", "/* skip */ "])
                operands = "0x3" if op.startswith("bar") else "%r1, [%rd1]"
                lines.append(f"    {guard}{op} {operands};")
            else:
                guard = rng.choice(["", "@P1 ", "@!UP2 ", "@PT "])
                operands = "0x3" if op.startswith("BAR") else "R1, [R2]"
                lines.append(f"  /*{16*j:04x}*/ {guard}{op} {operands}; /* 0x1234 */")
        if ptx:
            lines.append("}")
    return "\n".join(lines) + "\n"
