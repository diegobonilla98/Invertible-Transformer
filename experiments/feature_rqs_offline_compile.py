import json
from pathlib import Path

import triton
from triton.backends.compiler import GPUTarget
from triton.compiler import ASTSource

from src.architectures.fused_feature_rqs import _rqs_backward, _rqs_forward


OUTPUT = Path(__file__).parent / "results" / "feature_rqs_offline_compile.json"
TARGET = GPUTarget("cuda", 89, 32)


def build(kernel, dtype, inverse):
    pointer_arguments = 6 if kernel is _rqs_forward else 8
    constants = {"knots": 9, "steps": 4, "bound": 3.0, "inverse": inverse, "tile": 128}
    if kernel is _rqs_backward:
        constants["knot_tile"] = 16
    signatures = {
        name: ("*" + dtype if index < pointer_arguments else "i32")
        for index, name in enumerate(kernel.arg_names)
        if name not in constants
    }
    source = ASTSource(kernel, signature=signatures, constexprs=constants)
    artifact = triton.compile(source, target=TARGET, options={"enable_fp_fusion": False})
    ptx, binary = artifact.asm["ptx"], artifact.asm["cubin"]
    assert ".target sm_89" in ptx and len(binary) > 0
    return {"kernel": kernel.__name__, "dtype": dtype, "inverse": inverse,
            "ptx_bytes": len(ptx.encode("utf-8")), "cubin_bytes": len(binary)}


def main():
    rows = [build(k, dtype, inverse) for k in (_rqs_forward, _rqs_backward)
            for dtype in ("fp32", "fp64") for inverse in (False, True)]
    record = {"triton": triton.__version__, "target": "cuda:sm89", "bins": 8, "device_launch": False, "records": rows}
    OUTPUT.write_text(json.dumps(record, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    print(OUTPUT)


if __name__ == "__main__":
    main()
