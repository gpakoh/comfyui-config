"""Build-time smoke test: компилятор Triton обязан собирать reduction-ядро.

Регрессия-guard. На Python 3.11.0~rc1 из jammy-updates/universe компилятор
Triton 3.5.0 падает с SIGSEGV на `self.builder.options = options` внутри
`ast_to_ttir`, то есть до вызова ptxas и без CUDA-контекста. Проверка
намеренно не трогает GPU: цель здесь — фронтенд Triton, поэтому целевое
устройство (sm_86, RTX 3090) задаётся явно. Численная корректность ядер
проверяется отдельно на машине, где GPU доступен.
"""

import sys

import triton
import triton.language as tl
from triton.backends.compiler import GPUTarget
from triton.compiler.compiler import ASTSource, compile as tcompile


@triton.jit
def k_sum(x_ptr, o_ptr, C, BLOCK: tl.constexpr):
    r = tl.program_id(0)
    offs = tl.arange(0, BLOCK)
    m = offs < C
    tl.store(o_ptr + r, tl.sum(tl.load(x_ptr + r * C + offs, mask=m, other=0.0), axis=0))


def main() -> int:
    if sys.version_info[:3] < (3, 11, 17):
        print(
            f"FAIL: python {'.'.join(map(str, sys.version_info[:3]))} — "
            "Triton 3.5.0 падает с SIGSEGV на 3.11.0~rc1, нужен >= 3.11.17"
        )
        return 1

    source = ASTSource(
        fn=k_sum,
        signature={"x_ptr": "*fp32", "o_ptr": "*fp32", "C": "i32", "BLOCK": "constexpr"},
        constexprs={"BLOCK": 1024},
    )
    kernel = tcompile(source, target=GPUTarget("cuda", 86, 32))
    if kernel is None:
        print("FAIL: tcompile вернул None")
        return 1

    print(f"SUCCESS: triton {triton.__version__} | tl.sum reduction compiled for sm_86")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())