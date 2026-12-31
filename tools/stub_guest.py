"""Empty stand-ins for the recompiled game code, to compile the runtime without a disc.

Usage: python3 tools/stub_guest.py <hle.txt> <outdir>
"""
import os
import sys

natives = {}
for line in open(sys.argv[1]):
    parts = line.split("#")[0].split()
    if parts and parts[0].startswith("0x"):
        natives.setdefault(parts[1], []).append(int(parts[0], 16))

out = sys.argv[2]
os.makedirs(out, exist_ok=True)
addrs = sorted(a for group in natives.values() for a in group)
with open(os.path.join(out, "ppc_funcs.h"), "w") as h:
    h.write('#pragma once\n#include "ppc_context.h"\n\n')
    for a in addrs:
        h.write(f"PPC_FUNC(sub_{a:08X});\nPPC_FUNC(sub_{a:08X}_orig);\n")
    for name, group in sorted(natives.items()):
        h.write(f"PPC_FUNC(hle_{name});\n")
        if len(group) == 1:
            h.write(f"#define orig_{name} sub_{group[0]:08X}_orig\n#define addr_{name} 0x{group[0]:08X}u\n")
with open(os.path.join(out, "stub.cpp"), "w") as c:
    c.write('#include "ppc_funcs.h"\n\n')
    for name, group in sorted(natives.items()):
        for a in group:
            c.write(f"PPC_FUNC(sub_{a:08X}) {{ hle_{name}(ctx, base); }}\nPPC_FUNC(sub_{a:08X}_orig) {{}}\n")
    c.write("const PPCFuncEntry g_ppc_func_table[] = {\n")
    c.writelines(f"\t{{0x{a:08X}u, sub_{a:08X}}},\n" for a in addrs)
    c.write(f"}};\nconst size_t g_ppc_func_count = {len(addrs)};\n")
    c.write('const PPCSymbol g_ppc_symbols[] = {{0, ""}};\nconst size_t g_ppc_symbol_count = 0;\n')
with open(os.path.join(out, "sources.cmake"), "w") as s:
    s.write("set(PPC_RECOMP_SOURCES ${CMAKE_CURRENT_LIST_DIR}/stub.cpp)\n")
