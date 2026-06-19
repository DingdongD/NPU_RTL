#!/usr/bin/env python3
"""Run repeatable Yosys synthesis snapshots for selected RTL tops.

This is not a replacement for a placed-and-routed ASIC flow. It can use the
generic Yosys `cells.lib` for quick trends or a real liberty file, such as
Sky130 HD, for mapped cell-area snapshots.
"""
import argparse
import os
import re
import subprocess
import sys


ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
OUT = os.path.join(ROOT, "synth", "out")
LIB = "/usr/share/yosys/cells.lib"
SKY130_LIB = os.path.join(ROOT, "synth", "lib", "sky130_fd_sc_hd__tt_025C_1v80.lib")


CLEAN_COMMON = [
    "rtl/common/int8_to_fp16.v",
    "rtl/common/fp16_add.v",
    "rtl/common/fp16_mul.v",
    "rtl/common/fp16_mul_f16.v",
    "rtl/common/fp16_mul_pipe3.v",
    "rtl/common/fp16_to_fp32.v",
    "rtl/common/fp32_add.v",
    "rtl/common/fp32_add_pipe4.v",
    "rtl/common/fp32_mul.v",
    "rtl/common/fp32_mul_pipe3.v",
    "rtl/common/fp32_recip_pipe.v",
    "rtl/common/fp32_to_fp16.v",
    "rtl/common/rsqrt_fp32.v",
    "rtl/common/rsqrt_fp32_pipe.v",
]

OASIS_COMMON = [
    "rtl/common/oasis/fp16_adder.v",
    "rtl/common/oasis/fp16_minmax_cmp.v",
    "rtl/common/oasis/fp16_mul.v",
    "rtl/common/oasis/int_to_fp16.v",
]

OASIS_COMPUTE = [
    "rtl/compute/oasis/cartesian_product_lut.v",
    "rtl/compute/oasis/clustering_unit.v",
    "rtl/compute/oasis/concat_unit.v",
    "rtl/compute/oasis/dequant_unit.v",
    "rtl/compute/oasis/error_calc_unit.v",
    "rtl/compute/oasis/fp16_error_mac.v",
    "rtl/compute/oasis/fp16_systolic_array.v",
    "rtl/compute/oasis/fp16_ws_pe.v",
    "rtl/compute/oasis/gemm_ctrl.v",
    "rtl/compute/oasis/histogram_accumulator.v",
    "rtl/compute/oasis/index_counter_16.v",
    "rtl/compute/oasis/mac_tree32.v",
    "rtl/compute/oasis/merge_unit.v",
    "rtl/compute/oasis/orizuru16.v",
    "rtl/compute/oasis/orizuru_forest.v",
    "rtl/compute/oasis/pe_line.v",
]

CLEAN_COMPUTE = [
    "rtl/compute/hilbert3d_pipe.v",
    "rtl/compute/hilbert3d_prefix_partition.v",
    "rtl/compute/pe.v",
    "rtl/compute/systolic_array.v",
    "rtl/compute/systolic_matmul.v",
    "rtl/compute/matmul_engine.v",
]

CLEAN_MEM = [
    "rtl/mem/axi_dram.v",
    "rtl/mem/axi_reader.v",
    "rtl/mem/axi_wmem.v",
    "rtl/mem/axi_writer.v",
    "rtl/mem/dram_model.v",
    "rtl/mem/weight_streamer.v",
]

CLEAN_SFU = [
    "rtl/sfu/argmax.v",
    "rtl/sfu/attention.v",
    "rtl/sfu/eltwise.v",
    "rtl/sfu/eltwise_stream.v",
    "rtl/sfu/embed.v",
    "rtl/sfu/layernorm.v",
    "rtl/sfu/layernorm_reduce8_stream.v",
    "rtl/sfu/layernorm_stream.v",
    "rtl/sfu/rmsnorm.v",
    "rtl/sfu/rmsnorm_reduce8_stream.v",
    "rtl/sfu/rope.v",
    "rtl/sfu/rope_stream.v",
    "rtl/sfu/silu.v",
    "rtl/sfu/softmax.v",
    "rtl/sfu/softmax_reduce8_stream.v",
    "rtl/sfu/softmax_pool_reduce8_stream.v",
    "rtl/sfu/softmax_pool4_reduce32_stream.v",
    "rtl/sfu/softmax_stream.v",
]

TARGETS = {
    "int8_to_fp16": {
        "top": "int8_to_fp16",
        "files": ["rtl/common/int8_to_fp16.v"],
    },
    "fp16_add": {
        "top": "fp16_add",
        "files": ["rtl/common/fp16_add.v"],
    },
    "fp16_mul": {
        "top": "fp16_mul",
        "files": ["rtl/common/fp16_mul.v"],
    },
    "fp16_mul_f16": {
        "top": "fp16_mul_f16",
        "files": ["rtl/common/fp16_mul_f16.v"],
    },
    "fp16_mul_pipe3": {
        "top": "fp16_mul_pipe3",
        "files": ["rtl/common/fp16_mul_pipe3.v"],
    },
    "fp16_to_fp32": {
        "top": "fp16_to_fp32",
        "files": ["rtl/common/fp16_to_fp32.v"],
    },
    "fp32_add": {
        "top": "fp32_add",
        "files": ["rtl/common/fp32_add.v"],
    },
    "fp32_add_pipe4": {
        "top": "fp32_add_pipe4",
        "files": ["rtl/common/fp32_add_pipe4.v"],
    },
    "fp32_mul": {
        "top": "fp32_mul",
        "files": ["rtl/common/fp32_mul.v"],
    },
    "fp32_mul_pipe3": {
        "top": "fp32_mul_pipe3",
        "files": ["rtl/common/fp32_mul_pipe3.v"],
    },
    "fp32_recip_pipe": {
        "top": "fp32_recip_pipe",
        "files": ["rtl/common/fp32_add_pipe4.v", "rtl/common/fp32_mul_pipe3.v",
                  "rtl/common/fp32_recip_pipe.v"],
    },
    "fp32_to_fp16": {
        "top": "fp32_to_fp16",
        "files": ["rtl/common/fp32_to_fp16.v"],
    },
    "rsqrt_fp32": {
        "top": "rsqrt_fp32",
        "files": ["rtl/common/fp32_add.v", "rtl/common/fp32_mul.v",
                  "rtl/common/rsqrt_fp32.v"],
    },
    "rsqrt_fp32_pipe": {
        "top": "rsqrt_fp32_pipe",
        "files": ["rtl/common/fp32_add_pipe4.v", "rtl/common/fp32_mul_pipe3.v",
                  "rtl/common/rsqrt_fp32_pipe.v"],
    },
    "argmax": {
        "top": "argmax",
        "files": ["rtl/sfu/argmax.v"],
    },
    "embed": {
        "top": "embed",
        "files": ["rtl/sfu/embed.v"],
    },
    "silu": {
        "top": "silu",
        "files": ["rtl/sfu/silu.v"],
    },
    "eltwise": {
        "top": "eltwise",
        "files": CLEAN_COMMON + ["rtl/sfu/eltwise.v"],
    },
    "eltwise_stream": {
        "top": "eltwise_stream",
        "files": CLEAN_COMMON + ["rtl/sfu/eltwise_stream.v"],
    },
    "layernorm": {
        "top": "layernorm",
        "files": CLEAN_COMMON + ["rtl/sfu/layernorm.v"],
    },
    "layernorm_stream": {
        "top": "layernorm_stream",
        "files": CLEAN_COMMON + ["rtl/sfu/layernorm_stream.v"],
    },
    "layernorm_reduce8_stream": {
        "top": "layernorm_reduce8_stream",
        "files": CLEAN_COMMON + ["rtl/sfu/layernorm_reduce8_stream.v"],
    },
    "rope": {
        "top": "rope",
        "files": CLEAN_COMMON + ["rtl/sfu/rope.v"],
    },
    "rope_stream": {
        "top": "rope_stream",
        "files": CLEAN_COMMON + ["rtl/sfu/rope_stream.v"],
    },
    "rmsnorm": {
        "top": "rmsnorm",
        "files": CLEAN_COMMON + ["rtl/sfu/rmsnorm.v"],
    },
    "rmsnorm_reduce8_stream": {
        "top": "rmsnorm_reduce8_stream",
        "files": CLEAN_COMMON + ["rtl/sfu/rmsnorm_reduce8_stream.v"],
    },
    "softmax": {
        "top": "softmax",
        "files": CLEAN_COMMON + ["rtl/sfu/softmax.v"],
    },
    "softmax_stream": {
        "top": "softmax_stream",
        "files": CLEAN_COMMON + ["rtl/sfu/softmax_stream.v"],
    },
    "softmax_reduce8_stream": {
        "top": "softmax_reduce8_stream",
        "files": CLEAN_COMMON + ["rtl/sfu/softmax_reduce8_stream.v"],
    },
    "softmax_pool_reduce8_stream": {
        "top": "softmax_pool_reduce8_stream",
        "files": CLEAN_COMMON + ["rtl/sfu/softmax_pool_reduce8_stream.v"],
    },
    "softmax_pool4_reduce32_stream": {
        "top": "softmax_pool4_reduce32_stream",
        "files": CLEAN_COMMON + ["rtl/sfu/softmax_pool4_reduce32_stream.v"],
    },
    "attention": {
        "top": "attention",
        "files": CLEAN_COMMON + ["rtl/sfu/attention.v"],
    },
    "pe": {
        "top": "pe",
        "files": CLEAN_COMMON + ["rtl/compute/pe.v"],
    },
    "systolic_array": {
        "top": "systolic_array",
        "files": CLEAN_COMMON + ["rtl/compute/pe.v", "rtl/compute/systolic_array.v"],
    },
    "matmul_engine": {
        "top": "matmul_engine",
        "files": CLEAN_COMMON + ["rtl/compute/matmul_engine.v"],
    },
    "hilbert3d_pipe": {
        "top": "hilbert3d_pipe",
        "files": ["rtl/compute/hilbert3d_pipe.v"],
        "params": {
            "BITS": 10,
            "META_WIDTH": 16,
        },
    },
    "hilbert3d_prefix_partition": {
        "top": "hilbert3d_prefix_partition_top",
        "files": ["rtl/compute/hilbert3d_pipe.v", "rtl/compute/hilbert3d_prefix_partition.v"],
        "params": {
            "BITS": 10,
            "PREFIX": 6,
            "PAYLOAD_W": 16,
            "ADDR_W": 8,
        },
    },
    "systolic_matmul": {
        "top": "systolic_matmul",
        "files": CLEAN_COMMON + ["rtl/mem/axi_reader.v", "rtl/compute/pe.v",
                  "rtl/compute/systolic_array.v", "rtl/compute/systolic_matmul.v"],
        "params": {
            "R": 2,
            "C": 2,
            "KMAX": 16,
        },
    },
    "axi_reader": {
        "top": "axi_reader",
        "files": ["rtl/mem/axi_reader.v"],
    },
    "axi_writer": {
        "top": "axi_writer",
        "files": ["rtl/mem/axi_writer.v"],
    },
    "axi_dram": {
        "top": "axi_dram",
        "files": ["rtl/mem/axi_dram.v"],
        "params": {
            "DEPTH": 64,
        },
    },
    "axi_wmem": {
        "top": "axi_wmem",
        "files": ["rtl/mem/axi_wmem.v"],
        "params": {
            "WSZ": 256,
        },
    },
    "dram_model": {
        "top": "dram_model",
        "files": ["rtl/mem/dram_model.v"],
        "params": {
            "MEM_BYTES": 64,
        },
    },
    "weight_streamer": {
        "top": "weight_streamer",
        "files": ["rtl/mem/weight_streamer.v"],
    },
    "llm_core_manager": {
        "top": "llm_core_manager",
        "files": ["rtl/top/llm_core_manager.v"],
    },
    "npu_top_tiny": {
        "top": "npu_top",
        "files": CLEAN_COMMON + CLEAN_SFU + CLEAN_COMPUTE + CLEAN_MEM +
                 ["rtl/top/npu_top.v"],
        "params": {
            "ACTSZ": 64,
            "WSZ": 256,
            "EMSZ": 64,
            "PSZ": 64,
            "NINST": 16,
            "KVSZ": 16,
            "KVHEAD": 16,
        },
    },
    "oasis_mac_tree32": {
        "top": "mac_tree32",
        "files": OASIS_COMMON + ["rtl/compute/oasis/mac_tree32.v"],
    },
    "oasis_fp16_adder": {
        "top": "fp16_adder",
        "files": ["rtl/common/oasis/fp16_adder.v"],
    },
    "oasis_fp16_adder_pipe4": {
        "top": "fp16_adder_pipe4_ftz",
        "files": ["rtl/common/oasis/fp16_adder.v"],
    },
    "oasis_fp16_mul": {
        "top": "fp16_mul",
        "files": ["rtl/common/oasis/fp16_mul.v"],
    },
    "oasis_fp16_mul_pipe3": {
        "top": "fp16_mul_pipe3_ftz",
        "files": ["rtl/common/oasis/fp16_mul.v"],
    },
    "oasis_int_to_fp16": {
        "top": "int_to_fp16",
        "files": ["rtl/common/oasis/int_to_fp16.v"],
    },
    "oasis_fp16_minmax_cmp": {
        "top": "fp16_minmax_cmp",
        "files": ["rtl/common/oasis/fp16_minmax_cmp.v"],
    },
    "oasis_cartesian_product_lut": {
        "top": "cartesian_product_lut",
        "files": ["rtl/compute/oasis/cartesian_product_lut.v"],
    },
    "oasis_clustering_unit": {
        "top": "clustering_unit",
        "files": OASIS_COMMON + ["rtl/compute/oasis/clustering_unit.v"],
    },
    "oasis_concat_unit": {
        "top": "concat_unit",
        "files": ["rtl/compute/oasis/concat_unit.v"],
    },
    "oasis_dequant_unit": {
        "top": "dequant_unit",
        "files": OASIS_COMMON + ["rtl/compute/oasis/dequant_unit.v"],
    },
    "oasis_dequant_unit_pipe": {
        "top": "dequant_unit_pipe",
        "files": OASIS_COMMON + ["rtl/compute/oasis/dequant_unit.v"],
    },
    "oasis_error_calc_unit": {
        "top": "error_calc_unit",
        "files": OASIS_COMMON + ["rtl/compute/oasis/error_calc_unit.v"],
    },
    "oasis_fp16_error_mac": {
        "top": "fp16_error_mac",
        "files": OASIS_COMMON + ["rtl/compute/oasis/fp16_error_mac.v"],
    },
    "oasis_fp16_ws_pe": {
        "top": "fp16_ws_pe",
        "files": OASIS_COMMON + ["rtl/compute/oasis/fp16_ws_pe.v"],
    },
    "oasis_fp16_systolic_array": {
        "top": "fp16_systolic_array",
        "files": OASIS_COMMON + ["rtl/compute/oasis/fp16_ws_pe.v",
                  "rtl/compute/oasis/fp16_systolic_array.v"],
        "params": {
            "ARRAY_I": 2,
            "ARRAY_J": 2,
        },
    },
    "oasis_gemm_ctrl": {
        "top": "gemm_ctrl",
        "files": OASIS_COMMON + OASIS_COMPUTE,
        "params": {
            "PE_LINES": 2,
        },
    },
    "oasis_merge_unit": {
        "top": "merge_unit",
        "files": OASIS_COMMON + ["rtl/compute/oasis/merge_unit.v"],
    },
    "oasis_orizuru16": {
        "top": "orizuru16",
        "files": OASIS_COMMON + ["rtl/compute/oasis/orizuru16.v"],
    },
    "oasis_orizuru_forest": {
        "top": "orizuru_forest",
        "files": OASIS_COMMON + ["rtl/compute/oasis/orizuru16.v",
                  "rtl/compute/oasis/orizuru_forest.v"],
    },
    "oasis_index_counter16": {
        "top": "index_counter_16",
        "files": ["rtl/compute/oasis/index_counter_16.v"],
    },
    "oasis_histogram": {
        "top": "histogram_accumulator",
        "files": ["rtl/compute/oasis/histogram_accumulator.v"],
    },
    "oasis_index_counter16_small": {
        "top": "index_counter_16",
        "files": ["rtl/compute/oasis/index_counter_16.v"],
        "params": {
            "CP_IDX_W": 4,
            "CP_ENTRIES": 16,
            "INPUTS": 4,
            "LOCAL_CNT_W": 3,
        },
    },
    "oasis_histogram_small": {
        "top": "histogram_accumulator",
        "files": ["rtl/compute/oasis/histogram_accumulator.v"],
        "params": {
            "CP_ENTRIES": 16,
            "LOCAL_CNT_W": 3,
            "NUM_COUNTERS": 16,
            "HIST_W": 8,
        },
    },
    "oasis_pe_line": {
        "top": "pe_line",
        "files": OASIS_COMMON + OASIS_COMPUTE,
    },
    "oasis_top": {
        "top": "oasis_top",
        "files": OASIS_COMMON + OASIS_COMPUTE + ["rtl/top/oasis/oasis_top.v"],
    },
    "oasis_top_small": {
        "top": "oasis_top",
        "files": OASIS_COMMON + OASIS_COMPUTE + ["rtl/top/oasis/oasis_top.v"],
        "params": {
            "PE_LINES": 2,
            "K_MAX": 16,
            "N_MAX": 2,
            "CLUSTER_UNITS": 1,
            "ERR_MACS_PER_LINE": 2,
        },
    },
}

GROUPS = {
    "clean_common": [
        "int8_to_fp16", "fp16_add", "fp16_mul", "fp16_mul_f16",
        "fp16_mul_pipe3", "fp16_to_fp32", "fp32_add", "fp32_add_pipe4",
        "fp32_mul", "fp32_mul_pipe3", "fp32_recip_pipe", "fp32_to_fp16",
        "rsqrt_fp32", "rsqrt_fp32_pipe",
    ],
    "clean_sfu": [
        "argmax", "embed", "silu", "eltwise", "layernorm", "rope",
        "rmsnorm", "softmax", "attention",
    ],
    "clean_compute": [
        "pe", "systolic_array", "matmul_engine", "systolic_matmul",
    ],
    "mem": [
        "axi_reader", "axi_writer", "axi_dram", "axi_wmem",
        "dram_model", "weight_streamer",
    ],
    "oasis_common": [
        "oasis_fp16_adder", "oasis_fp16_adder_pipe4", "oasis_fp16_mul",
        "oasis_fp16_mul_pipe3", "oasis_int_to_fp16", "oasis_fp16_minmax_cmp",
    ],
    "oasis_compute": [
        "oasis_cartesian_product_lut", "oasis_clustering_unit",
        "oasis_concat_unit", "oasis_dequant_unit", "oasis_dequant_unit_pipe",
        "oasis_error_calc_unit", "oasis_fp16_error_mac", "oasis_fp16_ws_pe",
        "oasis_fp16_systolic_array", "oasis_index_counter16",
        "oasis_histogram", "oasis_mac_tree32", "oasis_merge_unit",
        "oasis_orizuru16", "oasis_orizuru_forest",
    ],
    "top_control": [
        "llm_core_manager", "npu_top_tiny",
    ],
}
GROUPS["active_fast"] = (
    GROUPS["clean_common"] + GROUPS["clean_sfu"] + GROUPS["clean_compute"] +
    GROUPS["mem"] + GROUPS["oasis_common"] + GROUPS["oasis_compute"] +
    GROUPS["top_control"]
)


def rel(path):
    return os.path.join(ROOT, path)


def run_target(name, abc=False, map_memory=False, write_netlist=False, liberty=LIB):
    cfg = TARGETS[name]
    top = cfg["top"]
    os.makedirs(OUT, exist_ok=True)
    script = os.path.join(OUT, "%s.ys" % name)
    log = os.path.join(OUT, "%s.log" % name)
    netlist = os.path.join(OUT, "%s_mapped.v" % name)

    with open(script, "w") as f:
        f.write("read_verilog -sv -I%s %s\n" %
                (rel("rtl/common"), " ".join(rel(p) for p in cfg["files"])))
        for param, value in cfg.get("params", {}).items():
            f.write("chparam -set %s %s %s\n" % (param, value, top))
        f.write("hierarchy -check -top %s\n" % top)
        f.write("proc; opt; fsm; opt; memory -nomap; opt\n")
        f.write("stat -top %s\n" % top)
        if map_memory:
            f.write("memory_map; opt\n")
            f.write("stat -top %s\n" % top)
        f.write("techmap; opt\n")
        if abc:
            if liberty != LIB:
                f.write("dfflibmap -liberty %s\n" % liberty)
            f.write("abc -liberty %s\n" % liberty)
            f.write("clean\n")
            f.write("stat -top %s -liberty %s\n" % (top, liberty))
        else:
            f.write("clean\n")
            f.write("stat -top %s\n" % top)
        if write_netlist:
            f.write("write_verilog -noattr %s\n" % netlist)

    with open(log, "w") as lf:
        proc = subprocess.run(["yosys", "-s", script], cwd=ROOT, stdout=lf, stderr=subprocess.STDOUT)
    return proc.returncode, log


def extract_summary(log_path):
    text = open(log_path, errors="replace").read()
    status = "PASS"
    if "ERROR:" in text or "Syntax error" in text:
        status = "FAIL"

    areas = re.findall(r"Chip area for (?:top )?module '\\?([^']+)':\s+([0-9.]+)", text)
    cells = re.findall(r"Number of cells:\s+([0-9]+)", text)
    wires = re.findall(r"Number of wire bits:\s+([0-9]+)", text)
    memories = re.findall(r"Number of memories:\s+([0-9]+)", text)
    mem_bits = re.findall(r"Number of memory bits:\s+([0-9]+)", text)

    area = areas[-1][1] if areas else "n/a"
    cell_count = cells[-1] if cells else "n/a"
    wire_bits = wires[-1] if wires else "n/a"
    memory_count = memories[-1] if memories else "n/a"
    memory_bits = mem_bits[-1] if mem_bits else "n/a"
    return {
        "status": status,
        "area": area,
        "cells": cell_count,
        "wire_bits": wire_bits,
        "memories": memory_count,
        "memory_bits": memory_bits,
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("targets", nargs="*", default=["argmax", "oasis_mac_tree32", "oasis_pe_line", "oasis_top"])
    ap.add_argument("--list", action="store_true")
    ap.add_argument("--abc", action="store_true", help="try ABC/liberty mapping")
    ap.add_argument("--liberty", default=LIB, help="liberty file for ABC/stat")
    ap.add_argument("--sky130", action="store_true", help="use synth/lib/sky130_fd_sc_hd__tt_025C_1v80.lib")
    ap.add_argument("--map-memory", action="store_true", help="expand inferred memories into flops/gates")
    ap.add_argument("--write-netlist", action="store_true")
    args = ap.parse_args()

    if args.list:
        for name in sorted(TARGETS):
            print(name)
        print("\nGroups:")
        for name in sorted(GROUPS):
            print("@%s" % name)
        return 0

    liberty = SKY130_LIB if args.sky130 else args.liberty
    if args.abc and not os.path.exists(liberty):
        print("liberty file not found: %s" % liberty, file=sys.stderr)
        return 2

    failures = 0
    rows = []
    expanded_targets = []
    for item in args.targets:
        if item.startswith("@"):
            group_name = item[1:]
            if group_name not in GROUPS:
                print("unknown synth group: %s" % item, file=sys.stderr)
                return 2
            expanded_targets.extend(GROUPS[group_name])
        else:
            expanded_targets.append(item)

    for name in expanded_targets:
        if name not in TARGETS:
            print("unknown synth target: %s" % name, file=sys.stderr)
            return 2
        rc, log = run_target(name, abc=args.abc, map_memory=args.map_memory,
                             write_netlist=args.write_netlist, liberty=liberty)
        summary = extract_summary(log)
        if rc != 0 or summary["status"] != "PASS":
            failures += 1
            summary["status"] = "FAIL"
        rows.append((name, log, summary))

    lib_label = os.path.basename(liberty) if args.abc else "generic"
    print("| Target | Status | Cells | Area(%s) | Wire bits | Memories | Memory bits | Log |" % lib_label)
    print("| --- | --- | ---: | ---: | ---: | ---: | ---: | --- |")
    for name, log, s in rows:
        print("| %s | %s | %s | %s | %s | %s | %s | %s |" %
              (name, s["status"], s["cells"], s["area"], s["wire_bits"],
               s["memories"], s["memory_bits"], os.path.relpath(log, ROOT)))

    return 1 if failures else 0


if __name__ == "__main__":
    sys.exit(main())
