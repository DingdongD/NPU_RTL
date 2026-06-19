# NPU RTL simulation Makefile. Run from sim/ :  make <target>
# Each target generates vectors (numpy), compiles (iverilog), runs (vvp).
IV      := iverilog
VVP     := vvp
IVFLAGS := -g2012
RTL     := ../rtl
TB      := ../tb
PY      := python3
GEN     := ../sw/gen_vectors.py
BUILD   := build

COMMON  := $(RTL)/common
COMMON_SRC := $(COMMON)/int8_to_fp16.v $(COMMON)/fp16_mul.v $(COMMON)/fp32_add.v \
              $(COMMON)/fp32_mul.v $(COMMON)/fp16_to_fp32.v $(COMMON)/fp32_to_fp16.v

.PHONY: all clean fp16_mul fp16_mul_pipe3 fp32_add fp32_mul fp32_add_pipe4 fp32_mul_pipe3 fp32_recip_pipe rsqrt_fp32_pipe \
        int8_to_fp16 fp16_to_fp32 fp32_to_fp16 primitives pipe_primitives matmul manager argmax embed hilbert3d_pipe hilbert3d_prefix_partition \
        pwl_activation pwl_activation_stream pwl_sweep pwl_int pwl_int_sweep pwl_error perf_sfu_build perf_sfu perf_sfu_sweep perf_models random_golden \
        softmax_pool_reduce8_stream softmax_pool4_reduce32_stream \
        oasis_strict oasis_smoke
all: primitives
primitives: fp16_mul fp32_add fp32_mul int8_to_fp16 fp16_to_fp32 fp32_to_fp16
pipe_primitives: fp32_mul_pipe3 fp32_add_pipe4 fp32_recip_pipe rsqrt_fp32_pipe

PWL_ACT ?= silu
PWL_K ?= 1024
PWL_SEGMENTS ?= 16
PWL_SEED ?= 0
pwl_activation: | $(BUILD)
	$(PY) ../sw/gen_pwl.py --act $(PWL_ACT) --K $(PWL_K) --segments $(PWL_SEGMENTS) --seed $(PWL_SEED)
	$(IV) $(IVFLAGS) -Wall -I../test_vectors -o $(BUILD)/pwl_activation.vvp \
	    $(COMMON)/fp16_to_fp32.v $(COMMON)/fp32_to_fp16.v \
	    $(COMMON)/fp32_mul_pipe3.v $(COMMON)/fp32_add_pipe4.v \
	    $(RTL)/sfu/pwl_activation.v $(TB)/pwl_activation_tb.v
	$(VVP) $(BUILD)/pwl_activation.vvp

pwl_activation_stream: | $(BUILD)
	$(PY) ../sw/gen_pwl.py --act $(PWL_ACT) --K $(PWL_K) --segments $(PWL_SEGMENTS) --seed $(PWL_SEED)
	$(IV) $(IVFLAGS) -Wall -I../test_vectors -o $(BUILD)/pwl_activation_stream.vvp \
	    $(COMMON)/fp16_to_fp32.v $(COMMON)/fp32_to_fp16.v \
	    $(COMMON)/fp32_mul_pipe3.v $(COMMON)/fp32_add_pipe4.v \
	    $(RTL)/sfu/pwl_activation_stream.v $(TB)/pwl_activation_stream_tb.v
	$(VVP) $(BUILD)/pwl_activation_stream.vvp

pwl_sweep: | $(BUILD)
	$(MAKE) pwl_activation PWL_ACT=silu PWL_K=1024 PWL_SEGMENTS=16 PWL_SEED=0
	$(MAKE) pwl_activation PWL_ACT=hswish PWL_K=1024 PWL_SEGMENTS=16 PWL_SEED=1
	$(MAKE) pwl_activation PWL_ACT=gelu PWL_K=1024 PWL_SEGMENTS=16 PWL_SEED=2

PWL_INT_ACT ?= hswish
PWL_INT_K ?= 1024
PWL_INT_SEGMENTS ?= 16
PWL_INT_POWER ?= 5
PWL_INT_SLOPE_FRAC ?= 6
PWL_INT_SEED ?= 0
pwl_int: | $(BUILD)
	$(PY) ../sw/gen_pwl_int.py --act $(PWL_INT_ACT) --K $(PWL_INT_K) \
	    --segments $(PWL_INT_SEGMENTS) --power-bit $(PWL_INT_POWER) \
	    --slope-frac $(PWL_INT_SLOPE_FRAC) --seed $(PWL_INT_SEED)
	$(IV) $(IVFLAGS) -Wall -I../test_vectors -o $(BUILD)/pwl_activation_int.vvp \
	    $(RTL)/sfu/pwl_activation_int.v $(TB)/pwl_activation_int_tb.v
	$(VVP) $(BUILD)/pwl_activation_int.vvp

pwl_int_sweep: | $(BUILD)
	$(MAKE) pwl_int PWL_INT_ACT=silu PWL_INT_K=1024 PWL_INT_SEGMENTS=16 PWL_INT_POWER=5 PWL_INT_SEED=0
	$(MAKE) pwl_int PWL_INT_ACT=hswish PWL_INT_K=1024 PWL_INT_SEGMENTS=16 PWL_INT_POWER=5 PWL_INT_SEED=1
	$(MAKE) pwl_int PWL_INT_ACT=gelu PWL_INT_K=1024 PWL_INT_SEGMENTS=16 PWL_INT_POWER=5 PWL_INT_SEED=2
	$(MAKE) pwl_int PWL_INT_ACT=hswish PWL_INT_K=1024 PWL_INT_SEGMENTS=8 PWL_INT_POWER=6 PWL_INT_SEED=3

PWL_ERR_SAMPLES ?= 0
PWL_ERR_FP_SAMPLES ?= 200000
pwl_error:
	$(PY) ../sw/eval_pwl_error.py --samples $(PWL_ERR_SAMPLES) --fp-samples $(PWL_ERR_FP_SAMPLES) \
	    --markdown ../docs/pwl_error_analysis.md

PERF_OP ?= 0
PERF_K ?= 128
PERF_HD ?= 64
PERF_MODE ?= 0
PERF_SFU_SRC := $(COMMON_SRC) $(COMMON)/fp16_add.v $(COMMON)/fp16_mul_pipe3.v \
                $(COMMON)/fp32_add_pipe4.v $(COMMON)/fp32_mul_pipe3.v \
                $(COMMON)/rsqrt_fp32_pipe.v $(COMMON)/fp32_recip_pipe.v $(RTL)/sfu/silu.v \
                $(RTL)/sfu/rmsnorm.v $(RTL)/sfu/rmsnorm_stream.v \
                $(RTL)/sfu/rmsnorm_reduce8_stream.v \
                $(RTL)/sfu/layernorm.v $(RTL)/sfu/layernorm_stream.v \
                $(RTL)/sfu/layernorm_reduce8_stream.v \
                $(RTL)/sfu/eltwise.v $(RTL)/sfu/eltwise_stream.v \
                $(RTL)/sfu/rope.v $(RTL)/sfu/rope_stream.v \
                $(RTL)/sfu/softmax.v $(RTL)/sfu/softmax_stream.v \
                $(RTL)/sfu/softmax_reduce8_stream.v \
                $(RTL)/sfu/softmax_pool_reduce8_stream.v \
                $(RTL)/sfu/softmax_pool4_reduce32_stream.v \
                $(RTL)/sfu/embed.v $(RTL)/sfu/argmax.v \
                $(RTL)/sfu/pwl_activation.v $(RTL)/sfu/pwl_activation_int.v \
                $(RTL)/sfu/pwl_activation_stream.v

perf_sfu_build: | $(BUILD)
	$(PY) ../sw/gen_pwl.py --act silu --K 16 --segments 16 --seed 0 >/dev/null
	$(PY) ../sw/gen_pwl_int.py --act hswish --K 16 --segments 16 --power-bit 5 --seed 0 >/dev/null
	$(IV) $(IVFLAGS) -Wall -I../test_vectors -o $(BUILD)/perf_sfu.vvp $(PERF_SFU_SRC) $(TB)/perf/perf_sfu_tb.v

perf_sfu: perf_sfu_build
	$(VVP) $(BUILD)/perf_sfu.vvp +OP=$(PERF_OP) +K=$(PERF_K) +HD=$(PERF_HD) +MODE=$(PERF_MODE)

perf_sfu_sweep: perf_sfu_build
	$(VVP) $(BUILD)/perf_sfu.vvp +OP=0 +K=16 +HD=16 +MODE=0
	$(VVP) $(BUILD)/perf_sfu.vvp +OP=0 +K=128 +HD=64 +MODE=0
	$(VVP) $(BUILD)/perf_sfu.vvp +OP=3 +K=16 +HD=16 +MODE=0
	$(VVP) $(BUILD)/perf_sfu.vvp +OP=3 +K=16 +HD=16 +MODE=1
	$(VVP) $(BUILD)/perf_sfu.vvp +OP=4 +K=64 +HD=64 +MODE=0
	$(VVP) $(BUILD)/perf_sfu.vvp +OP=1 +K=16 +HD=16 +MODE=0
	$(VVP) $(BUILD)/perf_sfu.vvp +OP=2 +K=16 +HD=16 +MODE=0
	$(VVP) $(BUILD)/perf_sfu.vvp +OP=5 +K=16 +HD=16 +MODE=0
	$(VVP) $(BUILD)/perf_sfu.vvp +OP=6 +K=16 +HD=16 +MODE=0
	$(VVP) $(BUILD)/perf_sfu.vvp +OP=7 +K=16 +HD=16 +MODE=0
	$(VVP) $(BUILD)/perf_sfu.vvp +OP=8 +K=16 +HD=16 +MODE=0
	$(VVP) $(BUILD)/perf_sfu.vvp +OP=9 +K=16 +HD=16 +MODE=2
	$(VVP) $(BUILD)/perf_sfu.vvp +OP=10 +K=16 +HD=16 +MODE=0
	$(VVP) $(BUILD)/perf_sfu.vvp +OP=11 +K=16 +HD=16 +MODE=0
	$(VVP) $(BUILD)/perf_sfu.vvp +OP=12 +K=16 +HD=16 +MODE=0
	$(VVP) $(BUILD)/perf_sfu.vvp +OP=13 +K=16 +HD=16 +MODE=0
	$(VVP) $(BUILD)/perf_sfu.vvp +OP=13 +K=16 +HD=16 +MODE=1
	$(VVP) $(BUILD)/perf_sfu.vvp +OP=14 +K=16 +HD=16 +MODE=0
	$(VVP) $(BUILD)/perf_sfu.vvp +OP=15 +K=16 +HD=16 +MODE=0
	$(VVP) $(BUILD)/perf_sfu.vvp +OP=16 +K=16 +HD=16 +MODE=0
	$(VVP) $(BUILD)/perf_sfu.vvp +OP=17 +K=16 +HD=16 +MODE=0
	$(VVP) $(BUILD)/perf_sfu.vvp +OP=18 +K=16 +HD=16 +MODE=0
	$(VVP) $(BUILD)/perf_sfu.vvp +OP=19 +K=16 +HD=16 +MODE=0
	$(VVP) $(BUILD)/perf_sfu.vvp +OP=20 +K=16 +HD=16 +MODE=0

perf_models:
	$(PY) ../sw/run_perf_models.py --markdown ../docs/perf_cycle_models.md

$(BUILD):
	mkdir -p $(BUILD)

# ---- FP16 multiplier ----
fp16_mul: | $(BUILD)
	$(PY) $(GEN) fp16_mul
	$(IV) $(IVFLAGS) -o $(BUILD)/fp16_mul.vvp $(COMMON)/fp16_mul.v $(TB)/fp16_mul_tb.v
	$(VVP) $(BUILD)/fp16_mul.vvp

fp16_mul_pipe3: | $(BUILD)
	$(PY) $(GEN) fp16_mul
	$(IV) $(IVFLAGS) -o $(BUILD)/fp16_mul_pipe3.vvp $(COMMON)/fp16_mul_pipe3.v $(TB)/fp16_mul_pipe3_tb.v
	$(VVP) $(BUILD)/fp16_mul_pipe3.vvp

# ---- FP16 native add / mul (systolic PE) ----
fp16_add: | $(BUILD)
	$(PY) $(GEN) fp16_add
	$(IV) $(IVFLAGS) -o $(BUILD)/fp16_add.vvp $(COMMON)/fp16_add.v $(TB)/fp16_add_tb.v
	$(VVP) $(BUILD)/fp16_add.vvp

fp16_mul_f16: | $(BUILD)
	$(PY) $(GEN) fp16_mul_f16
	$(IV) $(IVFLAGS) -o $(BUILD)/fp16_mul_f16.vvp $(COMMON)/fp16_mul_f16.v $(TB)/fp16_mul_f16_tb.v
	$(VVP) $(BUILD)/fp16_mul_f16.vvp

# ---- FP32 accumulator ----
fp32_add: | $(BUILD)
	$(PY) $(GEN) fp32_add
	$(IV) $(IVFLAGS) -o $(BUILD)/fp32_add.vvp $(COMMON)/fp32_add.v $(TB)/fp32_add_tb.v
	$(VVP) $(BUILD)/fp32_add.vvp

# ---- FP32 multiplier (epilogue scaling) ----
fp32_mul: | $(BUILD)
	$(PY) $(GEN) fp32_mul
	$(IV) $(IVFLAGS) -o $(BUILD)/fp32_mul.vvp $(COMMON)/fp32_mul.v $(TB)/fp32_mul_tb.v
	$(VVP) $(BUILD)/fp32_mul.vvp

fp32_mul_pipe3: | $(BUILD)
	$(PY) $(GEN) fp32_mul
	$(IV) $(IVFLAGS) -o $(BUILD)/fp32_mul_pipe3.vvp $(COMMON)/fp32_mul_pipe3.v $(TB)/fp32_mul_pipe3_tb.v
	$(VVP) $(BUILD)/fp32_mul_pipe3.vvp

fp32_add_pipe4: | $(BUILD)
	$(PY) $(GEN) fp32_add
	$(IV) $(IVFLAGS) -o $(BUILD)/fp32_add_pipe4.vvp $(COMMON)/fp32_add_pipe4.v $(TB)/fp32_add_pipe4_tb.v
	$(VVP) $(BUILD)/fp32_add_pipe4.vvp

# ---- converters ----
int8_to_fp16: | $(BUILD)
	$(PY) $(GEN) int8_to_fp16
	$(IV) $(IVFLAGS) -o $(BUILD)/int8_to_fp16.vvp $(COMMON)/int8_to_fp16.v $(TB)/int8_to_fp16_tb.v
	$(VVP) $(BUILD)/int8_to_fp16.vvp

fp16_to_fp32: | $(BUILD)
	$(PY) $(GEN) fp16_to_fp32
	$(IV) $(IVFLAGS) -o $(BUILD)/fp16_to_fp32.vvp $(COMMON)/fp16_to_fp32.v $(TB)/fp16_to_fp32_tb.v
	$(VVP) $(BUILD)/fp16_to_fp32.vvp

fp32_to_fp16: | $(BUILD)
	$(PY) $(GEN) fp32_to_fp16
	$(IV) $(IVFLAGS) -o $(BUILD)/fp32_to_fp16.vvp $(COMMON)/fp32_to_fp16.v $(TB)/fp32_to_fp16_tb.v
	$(VVP) $(BUILD)/fp32_to_fp16.vvp

# ---- rsqrt (RMSNorm helper) ----
rsqrt_fp32: | $(BUILD)
	$(PY) $(GEN) rsqrt_fp32
	$(IV) $(IVFLAGS) -o $(BUILD)/rsqrt_fp32.vvp $(COMMON)/fp32_mul.v $(COMMON)/fp32_add.v $(COMMON)/rsqrt_fp32.v $(TB)/rsqrt_fp32_tb.v
	$(VVP) $(BUILD)/rsqrt_fp32.vvp

rsqrt_fp32_pipe: | $(BUILD)
	$(PY) $(GEN) rsqrt_fp32
	$(IV) $(IVFLAGS) -o $(BUILD)/rsqrt_fp32_pipe.vvp \
	    $(COMMON)/fp32_mul_pipe3.v $(COMMON)/fp32_add_pipe4.v $(COMMON)/rsqrt_fp32_pipe.v $(TB)/rsqrt_fp32_pipe_tb.v
	$(VVP) $(BUILD)/rsqrt_fp32_pipe.vvp

fp32_recip_pipe: | $(BUILD)
	$(PY) $(GEN) fp32_recip
	$(IV) $(IVFLAGS) -Wall -o $(BUILD)/fp32_recip_pipe.vvp \
	    $(COMMON)/fp32_mul_pipe3.v $(COMMON)/fp32_add_pipe4.v $(COMMON)/fp32_recip_pipe.v $(TB)/fp32_recip_pipe_tb.v
	$(VVP) $(BUILD)/fp32_recip_pipe.vvp

# ---- command management unit ----
manager: | $(BUILD)
	$(IV) $(IVFLAGS) -I$(COMMON) -o $(BUILD)/llm_core_manager.vvp \
	    $(RTL)/top/llm_core_manager.v $(TB)/llm_core_manager_tb.v
	$(VVP) $(BUILD)/llm_core_manager.vvp

argmax: | $(BUILD)
	$(IV) $(IVFLAGS) -Wall -o $(BUILD)/argmax.vvp $(RTL)/sfu/argmax.v $(TB)/argmax_tb.v
	$(VVP) $(BUILD)/argmax.vvp

embed: | $(BUILD)
	$(IV) $(IVFLAGS) -Wall -o $(BUILD)/embed.vvp $(RTL)/sfu/embed.v $(TB)/embed_tb.v
	$(VVP) $(BUILD)/embed.vvp

RANDOM_TRIALS ?= 2
RANDOM_SEED ?= 20260616
RANDOM_ARGS ?=
random_golden:
	$(PY) ../sw/run_random_golden.py --trials $(RANDOM_TRIALS) --seed $(RANDOM_SEED) $(RANDOM_ARGS)

OASIS_COMMON := $(RTL)/common/oasis
OASIS_COMPUTE := $(RTL)/compute/oasis
OASIS_TOP := $(RTL)/top/oasis
OASIS_RTL := $(OASIS_COMMON)/fp16_adder.v $(OASIS_COMMON)/fp16_minmax_cmp.v \
             $(OASIS_COMMON)/fp16_mul.v $(OASIS_COMMON)/int_to_fp16.v \
             $(OASIS_COMPUTE)/cartesian_product_lut.v $(OASIS_COMPUTE)/clustering_unit.v \
             $(OASIS_COMPUTE)/concat_unit.v $(OASIS_COMPUTE)/dequant_unit.v \
             $(OASIS_COMPUTE)/error_calc_unit.v $(OASIS_COMPUTE)/fp16_error_mac.v \
             $(OASIS_COMPUTE)/fp16_systolic_array.v $(OASIS_COMPUTE)/fp16_ws_pe.v \
             $(OASIS_COMPUTE)/gemm_ctrl.v $(OASIS_COMPUTE)/histogram_accumulator.v \
             $(OASIS_COMPUTE)/index_counter_16.v $(OASIS_COMPUTE)/mac_tree32.v \
             $(OASIS_COMPUTE)/merge_unit.v $(OASIS_COMPUTE)/orizuru16.v \
             $(OASIS_COMPUTE)/orizuru_forest.v $(OASIS_COMPUTE)/pe_line.v \
             $(OASIS_TOP)/oasis_top.v

oasis_strict: | $(BUILD)
	$(IV) -g2005 -Wall -tnull $(OASIS_RTL)

oasis_smoke: oasis_strict | $(BUILD)
	$(IV) $(IVFLAGS) -Wall -o $(BUILD)/tb_pipe_golden_oasis.vvp \
	    $(OASIS_COMMON)/fp16_mul.v $(OASIS_COMMON)/fp16_adder.v $(OASIS_COMMON)/int_to_fp16.v \
	    $(OASIS_COMPUTE)/dequant_unit.v $(TB)/sv/tb_pipe_golden.v
	$(VVP) $(BUILD)/tb_pipe_golden_oasis.vvp
	$(IV) $(IVFLAGS) -Wall -o $(BUILD)/tb_mac_tree32_pipe_oasis.vvp \
	    $(OASIS_COMMON)/fp16_mul.v $(OASIS_COMMON)/fp16_adder.v $(OASIS_COMMON)/int_to_fp16.v \
	    $(OASIS_COMPUTE)/mac_tree32.v $(TB)/sv/tb_mac_tree32_pipe.v
	$(VVP) $(BUILD)/tb_mac_tree32_pipe_oasis.vvp
	$(IV) $(IVFLAGS) -Wall -o $(BUILD)/tb_index_counter_16_oasis.vvp \
	    $(OASIS_COMPUTE)/index_counter_16.v $(TB)/sv/tb_index_counter_16.v
	$(VVP) $(BUILD)/tb_index_counter_16_oasis.vvp
	$(IV) $(IVFLAGS) -Wall -o $(BUILD)/tb_orizuru16_oasis.vvp \
	    $(OASIS_COMMON)/fp16_minmax_cmp.v $(OASIS_COMPUTE)/orizuru16.v $(TB)/sv/tb_orizuru16.v
	$(VVP) $(BUILD)/tb_orizuru16_oasis.vvp
	$(IV) $(IVFLAGS) -Wall -o $(BUILD)/tb_e2e_main_branch_oasis.vvp \
	    $(OASIS_COMMON)/fp16_mul.v $(OASIS_COMMON)/fp16_adder.v $(OASIS_COMMON)/int_to_fp16.v \
	    $(OASIS_COMPUTE)/mac_tree32.v $(TB)/sv/tb_e2e_main_branch.v
	$(VVP) $(BUILD)/tb_e2e_main_branch_oasis.vvp
	$(IV) $(IVFLAGS) -Wall -o $(BUILD)/tb_oasis_top_main_smoke.vvp \
	    $(OASIS_RTL) $(TB)/sv/tb_oasis_top_main_smoke.v
	$(VVP) $(BUILD)/tb_oasis_top_main_smoke.vvp

# ---- W8A16 matmul engine ----
MM_M ?= 4
MM_N ?= 6
MM_K ?= 64
MM_BIAS ?= 1
MM_SEED ?= 0
matmul: | $(BUILD)
	$(PY) ../sw/gen_matmul.py --M $(MM_M) --N $(MM_N) --K $(MM_K) --bias $(MM_BIAS) --seed $(MM_SEED)
	$(IV) $(IVFLAGS) -I../test_vectors -o $(BUILD)/matmul.vvp \
	    $(COMMON_SRC) $(RTL)/compute/matmul_engine.v $(TB)/matmul_engine_tb.v
	$(VVP) $(BUILD)/matmul.vvp

# ---- RMSNorm SFU ----
RMS_K ?= 896
RMS_SEED ?= 0
rmsnorm: | $(BUILD)
	$(PY) ../sw/gen_rmsnorm.py --K $(RMS_K) --seed $(RMS_SEED)
	$(IV) $(IVFLAGS) -I../test_vectors -o $(BUILD)/rmsnorm.vvp \
	    $(COMMON_SRC) $(COMMON)/fp32_add_pipe4.v $(COMMON)/fp32_mul_pipe3.v \
	    $(COMMON)/rsqrt_fp32_pipe.v $(RTL)/sfu/rmsnorm.v $(TB)/rmsnorm_tb.v
	$(VVP) $(BUILD)/rmsnorm.vvp

rmsnorm_stream: | $(BUILD)
	$(PY) ../sw/gen_rmsnorm.py --K $(RMS_K) --seed $(RMS_SEED)
	$(IV) $(IVFLAGS) -I../test_vectors -o $(BUILD)/rmsnorm_stream.vvp \
	    $(COMMON_SRC) $(COMMON)/fp32_add_pipe4.v $(COMMON)/fp32_mul_pipe3.v \
	    $(COMMON)/rsqrt_fp32_pipe.v $(RTL)/sfu/rmsnorm_stream.v $(TB)/rmsnorm_stream_tb.v
	$(VVP) $(BUILD)/rmsnorm_stream.vvp

rmsnorm_reduce8_stream: | $(BUILD)
	$(PY) ../sw/gen_rmsnorm.py --K $(RMS_K) --seed $(RMS_SEED) --lanes 8
	$(IV) $(IVFLAGS) -I../test_vectors -o $(BUILD)/rmsnorm_reduce8_stream.vvp \
	    $(COMMON_SRC) $(COMMON)/fp32_add_pipe4.v $(COMMON)/fp32_mul_pipe3.v \
	    $(COMMON)/rsqrt_fp32_pipe.v $(RTL)/sfu/rmsnorm_reduce8_stream.v $(TB)/rmsnorm_reduce8_stream_tb.v
	$(VVP) $(BUILD)/rmsnorm_reduce8_stream.vvp

# ---- LayerNorm SFU (GPT-2) ----
LN_K ?= 768
LN_SEED ?= 0
layernorm: | $(BUILD)
	$(PY) ../sw/gen_layernorm.py --K $(LN_K) --seed $(LN_SEED)
	$(IV) $(IVFLAGS) -I../test_vectors -o $(BUILD)/layernorm.vvp \
	    $(COMMON_SRC) $(COMMON)/fp16_add.v $(COMMON)/fp32_add_pipe4.v \
	    $(COMMON)/fp32_mul_pipe3.v $(COMMON)/rsqrt_fp32_pipe.v \
	    $(RTL)/sfu/layernorm.v $(TB)/layernorm_tb.v
	$(VVP) $(BUILD)/layernorm.vvp

layernorm_stream: | $(BUILD)
	$(PY) ../sw/gen_layernorm.py --K $(LN_K) --seed $(LN_SEED)
	$(IV) $(IVFLAGS) -I../test_vectors -o $(BUILD)/layernorm_stream.vvp \
	    $(COMMON_SRC) $(COMMON)/fp16_add.v $(COMMON)/fp32_add_pipe4.v \
	    $(COMMON)/fp32_mul_pipe3.v $(COMMON)/rsqrt_fp32_pipe.v \
	    $(RTL)/sfu/layernorm_stream.v $(TB)/layernorm_stream_tb.v
	$(VVP) $(BUILD)/layernorm_stream.vvp

layernorm_reduce8_stream: | $(BUILD)
	$(PY) ../sw/gen_layernorm.py --K $(LN_K) --seed $(LN_SEED) --lanes 8
	$(IV) $(IVFLAGS) -I../test_vectors -o $(BUILD)/layernorm_reduce8_stream.vvp \
	    $(COMMON_SRC) $(COMMON)/fp16_add.v $(COMMON)/fp32_add_pipe4.v \
	    $(COMMON)/fp32_mul_pipe3.v $(COMMON)/rsqrt_fp32_pipe.v \
	    $(RTL)/sfu/layernorm_reduce8_stream.v $(TB)/layernorm_reduce8_stream_tb.v
	$(VVP) $(BUILD)/layernorm_reduce8_stream.vvp

# ---- RoPE SFU ----
ROPE_HD ?= 64
ROPE_POS ?= 100
ROPE_SEED ?= 0
rope: | $(BUILD)
	$(PY) ../sw/gen_rope.py --HD $(ROPE_HD) --pos $(ROPE_POS) --seed $(ROPE_SEED)
	$(IV) $(IVFLAGS) -I../test_vectors -o $(BUILD)/rope.vvp \
	    $(COMMON)/fp16_mul_pipe3.v $(COMMON)/fp32_add_pipe4.v $(COMMON)/fp32_to_fp16.v $(RTL)/sfu/rope.v $(TB)/rope_tb.v
	$(VVP) $(BUILD)/rope.vvp

rope_stream: | $(BUILD)
	$(PY) ../sw/gen_rope.py --HD $(ROPE_HD) --pos $(ROPE_POS) --seed $(ROPE_SEED)
	$(IV) $(IVFLAGS) -I../test_vectors -o $(BUILD)/rope_stream.vvp \
	    $(COMMON)/fp16_mul_pipe3.v $(COMMON)/fp32_add_pipe4.v $(COMMON)/fp32_to_fp16.v $(RTL)/sfu/rope_stream.v $(TB)/rope_stream_tb.v
	$(VVP) $(BUILD)/rope_stream.vvp

# ---- SiLU / GELU SFU (LUT) ----
SILU_K ?= 4864
SILU_ACT ?= silu
SILU_SEED ?= 0
silu: | $(BUILD)
	$(PY) ../sw/gen_silu.py --K $(SILU_K) --act $(SILU_ACT) --seed $(SILU_SEED)
	$(IV) $(IVFLAGS) -I../test_vectors -o $(BUILD)/silu.vvp $(RTL)/sfu/silu.v $(TB)/silu_tb.v
	$(VVP) $(BUILD)/silu.vvp

# ---- standalone stable softmax SFU ----
SOFTMAX_K ?= 128
SOFTMAX_SEED ?= 0
softmax: | $(BUILD)
	$(PY) ../sw/gen_softmax.py --K $(SOFTMAX_K) --seed $(SOFTMAX_SEED)
	$(IV) $(IVFLAGS) -I../test_vectors -o $(BUILD)/softmax.vvp \
	    $(COMMON_SRC) $(COMMON)/fp32_add_pipe4.v $(COMMON)/fp32_mul_pipe3.v \
	    $(COMMON)/rsqrt_fp32_pipe.v $(RTL)/sfu/softmax.v $(TB)/softmax_tb.v
	$(VVP) $(BUILD)/softmax.vvp

softmax_stream: | $(BUILD)
	$(PY) ../sw/gen_softmax.py --K $(SOFTMAX_K) --seed $(SOFTMAX_SEED)
	$(IV) $(IVFLAGS) -I../test_vectors -o $(BUILD)/softmax_stream.vvp \
	    $(COMMON_SRC) $(COMMON)/fp32_add_pipe4.v $(COMMON)/fp32_mul_pipe3.v \
	    $(COMMON)/rsqrt_fp32_pipe.v $(RTL)/sfu/softmax_stream.v $(TB)/softmax_stream_tb.v
	$(VVP) $(BUILD)/softmax_stream.vvp

softmax_reduce8_stream: | $(BUILD)
	$(PY) ../sw/gen_softmax.py --K $(SOFTMAX_K) --seed $(SOFTMAX_SEED) --lanes 8
	$(IV) $(IVFLAGS) -I../test_vectors -o $(BUILD)/softmax_reduce8_stream.vvp \
	    $(COMMON_SRC) $(COMMON)/fp32_add_pipe4.v $(COMMON)/fp32_mul_pipe3.v \
	    $(COMMON)/rsqrt_fp32_pipe.v $(RTL)/sfu/softmax_reduce8_stream.v $(TB)/softmax_reduce8_stream_tb.v
	$(VVP) $(BUILD)/softmax_reduce8_stream.vvp

softmax_pool_reduce8_stream: | $(BUILD)
	$(PY) ../sw/gen_softmax.py --K $(SOFTMAX_K) --seed $(SOFTMAX_SEED) --lanes 8
	$(IV) $(IVFLAGS) -I../test_vectors -o $(BUILD)/softmax_pool_reduce8_stream.vvp \
	    $(COMMON_SRC) $(COMMON)/fp32_add_pipe4.v $(COMMON)/fp32_mul_pipe3.v \
	    $(COMMON)/fp32_recip_pipe.v $(RTL)/sfu/softmax_pool_reduce8_stream.v $(TB)/softmax_pool_reduce8_stream_tb.v
	$(VVP) $(BUILD)/softmax_pool_reduce8_stream.vvp

softmax_pool4_reduce32_stream: | $(BUILD)
	$(PY) ../sw/gen_softmax.py --K $(SOFTMAX_K) --seed $(SOFTMAX_SEED) --lanes 32
	$(IV) $(IVFLAGS) -I../test_vectors -o $(BUILD)/softmax_pool4_reduce32_stream.vvp \
	    $(COMMON_SRC) $(COMMON)/fp32_add_pipe4.v $(COMMON)/fp32_mul_pipe3.v \
	    $(COMMON)/fp32_recip_pipe.v $(RTL)/sfu/softmax_pool4_reduce32_stream.v $(TB)/softmax_pool4_reduce32_stream_tb.v
	$(VVP) $(BUILD)/softmax_pool4_reduce32_stream.vvp

# ---- elementwise add/mul SFU ----
ELT_K ?= 896
ELT_MODE ?= 0
ELT_SEED ?= 0
eltwise: | $(BUILD)
	$(PY) ../sw/gen_eltwise.py --K $(ELT_K) --mode $(ELT_MODE) --seed $(ELT_SEED)
	$(IV) $(IVFLAGS) -I../test_vectors -o $(BUILD)/eltwise.vvp \
	    $(COMMON)/fp16_mul_pipe3.v $(COMMON)/fp16_to_fp32.v $(COMMON)/fp32_add_pipe4.v $(COMMON)/fp32_to_fp16.v \
	    $(RTL)/sfu/eltwise.v $(TB)/eltwise_tb.v
	$(VVP) $(BUILD)/eltwise.vvp

eltwise_stream: | $(BUILD)
	$(PY) ../sw/gen_eltwise.py --K $(ELT_K) --mode $(ELT_MODE) --seed $(ELT_SEED)
	$(IV) $(IVFLAGS) -I../test_vectors -o $(BUILD)/eltwise_stream.vvp \
	    $(COMMON)/fp16_mul_pipe3.v $(COMMON)/fp16_to_fp32.v $(COMMON)/fp32_add_pipe4.v $(COMMON)/fp32_to_fp16.v \
	    $(RTL)/sfu/eltwise_stream.v $(TB)/eltwise_stream_tb.v
	$(VVP) $(BUILD)/eltwise_stream.vvp

# ---- attention (one head) ----
ATTN_HD ?= 64
ATTN_L ?= 8
ATTN_SEED ?= 0
attention: | $(BUILD)
	$(PY) ../sw/gen_attention.py --HD $(ATTN_HD) --L $(ATTN_L) --seed $(ATTN_SEED)
	$(IV) $(IVFLAGS) -I../test_vectors -o $(BUILD)/attention.vvp \
	    $(COMMON)/fp16_mul.v $(COMMON)/fp16_to_fp32.v $(COMMON)/fp32_add.v $(COMMON)/fp32_mul.v \
	    $(COMMON)/fp32_to_fp16.v $(COMMON)/fp32_add_pipe4.v $(COMMON)/fp32_mul_pipe3.v \
	    $(COMMON)/rsqrt_fp32_pipe.v $(RTL)/sfu/attention.v $(TB)/attention_tb.v
	$(VVP) $(BUILD)/attention.vvp

# ---- MLP block integration (real verified RTL blocks composed) ----
MLP_ARGS ?=
mlp: | $(BUILD)
	$(PY) ../sw/gen_mlp.py $(MLP_ARGS)
	$(IV) $(IVFLAGS) -I../test_vectors -o $(BUILD)/mlp.vvp \
	    $(COMMON_SRC) $(COMMON)/fp32_add_pipe4.v $(COMMON)/fp32_mul_pipe3.v \
	    $(COMMON)/rsqrt_fp32_pipe.v $(COMMON)/fp16_mul_pipe3.v $(RTL)/compute/matmul_engine.v \
	    $(RTL)/sfu/rmsnorm.v $(RTL)/sfu/silu.v $(RTL)/sfu/eltwise.v $(TB)/mlp_block_tb.v
	$(VVP) $(BUILD)/mlp.vvp

# ---- FP16 systolic array ----
SYST_R ?= 4
SYST_C ?= 4
SYST_K ?= 64
SYST_SEED ?= 0
systolic_array: | $(BUILD)
	$(PY) ../sw/gen_systolic.py --R $(SYST_R) --C $(SYST_C) --K $(SYST_K) --seed $(SYST_SEED)
	$(IV) $(IVFLAGS) -I../test_vectors -o $(BUILD)/syst.vvp \
	    $(COMMON)/fp16_mul_f16.v $(COMMON)/fp16_add.v \
	    $(RTL)/compute/pe.v $(RTL)/compute/systolic_array.v $(TB)/systolic_array_tb.v
	$(VVP) $(BUILD)/syst.vvp

HILBERT_BITS ?= 10
HILBERT_N ?= 1024
HILBERT_SEED ?= 0
HILBERT_PREFIX ?= 6
hilbert3d_pipe: | $(BUILD)
	$(PY) ../sw/gen_hilbert3d.py --bits $(HILBERT_BITS) --n $(HILBERT_N) --seed $(HILBERT_SEED)
	$(IV) $(IVFLAGS) -Wall -I../test_vectors -o $(BUILD)/hilbert3d_pipe.vvp \
	    $(RTL)/compute/hilbert3d_pipe.v $(TB)/hilbert3d_pipe_tb.v
	$(VVP) $(BUILD)/hilbert3d_pipe.vvp

hilbert3d_prefix_partition: | $(BUILD)
	$(PY) ../sw/gen_hilbert3d_partition.py --bits $(HILBERT_BITS) --prefix $(HILBERT_PREFIX) --n $(HILBERT_N) --seed $(HILBERT_SEED)
	$(IV) $(IVFLAGS) -Wall -I../test_vectors -o $(BUILD)/hilbert3d_prefix_partition.vvp \
	    $(RTL)/compute/hilbert3d_pipe.v $(RTL)/compute/hilbert3d_prefix_partition.v $(TB)/hilbert3d_prefix_partition_tb.v
	$(VVP) $(BUILD)/hilbert3d_prefix_partition.vvp

# ---- FP16 systolic matmul engine (tiling) ----
SMM_M ?= 3
SMM_N ?= 6
SMM_K ?= 10
SMM_BIAS ?= 1
SMM_SEED ?= 0
systolic_matmul: | $(BUILD)
	$(PY) ../sw/gen_systolic_mm.py --M $(SMM_M) --N $(SMM_N) --K $(SMM_K) --bias $(SMM_BIAS) --seed $(SMM_SEED)
	$(IV) $(IVFLAGS) -I../test_vectors -o $(BUILD)/smm.vvp \
	    $(COMMON)/int8_to_fp16.v $(COMMON)/fp16_mul_f16.v $(COMMON)/fp16_add.v \
	    $(RTL)/mem/axi_reader.v $(RTL)/mem/axi_wmem.v \
	    $(RTL)/compute/pe.v $(RTL)/compute/systolic_array.v $(RTL)/compute/systolic_matmul.v \
	    $(TB)/systolic_matmul_tb.v
	$(VVP) $(BUILD)/smm.vvp

# ---- AXI4 DRAM + read-burst master ----
axi_reader: | $(BUILD)
	$(IV) $(IVFLAGS) -o $(BUILD)/axird.vvp \
	    $(RTL)/mem/axi_dram.v $(RTL)/mem/axi_reader.v $(TB)/axi_reader_tb.v
	$(VVP) $(BUILD)/axird.vvp

# ---- AXI4 write-burst master (round-trip via dram + reader) ----
axi_writer: | $(BUILD)
	$(IV) $(IVFLAGS) -o $(BUILD)/axiwr.vvp \
	    $(RTL)/mem/axi_dram.v $(RTL)/mem/axi_reader.v $(RTL)/mem/axi_writer.v $(TB)/axi_writer_tb.v
	$(VVP) $(BUILD)/axiwr.vvp

# ---- weight streamer + DRAM model ----
weight_streamer: | $(BUILD)
	$(IV) $(IVFLAGS) -o $(BUILD)/ws.vvp \
	    $(RTL)/mem/dram_model.v $(RTL)/mem/weight_streamer.v $(TB)/weight_streamer_tb.v
	$(VVP) $(BUILD)/ws.vvp

# ---- full NPU top: end-to-end tiny model ----
NPU_RTL := $(COMMON)/int8_to_fp16.v $(COMMON)/fp16_mul.v $(COMMON)/fp16_mul_f16.v \
           $(COMMON)/fp16_add.v $(COMMON)/fp32_add.v $(COMMON)/fp32_mul.v \
           $(COMMON)/fp16_to_fp32.v $(COMMON)/fp32_to_fp16.v $(COMMON)/rsqrt_fp32.v \
           $(COMMON)/fp32_add_pipe4.v $(COMMON)/fp32_mul_pipe3.v $(COMMON)/rsqrt_fp32_pipe.v \
           $(COMMON)/fp16_mul_pipe3.v \
           $(RTL)/compute/pe.v $(RTL)/compute/systolic_array.v $(RTL)/compute/systolic_matmul.v \
           $(RTL)/sfu/rmsnorm.v $(RTL)/sfu/layernorm.v $(RTL)/sfu/rope.v $(RTL)/sfu/attention.v \
           $(RTL)/sfu/softmax.v $(RTL)/sfu/silu.v $(RTL)/sfu/eltwise.v $(RTL)/sfu/embed.v $(RTL)/sfu/argmax.v \
           $(RTL)/mem/axi_dram.v $(RTL)/mem/axi_reader.v $(RTL)/mem/axi_writer.v \
           $(RTL)/mem/axi_wmem.v $(RTL)/top/npu_top.v
NPU_TID ?= 1
NPU_MODEL ?= tiny
NPU_LAYERS ?= 999
NPU_FULL ?= 1
NPU_UPTO ?=
NPU_PROMPT ?= 0
NPU_GEN ?= 0
NPU_CARGS := --model $(NPU_MODEL) --layers $(NPU_LAYERS) --tid $(NPU_TID) --upto "$(NPU_UPTO)" \
             $(if $(filter 1,$(NPU_FULL)),--full,) $(if $(filter 1,$(NPU_PROMPT)),--prompt,) \
             $(if $(filter-out 0,$(NPU_GEN)),--gen $(NPU_GEN),)
npu_top: | $(BUILD)
	@if [ "$(NPU_MODEL)" = "tiny" ]; then $(PY) ../sw/tiny_model.py; elif [ "$(NPU_MODEL)" = "gpt2tiny" ]; then $(PY) ../sw/tiny_gpt2.py; fi
	$(PY) ../sw/compile.py $(NPU_CARGS)
	$(IV) $(IVFLAGS) -I../test_vectors -I$(COMMON) -o $(BUILD)/npu_top.vvp \
	    $(NPU_RTL) $(TB)/npu_top_tb.v
	$(VVP) $(BUILD)/npu_top.vvp

# compile only (generate images) without running the long sim
npu_compile:
	@if [ "$(NPU_MODEL)" = "tiny" ]; then $(PY) ../sw/tiny_model.py; elif [ "$(NPU_MODEL)" = "gpt2tiny" ]; then $(PY) ../sw/tiny_gpt2.py; fi
	$(PY) ../sw/compile.py $(NPU_CARGS)
npu_build: | $(BUILD)
	$(IV) $(IVFLAGS) -I../test_vectors -I$(COMMON) -o $(BUILD)/npu_top.vvp $(NPU_RTL) $(TB)/npu_top_tb.v
npu_run:
	$(VVP) $(BUILD)/npu_top.vvp

# ---- Verilator: fast whole-network RTL simulation ----
VL := verilator
VLFLAGS := --binary --timing -j 0 -Wno-fatal -Wno-lint -Wno-UNOPTFLAT -Wno-BLKANDNBLK
vnpu_compile:
	@if [ "$(NPU_MODEL)" = "tiny" ]; then $(PY) ../sw/tiny_model.py; elif [ "$(NPU_MODEL)" = "gpt2tiny" ]; then $(PY) ../sw/tiny_gpt2.py; fi
	$(PY) ../sw/compile.py $(NPU_CARGS)
vnpu_build:
	$(VL) $(VLFLAGS) -I../test_vectors -I$(COMMON) --top-module npu_top_tb -o vnpu_sim \
	    $(NPU_RTL) $(TB)/npu_top_tb.v dpi_wmem.cpp
vnpu_run:
	obj_dir/vnpu_sim
vnpu: vnpu_compile vnpu_build vnpu_run

clean:
	rm -rf $(BUILD)
