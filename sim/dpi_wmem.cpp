// DPI external weight memory for Verilator: models the NPU's INT8 weight DRAM.
// load_wmem() reads the binary weight image once; get_wmem(addr) returns a byte.
// Used because the full model's 488 MB exceeds a single Verilog array's bit limit.
#include <cstdio>
#include <cstdint>
#include <cstdlib>

static uint8_t *WMEM = nullptr;
static long WLEN = 0;

extern "C" void load_wmem(const char *path) {
    FILE *f = fopen(path, "rb");
    if (!f) { fprintf(stderr, "dpi_wmem: cannot open %s\n", path); return; }
    fseek(f, 0, SEEK_END); WLEN = ftell(f); fseek(f, 0, SEEK_SET);
    WMEM = (uint8_t *)malloc(WLEN);
    long got = (long)fread(WMEM, 1, WLEN, f);
    fclose(f);
    fprintf(stderr, "dpi_wmem: loaded %ld / %ld bytes from %s\n", got, WLEN, path);
}

extern "C" unsigned char get_wmem(unsigned int addr) {
    return (WMEM && (long)addr < WLEN) ? WMEM[addr] : 0;
}

// ---- instruction (ucode) memory in DRAM ----
static uint32_t *IMEM = nullptr;
static long ILEN = 0;

extern "C" void load_imem(const char *path) {
    FILE *f = fopen(path, "rb");
    if (!f) { fprintf(stderr, "dpi_imem: cannot open %s\n", path); return; }
    fseek(f, 0, SEEK_END); long bytes = ftell(f); fseek(f, 0, SEEK_SET);
    ILEN = bytes / 4;
    IMEM = (uint32_t *)malloc(bytes);
    if (fread(IMEM, 1, bytes, f) != (size_t)bytes) fprintf(stderr, "dpi_imem: short read\n");
    fclose(f);
    fprintf(stderr, "dpi_imem: loaded %ld instruction words from %s\n", ILEN, path);
}

// instruction pc, 32-bit word w (0=LSW .. 7=MSW); a 256-bit instr = 8 words
extern "C" unsigned int get_imem_word(int pc, int w) {
    long idx = (long)pc * 8 + w;
    return (IMEM && idx < ILEN) ? IMEM[idx] : 0;
}
