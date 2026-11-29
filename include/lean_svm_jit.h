/*
 * lean_svm_jit.h
 * Zero-dependency C ABI for the Lean-4-self-compiled `-fPIC` x86-64 shared library
 * `build/libleansvm_jit.so` (`ET_DYN`, `EM_X86_64`, `0` DT_NEEDED, strict W^X).
 *
 * Usage:
 *   gcc app.c -Iinclude -Lbuild -lleansvm_jit -Wl,-rpath,build -o app
 * or via `dlopen("build/libleansvm_jit.so", RTLD_NOW)`.
 */
#ifndef LEAN_SVM_JIT_H
#define LEAN_SVM_JIT_H

#include <stdint.h>
#include <stddef.h>

#ifdef __cplusplus
extern "C" {
#endif

/* Exit codes returned in `LeanSvmJitContext.exit_code` and by `lean_svm_jit_exec_native` */
#define LEAN_SVM_EXIT_OK            0
#define LEAN_SVM_EXIT_OOC           1
#define LEAN_SVM_EXIT_DIV_ZERO      2
#define LEAN_SVM_EXIT_MEM_VIOLATION 3
#define LEAN_SVM_EXIT_CALL_DEPTH    4
#define LEAN_SVM_EXIT_SYSCALL       5
#define LEAN_SVM_EXIT_INVALID_OP    6
#define LEAN_SVM_EXIT_BLOCK_CONT    7

/* Execution modes */
#define LEAN_SVM_MODE_EAGER      0
#define LEAN_SVM_MODE_ON_THE_FLY 1

/* Guest virtual address base constants */
#define LEAN_SVM_MM_RODATA_START 0x100000000ULL
#define LEAN_SVM_MM_STACK_START  0x200000000ULL
#define LEAN_SVM_MM_HEAP_START   0x300000000ULL
#define LEAN_SVM_MM_INPUT_START  0x400000000ULL

/* Exact ABI-locked JIT context (`0xCC0` = 3264 bytes, matches `LeanSvmJit.Jit.CtxOff`) */
typedef struct LeanSvmJitContext {
    uint64_t regs[11];            /* 0x00: sBPF r0..r10 */
    uint64_t cu_remaining;        /* 0x58: compute units remaining */
    uint32_t exit_code;           /* 0x60: LEAN_SVM_EXIT_* */
    uint32_t syscall_id;          /* 0x64: Murmur3-32 static syscall hash */
    uint64_t next_pc;             /* 0x68: next sBPF PC (slot index) */
    uint64_t call_depth;          /* 0x70: active call frames (0..64) */
    uint64_t rodata_ptr;          /* 0x78: host pointer to guest .rodata (read-only) */
    uint64_t rodata_len;          /* 0x80: length of guest .rodata */
    uint64_t stack_ptr;           /* 0x88: host pointer to guest stack (RW) */
    uint64_t stack_len;           /* 0x90: length of guest stack */
    uint64_t heap_ptr;            /* 0x98: host pointer to guest heap (RW) */
    uint64_t heap_len;            /* 0xA0: length of guest heap */
    uint64_t input_ptr;           /* 0xA8: host pointer to guest input (RW) */
    uint64_t input_len;           /* 0xB0: length of guest input */
    uint64_t syscall_trampoline;  /* 0xB8: optional `int64_t (*cb)(LeanSvmJitContext*)` */
    uint64_t call_frames[64][6];  /* 0xC0: shadow stack (r6..r10, return_pc) */
} LeanSvmJitContext;

/* Parsed sBPF ELF64 `.so` metadata (`0x40` = 64 bytes) */
typedef struct LeanSvmElfInfo {
    uint64_t sbpf_version;        /* 0x00: 0..3 */
    uint64_t text_off;            /* 0x08 */
    uint64_t text_len;            /* 0x10 */
    uint64_t rodata_off;          /* 0x18 */
    uint64_t rodata_len;          /* 0x20 */
    uint64_t entry_pc;            /* 0x28 */
    uint64_t text_vaddr;          /* 0x30 */
    uint64_t rodata_vaddr;        /* 0x38 */
} LeanSvmElfInfo;

/* Opaque zero-dependency `mmap`-backed LiteSVM runtime handle */
typedef struct LiteSvmInstance LiteSvmInstance;

/* Core JIT & Verifier C ABI (exported from `libleansvm_jit.so`, 0 DT_NEEDED) */
uint64_t lean_svm_jit_abi_version(void);
int64_t  lean_svm_jit_parse_elf(const uint8_t *elf, uint64_t elf_len, LeanSvmElfInfo *out_info);
int64_t  lean_svm_jit_verify_sbpf(const uint8_t *code, uint64_t code_len, uint32_t sbpf_ver);
int64_t  lean_svm_jit_compile_block(const uint8_t *code, uint64_t code_len,
                                    uint64_t start_pc, uint32_t sbpf_ver,
                                    uint8_t *out_buf, uint64_t out_cap);
int64_t  lean_svm_jit_exec_native(const uint8_t *code, uint64_t code_len,
                                  uint32_t sbpf_ver, uint32_t mode,
                                  LeanSvmJitContext *ctx);
int64_t  lean_svm_jit_run_elf(const uint8_t *elf, uint64_t elf_len,
                              uint32_t mode, LeanSvmJitContext *ctx);

/* Drop-in zero-dep LiteSVM C ABI */
LiteSvmInstance   *litesvm_new(void);
int64_t            litesvm_free(LiteSvmInstance *vm);
LeanSvmJitContext *litesvm_context(LiteSvmInstance *vm);
int64_t            litesvm_execute_elf(LiteSvmInstance *vm,
                                       const uint8_t *elf, uint64_t elf_len,
                                       uint64_t cu_limit, uint64_t *out_r0);

#ifdef __cplusplus
}
#endif

#endif /* LEAN_SVM_JIT_H */
