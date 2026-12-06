//! Zero-dependency loader, structural verifier, and cross-arch/native runner for the
//! Lean-4-self-compiled `-fPIC` x86-64 ELF64 shared library (`build/libleansvm_jit.so`).
//!
//! - On `x86_64-unknown-linux-gnu`: supports direct native `dlopen`/`dlsym` FFI calls
//!   into `build/libleansvm_jit.so` (zero external Cargo crates!).
//! - On any host architecture (including `aarch64`): loads the actual `PT_LOAD` segments of
//!   `build/libleansvm_jit.so` into a verified x86-64 address space enforcing strict `W^X`
//!   (`SYS_mmap`/`SYS_mprotect`/`SYS_munmap`/`SYS_write`/`SYS_exit_group`) and executes
//!   both the library's own `-fPIC` `.text` AND the x86-64 machine code it JIT-compiles
//!   at runtime!

use std::collections::BTreeMap;

use crate::x64::{self, Flags, HardwareTrap, Insn, Reg};

/// Structural inspection summary of a self-compiled `-fPIC` x86-64 ELF64 `.so`.
#[derive(Debug, Clone)]
pub struct ParsedSharedLib {
    pub entry_vaddr: u64,
    pub text_vaddr: u64,
    pub text_bytes: Vec<u8>,
    pub rodata_vaddr: u64,
    pub rodata_bytes: Vec<u8>,
    pub seg0_bytes: Vec<u8>,
    pub dyn_vaddr: u64,
    pub dyn_bytes: Vec<u8>,
    pub dt_needed_count: usize,
    pub wx_strict: bool,
    pub gnu_stack_nx: bool,
    pub exports: BTreeMap<String, u64>,
}

fn rd_u16(b: &[u8], off: usize) -> Result<u16, String> {
    let s = b.get(off..off + 2).ok_or_else(|| format!("EOF u16 at {off:#x}"))?;
    Ok(u16::from_le_bytes([s[0], s[1]]))
}

fn rd_u32(b: &[u8], off: usize) -> Result<u32, String> {
    let s = b.get(off..off + 4).ok_or_else(|| format!("EOF u32 at {off:#x}"))?;
    Ok(u32::from_le_bytes([s[0], s[1], s[2], s[3]]))
}

fn rd_u64(b: &[u8], off: usize) -> Result<u64, String> {
    let s = b.get(off..off + 8).ok_or_else(|| format!("EOF u64 at {off:#x}"))?;
    Ok(u64::from_le_bytes([s[0], s[1], s[2], s[3], s[4], s[5], s[6], s[7]]))
}

/// Parse & strictly audit a self-compiled `-fPIC` x86-64 ELF64 `.so` (`build/libleansvm_jit.so`).
pub fn parse_and_audit_shared_lib(elf: &[u8]) -> Result<ParsedSharedLib, String> {
    if elf.len() < 64 || &elf[0..4] != b"\x7fELF" {
        return Err("invalid ELF magic".into());
    }
    if elf[4] != 2 || elf[5] != 1 {
        return Err("not ELF64 little-endian".into());
    }
    if rd_u16(elf, 16)? != 3 {
        return Err("not ET_DYN (-fPIC shared library)".into());
    }
    if rd_u16(elf, 18)? != 62 {
        return Err("not EM_X86_64".into());
    }
    let entry_vaddr = rd_u64(elf, 24)?;
    let phoff = rd_u64(elf, 32)? as usize;
    let phentsize = rd_u16(elf, 54)? as usize;
    let phnum = rd_u16(elf, 56)? as usize;
    if phentsize != 56 {
        return Err(format!("unexpected phentsize {phentsize}"));
    }

    let mut wx_strict = true;
    let mut gnu_stack_nx = false;
    let mut seg0_bytes = Vec::new();
    let mut text_vaddr = 0u64;
    let mut text_bytes = Vec::new();
    let mut dyn_vaddr = 0u64;
    let mut dyn_bytes = Vec::new();

    for i in 0..phnum {
        let off = i
            .checked_mul(phentsize)
            .and_then(|d| phoff.checked_add(d))
            .ok_or("program header offset overflow")?;
        let p_type = rd_u32(elf, off)?;
        let p_flags = rd_u32(elf, off + 4)?;
        let p_offset = usize::try_from(rd_u64(elf, off + 8)?).map_err(|_| "p_offset overflow")?;
        let p_vaddr = rd_u64(elf, off + 16)?;
        let p_filesz = usize::try_from(rd_u64(elf, off + 32)?).map_err(|_| "p_filesz overflow")?;

        if p_type == 1 {
            // PT_LOAD
            if (p_flags & 3) == 3 {
                wx_strict = false;
            }
            let p_end = p_offset
                .checked_add(p_filesz)
                .ok_or("PT_LOAD offset+size overflow")?;
            let slice = elf.get(p_offset..p_end).ok_or("PT_LOAD out of bounds")?;
            if (p_flags & 1) != 0 {
                text_vaddr = p_vaddr;
                text_bytes = slice.to_vec();
            } else if p_vaddr == 0 {
                seg0_bytes = slice.to_vec();
            } else if (p_flags & 2) != 0 {
                dyn_vaddr = p_vaddr;
                dyn_bytes = slice.to_vec();
            }
        } else if p_type == 0x6474e551 {
            // PT_GNU_STACK
            gnu_stack_nx = (p_flags & 1) == 0;
        }
    }

    // Parse `.dynamic` to verify DT_NEEDED == 0 and locate DT_SYMTAB / DT_STRTAB
    let mut dt_needed_count = 0usize;
    let mut symtab_va = 0usize;
    let mut strtab_va = 0usize;
    let mut strsz = 0usize;
    let mut hash_va = 0usize;
    let mut pos = 0usize;
    while pos + 16 <= dyn_bytes.len() {
        let tag = rd_u64(&dyn_bytes, pos)?;
        let val = rd_u64(&dyn_bytes, pos + 8)?;
        pos += 16;
        match tag {
            0 => break,
            1 => dt_needed_count += 1,
            4 => hash_va = usize::try_from(val).map_err(|_| "DT_HASH overflow")?,
            5 => strtab_va = usize::try_from(val).map_err(|_| "DT_STRTAB overflow")?,
            6 => symtab_va = usize::try_from(val).map_err(|_| "DT_SYMTAB overflow")?,
            10 => strsz = usize::try_from(val).map_err(|_| "DT_STRSZ overflow")?,
            _ => {}
        }
    }

    // Resolve `.dynsym` using nchain from SysV DT_HASH (strictly bounds-checked & capped)
    const MAX_DYNSYM_CHAINS: usize = 65_536;
    let mut exports = BTreeMap::new();
    if hash_va > 0 && symtab_va > 0 && strtab_va > 0 {
        let strtab_end = strtab_va
            .checked_add(strsz)
            .ok_or("DT_STRTAB + DT_STRSZ overflow")?;
        if strtab_end > elf.len() {
            return Err("DT_STRTAB out of bounds".into());
        }
        let nchain_off = hash_va.checked_add(4).ok_or("DT_HASH offset overflow")?;
        let nchain = rd_u32(elf, nchain_off)? as usize;
        if nchain > MAX_DYNSYM_CHAINS {
            return Err(format!("DT_HASH nchain {nchain} exceeds cap {MAX_DYNSYM_CHAINS}"));
        }
        let symtab_end = nchain
            .checked_mul(24)
            .and_then(|sz| symtab_va.checked_add(sz))
            .ok_or("DT_SYMTAB size overflow")?;
        if symtab_end > elf.len() {
            return Err("DT_SYMTAB out of bounds".into());
        }
        for idx in 1..nchain {
            let soff = symtab_va + idx * 24;
            let st_name = rd_u32(elf, soff)? as usize;
            let st_value = rd_u64(elf, soff + 8)?;
            if st_name < strsz {
                let start = strtab_va
                    .checked_add(st_name)
                    .ok_or("symbol name offset overflow")?;
                let slice = elf
                    .get(start..strtab_end)
                    .ok_or("symbol name out of bounds")?;
                let rel_end = slice.iter().position(|&c| c == 0).unwrap_or(slice.len());
                if let Ok(name) = std::str::from_utf8(&slice[..rel_end]) {
                    exports.insert(name.to_string(), st_value);
                }
            }
        }
    }

    // Also locate `.rodata` from section headers (informational, checked arithmetic)
    let shoff = usize::try_from(rd_u64(elf, 40)?).map_err(|_| "shoff overflow")?;
    let shnum = rd_u16(elf, 60)? as usize;
    let mut rodata_vaddr = 0u64;
    let mut rodata_bytes = Vec::new();
    if shnum > 4 {
        if let Some(s4_end) = shoff.checked_add(5 * 64) {
            if s4_end <= elf.len() {
                let s4 = shoff + 4 * 64;
                rodata_vaddr = rd_u64(elf, s4 + 16)?;
                let ro_off = usize::try_from(rd_u64(elf, s4 + 24)?).unwrap_or(usize::MAX);
                let ro_sz = usize::try_from(rd_u64(elf, s4 + 32)?).unwrap_or(usize::MAX);
                if let Some(ro_end) = ro_off.checked_add(ro_sz) {
                    if let Some(sl) = elf.get(ro_off..ro_end) {
                        rodata_bytes = sl.to_vec();
                    }
                }
            }
        }
    }

    Ok(ParsedSharedLib {
        entry_vaddr,
        text_vaddr,
        text_bytes,
        rodata_vaddr,
        rodata_bytes,
        seg0_bytes,
        dyn_vaddr,
        dyn_bytes,
        dt_needed_count,
        wx_strict,
        gnu_stack_nx,
        exports,
    })
}

/// A simulated Linux x86-64 virtual memory region enforcing strict `R`/`W`/`X` permissions.
#[derive(Debug, Clone)]
struct SimRegion {
    base: u64,
    data: Vec<u8>,
    prot: u32, // 1=R, 2=W, 4=X
}

/// Verified cross-architecture x86-64 ELF64 `.so` process simulator.
/// Maps `libleansvm_jit.so` at a non-zero PIC ASLR load bias (proving true `-fPIC`!),
/// enforces strict W^X on every `SYS_mmap`/`SYS_mprotect` syscall, and executes both
/// `.text` of `libleansvm_jit.so` AND dynamically JIT-compiled x86-64 pages!
pub struct SharedLibVm {
    load_bias: u64,
    regions: Vec<SimRegion>,
    next_mmap_addr: u64,
    pub stdout: Vec<u8>,
    pub stderr: Vec<u8>,
    pub exit_status: Option<i32>,
    pub wx_violations: usize,
    pub mmap_count: usize,
    pub mprotect_rx_count: usize,
    pub munmap_count: usize,
}

impl SharedLibVm {
    /// Load a parsed `-fPIC` shared library at a non-zero ASLR base (`0x7f00_0000_0000`)!
    pub fn load(lib: &ParsedSharedLib) -> Self {
        let load_bias = 0x0000_7f00_1234_0000u64;
        let mut regions = Vec::new();
        regions.push(SimRegion {
            base: load_bias,
            data: lib.seg0_bytes.clone(),
            prot: 1, // PROT_READ
        });
        regions.push(SimRegion {
            base: load_bias + lib.text_vaddr,
            data: lib.text_bytes.clone(),
            prot: 5, // PROT_READ | PROT_EXEC
        });
        regions.push(SimRegion {
            base: load_bias + lib.dyn_vaddr,
            data: lib.dyn_bytes.clone(),
            prot: 3, // PROT_READ | PROT_WRITE
        });
        // Host stack (256 KiB, RW only — non-executable!)
        let stack_base = 0x0000_7fff_f000_0000u64;
        regions.push(SimRegion {
            base: stack_base,
            data: vec![0u8; 256 * 1024],
            prot: 3,
        });
        Self {
            load_bias,
            regions,
            next_mmap_addr: 0x0000_7f10_0000_0000u64,
            stdout: Vec::new(),
            stderr: Vec::new(),
            exit_status: None,
            wx_violations: 0,
            mmap_count: 0,
            mprotect_rx_count: 0,
            munmap_count: 0,
        }
    }

    pub fn alloc_data(&mut self, bytes: &[u8]) -> u64 {
        let len = ((bytes.len().max(1) + 4095) / 4096) * 4096;
        let base = self.next_mmap_addr;
        self.next_mmap_addr += (len as u64) + 0x10000;
        let mut data = vec![0u8; len];
        data[..bytes.len()].copy_from_slice(bytes);
        self.regions.push(SimRegion { base, data, prot: 3 });
        base
    }

    pub fn read_mem(&self, addr: u64, len: usize) -> Option<Vec<u8>> {
        for r in &self.regions {
            if addr >= r.base {
                let off = (addr - r.base) as usize;
                if off.checked_add(len).map(|e| e <= r.data.len()).unwrap_or(false) {
                    if (r.prot & 1) == 0 {
                        return None;
                    }
                    return Some(r.data[off..off + len].to_vec());
                }
            }
        }
        None
    }

    pub fn read_u64(&self, addr: u64) -> Option<u64> {
        let bs = self.read_mem(addr, 8)?;
        Some(u64::from_le_bytes(bs.try_into().ok()?))
    }

    pub fn write_mem(&mut self, addr: u64, bytes: &[u8]) -> bool {
        for r in &mut self.regions {
            if addr >= r.base {
                let off = (addr - r.base) as usize;
                if off.checked_add(bytes.len()).map(|e| e <= r.data.len()).unwrap_or(false) {
                    if (r.prot & 2) == 0 {
                        return false;
                    }
                    r.data[off..off + bytes.len()].copy_from_slice(bytes);
                    return true;
                }
            }
        }
        false
    }

    fn fetch_insn(&self, rip: u64) -> Result<(Insn, usize), HardwareTrap> {
        for r in &self.regions {
            if rip >= r.base {
                let off = (rip - r.base) as usize;
                if off < r.data.len() {
                    if (r.prot & 4) == 0 {
                        return Err(HardwareTrap::GeneralProtection(rip as usize, rip));
                    }
                    return x64::decode_insn(&r.data[off..])
                        .ok_or(HardwareTrap::UndefinedOpcode(rip as usize));
                }
            }
        }
        Err(HardwareTrap::GeneralProtection(rip as usize, rip))
    }

    fn read_n(&self, addr: u64, n: usize, rip: u64) -> Result<u64, HardwareTrap> {
        let bs = self
            .read_mem(addr, n)
            .ok_or(HardwareTrap::GeneralProtection(rip as usize, addr))?;
        let mut v = 0u64;
        for (i, &b) in bs.iter().enumerate() {
            v |= (b as u64) << (i * 8);
        }
        Ok(v)
    }

    fn write_n(&mut self, addr: u64, val: u64, n: usize, rip: u64) -> Result<(), HardwareTrap> {
        let bytes = &val.to_le_bytes()[..n];
        if !self.write_mem(addr, bytes) {
            return Err(HardwareTrap::GeneralProtection(rip as usize, addr));
        }
        Ok(())
    }

    /// Call an exported symbol inside the loaded `-fPIC` shared library using System V AMD64 ABI.
    pub fn call_symbol(&mut self, vaddr: u64, args: &[u64]) -> Result<u64, HardwareTrap> {
        const SENTINEL: u64 = 0xDEAD_BEEF_CAFE_0000;
        let stack_top = 0x0000_7fff_f000_0000u64 + 256 * 1024 - 16;
        // Push sentinel return address (so rsp % 16 == 8 on function entry, exact SysV ABI!)
        let init_rsp = stack_top - 8;
        self.write_n(init_rsp, SENTINEL, 8, 0)?;

        let mut regs = [0u64; 16];
        regs[Reg::Rsp as usize] = init_rsp;
        let arg_regs = [Reg::Rdi, Reg::Rsi, Reg::Rdx, Reg::Rcx, Reg::R8, Reg::R9];
        for (idx, &a) in args.iter().take(6).enumerate() {
            regs[arg_regs[idx] as usize] = a;
        }
        self.run_from(self.load_bias + vaddr, regs, SENTINEL)
    }

    /// Execute `_start` directly as a static-PIE binary (`./build/libleansvm_jit.so`).
    pub fn run_pie_entry(&mut self, entry_vaddr: u64) -> Result<i32, HardwareTrap> {
        let stack_top = 0x0000_7fff_f000_0000u64 + 256 * 1024 - 16;
        let mut regs = [0u64; 16];
        regs[Reg::Rsp as usize] = stack_top; // 16-byte aligned at `_start`
        self.exit_status = None;
        let _ = self.run_from(self.load_bias + entry_vaddr, regs, 0xDEAD_BEEF_CAFE_0000)?;
        Ok(self.exit_status.unwrap_or(-1))
    }

    fn run_from(
        &mut self,
        start_rip: u64,
        mut regs: [u64; 16],
        sentinel: u64,
    ) -> Result<u64, HardwareTrap> {
        let mut rip = start_rip;
        let mut flags = Flags::default();
        let mut steps = 0usize;
        const MAX_STEPS: usize = 50_000_000;

        loop {
            steps += 1;
            if steps > MAX_STEPS {
                return Err(HardwareTrap::StepLimitExceeded);
            }
            let pc = rip;
            let (insn, ilen) = self.fetch_insn(pc)?;
            let next_rip = pc.wrapping_add(ilen as u64);
            rip = next_rip;

            match insn {
                Insn::MovRR64(d, s) => regs[d as usize] = regs[s as usize],
                Insn::MovRR32(d, s) => regs[d as usize] = (regs[s as usize] as u32) as u64,
                Insn::MovImm64(d, imm) => regs[d as usize] = imm,
                Insn::MovImm32(d, imm) => regs[d as usize] = imm as u64,
                Insn::Movsx64_32(d, s) => regs[d as usize] = (regs[s as usize] as u32 as i32) as i64 as u64,
                Insn::AddRR64(d, s) => {
                    let (a, b) = (regs[d as usize], regs[s as usize]);
                    let r = a.wrapping_add(b);
                    regs[d as usize] = r;
                    flags = Flags::add64(a, b);
                }
                Insn::AddRR32(d, s) => {
                    let (a, b) = (regs[d as usize] as u32, regs[s as usize] as u32);
                    let r = a.wrapping_add(b);
                    regs[d as usize] = r as u64;
                    flags = Flags::add32(a, b);
                }
                Insn::AddImm64(d, imm) => {
                    let (a, b) = (regs[d as usize], imm as i64 as u64);
                    regs[d as usize] = a.wrapping_add(b);
                    flags = Flags::add64(a, b);
                }
                Insn::AddImm32(d, imm) => {
                    let (a, b) = (regs[d as usize] as u32, imm as u32);
                    regs[d as usize] = a.wrapping_add(b) as u64;
                    flags = Flags::add32(a, b);
                }
                Insn::SubRR64(d, s) => {
                    let (a, b) = (regs[d as usize], regs[s as usize]);
                    regs[d as usize] = a.wrapping_sub(b);
                    flags = Flags::sub64(a, b);
                }
                Insn::SubRR32(d, s) => {
                    let (a, b) = (regs[d as usize] as u32, regs[s as usize] as u32);
                    regs[d as usize] = a.wrapping_sub(b) as u64;
                    flags = Flags::sub32(a, b);
                }
                Insn::SubImm64(d, imm) => {
                    let (a, b) = (regs[d as usize], imm as i64 as u64);
                    regs[d as usize] = a.wrapping_sub(b);
                    flags = Flags::sub64(a, b);
                }
                Insn::SubImm32(d, imm) => {
                    let (a, b) = (regs[d as usize] as u32, imm as u32);
                    regs[d as usize] = a.wrapping_sub(b) as u64;
                    flags = Flags::sub32(a, b);
                }
                Insn::AndRR64(d, s) => {
                    let r = regs[d as usize] & regs[s as usize];
                    regs[d as usize] = r;
                    flags = Flags::logic64(r);
                }
                Insn::AndRR32(d, s) => {
                    let r = (regs[d as usize] as u32) & (regs[s as usize] as u32);
                    regs[d as usize] = r as u64;
                    flags = Flags::logic32(r);
                }
                Insn::AndImm64(d, imm) => {
                    let r = regs[d as usize] & (imm as i64 as u64);
                    regs[d as usize] = r;
                    flags = Flags::logic64(r);
                }
                Insn::AndImm32(d, imm) => {
                    let r = (regs[d as usize] as u32) & (imm as u32);
                    regs[d as usize] = r as u64;
                    flags = Flags::logic32(r);
                }
                Insn::OrRR64(d, s) => {
                    let r = regs[d as usize] | regs[s as usize];
                    regs[d as usize] = r;
                    flags = Flags::logic64(r);
                }
                Insn::OrRR32(d, s) => {
                    let r = (regs[d as usize] as u32) | (regs[s as usize] as u32);
                    regs[d as usize] = r as u64;
                    flags = Flags::logic32(r);
                }
                Insn::OrImm64(d, imm) => {
                    let r = regs[d as usize] | (imm as i64 as u64);
                    regs[d as usize] = r;
                    flags = Flags::logic64(r);
                }
                Insn::OrImm32(d, imm) => {
                    let r = (regs[d as usize] as u32) | (imm as u32);
                    regs[d as usize] = r as u64;
                    flags = Flags::logic32(r);
                }
                Insn::XorRR64(d, s) => {
                    let r = regs[d as usize] ^ regs[s as usize];
                    regs[d as usize] = r;
                    flags = Flags::logic64(r);
                }
                Insn::XorRR32(d, s) => {
                    let r = (regs[d as usize] as u32) ^ (regs[s as usize] as u32);
                    regs[d as usize] = r as u64;
                    flags = Flags::logic32(r);
                }
                Insn::XorImm64(d, imm) => {
                    let r = regs[d as usize] ^ (imm as i64 as u64);
                    regs[d as usize] = r;
                    flags = Flags::logic64(r);
                }
                Insn::XorImm32(d, imm) => {
                    let r = (regs[d as usize] as u32) ^ (imm as u32);
                    regs[d as usize] = r as u64;
                    flags = Flags::logic32(r);
                }
                Insn::Neg64(d) => {
                    let a = regs[d as usize];
                    regs[d as usize] = 0u64.wrapping_sub(a);
                    flags = Flags::sub64(0, a);
                }
                Insn::Neg32(d) => {
                    let a = regs[d as usize] as u32;
                    regs[d as usize] = 0u32.wrapping_sub(a) as u64;
                    flags = Flags::sub32(0, a);
                }
                Insn::ImulRR64(d, s) => {
                    regs[d as usize] = regs[d as usize].wrapping_mul(regs[s as usize]);
                }
                Insn::ImulRR32(d, s) => {
                    regs[d as usize] =
                        ((regs[d as usize] as u32).wrapping_mul(regs[s as usize] as u32)) as u64;
                }
                Insn::Bsr64(d, s) => {
                    let v = regs[s as usize];
                    if v == 0 {
                        flags = Flags::logic64(0);
                    } else {
                        flags = Flags::logic64(1);
                        regs[d as usize] = (63 - v.leading_zeros()) as u64;
                    }
                }
                Insn::Cmove64(d, s) => {
                    if flags.eval(crate::x64::Cond::E) {
                        regs[d as usize] = regs[s as usize];
                    }
                }
                Insn::ImulImm64(d, s, imm) => {
                    regs[d as usize] = regs[s as usize].wrapping_mul(imm as i64 as u64);
                }
                Insn::ImulImm32(d, s, imm) => {
                    regs[d as usize] =
                        ((regs[s as usize] as u32).wrapping_mul(imm as u32)) as u64;
                }
                Insn::Mul64(s) => {
                    let p = (regs[Reg::Rax as usize] as u128) * (regs[s as usize] as u128);
                    regs[Reg::Rax as usize] = p as u64;
                    regs[Reg::Rdx as usize] = (p >> 64) as u64;
                }
                Insn::Imul64(s) => {
                    let p = (regs[Reg::Rax as usize] as i64 as i128) * (regs[s as usize] as i64 as i128);
                    regs[Reg::Rax as usize] = p as u64;
                    regs[Reg::Rdx as usize] = ((p as u128) >> 64) as u64;
                }
                Insn::Div64(s) => {
                    let d = regs[s as usize];
                    if d == 0 {
                        return Err(HardwareTrap::DivideError(pc as usize));
                    }
                    let num = ((regs[Reg::Rdx as usize] as u128) << 64) | (regs[Reg::Rax as usize] as u128);
                    let q = num / (d as u128);
                    if q > u64::MAX as u128 {
                        return Err(HardwareTrap::DivideError(pc as usize));
                    }
                    regs[Reg::Rax as usize] = q as u64;
                    regs[Reg::Rdx as usize] = (num % (d as u128)) as u64;
                }
                Insn::Idiv64(s) => {
                    let d = regs[s as usize] as i64 as i128;
                    if d == 0 {
                        return Err(HardwareTrap::DivideError(pc as usize));
                    }
                    let num = (((regs[Reg::Rdx as usize] as i64) as i128) << 64)
                        | (regs[Reg::Rax as usize] as u128 as i128);
                    let q = num / d;
                    if q < i64::MIN as i128 || q > i64::MAX as i128 {
                        return Err(HardwareTrap::DivideError(pc as usize));
                    }
                    regs[Reg::Rax as usize] = q as i64 as u64;
                    regs[Reg::Rdx as usize] = (num % d) as i64 as u64;
                }
                Insn::Div32(s) => {
                    let d = regs[s as usize] as u32 as u64;
                    if d == 0 {
                        return Err(HardwareTrap::DivideError(pc as usize));
                    }
                    let num = (((regs[Reg::Rdx as usize] as u32) as u64) << 32)
                        | ((regs[Reg::Rax as usize] as u32) as u64);
                    let q = num / d;
                    if q > u32::MAX as u64 {
                        return Err(HardwareTrap::DivideError(pc as usize));
                    }
                    regs[Reg::Rax as usize] = q as u32 as u64;
                    regs[Reg::Rdx as usize] = (num % d) as u32 as u64;
                }
                Insn::Idiv32(s) => {
                    let d = regs[s as usize] as u32 as i32 as i64;
                    if d == 0 {
                        return Err(HardwareTrap::DivideError(pc as usize));
                    }
                    let num = (((regs[Reg::Rdx as usize] as u32 as i32) as i64) << 32)
                        | ((regs[Reg::Rax as usize] as u32) as i64);
                    let q = num / d;
                    if q < i32::MIN as i64 || q > i32::MAX as i64 {
                        return Err(HardwareTrap::DivideError(pc as usize));
                    }
                    regs[Reg::Rax as usize] = (q as i32 as u32) as u64;
                    regs[Reg::Rdx as usize] = ((num % d) as i32 as u32) as u64;
                }
                Insn::Cqo => {
                    regs[Reg::Rdx as usize] = if (regs[Reg::Rax as usize] as i64) < 0 { u64::MAX } else { 0 };
                }
                Insn::Cdq => {
                    regs[Reg::Rdx as usize] = if (regs[Reg::Rax as usize] as u32 as i32) < 0 { 0xFFFF_FFFF } else { 0 };
                }
                Insn::ShlImm64(d, imm) => {
                    let c = (imm & 63) as u32;
                    let r = regs[d as usize].wrapping_shl(c);
                    regs[d as usize] = r;
                    if c != 0 { flags = Flags::logic64(r); }
                }
                Insn::ShrImm64(d, imm) => {
                    let c = (imm & 63) as u32;
                    let r = regs[d as usize].wrapping_shr(c);
                    regs[d as usize] = r;
                    if c != 0 { flags = Flags::logic64(r); }
                }
                Insn::SarImm64(d, imm) => {
                    let c = (imm & 63) as u32;
                    let r = ((regs[d as usize] as i64).wrapping_shr(c)) as u64;
                    regs[d as usize] = r;
                    if c != 0 { flags = Flags::logic64(r); }
                }
                Insn::ShlCl64(d) => regs[d as usize] = regs[d as usize].wrapping_shl((regs[Reg::Rcx as usize] & 63) as u32),
                Insn::ShrCl64(d) => regs[d as usize] = regs[d as usize].wrapping_shr((regs[Reg::Rcx as usize] & 63) as u32),
                Insn::SarCl64(d) => regs[d as usize] = ((regs[d as usize] as i64).wrapping_shr((regs[Reg::Rcx as usize] & 63) as u32)) as u64,
                Insn::ShlImm32(d, imm) => {
                    let c = (imm & 31) as u32;
                    let r = (regs[d as usize] as u32).wrapping_shl(c);
                    regs[d as usize] = r as u64;
                    if c != 0 { flags = Flags::logic32(r); }
                }
                Insn::ShrImm32(d, imm) => {
                    let c = (imm & 31) as u32;
                    let r = (regs[d as usize] as u32).wrapping_shr(c);
                    regs[d as usize] = r as u64;
                    if c != 0 { flags = Flags::logic32(r); }
                }
                Insn::SarImm32(d, imm) => {
                    let c = (imm & 31) as u32;
                    let r = ((regs[d as usize] as u32 as i32).wrapping_shr(c)) as u32;
                    regs[d as usize] = r as u64;
                    if c != 0 { flags = Flags::logic32(r); }
                }
                Insn::ShlCl32(d) => regs[d as usize] = (regs[d as usize] as u32).wrapping_shl((regs[Reg::Rcx as usize] & 31) as u32) as u64,
                Insn::ShrCl32(d) => regs[d as usize] = (regs[d as usize] as u32).wrapping_shr((regs[Reg::Rcx as usize] & 31) as u32) as u64,
                Insn::SarCl32(d) => regs[d as usize] = ((regs[d as usize] as u32 as i32).wrapping_shr((regs[Reg::Rcx as usize] & 31) as u32) as u32) as u64,
                Insn::Rol64Imm(d, imm) => regs[d as usize] = regs[d as usize].rotate_left((imm & 63) as u32),
                Insn::Ror64Imm(d, imm) => regs[d as usize] = regs[d as usize].rotate_right((imm & 63) as u32),
                Insn::Rol32Imm(d, imm) => regs[d as usize] = (regs[d as usize] as u32).rotate_left((imm & 31) as u32) as u64,
                Insn::Ror32Imm(d, imm) => regs[d as usize] = (regs[d as usize] as u32).rotate_right((imm & 31) as u32) as u64,
                Insn::Rol16Imm(d, imm) => {
                    let lo = (regs[d as usize] as u16).rotate_left((imm & 15) as u32);
                    regs[d as usize] = (regs[d as usize] & !0xFFFF) | (lo as u64);
                }
                Insn::Bswap32(d) => regs[d as usize] = (regs[d as usize] as u32).swap_bytes() as u64,
                Insn::Bswap64(d) => regs[d as usize] = regs[d as usize].swap_bytes(),
                Insn::CmpRR64(a, b) => flags = Flags::sub64(regs[a as usize], regs[b as usize]),
                Insn::CmpRR32(a, b) => flags = Flags::sub32(regs[a as usize] as u32, regs[b as usize] as u32),
                Insn::CmpImm64(a, imm) => flags = Flags::sub64(regs[a as usize], imm as i64 as u64),
                Insn::CmpImm32(a, imm) => flags = Flags::sub32(regs[a as usize] as u32, imm as u32),
                Insn::TestRR64(a, b) => flags = Flags::logic64(regs[a as usize] & regs[b as usize]),
                Insn::TestRR32(a, b) => flags = Flags::logic32((regs[a as usize] as u32) & (regs[b as usize] as u32)),
                Insn::TestImm64(a, imm) => flags = Flags::logic64(regs[a as usize] & (imm as i64 as u64)),
                Insn::TestImm32(a, imm) => flags = Flags::logic32((regs[a as usize] as u32) & (imm as u32)),
                Insn::Load64(d, b, disp) => regs[d as usize] = self.read_n(regs[b as usize].wrapping_add(disp as i64 as u64), 8, pc)?,
                Insn::Load32(d, b, disp) => regs[d as usize] = self.read_n(regs[b as usize].wrapping_add(disp as i64 as u64), 4, pc)?,
                Insn::Load32s(d, b, disp) => {
                    let v = self.read_n(regs[b as usize].wrapping_add(disp as i64 as u64), 4, pc)?;
                    regs[d as usize] = (v as u32 as i32 as i64) as u64;
                }
                Insn::Load16z(d, b, disp) => regs[d as usize] = self.read_n(regs[b as usize].wrapping_add(disp as i64 as u64), 2, pc)?,
                Insn::Load8z(d, b, disp) => regs[d as usize] = self.read_n(regs[b as usize].wrapping_add(disp as i64 as u64), 1, pc)?,
                Insn::Store64(b, s, disp) => self.write_n(regs[b as usize].wrapping_add(disp as i64 as u64), regs[s as usize], 8, pc)?,
                Insn::Store32(b, s, disp) => self.write_n(regs[b as usize].wrapping_add(disp as i64 as u64), regs[s as usize], 4, pc)?,
                Insn::Store16(b, s, disp) => self.write_n(regs[b as usize].wrapping_add(disp as i64 as u64), regs[s as usize], 2, pc)?,
                Insn::Store8(b, s, disp) => self.write_n(regs[b as usize].wrapping_add(disp as i64 as u64), regs[s as usize], 1, pc)?,
                Insn::LoadSib64(d, b, idx, disp) => {
                    let addr = regs[b as usize].wrapping_add(regs[idx as usize]).wrapping_add(disp as i64 as u64);
                    regs[d as usize] = self.read_n(addr, 8, pc)?;
                }
                Insn::LoadSib32(d, b, idx, disp) => {
                    let addr = regs[b as usize].wrapping_add(regs[idx as usize]).wrapping_add(disp as i64 as u64);
                    regs[d as usize] = self.read_n(addr, 4, pc)?;
                }
                Insn::LoadSib16z(d, b, idx, disp) => {
                    let addr = regs[b as usize].wrapping_add(regs[idx as usize]).wrapping_add(disp as i64 as u64);
                    regs[d as usize] = self.read_n(addr, 2, pc)?;
                }
                Insn::LoadSib8z(d, b, idx, disp) => {
                    let addr = regs[b as usize].wrapping_add(regs[idx as usize]).wrapping_add(disp as i64 as u64);
                    regs[d as usize] = self.read_n(addr, 1, pc)?;
                }
                Insn::StoreSib64(b, idx, disp, s) => {
                    let addr = regs[b as usize].wrapping_add(regs[idx as usize]).wrapping_add(disp as i64 as u64);
                    self.write_n(addr, regs[s as usize], 8, pc)?;
                }
                Insn::StoreSib32(b, idx, disp, s) => {
                    let addr = regs[b as usize].wrapping_add(regs[idx as usize]).wrapping_add(disp as i64 as u64);
                    self.write_n(addr, regs[s as usize], 4, pc)?;
                }
                Insn::StoreSib16(b, idx, disp, s) => {
                    let addr = regs[b as usize].wrapping_add(regs[idx as usize]).wrapping_add(disp as i64 as u64);
                    self.write_n(addr, regs[s as usize], 2, pc)?;
                }
                Insn::StoreSib8(b, idx, disp, s) => {
                    let addr = regs[b as usize].wrapping_add(regs[idx as usize]).wrapping_add(disp as i64 as u64);
                    self.write_n(addr, regs[s as usize], 1, pc)?;
                }
                Insn::LeaDisp64(d, b, disp) => {
                    regs[d as usize] = regs[b as usize].wrapping_add(disp as i64 as u64);
                }
                Insn::LeaSib64(d, b, idx, scale, disp) => {
                    let scaled = regs[idx as usize].wrapping_shl((scale & 3) as u32);
                    regs[d as usize] = regs[b as usize].wrapping_add(scaled).wrapping_add(disp as i64 as u64);
                }
                Insn::AddMemImm64(b, disp, imm) => {
                    let addr = regs[b as usize].wrapping_add(disp as i64 as u64);
                    let old = self.read_n(addr, 8, pc)?;
                    let rhs = imm as i64 as u64;
                    self.write_n(addr, old.wrapping_add(rhs), 8, pc)?;
                    flags = Flags::add64(old, rhs);
                }
                Insn::SubMemImm64(b, disp, imm) => {
                    let addr = regs[b as usize].wrapping_add(disp as i64 as u64);
                    let old = self.read_n(addr, 8, pc)?;
                    let rhs = imm as i64 as u64;
                    self.write_n(addr, old.wrapping_sub(rhs), 8, pc)?;
                    flags = Flags::sub64(old, rhs);
                }
                Insn::SubMemImm32(b, disp, imm) => {
                    let addr = regs[b as usize].wrapping_add(disp as i64 as u64);
                    let old = self.read_n(addr, 4, pc)? as u32;
                    let rhs = imm as u32;
                    self.write_n(addr, old.wrapping_sub(rhs) as u64, 4, pc)?;
                    flags = Flags::sub32(old, rhs);
                }
                Insn::AddMemRR64(b, disp, s) => {
                    let addr = regs[b as usize].wrapping_add(disp as i64 as u64);
                    let old = self.read_n(addr, 8, pc)?;
                    let rhs = regs[s as usize];
                    self.write_n(addr, old.wrapping_add(rhs), 8, pc)?;
                    flags = Flags::add64(old, rhs);
                }
                Insn::SubMemRR64(b, disp, s) => {
                    let addr = regs[b as usize].wrapping_add(disp as i64 as u64);
                    let old = self.read_n(addr, 8, pc)?;
                    let rhs = regs[s as usize];
                    self.write_n(addr, old.wrapping_sub(rhs), 8, pc)?;
                    flags = Flags::sub64(old, rhs);
                }
                Insn::CmpMemRR64(b, disp, s) => {
                    let addr = regs[b as usize].wrapping_add(disp as i64 as u64);
                    let old = self.read_n(addr, 8, pc)?;
                    let rhs = regs[s as usize];
                    flags = Flags::sub64(old, rhs);
                }
                Insn::CmpMemImm64(b, disp, imm) => {
                    let addr = regs[b as usize].wrapping_add(disp as i64 as u64);
                    let old = self.read_n(addr, 8, pc)?;
                    let rhs = imm as i64 as u64;
                    flags = Flags::sub64(old, rhs);
                }
                Insn::CmpMemSibRR64(b, idx, disp, s) => {
                    let addr = regs[b as usize]
                        .wrapping_add(regs[idx as usize])
                        .wrapping_add(disp as i64 as u64);
                    let old = self.read_n(addr, 8, pc)?;
                    let rhs = regs[s as usize];
                    flags = Flags::sub64(old, rhs);
                }
                Insn::CmpMemSib8RR64(b, idx, disp, s) => {
                    let addr = regs[b as usize]
                        .wrapping_add(regs[idx as usize].wrapping_shl(3))
                        .wrapping_add(disp as i64 as u64);
                    let old = self.read_n(addr, 8, pc)?;
                    let rhs = regs[s as usize];
                    flags = Flags::sub64(old, rhs);
                }
                Insn::AddRegMem64(d, b, disp) => {
                    let addr = regs[b as usize].wrapping_add(disp as i64 as u64);
                    let a = regs[d as usize];
                    let rhs = self.read_n(addr, 8, pc)?;
                    flags = Flags::add64(a, rhs);
                    regs[d as usize] = a.wrapping_add(rhs);
                }
                Insn::AddRegMemSib64(d, b, idx, disp) => {
                    let addr = regs[b as usize]
                        .wrapping_add(regs[idx as usize])
                        .wrapping_add(disp as i64 as u64);
                    let a = regs[d as usize];
                    let rhs = self.read_n(addr, 8, pc)?;
                    flags = Flags::add64(a, rhs);
                    regs[d as usize] = a.wrapping_add(rhs);
                }
                Insn::AddRegMemSib864(d, b, idx, disp) => {
                    let addr = regs[b as usize]
                        .wrapping_add(regs[idx as usize].wrapping_shl(3))
                        .wrapping_add(disp as i64 as u64);
                    let a = regs[d as usize];
                    let rhs = self.read_n(addr, 8, pc)?;
                    flags = Flags::add64(a, rhs);
                    regs[d as usize] = a.wrapping_add(rhs);
                }
                Insn::SubRegMem64(d, b, disp) => {
                    let addr = regs[b as usize].wrapping_add(disp as i64 as u64);
                    let a = regs[d as usize];
                    let rhs = self.read_n(addr, 8, pc)?;
                    flags = Flags::sub64(a, rhs);
                    regs[d as usize] = a.wrapping_sub(rhs);
                }
                Insn::SubRegMemSib64(d, b, idx, disp) => {
                    let addr = regs[b as usize]
                        .wrapping_add(regs[idx as usize])
                        .wrapping_add(disp as i64 as u64);
                    let a = regs[d as usize];
                    let rhs = self.read_n(addr, 8, pc)?;
                    flags = Flags::sub64(a, rhs);
                    regs[d as usize] = a.wrapping_sub(rhs);
                }
                Insn::StoreMemImm64(b, disp, imm) => {
                    let addr = regs[b as usize].wrapping_add(disp as i64 as u64);
                    self.write_n(addr, imm as i64 as u64, 8, pc)?;
                }
                Insn::StoreMemImm32(b, disp, imm) => {
                    let addr = regs[b as usize].wrapping_add(disp as i64 as u64);
                    self.write_n(addr, imm as u32 as u64, 4, pc)?;
                }
                Insn::StoreMemImm16(b, disp, imm) => {
                    let addr = regs[b as usize].wrapping_add(disp as i64 as u64);
                    self.write_n(addr, imm as u64, 2, pc)?;
                }
                Insn::StoreMemImm8(b, disp, imm) => {
                    let addr = regs[b as usize].wrapping_add(disp as i64 as u64);
                    self.write_n(addr, imm as u64, 1, pc)?;
                }
                Insn::JmpRel32(rel) => rip = next_rip.wrapping_add(rel as i64 as u64),
                Insn::JccRel32(cc, rel) => {
                    if flags.eval(cc) {
                        rip = next_rip.wrapping_add(rel as i64 as u64);
                    }
                }
                Insn::CallRel32(rel) => {
                    if regs[Reg::Rsp as usize] % 16 != 0 {
                        return Err(HardwareTrap::StackFault(pc as usize));
                    }
                    let sp = regs[Reg::Rsp as usize].wrapping_sub(8);
                    self.write_n(sp, next_rip, 8, pc)?;
                    regs[Reg::Rsp as usize] = sp;
                    rip = next_rip.wrapping_add(rel as i64 as u64);
                }
                Insn::LeaRip(dst, rel) => {
                    regs[dst as usize] = next_rip.wrapping_add(rel as i64 as u64);
                }
                Insn::JmpReg(r) => rip = regs[r as usize],
                Insn::CallReg(r) => {
                    if regs[Reg::Rsp as usize] % 16 != 0 {
                        return Err(HardwareTrap::StackFault(pc as usize));
                    }
                    let sp = regs[Reg::Rsp as usize].wrapping_sub(8);
                    self.write_n(sp, next_rip, 8, pc)?;
                    regs[Reg::Rsp as usize] = sp;
                    rip = regs[r as usize];
                }
                Insn::CallMem64(b, disp) => {
                    if regs[Reg::Rsp as usize] % 16 != 0 {
                        return Err(HardwareTrap::StackFault(pc as usize));
                    }
                    let target = self.read_n(regs[b as usize].wrapping_add(disp as i64 as u64), 8, pc)?;
                    let sp = regs[Reg::Rsp as usize].wrapping_sub(8);
                    self.write_n(sp, next_rip, 8, pc)?;
                    regs[Reg::Rsp as usize] = sp;
                    rip = target;
                }
                Insn::Ret => {
                    let sp = regs[Reg::Rsp as usize];
                    let target = self.read_n(sp, 8, pc)?;
                    regs[Reg::Rsp as usize] = sp.wrapping_add(8);
                    if target == sentinel {
                        return Ok(regs[Reg::Rax as usize]);
                    }
                    rip = target;
                }
                Insn::PushReg(r) => {
                    let sp = regs[Reg::Rsp as usize].wrapping_sub(8);
                    self.write_n(sp, regs[r as usize], 8, pc)?;
                    regs[Reg::Rsp as usize] = sp;
                }
                Insn::PopReg(r) => {
                    let sp = regs[Reg::Rsp as usize];
                    regs[r as usize] = self.read_n(sp, 8, pc)?;
                    regs[Reg::Rsp as usize] = sp.wrapping_add(8);
                }
                Insn::Syscall => {
                    let nr = regs[Reg::Rax as usize];
                    match nr {
                        1 => {
                            // SYS_write(fd, buf, count)
                            let fd = regs[Reg::Rdi as usize];
                            let buf = regs[Reg::Rsi as usize];
                            let len = regs[Reg::Rdx as usize] as usize;
                            if let Some(bs) = self.read_mem(buf, len) {
                                if fd == 1 {
                                    self.stdout.extend_from_slice(&bs);
                                } else {
                                    self.stderr.extend_from_slice(&bs);
                                }
                                regs[Reg::Rax as usize] = len as u64;
                            } else {
                                regs[Reg::Rax as usize] = (-14i64) as u64; // -EFAULT
                            }
                        }
                        9 => {
                            // SYS_mmap(addr, len, prot, flags, fd, off)
                            const MAX_SIM_ALLOC_BYTES: usize = 64 * 1024 * 1024;
                            let raw_len = regs[Reg::Rsi as usize];
                            let prot = regs[Reg::Rdx as usize] as u32;
                            if (prot & 6) == 6 {
                                self.wx_violations += 1; // W+X strictly forbidden!
                                regs[Reg::Rax as usize] = (-13i64) as u64; // -EACCES
                                continue;
                            }
                            if raw_len == 0 {
                                regs[Reg::Rax as usize] = (-22i64) as u64; // -EINVAL
                                continue;
                            }
                            let Some(len) = usize::try_from(raw_len)
                                .ok()
                                .and_then(|n| n.checked_add(4095))
                                .map(|n| (n / 4096) * 4096)
                            else {
                                regs[Reg::Rax as usize] = (-12i64) as u64; // -ENOMEM
                                continue;
                            };
                            let current_bytes: usize = self
                                .regions
                                .iter()
                                .fold(0usize, |acc, r| acc.saturating_add(r.data.len()));
                            if len > MAX_SIM_ALLOC_BYTES
                                || current_bytes.saturating_add(len) > MAX_SIM_ALLOC_BYTES
                            {
                                regs[Reg::Rax as usize] = (-12i64) as u64; // -ENOMEM
                                continue;
                            }
                            let base = self.next_mmap_addr;
                            self.next_mmap_addr = self
                                .next_mmap_addr
                                .saturating_add(len as u64)
                                .saturating_add(0x10000);
                            self.regions.push(SimRegion {
                                base,
                                data: vec![0u8; len],
                                prot,
                            });
                            self.mmap_count += 1;
                            regs[Reg::Rax as usize] = base;
                        }
                        10 => {
                            // SYS_mprotect(addr, len, prot)
                            let addr = regs[Reg::Rdi as usize];
                            let prot = regs[Reg::Rdx as usize] as u32;
                            if (prot & 6) == 6 {
                                self.wx_violations += 1; // W+X strictly forbidden!
                                regs[Reg::Rax as usize] = (-13i64) as u64; // -EACCES
                                continue;
                            }
                            if (prot & 4) != 0 {
                                self.mprotect_rx_count += 1;
                            }
                            let mut found = false;
                            for r in &mut self.regions {
                                if r.base == addr {
                                    r.prot = prot;
                                    found = true;
                                    break;
                                }
                            }
                            regs[Reg::Rax as usize] = if found { 0 } else { (-22i64) as u64 };
                        }
                        11 => {
                            // SYS_munmap(addr, len)
                            let addr = regs[Reg::Rdi as usize];
                            let before = self.regions.len();
                            self.regions.retain(|r| r.base != addr);
                            self.munmap_count += 1;
                            regs[Reg::Rax as usize] = if self.regions.len() < before { 0 } else { (-22i64) as u64 };
                        }
                        231 | 60 => {
                            // SYS_exit_group / SYS_exit
                            self.exit_status = Some(regs[Reg::Rdi as usize] as i32);
                            return Ok(regs[Reg::Rdi as usize]);
                        }
                        _ => return Err(HardwareTrap::GeneralProtection(pc as usize, nr)),
                    }
                }
            }
        }
    }
}

/// Native `x86_64` Linux zero-dependency dynamic loader for `build/libleansvm_jit.so`!
/// Calls `dlopen`/`dlsym`/`dlclose` directly (no `libloading` or `libc` Cargo crate!).
#[cfg(all(target_arch = "x86_64", target_os = "linux"))]
pub mod native_so {
    use std::ffi::{c_char, c_int, c_void, CString};
    use crate::jit::JitContext;

    const RTLD_NOW: c_int = 2;

    extern "C" {
        fn dlopen(filename: *const c_char, flags: c_int) -> *mut c_void;
        fn dlsym(handle: *mut c_void, symbol: *const c_char) -> *mut c_void;
        fn dlclose(handle: *mut c_void) -> c_int;
    }

    pub struct LoadedNativeSo {
        handle: *mut c_void,
        pub abi_version: unsafe extern "C" fn() -> u64,
        pub verify_sbpf: unsafe extern "C" fn(*const u8, u64, u32) -> i64,
        pub exec_native: unsafe extern "C" fn(*const u8, u64, u32, u32, *mut JitContext) -> i64,
        pub run_elf: unsafe extern "C" fn(*const u8, u64, u32, *mut JitContext) -> i64,
        pub litesvm_new: unsafe extern "C" fn() -> *mut c_void,
        pub litesvm_free: unsafe extern "C" fn(*mut c_void) -> i64,
        pub litesvm_execute_elf:
            unsafe extern "C" fn(*mut c_void, *const u8, u64, u64, *mut u64) -> i64,
    }

    impl LoadedNativeSo {
        pub fn open(path: &str) -> Result<Self, String> {
            let cpath = CString::new(path).map_err(|e| e.to_string())?;
            unsafe {
                let handle = dlopen(cpath.as_ptr(), RTLD_NOW);
                if handle.is_null() {
                    return Err(format!("dlopen({path}) failed"));
                }
                let sym = |name: &str| -> Result<*mut c_void, String> {
                    let cn = CString::new(name).map_err(|e| e.to_string())?;
                    let p = dlsym(handle, cn.as_ptr());
                    if p.is_null() {
                        Err(format!("dlsym({name}) returned null"))
                    } else {
                        Ok(p)
                    }
                };
                Ok(Self {
                    handle,
                    abi_version: std::mem::transmute(sym("lean_svm_jit_abi_version")?),
                    verify_sbpf: std::mem::transmute(sym("lean_svm_jit_verify_sbpf")?),
                    exec_native: std::mem::transmute(sym("lean_svm_jit_exec_native")?),
                    run_elf: std::mem::transmute(sym("lean_svm_jit_run_elf")?),
                    litesvm_new: std::mem::transmute(sym("litesvm_new")?),
                    litesvm_free: std::mem::transmute(sym("litesvm_free")?),
                    litesvm_execute_elf: std::mem::transmute(sym("litesvm_execute_elf")?),
                })
            }
        }
    }

    impl Drop for LoadedNativeSo {
        fn drop(&mut self) {
            if !self.handle.is_null() {
                unsafe {
                    dlclose(self.handle);
                }
            }
        }
    }
}
