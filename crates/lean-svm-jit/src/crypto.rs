//! Zero-dependency cryptography & hashing primitives for `lean-svm-jit`:
//! - NIST FIPS 180-4 SHA-256 (used by `sol_sha256` and PDA derivation)
//! - Solana Murmur3-32 syscall hashing (`ebpf::hash_symbol_name`)
//! - Ed25519 curve decompression check (for exact Solana `find_program_address` / `create_program_address`!)
//! - FNV-1a 64-bit digest (for fast Lean↔Rust conformance fingerprints)

/// Murmur3-32 hash matching `solana_sbpf::ebpf::hash_symbol_name` (seed = 0).
pub const fn murmur3_32(data: &[u8]) -> u32 {
    const C1: u32 = 0xcc9e_2d51;
    const C2: u32 = 0x1b87_3593;
    let mut h: u32 = 0;
    let mut i = 0;
    while i + 4 <= data.len() {
        let mut k = u32::from_le_bytes([data[i], data[i + 1], data[i + 2], data[i + 3]]);
        k = k.wrapping_mul(C1).rotate_left(15).wrapping_mul(C2);
        h ^= k;
        h = h.rotate_left(13).wrapping_mul(5).wrapping_add(0xe654_6b64);
        i += 4;
    }
    let rem = data.len() - i;
    if rem > 0 {
        let mut k: u32 = 0;
        if rem >= 3 {
            k ^= (data[i + 2] as u32) << 16;
        }
        if rem >= 2 {
            k ^= (data[i + 1] as u32) << 8;
        }
        k ^= data[i] as u32;
        k = k.wrapping_mul(C1).rotate_left(15).wrapping_mul(C2);
        h ^= k;
    }
    h ^= data.len() as u32;
    h ^= h >> 16;
    h = h.wrapping_mul(0x85eb_ca6b);
    h ^= h >> 13;
    h = h.wrapping_mul(0xc2b2_ae35);
    h ^= h >> 16;
    h
}

/// FNV-1a 64-bit digest matching `LeanSvmJit.Conformance.fnv1a64`.
pub fn fnv1a64(bytes: &[u8]) -> u64 {
    let mut h: u64 = 0xcbf2_9ce4_8422_2325;
    for &b in bytes {
        h = (h ^ (b as u64)).wrapping_mul(0x0000_0100_0000_01b3);
    }
    h
}

/// Pure-Rust zero-dependency SHA-256 (NIST FIPS 180-4).
pub struct Sha256 {
    state: [u32; 8],
    buf: [u8; 64],
    buf_len: usize,
    total_len: u64,
}

const SHA256_K: [u32; 64] = [
    0x428a2f98, 0x71374491, 0xb5c0fbcf, 0xe9b5dba5, 0x3956c25b, 0x59f111f1, 0x923f82a4, 0xab1c5ed5,
    0xd807aa98, 0x12835b01, 0x243185be, 0x550c7dc3, 0x72be5d74, 0x80deb1fe, 0x9bdc06a7, 0xc19bf174,
    0xe49b69c1, 0xefbe4786, 0x0fc19dc6, 0x240ca1cc, 0x2de92c6f, 0x4a7484aa, 0x5cb0a9dc, 0x76f988da,
    0x983e5152, 0xa831c66d, 0xb00327c8, 0xbf597fc7, 0xc6e00bf3, 0xd5a79147, 0x06ca6351, 0x14292967,
    0x27b70a85, 0x2e1b2138, 0x4d2c6dfc, 0x53380d13, 0x650a7354, 0x766a0abb, 0x81c2c92e, 0x92722c85,
    0xa2bfe8a1, 0xa81a664b, 0xc24b8b70, 0xc76c51a3, 0xd192e819, 0xd6990624, 0xf40e3585, 0x106aa070,
    0x19a4c116, 0x1e376c08, 0x2748774c, 0x34b0bcb5, 0x391c0cb3, 0x4ed8aa4a, 0x5b9cca4f, 0x682e6ff3,
    0x748f82ee, 0x78a5636f, 0x84c87814, 0x8cc70208, 0x90befffa, 0xa4506ceb, 0xbef9a3f7, 0xc67178f2,
];

impl Default for Sha256 {
    fn default() -> Self {
        Self::new()
    }
}

impl Sha256 {
    pub fn new() -> Self {
        Self {
            state: [
                0x6a09e667, 0xbb67ae85, 0x3c6ef372, 0xa54ff53a,
                0x510e527f, 0x9b05688c, 0x1f83d9ab, 0x5be0cd19,
            ],
            buf: [0u8; 64],
            buf_len: 0,
            total_len: 0,
        }
    }

    fn compress(state: &mut [u32; 8], block: &[u8; 64]) {
        let mut w = [0u32; 64];
        for i in 0..16 {
            w[i] = u32::from_be_bytes([
                block[i * 4],
                block[i * 4 + 1],
                block[i * 4 + 2],
                block[i * 4 + 3],
            ]);
        }
        for i in 16..64 {
            let s0 = w[i - 15].rotate_right(7) ^ w[i - 15].rotate_right(18) ^ (w[i - 15] >> 3);
            let s1 = w[i - 2].rotate_right(17) ^ w[i - 2].rotate_right(19) ^ (w[i - 2] >> 10);
            w[i] = w[i - 16]
                .wrapping_add(s0)
                .wrapping_add(w[i - 7])
                .wrapping_add(s1);
        }
        let [mut a, mut b, mut c, mut d, mut e, mut f, mut g, mut h] = *state;
        for i in 0..64 {
            let s1 = e.rotate_right(6) ^ e.rotate_right(11) ^ e.rotate_right(25);
            let ch = (e & f) ^ ((!e) & g);
            let temp1 = h
                .wrapping_add(s1)
                .wrapping_add(ch)
                .wrapping_add(SHA256_K[i])
                .wrapping_add(w[i]);
            let s0 = a.rotate_right(2) ^ a.rotate_right(13) ^ a.rotate_right(22);
            let maj = (a & b) ^ (a & c) ^ (b & c);
            let temp2 = s0.wrapping_add(maj);

            h = g;
            g = f;
            f = e;
            e = d.wrapping_add(temp1);
            d = c;
            c = b;
            b = a;
            a = temp1.wrapping_add(temp2);
        }
        state[0] = state[0].wrapping_add(a);
        state[1] = state[1].wrapping_add(b);
        state[2] = state[2].wrapping_add(c);
        state[3] = state[3].wrapping_add(d);
        state[4] = state[4].wrapping_add(e);
        state[5] = state[5].wrapping_add(f);
        state[6] = state[6].wrapping_add(g);
        state[7] = state[7].wrapping_add(h);
    }

    pub fn update(&mut self, mut data: &[u8]) {
        self.total_len += data.len() as u64;
        if self.buf_len > 0 {
            let take = (64 - self.buf_len).min(data.len());
            self.buf[self.buf_len..self.buf_len + take].copy_from_slice(&data[..take]);
            self.buf_len += take;
            data = &data[take..];
            if self.buf_len == 64 {
                let blk = self.buf;
                Self::compress(&mut self.state, &blk);
                self.buf_len = 0;
            }
        }
        while data.len() >= 64 {
            let blk: [u8; 64] = data[..64].try_into().unwrap();
            Self::compress(&mut self.state, &blk);
            data = &data[64..];
        }
        if !data.is_empty() {
            self.buf[..data.len()].copy_from_slice(data);
            self.buf_len = data.len();
        }
    }

    pub fn finalize(mut self) -> [u8; 32] {
        let bit_len = self.total_len.wrapping_mul(8);
        self.buf[self.buf_len] = 0x80;
        self.buf_len += 1;
        if self.buf_len > 56 {
            self.buf[self.buf_len..64].fill(0);
            let blk = self.buf;
            Self::compress(&mut self.state, &blk);
            self.buf_len = 0;
        }
        self.buf[self.buf_len..56].fill(0);
        self.buf[56..64].copy_from_slice(&bit_len.to_be_bytes());
        let blk = self.buf;
        Self::compress(&mut self.state, &blk);
        let mut out = [0u8; 32];
        for (i, &w) in self.state.iter().enumerate() {
            out[i * 4..i * 4 + 4].copy_from_slice(&w.to_be_bytes());
        }
        out
    }

    pub fn hash_slices(slices: &[&[u8]]) -> [u8; 32] {
        let mut h = Self::new();
        for s in slices {
            h.update(s);
        }
        h.finalize()
    }
}

/// Exact Ed25519 GF(2^255 - 19) on-curve check for Solana PDA derivation (`bytes_are_curve_point`).
/// Mirrors `curve25519_dalek::edwards::CompressedEdwardsY::decompress().is_some()`.
pub fn is_on_ed25519_curve(bytes: &[u8; 32]) -> bool {
    // Field element in radix 2^51 (5 limbs)
    #[derive(Clone, Copy)]
    struct Fe([u64; 5]);

    const MASK51: u64 = (1u64 << 51) - 1;

    impl Fe {
        fn from_bytes(b: &[u8; 32]) -> Self {
            let load8 = |off: usize| -> u64 {
                u64::from_le_bytes(b[off..off + 8].try_into().unwrap())
            };
            let l0 = load8(0) & MASK51;
            let l1 = (load8(6) >> 3) & MASK51;
            let l2 = (load8(12) >> 6) & MASK51;
            let l3 = (load8(19) >> 1) & MASK51;
            let l4 = (load8(24) >> 12) & MASK51; // clears top bit (sign bit of y)
            Fe([l0, l1, l2, l3, l4])
        }

        fn one() -> Self {
            Fe([1, 0, 0, 0, 0])
        }

        #[inline(always)]
        fn reduce(mut a: [u128; 5]) -> Self {
            let c0 = a[0] >> 51;
            a[1] += c0;
            a[0] &= MASK51 as u128;
            let c1 = a[1] >> 51;
            a[2] += c1;
            a[1] &= MASK51 as u128;
            let c2 = a[2] >> 51;
            a[3] += c2;
            a[2] &= MASK51 as u128;
            let c3 = a[3] >> 51;
            a[4] += c3;
            a[3] &= MASK51 as u128;
            let c4 = a[4] >> 51;
            a[0] += c4 * 19;
            a[4] &= MASK51 as u128;
            let c0 = a[0] >> 51;
            a[1] += c0;
            a[0] &= MASK51 as u128;
            Fe([a[0] as u64, a[1] as u64, a[2] as u64, a[3] as u64, a[4] as u64])
        }

        #[inline(always)]
        fn add(self, o: Self) -> Self {
            Self::reduce([
                self.0[0] as u128 + o.0[0] as u128,
                self.0[1] as u128 + o.0[1] as u128,
                self.0[2] as u128 + o.0[2] as u128,
                self.0[3] as u128 + o.0[3] as u128,
                self.0[4] as u128 + o.0[4] as u128,
            ])
        }

        #[inline(always)]
        fn sub(self, o: Self) -> Self {
            // Add 2*p to avoid underflow: 2*p = [2*(2^51 - 19), 2*(2^51 - 1), ...]
            Self::reduce([
                (self.0[0] + 0x000f_ffff_ffff_ffda) as u128 - o.0[0] as u128,
                (self.0[1] + 0x000f_ffff_ffff_fffe) as u128 - o.0[1] as u128,
                (self.0[2] + 0x000f_ffff_ffff_fffe) as u128 - o.0[2] as u128,
                (self.0[3] + 0x000f_ffff_ffff_fffe) as u128 - o.0[3] as u128,
                (self.0[4] + 0x000f_ffff_ffff_fffe) as u128 - o.0[4] as u128,
            ])
        }

        #[inline(always)]
        fn neg(self) -> Self {
            Fe([0, 0, 0, 0, 0]).sub(self)
        }

        #[inline(always)]
        fn mul(self, o: Self) -> Self {
            let a = self.0;
            let b = o.0;
            let b1_19 = (b[1] as u128) * 19;
            let b2_19 = (b[2] as u128) * 19;
            let b3_19 = (b[3] as u128) * 19;
            let b4_19 = (b[4] as u128) * 19;
            let mut t = [0u128; 5];
            t[0] = (a[0] as u128) * (b[0] as u128)
                + (a[1] as u128) * b4_19
                + (a[2] as u128) * b3_19
                + (a[3] as u128) * b2_19
                + (a[4] as u128) * b1_19;
            t[1] = (a[0] as u128) * (b[1] as u128)
                + (a[1] as u128) * (b[0] as u128)
                + (a[2] as u128) * b4_19
                + (a[3] as u128) * b3_19
                + (a[4] as u128) * b2_19;
            t[2] = (a[0] as u128) * (b[2] as u128)
                + (a[1] as u128) * (b[1] as u128)
                + (a[2] as u128) * (b[0] as u128)
                + (a[3] as u128) * b4_19
                + (a[4] as u128) * b3_19;
            t[3] = (a[0] as u128) * (b[3] as u128)
                + (a[1] as u128) * (b[2] as u128)
                + (a[2] as u128) * (b[1] as u128)
                + (a[3] as u128) * (b[0] as u128)
                + (a[4] as u128) * b4_19;
            t[4] = (a[0] as u128) * (b[4] as u128)
                + (a[1] as u128) * (b[3] as u128)
                + (a[2] as u128) * (b[2] as u128)
                + (a[3] as u128) * (b[1] as u128)
                + (a[4] as u128) * (b[0] as u128);
            Self::reduce(t)
        }

        /// Symmetric radix-2^51 squaring (15 muls instead of 25 — bit-identical to `self.mul(self)`!).
        #[inline(always)]
        fn sq(self) -> Self {
            let a0 = self.0[0] as u128;
            let a1 = self.0[1] as u128;
            let a2 = self.0[2] as u128;
            let a3 = self.0[3] as u128;
            let a4 = self.0[4] as u128;
            let a0_2 = a0 * 2;
            let a1_2 = a1 * 2;
            let a1_38 = a1 * 38;
            let a2_38 = a2 * 38;
            let a3_19 = a3 * 19;
            let a3_38 = a3 * 38;
            let a4_19 = a4 * 19;
            Self::reduce([
                a0 * a0 + a1_38 * a4 + a2_38 * a3,
                a0_2 * a1 + a2_38 * a4 + a3_19 * a3,
                a0_2 * a2 + a1 * a1 + a3_38 * a4,
                a0_2 * a3 + a1_2 * a2 + a4_19 * a4,
                a0_2 * a4 + a1_2 * a3 + a2 * a2,
            ])
        }

        #[inline(always)]
        fn pow2k(mut self, k: u32) -> Self {
            for _ in 0..k {
                self = self.sq();
            }
            self
        }

        /// Compute `self^((p-5)/8)` = `self^(2^252 - 3)`.
        fn pow_p58(self) -> Self {
            let t0 = self.sq();
            let t1 = t0.pow2k(2).mul(self);
            let t2 = t1.mul(t0);
            let t3 = t2.sq().mul(t1);
            let t4 = t3.pow2k(5).mul(t3);
            let t5 = t4.pow2k(10).mul(t4);
            let t6 = t5.pow2k(20).mul(t5);
            let t7 = t6.pow2k(10).mul(t4);
            let t8 = t7.pow2k(50).mul(t7);
            let t9 = t8.pow2k(100).mul(t8);
            let t10 = t9.pow2k(50).mul(t7);
            t10.pow2k(2).mul(self)
        }

        fn to_canonical_bytes(self) -> [u8; 32] {
            let mut h = Self::reduce([
                self.0[0] as u128,
                self.0[1] as u128,
                self.0[2] as u128,
                self.0[3] as u128,
                self.0[4] as u128,
            ])
            .0;
            // Subtract p if h >= p
            let mut q = (h[0] + 19) >> 51;
            q = (h[1] + q) >> 51;
            q = (h[2] + q) >> 51;
            q = (h[3] + q) >> 51;
            q = (h[4] + q) >> 51;
            h[0] += 19 * q;
            let c0 = h[0] >> 51;
            h[0] &= MASK51;
            h[1] += c0;
            let c1 = h[1] >> 51;
            h[1] &= MASK51;
            h[2] += c1;
            let c2 = h[2] >> 51;
            h[2] &= MASK51;
            h[3] += c2;
            let c3 = h[3] >> 51;
            h[3] &= MASK51;
            h[4] = (h[4] + c3) & MASK51;

            let mut out = [0u8; 32];
            let mut bits = [0u64; 4];
            bits[0] = h[0] | (h[1] << 51);
            bits[1] = (h[1] >> 13) | (h[2] << 38);
            bits[2] = (h[2] >> 26) | (h[3] << 25);
            bits[3] = (h[3] >> 39) | (h[4] << 12);
            for i in 0..4 {
                out[i * 8..i * 8 + 8].copy_from_slice(&bits[i].to_le_bytes());
            }
            out
        }

        fn eq_fe(self, o: Self) -> bool {
            self.to_canonical_bytes() == o.to_canonical_bytes()
        }
    }

    // Edwards curve constant d = -121665 / 121666 mod p
    const EDWARDS_D: Fe = Fe([
        929955233495203,
        466365720129213,
        1662059464998953,
        2033849074728123,
        1442794654840575,
    ]);
    // sqrt(-1) mod p
    const SQRT_M1: Fe = Fe([
        1718705420411056,
        234908883556509,
        2233514472574048,
        2117202627021982,
        765476049583133,
    ]);

    let y = Fe::from_bytes(bytes);
    let y2 = y.sq();
    let u = y2.sub(Fe::one()); // u = y^2 - 1
    let v = y2.mul(EDWARDS_D).add(Fe::one()); // v = d*y^2 + 1
    // Candidate sqrt(u / v) = u * v^3 * (u * v^7)^((p-5)/8)
    let v3 = v.sq().mul(v);
    let v7 = v3.sq().mul(v);
    let r = u.mul(v3).mul(u.mul(v7).pow_p58());
    let check = v.mul(r.sq());
    if check.eq_fe(u) {
        true
    } else if check.eq_fe(u.neg()) {
        // r * sqrt(-1) is a valid root
        let r2 = r.mul(SQRT_M1);
        let _ = r2;
        true
    } else {
        false
    }
}

/// Solana `create_program_address`: returns `Some(pda)` iff the SHA-256 hash is NOT on Ed25519 curve.
pub fn create_program_address(seeds: &[&[u8]], program_id: &[u8; 32]) -> Option<[u8; 32]> {
    if seeds.len() > 16 {
        return None;
    }
    let mut h = Sha256::new();
    for s in seeds {
        if s.len() > 32 {
            return None;
        }
        h.update(s);
    }
    h.update(program_id);
    h.update(b"ProgramDerivedAddress");
    let candidate = h.finalize();
    if is_on_ed25519_curve(&candidate) {
        None
    } else {
        Some(candidate)
    }
}

/// Solana `find_program_address`: searches bump from `255` down to `0`.
pub fn find_program_address(seeds: &[&[u8]], program_id: &[u8; 32]) -> Option<([u8; 32], u8)> {
    for bump in (0u8..=255).rev() {
        let bump_slice = [bump];
        let mut with_bump: Vec<&[u8]> = Vec::with_capacity(seeds.len() + 1);
        with_bump.extend_from_slice(seeds);
        with_bump.push(&bump_slice);
        if let Some(pda) = create_program_address(&with_bump, program_id) {
            return Some((pda, bump));
        }
    }
    None
}

/// Pure-Rust zero-dependency Keccak-256 (Ethereum / Solana `sol_keccak256`, 0x01 padding).
pub struct Keccak256 {
    state: [u64; 25],
    buf: [u8; 136],
    buf_len: usize,
}

const KECCAK_RC: [u64; 24] = [
    0x0000_0000_0000_0001, 0x0000_0000_0000_8082, 0x8000_0000_0000_808a, 0x8000_0000_8000_8000,
    0x0000_0000_0000_808b, 0x0000_0000_8000_0001, 0x8000_0000_8000_8081, 0x8000_0000_0000_8009,
    0x0000_0000_0000_008a, 0x0000_0000_0000_0088, 0x0000_0000_8000_8009, 0x0000_0000_8000_000a,
    0x0000_0000_8000_808b, 0x8000_0000_0000_008b, 0x8000_0000_0000_8089, 0x8000_0000_0000_8003,
    0x8000_0000_0000_8002, 0x8000_0000_0000_0080, 0x0000_0000_0000_800a, 0x8000_0000_8000_000a,
    0x8000_0000_8000_8081, 0x8000_0000_0000_8080, 0x0000_0000_8000_0001, 0x8000_0000_8000_8008,
];

const KECCAK_ROT: [u32; 24] = [
    1, 3, 6, 10, 15, 21, 28, 36, 45, 55, 2, 14, 27, 41, 56, 8, 25, 43, 62, 18, 39, 61, 20, 44,
];

const KECCAK_PI: [usize; 24] = [
    10, 7, 11, 17, 18, 3, 5, 16, 8, 21, 24, 4, 15, 23, 19, 13, 12, 2, 20, 14, 22, 9, 6, 1,
];

impl Default for Keccak256 {
    fn default() -> Self {
        Self::new()
    }
}

impl Keccak256 {
    pub fn new() -> Self {
        Self {
            state: [0u64; 25],
            buf: [0u8; 136],
            buf_len: 0,
        }
    }

    fn keccak_f(a: &mut [u64; 25]) {
        for &rc in &KECCAK_RC {
            let mut c = [0u64; 5];
            for x in 0..5 {
                c[x] = a[x] ^ a[x + 5] ^ a[x + 10] ^ a[x + 15] ^ a[x + 20];
            }
            for x in 0..5 {
                let d = c[(x + 4) % 5] ^ c[(x + 1) % 5].rotate_left(1);
                for y in (0..25).step_by(5) {
                    a[x + y] ^= d;
                }
            }
            let mut cur = a[1];
            for i in 0..24 {
                let j = KECCAK_PI[i];
                let next = a[j];
                a[j] = cur.rotate_left(KECCAK_ROT[i]);
                cur = next;
            }
            for y in (0..25).step_by(5) {
                let t = [a[y], a[y + 1], a[y + 2], a[y + 3], a[y + 4]];
                for x in 0..5 {
                    a[y + x] = t[x] ^ ((!t[(x + 1) % 5]) & t[(x + 2) % 5]);
                }
            }
            a[0] ^= rc;
        }
    }

    fn absorb_block(&mut self, block: &[u8; 136]) {
        for i in 0..17 {
            let w = u64::from_le_bytes(block[i * 8..i * 8 + 8].try_into().unwrap());
            self.state[i] ^= w;
        }
        Self::keccak_f(&mut self.state);
    }

    pub fn update(&mut self, mut data: &[u8]) {
        if self.buf_len > 0 {
            let take = (136 - self.buf_len).min(data.len());
            self.buf[self.buf_len..self.buf_len + take].copy_from_slice(&data[..take]);
            self.buf_len += take;
            data = &data[take..];
            if self.buf_len == 136 {
                let blk = self.buf;
                self.absorb_block(&blk);
                self.buf_len = 0;
            }
        }
        while data.len() >= 136 {
            let blk: [u8; 136] = data[..136].try_into().unwrap();
            self.absorb_block(&blk);
            data = &data[136..];
        }
        if !data.is_empty() {
            self.buf[..data.len()].copy_from_slice(data);
            self.buf_len = data.len();
        }
    }

    pub fn finalize(mut self) -> [u8; 32] {
        let mut pad = [0u8; 136];
        pad[..self.buf_len].copy_from_slice(&self.buf[..self.buf_len]);
        pad[self.buf_len] ^= 0x01;
        pad[135] ^= 0x80;
        self.absorb_block(&pad);
        let mut out = [0u8; 32];
        for i in 0..4 {
            out[i * 8..i * 8 + 8].copy_from_slice(&self.state[i].to_le_bytes());
        }
        out
    }
}
