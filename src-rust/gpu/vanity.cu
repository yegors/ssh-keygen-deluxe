// GPU search for post-quantum hybrid keys (ssh-mldsa87-p384 and
// ssh-mldsa44-ed25519) whose OpenSSH public key contains a pattern.
//
// Pipeline per candidate:
//   seed = 32 bytes of ChaCha20 keystream (key from the host's OS CSPRNG)
//   rho  = the first 32 bytes of the ML-DSA public key for that seed, which
//          is one SHAKE256 hash of the seed (see below)
// and the OpenSSH base64 text of rho is searched for the pattern.
//
// The GPU never decides what gets saved. It reports the ChaCha20 block of a
// match; the host recomputes that seed with an audited ChaCha20, generates the
// real key with the ml-dsa crate and checks both rho and the match itself.
//
// After editing this file, regenerate vanity.ptx with build-ptx.ps1 or
// build-ptx.sh; a unit test checks that the two are in sync.

typedef unsigned long long u64;
typedef unsigned int u32;
typedef unsigned char u8;

// ---------------------------------------------------------------------------
// ChaCha20 block function (RFC 8439): 32-bit counter, 96-bit nonce.

__device__ __forceinline__ u32 rotl32(u32 x, int n) {
    return __funnelshift_l(x, x, n);
}

#define QR(a, b, c, d)                          \
    a += b; d ^= a; d = rotl32(d, 16);          \
    c += d; b ^= c; b = rotl32(b, 12);          \
    a += b; d ^= a; d = rotl32(d, 8);           \
    c += d; b ^= c; b = rotl32(b, 7);

__device__ void chacha20_block(u32 out[16], const u32 key[8], u32 counter, const u32 nonce[3]) {
    u32 s[16] = {0x61707865u, 0x3320646eu, 0x79622d32u, 0x6b206574u,
                 key[0], key[1], key[2], key[3], key[4], key[5], key[6], key[7],
                 counter, nonce[0], nonce[1], nonce[2]};
    u32 x[16];
#pragma unroll
    for (int i = 0; i < 16; i++) x[i] = s[i];
#pragma unroll
    for (int i = 0; i < 10; i++) {
        QR(x[0], x[4], x[8], x[12]);
        QR(x[1], x[5], x[9], x[13]);
        QR(x[2], x[6], x[10], x[14]);
        QR(x[3], x[7], x[11], x[15]);
        QR(x[0], x[5], x[10], x[15]);
        QR(x[1], x[6], x[11], x[12]);
        QR(x[2], x[7], x[8], x[13]);
        QR(x[3], x[4], x[9], x[14]);
    }
#pragma unroll
    for (int i = 0; i < 16; i++) out[i] = x[i] + s[i];
}

// Raw ChaCha20 keystream blocks (tests compare these with an audited crate).
extern "C" __global__ void chacha_blocks(const u32 *__restrict__ params, u32 first, u32 count, u32 *out) {
    const u32 i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= count) return;
    u32 key[8], nonce[3], ks[16];
    for (int j = 0; j < 8; j++) key[j] = params[j];
    for (int j = 0; j < 3; j++) nonce[j] = params[8 + j];
    chacha20_block(ks, key, first + i, nonce);
    for (int j = 0; j < 16; j++) out[16 * i + j] = ks[j];
}

// ---------------------------------------------------------------------------
// The public seed rho.
//
// The public key of both key types starts with the ML-DSA public seed rho, and
// FIPS 204 (Algorithm 6, line 1) defines rho as the first 32 bytes of
//   SHAKE256(seed || k || l)
// where k and l are the matrix dimensions of the parameter set: 8 and 7 for
// ML-DSA-87 (ssh-mldsa87-p384), 4 and 4 for ML-DSA-44 (ssh-mldsa44-ed25519).
// Those 34 bytes fit in one 136-byte SHAKE256 block, so rho costs one Keccak
// permutation. rho fills the first 42 base64 characters after the fixed header
// of the key line exactly, and only those characters are searched.

__device__ __constant__ u64 KECCAK_RC[24] = {
    0x0000000000000001ULL, 0x0000000000008082ULL, 0x800000000000808aULL, 0x8000000080008000ULL,
    0x000000000000808bULL, 0x0000000080000001ULL, 0x8000000080008081ULL, 0x8000000000008009ULL,
    0x000000000000008aULL, 0x0000000000000088ULL, 0x0000000080008009ULL, 0x000000008000000aULL,
    0x000000008000808bULL, 0x800000000000008bULL, 0x8000000000008089ULL, 0x8000000000008003ULL,
    0x8000000000008002ULL, 0x8000000000000080ULL, 0x000000000000800aULL, 0x800000008000000aULL,
    0x8000000080008081ULL, 0x8000000000008080ULL, 0x0000000080000001ULL, 0x8000000080008008ULL,
};

__device__ __forceinline__ u64 rotl64(u64 x, int n) {
    return (x << n) | (x >> (64 - n));
}

// Keccak-f[1600] (FIPS 202). Lane (x, y) of the state is a[x + 5 * y].
__device__ __forceinline__ void keccak_f1600(u64 a[25]) {
#pragma unroll
    for (int round = 0; round < 24; round++) {
        // theta
        const u64 c0 = a[0] ^ a[5] ^ a[10] ^ a[15] ^ a[20];
        const u64 c1 = a[1] ^ a[6] ^ a[11] ^ a[16] ^ a[21];
        const u64 c2 = a[2] ^ a[7] ^ a[12] ^ a[17] ^ a[22];
        const u64 c3 = a[3] ^ a[8] ^ a[13] ^ a[18] ^ a[23];
        const u64 c4 = a[4] ^ a[9] ^ a[14] ^ a[19] ^ a[24];
        const u64 d0 = c4 ^ rotl64(c1, 1);
        const u64 d1 = c0 ^ rotl64(c2, 1);
        const u64 d2 = c1 ^ rotl64(c3, 1);
        const u64 d3 = c2 ^ rotl64(c4, 1);
        const u64 d4 = c3 ^ rotl64(c0, 1);

        // rho and pi: lane (x, y) moves to (y, 2x + 3y) and is rotated.
        u64 b[25];
        b[0] = a[0] ^ d0;
        b[10] = rotl64(a[1] ^ d1, 1);
        b[20] = rotl64(a[2] ^ d2, 62);
        b[5] = rotl64(a[3] ^ d3, 28);
        b[15] = rotl64(a[4] ^ d4, 27);
        b[16] = rotl64(a[5] ^ d0, 36);
        b[1] = rotl64(a[6] ^ d1, 44);
        b[11] = rotl64(a[7] ^ d2, 6);
        b[21] = rotl64(a[8] ^ d3, 55);
        b[6] = rotl64(a[9] ^ d4, 20);
        b[7] = rotl64(a[10] ^ d0, 3);
        b[17] = rotl64(a[11] ^ d1, 10);
        b[2] = rotl64(a[12] ^ d2, 43);
        b[12] = rotl64(a[13] ^ d3, 25);
        b[22] = rotl64(a[14] ^ d4, 39);
        b[23] = rotl64(a[15] ^ d0, 41);
        b[8] = rotl64(a[16] ^ d1, 45);
        b[18] = rotl64(a[17] ^ d2, 15);
        b[3] = rotl64(a[18] ^ d3, 21);
        b[13] = rotl64(a[19] ^ d4, 8);
        b[14] = rotl64(a[20] ^ d0, 18);
        b[24] = rotl64(a[21] ^ d1, 2);
        b[9] = rotl64(a[22] ^ d2, 61);
        b[19] = rotl64(a[23] ^ d3, 56);
        b[4] = rotl64(a[24] ^ d4, 14);

        // chi
#pragma unroll
        for (int y = 0; y < 25; y += 5) {
#pragma unroll
            for (int x = 0; x < 5; x++) a[y + x] = b[y + x] ^ (~b[y + (x + 1) % 5] & b[y + (x + 2) % 5]);
        }

        // iota
        a[0] ^= KECCAK_RC[round];
    }
}

// rho for the seed held in eight keystream words (the seed bytes are their
// little-endian serialisation), as four little-endian words. `domain` holds
// the three bytes hashed after the seed: k, l and SHAKE's padding byte 0x1f.
__device__ __forceinline__ void mldsa_rho(u64 rho[4], const u32 seed[8], u32 domain) {
    u64 a[25];
#pragma unroll
    for (int j = 0; j < 4; j++) a[j] = seed[2 * j] | ((u64)seed[2 * j + 1] << 32);
    a[4] = domain;
#pragma unroll
    for (int j = 5; j < 25; j++) a[j] = 0;
    a[16] = 0x8000000000000000ULL;  // final padding bit of the 136-byte block
    keccak_f1600(a);
#pragma unroll
    for (int j = 0; j < 4; j++) rho[j] = a[j];
}

#define MLDSA_SEARCHABLE 42
#define MLDSA_PARAM_WORDS 98
#define MLDSA_DOMAIN_OFFSET 13
#define MLDSA_MASK_OFFSET 14

// params (u32 words):
//   [0, 8)   ChaCha20 key       [8, 11)  ChaCha20 nonce
//   [11]     target length      [12]     ChaCha20 blocks per thread
//   [13]     k | l << 8 | 0x1f << 16 for the key type: 0x1f0708 for
//            ssh-mldsa87-p384, 0x1f0404 for ssh-mldsa44-ed25519
//   [14, 98) one 64-bit mask per target character, low word first: bit v is
//            set when the base64 digit with value v is acceptable there
//
// Thread t searches ChaCha20 blocks t * blocks_per_thread ...; each 64-byte
// block yields two seeds.

__device__ __forceinline__ u64 load_mask(const u32 *__restrict__ params, u32 k) {
    return params[MLDSA_MASK_OFFSET + 2 * k] | ((u64)params[MLDSA_MASK_OFFSET + 2 * k + 1] << 32);
}

__device__ __forceinline__ u64 bswap64(u64 x) {
    return ((u64)__byte_perm((u32)x, 0, 0x0123) << 32) | __byte_perm((u32)(x >> 32), 0, 0x0123);
}

// Base64 digit i of rho: its bits 6i .. 6i+5, most significant first. w holds
// rho as four big-endian words.
__device__ __forceinline__ u32 rho_digit(const u64 w[4], u32 i) {
    const u32 bit = 6 * i, word = bit >> 6, off = bit & 63;
    u64 v = w[word] << off;
    if (off > 58) v |= w[word + 1] >> (64 - off);  // the digit straddles two words
    return (u32)(v >> 58);
}

// Bit p of the result is set when digit p is in the set `mask`.
__device__ __forceinline__ u64 digit_hits(const u64 w[4], u64 mask) {
    u64 hits = 0;
#pragma unroll
    for (u32 i = 0; i < MLDSA_SEARCHABLE; i++) hits |= ((mask >> rho_digit(w, i)) & 1) << i;
    return hits;
}

// The first two target characters are tested at all positions at once; the
// few positions that survive are then checked in full.
__device__ __forceinline__ bool rho_matches(const u64 w[4], const u32 *__restrict__ params, u32 len, u64 mask0,
                                            u64 mask1, u64 valid) {
    u64 candidates = digit_hits(w, mask0) & valid;
    if (len > 1) candidates &= digit_hits(w, mask1) >> 1;
    while (candidates) {
        const u32 pos = __ffsll((long long)candidates) - 1;
        candidates &= candidates - 1;
        u32 k = 2;
        while (k < len && ((load_mask(params, k) >> rho_digit(w, pos + k)) & 1)) k++;
        if (k >= len) return true;
    }
    return false;
}

// result (u32 words): [0] found flag, [1] ChaCha20 block counter of the match,
// [2] which seed of the block (0 or 1), [3, 11) rho.
// When dump_rho is non-null every rho is written out (used by the tests).
__device__ void mldsa_run(const u32 *__restrict__ params, u32 *result, u8 *dump_rho, u8 *dump_match) {
    u32 key[8], nonce[3];
#pragma unroll
    for (int i = 0; i < 8; i++) key[i] = params[i];
#pragma unroll
    for (int i = 0; i < 3; i++) nonce[i] = params[8 + i];
    const u32 len = max(1u, min(params[11], (u32)MLDSA_SEARCHABLE));
    const u32 blocks = params[12];
    const u32 domain = params[MLDSA_DOMAIN_OFFSET];
    const u64 mask0 = load_mask(params, 0);
    const u64 mask1 = load_mask(params, 1);
    const u64 valid = (1ULL << (MLDSA_SEARCHABLE + 1 - len)) - 1;  // positions where the target fits
    const u32 thread = blockIdx.x * blockDim.x + threadIdx.x;
    const u32 first_block = thread * blocks;

#pragma unroll 1
    for (u32 b = 0; b < blocks; b++) {
        u32 ks[16];
        chacha20_block(ks, key, first_block + b, nonce);
#pragma unroll 1
        for (u32 half = 0; half < 2; half++) {
            u64 rho[4], w[4];
            mldsa_rho(rho, &ks[8 * half], domain);
#pragma unroll
            for (int j = 0; j < 4; j++) w[j] = bswap64(rho[j]);
            const bool hit = rho_matches(w, params, len, mask0, mask1, valid);

            if (dump_rho) {
                const u32 index = 2 * (first_block + b) + half;
                for (int i = 0; i < 32; i++) dump_rho[32 * index + i] = (u8)(rho[i >> 3] >> (8 * (i & 7)));
                dump_match[index] = hit;
            } else if (hit && atomicCAS(&result[0], 0u, 1u) == 0u) {
                result[1] = first_block + b;
                result[2] = half;
#pragma unroll
                for (int i = 0; i < 8; i++) result[3 + i] = (u32)(rho[i >> 1] >> (32 * (i & 1)));
            }
        }
    }
}

extern "C" __global__ void mldsa_search(const u32 *__restrict__ params, u32 *result) {
    mldsa_run(params, result, nullptr, nullptr);
}

extern "C" __global__ void mldsa_dump(const u32 *__restrict__ params, u8 *rhos, u8 *matches) {
    mldsa_run(params, nullptr, rhos, matches);
}
