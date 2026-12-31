// Metal version of vanity.cu for Apple GPUs: the same pipeline, kernels,
// parameter layout and result layout. It searches for post-quantum hybrid keys
// (ssh-mldsa87-p384 and ssh-mldsa44-ed25519) whose OpenSSH public key contains
// a pattern.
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
// One difference from vanity.cu is deliberate: Keccak lanes are kept
// bit-interleaved, because Apple GPUs have 32-bit integer units (see below).
//
// macOS compiles this file when the program opens the GPU, so there is no
// generated file to keep in sync.

#include <metal_stdlib>
using namespace metal;

typedef ulong u64;
typedef uint u32;
typedef uchar u8;

// ---------------------------------------------------------------------------
// ChaCha20 block function (RFC 8439): 32-bit counter, 96-bit nonce.

#define QR(a, b, c, d)                          \
    a += b; d ^= a; d = rotate(d, 16u);         \
    c += d; b ^= c; b = rotate(b, 12u);         \
    a += b; d ^= a; d = rotate(d, 8u);          \
    c += d; b ^= c; b = rotate(b, 7u);

static void chacha20_block(thread u32 *out, thread const u32 *key, u32 counter, thread const u32 *nonce) {
    const u32 s[16] = {0x61707865u, 0x3320646eu, 0x79622d32u, 0x6b206574u,
                       key[0], key[1], key[2], key[3], key[4], key[5], key[6], key[7],
                       counter, nonce[0], nonce[1], nonce[2]};
    u32 x[16];
    for (int i = 0; i < 16; i++) x[i] = s[i];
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
    for (int i = 0; i < 16; i++) out[i] = x[i] + s[i];
}

// Raw ChaCha20 keystream blocks (tests compare these with an audited crate).
kernel void chacha_blocks(constant u32 *params [[buffer(0)]],
                          constant u32 &first [[buffer(1)]],
                          constant u32 &count [[buffer(2)]],
                          device u32 *out [[buffer(3)]],
                          uint i [[thread_position_in_grid]]) {
    if (i >= count) return;
    u32 key[8], nonce[3], ks[16];
    for (int j = 0; j < 8; j++) key[j] = params[j];
    for (int j = 0; j < 3; j++) nonce[j] = params[8 + j];
    chacha20_block(ks, key, first + i, nonce);
    for (int j = 0; j < 16; j++) out[16 * i + j] = ks[j];
}

// ---------------------------------------------------------------------------
// The public seed rho, as in vanity.cu.
//
// The public key of both key types starts with the ML-DSA public seed rho, and
// FIPS 204 (Algorithm 6, line 1) defines rho as the first 32 bytes of
//   SHAKE256(seed || k || l)
// where k and l are the matrix dimensions of the parameter set: 8 and 7 for
// ML-DSA-87 (ssh-mldsa87-p384), 4 and 4 for ML-DSA-44 (ssh-mldsa44-ed25519).
// Those 34 bytes fit in one 136-byte SHAKE256 block, so rho costs one Keccak
// permutation. rho fills the first 42 base64 characters after the fixed header
// of the key line exactly, and only those characters are searched.

// Keccak works on 64-bit lanes, but Apple GPUs have 32-bit integer units, on
// which a 64-bit rotation costs several instructions. Here each lane is kept
// bit-interleaved instead (the technique of the Keccak team's reference code
// for 32-bit processors): .x holds the lane's even bits and .y its odd bits.
// Then every rotation is two 32-bit rotations, and XOR, AND and NOT work on
// the two halves as they are. On an M5 Max this made the search about 9%
// faster than with 64-bit lanes.
typedef uint2 lane;

// The round constants of vanity.cu, interleaved; a unit test checks them.
constant lane KECCAK_RC_INTERLEAVED[24] = {
    {0x00000001u, 0x00000000u}, {0x00000000u, 0x00000089u}, {0x00000000u, 0x8000008bu}, {0x00000000u, 0x80008080u},
    {0x00000001u, 0x0000008bu}, {0x00000001u, 0x00008000u}, {0x00000001u, 0x80008088u}, {0x00000001u, 0x80000082u},
    {0x00000000u, 0x0000000bu}, {0x00000000u, 0x0000000au}, {0x00000001u, 0x00008082u}, {0x00000000u, 0x00008003u},
    {0x00000001u, 0x0000808bu}, {0x00000001u, 0x8000000bu}, {0x00000001u, 0x8000008au}, {0x00000001u, 0x80000081u},
    {0x00000000u, 0x80000081u}, {0x00000000u, 0x80000008u}, {0x00000000u, 0x00000083u}, {0x00000000u, 0x80008003u},
    {0x00000001u, 0x80008088u}, {0x00000000u, 0x80000088u}, {0x00000001u, 0x00008000u}, {0x00000000u, 0x80008082u},
};

// The 64-bit rotation by n of an interleaved lane. For an odd n, the even and
// odd halves trade places.
static inline lane rotl_lane(lane v, uint n) {
    if (n & 1) return lane(rotate(v.y, (n + 1) / 2), rotate(v.x, n / 2));
    return lane(rotate(v.x, n / 2), rotate(v.y, n / 2));
}

// Bits 0, 2, ..., 30 of x, packed into the low 16 bits.
static inline u32 even_bits(u32 x) {
    x &= 0x55555555u;
    x = (x | (x >> 1)) & 0x33333333u;
    x = (x | (x >> 2)) & 0x0f0f0f0fu;
    x = (x | (x >> 4)) & 0x00ff00ffu;
    return (x | (x >> 8)) & 0x0000ffffu;
}

// The low 16 bits of x, moved to bits 0, 2, ..., 30.
static inline u32 spread_bits(u32 x) {
    x &= 0x0000ffffu;
    x = (x | (x << 8)) & 0x00ff00ffu;
    x = (x | (x << 4)) & 0x0f0f0f0fu;
    x = (x | (x << 2)) & 0x33333333u;
    return (x | (x << 1)) & 0x55555555u;
}

// The 64-bit lane with low word lo and high word hi, interleaved.
static inline lane interleave(u32 lo, u32 hi) {
    return lane(even_bits(lo) | (even_bits(hi) << 16), even_bits(lo >> 1) | (even_bits(hi >> 1) << 16));
}

static inline u64 deinterleave(lane v) {
    const u32 lo = spread_bits(v.x) | (spread_bits(v.y) << 1);
    const u32 hi = spread_bits(v.x >> 16) | (spread_bits(v.y >> 16) << 1);
    return lo | ((u64)hi << 32);
}

// Keccak-f[1600] (FIPS 202) on interleaved lanes. Lane (x, y) of the state is
// a[x + 5 * y].
static void keccak_f1600(thread lane *a) {
#pragma unroll
    for (int round = 0; round < 24; round++) {
        // theta
        const lane c0 = a[0] ^ a[5] ^ a[10] ^ a[15] ^ a[20];
        const lane c1 = a[1] ^ a[6] ^ a[11] ^ a[16] ^ a[21];
        const lane c2 = a[2] ^ a[7] ^ a[12] ^ a[17] ^ a[22];
        const lane c3 = a[3] ^ a[8] ^ a[13] ^ a[18] ^ a[23];
        const lane c4 = a[4] ^ a[9] ^ a[14] ^ a[19] ^ a[24];
        const lane d0 = c4 ^ rotl_lane(c1, 1);
        const lane d1 = c0 ^ rotl_lane(c2, 1);
        const lane d2 = c1 ^ rotl_lane(c3, 1);
        const lane d3 = c2 ^ rotl_lane(c4, 1);
        const lane d4 = c3 ^ rotl_lane(c0, 1);

        // rho and pi: lane (x, y) moves to (y, 2x + 3y) and is rotated.
        lane b[25];
        b[0] = a[0] ^ d0;
        b[10] = rotl_lane(a[1] ^ d1, 1);
        b[20] = rotl_lane(a[2] ^ d2, 62);
        b[5] = rotl_lane(a[3] ^ d3, 28);
        b[15] = rotl_lane(a[4] ^ d4, 27);
        b[16] = rotl_lane(a[5] ^ d0, 36);
        b[1] = rotl_lane(a[6] ^ d1, 44);
        b[11] = rotl_lane(a[7] ^ d2, 6);
        b[21] = rotl_lane(a[8] ^ d3, 55);
        b[6] = rotl_lane(a[9] ^ d4, 20);
        b[7] = rotl_lane(a[10] ^ d0, 3);
        b[17] = rotl_lane(a[11] ^ d1, 10);
        b[2] = rotl_lane(a[12] ^ d2, 43);
        b[12] = rotl_lane(a[13] ^ d3, 25);
        b[22] = rotl_lane(a[14] ^ d4, 39);
        b[23] = rotl_lane(a[15] ^ d0, 41);
        b[8] = rotl_lane(a[16] ^ d1, 45);
        b[18] = rotl_lane(a[17] ^ d2, 15);
        b[3] = rotl_lane(a[18] ^ d3, 21);
        b[13] = rotl_lane(a[19] ^ d4, 8);
        b[14] = rotl_lane(a[20] ^ d0, 18);
        b[24] = rotl_lane(a[21] ^ d1, 2);
        b[9] = rotl_lane(a[22] ^ d2, 61);
        b[19] = rotl_lane(a[23] ^ d3, 56);
        b[4] = rotl_lane(a[24] ^ d4, 14);

        // chi
#pragma unroll
        for (int y = 0; y < 25; y += 5) {
#pragma unroll
            for (int x = 0; x < 5; x++) a[y + x] = b[y + x] ^ (~b[y + (x + 1) % 5] & b[y + (x + 2) % 5]);
        }

        // iota
        a[0] ^= KECCAK_RC_INTERLEAVED[round];
    }
}

// rho for the seed held in eight keystream words (the seed bytes are their
// little-endian serialisation), as four little-endian words. `domain` holds
// the three bytes hashed after the seed: k, l and SHAKE's padding byte 0x1f.
static void mldsa_rho(thread u64 *rho, thread const u32 *seed, u32 domain) {
    lane a[25];
    for (int j = 0; j < 4; j++) a[j] = interleave(seed[2 * j], seed[2 * j + 1]);
    a[4] = interleave(domain, 0);
    for (int j = 5; j < 25; j++) a[j] = lane(0, 0);
    a[16] = interleave(0, 0x80000000u);  // final padding bit of the 136-byte block
    keccak_f1600(a);
    for (int j = 0; j < 4; j++) rho[j] = deinterleave(a[j]);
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

static inline u64 load_mask(constant u32 *params, u32 k) {
    return params[MLDSA_MASK_OFFSET + 2 * k] | ((u64)params[MLDSA_MASK_OFFSET + 2 * k + 1] << 32);
}

static inline u32 bswap32(u32 x) {
    return (x << 24) | ((x & 0xff00u) << 8) | ((x >> 8) & 0xff00u) | (x >> 24);
}

static inline u64 bswap64(u64 x) {
    return ((u64)bswap32((u32)x) << 32) | bswap32((u32)(x >> 32));
}

// Base64 digit i of rho: its bits 6i .. 6i+5, most significant first. w holds
// rho as four big-endian words.
static inline u32 rho_digit(thread const u64 *w, u32 i) {
    const u32 bit = 6 * i, word = bit >> 6, off = bit & 63;
    u64 v = w[word] << off;
    if (off > 58) v |= w[word + 1] >> (64 - off);  // the digit straddles two words
    return (u32)(v >> 58);
}

// Bit p of the result is set when digit p is in the set `mask`.
static inline u64 digit_hits(thread const u64 *w, u64 mask) {
    u64 hits = 0;
#pragma unroll
    for (u32 i = 0; i < MLDSA_SEARCHABLE; i++) hits |= ((mask >> rho_digit(w, i)) & 1) << i;
    return hits;
}

// The first two target characters are tested at all positions at once; the
// few positions that survive are then checked in full.
static bool rho_matches(thread const u64 *w, constant u32 *params, u32 len, u64 mask0, u64 mask1,
                        u64 valid) {
    u64 candidates = digit_hits(w, mask0) & valid;
    if (len > 1) candidates &= digit_hits(w, mask1) >> 1;
    while (candidates) {
        const u32 pos = (u32)ctz(candidates);
        candidates &= candidates - 1;
        u32 k = 2;
        while (k < len && ((load_mask(params, k) >> rho_digit(w, pos + k)) & 1)) k++;
        if (k >= len) return true;
    }
    return false;
}

// Sets the found flag if no other thread has. A weak compare-and-swap may
// fail spuriously, so retry until the flag is seen set.
static bool claim(device atomic_uint *flag) {
    uint expected = 0;
    while (!atomic_compare_exchange_weak_explicit(flag, &expected, 1u, memory_order_relaxed,
                                                  memory_order_relaxed)) {
        if (expected != 0) return false;
    }
    return true;
}

// result (u32 words): [0] found flag, [1] ChaCha20 block counter of the match,
// [2] which seed of the block (0 or 1), [3, 11) rho.
// With DUMP every rho is written out instead (used by the tests).
template <bool DUMP>
static void mldsa_run(constant u32 *params, device atomic_uint *result, device u8 *dump_rho,
                      device u8 *dump_match, u32 tid) {
    u32 key[8], nonce[3];
    for (int i = 0; i < 8; i++) key[i] = params[i];
    for (int i = 0; i < 3; i++) nonce[i] = params[8 + i];
    const u32 len = max(1u, min(params[11], (u32)MLDSA_SEARCHABLE));
    const u32 blocks = params[12];
    const u32 domain = params[MLDSA_DOMAIN_OFFSET];
    const u64 mask0 = load_mask(params, 0);
    const u64 mask1 = load_mask(params, 1);
    const u64 valid = (1UL << (MLDSA_SEARCHABLE + 1 - len)) - 1;  // positions where the target fits
    const u32 first_block = tid * blocks;

#pragma unroll 1
    for (u32 b = 0; b < blocks; b++) {
        u32 ks[16];
        chacha20_block(ks, key, first_block + b, nonce);
#pragma unroll 1
        for (u32 which = 0; which < 2; which++) {
            u64 rho[4], w[4];
            mldsa_rho(rho, &ks[8 * which], domain);
            for (int j = 0; j < 4; j++) w[j] = bswap64(rho[j]);
            const bool hit = rho_matches(w, params, len, mask0, mask1, valid);

            if (DUMP) {
                const u32 index = 2 * (first_block + b) + which;
                for (int i = 0; i < 32; i++) dump_rho[32 * index + i] = (u8)(rho[i >> 3] >> (8 * (i & 7)));
                dump_match[index] = hit;
            } else if (hit && claim(&result[0])) {
                atomic_store_explicit(&result[1], first_block + b, memory_order_relaxed);
                atomic_store_explicit(&result[2], which, memory_order_relaxed);
                for (int i = 0; i < 8; i++) {
                    atomic_store_explicit(&result[3 + i], (u32)(rho[i >> 1] >> (32 * (i & 1))),
                                          memory_order_relaxed);
                }
            }
        }
    }
}

kernel void mldsa_search(constant u32 *params [[buffer(0)]],
                         device atomic_uint *result [[buffer(1)]],
                         uint tid [[thread_position_in_grid]]) {
    mldsa_run<false>(params, result, nullptr, nullptr, tid);
}

kernel void mldsa_dump(constant u32 *params [[buffer(0)]],
                       device u8 *rhos [[buffer(1)]],
                       device u8 *matches [[buffer(2)]],
                       uint tid [[thread_position_in_grid]]) {
    mldsa_run<true>(params, nullptr, rhos, matches, tid);
}
