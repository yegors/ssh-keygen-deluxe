// Metal version of vanity.cu for Apple GPUs: the same pipelines, kernels,
// parameter layouts and result layouts. Two searches live here: the one for
// Ed25519 keys, described next, and the one for ssh-mldsa44-ed25519 keys at
// the end of the file.
//
// Pipeline per Ed25519 candidate, matching RFC 8032 key generation exactly:
//   seed  = 32 bytes of ChaCha20 keystream (key from the host's OS CSPRNG)
//   h     = SHA-512(seed);  a = clamp(h[0..32])
//   A     = a * B           (fixed-base multiplication, signed 20-bit windows)
//   pub   = encode(A)       (y with the sign of x in the top bit)
// and the OpenSSH base64 text of pub is searched for the pattern.
//
// The GPU never decides what gets saved. It reports the ChaCha20 block of a
// match; the host recomputes that seed with an audited ChaCha20, derives the
// key with ed25519-dalek and checks the match itself.
//
// Side-channel note: the table lookups below are indexed by secret scalar
// bytes. That is fine on a machine you control, but unlike the CPU path it is
// not constant-time against another process sharing the GPU.
//
// Two differences from vanity.cu are deliberate:
// - The Ed25519 table uses 20-bit windows instead of 8-bit ones, so each key
//   needs 12 point additions instead of 32. The table grows from 1 MB to about
//   820 MB, which Apple's unified memory absorbs; the search is about 1.9
//   times as fast as with the CUDA layout.
// - The ML-DSA search keeps Keccak lanes bit-interleaved, because Apple GPUs
//   have 32-bit integer units (see the end of the file).
//
// macOS compiles this file when the program opens the GPU, so there is no
// generated file to keep in sync.

#include <metal_stdlib>
using namespace metal;

typedef ulong u64;
typedef uint u32;
typedef uchar u8;

// ---------------------------------------------------------------------------
// Field arithmetic mod p = 2^255 - 19, five 51-bit limbs.
// Every function returns limbs below 2^52 given inputs below 2^52.

struct fe {
    u64 v[5];
};

#define MASK51 0x7ffffffffffffUL

// Constants produced and checked by consts.py, as in vanity.cu. A unit test
// makes sure that both kernels use the same values.
constant fe FE_D2 = {{0x69b9426b2f159UL, 0x35050762add7aUL, 0x3cf44c0038052UL, 0x6738cc7407977UL, 0x2406d9dc56dffUL}};
constant fe FE_BX = {{0x62d608f25d51aUL, 0x412a4b4f6592aUL, 0x75b7171a4b31dUL, 0x1ff60527118feUL, 0x216936d3cd6e5UL}};
constant fe FE_BY = {{0x6666666666658UL, 0x4ccccccccccccUL, 0x1999999999999UL, 0x3333333333333UL, 0x6666666666666UL}};

static inline void fe_0(thread fe &r) {
    r.v[0] = r.v[1] = r.v[2] = r.v[3] = r.v[4] = 0;
}

static inline void fe_1(thread fe &r) {
    r.v[0] = 1;
    r.v[1] = r.v[2] = r.v[3] = r.v[4] = 0;
}

static inline void fe_carry(thread fe &r) {
    u64 c;
    c = r.v[0] >> 51; r.v[0] &= MASK51; r.v[1] += c;
    c = r.v[1] >> 51; r.v[1] &= MASK51; r.v[2] += c;
    c = r.v[2] >> 51; r.v[2] &= MASK51; r.v[3] += c;
    c = r.v[3] >> 51; r.v[3] &= MASK51; r.v[4] += c;
    c = r.v[4] >> 51; r.v[4] &= MASK51; r.v[0] += c * 19;
}

static inline void fe_add(thread fe &r, thread const fe &a, thread const fe &b) {
    for (int i = 0; i < 5; i++) r.v[i] = a.v[i] + b.v[i];
    fe_carry(r);
}

// r = a - b, computed as a + 4p - b so that no limb underflows.
static inline void fe_sub(thread fe &r, thread const fe &a, thread const fe &b) {
    r.v[0] = a.v[0] + 0x1fffffffffffb4UL - b.v[0];
    r.v[1] = a.v[1] + 0x1ffffffffffffcUL - b.v[1];
    r.v[2] = a.v[2] + 0x1ffffffffffffcUL - b.v[2];
    r.v[3] = a.v[3] + 0x1ffffffffffffcUL - b.v[3];
    r.v[4] = a.v[4] + 0x1ffffffffffffcUL - b.v[4];
    fe_carry(r);
}

struct u128 {
    u64 lo, hi;
};

static inline void mul_wide(thread u128 &r, u64 a, u64 b) {
    r.lo = a * b;
    r.hi = mulhi(a, b);
}

// r += a * b
static inline void mac(thread u128 &r, u64 a, u64 b) {
    const u64 lo = a * b;
    const u64 hi = mulhi(a, b);
    r.lo += lo;
    r.hi += hi + (r.lo < lo ? 1 : 0);
}

// r += c
static inline void add_small(thread u128 &r, u64 c) {
    r.lo += c;
    r.hi += r.lo < c ? 1 : 0;
}

static inline u64 shr51(thread const u128 &r) {
    return (r.lo >> 51) | (r.hi << 13);
}

static void fe_mul(thread fe &h, thread const fe &f, thread const fe &g) {
    const u64 f0 = f.v[0], f1 = f.v[1], f2 = f.v[2], f3 = f.v[3], f4 = f.v[4];
    const u64 g0 = g.v[0], g1 = g.v[1], g2 = g.v[2], g3 = g.v[3], g4 = g.v[4];
    const u64 g1_19 = 19 * g1, g2_19 = 19 * g2, g3_19 = 19 * g3, g4_19 = 19 * g4;

    u128 r0, r1, r2, r3, r4;
    mul_wide(r0, f0, g0); mac(r0, f1, g4_19); mac(r0, f2, g3_19); mac(r0, f3, g2_19); mac(r0, f4, g1_19);
    mul_wide(r1, f0, g1); mac(r1, f1, g0);    mac(r1, f2, g4_19); mac(r1, f3, g3_19); mac(r1, f4, g2_19);
    mul_wide(r2, f0, g2); mac(r2, f1, g1);    mac(r2, f2, g0);    mac(r2, f3, g4_19); mac(r2, f4, g3_19);
    mul_wide(r3, f0, g3); mac(r3, f1, g2);    mac(r3, f2, g1);    mac(r3, f3, g0);    mac(r3, f4, g4_19);
    mul_wide(r4, f0, g4); mac(r4, f1, g3);    mac(r4, f2, g2);    mac(r4, f3, g1);    mac(r4, f4, g0);

    u64 c;
    const u64 h0 = r0.lo & MASK51; c = shr51(r0); add_small(r1, c);
    const u64 h1 = r1.lo & MASK51; c = shr51(r1); add_small(r2, c);
    const u64 h2 = r2.lo & MASK51; c = shr51(r2); add_small(r3, c);
    const u64 h3 = r3.lo & MASK51; c = shr51(r3); add_small(r4, c);
    const u64 h4 = r4.lo & MASK51; c = shr51(r4);
    u64 t0 = h0 + c * 19;
    h.v[0] = t0 & MASK51;
    h.v[1] = h1 + (t0 >> 51);
    h.v[2] = h2;
    h.v[3] = h3;
    h.v[4] = h4;
}

static void fe_sq(thread fe &h, thread const fe &f) {
    const u64 f0 = f.v[0], f1 = f.v[1], f2 = f.v[2], f3 = f.v[3], f4 = f.v[4];
    const u64 f0_2 = 2 * f0, f1_2 = 2 * f1;
    const u64 f1_38 = 38 * f1, f2_38 = 38 * f2, f3_38 = 38 * f3;
    const u64 f3_19 = 19 * f3, f4_19 = 19 * f4;

    u128 r0, r1, r2, r3, r4;
    mul_wide(r0, f0, f0);   mac(r0, f1_38, f4); mac(r0, f2_38, f3);
    mul_wide(r1, f0_2, f1); mac(r1, f2_38, f4); mac(r1, f3_19, f3);
    mul_wide(r2, f0_2, f2); mac(r2, f1, f1);    mac(r2, f3_38, f4);
    mul_wide(r3, f0_2, f3); mac(r3, f1_2, f2);  mac(r3, f4_19, f4);
    mul_wide(r4, f0_2, f4); mac(r4, f1_2, f3);  mac(r4, f2, f2);

    u64 c;
    const u64 h0 = r0.lo & MASK51; c = shr51(r0); add_small(r1, c);
    const u64 h1 = r1.lo & MASK51; c = shr51(r1); add_small(r2, c);
    const u64 h2 = r2.lo & MASK51; c = shr51(r2); add_small(r3, c);
    const u64 h3 = r3.lo & MASK51; c = shr51(r3); add_small(r4, c);
    const u64 h4 = r4.lo & MASK51; c = shr51(r4);
    u64 t0 = h0 + c * 19;
    h.v[0] = t0 & MASK51;
    h.v[1] = h1 + (t0 >> 51);
    h.v[2] = h2;
    h.v[3] = h3;
    h.v[4] = h4;
}

static void fe_sqn(thread fe &h, thread const fe &f, int n) {
    fe_sq(h, f);
    for (int i = 1; i < n; i++) fe_sq(h, h);
}

// z^(p-2) = z^(2^255 - 21)
static void fe_invert(thread fe &out, thread const fe &z) {
    fe t0, t1, t2, t3;
    fe_sq(t0, z);              // z^2
    fe_sqn(t1, t0, 2);         // z^8
    fe_mul(t1, z, t1);         // z^9
    fe_mul(t0, t0, t1);        // z^11
    fe_sq(t2, t0);             // z^22
    fe_mul(t1, t1, t2);        // z^(2^5 - 1)
    fe_sqn(t2, t1, 5);
    fe_mul(t1, t2, t1);        // z^(2^10 - 1)
    fe_sqn(t2, t1, 10);
    fe_mul(t2, t2, t1);        // z^(2^20 - 1)
    fe_sqn(t3, t2, 20);
    fe_mul(t2, t3, t2);        // z^(2^40 - 1)
    fe_sqn(t2, t2, 10);
    fe_mul(t1, t2, t1);        // z^(2^50 - 1)
    fe_sqn(t2, t1, 50);
    fe_mul(t2, t2, t1);        // z^(2^100 - 1)
    fe_sqn(t3, t2, 100);
    fe_mul(t2, t3, t2);        // z^(2^200 - 1)
    fe_sqn(t2, t2, 50);
    fe_mul(t1, t2, t1);        // z^(2^250 - 1)
    fe_sqn(t1, t1, 5);         // z^(2^255 - 32)
    fe_mul(out, t1, t0);       // z^(2^255 - 21)
}

// Canonical little-endian encoding, as four 64-bit words.
static void fe_tobytes(thread u64 *w, thread const fe &a) {
    fe t = a;
    fe_carry(t);
    fe_carry(t);
    // q = 1 exactly when t >= p.
    u64 q = (t.v[0] + 19) >> 51;
    q = (t.v[1] + q) >> 51;
    q = (t.v[2] + q) >> 51;
    q = (t.v[3] + q) >> 51;
    q = (t.v[4] + q) >> 51;
    t.v[0] += 19 * q;
    u64 c;
    c = t.v[0] >> 51; t.v[0] &= MASK51; t.v[1] += c;
    c = t.v[1] >> 51; t.v[1] &= MASK51; t.v[2] += c;
    c = t.v[2] >> 51; t.v[2] &= MASK51; t.v[3] += c;
    c = t.v[3] >> 51; t.v[3] &= MASK51; t.v[4] += c;
    t.v[4] &= MASK51;
    w[0] = t.v[0] | (t.v[1] << 51);
    w[1] = (t.v[1] >> 13) | (t.v[2] << 38);
    w[2] = (t.v[2] >> 26) | (t.v[3] << 25);
    w[3] = (t.v[3] >> 39) | (t.v[4] << 12);
}

// ---------------------------------------------------------------------------
// Edwards curve -x^2 + y^2 = 1 + d x^2 y^2.

struct ge_p3 {  // extended coordinates: x = X/Z, y = Y/Z, x*y = T/Z
    fe X, Y, Z, T;
};

struct ge_niels {  // affine precomputed point
    fe ypx, ymx, xy2d;
};

static inline void ge_identity(thread ge_p3 &r) {
    fe_0(r.X);
    fe_1(r.Y);
    fe_1(r.Z);
    fe_0(r.T);
}

// Shared tail of the complete addition formula (Hisil-Wong-Carter-Dawson).
static inline void ge_finish(thread ge_p3 &r, thread const fe &A, thread const fe &B,
                             thread const fe &C, thread const fe &D) {
    fe E, F, G, H;
    fe_sub(E, B, A);
    fe_sub(F, D, C);
    fe_add(G, D, C);
    fe_add(H, B, A);
    fe_mul(r.X, E, F);
    fe_mul(r.Y, G, H);
    fe_mul(r.T, E, H);
    fe_mul(r.Z, F, G);
}

// r = p + q for an affine precomputed q. Complete: no exceptional cases.
static void ge_madd(thread ge_p3 &r, thread const ge_p3 &p, thread const ge_niels &q) {
    fe A, B, C, D;
    fe_sub(A, p.Y, p.X);
    fe_mul(A, A, q.ymx);
    fe_add(B, p.Y, p.X);
    fe_mul(B, B, q.ypx);
    fe_mul(C, p.T, q.xy2d);
    fe_add(D, p.Z, p.Z);
    ge_finish(r, A, B, C, D);
}

// r = p + q for two points in extended coordinates (table setup only).
static void ge_add(thread ge_p3 &r, thread const ge_p3 &p, thread const ge_p3 &q) {
    const fe d2 = FE_D2;
    fe A, B, C, D, t;
    fe_sub(A, p.Y, p.X);
    fe_sub(t, q.Y, q.X);
    fe_mul(A, A, t);
    fe_add(B, p.Y, p.X);
    fe_add(t, q.Y, q.X);
    fe_mul(B, B, t);
    fe_mul(C, p.T, q.T);
    fe_mul(C, C, d2);
    fe_mul(D, p.Z, q.Z);
    fe_add(D, D, D);
    ge_finish(r, A, B, C, D);
}

// The scalar is written as 13 signed 20-bit digits, a = sum d_i 2^(20 i)
// with d_i in [-2^19, 2^19]. The table holds j * 2^(20 i) * B for window i
// in [0, 13) and j in [0, 2^19]; a negative digit uses the negated entry,
// which costs almost nothing, so the table needs only half the entries.
#define WINDOW_BITS 20
#define WINDOWS ((255 + WINDOW_BITS - 1) / WINDOW_BITS)
#define WINDOW_ENTRIES ((1 << (WINDOW_BITS - 1)) + 1)
#define TABLE_CHUNK 128

static_assert(sizeof(ge_niels) == 120, "gpu/metal.rs sizes the table for 120-byte entries");
static_assert(255 - WINDOW_BITS * (WINDOWS - 1) < WINDOW_BITS, "the top digit must not carry out");
static_assert(WINDOW_BITS + 7 <= 32, "signed_digit reads a digit with one 32-bit load");

static void ge_store_niels(device ge_niels *out, thread const ge_p3 &p) {
    const fe d2 = FE_D2;
    fe zi, x, y;
    fe_invert(zi, p.Z);
    fe_mul(x, p.X, zi);
    fe_mul(y, p.Y, zi);
    ge_niels n;
    fe_add(n.ypx, y, x);
    fe_sub(n.ymx, y, x);
    fe_mul(n.xy2d, x, y);
    fe_mul(n.xy2d, n.xy2d, d2);
    *out = n;
}

// Fills one window of the table. Each thread computes TABLE_CHUNK
// consecutive entries, starting with one scalar multiplication and then
// adding the window's base point.
kernel void build_table(device ge_niels *table [[buffer(0)]],
                        constant u32 &window [[buffer(1)]],
                        uint chunk [[thread_position_in_grid]]) {
    const uint first = chunk * TABLE_CHUNK;
    if (window >= WINDOWS || first >= WINDOW_ENTRIES) return;

    ge_p3 base;  // 2^(20 window) * B
    base.X = FE_BX;
    base.Y = FE_BY;
    fe_1(base.Z);
    fe_mul(base.T, base.X, base.Y);
    for (uint k = 0; k < WINDOW_BITS * window; k++) ge_add(base, base, base);

    ge_p3 acc, addend = base;
    ge_identity(acc);
    for (uint m = first; m != 0; m >>= 1) {
        if (m & 1) ge_add(acc, acc, addend);
        ge_add(addend, addend, addend);
    }
    const uint end = min(first + TABLE_CHUNK, (uint)WINDOW_ENTRIES);
    for (uint j = first; j < end; j++) {
        ge_store_niels(&table[window * WINDOW_ENTRIES + j], acc);
        ge_add(acc, acc, base);
    }
}

// Digit i of the scalar: its 20 bits plus the carry from digit i - 1, moved
// into [-2^19, 2^19]. Reads up to 3 bytes past the scalar, so `a` is padded
// to 36 bytes. The scalar is below 2^255, so the top digit never carries out.
static int signed_digit(thread const u8 *a, int i, thread int &carry) {
    const int bit = WINDOW_BITS * i, byte = bit >> 3;
    const uint raw = a[byte] | (a[byte + 1] << 8) | (a[byte + 2] << 16) | ((uint)a[byte + 3] << 24);
    const int v = (int)((raw >> (bit & 7)) & ((1u << WINDOW_BITS) - 1)) + carry;
    carry = v > (1 << (WINDOW_BITS - 1)) ? 1 : 0;
    return v - (carry << WINDOW_BITS);
}

// d * 2^(20 i) * B from row i of the table. Negating (x, y) gives (-x, y),
// which swaps y+x with y-x and negates 2dxy.
static ge_niels table_point(device const ge_niels *table, int i, int d) {
    const ge_niels e = table[i * WINDOW_ENTRIES + abs(d)];
    if (d >= 0) return e;
    ge_niels n;
    fe zero;
    fe_0(zero);
    n.ypx = e.ymx;
    n.ymx = e.ypx;
    fe_sub(n.xy2d, zero, e.xy2d);
    return n;
}

// The affine point q in extended coordinates with Z = 4: X = 2 * 2x = 4x,
// Y = 4y, T = (2x)(2y) = 4xy, where 2x = (y+x) - (y-x) and 2y = (y+x) + (y-x).
// One multiplication instead of a full addition to the identity.
static void ge_from_niels(thread ge_p3 &r, thread const ge_niels &q) {
    fe twice_x, twice_y;
    fe_sub(twice_x, q.ypx, q.ymx);
    fe_add(twice_y, q.ypx, q.ymx);
    fe_add(r.X, twice_x, twice_x);
    fe_add(r.Y, twice_y, twice_y);
    fe_mul(r.T, twice_x, twice_y);
    fe_0(r.Z);
    r.Z.v[0] = 4;
}

static void scalarmult_base(thread ge_p3 &r, thread const u8 *a, device const ge_niels *table) {
    int carry = 0;
    const ge_niels first = table_point(table, 0, signed_digit(a, 0, carry));
    ge_from_niels(r, first);
#pragma unroll 1
    for (int i = 1; i < WINDOWS; i++) {
        const ge_niels q = table_point(table, i, signed_digit(a, i, carry));
        ge_madd(r, r, q);
    }
}

// ---------------------------------------------------------------------------
// SHA-512 of a single 32-byte message.

constant u64 SHA512_K[80] = {
    0x428a2f98d728ae22UL, 0x7137449123ef65cdUL, 0xb5c0fbcfec4d3b2fUL, 0xe9b5dba58189dbbcUL,
    0x3956c25bf348b538UL, 0x59f111f1b605d019UL, 0x923f82a4af194f9bUL, 0xab1c5ed5da6d8118UL,
    0xd807aa98a3030242UL, 0x12835b0145706fbeUL, 0x243185be4ee4b28cUL, 0x550c7dc3d5ffb4e2UL,
    0x72be5d74f27b896fUL, 0x80deb1fe3b1696b1UL, 0x9bdc06a725c71235UL, 0xc19bf174cf692694UL,
    0xe49b69c19ef14ad2UL, 0xefbe4786384f25e3UL, 0x0fc19dc68b8cd5b5UL, 0x240ca1cc77ac9c65UL,
    0x2de92c6f592b0275UL, 0x4a7484aa6ea6e483UL, 0x5cb0a9dcbd41fbd4UL, 0x76f988da831153b5UL,
    0x983e5152ee66dfabUL, 0xa831c66d2db43210UL, 0xb00327c898fb213fUL, 0xbf597fc7beef0ee4UL,
    0xc6e00bf33da88fc2UL, 0xd5a79147930aa725UL, 0x06ca6351e003826fUL, 0x142929670a0e6e70UL,
    0x27b70a8546d22ffcUL, 0x2e1b21385c26c926UL, 0x4d2c6dfc5ac42aedUL, 0x53380d139d95b3dfUL,
    0x650a73548baf63deUL, 0x766a0abb3c77b2a8UL, 0x81c2c92e47edaee6UL, 0x92722c851482353bUL,
    0xa2bfe8a14cf10364UL, 0xa81a664bbc423001UL, 0xc24b8b70d0f89791UL, 0xc76c51a30654be30UL,
    0xd192e819d6ef5218UL, 0xd69906245565a910UL, 0xf40e35855771202aUL, 0x106aa07032bbd1b8UL,
    0x19a4c116b8d2d0c8UL, 0x1e376c085141ab53UL, 0x2748774cdf8eeb99UL, 0x34b0bcb5e19b48a8UL,
    0x391c0cb3c5c95a63UL, 0x4ed8aa4ae3418acbUL, 0x5b9cca4f7763e373UL, 0x682e6ff3d6b2b8a3UL,
    0x748f82ee5defb2fcUL, 0x78a5636f43172f60UL, 0x84c87814a1f0ab72UL, 0x8cc702081a6439ecUL,
    0x90befffa23631e28UL, 0xa4506cebde82bde9UL, 0xbef9a3f7b2c67915UL, 0xc67178f2e372532bUL,
    0xca273eceea26619cUL, 0xd186b8c721c0c207UL, 0xeada7dd6cde0eb1eUL, 0xf57d4f7fee6ed178UL,
    0x06f067aa72176fbaUL, 0x0a637dc5a2c898a6UL, 0x113f9804bef90daeUL, 0x1b710b35131c471bUL,
    0x28db77f523047d84UL, 0x32caab7b40c72493UL, 0x3c9ebe0a15c9bebcUL, 0x431d67c49c100d4cUL,
    0x4cc5d4becb3e42b6UL, 0x597f299cfc657e2aUL, 0x5fcb6fab3ad6faecUL, 0x6c44198c4a475817UL,
};

static inline u64 rotr64(u64 x, uint n) {
    return (x >> n) | (x << (64 - n));
}

// m holds the message as four big-endian words; out receives the first half
// of the digest (the part Ed25519 turns into the secret scalar).
static void sha512_32(thread u64 *out, thread const u64 *m) {
    u64 w[16];
    w[0] = m[0]; w[1] = m[1]; w[2] = m[2]; w[3] = m[3];
    w[4] = 0x8000000000000000UL;
    for (int i = 5; i < 15; i++) w[i] = 0;
    w[15] = 256;  // message length in bits

    const u64 iv[8] = {0x6a09e667f3bcc908UL, 0xbb67ae8584caa73bUL, 0x3c6ef372fe94f82bUL, 0xa54ff53a5f1d36f1UL,
                       0x510e527fade682d1UL, 0x9b05688c2b3e6c1fUL, 0x1f83d9abfb41bd6bUL, 0x5be0cd19137e2179UL};
    u64 a = iv[0], b = iv[1], c = iv[2], d = iv[3], e = iv[4], f = iv[5], g = iv[6], h = iv[7];

#pragma unroll
    for (int i = 0; i < 80; i++) {
        if (i >= 16) {
            const u64 w15 = w[(i - 15) & 15], w2 = w[(i - 2) & 15];
            const u64 s0 = rotr64(w15, 1) ^ rotr64(w15, 8) ^ (w15 >> 7);
            const u64 s1 = rotr64(w2, 19) ^ rotr64(w2, 61) ^ (w2 >> 6);
            w[i & 15] += s0 + w[(i - 7) & 15] + s1;
        }
        const u64 S1 = rotr64(e, 14) ^ rotr64(e, 18) ^ rotr64(e, 41);
        const u64 ch = (e & f) ^ (~e & g);
        const u64 t1 = h + S1 + ch + SHA512_K[i] + w[i & 15];
        const u64 S0 = rotr64(a, 28) ^ rotr64(a, 34) ^ rotr64(a, 39);
        const u64 mj = (a & b) ^ (a & c) ^ (b & c);
        const u64 t2 = S0 + mj;
        h = g; g = f; f = e; e = d + t1;
        d = c; c = b; b = a; a = t1 + t2;
    }
    out[0] = iv[0] + a;
    out[1] = iv[1] + b;
    out[2] = iv[2] + c;
    out[3] = iv[3] + d;
}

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

// ---------------------------------------------------------------------------
// Key derivation and pattern matching.

static inline u32 bswap32(u32 x) {
    return (x << 24) | ((x & 0xff00u) << 8) | ((x >> 8) & 0xff00u) | (x >> 24);
}

// Seed bytes are the little-endian serialisation of eight keystream words.
// Returns the clamped secret scalar as bytes.
static void seed_to_scalar(thread u8 *a, thread const u32 *seed) {
    u64 m[4], h[4];
    for (int j = 0; j < 4; j++)
        m[j] = ((u64)bswap32(seed[2 * j]) << 32) | bswap32(seed[2 * j + 1]);
    sha512_32(h, m);
    for (int k = 0; k < 32; k++) a[k] = (u8)(h[k >> 3] >> (56 - 8 * (k & 7)));
    a[0] &= 248;
    a[31] &= 127;
    a[31] |= 64;
}

// Public key bytes from projective X, Y and 1/Z.
static void encode_point(thread u8 *pub, thread const fe &X, thread const fe &Y, thread const fe &zinv) {
    fe x, y;
    u64 xw[4], yw[4];
    fe_mul(x, X, zinv);
    fe_mul(y, Y, zinv);
    fe_tobytes(xw, x);
    fe_tobytes(yw, y);
    yw[3] |= (xw[0] & 1) << 63;
    for (int k = 0; k < 32; k++) pub[k] = (u8)(yw[k >> 3] >> (8 * (k & 7)));
}

static inline u8 b64char(u32 v) {
    if (v < 26) return 'A' + v;
    if (v < 52) return 'a' + (v - 26);
    if (v < 62) return '0' + (v - 52);
    return v == 62 ? '+' : '/';
}

#define SEARCHABLE 43
#define MAX_NEEDLE 43

// Base64 of [0x20, pub] is 44 characters; the first is always 'I', the other
// 43 are the part of the OpenSSH key line that depends on the key.
static void key_text(thread u8 *text, thread const u8 *pub, bool fold) {
    u8 in[33];
    in[0] = 0x20;
    for (int k = 0; k < 32; k++) in[k + 1] = pub[k];
    u8 out[44];
    for (int g = 0; g < 11; g++) {
        const u32 b0 = in[3 * g], b1 = in[3 * g + 1], b2 = in[3 * g + 2];
        out[4 * g] = b64char(b0 >> 2);
        out[4 * g + 1] = b64char(((b0 & 3) << 4) | (b1 >> 4));
        out[4 * g + 2] = b64char(((b1 & 15) << 2) | (b2 >> 6));
        out[4 * g + 3] = b64char(b2 & 63);
    }
    for (int k = 0; k < SEARCHABLE; k++) {
        u8 ch = out[k + 1];
        if (fold && ch >= 'A' && ch <= 'Z') ch += 'a' - 'A';
        text[k] = ch;
    }
}

static bool text_contains(thread const u8 *text, thread const u8 *needle, u32 len) {
    for (u32 pos = 0; pos + len <= SEARCHABLE; pos++) {
        u32 k = 0;
        while (k < len && text[pos + k] == needle[k]) k++;
        if (k == len) return true;
    }
    return false;
}

// ---------------------------------------------------------------------------
// Search kernels.
//
// params (u32 words):
//   [0, 8)   ChaCha20 key       [8, 11)  ChaCha20 nonce
//   [11]     needle length      [12]     1 = case-insensitive
//   [13, 24) needle bytes, packed little-endian
//
// Thread t derives KEYS_PER_THREAD keys from ChaCha20 blocks
// t * (KEYS_PER_THREAD / 2) ... ; each 64-byte block yields two seeds.

#define KEYS_PER_THREAD 32
#define BLOCKS_PER_THREAD (KEYS_PER_THREAD / 2)
#define PARAM_WORDS 24

struct SearchState {
    u32 key[8];
    u32 nonce[3];
    u32 len;
    bool fold;
    u8 needle[MAX_NEEDLE + 1];
};

static void load_params(thread SearchState &st, constant u32 *params) {
    for (int i = 0; i < 8; i++) st.key[i] = params[i];
    for (int i = 0; i < 3; i++) st.nonce[i] = params[8 + i];
    st.len = min(params[11], (u32)MAX_NEEDLE);
    st.fold = params[12] != 0;
    for (int i = 0; i < MAX_NEEDLE + 1; i++) st.needle[i] = (u8)(params[13 + i / 4] >> (8 * (i % 4)));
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
// [2] which seed of the block (0 or 1), [3, 11) public key bytes.
// With DUMP every key is written out instead (used by the tests).
template <bool DUMP>
static void run_batch(device const ge_niels *table, constant u32 *params, device atomic_uint *result,
                      device u8 *dump_pub, device u8 *dump_match, u32 tid) {
    SearchState st;
    load_params(st, params);
    const u32 first_block = tid * BLOCKS_PER_THREAD;

    fe X[KEYS_PER_THREAD], Y[KEYS_PER_THREAD], Z[KEYS_PER_THREAD], prefix[KEYS_PER_THREAD];

#pragma unroll 1
    for (int b = 0; b < BLOCKS_PER_THREAD; b++) {
        u32 ks[16];
        chacha20_block(ks, st.key, first_block + b, st.nonce);
#pragma unroll 1
        for (int which = 0; which < 2; which++) {
            u8 a[36] = {0};  // the scalar, padded for signed_digit
            seed_to_scalar(a, &ks[8 * which]);
            ge_p3 P;
            scalarmult_base(P, a, table);
            const int k = 2 * b + which;
            X[k] = P.X;
            Y[k] = P.Y;
            Z[k] = P.Z;
        }
    }

    // One inversion for the whole batch (Montgomery's trick).
    prefix[0] = Z[0];
#pragma unroll 1
    for (int k = 1; k < KEYS_PER_THREAD; k++) fe_mul(prefix[k], prefix[k - 1], Z[k]);
    fe inv;
    fe_invert(inv, prefix[KEYS_PER_THREAD - 1]);

#pragma unroll 1
    for (int k = KEYS_PER_THREAD - 1; k >= 0; k--) {
        fe zinv;
        if (k > 0) {
            fe_mul(zinv, inv, prefix[k - 1]);
            fe_mul(inv, inv, Z[k]);
        } else {
            zinv = inv;
        }
        u8 pub[32];
        encode_point(pub, X[k], Y[k], zinv);
        u8 text[SEARCHABLE];
        key_text(text, pub, st.fold);
        const bool hit = text_contains(text, st.needle, st.len);

        if (DUMP) {
            const u32 index = tid * KEYS_PER_THREAD + k;
            for (int i = 0; i < 32; i++) dump_pub[32 * index + i] = pub[i];
            dump_match[index] = hit;
        } else if (hit && claim(&result[0])) {
            atomic_store_explicit(&result[1], first_block + k / 2, memory_order_relaxed);
            atomic_store_explicit(&result[2], (u32)(k % 2), memory_order_relaxed);
            for (int i = 0; i < 8; i++) {
                const u32 word = pub[4 * i] | (pub[4 * i + 1] << 8) | (pub[4 * i + 2] << 16) | ((u32)pub[4 * i + 3] << 24);
                atomic_store_explicit(&result[3 + i], word, memory_order_relaxed);
            }
        }
    }
}

kernel void search(device const ge_niels *table [[buffer(0)]],
                   constant u32 *params [[buffer(1)]],
                   device atomic_uint *result [[buffer(2)]],
                   uint tid [[thread_position_in_grid]]) {
    run_batch<false>(table, params, result, nullptr, nullptr, tid);
}

kernel void search_dump(device const ge_niels *table [[buffer(0)]],
                        constant u32 *params [[buffer(1)]],
                        device u8 *pubs [[buffer(2)]],
                        device u8 *matches [[buffer(3)]],
                        uint tid [[thread_position_in_grid]]) {
    run_batch<true>(table, params, nullptr, pubs, matches, tid);
}

// Derive public keys for caller-supplied seeds (startup self-test and tests).
kernel void derive(device const ge_niels *table [[buffer(0)]],
                   device const u8 *seeds [[buffer(1)]],
                   device u8 *pubs [[buffer(2)]],
                   constant u32 &n [[buffer(3)]],
                   uint i [[thread_position_in_grid]]) {
    if (i >= n) return;
    u32 seed[8];
    for (int j = 0; j < 8; j++)
        seed[j] = seeds[32 * i + 4 * j] | (seeds[32 * i + 4 * j + 1] << 8) | (seeds[32 * i + 4 * j + 2] << 16) |
                  ((u32)seeds[32 * i + 4 * j + 3] << 24);
    u8 a[36] = {0};  // the scalar, padded for signed_digit
    seed_to_scalar(a, seed);
    ge_p3 P;
    scalarmult_base(P, a, table);
    fe zinv;
    fe_invert(zinv, P.Z);
    u8 pub[32];
    encode_point(pub, P.X, P.Y, zinv);
    for (int k = 0; k < 32; k++) pubs[32 * i + k] = pub[k];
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
// ssh-mldsa44-ed25519 keys, as in vanity.cu.
//
// The public key starts with the ML-DSA-44 public seed rho, and FIPS 204
// (Algorithm 6, line 1) defines rho as the first 32 bytes of
//   SHAKE256(seed || 4 || 4)
// where 4 and 4 are the matrix dimensions k and l of ML-DSA-44. Those 34 bytes
// fit in one 136-byte SHAKE256 block, so rho costs one Keccak permutation.
// rho fills the first 42 base64 characters after the fixed header of the key
// line exactly, and only those characters are searched.
//
// As for Ed25519, the GPU only reports which ChaCha20 block matched. The host
// rebuilds the seed, generates the real key with the ml-dsa crate and checks
// both rho and the match itself.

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
// little-endian serialisation), as four little-endian words.
static void mldsa44_rho(thread u64 *rho, thread const u32 *seed) {
    lane a[25];
    for (int j = 0; j < 4; j++) a[j] = interleave(seed[2 * j], seed[2 * j + 1]);
    a[4] = interleave(0x1f0404u, 0);  // k = 4, l = 4, then SHAKE's padding byte 0x1f
    for (int j = 5; j < 25; j++) a[j] = lane(0, 0);
    a[16] = interleave(0, 0x80000000u);  // final padding bit of the 136-byte block
    keccak_f1600(a);
    for (int j = 0; j < 4; j++) rho[j] = deinterleave(a[j]);
}

#define MLDSA_SEARCHABLE 42
#define MLDSA_PARAM_WORDS 98
#define MLDSA_MASK_OFFSET 14

// params (u32 words):
//   [0, 8)   ChaCha20 key       [8, 11)  ChaCha20 nonce
//   [11]     target length      [12]     ChaCha20 blocks per thread
//   [13]     unused
//   [14, 98) one 64-bit mask per target character, low word first: bit v is
//            set when the base64 digit with value v is acceptable there
//
// Thread t searches ChaCha20 blocks t * blocks_per_thread ...; each 64-byte
// block yields two seeds.

static inline u64 load_mask(constant u32 *params, u32 k) {
    return params[MLDSA_MASK_OFFSET + 2 * k] | ((u64)params[MLDSA_MASK_OFFSET + 2 * k + 1] << 32);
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
            mldsa44_rho(rho, &ks[8 * which]);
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
