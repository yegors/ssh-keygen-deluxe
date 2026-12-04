// GPU search for keys whose OpenSSH public key contains a pattern.
//
// Two searches live here: the one for Ed25519 keys, described next, and the
// one for ssh-mldsa44-ed25519 keys at the end of the file.
//
// Pipeline per Ed25519 candidate, matching RFC 8032 key generation exactly:
//   seed  = 32 bytes of ChaCha20 keystream (key from the host's OS CSPRNG)
//   h     = SHA-512(seed);  a = clamp(h[0..32])
//   A     = a * B           (fixed-base multiplication, 8-bit windows)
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
// After editing this file, regenerate vanity.ptx with build-ptx.ps1 or
// build-ptx.sh; a unit test checks that the two are in sync.

typedef unsigned long long u64;
typedef unsigned int u32;
typedef unsigned char u8;

// ---------------------------------------------------------------------------
// Field arithmetic mod p = 2^255 - 19, five 51-bit limbs.
// Every function returns limbs below 2^52 given inputs below 2^52.

struct fe {
    u64 v[5];
};

#define MASK51 0x7ffffffffffffULL

// Constants produced and checked by consts.py.
__device__ __constant__ fe FE_D2 = {{0x69b9426b2f159ULL, 0x35050762add7aULL, 0x3cf44c0038052ULL, 0x6738cc7407977ULL, 0x2406d9dc56dffULL}};
__device__ __constant__ fe FE_BX = {{0x62d608f25d51aULL, 0x412a4b4f6592aULL, 0x75b7171a4b31dULL, 0x1ff60527118feULL, 0x216936d3cd6e5ULL}};
__device__ __constant__ fe FE_BY = {{0x6666666666658ULL, 0x4ccccccccccccULL, 0x1999999999999ULL, 0x3333333333333ULL, 0x6666666666666ULL}};

__device__ __forceinline__ void fe_0(fe &r) {
    r.v[0] = r.v[1] = r.v[2] = r.v[3] = r.v[4] = 0;
}

__device__ __forceinline__ void fe_1(fe &r) {
    r.v[0] = 1;
    r.v[1] = r.v[2] = r.v[3] = r.v[4] = 0;
}

__device__ __forceinline__ void fe_carry(fe &r) {
    u64 c;
    c = r.v[0] >> 51; r.v[0] &= MASK51; r.v[1] += c;
    c = r.v[1] >> 51; r.v[1] &= MASK51; r.v[2] += c;
    c = r.v[2] >> 51; r.v[2] &= MASK51; r.v[3] += c;
    c = r.v[3] >> 51; r.v[3] &= MASK51; r.v[4] += c;
    c = r.v[4] >> 51; r.v[4] &= MASK51; r.v[0] += c * 19;
}

__device__ __forceinline__ void fe_add(fe &r, const fe &a, const fe &b) {
#pragma unroll
    for (int i = 0; i < 5; i++) r.v[i] = a.v[i] + b.v[i];
    fe_carry(r);
}

// r = a - b, computed as a + 4p - b so that no limb underflows.
__device__ __forceinline__ void fe_sub(fe &r, const fe &a, const fe &b) {
    r.v[0] = a.v[0] + 0x1fffffffffffb4ULL - b.v[0];
    r.v[1] = a.v[1] + 0x1ffffffffffffcULL - b.v[1];
    r.v[2] = a.v[2] + 0x1ffffffffffffcULL - b.v[2];
    r.v[3] = a.v[3] + 0x1ffffffffffffcULL - b.v[3];
    r.v[4] = a.v[4] + 0x1ffffffffffffcULL - b.v[4];
    fe_carry(r);
}

struct u128 {
    u64 lo, hi;
};

__device__ __forceinline__ void mul_wide(u128 &r, u64 a, u64 b) {
    r.lo = a * b;
    r.hi = __umul64hi(a, b);
}

// r += a * b
__device__ __forceinline__ void mac(u128 &r, u64 a, u64 b) {
    asm("mad.lo.cc.u64 %0, %2, %3, %0;\n\t"
        "madc.hi.u64 %1, %2, %3, %1;"
        : "+l"(r.lo), "+l"(r.hi)
        : "l"(a), "l"(b));
}

// r += c
__device__ __forceinline__ void add_small(u128 &r, u64 c) {
    asm("add.cc.u64 %0, %0, %2;\n\t"
        "addc.u64 %1, %1, 0;"
        : "+l"(r.lo), "+l"(r.hi)
        : "l"(c));
}

__device__ __forceinline__ u64 shr51(const u128 &r) {
    return (r.lo >> 51) | (r.hi << 13);
}

__device__ void fe_mul(fe &h, const fe &f, const fe &g) {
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

__device__ void fe_sq(fe &h, const fe &f) {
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

__device__ void fe_sqn(fe &h, const fe &f, int n) {
    fe_sq(h, f);
    for (int i = 1; i < n; i++) fe_sq(h, h);
}

// z^(p-2) = z^(2^255 - 21)
__device__ void fe_invert(fe &out, const fe &z) {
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
__device__ void fe_tobytes(u64 w[4], const fe &a) {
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

__device__ __forceinline__ void ge_identity(ge_p3 &r) {
    fe_0(r.X);
    fe_1(r.Y);
    fe_1(r.Z);
    fe_0(r.T);
}

// Shared tail of the complete addition formula (Hisil-Wong-Carter-Dawson).
__device__ __forceinline__ void ge_finish(ge_p3 &r, const fe &A, const fe &B, const fe &C, const fe &D) {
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
__device__ void ge_madd(ge_p3 &r, const ge_p3 &p, const ge_niels &q) {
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
__device__ void ge_add(ge_p3 &r, const ge_p3 &p, const ge_p3 &q) {
    fe A, B, C, D, t;
    fe_sub(A, p.Y, p.X);
    fe_sub(t, q.Y, q.X);
    fe_mul(A, A, t);
    fe_add(B, p.Y, p.X);
    fe_add(t, q.Y, q.X);
    fe_mul(B, B, t);
    fe_mul(C, p.T, q.T);
    fe_mul(C, C, FE_D2);
    fe_mul(D, p.Z, q.Z);
    fe_add(D, D, D);
    ge_finish(r, A, B, C, D);
}

// The table holds j * 256^i * B for window i in [0, 32) and j in [0, 256).
#define WINDOWS 32
#define TABLE_ENTRIES (WINDOWS * 256)

// One thread per window.
extern "C" __global__ void build_table(ge_niels *table) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= WINDOWS) return;

    ge_p3 base;  // 256^i * B
    base.X = FE_BX;
    base.Y = FE_BY;
    fe_1(base.Z);
    fe_mul(base.T, FE_BX, FE_BY);
    for (int k = 0; k < 8 * i; k++) ge_add(base, base, base);

    ge_p3 acc;
    ge_identity(acc);
    for (int j = 0; j < 256; j++) {
        fe zi, x, y;
        fe_invert(zi, acc.Z);
        fe_mul(x, acc.X, zi);
        fe_mul(y, acc.Y, zi);
        ge_niels &n = table[i * 256 + j];
        fe_add(n.ypx, y, x);
        fe_sub(n.ymx, y, x);
        fe_mul(n.xy2d, x, y);
        fe_mul(n.xy2d, n.xy2d, FE_D2);
        ge_add(acc, acc, base);
    }
}

__device__ void scalarmult_base(ge_p3 &r, const u8 a[32], const ge_niels *__restrict__ table) {
    ge_identity(r);
#pragma unroll 1
    for (int i = 0; i < WINDOWS; i++) {
        const ge_niels q = table[i * 256 + a[i]];
        ge_madd(r, r, q);
    }
}

// ---------------------------------------------------------------------------
// SHA-512 of a single 32-byte message.

__device__ __constant__ u64 SHA512_K[80] = {
    0x428a2f98d728ae22ULL, 0x7137449123ef65cdULL, 0xb5c0fbcfec4d3b2fULL, 0xe9b5dba58189dbbcULL,
    0x3956c25bf348b538ULL, 0x59f111f1b605d019ULL, 0x923f82a4af194f9bULL, 0xab1c5ed5da6d8118ULL,
    0xd807aa98a3030242ULL, 0x12835b0145706fbeULL, 0x243185be4ee4b28cULL, 0x550c7dc3d5ffb4e2ULL,
    0x72be5d74f27b896fULL, 0x80deb1fe3b1696b1ULL, 0x9bdc06a725c71235ULL, 0xc19bf174cf692694ULL,
    0xe49b69c19ef14ad2ULL, 0xefbe4786384f25e3ULL, 0x0fc19dc68b8cd5b5ULL, 0x240ca1cc77ac9c65ULL,
    0x2de92c6f592b0275ULL, 0x4a7484aa6ea6e483ULL, 0x5cb0a9dcbd41fbd4ULL, 0x76f988da831153b5ULL,
    0x983e5152ee66dfabULL, 0xa831c66d2db43210ULL, 0xb00327c898fb213fULL, 0xbf597fc7beef0ee4ULL,
    0xc6e00bf33da88fc2ULL, 0xd5a79147930aa725ULL, 0x06ca6351e003826fULL, 0x142929670a0e6e70ULL,
    0x27b70a8546d22ffcULL, 0x2e1b21385c26c926ULL, 0x4d2c6dfc5ac42aedULL, 0x53380d139d95b3dfULL,
    0x650a73548baf63deULL, 0x766a0abb3c77b2a8ULL, 0x81c2c92e47edaee6ULL, 0x92722c851482353bULL,
    0xa2bfe8a14cf10364ULL, 0xa81a664bbc423001ULL, 0xc24b8b70d0f89791ULL, 0xc76c51a30654be30ULL,
    0xd192e819d6ef5218ULL, 0xd69906245565a910ULL, 0xf40e35855771202aULL, 0x106aa07032bbd1b8ULL,
    0x19a4c116b8d2d0c8ULL, 0x1e376c085141ab53ULL, 0x2748774cdf8eeb99ULL, 0x34b0bcb5e19b48a8ULL,
    0x391c0cb3c5c95a63ULL, 0x4ed8aa4ae3418acbULL, 0x5b9cca4f7763e373ULL, 0x682e6ff3d6b2b8a3ULL,
    0x748f82ee5defb2fcULL, 0x78a5636f43172f60ULL, 0x84c87814a1f0ab72ULL, 0x8cc702081a6439ecULL,
    0x90befffa23631e28ULL, 0xa4506cebde82bde9ULL, 0xbef9a3f7b2c67915ULL, 0xc67178f2e372532bULL,
    0xca273eceea26619cULL, 0xd186b8c721c0c207ULL, 0xeada7dd6cde0eb1eULL, 0xf57d4f7fee6ed178ULL,
    0x06f067aa72176fbaULL, 0x0a637dc5a2c898a6ULL, 0x113f9804bef90daeULL, 0x1b710b35131c471bULL,
    0x28db77f523047d84ULL, 0x32caab7b40c72493ULL, 0x3c9ebe0a15c9bebcULL, 0x431d67c49c100d4cULL,
    0x4cc5d4becb3e42b6ULL, 0x597f299cfc657e2aULL, 0x5fcb6fab3ad6faecULL, 0x6c44198c4a475817ULL,
};

__device__ __forceinline__ u64 rotr64(u64 x, int n) {
    return (x >> n) | (x << (64 - n));
}

// m holds the message as four big-endian words; out receives the first half
// of the digest (the part Ed25519 turns into the secret scalar).
__device__ void sha512_32(u64 out[4], const u64 m[4]) {
    u64 w[16];
    w[0] = m[0]; w[1] = m[1]; w[2] = m[2]; w[3] = m[3];
    w[4] = 0x8000000000000000ULL;
#pragma unroll
    for (int i = 5; i < 15; i++) w[i] = 0;
    w[15] = 256;  // message length in bits

    const u64 iv[8] = {0x6a09e667f3bcc908ULL, 0xbb67ae8584caa73bULL, 0x3c6ef372fe94f82bULL, 0xa54ff53a5f1d36f1ULL,
                       0x510e527fade682d1ULL, 0x9b05688c2b3e6c1fULL, 0x1f83d9abfb41bd6bULL, 0x5be0cd19137e2179ULL};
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

// ---------------------------------------------------------------------------
// Key derivation and pattern matching.

// Seed bytes are the little-endian serialisation of eight keystream words.
// Returns the clamped secret scalar as bytes.
__device__ void seed_to_scalar(u8 a[32], const u32 seed[8]) {
    u64 m[4], h[4];
#pragma unroll
    for (int j = 0; j < 4; j++)
        m[j] = ((u64)__byte_perm(seed[2 * j], 0, 0x0123) << 32) | __byte_perm(seed[2 * j + 1], 0, 0x0123);
    sha512_32(h, m);
#pragma unroll
    for (int k = 0; k < 32; k++) a[k] = (u8)(h[k >> 3] >> (56 - 8 * (k & 7)));
    a[0] &= 248;
    a[31] &= 127;
    a[31] |= 64;
}

// Public key bytes from projective X, Y and 1/Z.
__device__ void encode_point(u8 pub[32], const fe &X, const fe &Y, const fe &zinv) {
    fe x, y;
    u64 xw[4], yw[4];
    fe_mul(x, X, zinv);
    fe_mul(y, Y, zinv);
    fe_tobytes(xw, x);
    fe_tobytes(yw, y);
    yw[3] |= (xw[0] & 1) << 63;
#pragma unroll
    for (int k = 0; k < 32; k++) pub[k] = (u8)(yw[k >> 3] >> (8 * (k & 7)));
}

__device__ __forceinline__ u8 b64char(u32 v) {
    if (v < 26) return 'A' + v;
    if (v < 52) return 'a' + (v - 26);
    if (v < 62) return '0' + (v - 52);
    return v == 62 ? '+' : '/';
}

#define SEARCHABLE 43
#define MAX_NEEDLE 43

// Base64 of [0x20, pub] is 44 characters; the first is always 'I', the other
// 43 are the part of the OpenSSH key line that depends on the key.
__device__ void key_text(u8 text[SEARCHABLE], const u8 pub[32], bool fold) {
    u8 in[33];
    in[0] = 0x20;
#pragma unroll
    for (int k = 0; k < 32; k++) in[k + 1] = pub[k];
    u8 out[44];
#pragma unroll
    for (int g = 0; g < 11; g++) {
        const u32 b0 = in[3 * g], b1 = in[3 * g + 1], b2 = in[3 * g + 2];
        out[4 * g] = b64char(b0 >> 2);
        out[4 * g + 1] = b64char(((b0 & 3) << 4) | (b1 >> 4));
        out[4 * g + 2] = b64char(((b1 & 15) << 2) | (b2 >> 6));
        out[4 * g + 3] = b64char(b2 & 63);
    }
#pragma unroll
    for (int k = 0; k < SEARCHABLE; k++) {
        u8 ch = out[k + 1];
        if (fold && ch >= 'A' && ch <= 'Z') ch += 'a' - 'A';
        text[k] = ch;
    }
}

__device__ bool text_contains(const u8 text[SEARCHABLE], const u8 *needle, u32 len) {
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

__device__ void load_params(SearchState &st, const u32 *__restrict__ params) {
#pragma unroll
    for (int i = 0; i < 8; i++) st.key[i] = params[i];
#pragma unroll
    for (int i = 0; i < 3; i++) st.nonce[i] = params[8 + i];
    st.len = min(params[11], (u32)MAX_NEEDLE);
    st.fold = params[12] != 0;
    for (int i = 0; i < MAX_NEEDLE + 1; i++) st.needle[i] = (u8)(params[13 + i / 4] >> (8 * (i % 4)));
}

// result (u32 words): [0] found flag, [1] ChaCha20 block counter of the match,
// [2] which seed of the block (0 or 1), [3, 11) public key bytes.
// When dump_pub is non-null every key is written out (used by the tests).
__device__ void run_batch(const ge_niels *__restrict__ table, const u32 *__restrict__ params,
                          u32 *result, u8 *dump_pub, u8 *dump_match) {
    SearchState st;
    load_params(st, params);
    const u32 thread = blockIdx.x * blockDim.x + threadIdx.x;
    const u32 first_block = thread * BLOCKS_PER_THREAD;

    fe X[KEYS_PER_THREAD], Y[KEYS_PER_THREAD], Z[KEYS_PER_THREAD], prefix[KEYS_PER_THREAD];

#pragma unroll 1
    for (int b = 0; b < BLOCKS_PER_THREAD; b++) {
        u32 ks[16];
        chacha20_block(ks, st.key, first_block + b, st.nonce);
#pragma unroll 1
        for (int half = 0; half < 2; half++) {
            u8 a[32];
            seed_to_scalar(a, &ks[8 * half]);
            ge_p3 P;
            scalarmult_base(P, a, table);
            const int k = 2 * b + half;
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

        if (dump_pub) {
            const u32 index = thread * KEYS_PER_THREAD + k;
            for (int i = 0; i < 32; i++) dump_pub[32 * index + i] = pub[i];
            dump_match[index] = hit;
        } else if (hit && atomicCAS(&result[0], 0u, 1u) == 0u) {
            result[1] = first_block + k / 2;
            result[2] = k % 2;
#pragma unroll
            for (int i = 0; i < 8; i++)
                result[3 + i] = pub[4 * i] | (pub[4 * i + 1] << 8) | (pub[4 * i + 2] << 16) | ((u32)pub[4 * i + 3] << 24);
        }
    }
}

extern "C" __global__ void search(const ge_niels *__restrict__ table, const u32 *__restrict__ params, u32 *result) {
    run_batch(table, params, result, nullptr, nullptr);
}

extern "C" __global__ void search_dump(const ge_niels *__restrict__ table, const u32 *__restrict__ params,
                                       u8 *pubs, u8 *matches) {
    run_batch(table, params, nullptr, pubs, matches);
}

// Derive public keys for caller-supplied seeds (startup self-test and tests).
extern "C" __global__ void derive(const ge_niels *__restrict__ table, const u8 *seeds, u8 *pubs, u32 n) {
    const u32 i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    u32 seed[8];
    for (int j = 0; j < 8; j++)
        seed[j] = seeds[32 * i + 4 * j] | (seeds[32 * i + 4 * j + 1] << 8) | (seeds[32 * i + 4 * j + 2] << 16) |
                  ((u32)seeds[32 * i + 4 * j + 3] << 24);
    u8 a[32];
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
// ssh-mldsa44-ed25519 keys.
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
// little-endian serialisation), as four little-endian words.
__device__ __forceinline__ void mldsa44_rho(u64 rho[4], const u32 seed[8]) {
    u64 a[25];
#pragma unroll
    for (int j = 0; j < 4; j++) a[j] = seed[2 * j] | ((u64)seed[2 * j + 1] << 32);
    a[4] = 0x1f0404ULL;  // k = 4, l = 4, then SHAKE's padding byte 0x1f
#pragma unroll
    for (int j = 5; j < 25; j++) a[j] = 0;
    a[16] = 0x8000000000000000ULL;  // final padding bit of the 136-byte block
    keccak_f1600(a);
#pragma unroll
    for (int j = 0; j < 4; j++) rho[j] = a[j];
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
            mldsa44_rho(rho, &ks[8 * half]);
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
