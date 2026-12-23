#include "crypt.hpp"

#include <cstring>

namespace parrocha {

// ------------------------------------------------------------------------------------------ MD5 (RFC 1321)

std::array<u8, 16> md5(const u8 *p, size_t n) {
    static const u32 K[64] = {
        0xd76aa478, 0xe8c7b756, 0x242070db, 0xc1bdceee, 0xf57c0faf, 0x4787c62a, 0xa8304613, 0xfd469501,
        0x698098d8, 0x8b44f7af, 0xffff5bb1, 0x895cd7be, 0x6b901122, 0xfd987193, 0xa679438e, 0x49b40821,
        0xf61e2562, 0xc040b340, 0x265e5a51, 0xe9b6c7aa, 0xd62f105d, 0x02441453, 0xd8a1e681, 0xe7d3fbc8,
        0x21e1cde6, 0xc33707d6, 0xf4d50d87, 0x455a14ed, 0xa9e3e905, 0xfcefa3f8, 0x676f02d9, 0x8d2a4c8a,
        0xfffa3942, 0x8771f681, 0x6d9d6122, 0xfde5380c, 0xa4beea44, 0x4bdecfa9, 0xf6bb4b60, 0xbebfbc70,
        0x289b7ec6, 0xeaa127fa, 0xd4ef3085, 0x04881d05, 0xd9d4d039, 0xe6db99e5, 0x1fa27cf8, 0xc4ac5665,
        0xf4292244, 0x432aff97, 0xab9423a7, 0xfc93a039, 0x655b59c3, 0x8f0ccc92, 0xffeff47d, 0x85845dd1,
        0x6fa87e4f, 0xfe2ce6e0, 0xa3014314, 0x4e0811a1, 0xf7537e82, 0xbd3af235, 0x2ad7d2bb, 0xeb86d391};
    static const int S[64] = {7, 12, 17, 22, 7, 12, 17, 22, 7, 12, 17, 22, 7, 12, 17, 22, 5, 9,  14, 20, 5, 9,
                              14, 20, 5, 9,  14, 20, 5, 9,  14, 20, 4, 11, 16, 23, 4, 11, 16, 23, 4, 11, 16, 23,
                              4,  11, 16, 23, 6, 10, 15, 21, 6, 10, 15, 21, 6, 10, 15, 21, 6, 10, 15, 21};
    u32 h[4] = {0x67452301, 0xefcdab89, 0x98badcfe, 0x10325476};
    std::vector<u8> m(p, p + n);
    m.push_back(0x80);
    while (m.size() % 64 != 56) m.push_back(0);
    const u64 bits = u64(n) * 8;
    for (int i = 0; i < 8; i++) m.push_back(u8(bits >> (8 * i)));
    for (size_t off = 0; off < m.size(); off += 64) {
        u32 w[16];
        for (int i = 0; i < 16; i++)
            w[i] = u32(m[off + 4 * size_t(i)]) | u32(m[off + 4 * size_t(i) + 1]) << 8 | u32(m[off + 4 * size_t(i) + 2]) << 16 |
                   u32(m[off + 4 * size_t(i) + 3]) << 24;
        u32 a = h[0], b = h[1], c = h[2], d = h[3];
        for (int i = 0; i < 64; i++) {
            u32 f;
            int g;
            if (i < 16) { f = (b & c) | (~b & d); g = i; }
            else if (i < 32) { f = (d & b) | (~d & c); g = (5 * i + 1) % 16; }
            else if (i < 48) { f = b ^ c ^ d; g = (3 * i + 5) % 16; }
            else { f = c ^ (b | ~d); g = (7 * i) % 16; }
            const u32 t = d;
            d = c;
            c = b;
            const u32 x = a + f + K[i] + w[g];
            b = b + ((x << S[i]) | (x >> (32 - S[i])));
            a = t;
        }
        h[0] += a; h[1] += b; h[2] += c; h[3] += d;
    }
    std::array<u8, 16> out;
    for (int i = 0; i < 16; i++) out[size_t(i)] = u8(h[i / 4] >> (8 * (i % 4)));
    return out;
}

// ------------------------------------------------------------------------------------------ RC4

void rc4(const u8 *key, size_t klen, const u8 *in, size_t n, u8 *out) {
    u8 s[256];
    for (int i = 0; i < 256; i++) s[i] = u8(i);
    if (klen == 0) { std::memmove(out, in, n); return; }
    for (int i = 0, j = 0; i < 256; i++) {
        j = (j + s[i] + key[size_t(i) % klen]) & 255;
        std::swap(s[i], s[j]);
    }
    int i = 0, j = 0;
    for (size_t k = 0; k < n; k++) {
        i = (i + 1) & 255;
        j = (j + s[i]) & 255;
        std::swap(s[i], s[j]);
        out[k] = in[k] ^ s[(s[i] + s[j]) & 255];
    }
}

// ------------------------------------------------------------------------------------------ SHA-2 (FIPS 180-4)

namespace {
// Initial values: the first 32 / 64 bits of the fractional parts of the square roots of the first 8 primes
// (SHA-384: the 9th to 16th primes); round constants: the same of the cube roots of the first 64 / 80 primes.
static const u32 kH256[8] = {0x6a09e667u, 0xbb67ae85u, 0x3c6ef372u, 0xa54ff53au, 0x510e527fu, 0x9b05688cu, 0x1f83d9abu, 0x5be0cd19u};
static const u32 kK256[64] = {0x428a2f98u, 0x71374491u, 0xb5c0fbcfu, 0xe9b5dba5u, 0x3956c25bu, 0x59f111f1u, 0x923f82a4u, 0xab1c5ed5u, 0xd807aa98u, 0x12835b01u, 0x243185beu, 0x550c7dc3u, 0x72be5d74u, 0x80deb1feu, 0x9bdc06a7u, 0xc19bf174u, 0xe49b69c1u, 0xefbe4786u, 0x0fc19dc6u, 0x240ca1ccu, 0x2de92c6fu, 0x4a7484aau, 0x5cb0a9dcu, 0x76f988dau, 0x983e5152u, 0xa831c66du, 0xb00327c8u, 0xbf597fc7u, 0xc6e00bf3u, 0xd5a79147u, 0x06ca6351u, 0x14292967u, 0x27b70a85u, 0x2e1b2138u, 0x4d2c6dfcu, 0x53380d13u, 0x650a7354u, 0x766a0abbu, 0x81c2c92eu, 0x92722c85u, 0xa2bfe8a1u, 0xa81a664bu, 0xc24b8b70u, 0xc76c51a3u, 0xd192e819u, 0xd6990624u, 0xf40e3585u, 0x106aa070u, 0x19a4c116u, 0x1e376c08u, 0x2748774cu, 0x34b0bcb5u, 0x391c0cb3u, 0x4ed8aa4au, 0x5b9cca4fu, 0x682e6ff3u, 0x748f82eeu, 0x78a5636fu, 0x84c87814u, 0x8cc70208u, 0x90befffau, 0xa4506cebu, 0xbef9a3f7u, 0xc67178f2u};
static const u64 kH512[8] = {0x6a09e667f3bcc908ull, 0xbb67ae8584caa73bull, 0x3c6ef372fe94f82bull, 0xa54ff53a5f1d36f1ull, 0x510e527fade682d1ull, 0x9b05688c2b3e6c1full, 0x1f83d9abfb41bd6bull, 0x5be0cd19137e2179ull};
static const u64 kH384[8] = {0xcbbb9d5dc1059ed8ull, 0x629a292a367cd507ull, 0x9159015a3070dd17ull, 0x152fecd8f70e5939ull, 0x67332667ffc00b31ull, 0x8eb44a8768581511ull, 0xdb0c2e0d64f98fa7ull, 0x47b5481dbefa4fa4ull};
static const u64 kK512[80] = {0x428a2f98d728ae22ull, 0x7137449123ef65cdull, 0xb5c0fbcfec4d3b2full, 0xe9b5dba58189dbbcull, 0x3956c25bf348b538ull, 0x59f111f1b605d019ull, 0x923f82a4af194f9bull, 0xab1c5ed5da6d8118ull, 0xd807aa98a3030242ull, 0x12835b0145706fbeull, 0x243185be4ee4b28cull, 0x550c7dc3d5ffb4e2ull, 0x72be5d74f27b896full, 0x80deb1fe3b1696b1ull, 0x9bdc06a725c71235ull, 0xc19bf174cf692694ull, 0xe49b69c19ef14ad2ull, 0xefbe4786384f25e3ull, 0x0fc19dc68b8cd5b5ull, 0x240ca1cc77ac9c65ull, 0x2de92c6f592b0275ull, 0x4a7484aa6ea6e483ull, 0x5cb0a9dcbd41fbd4ull, 0x76f988da831153b5ull, 0x983e5152ee66dfabull, 0xa831c66d2db43210ull, 0xb00327c898fb213full, 0xbf597fc7beef0ee4ull, 0xc6e00bf33da88fc2ull, 0xd5a79147930aa725ull, 0x06ca6351e003826full, 0x142929670a0e6e70ull, 0x27b70a8546d22ffcull, 0x2e1b21385c26c926ull, 0x4d2c6dfc5ac42aedull, 0x53380d139d95b3dfull, 0x650a73548baf63deull, 0x766a0abb3c77b2a8ull, 0x81c2c92e47edaee6ull, 0x92722c851482353bull, 0xa2bfe8a14cf10364ull, 0xa81a664bbc423001ull, 0xc24b8b70d0f89791ull, 0xc76c51a30654be30ull, 0xd192e819d6ef5218ull, 0xd69906245565a910ull, 0xf40e35855771202aull, 0x106aa07032bbd1b8ull, 0x19a4c116b8d2d0c8ull, 0x1e376c085141ab53ull, 0x2748774cdf8eeb99ull, 0x34b0bcb5e19b48a8ull, 0x391c0cb3c5c95a63ull, 0x4ed8aa4ae3418acbull, 0x5b9cca4f7763e373ull, 0x682e6ff3d6b2b8a3ull, 0x748f82ee5defb2fcull, 0x78a5636f43172f60ull, 0x84c87814a1f0ab72ull, 0x8cc702081a6439ecull, 0x90befffa23631e28ull, 0xa4506cebde82bde9ull, 0xbef9a3f7b2c67915ull, 0xc67178f2e372532bull, 0xca273eceea26619cull, 0xd186b8c721c0c207ull, 0xeada7dd6cde0eb1eull, 0xf57d4f7fee6ed178ull, 0x06f067aa72176fbaull, 0x0a637dc5a2c898a6ull, 0x113f9804bef90daeull, 0x1b710b35131c471bull, 0x28db77f523047d84ull, 0x32caab7b40c72493ull, 0x3c9ebe0a15c9bebcull, 0x431d67c49c100d4cull, 0x4cc5d4becb3e42b6ull, 0x597f299cfc657e2aull, 0x5fcb6fab3ad6faecull, 0x6c44198c4a475817ull};

inline u32 rotr32(u32 x, int n) { return (x >> n) | (x << (32 - n)); }
inline u64 rotr64(u64 x, int n) { return (x >> n) | (x << (64 - n)); }

void sha256_block(u32 h[8], const u8 *b) {
    u32 w[64];
    for (int i = 0; i < 16; i++) w[i] = u32(b[4 * i]) << 24 | u32(b[4 * i + 1]) << 16 | u32(b[4 * i + 2]) << 8 | b[4 * i + 3];
    for (int i = 16; i < 64; i++) {
        const u32 s0 = rotr32(w[i - 15], 7) ^ rotr32(w[i - 15], 18) ^ (w[i - 15] >> 3);
        const u32 s1 = rotr32(w[i - 2], 17) ^ rotr32(w[i - 2], 19) ^ (w[i - 2] >> 10);
        w[i] = w[i - 16] + s0 + w[i - 7] + s1;
    }
    u32 a = h[0], bb = h[1], c = h[2], d = h[3], e = h[4], f = h[5], g = h[6], hh = h[7];
    for (int i = 0; i < 64; i++) {
        const u32 t1 = hh + (rotr32(e, 6) ^ rotr32(e, 11) ^ rotr32(e, 25)) + ((e & f) ^ (~e & g)) + kK256[i] + w[i];
        const u32 t2 = (rotr32(a, 2) ^ rotr32(a, 13) ^ rotr32(a, 22)) + ((a & bb) ^ (a & c) ^ (bb & c));
        hh = g; g = f; f = e; e = d + t1; d = c; c = bb; bb = a; a = t1 + t2;
    }
    h[0] += a; h[1] += bb; h[2] += c; h[3] += d; h[4] += e; h[5] += f; h[6] += g; h[7] += hh;
}

void sha512_block(u64 h[8], const u8 *b) {
    u64 w[80];
    for (int i = 0; i < 16; i++) {
        w[i] = 0;
        for (int k = 0; k < 8; k++) w[i] = w[i] << 8 | b[8 * i + k];
    }
    for (int i = 16; i < 80; i++) {
        const u64 s0 = rotr64(w[i - 15], 1) ^ rotr64(w[i - 15], 8) ^ (w[i - 15] >> 7);
        const u64 s1 = rotr64(w[i - 2], 19) ^ rotr64(w[i - 2], 61) ^ (w[i - 2] >> 6);
        w[i] = w[i - 16] + s0 + w[i - 7] + s1;
    }
    u64 a = h[0], bb = h[1], c = h[2], d = h[3], e = h[4], f = h[5], g = h[6], hh = h[7];
    for (int i = 0; i < 80; i++) {
        const u64 t1 = hh + (rotr64(e, 14) ^ rotr64(e, 18) ^ rotr64(e, 41)) + ((e & f) ^ (~e & g)) + kK512[i] + w[i];
        const u64 t2 = (rotr64(a, 28) ^ rotr64(a, 34) ^ rotr64(a, 39)) + ((a & bb) ^ (a & c) ^ (bb & c));
        hh = g; g = f; f = e; e = d + t1; d = c; c = bb; bb = a; a = t1 + t2;
    }
    h[0] += a; h[1] += bb; h[2] += c; h[3] += d; h[4] += e; h[5] += f; h[6] += g; h[7] += hh;
}

// Message padding: a 1 bit, zeros, then the length in bits (8 bytes for SHA-256, 16 for SHA-384/512).
template <size_t BLK, size_t LEN, typename F>
void sha_pad(const u8 *p, size_t n, F block) {
    size_t i = 0;
    for (; i + BLK <= n; i += BLK) block(p + i);
    u8 last[2 * BLK] = {};
    const size_t r = n - i;
    std::memcpy(last, p + i, r);
    last[r] = 0x80;
    const size_t total = r + 1 + LEN <= BLK ? BLK : 2 * BLK;
    const u64 bits = u64(n) * 8;
    for (int k = 0; k < 8; k++) last[total - 1 - size_t(k)] = u8(bits >> (8 * k));
    block(last);
    if (total == 2 * BLK) block(last + BLK);
}
}  // namespace

std::vector<u8> sha256(const u8 *p, size_t n) {
    u32 h[8];
    std::memcpy(h, kH256, sizeof h);
    sha_pad<64, 8>(p, n, [&](const u8 *b) { sha256_block(h, b); });
    std::vector<u8> out(32);
    for (int i = 0; i < 32; i++) out[size_t(i)] = u8(h[i / 4] >> (24 - 8 * (i % 4)));
    return out;
}

// SHA-512 (bits 512) or SHA-384 (bits 384).
std::vector<u8> sha512(const u8 *p, size_t n, int bits) {
    u64 h[8];
    std::memcpy(h, bits == 384 ? kH384 : kH512, sizeof h);
    sha_pad<128, 16>(p, n, [&](const u8 *b) { sha512_block(h, b); });
    std::vector<u8> out(size_t(bits / 8));
    for (size_t i = 0; i < out.size(); i++) out[i] = u8(h[i / 8] >> (56 - 8 * (i % 8)));
    return out;
}

// ------------------------------------------------------------------------------------------ AES-128/256 (FIPS-197)

namespace {
struct AesTables {
    u8 sbox[256], inv[256];
    AesTables() {
        // The S-box from the multiplicative inverse in GF(2^8) and the affine map.
        u8 p = 1, q = 1;
        do {
            p = u8(p ^ (p << 1) ^ ((p & 0x80) ? 0x1B : 0));  // p · 3
            q ^= u8(q << 1); q ^= u8(q << 2); q ^= u8(q << 4);  // q / 3
            if (q & 0x80) q ^= 0x09;
            const u8 x = u8(q ^ ((q << 1) | (q >> 7)) ^ ((q << 2) | (q >> 6)) ^ ((q << 3) | (q >> 5)) ^ ((q << 4) | (q >> 4)));
            sbox[p] = u8(x ^ 0x63);
        } while (p != 1);
        sbox[0] = 0x63;
        for (int i = 0; i < 256; i++) inv[sbox[i]] = u8(i);
    }
};
const AesTables &aes() { static const AesTables t; return t; }
u8 xt(u8 x) { return u8((x << 1) ^ ((x & 0x80) ? 0x1B : 0)); }
u8 mul(u8 a, u8 b) {
    u8 r = 0;
    for (; b; b >>= 1, a = xt(a)) if (b & 1) r ^= a;
    return r;
}
}  // namespace

// Key expansion for Nk = 4 (AES-128) or 8 (AES-256) words; rk gets 16 * (Nk + 7) bytes.
static void aes_expand(const u8 *key, int nk, u8 *rk) {
    const AesTables &T = aes();
    const int words = 4 * (nk + 7);
    std::memcpy(rk, key, size_t(4 * nk));
    u8 rcon = 1;
    for (int i = nk; i < words; i++) {
        u8 t[4] = {rk[4 * i - 4], rk[4 * i - 3], rk[4 * i - 2], rk[4 * i - 1]};
        if (i % nk == 0) {
            const u8 t0 = t[0];
            t[0] = u8(T.sbox[t[1]] ^ rcon); t[1] = T.sbox[t[2]]; t[2] = T.sbox[t[3]]; t[3] = T.sbox[t0];
            rcon = xt(rcon);
        } else if (nk > 6 && i % nk == 4) {
            for (u8 &x : t) x = T.sbox[x];
        }
        for (int k = 0; k < 4; k++) rk[4 * i + k] = u8(rk[4 * (i - nk) + k] ^ t[k]);
    }
}

static void aes_decrypt_block(const u8 *rk, int nr, const u8 in[16], u8 out[16]) {
    const AesTables &T = aes();
    u8 s[16];
    for (int i = 0; i < 16; i++) s[i] = u8(in[i] ^ rk[16 * nr + i]);
    for (int round = nr - 1; round >= 0; round--) {
        // InvShiftRows (state is column-major: s[r + 4c]) and InvSubBytes.
        u8 t[16];
        for (int r = 0; r < 4; r++)
            for (int c = 0; c < 4; c++) t[r + 4 * ((c + r) % 4)] = T.inv[s[r + 4 * c]];
        for (int i = 0; i < 16; i++) s[i] = u8(t[i] ^ rk[16 * round + i]);
        if (round == 0) break;
        for (int c = 0; c < 4; c++) {  // InvMixColumns
            const u8 a0 = s[4 * c], a1 = s[4 * c + 1], a2 = s[4 * c + 2], a3 = s[4 * c + 3];
            s[4 * c] = u8(mul(a0, 14) ^ mul(a1, 11) ^ mul(a2, 13) ^ mul(a3, 9));
            s[4 * c + 1] = u8(mul(a0, 9) ^ mul(a1, 14) ^ mul(a2, 11) ^ mul(a3, 13));
            s[4 * c + 2] = u8(mul(a0, 13) ^ mul(a1, 9) ^ mul(a2, 14) ^ mul(a3, 11));
            s[4 * c + 3] = u8(mul(a0, 11) ^ mul(a1, 13) ^ mul(a2, 9) ^ mul(a3, 14));
        }
    }
    std::memcpy(out, s, 16);
}

static void aes_encrypt_block(const u8 *rk, int nr, const u8 in[16], u8 out[16]) {
    const AesTables &T = aes();
    u8 s[16];
    for (int i = 0; i < 16; i++) s[i] = u8(in[i] ^ rk[i]);
    for (int round = 1; round <= nr; round++) {
        u8 t[16];  // SubBytes and ShiftRows
        for (int r = 0; r < 4; r++)
            for (int c = 0; c < 4; c++) t[r + 4 * c] = T.sbox[s[r + 4 * ((c + r) % 4)]];
        if (round < nr)
            for (int c = 0; c < 4; c++) {  // MixColumns
                const u8 a0 = t[4 * c], a1 = t[4 * c + 1], a2 = t[4 * c + 2], a3 = t[4 * c + 3];
                s[4 * c] = u8(mul(a0, 2) ^ mul(a1, 3) ^ a2 ^ a3);
                s[4 * c + 1] = u8(a0 ^ mul(a1, 2) ^ mul(a2, 3) ^ a3);
                s[4 * c + 2] = u8(a0 ^ a1 ^ mul(a2, 2) ^ mul(a3, 3));
                s[4 * c + 3] = u8(mul(a0, 3) ^ a1 ^ a2 ^ mul(a3, 2));
            }
        else
            std::memcpy(s, t, 16);
        for (int i = 0; i < 16; i++) s[i] ^= rk[16 * round + i];
    }
    std::memcpy(out, s, 16);
}

// CBC decryption with the IV given; `pad`: remove valid PKCS#5 padding.
static std::vector<u8> aes_cbc_decrypt(const u8 *key, int nk, const u8 iv[16], const u8 *in, size_t n, bool pad) {
    u8 rk[240];
    aes_expand(key, nk, rk);
    const size_t nb = n / 16;
    std::vector<u8> out(nb * 16);
    const u8 *prev = iv;
    for (size_t b = 0; b < nb; b++) {
        const u8 *blk = in + 16 * b;
        aes_decrypt_block(rk, nk + 6, blk, out.data() + 16 * b);
        for (int i = 0; i < 16; i++) out[16 * b + size_t(i)] ^= prev[i];
        prev = blk;
    }
    if (pad && !out.empty()) {
        const u8 pv = out.back();
        if (pv >= 1 && pv <= 16 && pv <= out.size()) {
            bool ok = true;
            for (size_t i = out.size() - pv; i < out.size(); i++) ok &= out[i] == pv;
            if (ok) out.resize(out.size() - pv);
        }
    }
    return out;
}

std::vector<u8> aes_cbc_encrypt_nopad(const u8 *key, int nk, const u8 iv[16], const u8 *in, size_t n) {
    u8 rk[240];
    aes_expand(key, nk, rk);
    std::vector<u8> out(n / 16 * 16);
    u8 prev[16];
    std::memcpy(prev, iv, 16);
    for (size_t b = 0; b < n / 16; b++) {
        u8 x[16];
        for (int i = 0; i < 16; i++) x[i] = u8(in[16 * b + size_t(i)] ^ prev[i]);
        aes_encrypt_block(rk, nk + 6, x, out.data() + 16 * b);
        std::memcpy(prev, out.data() + 16 * b, 16);
    }
    return out;
}

std::vector<u8> aes256_cbc_decrypt(const u8 key[32], const u8 *in, size_t n) {
    if (n < 32) return {};
    return aes_cbc_decrypt(key, 8, in, in + 16, n - 16, true);
}

std::vector<u8> aes128_cbc_decrypt(const u8 key[16], const u8 *in, size_t n) {
    if (n < 32) return {};  // IV plus at least one block
    return aes_cbc_decrypt(key, 4, in, in + 16, n - 16, true);
}

// ------------------------------------------------------------------------------------------ the handler

static const u8 kPad[32] = {0x28, 0xBF, 0x4E, 0x5E, 0x4E, 0x75, 0x8A, 0x41, 0x64, 0x00, 0x4E, 0x56, 0xFF, 0xFA, 0x01, 0x08,
                            0x2E, 0x2E, 0x00, 0xB6, 0xD0, 0x68, 0x3E, 0x80, 0x2F, 0x0C, 0xA9, 0xFE, 0x64, 0x53, 0x69, 0x7A};

std::vector<u8> standard_key(int r, size_t len, std::string_view o, i32 p, std::string_view id0, bool encrypt_metadata) {
    std::vector<u8> m(kPad, kPad + 32);
    for (size_t i = 0; i < 32; i++) m.push_back(i < o.size() ? u8(o[i]) : 0);
    for (int i = 0; i < 4; i++) m.push_back(u8(u32(p) >> (8 * i)));
    m.insert(m.end(), id0.begin(), id0.end());
    if (r >= 4 && !encrypt_metadata) for (int i = 0; i < 4; i++) m.push_back(0xFF);
    auto h = md5(m.data(), m.size());
    len = std::min<size_t>(std::max<size_t>(len, 5), 16);
    if (r >= 3)
        for (int i = 0; i < 50; i++) h = md5(h.data(), len);
    return std::vector<u8>(h.begin(), h.begin() + i64(r >= 3 ? len : 5));
}

// Algorithm 2.B of ISO 32000-2 (R 6; R 5 is one SHA-256) for `pw` (UTF-8, at most 127 bytes), an 8-byte salt and
// the 48-byte /U string (when checking the owner password; empty otherwise).
static std::vector<u8> hash_2b(int r, std::string_view pw, std::string_view salt, std::string_view udata) {
    std::vector<u8> in(pw.begin(), pw.end());
    in.insert(in.end(), salt.begin(), salt.end());
    in.insert(in.end(), udata.begin(), udata.end());
    std::vector<u8> k = sha256(in.data(), in.size());
    if (r < 6) return k;
    for (int round = 0;;) {
        std::vector<u8> k1;
        k1.reserve(64 * (pw.size() + k.size() + udata.size()));
        for (int i = 0; i < 64; i++) {
            k1.insert(k1.end(), pw.begin(), pw.end());
            k1.insert(k1.end(), k.begin(), k.end());
            k1.insert(k1.end(), udata.begin(), udata.end());
        }
        const std::vector<u8> e = aes_cbc_encrypt_nopad(k.data(), 4, k.data() + 16, k1.data(), k1.size());
        // The first 16 bytes of E as a number modulo 3 (256 = 1 mod 3: the sum of the bytes).
        unsigned m = 0;
        for (int i = 0; i < 16; i++) m += e[size_t(i)];
        m %= 3;
        k = m == 0 ? sha256(e.data(), e.size()) : sha512(e.data(), e.size(), m == 1 ? 384 : 512);
        round++;
        if (round >= 64 && int(e.back()) <= round - 32) break;
    }
    k.resize(32);
    return k;
}

std::vector<u8> standard_key_aes256(int r, std::string_view o, std::string_view u, std::string_view oe,
                                    std::string_view ue) {
    if (o.size() < 48 || u.size() < 48 || oe.size() < 32 || ue.size() < 32) return {};
    const std::string_view pw;  // the empty password
    const u8 zero_iv[16] = {};
    auto eq = [](const std::vector<u8> &a, std::string_view b) { return a.size() >= 32 && std::memcmp(a.data(), b.data(), 32) == 0; };
    std::string_view ikey_salt = u.substr(40, 8), udata, wrapped = ue;
    if (!eq(hash_2b(r, pw, u.substr(32, 8), {}), u) && eq(hash_2b(r, pw, o.substr(32, 8), u.substr(0, 48)), o)) {
        ikey_salt = o.substr(40, 8);  // the empty owner password
        udata = u.substr(0, 48);
        wrapped = oe;
    }
    const std::vector<u8> ik = hash_2b(r, pw, ikey_salt, udata);
    return aes_cbc_decrypt(ik.data(), 8, zero_iv, reinterpret_cast<const u8 *>(wrapped.data()), 32, false);
}

std::vector<u8> Crypt::object_key(i64 num, u32 gen, Method m) const {
    std::vector<u8> b = key;
    for (int i = 0; i < 3; i++) b.push_back(u8(u64(num) >> (8 * i)));
    for (int i = 0; i < 2; i++) b.push_back(u8(gen >> (8 * i)));
    if (m == AESV2) for (char c : std::string_view("sAlT")) b.push_back(u8(c));
    auto h = md5(b.data(), b.size());
    return std::vector<u8>(h.begin(), h.begin() + i64(std::min<size_t>(key.size() + 5, 16)));
}

std::vector<u8> Crypt::decrypt(i64 num, u32 gen, Method m, const u8 *p, size_t n) const {
    if (m == None) return std::vector<u8>(p, p + n);
    if (m == AESV3) return key.size() == 32 ? aes256_cbc_decrypt(key.data(), p, n) : std::vector<u8>{};
    const auto k = object_key(num, gen, m);
    if (m == RC4) {
        std::vector<u8> out(n);
        rc4(k.data(), k.size(), p, n, out.data());
        return out;
    }
    if (k.size() < 16) return {};
    return aes128_cbc_decrypt(k.data(), p, n);
}

}  // namespace parrocha
