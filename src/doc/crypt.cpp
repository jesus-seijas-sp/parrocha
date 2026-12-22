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

// ------------------------------------------------------------------------------------------ AES-128 (FIPS-197)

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

static void aes128_expand(const u8 key[16], u8 rk[176]) {
    const AesTables &T = aes();
    std::memcpy(rk, key, 16);
    u8 rcon = 1;
    for (int i = 16; i < 176; i += 4) {
        u8 t[4] = {rk[i - 4], rk[i - 3], rk[i - 2], rk[i - 1]};
        if (i % 16 == 0) {
            const u8 t0 = t[0];
            t[0] = u8(T.sbox[t[1]] ^ rcon); t[1] = T.sbox[t[2]]; t[2] = T.sbox[t[3]]; t[3] = T.sbox[t0];
            rcon = xt(rcon);
        }
        for (int k = 0; k < 4; k++) rk[i + k] = u8(rk[i - 16 + k] ^ t[k]);
    }
}

static void aes128_decrypt_block(const u8 rk[176], const u8 in[16], u8 out[16]) {
    const AesTables &T = aes();
    u8 s[16];
    for (int i = 0; i < 16; i++) s[i] = u8(in[i] ^ rk[160 + i]);
    for (int round = 9; round >= 0; round--) {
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

std::vector<u8> aes128_cbc_decrypt(const u8 key[16], const u8 *in, size_t n) {
    std::vector<u8> out;
    if (n < 32) return out;  // IV plus at least one block
    u8 rk[176];
    aes128_expand(key, rk);
    const size_t nb = (n - 16) / 16;
    out.resize(nb * 16);
    const u8 *prev = in;
    for (size_t b = 0; b < nb; b++) {
        const u8 *blk = in + 16 + 16 * b;
        aes128_decrypt_block(rk, blk, out.data() + 16 * b);
        for (int i = 0; i < 16; i++) out[16 * b + size_t(i)] ^= prev[i];
        prev = blk;
    }
    const u8 pad = out.back();
    if (pad >= 1 && pad <= 16 && pad <= out.size()) {
        bool ok = true;
        for (size_t i = out.size() - pad; i < out.size(); i++) ok &= out[i] == pad;
        if (ok) out.resize(out.size() - pad);
    }
    return out;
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
