// Standard security handler (ISO 32000-1 §7.6.3, ISO 32000-2 §7.6.4): RC4, AES-128 and AES-256 with the empty
// user (or owner) password.
#pragma once
#include <array>
#include <string_view>
#include <vector>

#include "../base/base.hpp"

namespace parrocha {

std::array<u8, 16> md5(const u8 *p, size_t n);
void rc4(const u8 *key, size_t klen, const u8 *in, size_t n, u8 *out);
// AES-128-CBC with the IV in the first 16 bytes and PKCS#5 padding (removed when valid).
std::vector<u8> aes128_cbc_decrypt(const u8 key[16], const u8 *in, size_t n);
std::vector<u8> aes256_cbc_decrypt(const u8 key[32], const u8 *in, size_t n);
// AES-CBC encryption without padding (n rounded down to whole blocks); nk = 4 (AES-128) or 8 (AES-256).
std::vector<u8> aes_cbc_encrypt_nopad(const u8 *key, int nk, const u8 iv[16], const u8 *in, size_t n);
std::vector<u8> sha256(const u8 *p, size_t n);
std::vector<u8> sha512(const u8 *p, size_t n, int bits);  // bits 512 or 384

struct Crypt {
    enum Method : u8 { None, RC4, AESV2, AESV3 };
    Method stm = None, str = None;  // streams, strings
    std::vector<u8> key;            // the document key
    bool encrypt_metadata = true;
    // The key of object (num, gen) for `m`.
    std::vector<u8> object_key(i64 num, u32 gen, Method m) const;
    std::vector<u8> decrypt(i64 num, u32 gen, Method m, const u8 *p, size_t n) const;
};

// Algorithm 2 with the empty user password. `o` is /O, `p` is /P, `id0` the first /ID string.
std::vector<u8> standard_key(int r, size_t len, std::string_view o, i32 p, std::string_view id0, bool encrypt_metadata);

// Algorithm 2.A (R 5 and 6) with the empty password: the user's, or else the owner's. Empty if the strings are short.
std::vector<u8> standard_key_aes256(int r, std::string_view o, std::string_view u, std::string_view oe,
                                    std::string_view ue);

}  // namespace parrocha
