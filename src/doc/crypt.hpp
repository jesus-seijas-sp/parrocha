// Standard security handler (ISO 32000-1 §7.6.3): RC4 and AES-128 with the empty user password.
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

struct Crypt {
    enum Method : u8 { None, RC4, AESV2 };
    Method stm = None, str = None;  // streams, strings
    std::vector<u8> key;            // the document key
    bool encrypt_metadata = true;
    // The key of object (num, gen) for `m`.
    std::vector<u8> object_key(i64 num, u32 gen, Method m) const;
    std::vector<u8> decrypt(i64 num, u32 gen, Method m, const u8 *p, size_t n) const;
};

// Algorithm 2 with the empty user password. `o` is /O, `p` is /P, `id0` the first /ID string.
std::vector<u8> standard_key(int r, size_t len, std::string_view o, i32 p, std::string_view id0, bool encrypt_metadata);

}  // namespace parrocha
