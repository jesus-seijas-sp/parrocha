// CCITTFaxDecode (ISO 32000-1 §7.4.6; ITU-T T.4 / T.6).
#pragma once
#include "../base/base.hpp"

namespace parrocha {

// The /DecodeParms of a CCITTFaxDecode filter, with the PDF defaults.
struct CcittParams {
    int k = 0;                        // <0: pure 2-D (G4); 0: 1-D MH (G3); >0: mixed 1-D/2-D (G3 2-D)
    int columns = 1728;               // pixels per row
    int rows = 0;                     // 0: decode until EOFB / end of data
    bool black_is_1 = false;          // false: a black pixel is bit 0 (PDF default), white is bit 1
    bool encoded_byte_align = false;  // each encoded row starts on a byte boundary
    bool end_of_block = true;         // data ends with EOFB (K<0) or RTC (K>=0)
    bool end_of_line = false;         // each row is preceded by an EOL code
};

// Decodes into packed 1-bit rows (MSB first, stride ceil(columns/8), padding bits of the last byte are
// white). Stops at EOFB/RTC, after `rows` rows (if > 0), or at the end of the data. Broken data yields the
// rows decoded so far (a row broken midway is completed with its current color); Err::Corrupt only when
// not even one row decoded. Never reads past `in`; Err::Budget if the output would exceed max_out bytes
// (rows > 0) — with rows == 0 the rows that fit are returned once the budget is reached.
// The result may hold fewer than `rows` rows: callers pad. bits_used (optional): the input bits consumed (JBIG2
// halftone bitplanes are MMR blocks one after another).
Result<std::vector<u8>> ccitt_decode(Bytes in, const CcittParams &p, u64 max_out, size_t *bits_used = nullptr);

}  // namespace parrocha
