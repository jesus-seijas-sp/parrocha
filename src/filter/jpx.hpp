// JPXDecode (ISO 32000-1 §7.4.9): JPEG 2000 Part 1 (ITU-T T.800 | ISO/IEC 15444-1), a bare codestream or a JP2 file.
#pragma once
#include "../base/base.hpp"

namespace parrocha {

enum class JpxColor : u8 { Gray, RGB, CMYK, Other };

struct JpxInfo {
    int width = 0, height = 0;
    int ncolor = 0;        // colour channels per output pixel
    bool alpha = false;    // one more channel after them: opacity (a JP2 cdef opacity channel)
    JpxColor color = JpxColor::Other;  // from the JP2 colr box (sYCC is converted to RGB), else by channel count
    int bpc = 8;           // precision of the first component as coded
    bool palette = false;  // the JP2 file maps its components through a palette
};

struct JpxOptions {
    // The caller supplies an Indexed colour space: no JP2 palette, and component values of up to 8 bits are
    // returned as coded (indices), not rescaled to 0..255.
    bool indexed = false;
    // When > 0: the largest width and height the caller will draw the image at. Resolution levels finer than
    // needed for twice that size are not decoded (the image comes out smaller, in the same unit square).
    int max_w = 0, max_h = 0;
};

// Decodes into interleaved 8-bit samples, row after row, width * (ncolor + alpha) bytes per row. Supports every
// Part 1 codestream feature: tiles and tile-parts, the five progression orders and POC, precincts, PPM / PPT,
// SOP / EPH, all code-block styles, both wavelets, derived / expounded quantization, RCT / ICT, region of
// interest (max-shift), subsampled components (upsampled by replication) and precisions of 1 to 38 bits (scaled
// to 8). JP2 boxes: colr (enumerated or ICC: the profile's colour space signature), pclr + cmap, cdef.
// Damaged or truncated data yields what decoded (missing code-blocks are flat); Err::Corrupt when the main
// header cannot be read. Never reads past `in`; Err::Budget when width * height * channels exceeds max_out.
Result<std::vector<u8>> jpx_decode(Bytes in, u64 max_out, JpxInfo *info = nullptr, const JpxOptions &opt = {});

}  // namespace parrocha
