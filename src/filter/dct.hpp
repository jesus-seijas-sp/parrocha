// DCTDecode (ISO 32000-1 §7.4.8): baseline / extended-sequential Huffman JPEG (ITU-T T.81).
#pragma once
#include "../base/base.hpp"

namespace parrocha {

// Decodes an 8-bit sequential or progressive Huffman JPEG (SOF0 / SOF1 / SOF2) with 1, 3 or 4 components and any sampling
// factors into interleaved 8-bit samples, row after row, width * ncomp bytes per row:
//   1 component: gray. 3: RGB (YCbCr converted unless the transform is off). 4: CMYK as stored (YCCK
//   converted to CMYK when the transform is on; Adobe CMYK JPEGs usually store inverted values: callers
//   apply their /Decode as usual).
// color_transform: the /DecodeParms /ColorTransform value, -1 when absent. An Adobe APP14 marker's
// transform flag wins over it (as in Acrobat); without either, 3 components are YCbCr and 4 are CMYK.
// Chroma upsampling: 2x1 and 2x2 use libjpeg's "fancy" triangle filter, other ratios replicate.
// Lossless, hierarchical, arithmetic-coded and 12-bit JPEGs yield Err::Unsupported. Damaged entropy data
// yields the image with the undecodable blocks left flat; Err::Corrupt only when no scan decoded.
// Never reads past `in`; Err::Budget when width * height * ncomp exceeds max_out.
Result<std::vector<u8>> dct_decode(Bytes in, u64 max_out, int *width = nullptr, int *height = nullptr,
                                   int *ncomp = nullptr, int color_transform = -1);

}  // namespace parrocha
