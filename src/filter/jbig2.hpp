// JBIG2Decode (ISO 32000-1 §7.4.7): ITU-T T.88 | ISO/IEC 14492 bi-level images.
#pragma once
#include "../base/base.hpp"

namespace parrocha {

// Decodes one page of a JBIG2 stream into packed 1-bit rows (MSB first, stride ceil(width / 8)) in the PDF sense:
// a black JBIG2 pixel (1) comes out as sample 0, white as 1.
//   in:      the image stream: the PDF embedded organisation (a sequence of segments, no file header).
//   file_header: accept a stream that starts with the JBIG2 file header (sequential or random-access
//            organisation, T.88 Annex D). A PDF may not carry one: without the flag, such a stream is an error.
//   globals: the decoded /JBIG2Globals stream (segments not associated with a page, decoded first), or empty.
//   page:    the page number to decode; 0 = the first page information segment found.
// Every segment type is handled: generic regions (MMR and arithmetic, templates 0-3, TPGDON, AT pixels),
// generic refinement regions (templates 0-1, TPGRON), symbol dictionaries (arithmetic and Huffman, refinement
// and aggregation, retained coding contexts), text regions (all reference corners, transposition, refinement),
// pattern dictionaries and halftone regions, standard and custom Huffman tables, intermediate / immediate /
// lossless regions, the five combination operators, striped pages of unknown height. Damaged data yields the page
// as decoded so far; Err::Corrupt when no page information segment decodes. Never reads past `in` or `globals`;
// Err::Budget when the page exceeds max_out bytes (memory and work while decoding are bounded from it too).
Result<std::vector<u8>> jbig2_decode(Bytes in, Bytes globals, u64 max_out, int *width = nullptr, int *height = nullptr,
                                     u32 page = 0, bool file_header = false);

}  // namespace parrocha
