# parrocha

A PDF rendering engine written from scratch in C++23, built for speed first and fidelity second, with no
dependencies beyond the C++ standard library and POSIX. About 13,500 lines.

It was written to compete in [pdf-arena](https://github.com/devruso-php-caca/pdf-arena), a benchmark of PDF
engines on adversarial documents (huge page trees, gigapixel images, recursive tiling patterns, PostScript
functions with hundreds of thousands of operators, decompression bombs) scored on speed, interactivity,
fidelity, stability and conformance.

## Building

Requirements: CMake ≥ 3.25 and a C++23 compiler with `std::expected`: GCC ≥ 13, Apple clang from Xcode 15 or
later, or clang ≥ 19 (clang 18 and older cannot use libstdc++'s `<expected>`).

```sh
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release
cmake --build build -j
build/parrocha_tests        # unit tests
```

### Tuned per architecture

| Target | Code generation |
| --- | --- |
| x86-64 | `-march=x86-64-v3` (AVX2, FMA, BMI2; Haswell 2013 or later, any Zen) plus hand-written AVX2 kernels for type 4 functions |
| ARM64 (Apple Silicon) | `-mcpu=apple-m1` (runs on every M-series chip); NEON kernels come from clang's auto-vectorizer, the scalar kernels being written branch-free for it |
| ARM64 (Linux) | baseline ARMv8 + NEON |

Options:

- `-DPARROCHA_NATIVE=ON`: tune for the build machine (`-march=native` / `-mcpu=native`).
- `-DPARROCHA_PORTABLE=ON`: baseline ISA only (on x86-64, compiles the same code paths an ARM64 build uses).
- `-DPARROCHA_FETCH_FONTS=ON`: download the URW base-35 fonts (see below) and use them by default.
- `-DPARROCHA_FONT_DIR=/path`: use an existing copy of those fonts.
- `-DPARROCHA_SANITIZE=ON`: AddressSanitizer + UBSan build.

Arithmetic gives the same results on every target: no floating-point contraction, and the SIMD kernels do the
scalar operations in the same order. Only libm calls (`pow`, `exp`, `atan2`...) may differ in the last bit
between C libraries.

On macOS the rendering threads ask for the user-interactive QoS class, and work is split across all cores,
efficiency cores included (work is handed out in small pieces, so a slower core takes fewer). `PARROCHA_PCORES=1`
keeps to the performance cores (`hw.perflevel0.logicalcpu`); `PARROCHA_THREADS=N` sets the count.

`cmake/aarch64-linux-clang.cmake` cross-compiles for ARM64 Linux, to check ARM builds from an x86-64 machine
(run the result under `qemu-aarch64`).

### Fonts

PDFs that use the 14 standard fonts without embedding them are drawn with the URW base-35 clones (Type 1 +
AFM). They are looked up in `$PARROCHA_FONTS`, then the directory fixed at build time, then
`/usr/share/fonts/type1/urw-base35` (Debian/Ubuntu package `fonts-urw-base35`) and other usual places.

## Usage

The `parrocha` executable speaks pdf-arena's adapter protocol:

```sh
parrocha FILE.pdf SIDE_PX PREFIX PAGE [PAGE...]
```

It opens the file, renders each page so that its longer side is `SIDE_PX` pixels, writes `PREFIX_pN.ppm`,
and prints one JSON line per step with its time (`{"paso":"abrir",...}`, `{"paso":"pagina","n":1,"s":0.012,...}`).

`PARROCHA_TRAZA=1` prints a trace of what the engine did and where the time went.

## How it works

- **Document**: the file is memory-mapped. Cross-reference tables and streams are read lazily into page-backed
  tables (untouched entries cost no memory); big xref streams are inflated and parsed in parallel; object
  streams are found with a byte map over the xref and decoded on demand; the page tree is walked through a
  compact index, so page 1,000,000 of a 2-million-page file opens in a fraction of a second. Deep trees build
  that index over every object stream in parallel (headers, inflate and scan on the workers; most page dicts
  are recognised from their bytes without a parse), and chain-shaped trees place each node at its depth, so
  a page is reached by a jump after a sequential check of the links. The index's prefilter classifies each
  object in one branch-free pass over its names, page-tree dicts are scanned with token boundaries from SIMD
  masks (`PARROCHA_NOPEEKMASK=1`: byte loops), kids are kept as 4-byte object numbers in reserved tables, and
  the document's parallel phases run on the persistent worker pool (`PARROCHA_NODOCPOOL=1`: threads per
  phase). Once the page is found, the object streams holding it, its inherited attributes and its resource
  graph are decoded in parallel waves instead of one by one as the renderer asks (`PARROCHA_NOPREFETCHOBJ=1`).
  Damaged files: when the cross-reference data reads but the catalog, the encryption dictionary or the page tree
  cannot be reached through it, the table is rebuilt from the objects in the file (a key already derived is
  kept). Page boxes resolve indirect numbers; an empty box falls back to Letter; a catalog whose `/Pages` names a
  page uses that page's parent.
- **Filters**: an own inflate (table-driven, two interleaved decode chains, parallel decoding of large streams
  split at block boundaries, release of consumed pages), CCITT G3/G4, baseline and progressive JPEG, JPEG 2000
  and JBIG2 (below), LZW, ASCII85/hex, run-length, PNG/TIFF predictors. In the parallel inflate, block boundaries are found with a
  64-positions-at-a-time filter and a table Kraft sum before the full check (`PARROCHA_NOFASTPROBE=1` tests
  every bit the old way), the last stretch of the stream is cut into quarter-size zones so all threads finish
  together (`PARROCHA_NOTAILZONES=1`), and a huge image samples its few needed bytes straight from the
  window-marker output instead of converting every row it touches to bytes (`PARROCHA_NORAWDELIVER=1`); the
  image's per-pixel averaging runs in the row bands that bucketed its samples, in the same summation order
  (`PARROCHA_NOPARAVG=1` runs the bands one after another). A streamed content stream takes its window-marker
  output resolved straight into place, 32 bytes at a time with AVX2 (`PARROCHA_NOFEED16=1`: converted to a
  scratch piece and copied); on ARM64, 32 at a time with NEON where none is a marker and without a branch where
  some are (`PARROCHA_NONEONMARKERS=1`: one by one); so does a big mesh stream (`PARROCHA_NOBIGSTREAM16=1`).
  When a page streams one of its content streams, it streams its other plain-Flate parts too instead of decoding
  them before the first operator (`PARROCHA_NOSTREAMSMALL=1`). The zone buffers of a
  parallel inflate are freed by a detached thread instead of before it returns (~2 ms; `PARROCHA_NOASYNCFREE=1`).
  A huge image with a PNG predictor (8-bit samples) is undone as it streams: each zone of the parallel inflate
  undoes its rows from its first row that does not use the row above (None or Sub), and only the rows that
  have samples or that a sampled row below depends on; the rows before that wait for the zones ahead and are
  undone in order. Exact (same bytes as the sequential decoder); if rows that all use the row above pile up
  past 256 MB, the stream is decoded again on one thread (`PARROCHA_NOPINFLATE=1` always does).
  The result is identical either way.
  JPEG 2000 (`JPXDecode`, written from ITU-T T.800): bare codestreams and JP2 files (colr enumerated or ICC,
  pclr + cmap palettes, cdef channel definitions and opacity). Tiles and tile-parts, the five progression
  orders and POC, precincts, PPM / PPT, SOP / EPH, multiple layers, every code-block style (bypass, context
  reset, termination on every pass, vertically causal, segmentation symbols), MQ decoder and EBCOT passes,
  5/3 integer and 9/7 float inverse wavelets, derived and expounded quantization, max-shift ROI, RCT / ICT,
  subsampled components (replicated) and any precision (scaled to 8 bits). Code-blocks decode in parallel; an
  image drawn at less than half its size skips the resolution levels it does not need (their packets are
  parsed, not decoded). When the image has no `/ColorSpace`, the JPEG 2000 data gives it (gray, RGB, CMYK,
  sYCC converted to RGB); `/SMaskInData` takes the opacity channel as the soft mask; with an `/Indexed`
  colour space the component values are the indices (the file's palette is not applied). Damaged data
  draws what decoded.
  JBIG2 (`JBIG2Decode`, written from ITU-T T.88): the embedded organisation with `/JBIG2Globals` decoded first;
  generic regions (MMR through the CCITT G4 decoder, and MQ arithmetic with templates 0-3, TPGDON and AT
  pixels), generic refinement (templates 0-1, TPGRON), symbol dictionaries (arithmetic and Huffman,
  refinement/aggregate coding, exported symbols, retained coding contexts), text regions (all four reference
  corners, transposed, refined instances, Huffman symbol ID tables), pattern dictionaries and halftone regions,
  the standard Huffman tables B.1-B.15 and custom tables, intermediate / immediate / lossless regions and the
  five combination operators, striped pages of unknown height. Memory and work are bounded by the image size;
  damaged data draws what decoded. A stream that starts with a JBIG2 file header is rejected (a PDF may not
  carry one, and PDFium and PDFKit draw nothing for it). Not yet: the 2003 amendment's extended generic templates and
  colour extension. Standard security handler with the
  empty user password (RC4 and AES-128, `/V` 1, 2 and 4; AES-256, `/V` 5 with `/R` 5 or 6, with the
  ISO 32000-2 hash and SHA-256/384/512 written from FIPS 180-4; the owner password is tried when the user
  password is not empty). A file whose encryption dictionary is unusable even after the repair is read as
  unencrypted, as MuPDF, PDFium and PDFKit do.
  An xref entry whose offset does not hold its object is looked up again among the object headers found by a
  scan of the file (`PARROCHA_NOOBJRESCAN=1`: the object is missing), and a classic xref subsection that
  claims to start at 1 but whose first entry is the free head `0 65535 f` is read as starting at 0
  (`PARROCHA_NOXREFSHIFT=1`: as written).
- **Content**: a pipelined lexer (chunks lexed in parallel, stitched in order; each run of numbers arrives with its
  operator as one token, already converted, and a run of path construction operators `m l c v y h re` with exactly
  their operands as one token the interpreter applies in a tight loop: `PARROCHA_NOPATHRUN=1` turns that off;
  a text block of the common form `BT /F s Tf (Tm | Td) (Tj | TJ) ET` is marked by a header so the interpreter
  applies it at once, with the same calls as its tokens one by one: `PARROCHA_NOTEXTBLOCK=1` turns that off)
  feeds the interpreter, which
  records paths, text, images and shadings into display-list batches painted by a separate thread while parsing
  continues. Between the two, job threads prepare each batch (flattening fills, the coverage of sub-pixel shapes,
  the dust boxes of strings of sub-pixel glyphs) so the painter only composites, in order
  (`PARROCHA_NOPREP=1`, `PARROCHA_NOTEXTDEFER=1`); a large hairline stroke is deposited on a job thread in
  parallel row bands while the interpreter goes on (`PARROCHA_NOHAIRASYNC=1`); a band where at least 1 pixel in 32 has
  ink is read row by row instead of sorting its touched pixels (`PARROCHA_NOHAIRSCAN=1`). The result is identical
  either way. The pipe's workers keep each number as its value until a keyword takes it (no token per number).
- **Pages of stray dots**: a streamed page whose first 64 KiB are only dot strokes (`x y m x y l S`, round caps,
  under ¼ px: see the dot row of the level-of-detail table) and the operators that set their state is scanned in
  parallel: workers cut the content after an `S` into 2 MiB chunks and parse each into runs of dot points and the
  operators between them (an own number parser, 8 digits at a time, giving the lexer's doubles); the interpreter
  applies the operators in order and hands each run to the workers, which count its dots per pixel. A batch's dots
  all have the same ink area, so its sums are the same added in any order; each batch is painted once counted, in
  order. Anything else (text, fills, strings, names other than a device colour space, a dot of another size in
  the same batch, wider dots) ends the scan where its operands start and the interpreter goes on from there as
  usual, with the open batch handed over. More inflate threads and a longer lead serve the scan
  (`PARROCHA_DOT_THREADS`, `PARROCHA_DOT_INFLATE`). `PARROCHA_NODOTPIPE=1` turns it off; the result is identical
  either way.
- **Rasteriser**: anti-aliased scan conversion into span masks, non-zero and even-odd, with clip intersection
  on spans; 8-bit RGBA compositing with all PDF blend modes (including over transparent backdrops, per
  ISO 32000 §11.3.6), soft masks (with `/BC` and `/TR`) and transparency groups rendered as textures (knockout
  groups replace instead of composite; a non-isolated group with a non-Normal blend inside, in its own resources
  or the ones it inherits, is painted in place, and so is a plain form with one, such as a highlight
  annotation's `/Multiply` appearance: `PARROCHA_NOPLAINBM=1` textures plain forms as before). A soft mask set by `gs` is replaced by the next one and removed
  by `/SMask /None`: it is part of the clip, so it is taken out by going back to the clip before it, while no
  other clip came after it (`PARROCHA_NOSMASKNONE=1`: never removed). Round joins and caps wind like the rest of
  the stroke in any matrix (`PARROCHA_OLDCIRCLE=1`: against it where the matrix flips y, which left holes).
  `B`, `B*`, `b` and `b*` with transparency in effect paint one object (§11.7.4.4): the fill only outside the
  stroke's outline (its coverage times one minus the stroke's), then the stroke, so the fill does not show through
  it (`PARROCHA_NOFILLSTROKEKO=1`: the fill and then the stroke over it).
  Consecutive glyphs of one colour are filled together, but a glyph wound the other way from the ones before it
  (a TrueType font after a Type 1 one, or a mirrored matrix) starts a new fill: in one nonzero fill an overlap of
  the two would cancel to a hole (`PARROCHA_NOWINDBATCH=1`: they join). A path or a `W` a form leaves unpainted
  ends with the form instead of clipping or filling what the caller draws next (`PARROCHA_NOFORMPATHEND=1`: it
  carries on).
  A soft mask without `/BC` over a DeviceCMYK group has a white backdrop, zero in every component of the group's
  space (`PARROCHA_NOBCCMYK=1`: black). An image whose soft mask is finer than it is drawn on the mask's grid
  (`PARROCHA_NOSMASKRES=1`: the mask is sampled at the image's resolution). An XObject or annotation whose `/OC`
  is off is not drawn (`PARROCHA_NOXOBJOC=1`: drawn). A `/Mask` image without `/ImageMask true` is read as a soft
  mask, its samples the opacity (`PARROCHA_NOMASKASSOFT=1`: a stencil).
  Image soft masks, stencil and colour-key masks; optional content with OCMD policies and visibility expressions;
  text render modes 4-7 (text as clip); annotation appearances (`/AP /N`, placed by Algorithm 8.1).
  Consecutive fills of one colour paint together: where their coverages at a pixel add up to at most 1 they
  cannot overlap there, so their ink adds instead of compositing, and shapes that only touch leave no seam
  where their anti-aliased edges meet (`PARROCHA_NOSEAMLESS=1` composites each fill on its own).
  Queued fills are rasterised and painted in one parallel job over row bands. A fill that takes the sparse
  walk and has no clip keeps only its edges, with x checkpoints where the bands' row chunks start: each band
  produces that fill's rows itself, the same cells in the same order as the whole walk, and adds them straight
  to the run's per-pixel sums, with no span mask per fill (a thousand page-long dashed strokes made ~40 MB of
  them; `PARROCHA_NOBANDRASTER=1` keeps the masks). A run's inks are blended into an opaque canvas pixel by
  pixel, eight at a time with AVX2, instead of through one-pixel spans (`PARROCHA_NOINKROW=1`: spans). A queue
  of a few small fills (under 64k pixels of boxes) is drained without waking the workers
  (`PARROCHA_NOSERIALDRAIN=1`: on the pool).
- **Nested clips**: a page made of many nested clips, each followed by an opaque fill, is point-sampled: each
  sample takes the colour of the last fill before the clip that removes it (`PARROCHA_NONESTED=1` draws it
  normally). The clips are replayed in parallel row bands. A convex clip is not binned into the bands: each band
  finds its rows' crossings on the polygon's two y-monotone chains, from bounds computed in one walk up each chain
  (`PARROCHA_NOCHAINS=1` bins every edge); the interpreter prepares the next clips while it waits for a replay
  (`PARROCHA_NC_NOHELP=1`). A clip close to a circle gets a disk inside it and an annulus holding its boundary:
  rows whose live samples are inside the disk keep them, and most other rows learn their crossings' sample
  columns from the annulus; only rows it leaves undecided read the polygon, one chain when one side is settled
  (`PARROCHA_NC_NODISK=1` reads the polygon for every row). Clips are flattened and classified (convex, disk)
  four points at a time (`PARROCHA_NC_NOSIMD=1`: one at a time). The result is identical either way.
  A clip that crosses a sample row more than twice (a star, a shape with notches) is taken too: its inside on
  the row, by its own rule (`W` non-zero, `W*` even-odd), is intersected with the row's live samples, and when
  that leaves several pieces the row keeps their hull and the gaps between them as holes, which are painted
  once and skipped afterwards (at most 64 a row; past that, or past 32 crossings, the page is drawn the general
  way). Before, such a clip sent the whole page to the general path: the onion with star rounds (seed
  164844808, 1008 px) 5.6 s and 2.43 from the arena's answer, now 0.30 s and 0.10 (seed 201834951: 6.3 s and
  1.52, now 0.31 s and 0.07). `PARROCHA_NC_NOMULTI=1`: a row crossed more than twice leaves the model, as
  before.
- **Fonts**: Type 1 (with its charstring interpreter), CFF/Type 1C (both with seac accented composites), TrueType (with composite glyphs), Type 3,
  and CID-keyed composite fonts (embedded CMaps with mixed-width codespaces, vertical writing). A simple
  TrueType font's codes go through its Unicode cmap, (3,1), (3,10) or a platform-0 subtable
  (`PARROCHA_NOUNICMAP0=1`: (3,1) only); a (3,0) entry that maps to glyph 0 on purpose draws glyph 0
  (`PARROCHA_NOGID0=1`: never); a font without a usable cmap finds glyphs by name in its `post` table
  (`PARROCHA_NOPOSTNAMES=1`: code as glyph id). A font that is not embedded and not one of the 14, an embedded
  one that does not load or whose cmap table is broken, and a composite font that is not embedded (through its
  `/ToUnicode`) are drawn with a URW clone: a simple font of a standard name with that font, any other with one chosen by
  the descriptor's flags (fixed pitch, serif, else sans) and the name's style, each glyph stretched to the
  PDF's width, as MuPDF does (`PARROCHA_NOFONTSUBST=1`: not
  drawn). Glyph names resolve to Unicode through the names of the URW fonts (`src/content/glyph_names.inc`,
  read from the cmap and post tables of their TrueType versions). Codes outside a simple font's
  FirstChar..LastChar take the descriptor's `/MissingWidth` when it gives one (`PARROCHA_NOMISSINGWIDTH=1`:
  the program's width).
  A CFF CID font's Font DICTs may each carry their own `/FontMatrix` (`PARROCHA_NOFDMATRIX=1`: the top one for
  all); Type 2 `rmoveto`/`hmoveto`/`vmoveto` with extra operands take the top ones (`PARROCHA_NOMOVETOP=1`: the
  bottom ones). A Type 1 font that defines `/Subrs` more than once uses the first array
  (`PARROCHA_NOFIRSTSUBRS=1`: the last entry read wins). A CIDFontType0 whose program is a Type 1 (`/FontFile`)
  finds glyphs by index in CharStrings order, and a `/FontFile` that holds CFF is read as CFF
  (`PARROCHA_NOCIDTYPE1=1`: neither). An OpenType CFF filed as a CID font's `/FontFile2` draws its CFF outlines, each CID
  read as Unicode through the font's cmap when there is no `/CIDToGIDMap` (`PARROCHA_NOOTTO2=1`: substituted). CID 0 shown in a CID-keyed CFF font draws its `.notdef`
  (`PARROCHA_NOCID0=1`: nothing). A TrueType CID font's `/CIDToGIDMap` that sends a CID to glyph 0 draws glyph 0
  (`PARROCHA_NOGIDMAP0=1`: nothing). `/MacRomanEncoding` has its own names (`PARROCHA_NOMACROMAN=1`: the
  StandardEncoding names). TrueType glyphs stored out of `loca` order run to the end of `glyf`, as FreeType reads
  them (`PARROCHA_NOLOCAORDER=1`: empty). A Type 3 font without `/Resources` uses those of the content showing it
  (`PARROCHA_NOT3INHERIT=1`: none), and a glyph that starts with `d1` paints in the text colour, its own colour
  operators ignored (`PARROCHA_NOD1LOCK=1`: they apply). In vertical writing a TJ number moves the text down the
  column (`PARROCHA_NOVERTTJ=1`: across).
  A font that is not embedded is first looked for among the TrueType fonts installed on the system (the usual
  macOS and Linux font folders), by its name without subset prefix and PostScript tails, family and style
  matched against the file names, as PDFium, Poppler and PDFKit do: Impact, Arial Narrow, Times New Roman... A
  composite one reaches its glyphs through `/ToUnicode`. The result then depends on the fonts installed
  (`PARROCHA_NOSYSFONTS=1`: never; `PARROCHA_NOSYSALIAS=1`: the names the standard 14 alias, such as Arial or
  Times New Roman, keep their URW clone). A composite font that is not embedded and has no installed font takes
  the URW clone of a standard name before one chosen by its flags (`PARROCHA_NOCIDNAMESUBST=1`: by flags only).
  A simple TrueType font without `/Widths` advances each glyph by its own `hmtx` width (`PARROCHA_NOTTADVANCE=1`:
  zero). A simple TrueType font's glyph name `g<digits>` or `glyph<digits>` that the font does not know is that
  glyph index, as converters name the glyphs of fonts without a `post` table (`PARROCHA_NOGNAMES=1`: the code goes
  on to the cmaps).
- **Functions and shadings**: programs the compiler does not take (branches that leave different stack depths,
  the outputs being the values left on top) are interpreted point by point instead. Function-based shadings with
  any function type or colour space (Separation, DeviceN, Indexed) evaluate through the general function and colour
  path; meshes take a parametric /Function and special colour spaces; shading patterns take all seven types;
  a shading's /BBox clips it; patterns used inside a form map to the form's space.
  A function gives at most 16 outputs (one with more is refused as a syntax error); a stitching function or an
  array of functions evaluates each part into its own buffer and keeps its own count of outputs, so a member of
  an array with more than one output contributes its first (it wrote past the caller's buffer before).
  PostScript (type 4) functions are compiled to a register program (built from a
  hash-consed graph in which bitwise-exact identities are canonical: + and · commute, x − c = x + (−c), x + x = 2·x;
  so differently spelled copies of one step share one program; `PARROCHA_NOCANON=1`); comparisons that differ
  only on NaN (`a b gt` and `a b le not`) share a program in the units where a forward interval analysis of the
  unit sequence, from the Domain and refined by each test's outcome, proves no NaN reaches them (batches with a
  NaN input run the unmerged sequence; `PARROCHA_NONANMERGE=1` turns it off), with range
  analysis that moves integer-valued code to 32-bit integer lanes and SIMD kernels for the hot operators;
  long chains of `(c + a·b + k) mod p` with a small odd p run exactly in 16-bit Montgomery form (on x86-64 they
  also take `(c + a·m + k) mod p` steps with m a constant, leave a sum unreduced wherever a bound analysis proves
  every later use stays inside 16 bits, reduce with one mulhrs instead of Barrett where cheaper, and fold the
  constant k into an offset carried by the register where it is never multiplied by another register; long chains
  run on batches of 4072 lanes; `PARROCHA_NOLAZYCHAIN=1` turns all this off, `PARROCHA_NOCHAINOFF=1` only the
  offsets);
  the body of an iterated function (each unit's test and update) is compiled to a fused loop that keeps its
  registers in vector registers (NEON on ARM64, AVX2 on x86-64 Linux): same operations, same order, no FMA,
  checked bit for bit against the interpreter before use and never writable and executable at once
  (`PARROCHA_NOJIT=1` turns it off); on x86-64, a test built from +, −, ·, sin and cos is first settled with a
  short sine polynomial and a proven bound on its error, exactly only where that bound could change the outcome
  (the same result; `PARROCHA_NOSKIP=1` evaluates it exactly every time), and where every input of the test is
  within a magnitude fixed in advance the error bound is computed once, from that magnitude, instead of per lane
  (`PARROCHA_NOSTATICERR=1` tracks it per lane); cycle detection compares every period
  and moves its reference state at least every 32 periods (or a 32nd of the lane's age), so a lane that has
  fallen into a cycle stops soon after; when every counter of a run starts as a small integer (so that where a
  cycle is seen cannot change the counts) the reference state moves less often (`PARROCHA_NOFASTBRENT=1` keeps
  the schedule above), and on x86-64 a run of one unit is a single loop over 4 lanes kept in vector registers
  that also stops a lane at a fixed point the period it is reached and moves the reference state itself
  (`PARROCHA_NOJLOOP=1` turns it off); a run whose unit is the escape-time step z ← z² + c (recognised from
  the polynomials it computes, any spelling; taken while zx² + zy² < K, a counter adding a constant), whose z no
  later unit or output reads, closes a lane whose c is inside the main cardioid or the period-2 disc as soon as
  its z is near the attracting fixed point or 2-cycle: two discs around the cycle's points are shown to map into
  each other under the step as computed, its roundings bounded from its instructions, with the escape test true
  and every other test of the run and of what follows it (orbit traps) false on them, so the counter gets its
  full value at once; exact, not an approximation (lanes at or near the boundary, such as c = 1/4 or −3/4, fail
  the bounds and iterate as before; `PARROCHA_NOMANDEL=1` turns it off, `PARROCHA_NOMANDELTRAP=1` only for runs
  with other tests); where the run has no other test, a fixed point's disc is also tried as the lane loads,
  bounding how close z will be by the run's end (as teseo's `reaches_disk`, with these roundings), so lanes deep
  in the cardioid close without a step; on top of that, by default, two level-of-detail shortcuts taken from
  teseo (see Level of detail; `PARROCHA_NOMANDELMARGIN=1` leaves only the exact certificate); where the run has
  no other test, a lane still iterating after 256 periods with c in any other component of the interior (an
  attracting cycle of period up to 64) is closed the same way: its orbit's period is found from its first return
  within 1e-2, Newton on f^p(w) − w gives the cycle's points, and p discs around them are shown to map into each
  other under the step as computed (roundings bounded as above) with the escape test true on all of them, once z
  is in one (`PARROCHA_NOMANDELCYCLE=1` turns it off); lanes on the critical orbit are sorted for that once per
  batch, vectorised (`PARROCHA_NOQUICKLOAD=1`: one by one); before the 4-lane loop, lanes run their first 8
  periods 32 at a time through the fused pre/then kernels, so the many that finish within them never take a
  slot of the loop (`PARROCHA_NOPREPASS=1`); a unit whose test and outputs read one stack slot
  only (the colouring of an escape count) is evaluated once per value of that slot, when it is a small
  non-negative integer, and looked up (`PARROCHA_NOMEMO=1`); the program's scan for operators that tell +0 from
  −0 looks only at the tokens around the byte pairs they contain (`PARROCHA_NOFASTSCAN=1` tokenises it all);
  a function shading's workers composite the rows they computed onto the page as they finish them
  (`PARROCHA_NOROWPAINT=1`: one image of the whole shading, painted afterwards); the result is identical either way;
  shadings of types 1–7. Lattice (type 5) meshes are point-sampled in row bands in reverse painter's order (a
  set pixel is final). Coordinate fields of up to 16 bits are decoded through per-value tables of the same
  products and sums (`PARROCHA_NOMESHTAB=1`), built on their own thread while the stream is inflated (it also
  starts the worker pool; `PARROCHA_NOMESHTABASYNC=1` builds them first); each row's chunk ranges are measured on
  the parallel inflater's threads as the row is delivered (`PARROCHA_NOMESHFUSE=1` measures them afterwards),
  from each chunk's least and greatest raw 16-bit values when the coordinate tables are monotone (one lookup
  per bound; `PARROCHA_NOMESHRAWRANGE=1` looks up every vertex); colour components of up to 8 bits (gray, RGB)
  are decoded by table (`PARROCHA_NOMESHCTAB=1`); each band walks only the
  chunks that reach it, skips a chunk whose 8x8 pixel tiles are all set, and drops triangles whose box holds no
  pixel centre eight cells at a time before the per-triangle test (`PARROCHA_NOMESHCULL=1` walks every chunk,
  `PARROCHA_NOMESHPRE=1` keeps every triangle of a chunk). The result is identical either way.
- **Colour**: DeviceCMYK without a profile goes through a 9×9×9×9 grid sampled from PDFium's rendering
  (BSD-3-Clause), interpolated quadrilinearly, so it looks like it does in the mature readers instead of
  `1 − min(1, c + k)` (`PARROCHA_NAIVECMYK=1`). Separation and DeviceN take up to 32 colorants. CalRGB and
  CalGray go through their Gamma, Matrix and WhitePoint to sRGB (`PARROCHA_NOCAL=1`: as DeviceRGB / DeviceGray).
  Image masks take pattern fills; references inside /BBox and /Rect arrays are resolved.
- **Patterns**: coloured tiling patterns are sampled point by point through any depth of nesting, down to the
  level where a cell is smaller than a pixel, below which a cell contributes its exact average colour.
  When a pattern's step is a whole number of device pixels on both axes (no rotation or shear), one period of
  pixels is sampled and repeated (`PARROCHA_NOPATPERIOD=1` turns it off).
  Uncoloured tiling patterns (`/PaintType 2`) are drawn in the colour given with the pattern name, in the
  underlying space of `[/Pattern base]`; colour operators inside their cells are ignored. They take the tile path,
  not the point sampler.
  In deep zooms, where a few huge cells are drawn straight onto the page, cells whose box misses the filled
  area are not run at all (`PARROCHA_NOCELLCULL=1` runs them).
  A pixel whose footprint is not one colour is box-filtered: the exact area-weighted colour over the pixel's
  footprint. The footprint is cut by the cells and rectangles it crosses. Children larger than a quarter pixel
  (`PARROCHA_SAMPCUT`) are followed, and cells below the sampling level of detail are read from a 32×32
  summed-area table of the cell over 8 strips of each piece (`PARROCHA_SAMPSTRIPS`; 4, `PARROCHA_SAMPFINESTRIPS`,
  in the fills and table cells of the fine tables below): a strip is the box of its width at mid-height, so its
  slanted sides are steps (babel p1 at 1008 px: 0.41 with 4, 0.28 with 8, 0.24 with 16). On a deep nested zoom this
  is about 4× closer to an exact render than the 16 point samples and costs 2–2.5× the pattern's time, so,
  speed first, it is used where its cost is bounded: periodic fills (one period of pixels is shaded and
  repeated) and fills of up to 16,384 pixels (`PARROCHA_SAMPAREAPX`; 0: every fill). Larger non-periodic fills,
  such as a rotated far zoom, take the 16 samples, unless fine tables cover them: most of the filter's cost is
  in cells a few pixels across, so cells between the level of detail and 20 px (`PARROCHA_SAMPFINE`; 0: none)
  get, before the fill is shaded, a table of about 8 cells per pixel (`PARROCHA_SAMPFINET`), each the exact
  box integral of the cell's content, and the table convolved with the fill's pixel footprint (the footprint
  is the same for every pixel of an affine fill): a pixel whose footprint reaches such a cell whole takes the
  footprint's mean, interpolated between grid points, and one cut by the ops above integrates the table row
  by row (`PARROCHA_NOSAMPCONV=1`: always row by row). On babel's zoom (page 2) that is the filter's quality,
  dif 1.27 → 0.35, at the samples' speed. A polygon op made of convex subpaths whose boxes do not overlap
  (babel's cells: four rectangles, a disk and a triangle in one fill) is integrated exactly too: pieces are
  cut along its sides, and the summed-area and fine tables of its cells are built from exact integrals (seed
  164844808 at 1008 px: p1 dif 2.10 → 0.26, p2 1.25 → 0.32, both faster; seed 201834951 at 992 px: 1.99 →
  0.31 and 1.44 → 0.41). `PARROCHA_NOAREAPOLY=1`: such ops keep the samples, as before. Pixels with other
  polygon ops or see-through children keep the samples. `PARROCHA_NOSAMPAREA=1` turns the filter off
  (the 16 samples, as before). Opt-in, `PARROCHA_SAMPFINELOW=f`: cells from f px (in pixels, from the quarter
  pixel up) to the level of detail are read from fine tables too, instead of the summed-area table (babel p2
  at 1008 px, f = 0.25: one-thread time 0.12 → 0.095 s, dif 0.349 → 0.350).
  When the sampler compiles a pattern, the content streams of every type-1 pattern it can reach (4+ of them)
  are decoded in parallel beforehand (`PARROCHA_NOPATPREFETCH=1`: one by one as they are compiled), and the
  rectangle sets of the ops are built once per distinct path, in parallel, after the whole tree is read.
  The result is identical either way.
- **Dashes**: the part of a dashed segment farther from the canvas than the stroke can reach (half the width
  times the miter limit, plus 4 px) is not cut into dashes: the dash state where the segment comes into view
  follows from the distance travelled, so a line dashed to 10^9 pt off the page costs only its visible dashes
  (16.8 s → under 1 ms; the same pixels). `PARROCHA_NODASHCULL=1` cuts the whole length, as before.
- **Rasterisation**: a path whose every subpath is clear of the window (its box, or one of its edges' lines,
  keeps it over a pixel away), or all but one convex subpath that holds the whole window, gets its empty or full
  mask without walking its rows: the same mask, for huge shapes off or around the page (`PARROCHA_NOOFFBOX=1`
  walks them).
  Large masks (clip intersections of 64k spans or more, soft masks of 64k pixels or more) are built on all cores
  in two passes, counting each row's spans and then writing them in place, instead of growing per-thread lists
  and joining them (`PARROCHA_NOPARMASK=1` builds intersections serially, `PARROCHA_SMASKSERIAL=1` soft masks).
  A big path is walked in 16 row bands in parallel; in a band, four consecutive steep edges (under a pixel of x
  per row) that share rows step through them together, at each row in path order, so every cell still takes its
  additions in the same order (`PARROCHA_NOSTEEP4=1` walks them one by one); with AVX2 the four edges of a row
  are computed in one vector (`PARROCHA_NORUN4AVX=1`: lane by lane), and four shallow edges (1 to 5 px of x per
  row) are batched the same way, a row's cells built per edge and added in path order
  (`PARROCHA_NOSHALLOW4=1`: one by one). A dust candidate's union lines (see
  the level-of-detail table) are prepared and followed in the same parallel loop as the walk, by threads with no
  band left, before it is known whether the path is dust; if it is not they are dropped
  (`PARROCHA_NOUNIONOVERLAP=1`: after the walk, only for dust). Its area and cell estimate are summed over
  pieces in parallel (`PARROCHA_NOPAREST=1`) and its spans built in row bands. The result is identical either way.
  Forms and patterns too small to see are drawn once per size and reused.
- **Memory**: on glibc the command-line tool keeps freed blocks in the heap (mmap threshold 32 MiB, trim
  threshold 1 GiB), so the canvases, textures and masks of one page reuse each other's pages instead of
  faulting fresh ones in (`PARROCHA_MALLOC_DEFAULT=1` keeps glibc's defaults). Peak memory can be a little
  higher; pages with many nested groups render up to a fifth faster. Heaps grow 16 MiB at a time (glibc's
  `M_TOP_PAD`; also off with `PARROCHA_MALLOC_DEFAULT=1`): every growth of a thread's heap holds the lock that
  page faults wait on, and a thousand strokes rasterised in parallel otherwise grew them hundreds of times.
  The tool starts its worker threads before opening the file rather than at the page's first parallel job
  (`PARROCHA_NOPOOLWARM=1`: on first use). Each worker makes its first allocation when it starts: glibc gives
  a thread its own heap on first use, and that mmap and mprotect held a page's first parallel job up to a
  millisecond (`PARROCHA_NOARENAWARM=1`: in the first job).

## Level of detail

Where detail is far below a pixel, parrocha draws its expected coverage instead of every piece. Each rule fires
on device-space size alone (never on recognising a file) and can be turned off for comparison:

| Below | Drawn as | Off with |
| --- | --- | --- |
| Tiling-pattern cell < 1/0.6 px (the threshold of pdf-arena's reference renderer) | the cell's exact mean colour | `PARROCHA_NOPATSAMP=1` (old tile path) |
| Form < 4 px | its average colour over its BBox, rendered once per form at 16 px | — |
| Form ≤ 64 px | a texture rendered once per power-of-two size and resampled | `PARROCHA_NOFORMTEX=1` |
| (Not a level of detail: an alternative sampler.) Large axis-aligned downscaled Flate image (gray or RGB, 8-bit, > 256 MB decoded, ≥ 2 samples a pixel each way; PNG predictors included) | default: an exact box filter, every decoded byte weighted by the share of its sample inside each pixel (16-bit fixed point, integer sums: deterministic), summed per thread into a row of the output row it falls in (AVX2, window markers resolved by gathers) and reduced to pixels when the thread moves on; edge pixels drawn with their coverage. Off: 4×4 point samples a pixel, reading only the sampled bytes from the parallel inflate. pdf-arena gigapixel: round 351841047 (1008 px), 1.47 → 0.000 from the reference, 1.50 → 1.71 s; round 201834951 (PNG predictor, 992 px, M4), 2.35 → 0.000, 2.2 → 2.95 s | `PARROCHA_NOIMGBOX=1` (off) |
| Transparency group ≤ 2048 px | a texture in quarter-octave sizes, resampled; a cached texture one step larger, or one step smaller but at most 3% short of the needed size, is reused instead of a rebuild | `PARROCHA_NOBIGTEX=1`, `PARROCHA_NONEARTEX=1` (reuse only) |
| (Same row, refinements.) A page-level transparency group (not inside another texture) | rendered in the device frame, painted 1:1: a texture resampled to a rotated or not exactly sized box blurs every edge a second time (pdf-arena's infinito draws its fractal at an arbitrary angle) | `PARROCHA_TEXDEV=1` (rotated ones only), `=0` (off) |
| (Same row.) Group textures inside another texture | built `PARROCHA_TEXOS` (default 2) times finer than their device size, up to `PARROCHA_TEXOSMAX` (default 600) texels; sizes inside an oversampled texture count in device pixels again, so it does not compound. Blending at one sample a pixel and resampling at one texel a pixel lose the detail of every nested level | `PARROCHA_TEXOS=1` |
| (Same row.) Resampling a group texture (and forms inside one) | Catmull-Rom where a pixel spans under 1.5 texels, n×n bilinear samples (n ≈ texels a pixel) where it spans more, a copy for a device-frame texture. The 2×2 nearest samples of forms move each texel by up to half a pixel: a blur that compounds through every level. Painted in row batches of 2048 px a thread (`PARROCHA_TEXPPT`). Round 351841047 at 1008 px, with the two rows above: fractal 1.55 → 0.64, infinito p1 / p982335 2.89 / 2.62 → 0.83 / 1.34 from the arena's references (another fractal, seed 42 depth 6: 5.36 → 2.00), within ~10% of the time | `PARROCHA_NOTEXCUB=1` (nearest; with `PARROCHA_TEXNS` n×n samples, `PARROCHA_TEXBIL=1` bilinear) |
| Soft mask set by `gs` | built when something is painted under it; a form XObject builds only the part under its BBox, for itself (the fractal's centre copy of each level covers under half of it). The same masks | `PARROCHA_NOLAZYSMASK=1` |
| Glyph < ½ px | its ink area, as a box of side em/2 around its ink centroid | `PARROCHA_NODUST=1` |
| Glyph < 16 px | its curves flattened area-preserving: each chord piece bent through an apex 4/3 of the way to the curve, so thin crescents (‿ ⁀) keep their ink (plain 0.2 px chords leave 0.43 of it at 1.6 px) | `PARROCHA_NOGLYPHAREA=1` |
| Stroke < ¼ px wide | its ink area along the pixels each segment crosses (joins and caps dropped; dashes as alpha); a round-capped zero-length subpath, its dot's ink area in the pixel it sits in | `PARROCHA_NOHAIR=1` |
| Dot (round-capped zero-length stroke) < ¼ px wide | a run of such strokes with the same colour, alpha and clip as one mask: the dots' ink areas summed per pixel, capped at 1 | `PARROCHA_NODOTS=1` (one mask per stroke) |
| Stroke < ½ px wide | joins dropped, caps as square extensions | — |
| Path of ≥ 10,000 edges enclosing ≤ 1 px² each, overlapping itself in ≥ 1 pixel in 20 | per pixel, its non-zero union: the exact area S of its pieces times the share of it not counted twice, measured where the winding number is followed along two lines per pixel row and two per column (in cells of 1/256 px; with one, lines running along thin slivers see them wholly or not at all: the ovillo, seed 164844808 at 1008 px, dif 1.45 with one line, 1.01 with two, for +35% of its time); exact where pieces only touch | — (`PARROCHA_UNIONLINES=n`: n lines each way, rounded down to a power of two up to 16; 1 is the old behaviour) |
| Path of ≥ 4,096 needles (thin triangles: base ≤ ½ px and ≤ a tenth of their length) pointing every way, that comes down to convex loops all turning one way | per pixel 1 − exp(−A), A the needles' area spread along their axes with weight 1 − s towards the tip: the expected cover of pieces that overlap at random, the model of pdf-arena's ovillo reference; the true union (16×16 samples a pixel) in 16 px tiles touched by any other shape, with ≤ 48 needles, or whose needles share one or two directions, and nowhere if 32 sampled rows and columns of the true union disagree with the model (the idea comes from teseo) | `PARROCHA_OVILLO_EXACT=1`: the exact non-zero union everywhere (row above). The model is what the arena's reference draws, so it scores closer to it; the exact union is the true coverage of the path, which the model only approximates |
| (Not a level of detail: listed for comparison with engines that approximate it.) Escape-time iteration of z ← z² + c with c inside the main cardioid or the period-2 disc (and, in a run with no other test, any component with an attracting cycle of period ≤ 64, from the lane's 256th period) | the iteration count without iterating, once z is in discs around the attracting cycle proven (roundings included) to map into each other with every test decided: the same count iteration gives, bit for bit; nothing is assumed beyond the 1e-14 error bound of the sine kernel used for trap tests | `PARROCHA_NOMANDEL=1`, `PARROCHA_NOMANDELTRAP=1` (runs with trap tests), `PARROCHA_NOMANDELCYCLE=1` (other components) |
| Escape-time iteration of z ← z² + c from the critical orbit (z = 0 or z = c) with c inside the main cardioid or the period-2 disc by teseo's margin (2e-12 on their inequalities), in a run with no other test | the run's full count at once, without iterating or proof: this follows teseo (`in_main_components`) and is not proven for rounded arithmetic, where an orbit with multiplier within ~1e-6 of 1 may in principle wander for longer than the run; no pixel of pdf-arena's oraculo or firmamento (and 10 generated variants of each) changes | `PARROCHA_NOMANDELMARGIN=1` (exact certificate only) |
| Orbit-trap test sin(a·zx)·sin(b·zy) > u in the runs above | decided on each disc around the attracting fixed point or 2-cycle from bounds on each sine over its angle's range, with teseo's slack (1e-6° on the angles, 1e-9 on the bounds; `classify` in teseo's trap_cycle.rs), instead of the affine arithmetic of the exact certificate; not proven, though the slack is far above the roundings of the angles and sines; no pixel of those files changes | `PARROCHA_NOMANDELMARGIN=1` |
| Shape inside a 2×2 px box | per pixel, the summed area of its pieces, capped at 1; each piece's four cells from its areas left of and above the inner lines (inclusion-exclusion: up to 3 half-plane clips instead of 16, the same pixels on the abismo, about 3 % less CPU) | `PARROCHA_NOQUADSPLIT=1` (clips each cell on its four sides) |

## Acknowledgements

Ideas taken from other engines in pdf-arena, credited where they are used in the source: Galgo (interleaved
inflate chains, form textures, stroke joins), Centollo and Anacleto (committing nested content as it leaves
scope), and the cell-size threshold of pdf-arena's reference renderer shared by kret, BoquitaPDF, Quijote and
PDFinitivo. The inflate tables fold extra bits in the style of libdeflate. The sine/cosine kernels use the
polynomial coefficients of fdlibm (Sun Microsystems). The CFF standard strings come from Adobe Technical Note
#5176.

## License

MIT; see [LICENSE](LICENSE).
