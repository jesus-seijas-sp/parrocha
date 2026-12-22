// x86-64 (AVX2) kernels for the streaming executor: the counterpart of the AArch64 compiler in type4.cpp.
// Included inside type4.cpp's anonymous namespace, after Instr and Program.
//
// A program's `pre` and `then` sections become one loop over groups of 4 lanes (as many as asked, up to JIT_W / 4) that keeps
// the registers in ymm registers: the same IEEE double operations in the same order, no FMA (a product and a sum
// stay two roundings), so the results are bit-identical to exec_blk. Immediates and the masks for 1.0, sign and
// abs live in a constant pool after the code (RIP-relative, 4 copies each), so they cost no register. Only the
// plain double operations are compiled; anything else keeps the interpreter. jit_programs checks every kernel
// against exec_blk on awkward values before using it. Linux only (SysV: the register file pointer in rdi, the groups in esi; every
// ymm register is caller-saved). PARROCHA_NOJIT=1 turns it off.
#if defined(__x86_64__) && defined(__linux__) && defined(__AVX2__) && !defined(PARROCHA_NO_X64_JIT)
#define PARROCHA_X64_JIT 1
#include <sys/mman.h>
#include <unistd.h>

// Executable copy of a code buffer: written while writable, then read + execute only (W^X).
class X64Mem {
public:
    explicit X64Mem(const std::vector<u8> &code) {
        if (code.empty()) return;
        const size_t pg = size_t(sysconf(_SC_PAGESIZE));
        n_ = (code.size() + pg - 1) / pg * pg;
        void *p = mmap(nullptr, n_, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
        if (p == MAP_FAILED) return;
        std::memcpy(p, code.data(), code.size());
        if (mprotect(p, n_, PROT_READ | PROT_EXEC) != 0) { munmap(p, n_); return; }
        p_ = p;
    }
    ~X64Mem() { if (p_) munmap(p_, n_); }
    X64Mem(const X64Mem &) = delete;
    X64Mem &operator=(const X64Mem &) = delete;
    bool ok() const { return p_ != nullptr; }
    const void *entry() const { return p_; }

private:
    void *p_ = nullptr;
    size_t n_ = 0;
};

// VEX-encoded AVX instructions on ymm registers, with operands in registers, at [rdi + disp32] or in the pool.
struct X64Asm {
    std::vector<u8> b;
    struct Fix { size_t at, end; int pool; };  // disp32 at `at`, relative to the instruction end
    std::vector<Fix> fix;
    void byte(u8 v) { b.push_back(v); }
    void d32(u32 v) { for (int i = 0; i < 4; i++) byte(u8(v >> (8 * i))); }
    // Three-byte VEX, 256-bit, prefix 66. map: 1 = 0F, 2 = 0F38, 3 = 0F3A. rm < 0: a memory operand.
    void vex(int map, int reg, int vvvv, int rm) {
        const u8 R = (reg & 8) ? 0 : 0x80, X = 0x40, B = (rm >= 0 && (rm & 8)) ? 0 : 0x20;
        byte(0xC4);
        byte(u8(R | X | B | map));
        byte(u8(((~vvvv & 15) << 3) | 4 | 1));
    }
    void rr(int map, u8 op, int d, int v, int s, int imm = -1) {
        vex(map, d, v, s);
        byte(op);
        byte(u8(0xC0 | ((d & 7) << 3) | (s & 7)));
        if (imm >= 0) byte(u8(imm));
    }
    void rdi(int map, u8 op, int d, int v, u32 disp, int imm = -1) {
        vex(map, d, v, -1);
        byte(op);
        byte(u8(0x80 | ((d & 7) << 3) | 7));  // [rdi + disp32]
        d32(disp);
        if (imm >= 0) byte(u8(imm));
    }
    void rip(int map, u8 op, int d, int v, int pool, int imm = -1) {
        vex(map, d, v, -1);
        byte(op);
        byte(u8(((d & 7) << 3) | 5));  // [rip + disp32]
        const size_t at = b.size();
        d32(0);
        if (imm >= 0) byte(u8(imm));
        fix.push_back({at, b.size(), pool});
    }
};

// The double operations x64_emit compiles.
bool x64_op(const Instr &in) {
    switch (in.op) {
    case Op::Const: case Op::Add: case Op::Sub: case Op::Mul: case Op::Div: case Op::MulAddK: case Op::Lt:
    case Op::Le: case Op::Eq: case Op::Ne: case Op::Select: case Op::Neg: case Op::Abs: case Op::Sqrt:
    case Op::Floor: case Op::Trunc:
        return true;
    default:
        return false;
    }
}

std::vector<u8> x64_emit(const std::vector<Instr> &code, size_t NR, u16 cbase, const u16 *out, size_t D, u16 cond,
                         bool blend = true) {
    constexpr int JW = 32;  // JIT_W: the run_stream<W> instance that calls the kernels
    constexpr u32 ROW = JW * sizeof(double);
    constexpr int S0 = 15, S1 = 14, S2 = 13, MAXV = 13;  // ymm0..12 hold registers, 13..15 scratch
    // Opcodes (map 0F unless noted).
    constexpr u8 ADD = 0x58, MUL = 0x59, SUB = 0x5C, DIV = 0x5E, SQRT = 0x51, AND = 0x54, XOR = 0x57, MOVA = 0x28,
                 LOAD = 0x10, STORE = 0x11, CMP = 0xC2, BLENDV = 0x4B /* 0F3A */, ROUND = 0x09 /* 0F3A */,
                 BCAST = 0x19 /* 0F38 */;
    // vcmppd predicates, as the scalar comparisons: false on NaN for <, <=, ==; true for !=.
    constexpr int LT_OQ = 0x11, LE_OQ = 0x12, EQ_OQ = 0x00, NEQ_UQ = 0x04;
    if (NR > 255 || code.size() > 4096) return {};
    for (const Instr &in : code)
        if (!x64_op(in)) return {};
    X64Asm as, bd;  // prologue, loop body
    std::vector<u64> pool;  // pool entries (bits), 32 bytes each
    auto kpool = [&](u64 bits) {
        for (size_t i = 0; i < pool.size(); i++)
            if (pool[i] == bits) return int(i);
        pool.push_back(bits);
        return int(pool.size() - 1);
    };
    auto kd = [&](double v) { u64 x; std::memcpy(&x, &v, 8); return kpool(x); };
    const int ONE = kd(1.0), SIGN = kpool(0x8000000000000000ull), ABSM = kpool(0x7FFFFFFFFFFFFFFFull);
    std::vector<int> vr(NR, -1);
    std::vector<u8> written(NR, 0);
    int nv = 0;
    bool fail = false;
    auto use = [&](u16 r) {  // ymm holding register r, loading a live-in row on first use
        if (r >= NR) { fail = true; return 0; }
        if (vr[r] >= 0) return vr[r];
        if (nv >= MAXV) { fail = true; return 0; }
        vr[r] = nv++;
        if (r >= cbase) as.rdi(2, BCAST, vr[r], 0, u32(r) * ROW);  // a constant row: once, before the loop
        else bd.rdi(1, LOAD, vr[r], 0, u32(r) * ROW);
        return vr[r];
    };
    auto def = [&](u16 r) {
        if (r >= NR) { fail = true; return 0; }
        written[r] = 1;
        if (vr[r] >= 0) return vr[r];
        if (nv >= MAXV) { fail = true; return 0; }
        return vr[r] = nv++;
    };
    // d = a op b, b a register or an immediate from the pool.
    auto bin = [&](const Instr &in, u8 op) {
        const int a = use(in.a);
        if (in.bimm) { const int k = kd(in.kb); bd.rip(1, op, def(in.dst), a, k); return; }
        const int b = use(in.b);
        bd.rr(1, op, def(in.dst), a, b);
    };
    auto cmp = [&](const Instr &in, int pred, bool allow_imm) {
        const int a = use(in.a);
        if (allow_imm && in.bimm) bd.rip(1, CMP, S0, a, kd(in.kb), pred);
        else { const int b = use(in.b); bd.rr(1, CMP, S0, a, b, pred); }
        bd.rip(1, AND, def(in.dst), S0, ONE);
    };
    for (const Instr &in : code) {
        switch (in.op) {
        case Op::Const: bd.rip(1, LOAD, def(in.dst), 0, kd(in.k)); break;
        case Op::Add: bin(in, ADD); break;
        case Op::Sub: bin(in, SUB); break;
        case Op::Mul: bin(in, MUL); break;
        case Op::Div: bin(in, DIV); break;
        case Op::MulAddK: {
            const int a = use(in.a), b = use(in.b);
            bd.rr(1, MUL, S0, a, b);
            bd.rip(1, ADD, def(in.dst), S0, kd(in.kb));
            break;
        }
        case Op::Lt: cmp(in, LT_OQ, true); break;
        case Op::Le: cmp(in, LE_OQ, true); break;
        case Op::Eq: cmp(in, EQ_OQ, false); break;
        case Op::Ne: cmp(in, NEQ_UQ, false); break;
        case Op::Select: {  // a != 0 ? b : c (NaN != 0)
            const int a = use(in.a), b = use(in.b), c = use(in.c);
            bd.rr(1, XOR, S0, S0, S0);
            bd.rr(1, CMP, S0, a, S0, NEQ_UQ);
            bd.rr(3, BLENDV, def(in.dst), c, b, S0 << 4);  // mask ? b : c
            break;
        }
        case Op::Neg: { const int a = use(in.a); bd.rip(1, XOR, def(in.dst), a, SIGN); break; }
        case Op::Abs: { const int a = use(in.a); bd.rip(1, AND, def(in.dst), a, ABSM); break; }
        case Op::Sqrt: { const int a = use(in.a); bd.rr(1, SQRT, def(in.dst), 0, a); break; }
        case Op::Floor: { const int a = use(in.a); bd.rr(3, ROUND, def(in.dst), 0, a, 0x9); break; }
        case Op::Trunc: { const int a = use(in.a); bd.rr(3, ROUND, def(in.dst), 0, a, 0xB); break; }
        default: return {};
        }
        if (fail) return {};
    }
    if (!out) {
        for (size_t r = 0; r < NR; r++)
            if (written[r]) bd.rdi(1, STORE, vr[r], 0, u32(r) * ROW);
    } else {
        // Every new value is in a register before the first store (an output may be a slot stored earlier).
        std::vector<int> nw(D);
        for (size_t o = 0; o < D; o++) nw[o] = use(out[o]);
        if (fail) return {};
        for (size_t o = 0; o < D; o++)
            if (written[o]) return {};  // a then section never writes an input slot; refuse rather than guess
        if (!blend) {
            for (size_t o = 0; o < D; o++) bd.rdi(1, STORE, nw[o], 0, u32(o) * ROW);
        } else {
            const int c = use(cond);
            if (fail || written[cond]) return {};  // the condition must be the one `pre` computed
            // Slot o = cond != 0 ? new : old, as old where cond == 0 (ordered: a NaN condition takes new). The
            // old value of slot o is read from memory just before slot o is stored.
            bd.rr(1, XOR, S1, S1, S1);
            bd.rr(1, CMP, S1, c, S1, EQ_OQ);
            for (size_t o = 0; o < D; o++) {
                bd.rdi(3, BLENDV, S2, nw[o], u32(o) * ROW, S1 << 4);  // S1 ? [slot o] : new
                bd.rdi(1, STORE, S2, 0, u32(o) * ROW);
            }
        }
    }
    // Prologue (constant rows, already in `as`), then the loop over the groups of lanes asked for (<= JIT_W / 4).
    as.byte(0x89); as.byte(0xF1);  // mov ecx, esi (the groups to run: the second argument)
    const size_t loop = as.b.size(), base = loop;
    for (const auto &f : bd.fix) as.fix.push_back({f.at + base, f.end + base, f.pool});
    as.b.insert(as.b.end(), bd.b.begin(), bd.b.end());
    as.byte(0x48); as.byte(0x83); as.byte(0xC7); as.byte(0x20);  // add rdi, 32
    as.byte(0xFF); as.byte(0xC9);                                // dec ecx
    as.byte(0x0F); as.byte(0x85); as.d32(u32(i32(loop) - i32(as.b.size() + 4)));  // jnz loop
    as.byte(0xC5); as.byte(0xF8); as.byte(0x77);                 // vzeroupper
    as.byte(0xC3);                                               // ret
    while (as.b.size() % 32) as.byte(0xCC);
    const size_t pool_at = as.b.size();
    for (u64 bits : pool)
        for (int i = 0; i < 4; i++)
            for (int k = 0; k < 8; k++) as.byte(u8(bits >> (8 * k)));
    for (const auto &f : as.fix) {
        const i64 rel = i64(pool_at + size_t(f.pool) * 32) - i64(f.end);
        const u32 v = u32(i32(rel));
        for (int i = 0; i < 4; i++) as.b[f.at + size_t(i)] = u8(v >> (8 * i));
    }
    return as.b;
}

// The period loop of a one-program streaming run (run_stream_loop), for one group of 4 lanes held in ymm registers
// across periods instead of being stored and reloaded around every unit. SysV: u64 f(double *R, LoopCtl *ctl):
// R is the register file (rows of JIT_W doubles, lanes 0..3 used), ctl as below. Each period: `pre`; if the
// condition is 0 in a live lane, stop before `then` (that lane's state is final); else `then`, and stop if a
// seeking lane's new state (the slots compared: neither counters nor passed through) equals its old one (a fixed
// point) or its tortoise, bit for bit; else the new state replaces the old, P advances, and a seeking lane whose
// P reaches nsave saves its tortoise (Brent: the slots that change, b0 = P, pw doubled while below
// max(32, (P - s0) / 16), nsave = P + pw); stop after maxp periods. Returns the periods completed; the state rows
// are stored back to R (the new state also after an equality, with the old one in prev). The same operations
// in the same order as x64_emit's kernels (exec_blk's results bit for bit).
struct LoopCtl {
    u64 maxp, reason;       // in: periods to run at most (>= 1); out: 0 maxp reached, 1 a condition 0, 2 an equality
    u64 P, pad;             // in: the period count of the lanes' clock (s0, b0, nsave count on it)
    u64 live[4], seek[4];   // in: lane masks (all ones / zero)
    u64 eq1[4], eqt[4];     // out (reason 2): new == old, new == tortoise (the slots compared, as 64-bit patterns)
    u64 fz[4];              // out (reason 1): cond == 0
    u64 tmp[4];
    u64 s0[4], b0[4], pw[4], nsave[4];  // in/out: Brent's schedule per lane
    double tort[16][4];     // in/out: the tortoise, by slot (the slots that change)
    double prev[16][4];     // out (reason 2): the old state, every slot
};
static_assert(offsetof(LoopCtl, live) == 32 && offsetof(LoopCtl, tort) == 352 && offsetof(LoopCtl, prev) == 352 + 512);

std::vector<u8> x64_emit_loop(const std::vector<Instr> &pre, const std::vector<Instr> &then_, size_t NR, u16 cbase,
                              const u16 *out, size_t D, u16 cond, u64 counters) {
    constexpr int JW = 32;
    constexpr u32 ROW = JW * sizeof(double);
    constexpr int S0 = 15, S1 = 14, S2 = 13, PV = 12, MAXV = 12;  // PV: P in every lane
    constexpr u8 ADD = 0x58, MUL = 0x59, SUB = 0x5C, DIV = 0x5E, SQRT = 0x51, AND = 0x54, XOR = 0x57, OR = 0x56,
                 MOVA = 0x28, LOAD = 0x10, STORE = 0x11, CMP = 0xC2, BLENDV = 0x4B, ROUND = 0x09, BCAST = 0x19,
                 PCMPEQQ = 0x29 /* 0F38 */, PTEST = 0x17 /* 0F38 */, PCMPGTQ = 0x37 /* 0F38 */, PBCASTQ = 0x59 /* 0F38 */,
                 PADDQ = 0xD4, PSUBQ = 0xFB, PSRLQI = 0x73;
    constexpr int LT_OQ = 0x11, LE_OQ = 0x12, EQ_OQ = 0x00, NEQ_UQ = 0x04;
    if (NR > 255 || pre.size() + then_.size() > 4096 || D > 16 || D == 0) return {};
    for (const Instr &in : pre) if (!x64_op(in)) return {};
    for (const Instr &in : then_) if (!x64_op(in)) return {};
    for (size_t o = 0; o < D; o++)
        if (out[o] < D && out[o] != o) return {};  // a permutation of slots: not handled
    X64Asm as, bd;  // prologue (constants, state rows), loop body
    std::vector<u64> pool;
    auto kpool = [&](u64 bits) {
        for (size_t i = 0; i < pool.size(); i++)
            if (pool[i] == bits) return int(i);
        pool.push_back(bits);
        return int(pool.size() - 1);
    };
    auto kd = [&](double v) { u64 x; std::memcpy(&x, &v, 8); return kpool(x); };
    const int ONE = kd(1.0), SIGN = kpool(0x8000000000000000ull), ABSM = kpool(0x7FFFFFFFFFFFFFFFull), Q1 = kpool(1),
              Q32 = kpool(32);
    std::vector<int> vr(NR, -1);
    std::vector<u8> written(NR, 0);
    int nv = 0;
    bool fail = false;
    auto use = [&](u16 r) {  // constants and state rows are loaded once, before the loop
        if (r >= NR) { fail = true; return 0; }
        if (vr[r] >= 0) return vr[r];
        if (nv >= MAXV) { fail = true; return 0; }
        vr[r] = nv++;
        if (r >= cbase) as.rdi(2, BCAST, vr[r], 0, u32(r) * ROW);
        else if (r < D) as.rdi(1, LOAD, vr[r], 0, u32(r) * ROW);
        else fail = true;  // a temporary read before any write
        return vr[r];
    };
    auto def = [&](u16 r) {
        if (r >= NR || r < D) { fail = true; return 0; }  // pre and then never write a slot
        written[r] = 1;
        if (vr[r] >= 0) return vr[r];
        if (nv >= MAXV) { fail = true; return 0; }
        return vr[r] = nv++;
    };
    auto bin = [&](const Instr &in, u8 op) {
        const int a = use(in.a);
        if (in.bimm) { const int k = kd(in.kb); bd.rip(1, op, def(in.dst), a, k); return; }
        const int b = use(in.b);
        bd.rr(1, op, def(in.dst), a, b);
    };
    auto cmp = [&](const Instr &in, int pred, bool allow_imm) {
        const int a = use(in.a);
        if (allow_imm && in.bimm) bd.rip(1, CMP, S0, a, kd(in.kb), pred);
        else { const int b = use(in.b); bd.rr(1, CMP, S0, a, b, pred); }
        bd.rip(1, AND, def(in.dst), S0, ONE);
    };
    auto emit = [&](const Instr &in) {
        switch (in.op) {
        case Op::Const: bd.rip(1, LOAD, def(in.dst), 0, kd(in.k)); break;
        case Op::Add: bin(in, ADD); break;
        case Op::Sub: bin(in, SUB); break;
        case Op::Mul: bin(in, MUL); break;
        case Op::Div: bin(in, DIV); break;
        case Op::MulAddK: {
            const int a = use(in.a), b = use(in.b);
            bd.rr(1, MUL, S0, a, b);
            bd.rip(1, ADD, def(in.dst), S0, kd(in.kb));
            break;
        }
        case Op::Lt: cmp(in, LT_OQ, true); break;
        case Op::Le: cmp(in, LE_OQ, true); break;
        case Op::Eq: cmp(in, EQ_OQ, false); break;
        case Op::Ne: cmp(in, NEQ_UQ, false); break;
        case Op::Select: {
            const int a = use(in.a), b = use(in.b), c = use(in.c);
            bd.rr(1, XOR, S0, S0, S0);
            bd.rr(1, CMP, S0, a, S0, NEQ_UQ);
            bd.rr(3, BLENDV, def(in.dst), c, b, S0 << 4);
            break;
        }
        case Op::Neg: { const int a = use(in.a); bd.rip(1, XOR, def(in.dst), a, SIGN); break; }
        case Op::Abs: { const int a = use(in.a); bd.rip(1, AND, def(in.dst), a, ABSM); break; }
        case Op::Sqrt: { const int a = use(in.a); bd.rr(1, SQRT, def(in.dst), 0, a); break; }
        case Op::Floor: { const int a = use(in.a); bd.rr(3, ROUND, def(in.dst), 0, a, 0x9); break; }
        case Op::Trunc: { const int a = use(in.a); bd.rr(3, ROUND, def(in.dst), 0, a, 0xB); break; }
        default: fail = true; break;
        }
    };
    // [rsi + disp32] operands (the LoopCtl).
    auto rsi_op = [](X64Asm &x, int map, u8 op, int d, int v, u32 disp) {
        x.vex(map, d, v, -1);
        x.byte(op);
        x.byte(u8(0x80 | ((d & 7) << 3) | 6));
        x.d32(disp);
    };
    // Jumps to the exits, patched once the layout is known: (offset of the rel32 in bd, exit).
    std::vector<std::pair<size_t, int>> jumps;
    auto jcc = [&](u8 cc, int target) {  // 0F 8x rel32
        bd.byte(0x0F); bd.byte(cc);
        jumps.push_back({bd.b.size(), target});
        bd.d32(0);
    };
    const u32 TORT = u32(offsetof(LoopCtl, tort));
    for (const Instr &in : pre) { emit(in); if (fail) return {}; }
    const int c = use(cond);
    if (fail || !written[cond]) return {};
    // A condition 0 in a live lane: stop before `then` (ordered compare: a NaN condition is taken, as mask_zero).
    bd.rr(1, XOR, S0, S0, S0);
    bd.rr(1, CMP, S0, c, S0, EQ_OQ);
    rsi_op(bd, 2, PTEST, S0, 0, u32(offsetof(LoopCtl, live)));
    jcc(0x85, 0);  // jnz exit 0
    for (const Instr &in : then_) { emit(in); if (fail) return {}; }
    // The slots compared: neither counters nor passed through (those always equal their old value and tortoise).
    std::vector<int> nw(D), cs;
    for (size_t o = 0; o < D; o++) {
        nw[o] = out[o] == o ? -1 : use(out[o]);
        if (out[o] != o) { use(u16(o)); if (!(counters >> o & 1)) cs.push_back(int(o)); }
    }
    if (fail || cs.size() > 16) return {};
    // S1 = new == old, S0 = new == tortoise, over every compared slot (all ones when there is none).
    bd.rr(2, PCMPEQQ, S1, S1, S1);
    bd.rr(2, PCMPEQQ, S0, S0, S0);
    for (size_t i = 0; i < cs.size(); i++) {
        const int o = cs[i];
        bd.rr(2, PCMPEQQ, S2, nw[size_t(o)], vr[size_t(o)]);
        bd.rr(1, AND, S1, S1, S2);
        rsi_op(bd, 2, PCMPEQQ, S2, nw[size_t(o)], TORT + u32(32 * o));
        bd.rr(1, AND, S0, S0, S2);
    }
    bd.rr(1, OR, S2, S0, S1);
    rsi_op(bd, 2, PTEST, S2, 0, u32(offsetof(LoopCtl, seek)));
    jcc(0x85, 1);  // jnz exit 1
    auto move_back = [&](X64Asm &x) {
        for (size_t o = 0; o < D; o++)
            if (nw[o] >= 0) x.rr(1, MOVA, vr[o], 0, nw[o]);
    };
    move_back(bd);
    bd.byte(0x48); bd.byte(0xFF); bd.byte(0xC0);  // inc rax
    bd.rip(1, PADDQ, PV, PV, Q1);                 // P + 1
    // A seeking lane at its nsave moves its tortoise (out of line: a lane does so a few times in its life).
    rsi_op(bd, 2, PCMPEQQ, S0, PV, u32(offsetof(LoopCtl, nsave)));
    rsi_op(bd, 2, PTEST, S0, 0, u32(offsetof(LoopCtl, seek)));
    jcc(0x85, 2);                                 // jnz save
    const size_t back = bd.b.size();
    bd.byte(0x48); bd.byte(0x39); bd.byte(0xD0);  // cmp rax, rdx
    jcc(0x82, -1);                                // jb loop
    // Prologue: rax = 0, rdx = maxp, PV = P; then the loop and the exits.
    as.byte(0x31); as.byte(0xC0);                             // xor eax, eax
    as.byte(0x48); as.byte(0x8B); as.byte(0x16);              // mov rdx, [rsi]
    rsi_op(as, 2, PBCASTQ, PV, 0, u32(offsetof(LoopCtl, P)));
    const size_t loop = as.b.size();
    for (const auto &f : bd.fix) as.fix.push_back({f.at + loop, f.end + loop, f.pool});
    as.b.insert(as.b.end(), bd.b.begin(), bd.b.end());
    auto store_rows = [&]() {
        for (size_t o = 0; o < D; o++)
            if (nw[o] >= 0) as.rdi(1, STORE, vr[o], 0, u32(o) * ROW);
    };
    auto reason = [&](u8 v) {  // mov qword [rsi + 8], v
        as.byte(0x48); as.byte(0xC7); as.byte(0x46); as.byte(0x08); as.d32(v);
    };
    auto ret = [&]() { as.byte(0xC5); as.byte(0xF8); as.byte(0x77); as.byte(0xC3); };  // vzeroupper; ret
    // Fall through: maxp periods run.
    store_rows();
    reason(0);
    ret();
    size_t exit_at[3];
    exit_at[0] = as.b.size();  // a condition 0: the old state stays
    rsi_op(as, 1, STORE, S0, 0, u32(offsetof(LoopCtl, fz)));
    store_rows();
    reason(1);
    ret();
    exit_at[1] = as.b.size();  // an equality: the masks, the old state to prev, the new one to R
    rsi_op(as, 1, STORE, S1, 0, u32(offsetof(LoopCtl, eq1)));
    rsi_op(as, 1, STORE, S0, 0, u32(offsetof(LoopCtl, eqt)));
    for (size_t o = 0; o < D; o++) {
        if (vr[o] >= 0) rsi_op(as, 1, STORE, vr[o], 0, u32(offsetof(LoopCtl, prev) + 32 * o));
        else { as.rdi(1, LOAD, S2, 0, u32(o) * ROW); rsi_op(as, 1, STORE, S2, 0, u32(offsetof(LoopCtl, prev) + 32 * o)); }
    }
    move_back(as);
    store_rows();
    as.byte(0x48); as.byte(0xFF); as.byte(0xC0);  // inc rax
    reason(2);
    ret();
    exit_at[2] = as.b.size();  // save: S0 = the seeking lanes at nsave; every value blended in under S0
    auto blend_mem = [&](u32 disp, int src) {  // [rsi + disp] = S0 ? src : [rsi + disp]
        rsi_op(as, 1, LOAD, S1, 0, disp);
        as.rr(3, BLENDV, S1, S1, src, S0 << 4);
        rsi_op(as, 1, STORE, S1, 0, disp);
    };
    rsi_op(as, 1, AND, S0, S0, u32(offsetof(LoopCtl, seek)));
    for (size_t o = 0; o < D; o++)
        if (nw[o] >= 0) blend_mem(TORT + u32(32 * o), vr[o]);
    blend_mem(u32(offsetof(LoopCtl, b0)), PV);
    // pw' = pw < max(32, (P - s0) / 16) ? 2·pw : pw (all below 2^62: signed compares)
    rsi_op(as, 1, PSUBQ, S1, PV, u32(offsetof(LoopCtl, s0)));
    as.rr(1, PSRLQI, 2, S1, S1, 4);                       // vpsrlq S1, S1, 4
    rsi_op(as, 1, STORE, S1, 0, u32(offsetof(LoopCtl, tmp)));
    as.rip(1, LOAD, S2, 0, Q32);
    as.rr(2, PCMPGTQ, S1, S1, S2);                        // age/16 > 32
    rsi_op(as, 3, BLENDV, S2, S2, u32(offsetof(LoopCtl, tmp)));
    as.byte(u8(S1 << 4));                                 // S2 = max(32, age/16)
    rsi_op(as, 1, LOAD, S1, 0, u32(offsetof(LoopCtl, pw)));
    as.rr(2, PCMPGTQ, S2, S2, S1);                        // max > pw
    as.rr(1, AND, S2, S2, S1);
    as.rr(1, PADDQ, S2, S1, S2);                          // pw' (blend_mem's own scratch is S1)
    blend_mem(u32(offsetof(LoopCtl, pw)), S2);
    rsi_op(as, 1, PADDQ, S2, PV, u32(offsetof(LoopCtl, pw)));  // P + pw (pw now pw' where saved)
    blend_mem(u32(offsetof(LoopCtl, nsave)), S2);
    as.byte(0xE9);                                        // jmp back
    const size_t jback = as.b.size();
    as.d32(0);
    {
        const u32 v = u32(i32(i64(loop + back) - i64(jback + 4)));
        for (int k = 0; k < 4; k++) as.b[jback + size_t(k)] = u8(v >> (8 * k));
    }
    for (const auto &[at, t] : jumps) {
        const size_t p = loop + at, target = t < 0 ? loop : exit_at[t];
        const u32 v = u32(i32(i64(target) - i64(p + 4)));
        for (int i = 0; i < 4; i++) as.b[p + size_t(i)] = u8(v >> (8 * i));
    }
    while (as.b.size() % 32) as.byte(0xCC);
    const size_t pool_at = as.b.size();
    for (u64 bits : pool)
        for (int i = 0; i < 4; i++)
            for (int k = 0; k < 8; k++) as.b.push_back(u8(bits >> (8 * k)));
    for (const auto &f : as.fix) {
        const i64 rel = i64(pool_at + size_t(f.pool) * 32) - i64(f.end);
        const u32 v = u32(i32(rel));
        for (int i = 0; i < 4; i++) as.b[f.at + size_t(i)] = u8(v >> (8 * i));
    }
    return as.b;
}
#endif
