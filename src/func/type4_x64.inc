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
#endif
