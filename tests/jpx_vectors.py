# Minimal lossless JPEG 2000 encoder (ITU-T T.800), written for the JPXDecode unit tests (tests.cpp, jpx_tests):
# one 8-bit component, 5/3 wavelet, one code-block per sub-band, one layer, LRCP; any code-block style; packet
# headers inline, in PPM or in PPT. Prints the codestream in hex.
#   python3 jpx_vectors.py WIDTH HEIGHT LEVELS [STYLE [PP]]     STYLE: code-block style byte (0x3f: all flags)
#                                                               PP: 0 inline, 1 PPM, 2 PPT
import sys
QE=[(0x5601,1,1,1),(0x3401,2,6,0),(0x1801,3,9,0),(0x0AC1,4,12,0),(0x0521,5,29,0),(0x0221,38,33,0),(0x5601,7,6,1),(0x5401,8,14,0),(0x4801,9,14,0),(0x3801,10,14,0),(0x3001,11,17,0),(0x2401,12,18,0),(0x1C01,13,20,0),(0x1601,29,21,0),(0x5601,15,14,1),(0x5401,16,14,0),(0x5101,17,15,0),(0x4801,18,16,0),(0x3801,19,17,0),(0x3401,20,18,0),(0x3001,21,19,0),(0x2801,22,19,0),(0x2401,23,20,0),(0x2201,24,21,0),(0x1C01,25,22,0),(0x1801,26,23,0),(0x1601,27,24,0),(0x1401,28,25,0),(0x1201,29,26,0),(0x1101,30,27,0),(0x0AC1,31,28,0),(0x09C1,32,29,0),(0x08A1,33,30,0),(0x0521,34,31,0),(0x0441,35,32,0),(0x02A1,36,33,0),(0x0221,37,34,0),(0x0141,38,35,0),(0x0111,39,36,0),(0x0085,40,37,0),(0x0049,41,38,0),(0x0025,42,39,0),(0x0015,43,40,0),(0x0009,44,41,0),(0x0005,45,42,0),(0x0001,45,43,0),(0x5601,46,46,0)]
class MQE:
    def __init__(s,cx):
        s.A=0x8000;s.C=0;s.CT=12;s.out=[0];  # out[0] is the byte before BPST
        s.cx=cx
    @property
    def B(s): return s.out[-1]
    def byteout(s):
        if s.out[-1]==0xFF:
            s.out.append((s.C>>20)&0xFF); s.C&=0xFFFFF; s.CT=7
        elif s.C<0x8000000:
            s.out.append((s.C>>19)&0xFF); s.C&=0x7FFFF; s.CT=8
        else:
            s.out[-1]+=1
            if s.out[-1]==0xFF:
                s.C&=0x7FFFFFF; s.out.append((s.C>>20)&0xFF); s.C&=0xFFFFF; s.CT=7
            else:
                s.out.append((s.C>>19)&0xFF); s.C&=0x7FFFF; s.CT=8
    def renorm(s):
        while True:
            s.A<<=1; s.C<<=1; s.CT-=1
            if s.CT==0: s.byteout()
            if s.A&0x8000: break
    def enc(s,k,d):
        c=s.cx[k]; qe,nm,nl,sw=QE[c[0]]
        if d==c[1]:
            s.A-=qe
            if s.A&0x8000==0:
                if s.A<qe: s.A=qe
                else: s.C+=qe
                c[0]=nm; s.renorm()
            else: s.C+=qe
        else:
            s.A-=qe
            if s.A<qe: s.C+=qe
            else: s.A=qe
            if sw: c[1]=1-c[1]
            c[0]=nl; s.renorm()
    def flush(s):
        t=s.C+s.A; s.C|=0xFFFF
        if s.C>=t: s.C-=0x8000
        s.C<<=s.CT; s.byteout(); s.C<<=s.CT; s.byteout()
        o=s.out[1:]
        if o and o[-1]==0xFF: o=o[:-1]
        return bytes(o)

def new_cx():
    cx=[[0,0] for _ in range(19)];cx[0]=[4,0];cx[17]=[3,0];cx[18]=[46,0]; return cx
class RawE:
    def __init__(s): s.out=[]; s.cur=0; s.n=0; s.lim=8
    def enc(s,k,b):
        s.cur=(s.cur<<1)|b; s.n+=1
        if s.n==s.lim:
            s.out.append(s.cur); s.lim=7 if s.cur==0xFF else 8; s.cur=0; s.n=0
    def flush(s):
        if s.n:
            s.cur<<=(s.lim-s.n); s.out.append(s.cur)
        return bytes(s.out)

def zc_ctx(o,h,v,d):
    if o==1: h,v=v,h
    if o==3:
        hv=h+v
        return 8 if d>=3 else ((7 if hv>=1 else 6) if d==2 else ((5 if hv>=2 else 4 if hv==1 else 3) if d==1 else (2 if hv>=2 else 1 if hv==1 else 0)))
    if h==2: return 8
    if h==1: return 7 if v>=1 else 6 if d>=1 else 5
    if v==2: return 4
    if v==1: return 3
    return 2 if d>=2 else 1 if d==1 else 0

def t1_encode(coefs,w,h,orient,mb,style=0):
    mag=[[abs(coefs[y][x]) for x in range(w)] for y in range(h)]
    neg=[[coefs[y][x]<0 for x in range(w)] for y in range(h)]
    mx=max(max(r) for r in mag)
    nbp=mx.bit_length()
    zbp=mb-nbp
    if nbp==0: return zbp,0,[]
    sig=[[0]*w for _ in range(h)]; vis=[[0]*w for _ in range(h)]; ref=[[0]*w for _ in range(h)]
    causal=style&8
    cy=[0]
    def S(x,y):
        if causal and y>cy[0] and cy[0]%4==3: return 0   # the next stripe, seen from a stripe's last row
        return sig[y][x] if 0<=x<w and 0<=y<h else 0
    def hvd(x,y):
        cy[0]=y
        return S(x-1,y)+S(x+1,y), S(x,y-1)+S(x,y+1), S(x-1,y-1)+S(x+1,y-1)+S(x-1,y+1)+S(x+1,y+1)
    def contrib(x,y):
        if not S(x,y): return 0
        return -1 if neg[y][x] else 1
    def sign(e,x,y):
        cy[0]=y
        if isinstance(e,RawE): e.enc(0,int(neg[y][x])); return
        H=max(-1,min(1,contrib(x-1,y)+contrib(x+1,y))); V=max(-1,min(1,contrib(x,y-1)+contrib(x,y+1)))
        if H==0 and V==0: ctx,xr=9,0
        elif H==0: ctx,xr=10,int(V<0)
        else:
            ctx={1:13,0:12,-1:11}[V] if H>0 else {-1:13,0:12,1:11}[V]; xr=int(H<0)
        e.enc(ctx,int(neg[y][x])^xr)
    cx=new_cx(); segs=[]; st={'e':None,'k':0,'n':0}
    def seg_end(k):
        if style&4: return k+1
        if style&1:
            if k<10: return 10
            return k+2 if (k-10)%3==0 else k+1
        return 1<<30
    def begin(ty):
        k=st['k']
        if st['e'] is None:
            raw=(style&1) and k>=10 and ty!=2
            st['e']=RawE() if raw else MQE(cx); st['end']=seg_end(k); st['n']=0
        return st['e']
    def end():
        st['k']+=1; st['n']+=1
        if style&2:
            cx[:]=new_cx()
        if st['k']==st['end']:
            segs.append((st['e'].flush(),st['n'])); st['e']=None
    npass=0
    for p in range(nbp-1,-1,-1):
        if p!=nbp-1:
            # SP
            e=begin(0)
            for y0 in range(0,h,4):
                for x in range(w):
                    for y in range(y0,min(h,y0+4)):
                        if sig[y][x]: continue
                        hh,vv,dd=hvd(x,y)
                        if hh+vv+dd==0: continue
                        b=(mag[y][x]>>p)&1
                        e.enc(zc_ctx(orient,hh,vv,dd),b)
                        if b: sign(e,x,y); sig[y][x]=1
                        vis[y][x]=1
            npass+=1; end()
            # MR
            e=begin(1)
            for y0 in range(0,h,4):
                for x in range(w):
                    for y in range(y0,min(h,y0+4)):
                        if not sig[y][x] or vis[y][x]: continue
                        hh,vv,dd=hvd(x,y)
                        ctx=16 if ref[y][x] else (15 if hh+vv+dd else 14)
                        e.enc(ctx,(mag[y][x]>>p)&1); ref[y][x]=1
            npass+=1; end()
        # CU
        e=begin(2)
        for y0 in range(0,h,4):
            for x in range(w):
                y=y0
                if y0+4<=h and all(not sig[yy][x] and not vis[yy][x] and sum(hvd(x,yy))==0 for yy in range(y0,y0+4)):
                    bits=[(mag[yy][x]>>p)&1 for yy in range(y0,y0+4)]
                    if not any(bits):
                        e.enc(17,0); continue
                    e.enc(17,1); r=bits.index(1); e.enc(18,r>>1); e.enc(18,r&1)
                    y=y0+r; sign(e,x,y); sig[y][x]=1; y+=1
                for yy in range(y,min(h,y0+4)):
                    if not sig[yy][x] and not vis[yy][x]:
                        hh,vv,dd=hvd(x,yy); b=(mag[yy][x]>>p)&1
                        e.enc(zc_ctx(orient,hh,vv,dd),b)
                        if b: sign(e,x,yy); sig[yy][x]=1
                for yy in range(y0,min(h,y0+4)): vis[yy][x]=0
        if style&32:
            for bit in (1,0,1,0): e.enc(18,bit)
        npass+=1; end()
    if st['e'] is not None: segs.append((st['e'].flush(),st['n']))
    return zbp,npass,segs

def fwd53_1d(x):
    n=len(x)
    if n==1: return x[:]
    X=x[:]
    def at(k): return X[-k if k<0 else 2*(n-1)-k if k>=n else k]
    for k in range(1,n,2): X[k]=X[k]-((at(k-1)+at(k+1))>>1)
    for k in range(0,n,2): X[k]=X[k]+((at(k-1)+at(k+1)+2)>>2)
    return X
def fwd53_2d(img,w,h):
    # vertical then horizontal; returns LL,HL,LH,HH (even coordinates: low)
    cols=[fwd53_1d([img[y][x] for y in range(h)]) for x in range(w)]
    t=[[cols[x][y] for x in range(w)] for y in range(h)]
    t=[fwd53_1d(r) for r in t]
    LL=[[t[y][x] for x in range(0,w,2)] for y in range(0,h,2)]
    HL=[[t[y][x] for x in range(1,w,2)] for y in range(0,h,2)]
    LH=[[t[y][x] for x in range(0,w,2)] for y in range(1,h,2)]
    HH=[[t[y][x] for x in range(1,w,2)] for y in range(1,h,2)]
    return LL,HL,LH,HH

class BW:
    def __init__(s): s.out=[]; s.cur=0; s.n=0; s.lim=8
    def bit(s,b):
        s.cur=(s.cur<<1)|b; s.n+=1
        if s.n==s.lim:
            s.out.append(s.cur); s.lim=7 if s.cur==0xFF else 8; s.cur=0; s.n=0
    def bits(s,v,k):
        for i in range(k-1,-1,-1): s.bit((v>>i)&1)
    def flush(s):
        if s.n: s.cur<<=(s.lim-s.n); s.out.append(s.cur); s.lim=7 if s.cur==0xFF else 8; s.cur=0; s.n=0
        if s.out and s.out[-1]==0xFF: s.out.append(0)
        return bytes(s.out)

def packet(cbs):
    # cbs: list of (zbp, npass, data) for each band's single code-block (1x1 tag trees)
    bw=BW(); body=b''
    if all(c[1]==0 for c in cbs):
        bw.bit(0); return bw.flush(),b''
    bw.bit(1)
    for zbp,np,segs in cbs:
        if np==0: bw.bit(0); continue  # inclusion tag tree: value 1 >= threshold 1 -> a 0 bit
        bw.bit(1)
        for _ in range(zbp): bw.bit(0)
        bw.bit(1)
        if np==1: bw.bit(0)
        elif np==2: bw.bits(0b10,2)
        elif np<=5: bw.bits(0b11,2); bw.bits(np-3,2)
        elif np<=36: bw.bits(0b1111,4); bw.bits(np-6,5)
        else: bw.bits(0b111111111,9); bw.bits(np-37,7)
        lb=3
        while any(len(d)>=(1<<(lb+(n.bit_length()-1))) for d,n in segs): lb+=1; bw.bit(1)
        bw.bit(0)
        for d,n in segs: bw.bits(len(d),lb+(n.bit_length()-1)); body+=d
    return bw.flush(),body

def be16(v): return bytes([(v>>8)&255,v&255])
def be32(v): return be16(v>>16)+be16(v&0xFFFF)
def marker(m,payload): return be16(m)+be16(len(payload)+2)+payload

def encode(img,w,h,nl,style=0,pp=0):
    shifted=[[img[y][x]-128 for x in range(w)] for y in range(h)]
    bands=[]  # per resolution: list of (orient, coefs)
    cur=shifted; cw,ch=w,h; levels=[]
    for l in range(nl):
        LL,HL,LH,HH=fwd53_2d(cur,cw,ch)
        levels.append([(1,HL),(2,LH),(3,HH)])
        cur=LL; cw=(cw+1)//2; ch=(ch+1)//2
    res=[[(0,cur)]]+levels[::-1]
    G=2
    eps=[]
    pk=b''; hd=b''
    for r,bl in enumerate(res):
        cbs=[]
        for o,co in bl:
            gain=0 if o==0 else 2 if o==3 else 1
            e=8+gain; eps.append(e)
            mb=G+e-1
            hh=len(co); ww=len(co[0]) if hh else 0
            cbs.append(t1_encode(co,ww,hh,o,mb,style))
        ph,pb=packet(cbs)
        if pp: hd+=ph; pk+=pb
        else: pk+=ph+pb
    siz=be16(0)+be32(w)+be32(h)+be32(0)+be32(0)+be32(w)+be32(h)+be32(0)+be32(0)+be16(1)+bytes([7,1,1])
    cod=bytes([0, 0])+be16(1)+bytes([0, nl, 4, 4, style, 1])
    qcd=bytes([G<<5])+bytes([e<<3 for e in eps])
    main=be16(0xFF4F)+marker(0xFF51,siz)+marker(0xFF52,cod)+marker(0xFF5C,qcd)
    th=b''
    if pp==1:  # PPM: Nppm then the tile-part's headers, split over two marker segments
        z=be32(len(hd))+hd; cut=len(z)//2
        main+=marker(0xFF60,bytes([0])+z[:cut])+marker(0xFF60,bytes([1])+z[cut:])
    elif pp==2:  # PPT, split over two marker segments
        cut=len(hd)//2
        th=marker(0xFF61,bytes([0])+hd[:cut])+marker(0xFF61,bytes([1])+hd[cut:])
    tile=be16(0xFF90)+be16(10)+be16(0)+be32(12+len(th)+2+len(pk))+bytes([0,1])+th+be16(0xFF93)+pk
    return main+tile+be16(0xFFD9)

W,H=int(sys.argv[1]),int(sys.argv[2]); NL=int(sys.argv[3]); ST=int(sys.argv[4],0) if len(sys.argv)>4 else 0; PP=int(sys.argv[5]) if len(sys.argv)>5 else 0
img=[[(x*37+y*11+(x*y)%7*20)&255 for x in range(W)] for y in range(H)]
cs=encode(img,W,H,NL,ST,PP)
print(cs.hex())
