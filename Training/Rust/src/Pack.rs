//! Lossless compression of POL1 sample files (value and policy data) with a model of the record
//! structure: `movegen pack IN OUT [threads] [block=RECORDS] [verify=0|1]`, `movegen unpack IN OUT
//! [threads]`. The output of unpack is byte-identical to the input of pack.
//!
//! Coder: binary range coder (LZMA style, 16-bit probabilities) with adaptive bit models in a hashed
//! context table. Each block of records is coded independently (fresh model), so blocks are packed
//! and unpacked in parallel; a block carries its record count, original length and FNV-1a checksum.
//! Record model:
//!   * board (wp, bp, k): square by square (0..31): occupied? / black? / king?, context = square,
//!     the diagonal neighbours one row back and the square two rows back, the previous square, and
//!     how many pieces / white pieces / kings were placed so far. Boards that are not a valid
//!     piece set (overlapping colours, king bit on an empty square) are escaped and stored as bytes.
//!   * value (i16): zigzag, 16-bit binary tree, context = material (piece difference, king
//!     difference, pieces on the board).
//!   * colour, moves-left, result, child count: one flag "same as the previous record", else bytes.
//!   * children (4 bytes each: move, capture flag, score i16): bytes, context = byte position and
//!     the previous byte of the child.
//! File: "DHZ1", version, the 12-byte POL1 header of the input (copied as is), block size; blocks:
//! records, original bytes, packed bytes, checksum (u64 each) + data; end: a block with 0 records
//! whose "original bytes" field holds the total record count.

use std::collections::BTreeMap;
use std::fs::File;
use std::io::{BufReader, BufWriter, Read, Write};
use std::sync::mpsc::{sync_channel, Receiver};
use std::sync::{Arc, Mutex};
use std::time::Instant;

const MAGIC: &[u8; 4] = b"DHZ1";
const VERSION: u32 = 2;
const TABLE_BITS: u32 = 24;
const COUNT_LIMIT: u32 = 1023;

// ---------------------------------------------------------------------------------------------
// adaptive bit model: P(bit = 0) in the high 16 bits, observation count in the low 10 bits

struct Model {
    t: Vec<u32>,
    recip: [u32; 1024],
}

impl Model {
    fn new() -> Self {
        let mut recip = [0u32; 1024];
        for (n, r) in recip.iter_mut().enumerate() {
            *r = (65536.0 / (n as f64 + 1.5)) as u32;
        }
        // 64-byte aligned table of 16-slot lines (one cache line each)
        let mut t = vec![0x8000_0000u32; (1 << TABLE_BITS) + 16];
        let off = (16 - (t.as_ptr() as usize / 4) % 16) % 16;
        t.drain(..off);
        t.truncate(1 << TABLE_BITS);
        Model { t, recip }
    }
    fn reset(&mut self) {
        self.t.fill(0x8000_0000);
    }
    /// Slot `slot` (0..15) of the cache line selected by `key`.
    #[inline(always)]
    fn idx(key: u64, slot: u32) -> usize {
        (((key.wrapping_mul(0x9E37_79B9_7F4A_7C15) >> (64 - (TABLE_BITS - 4))) as usize) << 4) | slot as usize
    }
    #[inline(always)]
    fn p0(&self, i: usize) -> u32 {
        (self.t[i] >> 16).clamp(1, 65535)
    }
    #[inline(always)]
    fn update(&mut self, i: usize, bit: u32) {
        let s = self.t[i];
        let p = (s >> 16) as i64;
        let n = s & 0x3FF;
        let target: i64 = if bit == 0 { 65535 } else { 0 };
        let p = (p + (((target - p) * self.recip[n as usize] as i64) >> 16)).clamp(0, 65535) as u32;
        self.t[i] = (p << 16) | (n + 1).min(COUNT_LIMIT);
    }
}

// key domains (top byte of the context key)
const D_ESC: u64 = 1 << 56;
const D_BOARD: u64 = 2 << 56;
const D_RAWBOARD: u64 = 3 << 56;
const D_VALUE: u64 = 4 << 56;
const D_SAME: u64 = 5 << 56;
const D_FIELD: u64 = 6 << 56;
const D_CHILD: u64 = 7 << 56;

// ---------------------------------------------------------------------------------------------
// range coder; the record model is written once against this trait (encoder: codes the given bit
// and returns it; decoder: ignores it and returns the decoded bit)

trait BitIo {
    fn code(&mut self, m: &mut Model, key: u64, slot: u32, bit: u32) -> u32;
}

struct Enc {
    low: u64,
    range: u32,
    cache: u8,
    cache_size: u64,
    out: Vec<u8>,
}

impl Enc {
    fn new() -> Self {
        Enc { low: 0, range: 0xFFFF_FFFF, cache: 0, cache_size: 1, out: Vec::new() }
    }
    #[inline(always)]
    fn shift_low(&mut self) {
        if (self.low as u32) < 0xFF00_0000 || (self.low >> 32) != 0 {
            let carry = (self.low >> 32) as u8;
            let mut temp = self.cache;
            loop {
                self.out.push(temp.wrapping_add(carry));
                temp = 0xFF;
                self.cache_size -= 1;
                if self.cache_size == 0 {
                    break;
                }
            }
            self.cache = ((self.low >> 24) & 0xFF) as u8;
        }
        self.cache_size += 1;
        self.low = (((self.low as u32) << 8) as u64) & 0xFFFF_FFFF;
    }
    fn finish(mut self) -> Vec<u8> {
        for _ in 0..5 {
            self.shift_low();
        }
        self.out
    }
}

impl BitIo for Enc {
    #[inline(always)]
    fn code(&mut self, m: &mut Model, key: u64, slot: u32, bit: u32) -> u32 {
        let i = Model::idx(key, slot);
        let bound = (self.range >> 16) * m.p0(i);
        if bit == 0 {
            self.range = bound;
        } else {
            self.low += bound as u64;
            self.range -= bound;
        }
        while self.range < (1 << 24) {
            self.range <<= 8;
            self.shift_low();
        }
        m.update(i, bit);
        bit
    }
}

struct Dec<'a> {
    code: u32,
    range: u32,
    buf: &'a [u8],
    pos: usize,
}

impl<'a> Dec<'a> {
    fn new(buf: &'a [u8]) -> Self {
        let mut d = Dec { code: 0, range: 0xFFFF_FFFF, buf, pos: 0 };
        for _ in 0..5 {
            d.code = (d.code << 8) | d.next() as u32;
        }
        d
    }
    #[inline(always)]
    fn next(&mut self) -> u8 {
        let b = self.buf.get(self.pos).copied().unwrap_or(0);
        self.pos += 1;
        b
    }
}

impl<'a> BitIo for Dec<'a> {
    #[inline(always)]
    fn code(&mut self, m: &mut Model, key: u64, slot: u32, _bit: u32) -> u32 {
        let i = Model::idx(key, slot);
        let bound = (self.range >> 16) * m.p0(i);
        let bit = if self.code < bound {
            self.range = bound;
            0
        } else {
            self.code -= bound;
            self.range -= bound;
            1
        };
        while self.range < (1 << 24) {
            self.range <<= 8;
            self.code = (self.code << 8) | self.next() as u32;
        }
        m.update(i, bit);
        bit
    }
}

// ---------------------------------------------------------------------------------------------
// record model

#[derive(Clone, Default)]
struct Rec {
    wp: u32,
    bp: u32,
    k: u32,
    c: u8,
    m: u16,
    r: u8,
    v: u16,
    children: Vec<[u8; 4]>,
}

impl Rec {
    fn parse(b: &[u8]) -> Rec {
        let u32at = |i: usize| u32::from_le_bytes(b[i..i + 4].try_into().unwrap());
        let n = b[18] as usize;
        Rec {
            wp: u32at(0),
            bp: u32at(4),
            k: u32at(8),
            c: b[12],
            m: u16::from_le_bytes([b[13], b[14]]),
            r: b[15],
            v: u16::from_le_bytes([b[16], b[17]]),
            children: (0..n).map(|j| b[19 + 4 * j..23 + 4 * j].try_into().unwrap()).collect(),
        }
    }
    fn write(&self, out: &mut Vec<u8>) {
        out.extend_from_slice(&self.wp.to_le_bytes());
        out.extend_from_slice(&self.bp.to_le_bytes());
        out.extend_from_slice(&self.k.to_le_bytes());
        out.push(self.c);
        out.extend_from_slice(&self.m.to_le_bytes());
        out.push(self.r);
        out.extend_from_slice(&self.v.to_le_bytes());
        out.push(self.children.len() as u8);
        for c in &self.children {
            out.extend_from_slice(c);
        }
    }
}

/// Squares behind square s (already coded): the diagonal neighbours one row back and the square
/// two rows back (32-square numbering, 4 squares per row).
fn context_squares() -> [Vec<usize>; 32] {
    std::array::from_fn(|s| {
        let (r, c) = (s / 4, s % 4);
        let mut v = Vec::new();
        if r > 0 {
            v.push(s - 4);
            if r % 2 == 1 && c > 0 {
                v.push(s - 5);
            }
            if r % 2 == 0 && c < 3 {
                v.push(s - 3);
            }
        }
        if s >= 8 {
            v.push(s - 8);
        }
        v
    })
}

/// Codes `nbits` bits (a multiple of 4) of `val`, msb first, as a binary tree under context key
/// `base` (bits 0..19 must be free): every 4-bit piece is a 15-node subtree in one cache line,
/// selected by the bits coded before it.
#[inline(always)]
fn code_tree<IO: BitIo>(io: &mut IO, m: &mut Model, base: u64, nbits: u32, val: u32) -> u32 {
    let mut prefix: u32 = 0;
    for j in (0..nbits / 4).rev() {
        let line = base | ((j as u64) << 16) | prefix as u64;
        let mut node: u32 = 1;
        for i in (0..4).rev() {
            let b = io.code(m, line, node, (val >> (4 * j + i)) & 1);
            node = (node << 1) | b;
        }
        prefix = (prefix << 4) | (node - 16);
    }
    prefix
}

struct Coder {
    m: Model,
    sq: [Vec<usize>; 32],
    prev: (u8, u16, u8, u8),
}

impl Coder {
    fn new() -> Self {
        Coder { m: Model::new(), sq: context_squares(), prev: (0, 0, 0, 0) }
    }
    fn reset(&mut self) {
        self.m.reset();
        self.prev = (0, 0, 0, 0);
    }

    /// Codes one record. Encoder: `r` holds the record. Decoder: `r` is filled in.
    fn code<IO: BitIo>(&mut self, io: &mut IO, r: &mut Rec) {
        let m = &mut self.m;
        // --- board
        let valid = (r.wp & r.bp) == 0 && (r.k & !(r.wp | r.bp)) == 0;
        let esc = io.code(m, D_ESC, 0, (!valid) as u32);
        let (mut wp, mut bp, mut k) = (0u32, 0u32, 0u32);
        if esc == 1 {
            let mut bytes = [0u8; 12];
            let src: Vec<u8> = [r.wp, r.bp, r.k].iter().flat_map(|x| x.to_le_bytes()).collect();
            for i in 0..12 {
                bytes[i] = code_tree(io, m, D_RAWBOARD | ((i as u64) << 20), 8, src[i] as u32) as u8;
            }
            wp = u32::from_le_bytes(bytes[0..4].try_into().unwrap());
            bp = u32::from_le_bytes(bytes[4..8].try_into().unwrap());
            k = u32::from_le_bytes(bytes[8..12].try_into().unwrap());
        } else {
            let mut sym = [0u64; 32]; // 0 empty, 1 white man, 2 white king, 3 black man, 4 black king
            let (mut placed, mut white, mut kings) = (0u64, 0u64, 0u64);
            for s in 0..32 {
                let mut key = s as u64;
                for &t in &self.sq[s] {
                    key = key * 5 + sym[t];
                }
                key = key * 5 + if s > 0 { sym[s - 1] } else { 0 };
                key = ((key * 25 + placed.min(24)) * 13 + white.min(12)) * 6 + kings.min(5);
                let key = D_BOARD | key;
                let occ = io.code(m, key, 0, ((r.wp | r.bp) >> s) & 1);
                if occ == 1 {
                    let black = io.code(m, key, 1, (r.bp >> s) & 1);
                    let king = io.code(m, key, 2 + black, (r.k >> s) & 1);
                    if black == 1 { bp |= 1 << s } else { wp |= 1 << s; white += 1 }
                    if king == 1 { k |= 1 << s; kings += 1 }
                    placed += 1;
                    sym[s] = 1 + 2 * black as u64 + king as u64;
                }
            }
        }
        // --- value, context = material
        let (wn, bn) = ((wp & !k).count_ones() as i64, (bp & !k).count_ones() as i64);
        let (wk, bk) = ((wp & k).count_ones() as i64, (bp & k).count_ones() as i64);
        let mat = (((wn + wk - bn - bk).clamp(-6, 6) + 6) * 7 + (wk - bk).clamp(-3, 3) + 3) * 25
            + (wn + wk + bn + bk).min(24);
        let v = r.v as i16;
        let zz = ((v << 1) ^ (v >> 15)) as u16 as u32;
        let zz = code_tree(io, m, D_VALUE | ((mat as u64) << 20), 16, zz);
        let v = ((zz >> 1) as i16) ^ -((zz & 1) as i16);
        // --- colour, moves-left, result, child count
        let cur = (r.c, r.m, r.r, r.children.len() as u8);
        let same = io.code(m, D_SAME, 0, (cur == self.prev) as u32);
        let f = if same == 1 {
            self.prev
        } else {
            let c = code_tree(io, m, D_FIELD | (0 << 20), 8, cur.0 as u32) as u8;
            let lo = code_tree(io, m, D_FIELD | (1 << 20), 8, (cur.1 & 0xFF) as u32);
            let hi = code_tree(io, m, D_FIELD | (2 << 20), 8, (cur.1 >> 8) as u32);
            let res = code_tree(io, m, D_FIELD | (3 << 20), 8, cur.2 as u32) as u8;
            let n = code_tree(io, m, D_FIELD | (4 << 20), 8, cur.3 as u32) as u8;
            (c, (lo | (hi << 8)) as u16, res, n)
        };
        self.prev = f;
        // --- children
        let mut children = Vec::with_capacity(f.3 as usize);
        for j in 0..f.3 as usize {
            let src = r.children.get(j).copied().unwrap_or([0; 4]);
            let mut ch = [0u8; 4];
            let mut prevb = 0u64;
            for b in 0..4 {
                let key = D_CHILD | ((b as u64) << 28) | (prevb << 20);
                ch[b] = code_tree(io, m, key, 8, src[b] as u32) as u8;
                prevb = ch[b] as u64;
            }
            children.push(ch);
        }
        *r = Rec { wp, bp, k, c: f.0, m: f.1, r: f.2, v: v as u16, children };
    }
}

fn fnv(data: &[u8]) -> u64 {
    let mut h: u64 = 0xcbf2_9ce4_8422_2325;
    for &b in data {
        h ^= b as u64;
        h = h.wrapping_mul(0x100_0000_01b3);
    }
    h
}

fn encode_block(c: &mut Coder, data: &[u8]) -> (u64, Vec<u8>) {
    c.reset();
    let mut enc = Enc::new();
    let (mut pos, mut n) = (0usize, 0u64);
    while pos < data.len() {
        let len = 19 + 4 * data[pos + 18] as usize;
        let mut r = Rec::parse(&data[pos..pos + len]);
        c.code(&mut enc, &mut r);
        pos += len;
        n += 1;
    }
    (n, enc.finish())
}

fn decode_block(c: &mut Coder, comp: &[u8], nrec: u64, orig_len: usize) -> Vec<u8> {
    c.reset();
    let mut dec = Dec::new(comp);
    let mut out = Vec::with_capacity(orig_len);
    let mut r = Rec::default();
    for _ in 0..nrec {
        c.code(&mut dec, &mut r);
        r.write(&mut out);
    }
    out
}

fn worker_pool<T: Send + 'static, U: Send + 'static>(
    threads: usize,
    rx: Receiver<(u64, T)>,
    f: impl Fn(&mut Coder, T) -> anyhow::Result<U> + Send + Sync + 'static,
) -> (Receiver<(u64, anyhow::Result<U>)>, Vec<std::thread::JoinHandle<()>>) {
    let rx = Arc::new(Mutex::new(rx));
    let f = Arc::new(f);
    let (otx, orx) = sync_channel(threads);
    let handles = (0..threads)
        .map(|_| {
            let (rx, otx, f) = (rx.clone(), otx.clone(), f.clone());
            std::thread::spawn(move || {
                let mut c = Coder::new();
                loop {
                    let job = rx.lock().unwrap().recv();
                    let Ok((id, t)) = job else { break };
                    if otx.send((id, f(&mut c, t))).is_err() {
                        break;
                    }
                }
            })
        })
        .collect();
    (orx, handles)
}

fn put_u64(w: &mut impl Write, v: u64) -> std::io::Result<()> {
    w.write_all(&v.to_le_bytes())
}
fn get_u64(r: &mut impl Read) -> std::io::Result<u64> {
    let mut b = [0u8; 8];
    r.read_exact(&mut b)?;
    Ok(u64::from_le_bytes(b))
}

/// Reads exactly buf.len() bytes; Ok(false) at a clean end of file (no byte read).
fn read_full(r: &mut impl Read, buf: &mut [u8]) -> anyhow::Result<bool> {
    let mut got = 0;
    while got < buf.len() {
        let n = r.read(&mut buf[got..])?;
        if n == 0 {
            anyhow::ensure!(got == 0, "truncated record at the end of the input");
            return Ok(false);
        }
        got += n;
    }
    Ok(true)
}

pub fn pack(input: &str, output: &str, threads: usize, block_records: u64, verify: bool) -> anyhow::Result<()> {
    let t0 = Instant::now();
    let mut rd = BufReader::with_capacity(16 << 20, File::open(input)?);
    let mut header = [0u8; 12];
    rd.read_exact(&mut header)?;
    anyhow::ensure!(&header[0..4] == &0x504F_4C31u32.to_le_bytes(), "{input} is not a POL1 file");
    let mut w = BufWriter::with_capacity(16 << 20, File::create(output)?);
    w.write_all(MAGIC)?;
    w.write_all(&VERSION.to_le_bytes())?;
    w.write_all(&header)?;
    put_u64(&mut w, block_records)?;

    let (tx, rx) = sync_channel::<(u64, Vec<u8>)>(2);
    let (orx, handles) = worker_pool(threads, rx, move |c, data: Vec<u8>| {
        let (n, comp) = encode_block(c, &data);
        if verify {
            let back = decode_block(c, &comp, n, data.len());
            anyhow::ensure!(back == data, "round trip mismatch in a block");
        }
        Ok((n, data.len() as u64, fnv(&data), comp))
    });
    let reader = std::thread::spawn(move || -> anyhow::Result<()> {
        let mut id = 0u64;
        let mut block = Vec::new();
        let mut n = 0u64;
        let mut head = [0u8; 19];
        loop {
            let more = read_full(&mut rd, &mut head)?;
            if more {
                block.extend_from_slice(&head);
                let extra = 4 * head[18] as usize;
                let start = block.len();
                block.resize(start + extra, 0);
                anyhow::ensure!(read_full(&mut rd, &mut block[start..])? || extra == 0, "truncated record");
                n += 1;
            }
            if (n == block_records || !more) && n > 0 {
                if tx.send((id, std::mem::take(&mut block))).is_err() {
                    break;
                }
                id += 1;
                n = 0;
            }
            if !more {
                break;
            }
        }
        Ok(())
    });
    let (mut next, mut pending, mut total, mut tin, mut tout) = (0u64, BTreeMap::new(), 0u64, 0u64, 0u64);
    for (id, res) in orx {
        pending.insert(id, res?);
        while let Some((n, len, sum, comp)) = pending.remove(&next) {
            for v in [n, len, comp.len() as u64, sum] {
                put_u64(&mut w, v)?;
            }
            w.write_all(&comp)?;
            total += n;
            tin += len;
            tout += comp.len() as u64;
            next += 1;
            if next % 16 == 0 {
                eprintln!("pack: {} records, {:.2} bytes/record, {:.0} s", total, tout as f64 / total as f64, t0.elapsed().as_secs_f64());
            }
        }
    }
    reader.join().unwrap()?;
    for h in handles {
        h.join().unwrap();
    }
    anyhow::ensure!(pending.is_empty(), "blocks missing");
    for v in [0, total, 0, 0] {
        put_u64(&mut w, v)?;
    }
    w.flush()?;
    println!(
        "packed {} records: {} -> {} bytes ({:.3} bytes/record, {:.1} % of the input){} in {:.0} s",
        total, tin + 12, tout, tout as f64 / total.max(1) as f64, 100.0 * tout as f64 / (tin + 12) as f64,
        if verify { ", every block verified" } else { "" }, t0.elapsed().as_secs_f64()
    );
    Ok(())
}

pub fn unpack(input: &str, output: &str, threads: usize) -> anyhow::Result<()> {
    let t0 = Instant::now();
    let mut rd = BufReader::with_capacity(16 << 20, File::open(input)?);
    let mut magic = [0u8; 4];
    rd.read_exact(&mut magic)?;
    anyhow::ensure!(&magic == MAGIC, "{input} is not a packed sample file");
    let mut ver = [0u8; 4];
    rd.read_exact(&mut ver)?;
    anyhow::ensure!(u32::from_le_bytes(ver) == VERSION, "unknown pack version");
    let mut header = [0u8; 12];
    rd.read_exact(&mut header)?;
    let _block_records = get_u64(&mut rd)?;
    let mut w = BufWriter::with_capacity(16 << 20, File::create(output)?);
    w.write_all(&header)?;

    let (tx, rx) = sync_channel::<(u64, (u64, u64, u64, Vec<u8>))>(2);
    let (orx, handles) = worker_pool(threads, rx, |c, (n, len, sum, comp): (u64, u64, u64, Vec<u8>)| {
        let data = decode_block(c, &comp, n, len as usize);
        anyhow::ensure!(data.len() as u64 == len && fnv(&data) == sum, "checksum mismatch in a block");
        Ok(data)
    });
    let reader = std::thread::spawn(move || -> anyhow::Result<u64> {
        let mut id = 0u64;
        loop {
            let n = get_u64(&mut rd)?;
            let len = get_u64(&mut rd)?;
            let clen = get_u64(&mut rd)?;
            let sum = get_u64(&mut rd)?;
            if n == 0 {
                return Ok(len); // end marker: total record count
            }
            let mut comp = vec![0u8; clen as usize];
            rd.read_exact(&mut comp)?;
            if tx.send((id, (n, len, sum, comp))).is_err() {
                anyhow::bail!("workers stopped");
            }
            id += 1;
        }
    });
    let (mut next, mut pending, mut bytes) = (0u64, BTreeMap::new(), 12u64);
    for (id, res) in orx {
        pending.insert(id, res?);
        while let Some(data) = pending.remove(&next) {
            w.write_all(&data)?;
            bytes += data.len() as u64;
            next += 1;
        }
    }
    let total = reader.join().unwrap()?;
    for h in handles {
        h.join().unwrap();
    }
    anyhow::ensure!(pending.is_empty(), "blocks missing");
    w.flush()?;
    println!("unpacked {} records ({} bytes, all block checksums correct) in {:.0} s", total, bytes, t0.elapsed().as_secs_f64());
    Ok(())
}
