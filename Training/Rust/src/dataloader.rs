use crate::Sample;
use crate::Sample::SampleIteratorTrait;

use byteorder::{LittleEndian, ReadBytesExt};
use rand::prelude::*;
use rayon::prelude::*;
use rip_shuffle::RipShuffleParallel;
use std::fs::File;
use std::io::prelude::*;
use std::io::BufReader;
use std::time::Instant;
use Sample::SampleType;

use crate::Sample::{read_policy_header, PolicySample, POLICY_HEADER_BYTES};
use std::io::SeekFrom;

/// Policy samples in shuffle buffers of `capacity` samples, read sequentially from
/// the file (wrapping around at the end). A background thread reads and shuffles
/// the NEXT buffer while the current one is consumed, so get_next() no longer
/// stalls for seconds at every refill. Sampling is unchanged: sequential read,
/// buffer shuffled (if `shuffle`), samples taken from the end of the buffer.
/// One shuffle buffer: the raw records (POL1 layout) back to back in one allocation,
/// their start offsets, and the (shuffled) order in which they are handed out.
/// No per-record allocation: reading, shuffling and dropping a buffer are cheap.
pub struct PolicyBlock {
    pub data: Vec<u8>,
    pub offsets: Vec<u64>,
    pub order: Vec<u32>,
    /// (file index of the next record, records read in the pass) before and after reading the buffer
    pub from: (u64, u64),
    pub to: (u64, u64),
    /// records read from the file for the buffer (with --min-pieces more than it holds)
    pub read: u64,
}

/// Raw record accessors (POL1: wp, bp, k u32; color i8; mlh i16; result i8; value i16;
/// n u8; n x (enc u8, capture u8, score i16)).
pub mod rec {
    #[inline]
    pub fn u32_at(r: &[u8], o: usize) -> u32 {
        u32::from_le_bytes([r[o], r[o + 1], r[o + 2], r[o + 3]])
    }
    #[inline]
    pub fn position(r: &[u8]) -> crate::Pos::Position {
        crate::Pos::Position { wp: u32_at(r, 0), bp: u32_at(r, 4), k: u32_at(r, 8), color: r[12] as i8 }
    }
    #[inline]
    pub fn value(r: &[u8]) -> i16 {
        i16::from_le_bytes([r[16], r[17]])
    }
    #[inline]
    pub fn n_children(r: &[u8]) -> usize {
        r[18] as usize
    }
    /// (enc, capture, score) of child c
    #[inline]
    pub fn child(r: &[u8], c: usize) -> (u8, bool, i16) {
        let o = 19 + 4 * c;
        (r[o], r[o + 1] != 0, i16::from_le_bytes([r[o + 2], r[o + 3]]))
    }
}

/// records of `data` (bounds in `offsets`) in the order `perm`, as a new buffer
fn gather(data: &[u8], offsets: &[u64], perm: &[u32]) -> (Vec<u8>, Vec<u64>) {
    let mut new_off: Vec<u64> = Vec::with_capacity(perm.len() + 1);
    let mut acc = 0u64;
    for &i in perm {
        new_off.push(acc);
        acc += offsets[i as usize + 1] - offsets[i as usize];
    }
    new_off.push(acc);
    let mut out = vec![0u8; acc as usize];
    // split the output into disjoint record ranges and fill them in parallel
    const CHUNK: usize = 1 << 15;
    let mut parts: Vec<(usize, &mut [u8])> = Vec::new();
    let mut rest: &mut [u8] = &mut out;
    let mut done = 0u64;
    let mut r = 0;
    while r < perm.len() {
        let e = std::cmp::min(r + CHUNK, perm.len());
        let len = (new_off[e] - done) as usize;
        let (head, tail) = rest.split_at_mut(len);
        parts.push((r, head));
        rest = tail;
        done = new_off[e];
        r = e;
    }
    parts.into_par_iter().for_each(|(start, buf)| {
        let mut w = 0usize;
        let end = std::cmp::min(start + CHUNK, perm.len());
        for &i in &perm[start..end] {
            let (s, e) = (offsets[i as usize] as usize, offsets[i as usize + 1] as usize);
            buf[w..w + (e - s)].copy_from_slice(&data[s..e]);
            w += e - s;
        }
    });
    (out, new_off)
}

pub struct PolicyDataLoader {
    block: Option<PolicyBlock>,
    pub num_samples: u64,
    rx: std::sync::mpsc::Receiver<std::io::Result<PolicyBlock>>,
    start: (u64, u64),
}

/// Every INDEX_STRIDE-th record's byte offset is remembered during the first pass
/// (records have variable length), so later passes can start at a random record.
const INDEX_STRIDE: u64 = 4096;

impl PolicyDataLoader {
    /// `rotate`: after every full pass over the file (num_samples records) the next
    /// pass starts at a random record (one of every INDEX_STRIDE) and wraps around,
    /// so every pass still reads every record exactly once, but the shuffle buffers
    /// (blocks of `capacity` consecutive records) differ from pass to pass.
    /// `limit` > 0: only the first `limit` records are used (a training subset of a
    /// shuffled file); the passes wrap around within them.
    /// `min_pieces` > 0: records with fewer pieces are skipped when the buffers are built (e.g. 9:
    /// no positions the 8-piece tablebase answers in play), except a random share `low_keep`
    /// (0 = skip all; e.g. 0.2 keeps every fifth: like loss weight 0.2 for them, but without
    /// computing the rest). The passes and their order are unchanged, the buffers hold fewer records.
    /// `threat_keep` < 1: of the records whose opponent (the side not to move) could capture only this random
    /// share is kept: the search evaluates such positions half as often as the data holds them.
    /// `start`: continue at a position() of an earlier loader (record, records read in the pass); (0, 0) = the
    /// file start. The records before it are walked over once (they have variable length).
    #[allow(clippy::too_many_arguments)]
    pub fn new(path: String, capacity: usize, shuffle: bool, rotate: bool, limit: u64, min_pieces: u32, low_keep: f64,
               start: (u64, u64), threat_keep: f64) -> std::io::Result<Self> {
        let file_len = std::fs::metadata(&path)?.len();
        let mut reader = BufReader::with_capacity(8 << 20, File::open(&path)?);
        let header_count = read_policy_header(&mut reader)?;
        let num_samples = if limit > 0 { std::cmp::min(limit, header_count) } else { header_count };
        let limited = num_samples < header_count;
        if start.0 > num_samples || start.1 > num_samples {
            return Err(std::io::Error::new(std::io::ErrorKind::InvalidInput,
                "the start position lies behind the end of the training file"));
        }
        let capa = std::cmp::min(num_samples as usize, capacity);
        // rendezvous channel: at most one finished buffer waits besides the one in use
        // shuffle buffers prepared ahead of the one in use: the thread blocks once this many
        // finished buffers wait (DH_PREFETCH_BUFFERS, default 2: smooths slow reads; each
        // costs one buffer of RAM). Same buffers in the same order as with 1.
        let ahead = std::env::var("DH_PREFETCH_BUFFERS").ok().and_then(|v| v.parse::<usize>().ok()).unwrap_or(2).max(1);
        let (tx, rx) = std::sync::mpsc::sync_channel(ahead - 1);
        std::thread::spawn(move || {
            let mut rng = StdRng::from_rng(thread_rng()).unwrap();
            let mut pos = POLICY_HEADER_BYTES; // byte offset of the next record
            let mut ordinal: u64 = 0; // file index of the next record
            let mut in_pass: u64 = 0; // records read in the current pass
            let mut index: Vec<(u64, u64)> = Vec::new(); // (ordinal, byte offset)
            let mut index_done = false;
            let mut avg_len: usize = 64;
            // continue an earlier run: walk to its position (record heads only), collecting the index
            while ordinal < start.0 {
                if rotate && ordinal % INDEX_STRIDE == 0 {
                    index.push((ordinal, pos));
                }
                let mut head = [0u8; 19];
                let step = reader.read_exact(&mut head).and_then(|_| reader.seek_relative(4 * head[18] as i64));
                if let Err(e) = step {
                    let _ = tx.send(Err(e));
                    return;
                }
                pos += 19 + 4 * head[18] as u64;
                ordinal += 1;
            }
            in_pass = in_pass.max(start.1);
            loop {
                let from = (ordinal, in_pass);
                let mut data: Vec<u8> = Vec::with_capacity(capa * (avg_len + 8));
                let mut offsets: Vec<u64> = Vec::with_capacity(capa);
                for _ in 0..capa {
                    if rotate && in_pass == num_samples {
                        // (complete, unless the run was resumed behind records not walked over yet)
                        index_done = index.last().map_or(true, |l| l.0 + INDEX_STRIDE >= num_samples);
                        in_pass = 0;
                        if !index.is_empty() {
                            let (o, p) = index[rng.gen_range(0..index.len())];
                            if let Err(e) = reader.seek(SeekFrom::Start(p)) {
                                let _ = tx.send(Err(e));
                                return;
                            }
                            ordinal = o;
                            pos = p;
                        }
                    }
                    if pos >= file_len || (limited && ordinal >= num_samples) {
                        // wrap to the first record (NOT rewind(): that is the header)
                        if let Err(e) = reader.seek(SeekFrom::Start(POLICY_HEADER_BYTES)) {
                            let _ = tx.send(Err(e));
                            return;
                        }
                        pos = POLICY_HEADER_BYTES;
                        ordinal = 0;
                        if !rotate {
                            index_done = true;
                        }
                    }
                    if rotate && !index_done && ordinal % INDEX_STRIDE == 0 && index.last().map_or(true, |l| ordinal > l.0) {
                        index.push((ordinal, pos));
                    }
                    // raw record: 19 header bytes (incl. the child count), then 4 per child
                    let start = data.len();
                    data.resize(start + 19, 0);
                    if let Err(e) = reader.read_exact(&mut data[start..]) {
                        let _ = tx.send(Err(e));
                        return;
                    }
                    let n = data[start + 18] as usize;
                    if n > 0 {
                        data.resize(start + 19 + 4 * n, 0);
                        if let Err(e) = reader.read_exact(&mut data[start + 19..]) {
                            let _ = tx.send(Err(e));
                            return;
                        }
                    }
                    pos += (19 + 4 * n) as u64;
                    ordinal += 1;
                    in_pass += 1;
                    if min_pieces > 0 {
                        let pieces = (rec::u32_at(&data[start..], 0) | rec::u32_at(&data[start..], 4)).count_ones();
                        if pieces < min_pieces && !(low_keep > 0.0 && rng.gen::<f64>() < low_keep) {
                            data.truncate(start);
                            continue;
                        }
                    }
                    if threat_keep < 1.0 {
                        let mut p = rec::position(&data[start..]);
                        p.color = -p.color;
                        if p.has_capture() && rng.gen::<f64>() >= threat_keep {
                            data.truncate(start);
                            continue;
                        }
                    }
                    offsets.push(start as u64);
                }
                if !offsets.is_empty() {
                    avg_len = data.len() / offsets.len() + 1;
                }
                offsets.push(data.len() as u64); // end of the last record
                if shuffle {
                    // shuffle physically: gather the records in random order into a new
                    // buffer (parallel, in this background thread), so the batch fill reads
                    // memory sequentially instead of one cache miss per record
                    let mut perm: Vec<u32> = (0..(offsets.len() - 1) as u32).collect();
                    perm.par_shuffle(&mut rng);
                    let (d2, o2) = gather(&data, &offsets, &perm);
                    data = d2;
                    offsets = o2;
                }
                let order: Vec<u32> = (0..(offsets.len() - 1) as u32).collect();
                if tx.send(Ok(PolicyBlock { data, offsets, order, from, to: (ordinal, in_pass), read: capa as u64 })).is_err() {
                    return; // loader dropped
                }
            }
        });
        Ok(PolicyDataLoader {
            block: None,
            num_samples,
            rx,
            start,
        })
    }

    /// How far the records handed out reach into the file: (index of the next record, records read in this
    /// pass). A buffer is shuffled, so inside it this is its share handed out so far: a loader started there
    /// repeats a few records of the buffer and leaves out as many.
    pub fn position(&self) -> (u64, u64) {
        let Some(b) = &self.block else { return self.start };
        let held = (b.offsets.len() - 1).max(1) as u64;
        let left = (b.read as u128 * b.order.len() as u128 / held as u128) as u64; // records still to come
        let n = self.num_samples;
        let in_pass = |v: u64| if v > n { v % n } else { v }; // (without rotation the count runs on)
        if left <= b.to.1 {
            ((b.to.0 + n - left) % n, in_pass(b.to.1 - left)) // the pass the buffer ends in
        } else {
            let done = b.read - left;
            ((b.from.0 + done) % n, in_pass(b.from.1 + done)) // the pass before
        }
    }

    fn refill(&mut self) -> std::io::Result<()> {
        if self.block.as_ref().map_or(true, |b| b.order.is_empty()) {
            self.block = Some(self.rx.recv().map_err(|_| {
                std::io::Error::new(std::io::ErrorKind::Other, "policy loader thread ended")
            })??);
        }
        Ok(())
    }

    /// Hands the next `n` records (raw bytes, see `rec`) to `f(i, record)`, i = 0..n,
    /// in the same order get_next() would return them (from the end of the buffer).
    pub fn visit<F: FnMut(usize, &[u8]) -> Result<(), String>>(&mut self, n: usize, mut f: F) -> std::io::Result<Result<(), String>> {
        let mut i = 0;
        while i < n {
            self.refill()?;
            let b = self.block.as_mut().unwrap();
            let take = std::cmp::min(n - i, b.order.len());
            let from = b.order.len() - take;
            for (k, &idx) in b.order[from..].iter().rev().enumerate() {
                let (s, e) = (b.offsets[idx as usize] as usize, b.offsets[idx as usize + 1] as usize);
                if let Err(err) = f(i + k, &b.data[s..e]) {
                    return Ok(Err(err));
                }
            }
            b.order.truncate(from);
            i += take;
        }
        Ok(Ok(()))
    }

    pub fn get_next(&mut self) -> std::io::Result<PolicySample> {
        self.refill()?;
        let b = self.block.as_mut().unwrap();
        let idx = b.order.pop().unwrap() as usize;
        let r = &b.data[b.offsets[idx] as usize..b.offsets[idx + 1] as usize];
        let mut ps = PolicySample::new(Sample::Sample::default());
        ps.read_into(&mut &r[..])?;
        Ok(ps)
    }
}

#[derive(Debug)]
pub struct DataLoader {
    reader: std::io::BufReader<std::fs::File>,
    pub path: String,
    shuff_buf: Vec<Sample::Sample>,
    shuffle: bool,
    pub num_samples: Option<u64>,
    capa: usize,
    rng: StdRng,
}

impl DataLoader {
    pub fn new(path: String, capacity: usize, shuffle: bool) -> std::io::Result<DataLoader> {
        let file = File::open(path.clone())?;
        let file_length = file.metadata().unwrap().len();
        let mut data_loader = DataLoader {
            reader: BufReader::with_capacity(1000000, file),
            path: path.clone(),
            shuff_buf: Vec::new(),
            num_samples: Some(100000000),
            shuffle,
            capa: capacity,
            rng: StdRng::from_rng(thread_rng()).unwrap(),
        };
        let packed_size_on_disk: u64 = 18;
        data_loader.num_samples = Some(file_length / packed_size_on_disk);
        data_loader.capa = std::cmp::min(
            data_loader.num_samples.unwrap_or(0) as usize,
            data_loader.capa,
        );
        return Ok(data_loader);
    }

    pub fn read(&mut self) -> std::io::Result<Sample::Sample> {
        let has_data_left = self.reader.has_data_left()?;
        if !has_data_left {
            println!("Reached the end of the file and buffer is empty");
            self.reader.rewind()?;
        }

        let mut sample = Sample::Sample::default();
        sample.read_into(&mut self.reader)?;
        Ok(sample)
    }

    pub fn get_next(&mut self) -> std::io::Result<Sample::Sample> {
        if self.shuff_buf.is_empty() {
            for _ in 0..self.capa {
                let result = self.read()?;
                self.shuff_buf.push(result);
            }
            if self.shuffle {
                let shuff_time = Instant::now();
                self.shuff_buf.par_shuffle(&mut self.rng);
                println!("Shuffled the buffer");
                println!("ShuffleTime {}", shuff_time.elapsed().as_millis());
            }
        }

        let sample = self.shuff_buf.pop().unwrap();
        Ok(sample)
    }
}

/// Prints `num_samples` random positions from a policy file (as written by
/// `rescoring_children`, with header) together with their soft targets.
///
/// Soft targets are computed exactly like in training (Experimental.py):
/// softmax(policy_score(score) / temperature) over the non-capture children.
/// Rows with fewer than 2 such children are skipped, since training drops them too.
/// Positions are picked by reservoir sampling over the whole file.
pub fn print_soft_targets(path: &str, num_samples: usize, temperature: f32) -> std::io::Result<()> {
    use crate::Pos::MoveList;
    use std::collections::HashMap;

    let mut reader = BufReader::with_capacity(1_000_000, File::open(path)?);
    let total = read_policy_header(&mut reader)?;
    let mut rng = thread_rng();
    let mut reservoir: Vec<PolicySample> = Vec::with_capacity(num_samples);
    let mut seen: u64 = 0;
    loop {
        let mut ps = PolicySample::new(Sample::Sample::default());
        match ps.read_into(&mut reader) {
            Ok(()) => {}
            Err(e) if e.kind() == std::io::ErrorKind::UnexpectedEof => break,
            Err(e) => return Err(e),
        }
        if ps.children.iter().filter(|c| !c.capture).count() < 2 {
            continue;
        }
        seen += 1;
        if reservoir.len() < num_samples {
            reservoir.push(ps);
        } else {
            let j = rng.gen_range(0..seen);
            if (j as usize) < num_samples {
                reservoir[j as usize] = ps;
            }
        }
    }
    println!(
        "{} samples in file, {} with >= 2 moves, showing {} (temperature {})",
        total,
        seen,
        reservoir.len(),
        temperature
    );

    for (n, ps) in reservoir.iter().enumerate() {
        let mut pos = ps.sample.position;
        // same as PolicyBatchProvider::fill: children are encoded from white's view
        if pos.color == -1 {
            pos = pos.get_color_flip();
        }

        // move-index -> "from-to", using the same square numbers as the FEN
        let mut list = MoveList::new();
        list.get_moves(pos);
        let mut notation: HashMap<i32, String> = HashMap::new();
        for m in list.iter() {
            notation.insert(
                m.get_move_encoding(),
                format!("{}-{}", m.get_from_index() + 1, m.get_to_index() + 1),
            );
        }

        let children: Vec<_> = ps.children.iter().filter(|c| !c.capture).collect();
        let max = children
            .iter()
            .map(|c| Sample::policy_score(c.score) / temperature)
            .fold(f32::NEG_INFINITY, f32::max);
        let exps: Vec<f32> = children
            .iter()
            .map(|c| (Sample::policy_score(c.score) / temperature - max).exp())
            .collect();
        let sum: f32 = exps.iter().sum();
        let mut rows: Vec<(u8, f32, i16)> = children
            .iter()
            .zip(exps.iter())
            .map(|(c, e)| (c.enc, e / sum, c.score))
            .collect();
        rows.sort_by(|a, b| b.1.partial_cmp(&a.1).unwrap());

        println!();
        println!("===== Sample {}/{}  (root value {}) =====", n + 1, reservoir.len(), ps.sample.value);
        pos.print_position();
        println!();
        println!("{:>5}  {:<7}  {}", "index", "move", "probability (value)");
        for (enc, p, score) in rows {
            let mv = notation.get(&(enc as i32)).map(String::as_str).unwrap_or("??");
            println!("{:>5}  {:<7}  {:.4} ({})", enc, mv, p, score);
        }
        println!();
        println!("FEN: {}", pos.get_fen_string());
    }
    Ok(())
}
