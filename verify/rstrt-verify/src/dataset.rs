//! Parser and validator for `dataset.bin`.

use std::fs;
use std::path::Path;

const MAGIC: &[u8; 8] = b"RSTRTV01";
const VERSION: u32 = 1;
const HEADER_LEN: usize = 40;

const B: usize = 128;
const T: usize = 200;
const F: usize = 61;
const C: usize = 2;

#[derive(Debug)]
pub struct Dataset {
    pub b: usize,
    pub t: usize,
    pub f: usize,
    pub cases: Vec<Case>,
}

#[derive(Debug)]
pub struct Case {
    pub id: u32,
    pub lengths: Vec<i64>,
    pub feature: Vec<f32>,
    pub ref_probs: Vec<f32>,
    pub ref_margin: Vec<f32>,
}

pub fn load_dataset(path: &Path) -> Result<Dataset, String> {
    let bytes = fs::read(path).map_err(|e| format!("read dataset '{}': {e}", path.display()))?;
    parse_dataset(&bytes).map_err(|e| format!("invalid dataset '{}': {e}", path.display()))
}

fn parse_dataset(bytes: &[u8]) -> Result<Dataset, String> {
    if bytes.len() < HEADER_LEN {
        return Err(format!(
            "file too short: {} bytes, need at least {HEADER_LEN}-byte header",
            bytes.len()
        ));
    }
    if &bytes[0..8] != MAGIC {
        return Err(format!(
            "bad magic {:?} (expected \"RSTRTV01\")",
            String::from_utf8_lossy(&bytes[0..8])
        ));
    }

    let version = read_u32_le(&bytes[8..12]);
    if version != VERSION {
        return Err(format!(
            "unsupported version {version} (expected {VERSION})"
        ));
    }

    let case_count = read_u32_le(&bytes[12..16]) as usize;
    let b = read_u32_le(&bytes[16..20]) as usize;
    let t = read_u32_le(&bytes[20..24]) as usize;
    let f = read_u32_le(&bytes[24..28]) as usize;
    let c = read_u32_le(&bytes[28..32]) as usize;
    let reserved = read_u64_le(&bytes[32..40]);

    if b != B {
        return Err(format!("header B={b}, expected {B}"));
    }
    if t != T {
        return Err(format!("header T={t}, expected {T}"));
    }
    if f != F {
        return Err(format!("header F={f}, expected {F}"));
    }
    if c != C {
        return Err(format!("header C={c}, expected {C}"));
    }
    if reserved != 0 {
        return Err(format!("header reserved={reserved}, expected 0"));
    }
    if case_count == 0 {
        return Err("dataset contains no cases".to_string());
    }

    let expected_len = expected_file_len(b, t, f, c, case_count)?;
    if bytes.len() != expected_len {
        return Err(format!(
            "file size mismatch: expected {expected_len} bytes for {case_count} cases, got {}",
            bytes.len()
        ));
    }

    let mut off = HEADER_LEN;
    let mut cases = Vec::with_capacity(case_count);
    for index in 0..case_count {
        let case_id = read_u32_le(take(bytes, &mut off, 4, "case_id")?);
        if case_id != index as u32 {
            return Err(format!(
                "case {index}: case_id={case_id}, expected {}",
                index as u32
            ));
        }
        let case_reserved = read_u32_le(take(bytes, &mut off, 4, "case reserved")?);
        if case_reserved != 0 {
            return Err(format!(
                "case {case_id}: reserved={case_reserved}, expected 0"
            ));
        }

        let lengths: Vec<i64> = take(bytes, &mut off, b * 8, "lengths")?
            .chunks_exact(8)
            .map(|chunk| {
                i64::from_le_bytes([
                    chunk[0], chunk[1], chunk[2], chunk[3], chunk[4], chunk[5], chunk[6], chunk[7],
                ])
            })
            .collect();
        for (i, &len) in lengths.iter().enumerate() {
            if !(1..=t as i64).contains(&len) {
                return Err(format!(
                    "case {case_id}: lengths[{i}]={len} out of range 1..={t}"
                ));
            }
        }

        let feature = read_f32_le_vec(take(bytes, &mut off, b * t * f * 4, "feature")?);

        let ref_probs = read_f32_le_vec(take(bytes, &mut off, b * t * c * 4, "ref_probs")?);

        let ref_margin = read_f32_le_vec(take(bytes, &mut off, b * t * 4, "ref_margin")?);

        cases.push(Case {
            id: case_id,
            lengths,
            feature,
            ref_probs,
            ref_margin,
        });
    }

    debug_assert_eq!(off, bytes.len());
    Ok(Dataset { b, t, f, cases })
}

fn expected_file_len(
    b: usize,
    t: usize,
    f: usize,
    c: usize,
    case_count: usize,
) -> Result<usize, String> {
    let overflow = || "file size calculation overflow".to_string();
    let bt = b.checked_mul(t).ok_or_else(overflow)?;
    let lengths_bytes = b.checked_mul(8).ok_or_else(overflow)?;
    let feature_bytes = bt
        .checked_mul(f)
        .and_then(|v| v.checked_mul(4))
        .ok_or_else(overflow)?;
    let probs_bytes = bt
        .checked_mul(c)
        .and_then(|v| v.checked_mul(4))
        .ok_or_else(overflow)?;
    let margin_bytes = bt.checked_mul(4).ok_or_else(overflow)?;

    let per_case = 8usize
        .checked_add(lengths_bytes)
        .and_then(|v| v.checked_add(feature_bytes))
        .and_then(|v| v.checked_add(probs_bytes))
        .and_then(|v| v.checked_add(margin_bytes))
        .ok_or_else(overflow)?;
    let all_cases = case_count.checked_mul(per_case).ok_or_else(overflow)?;
    HEADER_LEN.checked_add(all_cases).ok_or_else(overflow)
}

fn take<'a>(bytes: &'a [u8], off: &mut usize, len: usize, what: &str) -> Result<&'a [u8], String> {
    let end = off
        .checked_add(len)
        .ok_or_else(|| format!("offset overflow while reading {what}"))?;
    if end > bytes.len() {
        return Err(format!(
            "truncated while reading {what} at offset {}: need {len} bytes, have {}",
            *off,
            bytes.len().saturating_sub(*off)
        ));
    }
    let slice = &bytes[*off..end];
    *off = end;
    Ok(slice)
}

fn read_f32_le_vec(buf: &[u8]) -> Vec<f32> {
    buf.chunks_exact(4)
        .map(|chunk| f32::from_le_bytes([chunk[0], chunk[1], chunk[2], chunk[3]]))
        .collect()
}

fn read_u32_le(buf: &[u8]) -> u32 {
    u32::from_le_bytes([buf[0], buf[1], buf[2], buf[3]])
}

fn read_u64_le(buf: &[u8]) -> u64 {
    u64::from_le_bytes([
        buf[0], buf[1], buf[2], buf[3], buf[4], buf[5], buf[6], buf[7],
    ])
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::fs;
    use std::path::PathBuf;
    use std::sync::atomic::{AtomicU64, Ordering};

    static TEMP_COUNTER: AtomicU64 = AtomicU64::new(0);

    struct TempFile {
        path: PathBuf,
    }

    impl TempFile {
        fn new(tag: &str, bytes: &[u8]) -> Self {
            let n = TEMP_COUNTER.fetch_add(1, Ordering::Relaxed);
            let mut path = std::env::temp_dir();
            path.push(format!(
                "rstrt_verify_dataset_{}_{}_{}.bin",
                std::process::id(),
                n,
                tag
            ));
            fs::write(&path, bytes).unwrap();
            Self { path }
        }
    }

    impl Drop for TempFile {
        fn drop(&mut self) {
            let _ = fs::remove_file(&self.path);
        }
    }

    fn encode_header(
        magic: &[u8; 8],
        version: u32,
        case_count: u32,
        b: u32,
        t: u32,
        f: u32,
        c: u32,
        reserved: u64,
    ) -> Vec<u8> {
        let mut buf = Vec::with_capacity(HEADER_LEN);
        buf.extend_from_slice(magic);
        buf.extend_from_slice(&version.to_le_bytes());
        buf.extend_from_slice(&case_count.to_le_bytes());
        buf.extend_from_slice(&b.to_le_bytes());
        buf.extend_from_slice(&t.to_le_bytes());
        buf.extend_from_slice(&f.to_le_bytes());
        buf.extend_from_slice(&c.to_le_bytes());
        buf.extend_from_slice(&reserved.to_le_bytes());
        buf
    }

    fn encode_case(buf: &mut Vec<u8>, case: &Case) {
        buf.extend_from_slice(&case.id.to_le_bytes());
        buf.extend_from_slice(&0u32.to_le_bytes());
        for &len in &case.lengths {
            buf.extend_from_slice(&len.to_le_bytes());
        }
        for &v in &case.feature {
            buf.extend_from_slice(&v.to_le_bytes());
        }
        for &v in &case.ref_probs {
            buf.extend_from_slice(&v.to_le_bytes());
        }
        for &v in &case.ref_margin {
            buf.extend_from_slice(&v.to_le_bytes());
        }
    }

    fn encode_dataset(cases: &[Case]) -> Vec<u8> {
        let mut buf = encode_header(
            MAGIC,
            VERSION,
            cases.len() as u32,
            B as u32,
            T as u32,
            F as u32,
            C as u32,
            0,
        );
        for case in cases {
            encode_case(&mut buf, case);
        }
        buf
    }

    fn valid_case(id: u32) -> Case {
        let feature_len = B * T * F;
        let mut feature = vec![0.0f32; feature_len];
        feature[0] = 1.0;
        feature[feature_len - 1] = 4.0;

        let mut ref_probs = vec![0.0f32; B * T * C];
        for pos in 0..B * T {
            ref_probs[pos * 2] = (pos % 5) as f32;
            ref_probs[pos * 2 + 1] = 0.25 + (pos % 3) as f32 * 0.1;
        }

        let ref_margin = vec![0.1f32; B * T];
        let lengths = (0..B).map(|i| ((i % T) + 1) as i64).collect();
        Case {
            id,
            lengths,
            feature,
            ref_probs,
            ref_margin,
        }
    }

    fn load_bytes(tag: &str, bytes: &[u8]) -> Result<Dataset, String> {
        let file = TempFile::new(tag, bytes);
        load_dataset(&file.path)
    }

    #[test]
    fn roundtrip_valid_dataset() {
        let cases = vec![valid_case(0), valid_case(1)];
        let bytes = encode_dataset(&cases);
        let ds = load_bytes("roundtrip", &bytes).unwrap();

        assert_eq!(ds.b, B);
        assert_eq!(ds.t, T);
        assert_eq!(ds.f, F);
        assert_eq!(ds.cases.len(), 2);
        for (loaded, expected) in ds.cases.iter().zip(&cases) {
            assert_eq!(loaded.id, expected.id);
            assert_eq!(loaded.lengths, expected.lengths);
            assert_eq!(loaded.feature, expected.feature);
            assert_eq!(loaded.ref_probs, expected.ref_probs);
            assert_eq!(loaded.ref_margin, expected.ref_margin);
        }
    }

    #[test]
    fn rejects_short_header() {
        let err = load_bytes("short", b"RSTRTV01").unwrap_err();
        assert!(err.contains("too short"), "err={err}");
        let err = load_bytes("empty", &[]).unwrap_err();
        assert!(err.contains("too short"), "err={err}");
    }

    #[test]
    fn rejects_bad_magic() {
        let mut bytes = encode_dataset(&[valid_case(0)]);
        bytes[0] = b'X';
        let err = load_bytes("magic", &bytes).unwrap_err();
        assert!(err.contains("magic"), "err={err}");
    }

    #[test]
    fn rejects_bad_version() {
        let mut bytes = encode_dataset(&[]);
        bytes[8..12].copy_from_slice(&2u32.to_le_bytes());
        let err = load_bytes("version", &bytes).unwrap_err();
        assert!(err.contains("version 2"), "err={err}");
    }

    #[test]
    fn rejects_wrong_header_dims() {
        let header =
            |b: u32, t: u32, f: u32, c: u32| encode_header(MAGIC, VERSION, 0, b, t, f, c, 0);
        for (bytes, needle) in [
            (header(64, T as u32, F as u32, C as u32), "B=64"),
            (header(B as u32, 100, F as u32, C as u32), "T=100"),
            (header(B as u32, T as u32, 60, C as u32), "F=60"),
            (header(B as u32, T as u32, F as u32, 5), "C=5"),
        ] {
            let err = load_bytes("dims", &bytes).unwrap_err();
            assert!(err.contains(needle), "needle={needle} err={err}");
        }
    }

    #[test]
    fn rejects_nonzero_header_reserved() {
        let bytes = encode_header(MAGIC, VERSION, 0, B as u32, T as u32, F as u32, C as u32, 7);
        let err = load_bytes("hdrreserved", &bytes).unwrap_err();
        assert!(err.contains("reserved=7"), "err={err}");
    }

    #[test]
    fn rejects_wrong_file_size() {
        let mut bytes = encode_dataset(&[valid_case(0)]);
        bytes.pop();
        let err = load_bytes("truncated", &bytes).unwrap_err();
        assert!(err.contains("file size mismatch"), "err={err}");

        let mut bytes = encode_dataset(&[valid_case(0)]);
        bytes.push(0);
        let err = load_bytes("extra", &bytes).unwrap_err();
        assert!(err.contains("file size mismatch"), "err={err}");

        let mut bytes = encode_dataset(&[valid_case(0)]);
        bytes[12..16].copy_from_slice(&2u32.to_le_bytes());
        let err = load_bytes("count", &bytes).unwrap_err();
        assert!(err.contains("file size mismatch"), "err={err}");
    }

    #[test]
    fn rejects_bad_case_id() {
        let bytes = encode_dataset(&[valid_case(1)]);
        let err = load_bytes("caseid", &bytes).unwrap_err();
        assert!(err.contains("case_id=1"), "err={err}");

        let bytes = encode_dataset(&[valid_case(0), valid_case(2)]);
        let err = load_bytes("caseid2", &bytes).unwrap_err();
        assert!(err.contains("case 1: case_id=2"), "err={err}");
    }

    #[test]
    fn rejects_nonzero_case_reserved() {
        let bytes = encode_dataset(&[valid_case(0)]);
        let mut bytes = bytes;
        bytes[HEADER_LEN + 4..HEADER_LEN + 8].copy_from_slice(&3u32.to_le_bytes());
        let err = load_bytes("casereserved", &bytes).unwrap_err();
        assert!(err.contains("reserved=3"), "err={err}");
    }

    #[test]
    fn rejects_bad_lengths() {
        for bad in [0i64, 201, -1] {
            let mut case = valid_case(0);
            case.lengths[3] = bad;
            let bytes = encode_dataset(&[case]);
            let err = load_bytes("length", &bytes).unwrap_err();
            assert!(
                err.contains(&format!("lengths[3]={bad} out of range 1..=200")),
                "bad={bad} err={err}"
            );
        }
    }

    #[test]
    fn rejects_empty_dataset() {
        let bytes = encode_dataset(&[]);
        let err = load_bytes("emptycases", &bytes).unwrap_err();
        assert!(err.contains("no cases"), "err={err}");
    }

    #[test]
    fn preserves_nonfinite_and_negative_values_for_compare() {
        let mut case = valid_case(0);
        case.feature[123] = f32::NAN;
        case.ref_probs[5] = f32::INFINITY;
        case.ref_margin[7] = -0.5;
        let bytes = encode_dataset(&[case]);
        let ds = load_bytes("values", &bytes).unwrap();
        assert!(ds.cases[0].feature[123].is_nan());
        assert!(ds.cases[0].ref_probs[5].is_infinite());
        assert_eq!(ds.cases[0].ref_margin[7], -0.5);
    }
}
