//! `pl6 check-tls`: the TLS directory of a PE32+ image. The runtime executable's TLS raw data (End - Start of the
//! template) must stay 0x5BE: the title's TLS template is laid out against it.

pub struct Tls {
    pub start: u64,
    pub end: u64,
    pub zero_fill: u32,
}

fn u16le(b: &[u8], o: usize) -> Option<u16> {
    Some(u16::from_le_bytes(b.get(o..o + 2)?.try_into().ok()?))
}
fn u32le(b: &[u8], o: usize) -> Option<u32> {
    Some(u32::from_le_bytes(b.get(o..o + 4)?.try_into().ok()?))
}
fn u64le(b: &[u8], o: usize) -> Option<u64> {
    Some(u64::from_le_bytes(b.get(o..o + 8)?.try_into().ok()?))
}

pub fn read(image: &[u8]) -> Result<Option<Tls>, String> {
    let e = |m: &str| m.to_string();
    if image.get(0..2) != Some(b"MZ") {
        return Err(e("not an MZ image"));
    }
    let pe = u32le(image, 0x3c).ok_or("truncated")? as usize;
    if image.get(pe..pe + 4) != Some(b"PE\0\0") {
        return Err(e("no PE signature"));
    }
    let coff = pe + 4;
    let sections = u16le(image, coff + 2).ok_or("truncated")? as usize;
    let opt_size = u16le(image, coff + 16).ok_or("truncated")? as usize;
    let opt = coff + 20;
    if u16le(image, opt).ok_or("truncated")? != 0x20b {
        return Err(e("not a PE32+ (64-bit) image"));
    }
    let base = u64le(image, opt + 24).ok_or("truncated")?;
    let ndirs = u32le(image, opt + 108).ok_or("truncated")? as usize;
    if ndirs <= 9 {
        return Ok(None);
    }
    let tls_rva = u32le(image, opt + 112 + 9 * 8).ok_or("truncated")?;
    if tls_rva == 0 {
        return Ok(None);
    }
    let sect = opt + opt_size;
    let mut file_off = None;
    for i in 0..sections {
        let s = sect + i * 40;
        let vsize = u32le(image, s + 8).ok_or("truncated")?;
        let va = u32le(image, s + 12).ok_or("truncated")?;
        let raw = u32le(image, s + 20).ok_or("truncated")?;
        let rsize = u32le(image, s + 16).ok_or("truncated")?;
        if tls_rva >= va && tls_rva < va + vsize.max(rsize) {
            file_off = Some((tls_rva - va + raw) as usize);
        }
    }
    let o = file_off.ok_or("TLS directory outside every section")?;
    let start = u64le(image, o).ok_or("truncated")?;
    let end = u64le(image, o + 8).ok_or("truncated")?;
    let zero_fill = u32le(image, o + 32).ok_or("truncated")?;
    let _ = base;
    Ok(Some(Tls { start, end, zero_fill }))
}

#[cfg(test)]
mod tests {
    use super::*;
    /// A synthetic PE32+ with one section holding a TLS directory.
    fn image(start: u64, end: u64) -> Vec<u8> {
        let mut b = vec![0u8; 0x400];
        b[0..2].copy_from_slice(b"MZ");
        b[0x3c..0x40].copy_from_slice(&0x80u32.to_le_bytes());
        b[0x80..0x84].copy_from_slice(b"PE\0\0");
        let coff = 0x84;
        b[coff + 2..coff + 4].copy_from_slice(&1u16.to_le_bytes());
        b[coff + 16..coff + 18].copy_from_slice(&240u16.to_le_bytes());
        let opt = coff + 20;
        b[opt..opt + 2].copy_from_slice(&0x20bu16.to_le_bytes());
        b[opt + 108..opt + 112].copy_from_slice(&16u32.to_le_bytes());
        b[opt + 112 + 72..opt + 112 + 76].copy_from_slice(&0x1000u32.to_le_bytes());
        let s = opt + 240;
        b[s + 8..s + 12].copy_from_slice(&0x200u32.to_le_bytes());
        b[s + 12..s + 16].copy_from_slice(&0x1000u32.to_le_bytes());
        b[s + 16..s + 20].copy_from_slice(&0x200u32.to_le_bytes());
        b[s + 20..s + 24].copy_from_slice(&0x200u32.to_le_bytes());
        b[0x200..0x208].copy_from_slice(&start.to_le_bytes());
        b[0x208..0x210].copy_from_slice(&end.to_le_bytes());
        b
    }
    #[test]
    fn reads_tls_raw_size() {
        let t = read(&image(0x1400_0000, 0x1400_05BE)).unwrap().unwrap();
        assert_eq!(t.end - t.start, 0x5BE);
    }
}
