//! Prints llvm-mc's outcome for hex instruction words given on the command line (`0x7e0002f2 0x40061406`).
fn main() -> std::io::Result<()> {
    let mc = llvm_mc::LlvmMc::new(llvm_mc::LlvmMc::locate().expect("llvm-mc"), "gfx1013");
    let inputs: Vec<Vec<u8>> = std::env::args()
        .skip(1)
        .map(|a| {
            a.split('_')
                .flat_map(|w| {
                    u32::from_str_radix(w.trim_start_matches("0x"), 16)
                        .unwrap()
                        .to_le_bytes()
                })
                .collect()
        })
        .collect();
    for (i, o) in mc.disassemble(&inputs)?.iter().enumerate() {
        println!("{i}: {o:?}");
    }
    Ok(())
}
