//! pl6: the PROJECT L6 tool.
//!
//!   pl6 migrate [--dry-run] [--config FILE] [--out DIR] [--report DIR]
//!       Build the new tree from the old repositories (see migrate.rs). Default config: <out>/local/migrate.cfg,
//!       default report folder: <out>/local/migrate_report. --dry-run writes only the report.
//!   pl6 check-tls <exe> [--expect 0x5BE]
//!       Print the TLS raw data size of a PE32+ image; exit 1 when it is not the expected size.
//!   pl6 gen-d3d12-stubs --out FILE [--header d3d12.h] Interface...
//!       Generate the D3D12 COM stub classes (run by runtime/CMakeLists.txt at build time).

mod envrw;
mod git;
mod hidden;
mod json;
mod lex;
mod migrate;
mod registry;
mod rules;
mod stubs;
mod tls;

use std::path::PathBuf;
use std::process::ExitCode;

fn usage() -> ExitCode {
    eprintln!(
        "usage:\n  pl6 migrate [--dry-run] [--config FILE] [--out DIR] [--report DIR]\n  pl6 check-tls <exe> [--expect 0x5BE]\n  pl6 gen-d3d12-stubs --out FILE [--header d3d12.h] Interface..."
    );
    ExitCode::from(2)
}

fn main() -> ExitCode {
    let args: Vec<String> = std::env::args().skip(1).collect();
    let Some(cmd) = args.first() else { return usage() };
    let rest = &args[1..];
    let r = match cmd.as_str() {
        "migrate" => cmd_migrate(rest),
        "check-tls" => cmd_tls(rest),
        "gen-d3d12-stubs" => cmd_stubs(rest),
        "-h" | "--help" | "help" => return usage(),
        _ => return usage(),
    };
    match r {
        Ok(code) => code,
        Err(e) => {
            eprintln!("pl6 {cmd}: {e}");
            ExitCode::from(2)
        }
    }
}

fn value(rest: &[String], i: &mut usize) -> Result<String, String> {
    *i += 1;
    rest.get(*i).cloned().ok_or_else(|| format!("{} needs a value", rest[*i - 1]))
}

fn cmd_migrate(rest: &[String]) -> Result<ExitCode, String> {
    let mut dry = false;
    let mut out = PathBuf::from(".");
    let mut config = None;
    let mut report = None;
    let mut i = 0;
    while i < rest.len() {
        match rest[i].as_str() {
            "--dry-run" => dry = true,
            "--out" => out = value(rest, &mut i)?.into(),
            "--config" => config = Some(PathBuf::from(value(rest, &mut i)?)),
            "--report" => report = Some(PathBuf::from(value(rest, &mut i)?)),
            x => return Err(format!("unknown argument {x}")),
        }
        i += 1;
    }
    let config = config.unwrap_or_else(|| out.join("local").join("migrate.cfg"));
    let report = report.unwrap_or_else(|| out.join("local").join("migrate_report"));
    let text = std::fs::read_to_string(&config).map_err(|e| format!("{}: {e}", config.display()))?;
    let cfg = migrate::parse_config(&text)?;
    let o = migrate::build(&cfg)?;
    let d = migrate::diff(&o, &out);
    if !dry {
        migrate::write(&o, &d, &out)?;
    }
    let extra = vec![out.join("tools").join("pl6"), out.join("scripts")];
    let hits = migrate::scan(&o.files, &extra, &out);
    let s = migrate::report(&o, &d, &hits, &report, dry)?;
    print!("{s}");
    println!("report: {}", report.display());
    Ok(if hits.is_empty() && o.manual.is_empty() { ExitCode::SUCCESS } else { ExitCode::from(1) })
}

fn cmd_tls(rest: &[String]) -> Result<ExitCode, String> {
    let mut exe = None;
    let mut expect: Option<u64> = None;
    let mut i = 0;
    while i < rest.len() {
        match rest[i].as_str() {
            "--expect" => {
                let v = value(rest, &mut i)?;
                let v = v.trim_start_matches("0x").trim_start_matches("0X");
                expect = Some(u64::from_str_radix(v, 16).map_err(|e| format!("--expect: {e}"))?);
            }
            x => exe = Some(PathBuf::from(x)),
        }
        i += 1;
    }
    let exe = exe.ok_or("no image given")?;
    let data = std::fs::read(&exe).map_err(|e| format!("{}: {e}", exe.display()))?;
    match tls::read(&data)? {
        None => {
            println!("{}: no TLS directory", exe.display());
            Ok(if expect.is_some() { ExitCode::from(1) } else { ExitCode::SUCCESS })
        }
        Some(t) => {
            let size = t.end.wrapping_sub(t.start);
            println!(
                "{}: TLS raw data 0x{size:X} ({size} bytes), start 0x{:X}, end 0x{:X}, zero fill 0x{:X}",
                exe.display(),
                t.start,
                t.end,
                t.zero_fill
            );
            match expect {
                Some(e) if e != size => {
                    println!("TLS raw data size is 0x{size:X}, expected 0x{e:X}: do not install this build");
                    Ok(ExitCode::from(1))
                }
                Some(_) => {
                    println!("TLS ok");
                    Ok(ExitCode::SUCCESS)
                }
                None => Ok(ExitCode::SUCCESS),
            }
        }
    }
}

fn cmd_stubs(rest: &[String]) -> Result<ExitCode, String> {
    let mut out = None;
    let mut header = None;
    let mut names = Vec::new();
    let mut i = 0;
    while i < rest.len() {
        match rest[i].as_str() {
            "--out" => out = Some(PathBuf::from(value(rest, &mut i)?)),
            "--header" => header = Some(PathBuf::from(value(rest, &mut i)?)),
            x => names.push(x.to_string()),
        }
        i += 1;
    }
    let out = out.ok_or("--out is required")?;
    if names.is_empty() {
        return Err("no interfaces given".into());
    }
    let header = header.or_else(stubs::find_header).ok_or("d3d12.h not found: pass --header or run from a vcvars environment")?;
    let text = std::fs::read(&header).map_err(|e| format!("{}: {e}", header.display()))?;
    let text = String::from_utf8_lossy(&text);
    let base = header.file_name().and_then(|x| x.to_str()).unwrap_or("d3d12.h");
    let s = stubs::generate(&text, base, &names)?;
    if std::fs::read_to_string(&out).ok().as_deref() != Some(s.as_str()) {
        if let Some(p) = out.parent() {
            std::fs::create_dir_all(p).map_err(|e| format!("{}: {e}", p.display()))?;
        }
        std::fs::write(&out, s).map_err(|e| format!("{}: {e}", out.display()))?;
    }
    Ok(ExitCode::SUCCESS)
}
