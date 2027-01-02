//! CLI & HTTP Server of ACME Engine (`acme-engine`).

mod cli;

use std::process::ExitCode;

use acme_engine::{AppError, Result, VERSION};
use cli::options::{Options, USAGE};

fn main() -> ExitCode {
    match run() {
        Ok(code) => code,
        Err(e) => {
            eprintln!("lỗi: {e}");
            ExitCode::from(e.exit_code() as u8)
        }
    }
}

fn run() -> Result<ExitCode> {
    let args: Vec<String> = std::env::args().skip(1).collect();

    if args.is_empty() || args.iter().any(|a| a == "-h" || a == "--help") {
        println!("engine v{VERSION}");
        print!("{USAGE}");
        return Ok(ExitCode::SUCCESS);
    }

    let cmd = args[0].as_str();
    let opts = Options::parse(&args[1..])?;

    match cmd {
        "version" | "--version" | "-V" => {
            println!("acme-engine {VERSION}");
            Ok(ExitCode::SUCCESS)
        }
        "selftest" => cli::tools::cmd_selftest(&opts),
        "inspect" => cli::inspect::cmd_inspect(&opts),
        "quantize" => cli::tools::cmd_quantize(&opts),
        "profile-kernels" => cli::tools::cmd_profile_kernels(&opts),
        "ppl" => cli::tools::cmd_ppl(&opts),
        "parity" => cli::tools::cmd_parity(&opts),
        "generate" => cli::generate::cmd_generate(&opts),
        "chat" => cli::generate::cmd_chat(&opts),
        "serve" => cli::generate::cmd_serve(&opts),
        "bench" => cli::bench::cmd_bench(&opts),
        other => Err(AppError::Cli(format!(
            "lệnh không rõ: `{other}` (dùng --help để xem danh sách)"
        ))),
    }
}
