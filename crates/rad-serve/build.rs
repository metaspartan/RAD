use std::path::PathBuf;

fn main() {
    let target_os = std::env::var("CARGO_CFG_TARGET_OS").unwrap_or_default();
    if target_os != "windows" {
        let manifest_dir = PathBuf::from(std::env::var("CARGO_MANIFEST_DIR").unwrap());
        let sub = if target_os == "macos" { "metal" } else { "rocm" };
        let kernels_dir = manifest_dir.parent().unwrap().parent().unwrap().join("kernels").join(sub);
        println!("cargo:rustc-link-arg=-Wl,-rpath,{}", kernels_dir.display());
    }
    println!("cargo:rerun-if-changed=build.rs");
}
