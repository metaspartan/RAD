use std::{env, path::PathBuf};

fn main() {
    let manifest_dir = PathBuf::from(env::var("CARGO_MANIFEST_DIR").unwrap());
    let target_os = env::var("CARGO_CFG_TARGET_OS").unwrap_or_default();
    if target_os == "macos" {
        let kernels_dir = manifest_dir.parent().unwrap().parent().unwrap().join("kernels").join("metal");
        println!("cargo:rustc-link-search=native={}", kernels_dir.display());
        println!("cargo:rustc-link-arg=-Wl,-rpath,{}", kernels_dir.display());
        println!("cargo:rerun-if-changed={}", kernels_dir.join("librad_ops.dylib").display());
    } else {
        let kernels_dir = manifest_dir.parent().unwrap().parent().unwrap().join("kernels").join("rocm");
        println!("cargo:rustc-link-search=native={}", kernels_dir.display());
        println!("cargo:rustc-link-arg=-Wl,-rpath,{}", kernels_dir.display());
        println!("cargo:rerun-if-changed={}", kernels_dir.join("librad_ops.so").display());
    }
}
