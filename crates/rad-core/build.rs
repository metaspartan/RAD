use std::{env, path::{Path, PathBuf}};

fn is_cuda_backend() -> bool {
    if let Ok(b) = env::var("RAD_BACKEND") {
        if b.eq_ignore_ascii_case("cuda") {
            return true;
        }
        if b.eq_ignore_ascii_case("rocm") || b.eq_ignore_ascii_case("hip") {
            return false;
        }
    }
    let rocm = env::var("ROCM_PATH").unwrap_or_else(|_| "/opt/rocm".into());
    let has_rocm = Path::new(&format!("{rocm}/lib/libamdhip64.so")).exists()
        || Path::new(&format!("{rocm}/lib/libhipamd.so")).exists()
        || Path::new(&format!("{rocm}/core/lib/libamdhip64.so")).exists();
    if has_rocm {
        return false;
    }
    let cuda = env::var("CUDA_PATH").unwrap_or_else(|_| "/usr/local/cuda".into());
    Path::new(&format!("{cuda}/lib64/libcudart.so")).exists()
}

fn main() {
    let manifest_dir = PathBuf::from(env::var("CARGO_MANIFEST_DIR").unwrap());
    let target_os = env::var("CARGO_CFG_TARGET_OS").unwrap_or_default();
    println!("cargo:rerun-if-env-changed=RAD_BACKEND");
    println!("cargo:rerun-if-env-changed=CUDA_PATH");
    println!("cargo:rerun-if-env-changed=ROCM_PATH");
    if target_os == "macos" {
        let kernels_dir = manifest_dir.parent().unwrap().parent().unwrap().join("kernels").join("metal");
        println!("cargo:rustc-link-search=native={}", kernels_dir.display());
        println!("cargo:rustc-link-arg=-Wl,-rpath,{}", kernels_dir.display());
        println!("cargo:rerun-if-changed={}", kernels_dir.join("librad_ops.dylib").display());
    } else if is_cuda_backend() {
        let kernels_dir = manifest_dir.parent().unwrap().parent().unwrap().join("kernels").join("cuda");
        println!("cargo:rustc-link-search=native={}", kernels_dir.display());
        println!("cargo:rustc-link-arg=-Wl,-rpath,{}", kernels_dir.display());
        println!("cargo:rerun-if-changed={}", kernels_dir.join("librad_ops.so").display());
    } else {
        let kernels_dir = manifest_dir.parent().unwrap().parent().unwrap().join("kernels").join("rocm");
        println!("cargo:rustc-link-search=native={}", kernels_dir.display());
        println!("cargo:rustc-link-arg=-Wl,-rpath,{}", kernels_dir.display());
        println!("cargo:rerun-if-changed={}", kernels_dir.join("librad_ops.so").display());
    }
}