use std::{env, path::{Path, PathBuf}};

fn is_universal_backend() -> bool {
    env::var("RAD_BACKEND")
        .map(|b| b.eq_ignore_ascii_case("universal"))
        .unwrap_or(false)
}

fn is_tt_backend() -> bool {
    if let Ok(b) = env::var("RAD_BACKEND") {
        if b.eq_ignore_ascii_case("tt") || b.eq_ignore_ascii_case("tenstorrent") {
            return true;
        }
        if !b.is_empty() {
            return false;
        }
    }
    Path::new("/dev/tenstorrent/0").exists()
}

fn is_cuda_backend() -> bool {
    if let Ok(b) = env::var("RAD_BACKEND") {
        if b.eq_ignore_ascii_case("cuda") {
            return true;
        }
        if b.eq_ignore_ascii_case("rocm") || b.eq_ignore_ascii_case("hip") || b.eq_ignore_ascii_case("tt") || b.eq_ignore_ascii_case("tenstorrent") {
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
        || Path::new(&format!("{cuda}/targets/sbsa-linux/lib/libcudart.so")).exists()
        || Path::new(&format!("{cuda}/targets/aarch64-linux/lib/libcudart.so")).exists()
}

fn main() {
    let target_os = env::var("CARGO_CFG_TARGET_OS").unwrap_or_default();
    println!("cargo:rerun-if-env-changed=RAD_BACKEND");
    println!("cargo:rerun-if-env-changed=CUDA_PATH");
    println!("cargo:rerun-if-env-changed=ROCM_PATH");
    if target_os == "windows" {
        let forced = env::var("RAD_BACKEND").unwrap_or_default();
        if forced.is_empty() || forced.eq_ignore_ascii_case("universal") {
        } else if forced.eq_ignore_ascii_case("cpu") {
            let manifest_dir = PathBuf::from(env::var("CARGO_MANIFEST_DIR").unwrap());
            let cpu_kdir = manifest_dir.parent().unwrap().parent().unwrap().join("kernels").join("cpu");
            println!("cargo:rustc-link-search=native={}", cpu_kdir.display());
            println!("cargo:rustc-link-lib=dylib=rad_ops");
        } else if forced.eq_ignore_ascii_case("cuda") {
            let manifest_dir = PathBuf::from(env::var("CARGO_MANIFEST_DIR").unwrap());
            let cuda_kdir = manifest_dir.parent().unwrap().parent().unwrap().join("kernels").join("cuda");
            let cuda = env::var("CUDA_PATH").unwrap_or_else(|_| r"C:\Program Files\NVIDIA GPU Computing Toolkit\CUDA\v12.8".into());
            println!("cargo:rustc-link-search=native={}", cuda_kdir.display());
            println!("cargo:rustc-link-search=native={cuda}\\lib\\x64");
            println!("cargo:rustc-link-lib=dylib=rad_ops");
            println!("cargo:rustc-link-lib=dylib=cudart");
            println!("cargo:rustc-link-lib=dylib=cublas");
        } else {
            let rocm = env::var("ROCM_PATH")
                .or_else(|_| env::var("HIP_PATH"))
                .unwrap_or_else(|_| r"C:\Program Files\AMD\ROCm\7.1".into());
            println!("cargo:rustc-link-search=native={rocm}\\lib");
            println!("cargo:rustc-link-lib=dylib=amdhip64");
        }
    } else if target_os == "macos" {
        let manifest_dir = PathBuf::from(env::var("CARGO_MANIFEST_DIR").unwrap());
        let metal_dir = manifest_dir.parent().unwrap().parent().unwrap().join("kernels").join("metal");
        println!("cargo:rustc-link-search=native={}", metal_dir.display());
        println!("cargo:rustc-link-arg=-Wl,-rpath,@executable_path/lib");
        println!("cargo:rustc-link-arg=-Wl,-rpath,@executable_path");
        println!("cargo:rustc-link-arg=-Wl,-rpath,{}", metal_dir.display());
        println!("cargo:rustc-link-lib=dylib=rad_ops");
        println!("cargo:rustc-link-lib=framework=Metal");
        println!("cargo:rustc-link-lib=framework=Foundation");
        println!("cargo:rustc-link-lib=framework=CoreML");
        println!("cargo:rustc-link-lib=framework=Accelerate");
        println!("cargo:rustc-link-lib=framework=IOSurface");
        println!("cargo:rerun-if-changed={}", metal_dir.join("librad_ops.dylib").display());
    } else if is_universal_backend() {
        println!("cargo:rustc-link-lib=dylib=dl");
    } else if env::var("RAD_BACKEND").ok().map(|s| s.eq_ignore_ascii_case("cpu")).unwrap_or(false) {
        let manifest_dir = PathBuf::from(env::var("CARGO_MANIFEST_DIR").unwrap());
        let cpu_kdir = manifest_dir.parent().unwrap().parent().unwrap().join("kernels").join("cpu");
        println!("cargo:rustc-link-search=native={}", cpu_kdir.display());
        println!("cargo:rustc-link-arg=-Wl,-rpath,$ORIGIN/lib/cpu");
        println!("cargo:rustc-link-arg=-Wl,-rpath,{}", cpu_kdir.display());
        println!("cargo:rustc-link-lib=dylib=rad_ops");
        println!("cargo:rerun-if-changed={}", cpu_kdir.join("librad_ops.so").display());
    } else if is_tt_backend() {
        let manifest_dir = PathBuf::from(env::var("CARGO_MANIFEST_DIR").unwrap());
        let tt_kdir = manifest_dir.parent().unwrap().parent().unwrap().join("kernels").join("tenstorrent");
        println!("cargo:rustc-link-search=native={}", tt_kdir.display());
        println!("cargo:rustc-link-arg=-Wl,-rpath,$ORIGIN/lib/tenstorrent");
        println!("cargo:rustc-link-arg=-Wl,-rpath,$ORIGIN/lib");
        println!("cargo:rustc-link-arg=-Wl,-rpath,{}", tt_kdir.display());
        println!("cargo:rustc-link-lib=dylib=rad_ops");
        println!("cargo:rerun-if-changed={}", tt_kdir.join("librad_ops.so").display());
    } else if is_cuda_backend() {
        let manifest_dir = PathBuf::from(env::var("CARGO_MANIFEST_DIR").unwrap());
        let cuda_kdir = manifest_dir.parent().unwrap().parent().unwrap().join("kernels").join("cuda");
        let cuda = env::var("CUDA_PATH").unwrap_or_else(|_| "/usr/local/cuda".into());
        println!("cargo:rustc-link-search=native={}", cuda_kdir.display());
        println!("cargo:rustc-link-search=native={cuda}/lib64");
        for sub in ["targets/sbsa-linux/lib", "targets/aarch64-linux/lib", "targets/x86_64-linux/lib"] {
            let p = format!("{cuda}/{sub}");
            if Path::new(&p).is_dir() {
                println!("cargo:rustc-link-search=native={p}");
                println!("cargo:rustc-link-arg=-Wl,-rpath,{p}");
            }
        }
        println!("cargo:rustc-link-arg=-Wl,-rpath,$ORIGIN/lib");
        println!("cargo:rustc-link-arg=-Wl,-rpath,{}", cuda_kdir.display());
        println!("cargo:rustc-link-arg=-Wl,-rpath,{cuda}/lib64");
        println!("cargo:rustc-link-lib=dylib=rad_ops");
        println!("cargo:rustc-link-lib=dylib=cudart");
        println!("cargo:rustc-link-lib=dylib=cublas");
        println!("cargo:rerun-if-changed={}", cuda_kdir.join("librad_ops.so").display());
    } else {
        let rocm = env::var("ROCM_PATH").unwrap_or_else(|_| "/opt/rocm".into());
        let lib_dir = if Path::new(&format!("{rocm}/lib/libamdhip64.so")).exists()
            || Path::new(&format!("{rocm}/lib/libhipamd.so")).exists()
        {
            format!("{rocm}/lib")
        } else if Path::new(&format!("{rocm}/core/lib/libamdhip64.so")).exists() {
            format!("{rocm}/core/lib")
        } else {
            format!("{rocm}/lib")
        };
        println!("cargo:rustc-link-search=native={lib_dir}");
        println!("cargo:rustc-link-arg=-Wl,-rpath,$ORIGIN/lib");
        let hip_rt = if Path::new(&format!("{lib_dir}/libhipamd.so")).exists() {
            "hipamd"
        } else {
            "amdhip64"
        };
        println!("cargo:rustc-link-lib=dylib={hip_rt}");
        println!("cargo:rustc-link-lib=dylib=hipblas");
        println!("cargo:rustc-link-lib=dylib=rocblas");
    }

    let out = PathBuf::from(env::var("OUT_DIR").unwrap());
    std::fs::write(
        out.join("fallback.rs"),
        r#"
pub type HipError = i32;
pub const HIP_SUCCESS: i32 = 0;
pub type HipStream = *mut core::ffi::c_void;
pub type HipEvent = *mut core::ffi::c_void;
pub type HipDevicePtr = u64;

extern "C" {
    pub fn hipMalloc(ptr: *mut *mut core::ffi::c_void, size: usize) -> HipError;
    pub fn hipFree(ptr: *mut core::ffi::c_void) -> HipError;
    pub fn hipMemcpy(dst: *mut core::ffi::c_void, src: *const core::ffi::c_void, size: usize, kind: i32) -> HipError;
    pub fn hipMemcpyAsync(dst: *mut core::ffi::c_void, src: *const core::ffi::c_void, size: usize, kind: i32, stream: HipStream) -> HipError;
    pub fn hipStreamCreate(s: *mut HipStream) -> HipError;
    pub fn hipStreamDestroy(s: HipStream) -> HipError;
    pub fn hipStreamSynchronize(s: HipStream) -> HipError;
    pub fn hipEventCreateWithFlags(ev: *mut HipEvent, flags: u32) -> HipError;
    pub fn hipEventDestroy(ev: HipEvent) -> HipError;
    pub fn hipEventRecord(ev: HipEvent, s: HipStream) -> HipError;
    pub fn hipStreamWaitEvent(s: HipStream, ev: HipEvent, flags: u32) -> HipError;
    pub fn hipMemsetD32Async(dst: *mut core::ffi::c_void, value: i32, count: usize, stream: HipStream) -> HipError;
    pub fn hipStreamBeginCapture(s: HipStream, mode: i32) -> HipError;
    pub fn hipStreamEndCapture(s: HipStream, g: *mut *mut core::ffi::c_void) -> HipError;
    pub fn hipGraphInstantiate(e: *mut *mut core::ffi::c_void, g: *mut core::ffi::c_void, flags: u64) -> HipError;
    pub fn hipGraphLaunch(e: *mut core::ffi::c_void, s: HipStream) -> HipError;
    pub fn hipSetDevice(d: i32) -> HipError;
    pub fn hipSetDeviceFlags(flags: u32) -> HipError;
    pub fn hipGetDevice(d: *mut i32) -> HipError;
    pub fn hipGetDeviceCount(count: *mut i32) -> HipError;
    pub fn hipDeviceCanAccessPeer(can_access: *mut i32, dev: i32, peer: i32) -> HipError;
    pub fn hipDeviceEnablePeerAccess(peer: i32, flags: u32) -> HipError;
    pub fn hipMemcpyPeerAsync(dst: *mut core::ffi::c_void, dst_dev: i32, src: *const core::ffi::c_void, src_dev: i32, size: usize, stream: HipStream) -> HipError;
    pub fn hipHostMalloc(ptr: *mut *mut core::ffi::c_void, size: usize, flags: u32) -> HipError;
    pub fn hipHostFree(ptr: *mut core::ffi::c_void) -> HipError;
    pub fn hipMemGetInfo(free: *mut usize, total: *mut usize) -> HipError;
    pub fn hipGetLastError() -> HipError;
}

pub const HIP_MEMCPY_HOST_TO_DEVICE: i32 = 1;
pub const HIP_MEMCPY_DEVICE_TO_HOST: i32 = 2;
pub const HIP_MEMCPY_DEVICE_TO_DEVICE: i32 = 3;
pub const HIP_STREAM_CAPTURE_MODE_GLOBAL: i32 = 0;
"#,
    )
    .unwrap();
    println!("cargo:rerun-if-changed=build.rs");
}
