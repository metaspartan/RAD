use std::env;
use std::path::{Path, PathBuf};
use std::process::Command;

fn main() {
    println!("cargo::rustc-check-cfg=cfg(rad_has_ibverbs)");
    println!("cargo:rerun-if-changed=src/rdma_verbs.c");
    println!("cargo:rerun-if-env-changed=RAD_NO_RDMA");

    let target_os = env::var("CARGO_CFG_TARGET_OS").unwrap_or_default();
    if target_os != "linux" {
        return;
    }
    if env::var("RAD_NO_RDMA").map(|v| v == "1").unwrap_or(false) {
        return;
    }
    if !Path::new("/usr/include/infiniband/verbs.h").exists() {
        return;
    }

    let out_dir = PathBuf::from(env::var("OUT_DIR").unwrap());
    let obj = out_dir.join("rdma_verbs.o");
    let lib = out_dir.join("librad_cluster_rdma.a");
    let cc = env::var("CC").unwrap_or_else(|_| "cc".to_string());

    let st1 = Command::new(&cc)
        .args(["-O3", "-fPIC", "-c", "src/rdma_verbs.c", "-o"])
        .arg(&obj)
        .status();
    let Ok(s1) = st1 else {
        return;
    };
    if !s1.success() {
        return;
    }

    let st2 = Command::new("ar")
        .args(["rcs"])
        .arg(&lib)
        .arg(&obj)
        .status();
    let Ok(s2) = st2 else {
        return;
    };
    if !s2.success() {
        return;
    }

    println!("cargo:rustc-link-search=native={}", out_dir.display());
    println!("cargo:rustc-link-lib=static=rad_cluster_rdma");
    println!("cargo:rustc-link-lib=ibverbs");
    println!("cargo:rustc-cfg=rad_has_ibverbs");
}
