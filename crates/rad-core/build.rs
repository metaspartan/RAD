use std::{
    collections::HashSet,
    env,
    fs,
    path::{Path, PathBuf},
    process::Command,
};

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

fn collect_extern_syms(path: &Path, out: &mut Vec<String>, seen: &mut HashSet<String>) {
    println!("cargo:rerun-if-changed={}", path.display());
    let text = fs::read_to_string(path).unwrap_or_else(|e| panic!("read {}: {e}", path.display()));
    let mut skip_macos_pending = false;
    let mut skip_depth: i32 = 0;
    let mut in_extern = false;
    let mut ext_depth: i32 = 0;
    for raw in text.lines() {
        let line = raw.trim();
        if line == "#[cfg(target_os = \"macos\")]" {
            skip_macos_pending = true;
            continue;
        }
        if skip_macos_pending {
            if line.starts_with("#[") {
                continue;
            }
            if line.contains('{') {
                skip_depth += line.matches('{').count() as i32;
                skip_depth -= line.matches('}').count() as i32;
                skip_macos_pending = false;
                continue;
            }
            skip_macos_pending = false;
            continue;
        }
        if skip_depth > 0 {
            skip_depth += line.matches('{').count() as i32;
            skip_depth -= line.matches('}').count() as i32;
            continue;
        }
        if !in_extern {
            if line.contains("extern \"C\"") && line.contains('{') {
                in_extern = true;
                ext_depth = line.matches('{').count() as i32 - line.matches('}').count() as i32;
            }
            continue;
        }
        if let Some(rest) = line.strip_prefix("pub fn ") {
            if let Some(idx) = rest.find('(') {
                let name = rest[..idx].trim();
                if !name.is_empty() && seen.insert(name.to_string()) {
                    out.push(name.to_string());
                }
            }
        }
        ext_depth += line.matches('{').count() as i32;
        ext_depth -= line.matches('}').count() as i32;
        if ext_depth <= 0 {
            in_extern = false;
        }
    }
}

fn build_universal_shim(manifest_dir: &Path) {
    let out_dir = PathBuf::from(env::var("OUT_DIR").unwrap());
    let arch = env::var("CARGO_CFG_TARGET_ARCH").unwrap_or_else(|_| "x86_64".into());
    let hip_build = manifest_dir.parent().unwrap().join("rad-hip").join("build.rs");
    let ops_rs = manifest_dir.join("src").join("ops.rs");
    let ops_ext_rs = manifest_dir.join("src").join("arch").join("ops_ext.rs");

    let mut syms = Vec::new();
    let mut seen = HashSet::new();
    collect_extern_syms(&hip_build, &mut syms, &mut seen);
    collect_extern_syms(&ops_rs, &mut syms, &mut seen);
    collect_extern_syms(&ops_ext_rs, &mut syms, &mut seen);

    let mut asm = String::new();
    asm.push_str(".text\n");
    if arch == "x86_64" {
        asm.push_str(
            ".local __rad_universal_lazy_init\n\
             .type __rad_universal_lazy_init, @function\n\
             __rad_universal_lazy_init:\n\
                 subq $192, %rsp\n\
                 movq %rdi, 0(%rsp)\n\
                 movq %rsi, 8(%rsp)\n\
                 movq %rdx, 16(%rsp)\n\
                 movq %rcx, 24(%rsp)\n\
                 movq %r8, 32(%rsp)\n\
                 movq %r9, 40(%rsp)\n\
                 movq %rax, 48(%rsp)\n\
                 movdqu %xmm0, 64(%rsp)\n\
                 movdqu %xmm1, 80(%rsp)\n\
                 movdqu %xmm2, 96(%rsp)\n\
                 movdqu %xmm3, 112(%rsp)\n\
                 movdqu %xmm4, 128(%rsp)\n\
                 movdqu %xmm5, 144(%rsp)\n\
                 movdqu %xmm6, 160(%rsp)\n\
                 movdqu %xmm7, 176(%rsp)\n\
                 call rad_universal_init_c\n\
                 movdqu 64(%rsp), %xmm0\n\
                 movdqu 80(%rsp), %xmm1\n\
                 movdqu 96(%rsp), %xmm2\n\
                 movdqu 112(%rsp), %xmm3\n\
                 movdqu 128(%rsp), %xmm4\n\
                 movdqu 144(%rsp), %xmm5\n\
                 movdqu 160(%rsp), %xmm6\n\
                 movdqu 176(%rsp), %xmm7\n\
                 movq 0(%rsp), %rdi\n\
                 movq 8(%rsp), %rsi\n\
                 movq 16(%rsp), %rdx\n\
                 movq 24(%rsp), %rcx\n\
                 movq 32(%rsp), %r8\n\
                 movq 40(%rsp), %r9\n\
                 movq 48(%rsp), %rax\n\
                 addq $192, %rsp\n\
                 ret\n",
        );
        for s in &syms {
            asm.push_str(&format!(
                ".globl {s}\n\
                 .type {s}, @function\n\
                 {s}:\n\
                     movq __rad_ptr_{s}(%rip), %r11\n\
                     testq %r11, %r11\n\
                     jz 1f\n\
                     jmp *%r11\n\
                 1:\n\
                     call __rad_universal_lazy_init\n\
                     movq __rad_ptr_{s}(%rip), %r11\n\
                     jmp *%r11\n"
            ));
        }
    } else if arch == "aarch64" {
        asm.push_str(
            ".local __rad_universal_lazy_init\n\
             .type __rad_universal_lazy_init, %function\n\
             __rad_universal_lazy_init:\n\
                 sub sp, sp, #224\n\
                 stp x0, x1, [sp, #0]\n\
                 stp x2, x3, [sp, #16]\n\
                 stp x4, x5, [sp, #32]\n\
                 stp x6, x7, [sp, #48]\n\
                 stp x8, x30, [sp, #64]\n\
                 stp q0, q1, [sp, #96]\n\
                 stp q2, q3, [sp, #128]\n\
                 stp q4, q5, [sp, #160]\n\
                 stp q6, q7, [sp, #192]\n\
                 bl rad_universal_init_c\n\
                 ldp q0, q1, [sp, #96]\n\
                 ldp q2, q3, [sp, #128]\n\
                 ldp q4, q5, [sp, #160]\n\
                 ldp q6, q7, [sp, #192]\n\
                 ldp x0, x1, [sp, #0]\n\
                 ldp x2, x3, [sp, #16]\n\
                 ldp x4, x5, [sp, #32]\n\
                 ldp x6, x7, [sp, #48]\n\
                 ldp x8, x30, [sp, #64]\n\
                 add sp, sp, #224\n\
                 ret\n",
        );
        for s in &syms {
            asm.push_str(&format!(
                ".globl {s}\n\
                 .type {s}, %function\n\
                 {s}:\n\
                     adrp x16, __rad_ptr_{s}\n\
                     ldr x16, [x16, :lo12:__rad_ptr_{s}]\n\
                     cbz x16, 1f\n\
                     br x16\n\
                 1:\n\
                     stp x29, x30, [sp, #-16]!\n\
                     bl __rad_universal_lazy_init\n\
                     ldp x29, x30, [sp], #16\n\
                     adrp x16, __rad_ptr_{s}\n\
                     ldr x16, [x16, :lo12:__rad_ptr_{s}]\n\
                     br x16\n"
            ));
        }
    } else {
        panic!("RAD_BACKEND=universal supports x86_64 and aarch64 Linux, got {arch}");
    }

    asm.push_str(".bss\n.balign 8\n");
    for s in &syms {
        asm.push_str(&format!(".local __rad_ptr_{s}\n__rad_ptr_{s}:\n    .quad 0\n"));
    }

    asm.push_str(".section .rodata\n");
    for (i, s) in syms.iter().enumerate() {
        asm.push_str(&format!(".Lrad_sn_{i}:\n    .asciz \"{s}\"\n"));
    }
    asm.push_str(".globl g_rad_sym_count\n.balign 4\ng_rad_sym_count:\n    .long ");
    asm.push_str(&syms.len().to_string());
    asm.push('\n');

    asm.push_str(".section .data.rel.ro,\"aw\",@progbits\n.balign 8\n");
    asm.push_str(".globl g_rad_sym_names\ng_rad_sym_names:\n");
    for i in 0..syms.len() {
        asm.push_str(&format!("    .quad .Lrad_sn_{i}\n"));
    }
    asm.push_str(".globl g_rad_sym_slots\ng_rad_sym_slots:\n");
    for s in &syms {
        asm.push_str(&format!("    .quad __rad_ptr_{s}\n"));
    }
    asm.push_str(".globl g_rad_sym_thunks\ng_rad_sym_thunks:\n");
    for s in &syms {
        asm.push_str(&format!("    .quad {s}\n"));
    }
    asm.push_str(".section .note.GNU-stack,\"\",@progbits\n");

    let c_src = r#"#define _GNU_SOURCE
#include <dlfcn.h>
#include <limits.h>
#include <pthread.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <unistd.h>

extern const int g_rad_sym_count;
extern const char* const g_rad_sym_names[];
extern void** const g_rad_sym_slots[];
extern void* const g_rad_sym_thunks[];

static pthread_once_t g_rad_once = PTHREAD_ONCE_INIT;

static int rad_missing_sym_stub(void) {
    fprintf(stderr, "[rad] error: invoked unsupported backend kernel symbol\n");
    return -1;
}

static void get_exe_dir(char* buf, size_t cap) {
    ssize_t n = readlink("/proc/self/exe", buf, cap - 1);
    if (n <= 0) {
        snprintf(buf, cap, ".");
        return;
    }
    buf[n] = '\0';
    char* slash = strrchr(buf, '/');
    if (slash) {
        *slash = '\0';
    } else {
        snprintf(buf, cap, ".");
    }
}

static void* try_open_backend(const char* backend, const char* exe_dir, char* chosen, size_t chosen_cap) {
    const char* patterns[] = {
        "%s/lib/%s/librad_ops.so",
        "%s/../lib/rad/%s/librad_ops.so",
        "%s/librad_ops_%s.so",
        "/usr/lib/rad/%s/librad_ops.so",
        "%s/../../kernels/%s/librad_ops.so",
        "kernels/%s/librad_ops.so",
        NULL
    };
    char path[PATH_MAX];
    for (int i = 0; patterns[i] != NULL; ++i) {
        if (i == 3 || i == 5) {
            snprintf(path, sizeof(path), patterns[i], backend);
        } else {
            snprintf(path, sizeof(path), patterns[i], exe_dir, backend);
        }
        if (access(path, R_OK) == 0) {
            void* h = dlopen(path, RTLD_NOW | RTLD_LOCAL);
            if (h) {
                snprintf(chosen, chosen_cap, "%s", path);
                return h;
            }
            fprintf(stderr, "[rad] backend=%s failed loading %s: %s\n", backend, path, dlerror());
        }
    }
    return NULL;
}

static void* open_rocm_runtime(void) {
    const char* rocm = getenv("ROCM_PATH");
    char custom[PATH_MAX];
    if (rocm && rocm[0]) {
        snprintf(custom, sizeof(custom), "%s/lib/libamdhip64.so", rocm);
        void* h = dlopen(custom, RTLD_NOW | RTLD_LOCAL);
        if (h) return h;
        snprintf(custom, sizeof(custom), "%s/core/lib/libamdhip64.so", rocm);
        h = dlopen(custom, RTLD_NOW | RTLD_LOCAL);
        if (h) return h;
    }
    const char* cands[] = {
        "libamdhip64.so",
        "libamdhip64.so.7",
        "libamdhip64.so.6",
        "/opt/rocm/lib/libamdhip64.so",
        "/opt/rocm/core/lib/libamdhip64.so",
        "libhipamd.so",
        NULL
    };
    for (int i = 0; cands[i] != NULL; ++i) {
        void* h = dlopen(cands[i], RTLD_NOW | RTLD_LOCAL);
        if (h) return h;
    }
    return NULL;
}

static void rad_universal_do_init(void) {
    char exe_dir[PATH_MAX];
    get_exe_dir(exe_dir, sizeof(exe_dir));

    void* handle = NULL;
    const char* active_backend = "custom";
    char chosen[PATH_MAX];
    chosen[0] = '\0';

    const char* explicit_lib = getenv("RAD_OPS_LIB");
    if (explicit_lib && explicit_lib[0]) {
        handle = dlopen(explicit_lib, RTLD_NOW | RTLD_LOCAL);
        if (!handle) {
            fprintf(stderr, "[rad] failed to load RAD_OPS_LIB=%s: %s\n", explicit_lib, dlerror());
            exit(1);
        }
        snprintf(chosen, sizeof(chosen), "%s", explicit_lib);
    } else {
        const char* forced = getenv("RAD_BACKEND");
        const char* forced_dev = getenv("RAD_DEVICE");
        const char* order[4] = { "cuda", "rocm", "tenstorrent", "cpu" };
        int n_try = 4;
        if (forced && (strcasecmp(forced, "tt") == 0 || strcasecmp(forced, "tenstorrent") == 0)) {
            order[0] = "tenstorrent";
            n_try = 1;
        } else if ((forced && strcasecmp(forced, "cpu") == 0) || (forced_dev && strcasecmp(forced_dev, "cpu") == 0)) {
            order[0] = "cpu";
            n_try = 1;
        } else if (forced && (strcasecmp(forced, "cuda") == 0)) {
            order[0] = "cuda";
            n_try = 1;
        } else if (forced && (strcasecmp(forced, "rocm") == 0 || strcasecmp(forced, "hip") == 0)) {
            order[0] = "rocm";
            n_try = 1;
        } else if (access("/dev/tenstorrent/0", F_OK) == 0) {
            order[0] = "tenstorrent";
            order[1] = "cuda";
            order[2] = "rocm";
            order[3] = "cpu";
        } else if (access("/dev/nvidiactl", F_OK) == 0) {
            order[0] = "cuda";
            order[1] = "rocm";
            order[2] = "tenstorrent";
            order[3] = "cpu";
        } else if (access("/dev/kfd", F_OK) == 0) {
            order[0] = "rocm";
            order[1] = "cuda";
            order[2] = "tenstorrent";
            order[3] = "cpu";
        } else {
            order[0] = "cuda";
            order[1] = "rocm";
            order[2] = "tenstorrent";
            order[3] = "cpu";
        }
        for (int i = 0; i < n_try && !handle; ++i) {
            handle = try_open_backend(order[i], exe_dir, chosen, sizeof(chosen));
            if (handle) active_backend = order[i];
        }
    }

    if (!handle) {
        fprintf(stderr,
            "[rad] error: no compatible compute backend library found under %s/lib/{tenstorrent,cuda,rocm,cpu}/librad_ops.so.\n"
            "[rad] install Tenstorrent TT-Metalium, CUDA, ROCm, or build kernels/cpu, or set RAD_BACKEND=tenstorrent|cuda|rocm|cpu or RAD_OPS_LIB=/path/to/librad_ops.so\n",
            exe_dir);
        exit(1);
    }

    void* rt_handle = NULL;
    if (strcmp(active_backend, "rocm") == 0 || strcmp(active_backend, "custom") == 0) {
        rt_handle = open_rocm_runtime();
    }

    for (int i = 0; i < g_rad_sym_count; ++i) {
        void* sym = dlsym(handle, g_rad_sym_names[i]);
        if ((!sym || sym == g_rad_sym_thunks[i]) && rt_handle) {
            sym = dlsym(rt_handle, g_rad_sym_names[i]);
        }
        if (!sym || sym == g_rad_sym_thunks[i]) {
            sym = (void*)rad_missing_sym_stub;
        }
        __atomic_store_n(g_rad_sym_slots[i], sym, __ATOMIC_RELEASE);
    }

    fprintf(stderr, "[rad] backend=%s (%s)\n", active_backend, chosen);
}

void rad_universal_init_c(void) {
    pthread_once(&g_rad_once, rad_universal_do_init);
}
"#;

    let asm_path = out_dir.join("rad_universal_thunks.S");
    let c_path = out_dir.join("rad_universal_init.c");
    let asm_obj = out_dir.join("rad_universal_thunks.o");
    let c_obj = out_dir.join("rad_universal_init.o");
    let archive = out_dir.join("librad_ops.a");

    fs::write(&asm_path, asm).unwrap();
    fs::write(&c_path, c_src).unwrap();

    let cc = env::var("CC").unwrap_or_else(|_| "cc".into());
    let st1 = Command::new(&cc)
        .args(["-O2", "-fPIC", "-c"])
        .arg(&asm_path)
        .arg("-o")
        .arg(&asm_obj)
        .status()
        .expect("run cc on rad_universal_thunks.S");
    assert!(st1.success(), "cc failed on rad_universal_thunks.S");

    let st2 = Command::new(&cc)
        .args(["-O2", "-fPIC", "-c"])
        .arg(&c_path)
        .arg("-o")
        .arg(&c_obj)
        .status()
        .expect("run cc on rad_universal_init.c");
    assert!(st2.success(), "cc failed on rad_universal_init.c");

    let ar = env::var("AR").unwrap_or_else(|_| "ar".into());
    let st3 = Command::new(&ar)
        .args(["rcs"])
        .arg(&archive)
        .arg(&asm_obj)
        .arg(&c_obj)
        .status()
        .expect("run ar rcs librad_ops.a");
    assert!(st3.success(), "ar failed creating librad_ops.a");

    println!("cargo:rustc-link-search=native={}", out_dir.display());
    println!("cargo:rustc-link-lib=static:+whole-archive=rad_ops");
    println!("cargo:rustc-link-lib=dylib=dl");
    println!("cargo:rustc-link-lib=dylib=pthread");
}

fn build_universal_shim_windows(manifest_dir: &Path) {
    let out_dir = PathBuf::from(env::var("OUT_DIR").unwrap());
    let hip_build = manifest_dir.parent().unwrap().join("rad-hip").join("build.rs");
    let ops_rs = manifest_dir.join("src").join("ops.rs");
    let ops_ext_rs = manifest_dir.join("src").join("arch").join("ops_ext.rs");

    let mut syms = Vec::new();
    let mut seen = HashSet::new();
    collect_extern_syms(&hip_build, &mut syms, &mut seen);
    collect_extern_syms(&ops_rs, &mut syms, &mut seen);
    collect_extern_syms(&ops_ext_rs, &mut syms, &mut seen);

    let n = syms.len();
    let mut asm = String::new();
    asm.push_str(
        "__rad_universal_lazy_init_win:\n\
         sub rsp, 144\n\
         mov qword ptr [rsp + 32], rcx\n\
         mov qword ptr [rsp + 40], rdx\n\
         mov qword ptr [rsp + 48], r8\n\
         mov qword ptr [rsp + 56], r9\n\
         movdqu xmmword ptr [rsp + 64], xmm0\n\
         movdqu xmmword ptr [rsp + 80], xmm1\n\
         movdqu xmmword ptr [rsp + 96], xmm2\n\
         movdqu xmmword ptr [rsp + 112], xmm3\n\
         mov qword ptr [rsp + 128], r10\n\
         mov qword ptr [rsp + 136], r11\n\
         call rad_universal_init_win\n\
         movdqu xmm0, xmmword ptr [rsp + 64]\n\
         movdqu xmm1, xmmword ptr [rsp + 80]\n\
         movdqu xmm2, xmmword ptr [rsp + 96]\n\
         movdqu xmm3, xmmword ptr [rsp + 112]\n\
         mov rcx, qword ptr [rsp + 32]\n\
         mov rdx, qword ptr [rsp + 40]\n\
         mov r8, qword ptr [rsp + 48]\n\
         mov r9, qword ptr [rsp + 56]\n\
         mov r10, qword ptr [rsp + 128]\n\
         mov r11, qword ptr [rsp + 136]\n\
         add rsp, 144\n\
         ret\n",
    );
    for (i, s) in syms.iter().enumerate() {
        let off = i * 8;
        asm.push_str(&format!(
            ".globl {s}\n\
             {s}:\n\
             mov rax, qword ptr [rip + RAD_SYM_PTRS + {off}]\n\
             test rax, rax\n\
             jz 2f\n\
             jmp rax\n\
             2:\n\
             call __rad_universal_lazy_init_win\n\
             mov rax, qword ptr [rip + RAD_SYM_PTRS + {off}]\n\
             jmp rax\n"
        ));
    }

    let mut names_rs = String::new();
    for s in &syms {
        names_rs.push_str(&format!("    \"{s}\\0\",\n"));
    }

    let rs_src = format!(
        r##"mod rad_universal_win_impl {{
    use core::ffi::c_void;
    use core::sync::atomic::{{AtomicUsize, Ordering}};
    use std::ffi::CString;
    use std::path::{{Path, PathBuf}};
    use std::sync::Once;

    #[no_mangle]
    pub static RAD_SYM_PTRS: [AtomicUsize; {n}] = [const {{ AtomicUsize::new(0) }}; {n}];

    static RAD_SYM_NAMES: [&str; {n}] = [
{names_rs}    ];

    static RAD_INIT_ONCE: Once = Once::new();

    #[link(name = "kernel32")]
    extern "system" {{
        fn LoadLibraryA(name: *const u8) -> *mut c_void;
        fn LoadLibraryExA(name: *const u8, file: *mut c_void, flags: u32) -> *mut c_void;
        fn GetModuleHandleA(name: *const u8) -> *mut c_void;
        fn GetProcAddress(module: *mut c_void, name: *const u8) -> *const c_void;
        fn GetModuleFileNameA(module: *mut c_void, buf: *mut u8, size: u32) -> u32;
        fn SetDllDirectoryA(path: *const u8) -> i32;
    }}

    extern "C" fn rad_missing_sym_stub() -> i32 {{
        eprintln!("[rad] error: invoked unsupported backend kernel symbol");
        -1
    }}

    fn load_dll_path(p: &Path) -> *mut c_void {{
        let s = p.to_string_lossy();
        let Ok(cs) = CString::new(s.as_ref()) else {{ return core::ptr::null_mut(); }};
        unsafe {{ LoadLibraryExA(cs.as_ptr() as *const u8, core::ptr::null_mut(), 0x0000_0008) }}
    }}

    fn load_dll_name(name: &str) -> *mut c_void {{
        let Ok(cs) = CString::new(name) else {{ return core::ptr::null_mut(); }};
        unsafe {{ LoadLibraryA(cs.as_ptr() as *const u8) }}
    }}

    fn set_dll_dir(p: &Path) {{
        if p.is_dir() {{
            if let Ok(cs) = CString::new(p.to_string_lossy().as_ref()) {{
                unsafe {{ SetDllDirectoryA(cs.as_ptr() as *const u8); }}
            }}
        }}
    }}

    fn get_exe_dir() -> PathBuf {{
        let mut buf = [0u8; 4096];
        let n = unsafe {{ GetModuleFileNameA(core::ptr::null_mut(), buf.as_mut_ptr(), buf.len() as u32) }} as usize;
        if n == 0 || n >= buf.len() {{
            return PathBuf::from(".");
        }}
        let s = String::from_utf8_lossy(&buf[..n]);
        Path::new(s.as_ref()).parent().map(Path::to_path_buf).unwrap_or_else(|| PathBuf::from("."))
    }}

    fn add_sdk_dll_dirs(backend: &str) {{
        if backend == "cuda" {{
            if let Ok(c) = std::env::var("CUDA_PATH") {{
                set_dll_dir(&PathBuf::from(c).join("bin"));
            }}
        }} else {{
            if let Ok(r) = std::env::var("ROCM_PATH").or_else(|_| std::env::var("HIP_PATH")) {{
                set_dll_dir(&PathBuf::from(r).join("bin"));
            }}
        }}
    }}

    fn try_open_backend(backend: &str, exe_dir: &Path) -> Option<(*mut c_void, PathBuf)> {{
        add_sdk_dll_dirs(backend);
        let cands = [
            exe_dir.join("lib").join(backend).join("rad_ops.dll"),
            exe_dir.join(format!("rad_ops_{{backend}}.dll")),
            exe_dir.join("rad_ops.dll"),
            exe_dir.join("..").join("lib").join("rad").join(backend).join("rad_ops.dll"),
            exe_dir.join("..").join("..").join("kernels").join(backend).join("rad_ops.dll"),
        ];
        for cand in cands {{
            if cand.exists() {{
                let h = load_dll_path(&cand);
                if !h.is_null() {{
                    return Some((h, cand));
                }}
            }}
        }}
        None
    }}

    fn open_rocm_runtime() -> *mut c_void {{
        for name in ["amdhip64_7.dll", "amdhip64_6.dll", "amdhip64.dll"] {{
            if let Ok(c) = CString::new(name) {{
                let h = unsafe {{ GetModuleHandleA(c.as_ptr() as *const u8) }};
                if !h.is_null() {{ return h; }}
            }}
        }}
        if let Ok(r) = std::env::var("ROCM_PATH").or_else(|_| std::env::var("HIP_PATH")) {{
            let bin = PathBuf::from(r).join("bin");
            for name in ["amdhip64_7.dll", "amdhip64_6.dll", "amdhip64.dll"] {{
                let p = bin.join(name);
                if p.exists() {{
                    let h = load_dll_path(&p);
                    if !h.is_null() {{ return h; }}
                }}
            }}
        }}
        for name in ["amdhip64_7.dll", "amdhip64_6.dll", "amdhip64.dll"] {{
            let h = load_dll_name(name);
            if !h.is_null() {{ return h; }}
        }}
        core::ptr::null_mut()
    }}

    #[no_mangle]
    pub extern "C" fn rad_universal_init_win() {{
        RAD_INIT_ONCE.call_once(|| {{
            let exe_dir = get_exe_dir();
            let mut handle: *mut c_void = core::ptr::null_mut();
            let mut active = "custom";
            let mut chosen = PathBuf::new();

            if let Ok(explicit) = std::env::var("RAD_OPS_LIB") {{
                if !explicit.is_empty() {{
                    let p = PathBuf::from(&explicit);
                    handle = load_dll_path(&p);
                    if handle.is_null() {{
                        eprintln!("[rad] failed to load RAD_OPS_LIB={{explicit}}");
                        std::process::exit(1);
                    }}
                    chosen = p;
                }}
            }}

            if handle.is_null() {{
                let forced = std::env::var("RAD_BACKEND").unwrap_or_default();
                let forced_dev = std::env::var("RAD_DEVICE").unwrap_or_default();
                let order: Vec<&str> = if forced.eq_ignore_ascii_case("cpu") || forced_dev.eq_ignore_ascii_case("cpu") {{
                    vec!["cpu"]
                }} else if forced.eq_ignore_ascii_case("cuda") {{
                    vec!["cuda"]
                }} else if forced.eq_ignore_ascii_case("rocm") || forced.eq_ignore_ascii_case("hip") {{
                    vec!["rocm"]
                }} else if !load_dll_name("nvcuda.dll").is_null() {{
                    vec!["cuda", "rocm", "cpu"]
                }} else {{
                    vec!["rocm", "cuda", "cpu"]
                }};
                for b in order {{
                    if let Some((h, p)) = try_open_backend(b, &exe_dir) {{
                        handle = h;
                        active = b;
                        chosen = p;
                        break;
                    }}
                }}
            }}

            if handle.is_null() {{
                eprintln!(
                    "[rad] error: no compatible compute backend DLL found under {{}}\\lib\\(cuda|rocm|cpu)\\rad_ops.dll.\n\
                     [rad] install NVIDIA CUDA or AMD HIP runtime, or build kernels\\cpu, or set RAD_BACKEND=cuda|rocm|cpu or RAD_OPS_LIB=C:\\path\\to\\rad_ops.dll",
                    exe_dir.display()
                );
                std::process::exit(1);
            }}

            let rt_handle = if active == "rocm" || active == "custom" {{
                open_rocm_runtime()
            }} else {{
                core::ptr::null_mut()
            }};

            for i in 0..{n} {{
                let cname = RAD_SYM_NAMES[i].as_ptr();
                let mut sym = unsafe {{ GetProcAddress(handle, cname) }};
                if sym.is_null() && !rt_handle.is_null() {{
                    sym = unsafe {{ GetProcAddress(rt_handle, cname) }};
                }}
                let addr = if sym.is_null() {{
                    rad_missing_sym_stub as *const () as usize
                }} else {{
                    sym as usize
                }};
                RAD_SYM_PTRS[i].store(addr, Ordering::Release);
            }}
            eprintln!("[rad] backend={{active}} ({{}})", chosen.display());
        }});
    }}

    core::arch::global_asm!(r#"{asm}"#);
}}
"##
    );

    fs::write(out_dir.join("rad_universal_win.rs"), rs_src).unwrap();
    println!("cargo:rustc-cfg=rad_win_universal");
}

fn main() {
    let manifest_dir = PathBuf::from(env::var("CARGO_MANIFEST_DIR").unwrap());
    let target_os = env::var("CARGO_CFG_TARGET_OS").unwrap_or_default();
    println!("cargo:rustc-check-cfg=cfg(rad_win_universal)");
    println!("cargo:rerun-if-env-changed=RAD_BACKEND");
    println!("cargo:rerun-if-env-changed=CUDA_PATH");
    println!("cargo:rerun-if-env-changed=ROCM_PATH");
    println!("cargo:rerun-if-env-changed=HIP_PATH");
    if target_os == "windows" {
        let forced = env::var("RAD_BACKEND").unwrap_or_default();
        if forced.is_empty() || forced.eq_ignore_ascii_case("universal") {
            build_universal_shim_windows(&manifest_dir);
        } else if forced.eq_ignore_ascii_case("cuda") {
            let kernels_dir = manifest_dir.parent().unwrap().parent().unwrap().join("kernels").join("cuda");
            println!("cargo:rustc-link-search=native={}", kernels_dir.display());
            println!("cargo:rustc-link-lib=dylib=rad_ops");
            println!("cargo:rerun-if-changed={}", kernels_dir.join("rad_ops.dll").display());
        } else if forced.eq_ignore_ascii_case("cpu") {
            let kernels_dir = manifest_dir.parent().unwrap().parent().unwrap().join("kernels").join("cpu");
            println!("cargo:rustc-link-search=native={}", kernels_dir.display());
            println!("cargo:rustc-link-lib=dylib=rad_ops");
            println!("cargo:rerun-if-changed={}", kernels_dir.join("rad_ops.dll").display());
        } else {
            let kernels_dir = manifest_dir.parent().unwrap().parent().unwrap().join("kernels").join("rocm");
            println!("cargo:rustc-link-search=native={}", kernels_dir.display());
            println!("cargo:rustc-link-lib=dylib=rad_ops");
            println!("cargo:rerun-if-changed={}", kernels_dir.join("rad_ops.dll").display());
        }
    } else if target_os == "macos" {
        let kernels_dir = manifest_dir.parent().unwrap().parent().unwrap().join("kernels").join("metal");
        println!("cargo:rustc-link-search=native={}", kernels_dir.display());
        println!("cargo:rustc-link-arg=-Wl,-rpath,@executable_path/lib");
        println!("cargo:rustc-link-arg=-Wl,-rpath,@executable_path");
        println!("cargo:rustc-link-arg=-Wl,-rpath,{}", kernels_dir.display());
        println!("cargo:rustc-link-lib=dylib=rad_ops");
        println!("cargo:rerun-if-changed={}", kernels_dir.join("librad_ops.dylib").display());
    } else if is_universal_backend() {
        build_universal_shim(&manifest_dir);
    } else if env::var("RAD_BACKEND").ok().map(|s| s.eq_ignore_ascii_case("cpu")).unwrap_or(false) {
        let kernels_dir = manifest_dir.parent().unwrap().parent().unwrap().join("kernels").join("cpu");
        println!("cargo:rustc-link-search=native={}", kernels_dir.display());
        println!("cargo:rustc-link-arg=-Wl,-rpath,$ORIGIN/lib/cpu");
        println!("cargo:rustc-link-arg=-Wl,-rpath,{}", kernels_dir.display());
        println!("cargo:rustc-link-lib=dylib=rad_ops");
        println!("cargo:rerun-if-changed={}", kernels_dir.join("librad_ops.so").display());
    } else if is_tt_backend() {
        let kernels_dir = manifest_dir.parent().unwrap().parent().unwrap().join("kernels").join("tenstorrent");
        println!("cargo:rustc-link-search=native={}", kernels_dir.display());
        println!("cargo:rustc-link-arg=-Wl,-rpath,$ORIGIN/lib/tenstorrent");
        println!("cargo:rustc-link-arg=-Wl,-rpath,$ORIGIN/lib");
        println!("cargo:rustc-link-arg=-Wl,-rpath,{}", kernels_dir.display());
        println!("cargo:rustc-link-lib=dylib=rad_ops");
        println!("cargo:rerun-if-changed={}", kernels_dir.join("librad_ops.so").display());
    } else if is_cuda_backend() {
        let kernels_dir = manifest_dir.parent().unwrap().parent().unwrap().join("kernels").join("cuda");
        println!("cargo:rustc-link-search=native={}", kernels_dir.display());
        println!("cargo:rustc-link-arg=-Wl,-rpath,$ORIGIN/lib");
        println!("cargo:rustc-link-arg=-Wl,-rpath,{}", kernels_dir.display());
        println!("cargo:rustc-link-lib=dylib=rad_ops");
        println!("cargo:rerun-if-changed={}", kernels_dir.join("librad_ops.so").display());
    } else {
        let kernels_dir = manifest_dir.parent().unwrap().parent().unwrap().join("kernels").join("rocm");
        println!("cargo:rustc-link-search=native={}", kernels_dir.display());
        println!("cargo:rustc-link-arg=-Wl,-rpath,$ORIGIN/lib");
        println!("cargo:rustc-link-arg=-Wl,-rpath,{}", kernels_dir.display());
        println!("cargo:rustc-link-lib=dylib=rad_ops");
        println!("cargo:rerun-if-changed={}", kernels_dir.join("librad_ops.so").display());
    }
}
