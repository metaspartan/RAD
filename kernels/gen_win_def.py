import os
import re
import sys

def collect_syms(path):
    syms = []
    seen = set()
    text = open(path, "r", encoding="utf-8").read()
    skip_macos = False
    skip_depth = 0
    in_extern = False
    ext_depth = 0
    for raw in text.splitlines():
        line = raw.strip()
        if line == '#[cfg(target_os = "macos")]':
            skip_macos = True
            continue
        if skip_macos:
            if line.startswith("#["):
                continue
            if "{" in line:
                skip_depth += line.count("{") - line.count("}")
                skip_macos = False
                continue
            skip_macos = False
            continue
        if skip_depth > 0:
            skip_depth += line.count("{") - line.count("}")
            continue
        if not in_extern:
            if 'extern "C"' in line and "{" in line:
                in_extern = True
                ext_depth = line.count("{") - line.count("}")
            continue
        m = re.match(r"pub\s+fn\s+([A-Za-z0-9_]+)\s*\(", line)
        if m:
            name = m.group(1)
            if name not in seen:
                seen.add(name)
                syms.append(name)
        ext_depth += line.count("{") - line.count("}")
        if ext_depth <= 0:
            in_extern = False
    return syms

def main():
    mode = sys.argv[1]
    out_path = sys.argv[2]
    root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    files = [
        os.path.join(root, "crates", "rad-core", "src", "ops.rs"),
        os.path.join(root, "crates", "rad-core", "src", "arch", "ops_ext.rs"),
    ]
    if mode == "cuda":
        files.insert(0, os.path.join(root, "crates", "rad-hip", "build.rs"))
    all_syms = []
    seen = set()
    for f in files:
        for s in collect_syms(f):
            if s not in seen:
                seen.add(s)
                all_syms.append(s)
    with open(out_path, "w", encoding="utf-8", newline="\r\n") as fp:
        fp.write("LIBRARY rad_ops\n")
        fp.write("EXPORTS\n")
        for s in all_syms:
            fp.write(f"    {s}\n")
    print(f"Wrote {out_path} ({len(all_syms)} exports for {mode})")

if __name__ == "__main__":
    main()
