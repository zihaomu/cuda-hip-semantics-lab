"""Build and check the blog examples on one explicitly selected Linux GPU."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import shlex
import subprocess
import tempfile

root = Path(__file__).resolve().parent
parser = argparse.ArgumentParser()
parser.add_argument("backend", choices=["hip", "cuda"])
parser.add_argument("compiler")
parser.add_argument("arch")
parser.add_argument("pci")
parser.add_argument("output", type=Path)
args = parser.parse_args()
out = args.output.resolve()
out.mkdir(parents=True, exist_ok=False)
env = dict(os.environ)
env.pop("GPU_STREAMOPS_CP_WAIT", None)
env.pop("HIP_LAUNCH_BLOCKING", None)
env.pop("CUDA_LAUNCH_BLOCKING", None)

def digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()

sources = ["divide_probe.cu"] if args.backend == "cuda" else [
    "divide_probe.cu", "divide.hpp", "recipes.hpp", "examples.hip"]
report = {"source_sha256": {p: digest(root / p) for p in sources},
          "runner_sha256": digest(__file__), "commands": [], "libraries": {},
          "backend": args.backend, "arch": args.arch, "pci": args.pci,
          "image": env.get("DEEPINFER_IMAGE_ID"), "visibility": env.get(
              "HIP_VISIBLE_DEVICES" if args.backend == "hip" else "CUDA_VISIBLE_DEVICES")}
def run(name, command, limit):
    command = [str(x) for x in command]
    with (out / (name + ".log")).open("w") as f:
        try:
            rc = subprocess.run(command, stdout=f, stderr=subprocess.STDOUT, env=env,
                                timeout=limit, cwd=root).returncode
        except subprocess.TimeoutExpired:
            rc = 124
    log = out / (name + ".log")
    for line in log.read_text().splitlines():
        if line.startswith("DSO "):
            report["libraries"][line[4:]] = digest(line[4:])
    report["commands"].append({"command": shlex.join(command), "rc": rc, "log": log.name,
                               "log_sha256": digest(log)})
    (out / "manifest.json").write_text(json.dumps(report, indent=2) + "\n")
    if rc:
        raise SystemExit(f"{name}: rc={rc}, see {log}")
    print(name, "passed", flush=True)

run("version", [args.compiler, "--version"], 30)
with tempfile.TemporaryDirectory() as temp:
    flags = ["-std=c++17", "-O2"]
    if args.backend == "cuda":
        flags += ["-arch=" + args.arch, "-cudart=shared"]
    else:
        flags += ["-x", "hip", "--offload-arch=" + args.arch, "-pthread"]
        # The locked pip SDK uses a versioned runtime DSO. Keep the link local.
        for sdk in Path("/opt/venv/lib").glob("python*/site-packages/_rocm_sdk_core"):
            lib = sdk / "lib"
            overlay = Path(temp) / "sdk"
            (overlay / "lib").mkdir(parents=True)
            for entry in sdk.iterdir():
                if entry.name != "lib":
                    (overlay / entry.name).symlink_to(entry)
            for entry in lib.iterdir():
                (overlay / "lib" / entry.name).symlink_to(entry)
            link = overlay / "lib/libamdhip64.so"
            if not link.exists():
                link.symlink_to(lib / "libamdhip64.so.7")
            flags += ["--rocm-path=" + str(overlay), "--hip-path=" + str(overlay),
                      "--rocm-device-lib-path=" + str(lib / "llvm/amdgcn/bitcode"),
                      "-L" + str(overlay / "lib")]
    units = ["divide_probe.cu"] + (["examples.hip"] if args.backend == "hip" else [])
    for file in units:
        name = Path(file).stem
        exe = Path(temp) / name
        run("build-" + name, [args.compiler, *flags, root / file, "-o", exe], 120)
        report.setdefault("binary_sha256", {})[name] = digest(exe)
        run(name, [exe, args.pci], 35)
