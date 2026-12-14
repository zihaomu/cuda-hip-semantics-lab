# Reproducing the experiments

**English** · [简体中文](REPRODUCE.zh-CN.md)

Check that the device is idle and reserved for you. Select a single PCI/UUID. The commands below were used here. Change `--out` for each run because the runner protects existing logs. Manifests retain actual commands.

## AMD

```bash
cd /home/zihaomu/zihaomu_workspace/rocm-systems_workspace/doc/hip_cuda_api_semantics/lab
HIP_VISIBLE_DEVICES=4 /home/zihaomu/zihaomu_workspace/rocm10-launch.sh \
  python -u scripts/run_suite.py \
    --backend hip --compiler /opt/venv/bin/hipcc --arch gfx1201 \
    --pci 0000:e3:00.0 --out runs/my-new-run/amd --only all
```

Here 4 is the **KFD discovery ordinal** for PCI `0000:e3:00.0`. Its PCI-sorted SMI index is 7. A PCI mismatch aborts before any test kernel runs.

The launcher checks the pinned image and profile. If the pip SDK lacks discovery paths or unversioned development links, the runner creates an `sdk/` symlink overlay only in the output directory. The loaded libraries still come from the pinned package. Leave the host SDK intact and use the specified runtime.

## NVIDIA

Copy `src/` and `scripts/` into your own fresh remote directory and run there.

```bash
cd /home/zihaomu/hip-cuda-api-semantics-lab-20261126
CUDA_VISIBLE_DEVICES=GPU-5864d26e-25e9-041f-2901-2745fccf5e30 \
LD_LIBRARY_PATH=/usr/local/cuda-13.4/lib64 \
python3 -u scripts/run_suite.py \
  --backend cuda --compiler /usr/local/cuda-13.4/bin/nvcc --arch sm_120 \
  --pci 0000:81:00.0 --out runs/my-new-run --only all
```

We used SSH alias `nvidia-5090x2`. Keep these results separate from the October CUDA 13.0 binaries.

`--only D03` rechecks WAIT comparisons. Use comma-separated IDs from D01–D08. `--only smoke` reduces publication to 10 rounds and omits some configurations. Use the full matrix for formal results.

## CPU-only result audit

```bash
python3 scripts/summarize.py runs/20261126-initial
```

The audit checks source snapshots, binaries and all log hashes for four formal manifests, compares source identity, separates natural WAIT from release and reads LLVM IR/PTX. It runs no GPU work and cannot establish cross-device guarantees.

Limit each process to 30 seconds. Before WAIT submission, warm up the completion kernel and start the CPU responder. Release diagnostically after 100 ms and allow two seconds for cleanup. The publication observer also has a stop flag and timeout. On SIGTERM the runner cleans up its own child process group. Leave `GPU_STREAMOPS_CP_WAIT=1` disabled.
