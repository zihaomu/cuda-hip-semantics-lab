# CUDA → HIP Porting Lab

**English** · [简体中文](README.zh-CN.md)

**[Chinese site](https://zihaomu.github.io/cuda-hip-semantics-lab/zh/)** · **[English site](https://zihaomu.github.io/cuda-hip-semantics-lab/en/)**

The [home page](https://zihaomu.github.io/cuda-hip-semantics-lab/) follows your browser language preference. The language switch in the header preserves the current input, rounding mode or search filters. Each version has a direct link, such as [English #4224](https://zihaomu.github.io/cuda-hip-semantics-lab/en/#entry/4224) and [Chinese #4224](https://zihaomu.github.io/cuda-hip-semantics-lab/zh/#entry/4224).

Download the repository and open [en.html](en.html) for English or [index.html](index.html) for Chinese in a browser. The experiments, code snippets, search and guided tour work offline without dependencies or a GPU. Offline raw results use relative paths. Markdown reports and evidence on the published site open on GitHub. Vendor manuals and online GitHub links require internet access.

**First visit** — Start with `1.5` and compare `__half2int_rn`. Try the alternative and watch the HIP result and mismatch count change. Switch to `2.5` and restore native HIP. Why do the two results now agree?

| [One-minute video](demo.en.mp4) | Experiment | Controls and observations |
|---|---|---|
| 00:00 | Rounding | Nine finite FP16 inputs, four modes, native HIP and widening to float first |
| 00:16 | Mask width | Even-lane votes, return type width and actual warpSize |
| 00:27 | Stream destruction | Host call duration with work in flight and event status after return |
| 00:39 | Shared memory | Requests of 512 and 2,048 bytes against a 1,024-byte limit |
| 00:49 | Random sequences | Positions of the first 12 Philox outputs with equal seed and legacy ordering |

Use the arrow keys to change conditions. During the tour, Space pauses or resumes, Left/Right skip five seconds and Esc exits. The [English video](demo.en.mp4) and [Chinese video](demo.mp4) include captions and music. The in-page tour is silent.

Search the findings by CUDA name, HIP name or description and filter by API family and evidence type. Each entry has a permanent address, such as `en.html#entry/4224`. See [open entries](../full_audit/pending_behavior.csv) for mappings awaiting individual conclusions.

## Data and verification

The lab replays archived RTX 5090 and R9700 results. Recheck after changing hardware, SDK, compiler options or inputs. Controls select recorded values. Timings illustrate when calls return.

- The [rounding probe](../full_audit/rounding_probe.py) emits signed 32-bit integers ordered by FP16 bit pattern. The exporter reads `words.bin.gz` and `manifest.json` for both platforms and checks four native HIP outputs for every finite input.
- [Round one](../lab/runs/20261126-initial/comparison.json) and [round two](../lab/runs/20261126-additional/comparison.json) supply the mask, stream and dynamic shared memory observations.
- Philox word comparisons come from the [CUDA sequence](../full_audit/results/library-cuda.json) and [HIP sequence](../full_audit/results/library-hip.json). The [findings table](../full_audit/behavior_and_contract.csv) supplies 260 entries and evidence paths.

Run these commands at the repository root with the Python standard library. The first checks the archive. The second rebuilds the page data in memory and compares it byte for byte with the checked-in files.

```sh
python3 full_audit/verify.py
python3 ui/build_data.py --check
```

When the archive changes, run `python3 ui/build_data.py` to regenerate `ui/data.js`, `ui/data.en.js` and `ui/en.html`. English interface copy lives in `html_en.py` and finding translations in `../full_audit/findings_en.py`. The experiments and tour timings live in `cases.js`. Review preview images and MP4 snapshots separately after data updates.


## Build GitHub Pages

Run `python3 ui/build_pages.py /tmp/semantics-site` from the repository root with an empty or new destination. The builder checks offline data, then generates the home page, `en/`, `zh/` and shared assets. Preview with `python3 -m http.server 8000 --bind 127.0.0.1 --directory /tmp/semantics-site`.

GitHub Pages publishes the root of `gh-pages`. Sync the generated files there and retain `.nojekyll`. The builder writes files locally. It does not push or automatically publish changes to the main branch.
