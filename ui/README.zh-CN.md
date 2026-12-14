# CUDA → HIP 迁移实验室

[English](README.md) · **简体中文**

**[在线中文版](https://zihaomu.github.io/cuda-hip-semantics-lab/zh/)** · **[English](https://zihaomu.github.io/cuda-hip-semantics-lab/en/)**

[网站首页](https://zihaomu.github.io/cuda-hip-semantics-lab/)按浏览器首选语言进入中文或英文版。点击页头的语言按钮可以保留当前实验输入、舍入方式或检索条件。两个版本各有独立链接，例如 [English #4224](https://zihaomu.github.io/cuda-hip-semantics-lab/en/#entry/4224) 和 [中文 #4224](https://zihaomu.github.io/cuda-hip-semantics-lab/zh/#entry/4224)。

下载仓库后，用浏览器打开 [index.html](index.html) 或 [en.html](en.html)。实验、代码片段、差异检索和页内演示均可离线使用，无需安装依赖或连接 GPU。离线版通过相对路径访问原始数据。Markdown 报告和在线版的证据链接指向 GitHub，查阅厂商手册和 GitHub 文件需要联网。

**第一次使用**可以保留默认输入 `1.5`，对比两端的 `__half2int_rn` 输出。点击「试用替代写法」，观察 HIP 输出和偏离参考的输入数怎样变化。再把输入换成 `2.5`，恢复原生 HIP，看看为什么这次两个结果会相同。

| [一分钟视频](demo.mp4) | 实验 | 可切换的条件或观察项 |
|---|---|---|
| 00:00 | 数值舍入 | 9 个有限 FP16 输入、4 种舍入模式、原生与先转 float 的 HIP 写法 |
| 00:16 | 掩码位宽 | 偶数线程投票值、返回类型位宽、实际 warpSize |
| 00:27 | 流销毁 | 有在途任务时的主机调用耗时、调用返回后完成事件的状态 |
| 00:39 | 共享内存 | 上限设为 1,024 字节时，分别请求 512 和 2,048 字节 |
| 00:49 | 随机序列 | 相同种子和 legacy 排列下，Philox 序列前 12 个输出的位置 |

左右方向键切换条件。播放演示时，空格暂停或继续，左右方向键前后跳转 5 秒，Esc 退出。[中文版 MP4](demo.mp4) 和[英文版 MP4](demo.en.mp4) 各有对应字幕及配乐，页内演示保持静音。

「差异索引」按 CUDA 名称、HIP 名称或说明文字检索，也可按 API 类别和证据类型筛选。每条详情都有独立地址，例如 `index.html#entry/4224`。还没有逐项结论的映射见[待核对条目](../full_audit/pending_behavior.csv)。

## 数据与验证

这里回放的是 RTX 5090 与 R9700 的归档结果。更换设备、SDK、编译参数或输入后应重新核对。页面的输入切换只选取已记录的数据，耗时仅用于说明调用返回时机。

- [舍入探针](../full_audit/rounding_probe.py)按 FP16 位型输出有符号 32 位整数。导出程序读取两端的 `words.bin.gz` 和 `manifest.json`，并对所有有限输入核对原生 HIP 的四组输出。
- [第一轮实验](../lab/runs/20261126-initial/comparison.json)和[第二轮实验](../lab/runs/20261126-additional/comparison.json)提供掩码、流、动态共享内存的双端观察。
- Philox 的逐字比较来自 [CUDA 序列](../full_audit/results/library-cuda.json)和 [HIP 序列](../full_audit/results/library-hip.json)。[逐条清单](../full_audit/behavior_and_contract.zh-CN.csv)提供 260 条索引及证据路径。

从仓库根目录运行以下命令，使用 Python 标准库即可。第一条检查归档，第二条在内存中重新导出页面数据并与仓库文件逐字节比较。

```sh
python3 full_audit/verify.py
python3 ui/build_data.py --check
```

如果更新了实验归档，运行 `python3 ui/build_data.py` 重新生成 `ui/data.js`、`ui/data.en.js` 和 `ui/en.html`。英文静态文案在 `html_en.py` 中，索引翻译在 `../full_audit/findings_en.py` 中。实验解读和演示时间点在 `cases.js` 中，预览图与 MP4 为本次实验快照，更新数据后需单独复核。


## 构建 GitHub Pages

在仓库根目录运行 `python3 ui/build_pages.py /tmp/semantics-site`，目标目录需为空或尚未创建。构建脚本先核对离线数据，再生成首页、`en/`、`zh/` 和两种语言共用的静态资源。可用 `python3 -m http.server 8000 --bind 127.0.0.1 --directory /tmp/semantics-site` 在本地预览。

GitHub Pages 从 `gh-pages` 分支根目录发布。更新时将新生成的静态文件同步到该分支并保留 `.nojekyll`。构建脚本只生成文件，不会推送到远端。主分支的修改不会自动更新站点。
