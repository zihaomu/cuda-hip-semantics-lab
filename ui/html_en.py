"""Render the static English shell from the same markup as index.html."""
import re

TEXT = {
    '交互对照 CUDA 与 HIP 的双端实测结果，查询 260 条行为差异与文档发现。': 'Compare CUDA and HIP results on two GPUs and search 260 runtime and documentation findings.',
    '迁移实验室': 'Porting Lab',
    '交互实验': 'Experiments',
    '差异索引': 'Findings',
    '实测环境': 'Test setup',
    'GitHub 仓库': 'GitHub repository',
    '请启用 JavaScript 以查看实验和索引。': 'Enable JavaScript to explore the experiments and findings.',
    '同一组输入，两张 GPU，逐项对照运行结果和移植写法。': 'Compare the same inputs on two GPUs and try a tested HIP alternative.',
    '播放演示': 'Play demo',
    '选择实验': 'Select an experiment',
    '上一个对照条件': 'Previous sample',
    '下一个对照条件': 'Next sample',
    '查看实验证据': 'View evidence',
    'HIP 移植建议': 'Porting to HIP',
    '复制代码': 'Copy code',
    '数据来自项目归档，仅代表所测设备和版本。': 'Recorded results apply to the tested devices and versions.',
    '浏览全部 260 条差异': 'Browse all 260 findings',
    '189 条运行差异和 103 条文档发现中，有 32 条同时具备两种证据。去重后共 260 条。': 'Of 189 runtime differences and 103 documentation findings, 32 overlap. That leaves 260 distinct entries.',
    '下载 CSV': 'Download CSV',
    '搜索 CUDA / HIP 名称、现象或移植建议': 'Search symbols, observations or porting advice',
    '搜索差异': 'Search findings',
    '全部 API 类别': 'All API families',
    'API 类别': 'API family',
    '证据类型': 'Evidence type',
    '全部证据': 'All evidence',
    '运行差异': 'Runtime',
    '文档发现': 'Documentation',
    '两者都有': 'Both',
    '关闭': 'Close',
    '退出演示': 'Exit demo',
    '暂停': 'Pause',
    '演示进度': 'Demo timeline',
    '切换全屏': 'Toggle fullscreen',
}


def render(source):
    html = source.replace('<html lang="zh-CN">', '<html lang="en">')
    html = html.replace('src="data.js"', 'src="data.en.js"')
    html = html.replace('behavior_and_contract.zh-CN.csv', 'behavior_and_contract.csv')
    html = html.replace('/blob/main/README.zh-CN.md', '/blob/main/README.md')
    for zh, en in TEXT.items():
        if zh not in html:
            raise ValueError(f'Outdated translation: {zh}')
        html = html.replace(zh, en)
    if re.search(r'[\u4e00-\u9fff]', html):
        raise ValueError('Untranslated content in the English HTML')
    return html.replace('href="en.html" lang="en" hreflang="en">English',
                        'href="index.html" lang="zh-CN" hreflang="zh-CN">中文')
