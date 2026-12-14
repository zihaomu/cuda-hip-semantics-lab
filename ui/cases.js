const english = document.documentElement.lang === 'en';
const t = (zh, en) => english ? en : zh;

// Build the diagram, explanation and migration step from the same selected observation.
const hex = (n, digits) => '0x' + n.toString(16).toUpperCase().padStart(digits, '0');
const number = n => n.toLocaleString('en-US');
const modes = t(
  {rn:'最近偶数', rd:'向下取整', ru:'向上取整', rz:'向零取整'},
  {rn:'Nearest even', rd:'Floor', ru:'Ceiling', rz:'Truncate'}
);
const cases = [
  {id:'round', name:t('数值舍入', 'Rounding'), icon:'function', start:5, size:archive.rounding.samples.length,
    read(i, mode, widen) {
      const {samples, bits, modes: results} = archive.rounding;
      const {different, tested, outputs} = results[mode];
      const [cuda, native, fixed] = outputs[i];
      const expr = '__half2int_' + mode + '(h)';
      const recipe = '__float2int_' + mode + '(__half2float(h))';
      const input = samples[i];
      const match = cuda === native;
      const rule = mode === 'rn' ? t('取最近的整数，正好居中时取偶数', 'rounds to the nearest integer, breaking ties toward even') :
        {rd:t('向负无穷取整', 'rounds toward negative infinity'), ru:t('向正无穷取整', 'rounds toward positive infinity'), rz:t('向零截断', 'truncates toward zero')}[mode];
      const why = mode === 'rz' ? t('向零取整会舍去小数部分。全部有限 FP16 输入上，两端原生结果都与向零取整的参考一致。', 'Truncation drops the fractional part. Both native functions matched the reference for every finite FP16 input.') :
        t(`按 ${mode} 规则，${rule}。CUDA 将 ${input} 转成 ${cuda}。实测 R9700 上原生 HIP 的结果与向零取整相同，得到 ${native}。`,
          `The ${mode} rule ${rule}. CUDA returned ${cuda} for ${input}. Native HIP on this R9700 returned ${native}, consistent with truncation toward zero.`);
      return {
        row: {rn:4224, rd:4223, ru:4225}[mode],
        param:t('输入值 · FP16', 'Input · FP16'), value:String(input), detail:hex(bits[i],4),
        calls:[expr, widen ? recipe : expr], outputs:[cuda, widen ? fixed : native],
        question:widen ? t('先转成 float，结果怎样？', 'What if we convert to float first?') : match ? t('这个输入为什么结果相同？', 'Why do these results match?') : t(`同样的 ${input}，为什么结果不同？`, `Why does ${input} give two different integers?`),
        why:widen ? t(
          `有限的 FP16 值都能精确转成 float。这组测试中，改写后的 HIP 结果在全部 ${number(tested)} 个有限输入上都与 CUDA 和独立参考一致。`,
          `Every finite half is exactly representable as a float. With this change, HIP matched both CUDA and an independent reference for all ${number(tested)} finite FP16 patterns.`) :
          why,
        stat:[widen ? t('替代写法偏离参考', 'Alternative HIP mismatches') : t('原生 HIP 偏离参考', 'Native HIP mismatches'), widen ? 0 : different, tested],
        tip:t('将有限的 half 精确扩展为 float，再按指定方向转成 32 位有符号整数。', 'Widen the finite half to float exactly, then apply the desired rounding mode when converting to a signed 32-bit integer.'),
        recipe, action:widen ? t('恢复原生 HIP', 'Use native HIP') : t('试用替代写法', 'Try alternative'),
        extra:t('穷举覆盖有限 half 转有符号 32 位整数，排除 NaN 和无穷。逐位型读取 words.bin.gz 后，在这套 HIP 环境上，原生 rd、rn、ru 三种输出都与 rz 一致。这里描述输出，未推断实现原因。', 'This test covers finite half inputs converted to signed int32. It excludes NaNs and infinities. In the recorded words.bin.gz outputs, all native HIP rd, rn and ru results matched rz. This observation does not establish the underlying cause.'),
        files:['full_audit/results/rounding-cuda/manifest.json','full_audit/results/rounding-hip/manifest.json','full_audit/rounding_probe.py']
      };
    }},
  {id:'warp', name:t('掩码位宽', 'Masks'), icon:'grid', start:1, size:3,
    read(i) {
      const w = archive.warp;
      const call = ['__ballot_sync(…)','sizeof(ballot) × 8','warpSize'][i];
      return {
        row:4043, param:t('偶数线程投票', 'Even lanes vote'), value:[t('投票值', 'Vote'),t('结果位宽', 'Width'),t('线程数', 'Lanes')][i], detail:'__ballot_sync',
        calls:[call, call], outputs:[w.ballot.map(x => hex(x,8)), w.ballot_result_bytes.map(x => (8*x) + ' bit'), w.warp_size][i],
        question:t('投票值相同，掩码也一样宽吗？', 'Same vote, same mask width?'),
        why:t('两张卡的 warpSize 都是 32。偶数线程投票时，两端都得到 0x55555555，但 CUDA 返回 32 位整数，HIP 返回 64 位整数。', 'Both GPUs report a warpSize of 32. With even lanes voting, both returned 0x55555555. CUDA used a 32-bit integer and HIP used a 64-bit integer.'),
        tip:t('让编译器推导返回类型，保留完整掩码。如果算法按 32 个线程分组，再提取对应的 32 位。', 'Let the compiler infer the return type to preserve the full mask. For groups of 32 lanes, extract the corresponding 32 bits afterward.'),
        recipe:'const auto bits = __ballot_sync(participants, predicate);',
        action:t('查看完整投票示例', 'View ballot example'),
        extra:t('本次设备均以 32 个线程为一组。没有在 wave64 设备上实测。示例要求完整、收敛的线程组和满足调用约束的参与掩码。', 'Both tested GPUs used 32-lane groups. We did not test wave64. The example requires complete, converged groups and a valid participation mask.'),
        files:['lab/runs/20261126-initial/comparison.json','lab/RESULTS.md']
      };
    }},
  {id:'stream', name:t('流销毁', 'Streams'), icon:'pulse', start:1, size:2,
    read(i) {
      const {api_host_us: us, event_complete_after_destroy: done} = archive.stream;
      return {
        row:49, param:t('流中仍有任务', 'Busy stream'), value:i ? t('返回耗时', 'Latency') : t('事件状态', 'Event'), detail:i ? t('主机线程', 'Host thread') : t('销毁返回后查询', 'After return'),
        calls:['cudaStreamDestroy(s)','hipStreamDestroy(s)'],
        outputs:i ? us.map(t => t >= 1000 ? (t/1000).toFixed(2)+' ms' : t.toFixed(2)+' µs') : done.map(v => v ? t('已就绪', 'Ready') : t('未就绪', 'Not ready')),
        question:t('销毁流时，CPU 要等多久？', 'How long does stream destruction block?'),
        why:t('队列里还排着延迟任务和写入操作。CUDA 返回时完成事件尚未就绪，HIP 这次等到了事件就绪。两端最终写入的数据都正确。', 'The stream still had a delay and a write queued. CUDA returned before the completion event was ready. HIP waited in this run. Both wrote the correct data.'),
        tip:t('要让前台继续执行，可先记录完成事件，把流交给回收逻辑。事件就绪前，保留缓冲区和流的所有权。', 'Record a completion event and hand the stream to a cleanup routine. Keep the stream and buffers alive until the event is ready.'),
        recipe:'rc = hipEventRecord(done, s);', action:t('查看异步回收示例', 'View deferred cleanup'),
        extra:t('HIP 文档允许等待。这里的时间反映有在途任务时的一次主机调用，不能用来比较两张 GPU 的性能。示例对每次调用检查返回状态。', 'HIP permits waiting. These host timings describe one call with work in flight. They are unsuitable for comparing GPU performance. Check return codes as in the example.'),
        files:['lab/runs/20261126-additional/comparison.json','lab/ADDITIONAL_RESULTS.md']
      };
    }},
  {id:'shared', name:t('共享内存', 'Shared memory'), icon:'layers', start:1, size:2,
    read(i) {
      const n = [512,2048][i];
      const {launch_code: status, value} = archive.shared[n];
      return {
        row:87, param:t('动态共享内存请求', 'Shared memory'), value:n + ' B', detail:t('设置上限 1024 B', 'Limit 1024 B'),
        calls:['CUDA kernel launch','HIP kernel launch'],
        outputs:status.map((code,j) => code ? t('拒绝启动', 'Rejected') : t('输出 ', 'Output ') + value[j]),
        question:t('读回上限后，还需要自己检查吗？', 'Can the kernel exceed the configured limit?'),
        why:t('两端读回的上限都是 1,024 字节。请求 512 字节时都能运行。请求 2,048 字节时，CUDA 报参数无效，HIP 在这台设备上仍然启动了内核。', 'Both APIs reported a 1,024-byte limit and both ran with 512 bytes. At 2,048 bytes, CUDA reported an invalid argument. HIP still launched the kernel on this device.'),
        tip:t('如果程序依赖这个上限，在统一的启动函数中检查请求大小，超出应用上限时直接返回错误。', 'If your application depends on this limit, check every request in a shared launch wrapper and reject requests over the limit.'),
        recipe:'if (bytes > shared_cap) return hipErrorInvalidValue;',
        action:t('查看启动检查示例', 'View launch check'),
        extra:t('测试只越过了设置的应用上限，所需容量仍在设备的物理容量内。两端都接受了属性设置。', 'Both backends accepted the attribute setting. The larger request exceeded the configured application limit but stayed within physical device capacity.'),
        files:['lab/runs/20261126-additional/comparison.json','lab/ADDITIONAL_RESULTS.md']
      };
    }},
  {id:'random', name:t('随机序列', 'Randomness'), icon:'shuffle', start:4, size:archive.rng.words.length,
    read(i) {
      const {words, total, different} = archive.rng;
      return {
        row:9052, param:t('Philox · 输出位置', 'Philox · Position'), value:t(`第 ${i+1} 个`, `#${i+1}`), detail:'seed 0x31415926',
        calls:['curandGenerate(…)','hiprandGenerate(…)'], outputs:words[i].map(x => hex(x,8)),
        question:t('种子相同，序列能逐字复现吗？', 'Does the same seed reproduce every word?'),
        why:t(`固定种子和 legacy 排列后，两端各自重跑都能复现。跨平台比较时，前 4 个数相同，接下来的 ${number(different)} 个数都不同。`,
          `With a fixed seed and legacy ordering, each GPU reproduced its own sequence. Across GPUs, the first four words matched and the next ${number(different)} differed.`),
        tip:t('训练需要逐字复现时，保存并重放原始随机输入。只关心分布时，按应用的统计指标检验。', 'If training requires exact replay, save the original random inputs. If only the distribution matters, test the relevant statistics.'),
        stat:[t('序列中不一致的位置', 'Mismatched words'), different, total],
        action:t('查看序列生成代码', 'View generator code'),
        extra:t(`每端分别新建两次生成器，使用 PHILOX4_32_10。这里可切换前 ${words.length} 个 32 位输出，完整记录有 ${number(total)} 个。实验没有评估随机质量。`,
          `We created two fresh PHILOX4_32_10 generators per GPU. Browse the first ${words.length} of ${number(total)} recorded 32-bit words. This experiment did not measure random quality.`),
        files:['full_audit/results/library-cuda.json','full_audit/results/library-hip.json']
      };
    }}
];

// Each cue selects an archived condition. Seeking always reconstructs the complete state.
const cues = [
  [0, 0, 5, false, t('同一个 1.5，转成整数是几？', 'What integer does 1.5 become?'),
    t('两张 GPU 收到完全相同的 FP16 位型 0x3E00。', 'Both GPUs received exactly the same FP16 bits, 0x3E00.')],
  [4, 0, 5, false, t('CUDA 取偶数 2，HIP 得到 1', 'CUDA returned 2. HIP returned 1.'),
    t('1.5 恰好在两个整数中间。本次原生 HIP 的结果与向零取整相同。', 'The tie goes to the even integer. Here native HIP matched truncation toward zero.')],
  [10, 0, 5, true, t('先精确转成 float，两端都得到 2', 'Convert to float first and both return 2'),
    t('改写后的 HIP 在全部 63,488 个有限 FP16 输入上都与 CUDA 一致。', 'The new HIP expression matched CUDA on all 63,488 finite FP16 patterns.')],
  [16, 1, 0, false, t('偶数线程投票，两端的值相同', 'Even lanes voted. The values matched.'),
    t('两张卡的 warpSize 都是 32。再看存放投票结果的整数有多宽。', 'Both GPUs reported 32 lanes. Now check the width of the result.')],
  [21, 1, 1, false, t('同一个投票值，HIP 用 64 位，CUDA 用 32 位', 'HIP used 64 bits. CUDA used 32.'),
    t('让编译器推导类型，保留完整掩码，再按算法需要提取分组。', 'Infer the type to keep the full mask, then extract the group you need.')],
  [27, 2, 1, false, t('流里还有任务，销毁调用多久返回？', 'How long does destroying a busy stream take?'),
    t('本次 CUDA 用时 3.51 微秒，HIP 用时 25.22 毫秒。关键在于返回时机。', 'CUDA returned in 3.51 µs. HIP took 25.22 ms. Check the event at return.')],
  [33, 2, 0, false, t('CUDA 返回时，GPU 还没做完', 'CUDA returned while the GPU was still busy'),
    t('这次 HIP 等到了完成事件就绪。需要明确的完成点时，显式检查事件。', 'HIP waited in this run. Check an event when you need to know work has finished.')],
  [39, 3, 0, false, t('两端都把共享内存上限设为 1,024 字节', 'Both backends reported a 1,024-byte limit'),
    t('请求 512 字节时，两边都能启动内核，得到相同结果。', 'With 512 bytes of dynamic shared memory, both kernels ran and returned 46.')],
  [44, 3, 1, false, t('改成 2,048 字节，只有 HIP 启动了内核', 'At 2,048 bytes, only HIP launched the kernel'),
    t('如果程序依赖这个上限，就在启动前检查每次请求。', 'Check the requested size before launch if your code relies on the limit.')],
  [49, 4, 3, false, t('同一个 Philox 种子，前四个数相同', 'Same Philox seed, same first four words'),
    t('两端都使用 legacy 排列，各自重跑都能复现。', 'Each GPU reproduced its own sequence with legacy ordering.')],
  [53, 4, 4, false, t('从第 5 个数起，连续 1,020 个都不同', 'The next 1,020 words all differed'),
    t('需要逐字复现实验时，保存并重放原始随机输入。', 'Save the original random inputs when you need exact replay.')],
  [57, 4, 4, false, t('移植前，先写下代码依赖的行为', 'Which behavior does your code depend on?'),
    t('用边界输入在目标设备上复查。本片数据仅代表图中的两套环境。', 'Test boundary inputs on your target GPU. These results apply to the setups shown.')]
];
