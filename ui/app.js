'use strict';

const $ = selector => document.querySelector(selector);
const all = selector => Array.from(document.querySelectorAll(selector));
const paths = {
  flask:'M9 3h6m-5 0v7L4 19q-1 2 2 2h12q3 0 2-2l-6-9V3M7 15h10',
  list:'M8 6h13M8 12h13M8 18h13M3 6h.5M3 12h.5M3 18h.5',
  cpu:'M5 5h14v14H5zM9 9h6v6H9zM9 2v3m6-3v3m-6 14v3m6-3v3M2 9h3m-3 6h3m14-6h3m-3 6h3',
  upRight:'M5 19 19 5M6 5h13v13', arrow:'M4 12h16m-6-6 6 6-6 6',
  github:'M12 1A11 11 0 0 0 8.52 22.44c.55.1.75-.24.75-.53v-2.05c-3.06.67-3.7-1.3-3.7-1.3-.5-1.27-1.22-1.6-1.22-1.6-1-.7.08-.68.08-.68 1.1.08 1.68 1.14 1.68 1.14.98 1.68 2.57 1.2 3.2.92.1-.71.39-1.2.7-1.47-2.44-.28-5.01-1.22-5.01-5.44 0-1.2.43-2.19 1.13-2.96-.11-.28-.49-1.4.11-2.91 0 0 .93-.3 3.03 1.13A10.7 10.7 0 0 1 12 6.32q1.4 0 2.75.37c2.1-1.42 3.02-1.13 3.02-1.13.6 1.51.23 2.63.11 2.91.71.77 1.14 1.75 1.14 2.96 0 4.23-2.58 5.16-5.03 5.43.4.34.75 1.01.75 2.04v3.01c0 .29.2.64.76.53A11 11 0 0 0 12 1Z',
  play:'M6 3Q5 2.5 5 4V20Q5 21.5 6 21L21 12.8Q22 12 21 11.2Z',
  pause:'M5 4h5v16H5zm9 0h5v16h-5z', left:'M15 6 9 12l6 6',right:'M9 6l6 6-6 6',
  bulb:'M9 18c0-4-4-4-4-9a7 7 0 1 1 14 0c0 5-4 5-4 9ZM10 22h4m-2-4v-6m-2-2 2 2 2-2',
  code:'M7 6l-6 6 6 6m10-12 6 6-6 6M14 4l-4 16',file:'M14 2H5v20h14V7ZM14 2v6h5M9 12h6m-6 4h4',
  copy:'M9 9h12v12H9zM15 5V3H3v12h2', database:'M3 6a9 3.5 0 1 0 18 0A9 3.5 0 1 0 3 6Zm0 0v12a9 3.5 0 0 0 18 0V6M3 12a9 3.5 0 0 0 18 0',
  search:'M18 10.5a7.5 7.5 0 1 0-15 0 7.5 7.5 0 1 0 15 0ZM16 16l5 5',
  close:'m6 6 12 12M18 6 6 18', expand:'M3 9V3h6M15 3h6v6M3 15v6h6m6 0h6v-6',
  download:'M12 2v13m-5-5 5 5 5-5M3 15v6h18v-6',
  function:'M5 21h1q2 0 2.5-3l2-12q.5-3 3-3H15M5 10h10M14 14l6 7m0-7-6 7',
  grid:'M3 3h7v7H3zM14 3h7v7h-7zM3 14h7v7H3zM14 14h7v7h-7z',
  pulse:'M2 12h5l3-9 5 18 3-9h4',
  layers:'M2 7l10-5 10 5-10 5ZM2 12l10 5 10-5M2 17l10 5 10-5',
  shuffle:'M3 6h2c7 0 7 12 14 12h2m-3-3 3 3-3 3M3 18h2q3 0 5-3m4-6q2-3 5-3h2m-3-3 3 3-3 3',
  replay:'M3 10a9 9 0 1 1 2 8M3 4v6h6', check:'m4 13 5 5L20 6'
};
function icon(name) {
  const filled = ['github','play','pause'].includes(name);
  return `<svg class="icon" aria-hidden="true" viewBox="0 0 24 24" fill="${filled?'currentColor':'none'}" stroke="currentColor" stroke-width="${filled?0:1.8}" stroke-linecap="round" stroke-linejoin="round"><path d="${paths[name]}"/></svg>`;
}
const escapeText = value => String(value).replaceAll('&','&amp;').replaceAll('<','&lt;').replaceAll('>','&gt;').replaceAll('"','&quot;');
const repo = 'https://github.com/zihaomu/cuda-hip-semantics-lab/blob/main/';
function link(href, title) {
  return `<a class="resource" href="${escapeText(href)}" target="_blank" rel="noopener">${escapeText(title)}${icon('upRight')}</a>`;
}
function local(file, label) {
  if (!english && !file.endsWith('.zh-CN.md')) {
    file = file.replace(/\.md$/, '.zh-CN.md').replace(/all_entries\.csv$/, 'all_entries.zh-CN.csv');
  }
  const href = document.documentElement.hasAttribute('data-pages') || file.endsWith('.md')
    ? repo + file : '../' + file;
  return link(href, label || file);
}

all('[data-icon]').forEach(el => el.outerHTML = icon(el.dataset.icon));
$('.cuda .chip').innerHTML = processor('green','CUDA','#c0ff81','#83e83e','#478514');
$('.hip .chip').innerHTML = processor('red','HIP','#ff9780','#ff5b47','#ae3129');
$('.circuit').innerHTML = circuit();
$('#chapters').innerHTML = cases.map(c =>
  `<a href="#${c.id}">${icon(c.icon)}${c.name}</a>`).join('');
let current = 0, choice = cases[0].start, mode = 'rn', widen = false;
const getCase = () => cases[current].read(choice, mode, widen);

function drawBoard(model) {
  const {param, value, detail, calls, outputs} = model;
  $('#param').textContent = param;
  $('#value').textContent = value;
  $('#value').classList.toggle('long', !Number.isFinite(Number(value)));
  $('#detail').textContent = detail;
  $('#detail').classList.toggle('mono', /[a-z0-9]/i.test(detail));
  all('.results code').forEach((el,i) => {
    // Give nested conversion expressions a natural wrap point on small screens.
    el.innerHTML = escapeText(calls[i]).replace('(__', '(<wbr>__');
    el.classList.toggle('small',calls[i].length > 22);
  });
  const length = Math.max(...outputs.map(x => String(x).length));
  all('.results strong').forEach((el,i) => {
    el.textContent = outputs[i];
    el.className = length > 7 ? 'tiny' : length >= 3 ? 'compact' : '';
  });
  const match = outputs[0] === outputs[1];
  $('#verdict').className = match ? 'match' : '';
  $('#verdict').innerHTML = match ? t('<b>=</b>结果相同', '<b>=</b>Match') : t('<b>≠</b>结果不同', '<b>≠</b>Different');
  $('.board').classList.toggle('changed', calls[1].startsWith('__float2int_'));
  if (player.hidden && !matchMedia('(prefers-reduced-motion: reduce)').matches) {
    for (const el of all('.results strong, #value')) {
      el.animate([{opacity:.3,transform:'translateY(5px)'}, {opacity:1,transform:'none'}], {duration:310});
    }
  }
}

function render() {
  const model = getCase();
  drawBoard(model);
  all('#chapters a').forEach((a,i) => a.setAttribute('aria-current', i === current ? 'step' : 'false'));
  $('#question').textContent = model.question;
  $('#why').textContent = model.why;
  $('#stats').hidden = !model.stat;
  if (model.stat) {
    const [title, count, total] = model.stat;
    $('#stats').innerHTML = `<div>${title}<b>${number(count)} / ${number(total)}</b></div><div class="meter"><div style="width:${count/total*100}%"></div></div>`;
  }
  $('#tip').textContent = model.tip;
  $('#recipe').hidden = !model.recipe;
  $('#recipe code').textContent = model.recipe || '';
  if (current === 0) {
    $('#actions').innerHTML = `<button class="try">${icon(widen ? 'replay' : 'play')}${model.action}</button>
      <select aria-label="${t('舍入模式', 'Rounding mode')}">${Object.entries(modes).map(([key, name]) => `<option value="${key}" ${key === mode ? 'selected':''}>${key} · ${name}</option>`).join('')}</select>`;
  } else {
    $('#actions').innerHTML = `<button class="text-button snippet">${icon('code')}${model.action}${icon('right')}</button>`;
  }
}

function move(step) {
  const size = cases[current].size;
  choice = (choice + size + step) % size;
  render();
}
$('#prev').onclick = () => move(-1);
$('#next').onclick = () => move(1);
$('#actions').onclick = e => {
  if (e.target.closest('.snippet')) {
    const {code, path, lines} = archive.snippets[cases[current].id];
    const model = getCase();
    show(model.action.replace(/^(查看|View )/, ''), `<p>${model.tip}</p>
      <div class="snippet-bar">${link(repo + path + lines, path)}<button class="text-button" id="copy-source">${icon('copy')}${t('复制片段', 'Copy snippet')}</button></div>
      <pre tabindex="0"><code>${escapeText(code)}</code></pre><p>${model.extra}</p>`);
    $('#copy-source').onclick = () => copyCode($('dialog code'), $('#copy-source'));
  } else if (e.target.closest('.try')) {
    widen = !widen;
    render();
    $('.try').focus({preventScroll:true});
    if ($('.board').getBoundingClientRect().top < 0) $('.board').scrollIntoView({block:'center'});
  }
};
$('#actions').onchange = e => {
  mode = e.target.value;
  render();
  $('#actions select').focus({preventScroll:true});
};
$('#copy').onclick = () => copyCode($('#recipe code'), $('#copy'));
async function copyCode(el, button) {
  try {
    await navigator.clipboard.writeText(el.textContent);
  } catch {
    const range = new Range();
    range.selectNodeContents(el);
    getSelection().removeAllRanges();
    getSelection().addRange(range);
    if (!document.execCommand('copy')) return;
    getSelection().removeAllRanges();
  }
  if (button.dataset.copied) return;
  const previous = button.innerHTML;
  button.dataset.copied = 'true';
  button.innerHTML = icon('check') + (button.id === 'copy' ? '' : t('已复制', 'Copied'));
  setTimeout(() => {
    delete button.dataset.copied;
    button.innerHTML = previous;
  }, 1700);
}

const modal = $('dialog');
function show(title, body) {
  $('#modal-title').textContent = title;
  $('#modal-body').innerHTML = body;
  modal.showModal();
  modal.scrollTop = 0;
}
$('#close').onclick = () => modal.close();
modal.onclick = e => {
  if (e.target !== modal) return;
  const rect = modal.getBoundingClientRect();
  if (e.clientX < rect.left || e.clientX > rect.right || e.clientY < rect.top || e.clientY > rect.bottom) modal.close();
};
const machines = `<div class="machines">
  <div><b>NVIDIA GeForce RTX 5090</b><p>sm_120 · CUDA Toolkit 13.4.92<br>${t('驱动', 'Driver')} 615.71.09</p></div>
  <div><b>AMD Radeon AI PRO R9700</b><p>gfx1201 · HIP 7.16.26385<br>ROCm 10.1.0 · amdgpu 7.1.9.31600000</p></div>
</div>`;
$('#about').onclick = () => show(t('实测环境与数据范围', 'Test setup and coverage'), machines + `
  <h3>${t('怎样解读结果？', 'How should I read the results?')}</h3>
  <p>${t('页面回放仓库中两台设备的运行记录，没有实时调用你的 GPU。结果仅适用于记录的输入、设备和软件版本。运行差异也可能落在数值容差内。', 'This page replays archived runs on two GPUs. The observations apply to the recorded inputs, devices and software versions. Some numerical differences fall within tolerance.')}</p>
  <h3>${t('索引覆盖哪些接口？', 'What does the index cover?')}</h3>
  <p>${t('HIPIFY 10.1 的 9,795 条记录中，5,858 条给出 HIP 名称，546 条有双端运行证据。索引收录 260 条运行差异或文档发现。没在索引中找到的接口，不能据此判定行为一致。', 'Of the 9,795 HIPIFY 10.1 entries, 5,858 name a HIP counterpart and 546 have runs on both platforms. The index contains 260 runtime or documentation findings. An absent entry does not imply equivalent behavior.')}</p>
  <h3>${t('指南与复现', 'Guides and reproduction')}</h3>
  <div class="resources">
    ${local('ui/README.md', t('实验室使用说明与演示视频', 'Lab guide and demo video'))}
    ${local('blog.md', t('CUDA 与 HIP 的语义差异', 'CUDA and HIP semantics'))}
    ${local('porting/README.md', t('16 个移植案例与代码', '16 porting examples with code'))}
    ${local('full_audit/README.md', t('全目录对照与统计口径', 'Catalog coverage and counting rules'))}
    ${local('full_audit/REPRODUCE.md', t('复现实验', 'Reproduce the experiments'))}
    ${local('full_audit/all_entries.csv', t('全部 9,795 条记录（CSV）', 'All 9,795 entries (CSV)'))}
  </div>`);
$('#evidence').onclick = () => {
  const model = getCase();
  show(cases[current].name + t(' · 实验证据', ' · Evidence'),
    `<p>${model.extra}</p>${machines}<h3>${t('归档文件', 'Archived files')}</h3>
     <div class="resources">${model.files.map(file => local(file)).join('')}</div>
     ${model.row ? `<a class="secondary" href="#entry/${model.row}">${t('查阅对应条目', 'Open finding')} #${model.row} ${icon('arrow')}</a>` : ''}`);
};

// Findings retain both evidence categories, including overlapping entries.
// Build the localized download from the same records and original source links.
$('#download').onclick = e => {
  const fields = ['row','family','cuda','hip','primary','observation','contract_finding','porting'];
  const refs = ['evidence','cuda_source','hip_source','official_table'];
  const rows = archive.entries.map(r => [
    ...fields.map(key => r[key]),
    ...refs.map(key => r.refs.filter(([k]) => k === key).map(([,i]) => archive.sources[i]).join(';'))
  ]);
  const csv = [[...fields,...refs], ...rows].map(row =>
    row.map(v => '"' + v.replaceAll('"', '""') + '"').join(',')).join('\r\n');
  const url = URL.createObjectURL(new Blob(['\ufeff',csv], {type:'text/csv;charset=utf-8'}));
  e.currentTarget.href = url;
  e.currentTarget.download = t('findings.zh-CN.csv', 'findings.en.csv');
  setTimeout(() => URL.revokeObjectURL(url), 30000);
};
const isRuntime = r => r.primary === 'execution_difference';
const isDoc = r => Boolean(r.contract_finding);
const family = name => name.replace(/ API\*?$/, '');
for (const name of new Set(archive.entries.map(r => r.family))) $('#family').add(new Option(family(name), name));
let page = 1;
const pageSize = 12;
function renderList() {
  const needle = $('#search').value.trim().toLowerCase();
  const group = $('#family').value;
  const kind = $('#type').value;
  const rows = archive.entries.filter(r => (!group || group === r.family) &&
    (!kind || (kind === 'runtime' ? isRuntime(r) : kind === 'doc' ? isDoc(r) : isRuntime(r) && isDoc(r))) &&
    [r.row,r.cuda,r.hip,r.family,r.observation,r.contract_finding,r.porting].some(v => v.toLowerCase().includes(needle)));
  const count = Math.ceil(rows.length / pageSize);
  page = Math.min(Math.max(1,Math.floor(page)), Math.max(1,count));
  $('#matches').innerHTML = `${t(`找到 ${rows.length} 条记录`, `${rows.length} ${rows.length === 1 ? 'finding' : 'findings'}`)} ${needle || group || kind ? `<button class="text-button" id="clear">${t('清除筛选', 'Clear filters')}</button>`:''}`;
  $('#entries').innerHTML = rows.slice((page-1)*pageSize,page*pageSize).map(r =>
    `<a class="row" href="#entry/${r.row}">
       <div><div class="symbols"><code>${escapeText(r.cuda)}</code>${icon('arrow')}<code>${escapeText(r.hip)}</code></div>
       <p>${escapeText(r.observation || r.contract_finding)}</p></div>
       <div class="badges"><small>${family(r.family)}</small>${isRuntime(r)?`<span>${t('运行差异', 'Runtime')}</span>`:''}${isDoc(r)?`<span>${t('文档发现', 'Documentation')}</span>`:''}</div>${icon('right')}
    </a>`).join('') || `<p class="empty">${t('没有匹配的差异记录。可以缩短名称，或检查完整的', 'No matches. Search for a shorter name or check the full')} ${local('full_audit/all_entries.csv')}</p>`;
  $('#pagination').innerHTML = count > 1 ?
    `<button data-step="-1" ${page===1?'disabled':''}>${t('上一页', 'Previous')}</button>${page} / ${count}<button data-step="1" ${page===count?'disabled':''}>${t('下一页', 'Next')}</button>` : '';
}
$('#matches').onclick = e => {
  if (e.target.id === 'clear') {
    for (const el of all('.filterbar input, .filterbar select')) el.value = '';
    page = 1;
    renderList();
  }
};
$('.filterbar').oninput = () => { page = 1; renderList(); };
$('#pagination').onclick = e => {
  if (e.target.dataset.step) {
    page += Number(e.target.dataset.step);
    renderList();
    $('#matches').scrollIntoView();
  }
};
function openEntry(entry) {
  const labels = {cuda_source:t('CUDA 文档', 'CUDA documentation'),hip_source:t('HIP 文档', 'HIP documentation'),official_table:t('HIPIFY 映射表', 'HIPIFY mapping')};
  const resources = entry.refs.filter(([,i],n,refs) => refs.findIndex(ref => ref[1] === i) === n).map(([key,i]) => {
    const url = archive.sources[i];
    return key === 'evidence' ? local(url.startsWith('../') ? url.slice(3) : 'full_audit/'+url) : link(url,url.includes('/HIPIFY/') ? labels.official_table : labels[key]);
  });
  const demo = {4224:'round',4223:'round/rd',4225:'round/ru',4043:'warp',49:'stream',87:'shared',9052:'random'}[entry.row];
  show(family(entry.family) + ' · #' + entry.row, `
    <div class="pair"><code>${escapeText(entry.cuda)}</code>${icon('arrow')}<code>${escapeText(entry.hip)}</code></div>
    ${entry.observation ? `<h3>${t('运行观察', 'Observed behavior')}</h3><p>` + escapeText(entry.observation) + '</p>' : ''}
    ${isDoc(entry) ? `<h3>${t('文档与契约', 'Documented behavior')}</h3><p>` + escapeText(entry.contract_finding) + '</p>' : ''}
    <h3>${t('移植建议', 'Porting advice')}</h3><p>${escapeText(entry.porting)}</p>
    <div class="resources">${resources.join('')}</div>
    ${demo ? `<a href="#${demo}" class="primary">${icon('flask')}${t('打开交互实验', 'Open experiment')}</a>` : ''}`);
}
modal.addEventListener('close', () => {
  if (!modal.open && location.hash.startsWith('#entry/')) history.replaceState(null, '', '#index');
});

// The player and interactive view share the board. Keep the reader's controls intact on exit.
const player = $('#player');
let position = 0, frame = 0, cue = -1;
function seek(seconds) {
  position = Math.min(60, Math.max(0,seconds));
  $('#seek').value = position;
  $('#time').textContent = (position >= 60 ? '01:00' : '00:' + String(Math.floor(position)).padStart(2,'0')) + ' / 01:00';
  player.style.setProperty('--progress', position/60*100 + '%');
  const index = cues.findLastIndex(c => position >= c[0]);
  if (index === cue) return;
  cue = index;
  const [,chapter,i,alt,title,subtitle] = cues[cue];
  const item = cases[chapter];
  drawBoard(item.read(i,'rn',alt));
  if (cue === 0) {
    all('.results strong').forEach(el => el.textContent = '?');
    $('#verdict').innerHTML = t('同一输入', 'Same input');
  }
  $('#show-head small').textContent = '0' + (chapter+1) + ' / 05　' + item.name;
  $('#caption').innerHTML = `<h2>${title}</h2><p>${subtitle}</p>`;
  player.classList.toggle('closing', position >= cues.at(-1)[0]);
}
function playback(active) {
  cancelAnimationFrame(frame);
  frame = 0;
  player.classList.toggle('paused', !active);
  if (position >= 60 && active) seek(0);
  $('#pause').innerHTML = icon(active ? 'pause' : position >= 60 ? 'replay' : 'play');
  $('#pause').setAttribute('aria-label', active ? t('暂停', 'Pause') : t('播放', 'Play'));
  if (!active) return;
  let last = performance.now();
  function tick(now) {
    seek(position + (now-last)/1000);
    last = now;
    if (position < 60) frame = requestAnimationFrame(tick);
    else playback(false);
  }
  frame = requestAnimationFrame(tick);
}
function startShow() {
  player.hidden = false;
  $('main').inert = $('.mast').inert = true;
  $('#stage').append($('.board'));
  cue = -1;
  seek(0);
  playback(true);
  $('#pause').focus({preventScroll:true});
}
function stopShow() {
  playback(false);
  if (document.fullscreenElement) document.exitFullscreen();
  player.hidden = true;
  player.classList.remove('closing');
  $('main').inert = $('.mast').inert = false;
  $('#chapters').after($('.board'));
  render();
  $('#play').focus({preventScroll:true});
}
$('#play').onclick = startShow;
$('#pause').onclick = () => playback(!frame);
$('#exit').onclick = stopShow;
$('#seek').oninput = e => {
  seek(Number(e.target.value));
  if (!frame || position === 60) playback(false);
};
$('#expand').hidden = !document.fullscreenEnabled;
$('#expand').onclick = () => document.fullscreenElement ? document.exitFullscreen() : player.requestFullscreen();
document.addEventListener('visibilitychange', () => {
  if (document.hidden && !player.hidden) playback(false);
});
document.addEventListener('keydown', e => {
  if (modal.open || e.altKey || e.metaKey || e.ctrlKey) return;
  if (!player.hidden) {
    if (e.key === 'Escape') stopShow();
    if (e.key === ' ' && !['exit','expand'].includes(e.target.id)) {
      e.preventDefault();
      playback(!frame);
    }
    if (e.key === 'ArrowLeft' || e.key === 'ArrowRight') {
      e.preventDefault();
      seek(position + (e.key === 'ArrowLeft' ? -5 : 5));
    }
  } else if (!$('#lab-page').hidden && e.target.tagName !== 'SELECT') {
    if (e.key === 'ArrowLeft') move(-1);
    if (e.key === 'ArrowRight') move(1);
  }
});

function route() {
  const [name, arg] = location.hash.slice(1).split('/');
  const list = name === 'index' || name === 'entry';
  const wasList = !$('#index-page').hidden;
  if (!player.hidden) stopShow();
  if (modal.open) modal.close();
  $('#lab-page').hidden = list;
  $('#index-page').hidden = !list;
  $('#lab-nav').setAttribute('aria-current',list ? 'false' : 'page');
  $('#index-nav').setAttribute('aria-current',list ? 'page' : 'false');
  if (list !== wasList) window.scrollTo(0,0);
  if (list) {
    if (!wasList) renderList();
    const entry = archive.entries.find(r => r.row === arg);
    if (name === 'entry' && entry) openEntry(entry);
  } else {
    current = Math.max(0,cases.findIndex(c => c.id === name));
    choice = cases[current].start;
    mode = Object.hasOwn(modes, arg) ? arg : 'rn';
    widen = false;
    render();
  }
}
// Pass the current view through the URL so switching languages works offline too.
const language = $('#language');
const otherPage = new URL(language.href);
function languageLink() {
  const dest = new URL(otherPage);
  if ($('#lab-page').hidden) {
    dest.hash = location.hash;
    for (const key of ['search','family','type']) {
      if ($('#'+key).value) dest.searchParams.set(key, $('#'+key).value);
    }
    if (page > 1) dest.searchParams.set('page', page);
  } else {
    dest.hash = cases[current].id + (mode === 'rn' ? '' : '/' + mode);
    if (choice !== cases[current].start) dest.searchParams.set('sample', choice);
    if (widen) dest.searchParams.set('widen', '1');
  }
  language.href = dest;
}
function restoreView() {
  const params = new URLSearchParams(location.search);
  if ($('#lab-page').hidden) {
    for (const key of ['search','family','type']) {
      if (params.has(key)) $('#'+key).value = params.get(key);
    }
    page = Number(params.get('page')) || 1;
    renderList();
  } else {
    const sample = Number(params.get('sample'));
    if (params.has('sample') && Number.isInteger(sample) && sample >= 0 && sample < cases[current].size) choice = sample;
    widen = current === 0 && params.get('widen') === '1';
    render();
  }
  if (params.size) {
    const clean = new URL(location.href);
    clean.search = '';
    history.replaceState(null, '', clean);
  }
}
window.addEventListener('hashchange', () => { route(); languageLink(); });
for (const event of ['click','focus','pointerenter']) language.addEventListener(event, languageLink);
route();
if (location.search) restoreView();
languageLink();
