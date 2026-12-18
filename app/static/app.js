// UNICANCER AI front end (no build step). Talks to app/server.py.
const $ = s => document.querySelector(s);
const esc = s => String(s ?? '').replace(/[&<>"]/g, c => ({'&':'&amp;','<':'&lt;','>':'&gt;','"':'&quot;'}[c]));
const pct = (p, d=1) => (100*p).toFixed(d) + '%';
const fmtP = p => p < 0.001 ? (p*1000).toFixed(2) + ' per 1,000' : p < 0.1 ? pct(p, 2) : pct(p, 1);
let INFO = null, RNA = [], USC = [], RISK_SCHEMA = null;

async function api(url, opt) {
  const r = await fetch(url, opt);
  if (!r.ok) { let m = r.statusText; try { m = (await r.json()).detail || m; } catch(e) {} throw new Error(m); }
  return (r.headers.get('content-type') || '').includes('json') ? r.json() : r.text();
}
const post = (url, body) => api(url, {method:'POST', headers:{'content-type':'application/json'}, body: JSON.stringify(body)});

// ---------- navigation
const LOADERS = {};
document.querySelectorAll('#nav button').forEach(b => b.onclick = () => show(b.dataset.tab));
function show(tab) {
  document.querySelectorAll('#nav button').forEach(x => x.classList.toggle('on', x.dataset.tab === tab));
  document.querySelectorAll('main > section').forEach(s => s.classList.toggle('hidden', s.id !== 'tab-' + tab));
  if (LOADERS[tab] && !LOADERS[tab].done) { LOADERS[tab].done = true; LOADERS[tab](); }
}

// ---------- markdown (headings, tables, lists, paragraphs)
function md(text) {
  const inline = s => esc(s).replace(/`([^`]+)`/g, '<code>$1</code>').replace(/\*\*([^*]+)\*\*/g, '<b>$1</b>');
  const out = [], L = text.split(/\r?\n/);
  for (let i = 0; i < L.length; i++) {
    const l = L[i];
    if (/^\s*\|/.test(l)) {
      const rows = []; while (i < L.length && /^\s*\|/.test(L[i])) rows.push(L[i++]); i--;
      const cells = r => r.trim().replace(/^\||\|$/g, '').split('|').map(c => c.trim());
      const body = rows.filter(r => !/^\s*\|[\s\-:|]+\|\s*$/.test(r));
      out.push('<table>' + body.map((r, k) => '<tr>' + cells(r).map(c => k ? `<td>${inline(c)}</td>` : `<th>${inline(c)}</th>`).join('') + '</tr>').join('') + '</table>');
    } else if (/^#{1,4}\s/.test(l)) { const n = Math.min(l.match(/^#+/)[0].length + 1, 4); out.push(`<h${n}>${inline(l.replace(/^#+\s*/, ''))}</h${n}>`); }
    else if (/^\s*[-*]\s/.test(l)) out.push(`<li>${inline(l.replace(/^\s*[-*]\s/, ''))}</li>`);
    else if (l.trim()) out.push(`<p>${inline(l)}</p>`);
  }
  return out.join('\n');
}

// ---------- shared bits
const meter = p => `<div class="meter"><div class="pin" style="left:calc(${(100*p).toFixed(2)}% - 2px)"></div><span class="half">0.5</span></div>`;
function evidenceLine(ev) {
  if (!ev) return '<p class="muted">No likelihood-ratio calibration for this module yet.</p>';
  const dir = ev.log10_lr >= 0 ? 'raises' : 'lowers';
  return `<p class="muted">As evidence for a person: likelihood ratio <b>${ev.lr.toFixed(2)}</b> (it ${dir} the odds of cancer ${ev.lr >= 1 ? ev.lr.toFixed(1) + '-fold' : (1/ev.lr).toFixed(1) + '-fold down'})${ev.capped ? ', capped at what its validation data can support' : ''}.
    Calibrated on ${esc(ev.validated_on)}.</p>`;
}
const cav = list => `<ul class="cav">${list.map(c => `<li>${esc(c)}</li>`).join('')}</ul>`;

// =============== OVERVIEW
function stageCard(t, status, tagcls, q, how, num) {
  return `<div class="stage"><h4>${t}</h4><span class="tag ${tagcls}">${status}</span><p><b>Question:</b> ${q}</p><p><b>Data:</b> ${how}</p><p>${num}</p></div>`;
}
function renderOverview() {
  const m = INFO.modules, ev = m.tissue_rna.evidence.external_gse58135, cal = INFO.calibration;
  const usExt = cal.ultrasound ? `External: ${cal.ultrasound.n_pos} cancer / ${cal.ultrasound.n_neg} benign patients` : 'External test pending';
  $('#tab-overview').innerHTML = `
  <div class="card"><h2>One person, several kinds of evidence</h2>
    <p>UNICANCER AI estimates how likely it is that a woman has breast cancer by combining evidence the way a clinician combines test results.
    It starts from her <b>pre-test probability</b> (risk factors), then each test result multiplies the odds by its <b>likelihood ratio</b>.
    Every module was trained and tested separately, on public data it never saw during training, and every module explains itself.</p>
    <div class="pipeline">
      ${stageCard('1 · Risk factors', 'validated, modest', 'ok', 'How common is cancer in women like her?', 'BCSC, 2.39 M screening mammograms', `Held-out AUC ${m.risk.test_auc}; well calibrated. Sets the starting probability.`)}
      ${stageCard('2 · Blood (serum miRNA)', 'not used: no signal', 'no', 'Does her blood carry a cancer signal?', '3 public cohorts, 20,000+ sera', 'Published near-perfect results came from sample-collection differences. In a clean prospective study: no signal beyond age.')}
      ${stageCard('3 · Breast ultrasound', cal.ultrasound ? 'validated externally' : 'internal only', cal.ultrasound ? 'ok' : 'weak', 'Is this lesion malignant?', 'BUSI (Egypt) → tested in Poland and Brazil', usExt + '. Heat map shows where the model looked.')}
      ${stageCard('4 · Biopsy tissue RNA', 'validated externally', 'ok', 'Is this tissue tumor?', 'TCGA → tested on GSE58135 + GTEx', `External AUC ${ev.auc_tumor_vs_adjacent}; tumors ${ev.tumors_called_cancer}, healthy ${ev.healthy_called_cancer}. Gene-level explanation.`)}
      ${stageCard('5 · Lymph-node slides', m.slides.available ? 'validated across hospitals' : 'pending', m.slides.available ? 'ok' : 'weak', 'Has the cancer spread to a node?', 'CAMELYON17, 5 hospitals, leave-one-hospital-out', 'Staging after diagnosis; attention shows the suspicious regions.')}
    </div></div>
  <div class="two">
    <div class="card"><h2>How the evidence is combined</h2>
      <p class="muted">posterior odds = pre-test odds × LR<sub>ultrasound</sub> × LR<sub>tissue</sub> × …</p>
      <p>Each likelihood ratio is estimated from that module's external test results and capped at what its test set can support.
      Combining them assumes the tests' errors are independent given the true status. No public dataset measures all of them on the same women, so this assumption cannot be tested here; the work-up page says so every time.</p>
      <button class="btn" onclick="show('workup')">Try a person work-up</button></div>
    <div class="card"><h2>What this system does not do</h2>
      <ul class="cav">
        <li>It does not diagnose. It summarises evidence from models that were each tested on a few thousand public samples.</li>
        <li>It has no validated blood test and no mammography module (no openly downloadable mammography set with healthy women and an external test was usable).</li>
        <li>Histology patch detectors trained in one lab failed in other labs (AUC ≈ 0.5), so they are not offered.</li>
        <li>The ultrasound and RNA demo cases come from different people; combining them in the work-up only illustrates the arithmetic.</li>
      </ul></div>
  </div>`;
}

// =============== WORK-UP (fusion)
function riskForm(prefix) {
  return `<div class="formgrid">` + RISK_SCHEMA.map(f => `<label>${esc(f.name)}
    <select data-f="${f.field}" class="${prefix}">${f.options.map(o => `<option value="${o.code}" ${o.label === 'unknown' || o.label.startsWith('unknown') ? 'selected' : ''}>${esc(o.label)}</option>`).join('')}</select></label>`).join('') + `</div>`;
}
const readRisk = cls => Object.fromEntries([...document.querySelectorAll('select.' + cls)].map(s => [s.dataset.f, +s.value]));

function renderWorkup() {
  const usOpts = USC.map(c => `<option value="${esc(c.id)}">${esc(c.id)} · ${esc(c.dataset)}</option>`).join('');
  const rnaOpts = RNA.map(c => `<option value="${esc(c.id)}">${esc(c.id)} · ${esc(c.source)}</option>`).join('');
  $('#tab-workup').innerHTML = `
  <div class="grid">
    <div>
      <div class="card"><h2>1 · Starting probability</h2>
        <label><input type="radio" name="pre" value="risk" checked> From risk factors</label><br>
        <label><input type="radio" name="pre" value="preset"> A setting: <select id="w-preset">${Object.entries(INFO.pretest_presets).map(([k, v]) => `<option value="${k}">${esc(v[1])} (${pct(v[0], 1)})</option>`).join('')}</select></label>
        <div id="w-riskform" style="margin-top:10px">${riskForm('wr')}</div>
        <p class="muted">Age group 40-44 and unknown answers are fine; unknown is a separate level in the model.</p></div>
      <div class="card"><h2>2 · Breast ultrasound <span class="tag">optional</span></h2>
        <select id="w-us" style="width:100%"><option value="">— none —</option>${usOpts}</select>
        <p class="muted">or upload an image: <input type="file" id="w-usfile" accept="image/*"></p><div id="w-usprev"></div></div>
      <div class="card"><h2>3 · Biopsy tissue RNA <span class="tag">optional</span></h2>
        <select id="w-rna" style="width:100%"><option value="">— none —</option>${rnaOpts}</select>
        <p class="muted">Demo cases are external tissue samples (GSE58135, GTEx).</p></div>
      <button class="btn" id="w-go" style="width:100%">Combine the evidence</button>
    </div>
    <div id="w-out"><div class="card muted">Choose a starting probability and any test results, then press <b>Combine the evidence</b>.</div></div>
  </div>`;
  document.querySelectorAll('input[name=pre]').forEach(r => r.onchange = () => $('#w-riskform').classList.toggle('hidden', r.value !== 'risk' || !r.checked));
  let usUploadP = null;
  $('#w-usfile').onchange = async e => {
    const f = e.target.files[0]; if (!f) return;
    $('#w-usprev').innerHTML = '<p class="muted">Scoring image…</p>';
    try {
      const r = await post('/api/us/predict', { image: await fileToDataURL(f) });
      usUploadP = r.p; $('#w-us').value = '';
      $('#w-usprev').innerHTML = `<img class="us" src="${r.explanation.heatmap}"><p class="muted">Malignancy score ${pct(r.p)}.</p>`;
    } catch (err) { $('#w-usprev').innerHTML = `<p class="err">${esc(err.message)}</p>`; }
  };
  $('#w-us').onchange = () => { usUploadP = null; $('#w-usprev').innerHTML = ''; };
  $('#w-go').onclick = async () => {
    const body = {};
    if (document.querySelector('input[name=pre]:checked').value === 'risk') body.risk_answers = readRisk('wr');
    else body.pretest = INFO.pretest_presets[$('#w-preset').value][0];
    if ($('#w-us').value) body.ultrasound_case = $('#w-us').value; else if (usUploadP !== null) body.ultrasound_p = usUploadP;
    if ($('#w-rna').value) body.rna_case = $('#w-rna').value;
    $('#w-out').innerHTML = '<div class="card muted">Combining…</div>';
    try { renderFusion(await post('/api/fusion', body), body); } catch (err) { $('#w-out').innerHTML = `<div class="card err">${esc(err.message)}</div>`; }
  };
}
function fileToDataURL(f) { return new Promise((res, rej) => { const r = new FileReader(); r.onload = () => res(r.result); r.onerror = rej; r.readAsDataURL(f); }); }

function renderFusion(o, body) {
  const LO = -4, HI = 3, x = lo => Math.max(0, Math.min(100, (lo - LO) / (HI - LO) * 100));
  const ticks = [0.0001, 0.001, 0.01, 0.1, 0.5, 0.9, 0.99].map(p => ({p, lo: Math.log10(p / (1 - p))}));
  let prev = null;
  const rows = o.waterfall.map((s, i) => {
    const cur = s.log10_odds;
    let seg = '';
    if (prev !== null) {
      const a = x(Math.min(prev, cur)), b = x(Math.max(prev, cur));
      seg = `<div class="wf-seg" style="left:${a}%;width:${Math.max(b - a, 0.6)}%;background:${cur >= prev ? 'var(--tumor)' : 'var(--normal)'}"></div>`;
    }
    prev = cur;
    const lbl = i === 0 ? `${esc(s.step)} <span class="muted">(${esc(o.pretest_source)})</span>` : `${esc(s.step)} <span class="muted">LR ${s.lr.toFixed(2)}${s.capped ? ', capped' : ''}</span>`;
    return `<div class="wf-row"><div>${lbl}</div><div class="wf-track"><div class="wf-mid" style="left:${x(0)}%"></div>${seg}<div class="wf-dot" style="left:calc(${x(cur)}% - 2px)"></div></div><div><b>${fmtP(s.prob)}</b></div></div>`;
  }).join('');
  const axis = `<div class="wf-row" style="border:0"><div></div><div style="position:relative;height:16px;font-size:11px;color:var(--muted)">${ticks.map(t => `<span style="position:absolute;left:${x(t.lo)}%;transform:translateX(-50%)">${t.p < 0.01 ? (t.p*100) + '%' : pct(t.p, 0)}</span>`).join('')}</div><div></div></div>`;
  const evs = o.evidence.map(e => `<tr><td>${esc(e.title)}</td><td>${pct(e.score)}</td><td>${e.lr.toFixed(2)}${e.capped ? ' (capped)' : ''}</td><td class="muted">${esc(e.validated_on)}</td></tr>`).join('');
  $('#w-out').innerHTML = `
  <div class="card"><div class="verdict"><div><div class="muted">Estimated probability of breast cancer</div><div class="post">${fmtP(o.posterior)}</div></div>
    <div><div class="muted">${esc(o.verdict)}</div><div class="muted">Started at ${fmtP(o.pretest)}</div></div></div>
    ${(o.notes || []).map(n => `<p class="err">${esc(n)}</p>`).join('')}</div>
  <div class="card"><h2>Why: how each result moved the probability</h2>
    <p class="muted">Each bar is one test result on a log-odds scale: red pushes toward cancer, blue away. The dot is the running probability.</p>
    <div class="wf">${rows}${axis}</div></div>
  ${evs ? `<div class="card"><h2>The evidence used</h2><table><tr><th>Test</th><th>Model score</th><th>Likelihood ratio</th><th>Validated on</th></tr>${evs}</table>
    <p class="muted">Open the Ultrasound or Tissue RNA tab to see each model's own explanation (heat map, gene contributions) for these cases.</p></div>` : ''}
  <div class="card"><h2>Assumptions and limits</h2>${cav([o.assumption,
    'Likelihood ratios come from external test sets of a few hundred people each; they are estimates with uncertainty.',
    'The risk model is from US screening data; the tests were validated in Egypt, Poland, Brazil and the USA/Europe.',
    'Research prototype, not a diagnosis.'])}</div>`;
}

// =============== ULTRASOUND
function renderUS() {
  $('#tab-us').innerHTML = `
  <div class="grid">
    <div class="card"><h2>External ultrasound cases</h2>
      <p class="muted">Images from hospitals in Poland (BrEaST) and Brazil (BUS-BRA). The model was trained only on BUSI (Egypt) and never saw these.</p>
      <div class="list" id="us-list"></div>
      <h3>Or score your own image</h3><div class="drop" id="us-drop">Drop a breast ultrasound image or <input type="file" id="us-file" accept="image/*"></div></div>
    <div id="us-view"><div class="card muted">Pick a case on the left.</div></div>
  </div>`;
  $('#us-list').innerHTML = USC.length ? USC.map(c => `<div class="row" data-id="${esc(c.id)}"><span class="id">${esc(c.id)}</span><span class="tag">${esc(c.dataset.split(' ')[0])}</span></div>`).join('')
    : '<p class="muted" style="padding:10px">No demo images yet.</p>';
  document.querySelectorAll('#us-list .row').forEach(r => r.onclick = () => openUS(r.dataset.id, r));
  const go = async f => {
    $('#us-view').innerHTML = '<div class="card muted">Scoring…</div>';
    try { const r = await post('/api/us/predict', { image: await fileToDataURL(f) }); $('#us-view').innerHTML = usResult(r, `<p class="muted">Your image: ${esc(f.name)}</p>`); }
    catch (e) { $('#us-view').innerHTML = `<div class="card err">${esc(e.message)}</div>`; }
  };
  $('#us-file').onchange = e => e.target.files[0] && go(e.target.files[0]);
  const d = $('#us-drop'); d.ondragover = e => { e.preventDefault(); d.classList.add('over'); }; d.ondragleave = () => d.classList.remove('over');
  d.ondrop = e => { e.preventDefault(); d.classList.remove('over'); e.dataTransfer.files[0] && go(e.dataTransfer.files[0]); };
}
function usResult(r, head) {
  const mal = r.p >= 0.5;
  return `<div class="card">${head}<div class="verdict"><div><div class="muted">Model call</div>
      <div class="call" style="color:${mal ? 'var(--tumor)' : 'var(--normal)'}">${mal ? 'Looks malignant' : 'Does not look malignant'}</div></div>
      <div><div class="muted">Malignancy score ${pct(r.p)}</div>${meter(r.p)}</div></div>${evidenceLine(r.evidence)}<div id="us-truth"></div></div>
    <div class="card"><h2>Why: where the model looked</h2><img class="us" src="${r.explanation.heatmap}">
      <p class="muted">${esc(r.explanation.method)}.</p></div>
    <div class="card"><h2>Limits</h2>${cav(r.caveats)}</div>`;
}
async function openUS(id, el) {
  document.querySelectorAll('#us-list .row').forEach(r => r.classList.toggle('sel', r === el));
  $('#us-view').innerHTML = '<div class="card muted">Scoring (the first image loads the network, ~10 s)…</div>';
  try {
    const d = await api('/api/us/cases/' + encodeURIComponent(id)), r = d.result;
    $('#us-view').innerHTML = usResult(r, `<p class="muted">Case <b>${esc(id)}</b> · ${esc(d.case.dataset)}</p>`);
    $('#us-truth').innerHTML = `<button class="btn ghost small" id="us-rev">Reveal biopsy / reference label</button><div id="us-t" class="truth hidden">
      True label: <b>${esc(r.truth.label)}</b>. ${(r.p >= .5) === r.truth.is_malignant ? '<span class="right">The model was right.</span>' : '<span class="wrong">The model was wrong on this case.</span>'}</div>`;
    $('#us-rev').onclick = () => { $('#us-t').classList.remove('hidden'); $('#us-rev').remove(); };
  } catch (e) { $('#us-view').innerHTML = `<div class="card err">${esc(e.message)}</div>`; }
}

// =============== TISSUE RNA (detection module)
function rnaResult(pred, extra='') {
  const p = pred.probs[1], ex = pred.explanation, tumor = p >= ex.threshold;
  const maxAbs = Math.max(...ex.toward_tumor.map(r => Math.abs(r.contribution)), ...ex.toward_normal.map(r => Math.abs(r.contribution)));
  const tbl = (rows, color) => `<table><tr><th>Gene</th><th>log2 TPM</th><th>Push</th></tr>` + rows.map(r =>
    `<tr title="${esc(r.ensembl)} · ${esc(r.direction_in_model)}"><td>${esc(r.gene)}</td><td>${r.log2_tpm}</td>
     <td><span class="bar" style="width:${Math.max(2, 110*Math.abs(r.contribution)/maxAbs)}px;background:${color}"></span> ${r.contribution.toFixed(2)}</td></tr>`).join('') + `</table>`;
  const inp = ex.input && ex.input.genes_given ? `<p class="muted">Genes received ${ex.input.genes_given}, matched ${ex.input.genes_matched}
      (${pct(ex.input.coverage_model_genes)} of the model's genes; ${ex.input.imputed_model_genes} filled with the training median).</p>` : '';
  return `<div class="card"><div class="verdict">
      <div><div class="muted">Model call</div><div class="call" style="color:${tumor ? 'var(--tumor)' : 'var(--normal)'}">${tumor ? 'Looks like tumor tissue' : 'Looks like normal tissue'}</div></div>
      <div><div class="muted">Tumor-tissue score ${pct(p)}</div>${meter(p)}</div></div>${extra}${inp}</div>
  <div class="card"><h2>Why: the genes that moved this sample's score</h2>
    <p class="muted">${esc(ex.method)}. Hover a gene for its Ensembl ID.</p>
    <div class="contrib"><div><h3 style="color:var(--tumor)">Toward tumor</h3>${tbl(ex.toward_tumor, 'var(--tumor)')}</div>
      <div><h3 style="color:var(--normal)">Toward normal</h3>${tbl(ex.toward_normal, 'var(--normal)')}</div></div></div>
  <div class="card"><h2>Limits</h2>${cav(pred.caveats)}<p class="muted">Model ${esc(pred.model_version)}</p></div>`;
}
function renderRNA() {
  $('#tab-rna').innerHTML = `<div class="grid">
    <div class="card"><h2>Held-out tissue samples</h2><p class="muted">Another lab (GSE58135) and healthy GTEx donors; never used in training.</p>
      <select id="r-src" style="width:100%;margin-bottom:6px"><option value="">All sources</option></select><div class="list" id="r-list"></div>
      <h3>Score your own TPM table</h3><input type="file" id="r-file" accept=".csv,.tsv,.txt">
      <p class="muted"><a href="/api/sample-upload" download="example_tpm.tsv">Example file</a> · gene column + TPM column(s). <span id="r-cols"></span></p></div>
    <div id="r-view"><div class="card muted">Pick a sample on the left.</div></div></div>`;
  [...new Set(RNA.map(c => c.source))].forEach(s => $('#r-src').insertAdjacentHTML('beforeend', `<option>${esc(s)}</option>`));
  const draw = () => {
    const src = $('#r-src').value, shown = RNA.filter(c => !src || c.source === src);
    $('#r-list').innerHTML = shown.map(c => `<div class="row" data-id="${esc(c.id)}"><span class="id">${esc(c.id)}</span><span class="tag">${c.source.startsWith('GTEx') ? 'GTEx' : 'GSE58135'}</span></div>`).join('');
    document.querySelectorAll('#r-list .row').forEach(r => r.onclick = () => openRNA(r.dataset.id, r));
  };
  $('#r-src').onchange = draw; draw();
  $('#r-file').onchange = async e => {
    const f = e.target.files[0]; if (!f) return;
    const lines = (await f.text()).split(/\r?\n/).filter(l => l.trim());
    const sep = (lines[0].match(/\t/g) || []).length >= (lines[0].match(/,/g) || []).length ? '\t' : ',';
    const rows = lines.map(l => l.split(sep).map(x => x.trim().replace(/^"|"$/g, ''))), head = rows.shift();
    const num = head.map((h, j) => j).filter(j => j > 0 && rows.slice(0, 50).every(r => r[j] !== undefined && r[j] !== '' && !isNaN(+r[j])));
    if (!num.length) { $('#r-view').innerHTML = '<div class="card err">No numeric column found after the gene column.</div>'; return; }
    const score = async j => {
      const genes = {}; rows.forEach(r => { if (r[0] && r[j] !== undefined && r[j] !== '') genes[r[0]] = +r[j]; });
      $('#r-view').innerHTML = '<div class="card muted">Scoring…</div>';
      try { const res = await post('/api/predict', { sample_name: head[j], genes }); $('#r-view').innerHTML = rnaResult(res.predictions[0], `<p class="muted">Sample <b>${esc(head[j])}</b></p>`); }
      catch (err) { $('#r-view').innerHTML = `<div class="card err">${esc(err.message)}</div>`; }
    };
    if (num.length === 1) score(num[0]);
    else { $('#r-cols').innerHTML = `Column: <select id="r-col">${num.map(j => `<option value="${j}">${esc(head[j])}</option>`).join('')}</select> <button class="btn small" id="r-go">Score</button>`;
           $('#r-go').onclick = () => score(+$('#r-col').value); }
  };
}
async function openRNA(id, el) {
  document.querySelectorAll('#r-list .row').forEach(r => r.classList.toggle('sel', r === el));
  $('#r-view').innerHTML = '<div class="card muted">Scoring…</div>';
  try {
    const d = await api('/api/cases/' + encodeURIComponent(id)), pred = d.result.predictions[0], t = d.result.truth, called = pred.probs[1] >= pred.explanation.threshold;
    const head = `<p class="muted" style="margin-top:12px">Sample <b>${esc(id)}</b> · ${esc(d.case.source)}</p><button class="btn ghost small" id="r-rev">Reveal true label</button>
      <div class="truth hidden" id="r-t">True label: <b>${esc(t.desc)}</b>. ${called === t.is_tumor ? '<span class="right">The model was right.</span>' : '<span class="wrong">The model was wrong on this case.</span>'}
      ${!t.is_tumor && t.group.startsWith('adjacent') ? '<span class="muted"> Normal tissue taken beside a tumor can carry tumor-like signals; most errors happen here.</span>' : ''}</div>`;
    $('#r-view').innerHTML = rnaResult(pred, head);
    $('#r-rev').onclick = () => { $('#r-t').classList.remove('hidden'); $('#r-rev').remove(); };
  } catch (e) { $('#r-view').innerHTML = `<div class="card err">${esc(e.message)}</div>`; }
}

// =============== LYMPH NODES
async function renderNodes() {
  if (!INFO.modules.slides.available) { $('#tab-nodes').innerHTML = '<div class="card muted">The lymph-node slide module is still being built.</div>'; return; }
  const S = await api('/api/slides');
  const hosp = [...new Set(S.slides.map(s => s.center))].sort();
  $('#tab-nodes').innerHTML = `<div class="card"><h2>Has the cancer spread to a lymph node?</h2>
    <p>${esc(S.description)}</p><div class="stats">${S.summary.map(r => `<div class="stat"><span class="muted">${esc(r.name)}</span><b>${esc(r.value)}</b><span class="muted">${esc(r.note || '')}</span></div>`).join('')}</div></div>
    <div class="card"><h2>Every slide, scored by a model that never saw its hospital</h2>
      <p class="muted">Hospital: <select id="n-h"><option value="">all</option>${hosp.map(h => `<option>${h}</option>`).join('')}</select>
      <label><input type="checkbox" id="n-rev"> reveal true labels</label></p><div id="n-tab"></div></div>
    <div class="card"><h2>Limits</h2>${cav(S.caveats)}</div>`;
  const draw = () => {
    const h = $('#n-h').value, rev = $('#n-rev').checked;
    const rows = S.slides.filter(s => !h || String(s.center) === h).sort((a, b) => b.score - a.score);
    $('#n-tab').innerHTML = `<table><tr><th>Slide</th><th>Hospital</th><th>Metastasis score</th><th>Model call</th>${rev ? '<th>True label</th>' : ''}</tr>` + rows.map(s => {
      const pos = s.score >= 0.5, truth = ['micro', 'macro'].includes(s.label);
      return `<tr><td>${esc(s.slide)}</td><td>${s.center}</td><td><span class="bar" style="width:${Math.max(2, 120*s.score)}px;background:${pos ? 'var(--tumor)' : 'var(--normal)'}"></span> ${pct(s.score)}</td>
        <td>${pos ? 'metastasis' : 'no metastasis'}</td>${rev ? `<td>${esc(s.label)} ${s.label === 'itc' ? '' : (pos === truth ? '<span class="right">✓</span>' : '<span class="wrong">✗</span>')}</td>` : ''}</tr>`; }).join('') + '</table>';
  };
  $('#n-h').onchange = draw; $('#n-rev').onchange = draw; draw();
}

// =============== BLOOD (negative result)
function renderBlood() {
  $('#tab-blood').innerHTML = `<div class="card"><h2>Blood test: why there is none</h2>
    <p>A blood test would be the ideal first step: cheap and painless. Published serum-microRNA studies report near-perfect breast cancer detection
    (for example AUC 0.97 in a 4,113-person Japanese study). We re-analysed the public data before building on it.</p>
    <div class="stats">
      <div class="stat"><span class="muted">GSE73002, as published</span><b>AUC 1.000</b><span class="muted">cancer vs non-cancer, our CV</span></div>
      <div class="stat"><span class="muted">Hospital non-cancer patients called "cancer"</span><b>100%</b><span class="muted">benign breast & prostate disease</span></div>
      <div class="stat"><span class="muted">Authors' own train → test batches</span><b>AUC 0.506</b><span class="muted">chance</span></div>
      <div class="stat"><span class="muted">Clean prospective study (GSE255660)</span><b>AUC 0.50-0.61</b><span class="muted">age alone: 0.60</span></div>
    </div>
    <h3>What happened</h3>
    <ul class="cav"><li>In the large Japanese datasets, cancer sera and healthy sera were collected at different institutions, stored differently (−20 °C for up to 6 years vs fresh) and run on arrays in different months. A model separates the <i>collections</i> perfectly, whatever the disease.</li>
    <li>Every healthy-control source is perfectly separable from hospital patients without cancer (AUC 1.000), so no fair healthy comparison exists in those data.</li>
    <li>In the one study designed to avoid this (serum taken before biopsy from women with an abnormal mammogram, cancer and benign collected the same way), miRNAs predict cancer no better than age.</li></ul>
    <p><b>Decision:</b> no blood module is used as evidence. This negative result is itself a finding of the project.</p>
    <button class="btn ghost" onclick="show('evidence'); loadEv('blood1')">Read the analyses</button></div>`;
}

// =============== EVIDENCE
function renderEvidence() {
  const pages = INFO.evidence_pages;
  $('#tab-evidence').innerHTML = `<div class="card"><h2>Evidence</h2><p class="muted">Result files exactly as the analysis scripts wrote them.</p>
    <div>${Object.entries(pages).map(([k, v]) => `<button class="btn ghost small" data-ev="${k}" style="margin:3px">${esc(v)}</button>`).join('')}</div></div>
    <div class="card md" id="ev-body"><p class="muted">Pick a page.</p></div>`;
  document.querySelectorAll('[data-ev]').forEach(b => b.onclick = () => loadEv(b.dataset.ev));
}
async function loadEv(name) {
  if (!LOADERS.evidence.done) { LOADERS.evidence.done = true; renderEvidence(); }
  document.querySelectorAll('[data-ev]').forEach(b => b.classList.toggle('ghost', b.dataset.ev !== name));
  $('#ev-body').innerHTML = md(await api('/api/evidence/' + name));
}

// ---------- start
(async () => {
  try {
    INFO = await api('/api/info');
    [RNA, USC, RISK_SCHEMA] = await Promise.all([api('/api/cases'), api('/api/us/cases'), api('/api/risk/schema')]);
    renderOverview();
    LOADERS.workup = renderWorkup; LOADERS.us = renderUS; LOADERS.rna = renderRNA; LOADERS.nodes = renderNodes;
    LOADERS.blood = renderBlood; LOADERS.evidence = renderEvidence;
  } catch (e) { $('#tab-overview').innerHTML = `<div class="card err">Could not reach the server: ${esc(e.message)}</div>`; }
})();
