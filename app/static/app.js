// UNICANCER AI front end (no build step). Talks to app/server.py.
const $ = s => document.querySelector(s);
const esc = s => String(s ?? '').replace(/[&<>"]/g, c => ({'&':'&amp;','<':'&lt;','>':'&gt;','"':'&quot;'}[c]));
const pct = (p, d=1) => (100*p).toFixed(d) + '%';
const fmtP = p => p < 0.001 ? (p*1000).toFixed(2) + ' per 1,000' : p < 0.1 ? pct(p, 2) : pct(p, 1);
let INFO = null, RNA = [], USC = [], RISK_SCHEMA = null, MAM = {}, MAMF = {};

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
  const m = INFO.modules, ev = m.tissue_rna.evidence.external_gse58135, cal = INFO.calibration, S = INFO.summary || {};
  const lodo = S.us_lodo_auc ? Object.entries(S.us_lodo_auc).map(([k, v]) => `${({busi: 'Egypt', breast: 'Poland', busbra: 'Brazil'})[k] || k} ${v}`).join(', ') : '';
  const usExt = m.ultrasound.needs_lesion_box && lodo ? `AUC on an unseen hospital: ${lodo} (radiologists' BI-RADS: 0.89-0.93)`
    : cal.ultrasound ? `External: ${cal.ultrasound.n_pos} cancer / ${cal.ultrasound.n_neg} benign patients` : 'External test pending';
  $('#tab-overview').innerHTML = `
  <div class="card"><h2>One person, several kinds of evidence</h2>
    <p>UNICANCER AI estimates how likely it is that a woman has breast cancer by combining evidence the way a clinician combines test results.
    It starts from her <b>pre-test probability</b> (risk factors), then each test result multiplies the odds by its <b>likelihood ratio</b>.
    Every module was trained and tested separately, on data it never saw during training, and every module explains itself.</p>
    <div class="pipeline">
      ${stageCard('1 · Risk factors', 'validated, modest', 'ok', 'How common is cancer in women like her?', 'BCSC, 2.39 M screening mammograms', `Held-out AUC ${m.risk.test_auc}; well calibrated. Sets the starting probability.`)}
      ${stageCard('2 · Blood (serum miRNA)', 'not used: no signal', 'no', 'Does her blood carry a cancer signal?', '3 public cohorts, 20,000+ sera', 'Published near-perfect results came from sample-collection differences. In a clean prospective study: no signal beyond age.')}
      ${stageCard('3 · Mammogram', m.mammo && m.mammo.available ? 'works in-hospital, fails elsewhere' : 'pending', 'weak', 'Is there a cancer in this mammogram, and where?', 'DMID (India), 510 images; external test MIAS (UK, film)', S.mammo_cv_auc ? `In-hospital AUC ${S.mammo_cv_auc.toFixed(2)}${cal.mammo && cal.mammo.auc != null ? `; on another country's films ${cal.mammo.auc.toFixed(2)}, so its likelihood ratio is close to 1` : ''}. A reader-marked finding transfers better from digital to film (AUC 0.71), though not the other way (0.56).` : 'Being built.')}
      ${stageCard('4 · Breast ultrasound', 'validated on unseen hospitals', 'ok', 'Is this marked lesion malignant?', m.ultrasound.needs_lesion_box ? 'Egypt, Poland, Brazil; each hospital tested by a model trained on the other two' : 'BUSI (Egypt) → tested in Poland and Brazil', usExt + '. Heat map over the lesion.')}
      ${stageCard('5 · Biopsy tissue RNA', 'validated externally', 'ok', 'Is this tissue tumor?', 'TCGA → tested on GSE58135 + GTEx', `External AUC ${ev.auc_tumor_vs_adjacent}; tumors ${ev.tumors_called_cancer}, healthy ${ev.healthy_called_cancer}. Gene-level explanation.`)}
      ${stageCard('6 · Lymph-node slides', m.slides.available ? 'validated across hospitals' : 'pending', m.slides.available ? 'ok' : 'weak', 'Has the cancer spread to a node?', 'CAMELYON17, 5 hospitals, leave-one-hospital-out', 'Staging after diagnosis; attention shows the suspicious regions.')}
    </div></div>
  <div class="two">
    <div class="card"><h2>How the evidence is combined</h2>
      <p class="muted">posterior odds = pre-test odds × LR<sub>mammogram</sub> × LR<sub>ultrasound</sub> × LR<sub>tissue</sub> × …</p>
      <p>Each likelihood ratio is estimated from that module's held-out results and capped at what its test set can support.
      Multiplying them assumes the tests' errors are independent given the true status. This was checked twice on the same women. Age and a mammogram score (1,872 breasts, China) were nearly independent,
      and the product matched a model fitted on both jointly. The ultrasound AI and the radiologist's BI-RADS (two readings of the same image) shared errors, and the product was off by up to 0.45 in some score ranges.
      Treat the result as an illustration of how the evidence combines, not as a calibrated risk.</p>
      <p>The answer is given in the bands radiologists use (ACR BI-RADS): <b style="color:var(--normal)">cancer unlikely</b> at 2% or less,
      <b style="color:#b7791f">uncertain, biopsy advised</b> between 2% and 95%, <b style="color:var(--tumor)">cancer highly likely</b> at 95% or more.</p>
      <button class="btn" onclick="show('workup')">Try a person work-up</button> <button class="btn ghost" onclick="show('evidence')">Read the evidence</button></div>
    <div class="card"><h2>What this system does not do</h2>
      <ul class="cav">
        <li>It does not diagnose. It summarises evidence from models that were each tested on a few hundred to a few thousand public samples.</li>
        <li>It has no validated blood test. The whole-mammogram model works inside the hospital it was trained in but failed on another country's films, so it barely changes the combined result.</li>
        <li>The ultrasound module scores a lesion someone has already marked; it does not search for lesions. Radiologists' BI-RADS readings were clearly better.</li>
        <li>Histology patch detectors trained in one lab failed in other labs (AUC ≈ 0.5), so they are not offered.</li>
        <li>Demo cases of different tests come from different people; combining them in the work-up only illustrates the arithmetic.</li>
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
        <p class="muted">Leave 'unknown' for anything she does not know: the estimate then averages over women in the data who gave the same other answers.</p></div>
      ${MAM.cases ? `<div class="card"><h2>2 · Mammogram <span class="tag">optional</span></h2>
        <select id="w-mam" style="width:100%"><option value="">— none —</option>${MAM.cases.map(c => `<option value="${esc(c.id)}">${esc(c.id)} · ${esc(c.view)} · DMID</option>`).join('')}</select>
        <p class="muted">Demo images carry their out-of-fold score (the model never saw that image's block).</p></div>` : ''}
      <div class="card"><h2>3 · Breast ultrasound <span class="tag">optional</span></h2>
        <select id="w-us" style="width:100%"><option value="">— none —</option>${usOpts}</select>
        <p class="muted">or upload an image: <input type="file" id="w-usfile" accept="image/*"></p><div id="w-usprev"></div></div>
      <div class="card"><h2>4 · Biopsy tissue RNA <span class="tag">optional</span></h2>
        <select id="w-rna" style="width:100%"><option value="">— none —</option>${rnaOpts}</select>
        <p class="muted">Demo cases are external tissue samples (GSE58135, GTEx).</p></div>
      <button class="btn" id="w-go" style="width:100%">Combine the evidence</button>
    </div>
    <div id="w-out"><div class="card muted">Choose a starting probability and any test results, then press <b>Combine the evidence</b>.</div></div>
  </div>`;
  document.querySelectorAll('input[name=pre]').forEach(r => r.onchange = () => $('#w-riskform').classList.toggle('hidden', r.value !== 'risk' || !r.checked));
  let usUploadP = null, usUploadMap = null;
  $('#w-usfile').onchange = async e => {
    const f = e.target.files[0]; if (!f) return;
    try {
      const body = await usBody(f, $('#w-usprev'));
      $('#w-usprev').innerHTML = '<p class="muted">Scoring image…</p>';
      const r = await post('/api/us/predict', body);
      usUploadP = r.p; usUploadMap = r.explanation.heatmap; $('#w-us').value = '';
      $('#w-usprev').innerHTML = `<img class="us" src="${r.explanation.heatmap}"><p class="muted">Malignancy score ${pct(r.p)}.</p>`;
    } catch (err) { $('#w-usprev').innerHTML = err.message === 'cancelled' ? '' : `<p class="err">${esc(err.message)}</p>`; }
  };
  $('#w-us').onchange = () => { usUploadP = null; usUploadMap = null; $('#w-usprev').innerHTML = ''; };
  $('#w-go').onclick = async () => {
    const body = {};
    if (document.querySelector('input[name=pre]:checked').value === 'risk') body.risk_answers = readRisk('wr');
    else body.pretest = INFO.pretest_presets[$('#w-preset').value][0];
    if ($('#w-mam') && $('#w-mam').value) body.mammo_case = $('#w-mam').value;
    if ($('#w-us').value) body.ultrasound_case = $('#w-us').value; else if (usUploadP !== null) body.ultrasound_p = usUploadP;
    if ($('#w-rna').value) body.rna_case = $('#w-rna').value;
    $('#w-out').innerHTML = '<div class="card muted">Combining…</div>';
    try { renderFusion(await post('/api/fusion', body), body); reportExplanations(body, usUploadMap); } catch (err) { $('#w-out').innerHTML = `<div class="card err">${esc(err.message)}</div>`; }
  };
}
// Lesion marking: draw a box on the image; resolves {image, lesion_box} in original pixels.
function markLesion(host, dataURL) {
  return new Promise((resolve, reject) => {
    const img = new Image();
    img.onload = () => {
      const W = Math.min(420, img.width), sc = W / img.width, H = Math.round(img.height * sc);
      const canFind = INFO.modules.ultrasound.finder;
      host.innerHTML = `<p class="muted">Drag a box around the lesion${canFind ? ', or let the lesion finder propose one' : ''}, then press <b>Score this lesion</b>.</p>
        <canvas width="${W}" height="${H}" style="cursor:crosshair;max-width:100%;border:1px solid var(--line)"></canvas>
        <p class="muted" id="find-msg"></p>
        <div><button class="btn small" disabled>Score this lesion</button> <button class="btn ghost small">Cancel</button>${canFind ? ' <button class="btn ghost small">Find it for me</button>' : ''}</div>`;
      const cv = host.querySelector('canvas'), ctx = cv.getContext('2d'), [ok, cancel, find] = host.querySelectorAll('button');
      let a = null, box = null, auto = false;
      const draw = () => { ctx.drawImage(img, 0, 0, W, H); if (box) { ctx.strokeStyle = auto ? '#28dce6' : '#f5c518'; ctx.lineWidth = 2; ctx.strokeRect(box[0], box[1], box[2] - box[0], box[3] - box[1]); } };
      if (find) find.onclick = async () => {
        find.disabled = true; host.querySelector('#find-msg').textContent = 'Looking for the lesion…';
        try {
          const r = await post('/api/us/locate', { image: dataURL });
          box = r.box.map(v => v * sc); auto = true; draw(); ok.disabled = false;
          host.querySelector('#find-msg').textContent = r.message + ' (cyan box; drag to replace it)';
        } catch (e) { host.querySelector('#find-msg').textContent = e.message; }
        find.disabled = false;
      };
      const pos = e => { const r = cv.getBoundingClientRect(); return [(e.clientX - r.left) * W / r.width, (e.clientY - r.top) * H / r.height]; };
      draw();
      cv.onmousedown = e => { a = pos(e); box = null; auto = false; ok.disabled = true; };
      cv.onmousemove = e => { if (!a) return; const b = pos(e); box = [Math.min(a[0], b[0]), Math.min(a[1], b[1]), Math.max(a[0], b[0]), Math.max(a[1], b[1])]; draw(); };
      cv.onmouseup = () => { a = null; ok.disabled = !(box && box[2] - box[0] > 4 && box[3] - box[1] > 4); };
      ok.onclick = () => resolve({ image: dataURL, lesion_box: box.map(v => Math.round(v / sc)) });
      cancel.onclick = () => { host.innerHTML = ''; reject(new Error('cancelled')); };
    };
    img.onerror = () => reject(new Error('Could not read the image.'));
    img.src = dataURL;
  });
}
async function usBody(f, host) {
  const image = await fileToDataURL(f);
  return INFO.modules.ultrasound.needs_lesion_box ? markLesion(host, image) : { image };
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
  <div class="card print-only"><h2>UNICANCER AI · evidence report</h2><p class="muted">${new Date().toLocaleString()} · research prototype, not a diagnosis</p></div>
  <div class="card"><div class="verdict"><div><div class="muted">Estimated probability of breast cancer</div><div class="post">${fmtP(o.posterior)}</div></div>
    <div><div class="decision ${esc(o.decision || '')}">${esc(o.verdict)}</div><div class="muted">${esc(o.decision_text || '')}</div>
      <div class="muted">${esc(o.direction || '')} Started at ${fmtP(o.pretest)}.</div></div></div>
    ${(o.notes || []).map(n => `<p class="err">${esc(n)}</p>`).join('')}</div>
  <div class="card"><h2>Why: how each result moved the probability</h2>
    <p class="muted">Each bar is one test result on a log-odds scale: red pushes toward cancer, blue away. The dot is the running probability.</p>
    <div class="wf">${rows}${axis}</div></div>
  ${evs ? `<div class="card"><h2>The evidence used</h2><table><tr><th>Test</th><th>Model score</th><th>Likelihood ratio</th><th>Validated on</th></tr>${evs}</table>
    </div>` : ''}
  <div id="w-why"></div>
  <div class="card"><h2>Assumptions and limits</h2>${cav([o.decision_rule || '', o.assumption,
    'Likelihood ratios come from external test sets of a few hundred people each; they are estimates with uncertainty.',
    'The risk model is from US screening data; the tests were validated elsewhere: ultrasound in Egypt, Poland and Brazil, mammograms in India and the UK, tissue RNA in the USA.',
    'Research prototype, not a diagnosis.'])}
    <button class="btn ghost no-print" onclick="window.print()">Print or save this report as PDF</button></div>`;
}
// Each test's own explanation, gathered onto the work-up page so one person's report explains itself.
async function reportExplanations(body, usMap) {
  const parts = [];
  try {
    if (body.risk_answers) {
      const r = await post('/api/risk', {answers: body.risk_answers});
      const top = r.contributions.filter(c => Math.abs(c.log10_odds) >= 0.01).slice(0, 6);
      parts.push(`<div class="why-item"><h3>Risk factors</h3><p class="muted">${r.per_1000} per 1,000 vs ${r.base_rate_per_1000} for the average woman in the data. How each answer changed her odds, compared with leaving that question blank:</p>
        <table>${top.map(c => `<tr><td>${esc(c.factor)}: ${esc(c.level)}</td><td style="white-space:nowrap;color:${c.log10_odds > 0 ? 'var(--tumor)' : 'var(--normal)'}">× ${(c.odds_ratio_vs_blank ?? c.odds_ratio_vs_average).toFixed(2)}</td></tr>`).join('') || '<tr><td class="muted">No answer moved the risk noticeably.</td></tr>'}</table></div>`);
    }
    if (body.mammo_case) {
      const c = MAM.cases.find(x => x.id === body.mammo_case);
      if (c) parts.push(`<div class="why-item"><h3>Mammogram ${esc(c.id)}</h3><img class="us" src="${c.map}"><p class="muted">Score ${pct(c.score)}. Red tiles pushed the score toward cancer, blue away (exact contributions). This model did not transfer to another country's films, so its likelihood ratio is close to 1.</p></div>`);
    }
    if (body.ultrasound_case || usMap) {
      let map = usMap, p = body.ultrasound_p, name = 'uploaded image';
      if (body.ultrasound_case) { const d = await api('/api/us/cases/' + encodeURIComponent(body.ultrasound_case)); map = d.result.explanation.heatmap; p = d.result.p; name = body.ultrasound_case; }
      parts.push(`<div class="why-item"><h3>Ultrasound ${esc(name)}</h3><img class="us" src="${map}"><p class="muted">Malignancy score ${pct(p)}. Warm colours: the parts of the marked lesion that raised the score.</p></div>`);
    }
    if (body.rna_case) {
      const d = await api('/api/cases/' + encodeURIComponent(body.rna_case)), ex = d.result.predictions[0].explanation;
      const g = (rows, col) => rows.slice(0, 5).map(r => `<span style="color:${col}">${esc(r.gene)}</span>`).join(', ');
      parts.push(`<div class="why-item"><h3>Tissue RNA ${esc(body.rna_case)}</h3><p class="muted">Tumor-tissue score ${pct(d.result.predictions[0].probs[1])}.</p>
        <p>Genes pushing toward tumor: ${g(ex.toward_tumor, 'var(--tumor)')}.</p><p>Genes pushing toward normal: ${g(ex.toward_normal, 'var(--normal)')}.</p></div>`);
    }
  } catch (e) { parts.push(`<p class="err">Could not load an explanation: ${esc(e.message)}</p>`); }
  if (parts.length && $('#w-why'))
    $('#w-why').innerHTML = `<div class="card"><h2>What each test looked at</h2><div class="why">${parts.join('')}</div>
      <p class="muted">Each module's full explanation is in its own tab.</p></div>`;
}

// =============== MAMMOGRAM
function renderMammo() {
  if (!MAM.cases) { $('#tab-mammo').innerHTML = '<div class="card muted">The mammography module is still being built.</div>'; return; }
  $('#tab-mammo').innerHTML = `
  <div class="grid">
    <div class="card"><h2>Mammograms (DMID, India)</h2>
      <p class="muted">${esc(MAM.method)}</p>
      <div class="list" id="m-list">${MAM.cases.map(c => `<div class="row" data-id="${esc(c.id)}"><span class="id">${esc(c.id)}</span><span class="tag">${esc(c.view)}</span></div>`).join('')}</div>
      <h3>Or score your own mammogram</h3><div class="drop" id="m-drop">One view (CC or MLO), PNG/JPEG/TIFF: <input type="file" id="m-file" accept="image/*,.tif,.tiff"></div></div>
    <div id="m-view"><div class="card muted">Pick a mammogram on the left.</div></div>
  </div>
  ${MAMF.cases ? `<div class="grid" style="margin-top:14px">
    <div class="card"><h2>Marked finding: malignant or benign?</h2>
      <p class="muted">Second-reader mode: a reader marks a finding, the model scores only that region. ${esc(MAMF.method)}</p>
      <div class="list" id="mf-list">${MAMF.cases.map(c => `<div class="row" data-id="${esc(c.id)}"><span class="id">${esc(c.id)}</span><span class="tag">${esc(c.site.split(' ')[0])}</span></div>`).join('')}</div>
      <h3>Or mark a finding on your own mammogram</h3><div class="drop">PNG/JPEG: <input type="file" id="mf-file" accept="image/*"></div></div>
    <div id="mf-view"><div class="card muted">Pick a finding on the left.</div></div>
  </div>` : ''}`;
  document.querySelectorAll('#m-list .row').forEach(r => r.onclick = () => openMammo(r.dataset.id, r));
  const go = async f => {
    $('#m-view').innerHTML = '<div class="card muted">Scoring (tiles over the breast; the first image loads the network)…</div>';
    try { const r = await post('/api/mammo/predict', { image: await fileToDataURL(f) }); $('#m-view').innerHTML = mamResult(r.p, r.evidence, r.explanation.heatmap, r.explanation.method, r.caveats, `<p class="muted">Your image: ${esc(f.name)} · ${r.explanation.n_tiles} tiles</p>`); }
    catch (e) { $('#m-view').innerHTML = `<div class="card err">${esc(e.message)}</div>`; }
  };
  $('#m-file').onchange = e => e.target.files[0] && go(e.target.files[0]);
  if (MAMF.cases) {
    document.querySelectorAll('#mf-list .row').forEach(r => r.onclick = () => {
      document.querySelectorAll('#mf-list .row').forEach(x => x.classList.toggle('sel', x === r));
      const c = MAMF.cases.find(x => x.id === r.dataset.id);
      $('#mf-view').innerHTML = findingResult(c.p, c.evidence, c.heatmap, `<p class="muted">Finding <b>${esc(c.id)}</b> · ${esc(c.site)} · scored by the ${esc(c.scored_by)}</p>`)
        + '';
      $('#mf-truth').innerHTML = `<button class="btn ghost small" id="mf-rev">Reveal the biopsy result</button><div id="mf-t" class="truth hidden">
        True label: <b>${esc(c.label)}</b> (radiologist's description: ${esc(c.type)}). ${(c.p >= .5) === (c.label === 'malignant') ? '<span class="right">The model was right.</span>' : '<span class="wrong">The model was wrong on this finding.</span>'}</div>`;
      $('#mf-rev').onclick = () => { $('#mf-t').classList.remove('hidden'); $('#mf-rev').remove(); };
    });
    $('#mf-file').onchange = async e => {
      const f = e.target.files[0]; if (!f) return;
      $('#mf-view').innerHTML = '<div class="card" id="mf-mark"></div>';
      try {
        const body = await markLesion($('#mf-mark'), await fileToDataURL(f));
        $('#mf-view').innerHTML = '<div class="card muted">Scoring…</div>';
        const r = await post('/api/mammo/finding', body);
        $('#mf-view').innerHTML = findingResult(r.p, r.evidence, r.explanation.heatmap, `<p class="muted">Your image: ${esc(f.name)}</p>`, r.caveats);
      } catch (err) { $('#mf-view').innerHTML = err.message === 'cancelled' ? '' : `<div class="card err">${esc(err.message)}</div>`; }
    };
  }
  const d = $('#m-drop'); d.ondragover = e => { e.preventDefault(); d.classList.add('over'); }; d.ondragleave = () => d.classList.remove('over');
  d.ondrop = e => { e.preventDefault(); d.classList.remove('over'); e.dataTransfer.files[0] && go(e.dataTransfer.files[0]); };
}
function mamResult(p, ev, img, method, caveats, head) {
  const pos = p >= 0.5;
  return `<div class="card">${head}<div class="verdict"><div><div class="muted">Model call</div>
      <div class="call" style="color:${pos ? 'var(--tumor)' : 'var(--normal)'}">${pos ? 'Suspicious for cancer' : 'No cancer signal'}</div></div>
      <div><div class="muted">Cancer score ${pct(p)}</div>${meter(p)}</div></div>${evidenceLine(ev)}<div id="m-truth"></div></div>
    <div class="card"><h2>Why: which parts of the breast drove the score</h2><img class="us" id="m-img" src="${img}" style="max-width:320px">
      <p class="muted">${esc(method)}</p></div>
    <div class="card"><h2>Limits</h2>${cav(caveats || MAM.caveats || [])}</div>`;
}
function findingResult(p, ev, img, head, caveats) {
  const pos = p >= 0.5;
  return `<div class="card">${head}<div class="verdict"><div><div class="muted">Model call</div>
      <div class="call" style="color:${pos ? 'var(--tumor)' : 'var(--normal)'}">${pos ? 'Looks malignant' : 'Looks benign'}</div></div>
      <div><div class="muted">Malignancy score ${pct(p)}</div>${meter(p)}</div></div>${evidenceLine(ev)}<div id="mf-truth"></div></div>
    <div class="card"><h2>Why: what in the marked region drove the score</h2><img class="us" src="${img}"></div>
    <div class="card"><h2>Limits</h2>${cav(caveats || MAMF.caveats || [])}</div>`;
}
async function openMammo(id, el) {
  document.querySelectorAll('#m-list .row').forEach(r => r.classList.toggle('sel', r === el));
  const c = MAM.cases.find(x => x.id === id);
  $('#m-view').innerHTML = mamResult(c.score, c.evidence, c.map, 'Tile colours: exact contribution of each tile to this out-of-fold score (red toward cancer, blue away).',
    MAM.caveats, `<p class="muted">Image <b>${esc(id)}</b> · ${esc(c.view)} · breast density ${esc(c.density)} · ${c.n_tiles} tiles</p>`);
  $('#m-truth').innerHTML = `<button class="btn ghost small" id="m-rev">Reveal the radiologist's findings</button><div id="m-t" class="truth hidden"></div>`;
  $('#m-rev').onclick = async () => {
    const t = await api('/api/mammo/truth/' + encodeURIComponent(id));
    $('#m-img').src = t.map_truth;
    $('#m-t').innerHTML = `Image label: <b>${esc(t.label)}</b>. Yellow circles = malignant findings, green = benign. ${(c.score >= .5) === (t.label === 'malignant') ? '<span class="right">The model was right.</span>' : '<span class="wrong">The model was wrong on this image.</span>'}`;
    $('#m-t').classList.remove('hidden'); $('#m-rev').remove();
  };
}

// =============== ULTRASOUND
function renderUS() {
  $('#tab-us').innerHTML = `
  <div class="grid">
    <div class="card"><h2>External ultrasound cases</h2>
      <p class="muted">${INFO.modules.ultrasound.needs_lesion_box
        ? 'Lesions from three hospitals: Egypt (BUSI), Poland (BrEaST) and Brazil (BUS-BRA). The lesion box comes from the radiologist\'s outline. Each case is scored by a model trained on the other two hospitals only.'
        : 'Images from hospitals in Poland (BrEaST) and Brazil (BUS-BRA). The model was trained only on BUSI (Egypt) and never saw these.'}</p>
      <div class="list" id="us-list"></div>
      <h3>Or score your own image</h3><div class="drop" id="us-drop">${INFO.modules.ultrasound.needs_lesion_box ? 'You will be asked to mark the lesion. ' : ''}Drop a breast ultrasound image or <input type="file" id="us-file" accept="image/*"></div></div>
    <div id="us-view"><div class="card muted">Pick a case on the left.</div></div>
  </div>`;
  $('#us-list').innerHTML = USC.length ? USC.map(c => `<div class="row" data-id="${esc(c.id)}"><span class="id">${esc(c.id)}</span><span class="tag">${esc(c.dataset.split(' ')[0])}</span></div>`).join('')
    : '<p class="muted" style="padding:10px">No demo images yet.</p>';
  document.querySelectorAll('#us-list .row').forEach(r => r.onclick = () => openUS(r.dataset.id, r));
  const go = async f => {
    $('#us-view').innerHTML = '<div class="card" id="us-mark"></div>';
    try {
      const body = await usBody(f, $('#us-mark'));
      $('#us-view').innerHTML = '<div class="card muted">Scoring…</div>';
      const r = await post('/api/us/predict', body); $('#us-view').innerHTML = usResult(r, `<p class="muted">Your image: ${esc(f.name)}</p>`);
    } catch (e) { $('#us-view').innerHTML = e.message === 'cancelled' ? '<div class="card muted">Pick a case on the left.</div>' : `<div class="card err">${esc(e.message)}</div>`; }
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
      <p class="muted">${esc(r.explanation.method)}.${r.model ? ` Model: ${esc(r.model)}.` : ''}</p>
      <p class="muted"><b>Is the map right?</b> On held-out hospitals, blurring the quarter of the lesion the map marks as most supportive weakens the call in 80% of images; blurring a random quarter does not. <a href="#" onclick="show('evidence'); loadEv('explanations'); return false;">Details</a></p></div>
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
    if (INFO.modules.ultrasound.finder) {
      $('#us-view').insertAdjacentHTML('beforeend', `<div class="card" id="us-find"><h2>Could the system find this lesion itself?</h2>
        <p class="muted">The box above came from the radiologist's outline. The lesion finder looks for the lesion without it; for this case it is the finder trained on the other two hospitals.</p>
        <button class="btn ghost small" id="us-find-go">Run the lesion finder</button><div id="us-find-out"></div></div>`);
      $('#us-find-go').onclick = async () => {
        $('#us-find-go').disabled = true; $('#us-find-out').innerHTML = '<p class="muted">Looking…</p>';
        try {
          const f = await api('/api/us/cases/' + encodeURIComponent(id) + '/locate');
          $('#us-find-out').innerHTML = `<img class="us" src="${f.map}"><p>${esc(f.message)}</p>
            <table><tr><th></th><th>Radiologist's box</th><th>Finder's box</th></tr>
            <tr><td>Malignancy score</td><td>${pct(f.p_with_reader_box)}</td><td>${pct(f.p_with_found_box)}</td></tr>
            <tr><td>Overlap of the two boxes (IoU)</td><td colspan="2">${f.iou_with_reader_box === null ? '—' : f.iou_with_reader_box.toFixed(2)}</td></tr></table>
            <p class="muted">${esc(f.method)}. ${esc(f.model)}. <a href="#" onclick="show('evidence'); loadEv('ultrasound_localise'); return false;">How well does it work?</a></p>`;
        } catch (e) { $('#us-find-out').innerHTML = `<p class="err">${esc(e.message)}</p>`; }
      };
    }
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
    ${S.maps && Object.keys(S.maps).length ? `<div class="card"><h2>Why: where the model looked</h2><p class="muted">${esc(S.maps_note || '')}</p>
      <p class="muted"><b>Is the map right?</b> Against pathologists' tumour outlines the model never saw, the most-attended patch is tumour in 65% of slides (100% of macro-metastases) vs 4.9% by chance, and in 58% with models that never saw the slide's hospital; removing the top 1% of patches flips half the positive slides, removing 1% at random flips none. <a href="#" onclick="show('evidence'); loadEv('explanations'); return false;">Details</a></p>
      <select id="n-map">${Object.entries(S.maps).map(([k, v]) => `<option value="${esc(k)}">${esc(k)} · score ${pct(v.score)}</option>`).join('')}</select>
      <label class="muted"><input type="checkbox" id="n-maprev"> reveal label</label><div id="n-mapview" style="margin-top:10px"></div></div>` : ''}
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
  if ($('#n-map')) {
    const showMap = () => {
      const v = S.maps[$('#n-map').value], rev = $('#n-maprev').checked;
      $('#n-mapview').innerHTML = `<img class="us" src="${rev && v.png_truth ? v.png_truth : v.png}" style="max-width:420px"><p class="muted">${v.n_patches} tissue patches · metastasis score ${pct(v.score)} · model call: <b>${v.score >= .5 ? 'metastasis' : 'no metastasis'}</b>${rev ? ` · true label: <b>${esc(v.label)}</b>` : ''}</p>`;
    };
    $('#n-map').onchange = showMap; $('#n-maprev').onchange = showMap; showMap();
  }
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
    [RNA, USC, RISK_SCHEMA, MAM] = await Promise.all([api('/api/cases'), api('/api/us/cases'), api('/api/risk/schema'),
      INFO.modules.mammo && INFO.modules.mammo.available ? api('/api/mammo') : Promise.resolve({})]);
    if (INFO.modules.mammo && INFO.modules.mammo.finding_available) MAMF = await api('/api/mammo/findings');
    renderOverview();
    LOADERS.workup = renderWorkup; LOADERS.us = renderUS; LOADERS.mammo = renderMammo; LOADERS.rna = renderRNA; LOADERS.nodes = renderNodes;
    LOADERS.blood = renderBlood; LOADERS.evidence = renderEvidence;
  } catch (e) { $('#tab-overview').innerHTML = `<div class="card err">Could not reach the server: ${esc(e.message)}</div>`; }
})();
