/* HyPath-KG console front-end */
const state = {
  status: null,
  examples: [],
  selectedExampleId: null,
  mode: "full",
  currentResult: null,
  selectedCand: null,
  running: false,
  stageTimer: null,
  lastRunAt: 0,
};

const STAGES = ["实体链接", "关系先验", "A* 启发式扩展", "MCTS 探索", "遗传进化", "证据对比", "置信校准", "汇总结论"];
const REL_CN = {
  directed_by: "导演", directed_by_reverse: "执导作品",
  written_by: "编剧", written_by_reverse: "编剧作品",
  starred_actors: "主演", starred_actors_reverse: "出演作品",
  release_year: "上映年份", release_year_reverse: "同年影片",
  in_language: "语言", in_language_reverse: "同语种影片",
  has_tags: "标签", has_tags_reverse: "标签影片",
  has_genre: "类型", has_genre_reverse: "同类型影片",
  has_imdb_votes: "IMDb 票数", has_imdb_votes_reverse: "同票数影片",
  has_imdb_rating: "IMDb 评分", has_imdb_rating_reverse: "同评分影片",
};

/* ---------------- utils ---------------- */
const $ = (id) => document.getElementById(id);
const esc = (s) => String(s ?? "").replace(/[&<>"']/g, (c) => ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;", "'": "&#39;" }[c]));
const fmt = (x, d = 2) => (x === null || x === undefined || Number.isNaN(Number(x)) ? "—" : Number(x).toFixed(d));
const signed = (x, d = 3) => {
  if (x === null || x === undefined) return "—";
  const v = Number(x);
  return (v >= 0 ? "+" : "−") + Math.abs(v).toFixed(d);
};
const truncate = (s, n = 42) => (s.length > n ? s.slice(0, n - 1) + "…" : s);
function showToast(msg) {
  const el = $("toast");
  el.textContent = msg;
  el.classList.add("show");
  clearTimeout(showToast._t);
  showToast._t = setTimeout(() => el.classList.remove("show"), 2600);
}
function sleep(ms) { return new Promise((r) => setTimeout(r, ms)); }

function relPathHTML(path) {
  if (!path || !path.length) return '<span class="arr">∅</span>';
  return path.map((r) => `<span title="${esc(REL_CN[r] || r)}">${esc(r)}</span>`).join('<span class="arr">→</span>');
}

/* ---------------- bootstrap ---------------- */
async function boot() {
  bindEvents();
  try {
    const [status, examples] = await Promise.all([
      fetch("/api/status").then((r) => r.json()),
      fetch("/api/examples").then((r) => r.json()),
    ]);
    state.status = status;
    state.examples = examples;
    renderChips();
    renderExamples();
    renderLLMFoot();
    if (examples.length) {
      $("questionInput").value = examples[0].display_question;
      state.selectedExampleId = examples[0].id;
      markSelectedExample();
      // auto-run the first example so the console is never empty in a demo
      setTimeout(() => runQuery(), 420);
    }
  } catch (err) {
    showToast("无法连接推理服务：" + err.message);
    $("llmStatus").textContent = "服务未连接，请先启动 uvicorn server.app:app";
  }
}

function renderChips() {
  const s = state.status;
  if (!s) return;
  const chips = [];
  chips.push(`<span class="chip">KB ${s.kb.triples.toLocaleString()} triples · ${s.kb.entities.toLocaleString()} entities</span>`);
  chips.push(`<span class="chip">LLM priors ${s.llm_templates} templates</span>`);
  chips.push(`<span class="chip">evidence ${esc(s.evidence)}</span>`);
  if (s.calibrated) chips.push(`<span class="chip accent">calibrated · τ = ${Number(s.threshold).toFixed(2)}</span>`);
  else chips.push(`<span class="chip accent">calibrator missing</span>`);
  $("topChips").innerHTML = chips.join("");
}

function renderLLMFoot() {
  const s = state.status || {};
  const st = s.llm_status || "unknown";
  let txt = `先验缓存 ${s.llm_templates ?? 0} 个模板 · 在线模型：${st}`;
  if (st === "loading") txt = `先验缓存 ${s.llm_templates ?? 0} 个模板 · 在线模型加载中（示例无需等待）`;
  if (st === "unavailable" || st === "disabled") txt = `先验缓存 ${s.llm_templates ?? 0} 个模板 · 新问句使用词面回退`;
  if (String(st).startsWith("ready")) txt = `先验缓存 ${s.llm_templates ?? 0} 个模板 · 在线模型就绪`;
  $("llmStatus").textContent = txt;
}

function renderExamples() {
  const tagOf = (ex) => {
    if (ex.is_unanswerable) return "NO-ANS";
    return `${ex.hop}-HOP`;
  };
  $("exampleList").innerHTML = state.examples.map((ex) => `
    <button class="example-btn ${ex.is_unanswerable ? "unans" : ""}" data-id="${esc(ex.id)}" type="button">
      <span class="ex-tag">${esc(tagOf(ex))}</span>
      <span class="ex-label">${esc(ex.label || "示例问句")}<small>${esc(truncate(ex.display_question, 36))}</small></span>
    </button>`).join("");
  document.querySelectorAll(".example-btn").forEach((btn) => {
    btn.addEventListener("click", () => {
      const ex = state.examples.find((e) => e.id === btn.dataset.id);
      if (!ex) return;
      state.selectedExampleId = ex.id;
      $("questionInput").value = ex.display_question;
      markSelectedExample();
      runQuery();
    });
  });
}

function markSelectedExample() {
  document.querySelectorAll(".example-btn").forEach((b) => b.classList.toggle("selected", b.dataset.id === state.selectedExampleId));
}

/* ---------------- events ---------------- */
function bindEvents() {
  $("runBtn").addEventListener("click", () => runQuery());
  $("questionInput").addEventListener("input", () => {
    const ex = state.examples.find((e) => e.id === state.selectedExampleId);
    if (ex && $("questionInput").value.trim() !== ex.display_question) {
      state.selectedExampleId = null;
      markSelectedExample();
    }
  });
  $("questionInput").addEventListener("keydown", (e) => {
    if ((e.metaKey || e.ctrlKey) && e.key === "Enter") { e.preventDefault(); runQuery(); }
  });
  document.querySelectorAll("#modeSeg button").forEach((btn) => {
    btn.addEventListener("click", () => {
      document.querySelectorAll("#modeSeg button").forEach((b) => { b.classList.remove("active"); b.setAttribute("aria-selected", "false"); });
      btn.classList.add("active");
      btn.setAttribute("aria-selected", "true");
      state.mode = btn.dataset.mode;
      if (state.currentResult || state.selectedExampleId) runQuery();
    });
  });
}

function renderLoading() {
  const zone = $("pathZone");
  zone.innerHTML = `
    <div class="loader">
      <div class="loader-ring" aria-hidden="true"></div>
      <div class="loader-text" id="loaderText">正在展开推理路径…</div>
      <div class="loader-stages" id="loaderStages">${STAGES.map((s, i) => `<span data-i="${i}">${s}</span>`).join("")}</div>
    </div>`;
  $("answerZone").innerHTML = `<div class="placeholder-block">正在生成可复核结论…</div>`;
  $("evidenceRow").innerHTML = "";
  $("verdict").textContent = "推理中 · RUNNING";
  $("verdict").className = "verdict";
  let idx = 0;
  clearInterval(state.stageTimer);
  state.stageTimer = setInterval(() => {
    const spans = document.querySelectorAll("#loaderStages span");
    spans.forEach((s, i) => {
      s.classList.toggle("on", i === idx);
      s.classList.toggle("past", i < idx);
    });
    const t = $("loaderText");
    if (t) t.textContent = ["正在识别主题实体…", "正在读取大模型关系先验…", "A* 正在扩展高潜骨架…", "MCTS 正在探索备选路径…", "遗传算法正在重组路径…", "正在比对检索证据…", "正在做小样本置信校准…", "正在汇总结论…"][Math.min(idx, 7)];
    if (idx < STAGES.length - 1) idx += 1;
  }, 115);
}

async function runQuery() {
  if (state.running) return;
  const question = $("questionInput").value.trim();
  if (!question) { showToast("请先输入一个问题，或点击左侧示例。"); return; }
  state.running = true;
  $("runBtn").disabled = true;
  $("runBtn").classList.add("running");
  $("centerPanel").classList.remove("fresh");
  renderLoading();
  const btnLabel = $("runBtn").querySelector(".run-label");
  if (btnLabel) btnLabel.textContent = "推理中…";
  const started = performance.now();
  try {
    const resPromise = fetch("/api/query", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ question, mode: state.mode, example_id: state.selectedExampleId }),
    }).then(async (r) => {
      const data = await r.json();
      if (!r.ok) throw new Error(data.detail || "请求失败");
      return data;
    });
    const minDelay = sleep(1050);
    const [res] = await Promise.all([resPromise, minDelay]);
    const elapsed = performance.now() - started;
    if (elapsed < 1050) await sleep(1050 - elapsed);
    clearInterval(state.stageTimer);
    state.currentResult = res;
    state.selectedCand = null;
    renderResult(res);
    $("centerPanel").classList.add("fresh");
  } catch (err) {
    clearInterval(state.stageTimer);
    showToast(err.message || "推理失败");
    $("verdict").textContent = "请求失败";
    $("pathZone").innerHTML = `<div class="empty-state"><p>这次推理没有完成</p><span>${esc(err.message || "请检查服务日志")}</span></div>`;
    $("answerZone").innerHTML = "";
    $("evidenceRow").innerHTML = "";
  } finally {
    state.running = false;
    $("runBtn").disabled = false;
    $("runBtn").classList.remove("running");
    if (btnLabel) btnLabel.textContent = "开始推理";
    renderLLMFoot();
  }
}

/* ---------------- render ---------------- */
function renderResult(res) {
  const q = res.question || "";
  let qHtml = esc(q);
  if (res.topic) {
    qHtml = qHtml.replace(`[${esc(res.topic)}]`, `<span class="q-topic">${esc(res.topic)}</span>`);
  }
  $("questionEcho").innerHTML = qHtml;
  $("verdict").textContent = res.abstain ? "证据不足 · ABSTAIN" : `已作答 · ${res.answer_count} ANS`;
  $("verdict").className = "verdict " + (res.abstain ? "abstained" : "answered");
  renderCenter(res, null);
  renderCandidates(res);
  renderCalibration(res);
  renderPrior(res);
}

function candidateOf(res, idx) {
  return idx === null || idx === undefined ? null : res.candidates[idx];
}

function renderCenter(res, candIdx) {
  const cand = candidateOf(res, candIdx);
  const path = cand ? cand.path : res.pred_path;
  const answers = cand ? cand.answers_preview : res.answers;
  const entityPaths = (cand && cand.entity_paths && cand.entity_paths.length) ? cand.entity_paths : res.entity_paths;
  const nAns = cand ? cand.n_answers : res.answer_count;
  const isCandView = candIdx !== null && candIdx !== undefined;
  const abstain = !isCandView && res.abstain;

  /* ---- path strip ---- */
  let chainHTML = "";
  if (entityPaths && entityPaths.length && path.length) {
    const ents = entityPaths[0];
    const parts = [];
    for (let i = 0; i < ents.length; i++) {
      const isRoot = i === 0;
      const isLast = i === ents.length - 1;
      let role = isRoot ? "起点 / TOPIC" : (isLast ? (isCandView ? "候选终点 / LEAF" : "终点 / ANSWER") : `实体 / HOP ${i}`);
      parts.push(`<div class="ent-node ${isRoot ? "root" : ""} ${isLast && !isRoot ? "answer" : ""}" style="animation-delay:${i * 95}ms">
          <span class="node-role">${role}</span>
          <span class="node-name">${esc(ents[i])}</span>
          <span class="node-index">${i === 0 ? "0" : i}</span>
        </div>`);
      if (i < ents.length - 1) {
        const r = path[i] || "";
        parts.push(`<div class="rel-link" style="animation-delay:${i * 95 + 45}ms" title="${esc(r)} · ${esc(REL_CN[r] || "")}">
            <span class="rel-step">STEP ${i + 1}</span>
            <span class="rel-name">${esc(r)}</span>
            <span class="rel-line"></span>
          </div>`);
      }
    }
    chainHTML = `<div class="chain-wrap"><div class="chain">${parts.join("")}</div></div>`;
  } else if (path && path.length) {
    const rels = path.map((r, i) => `<span class="rel-name" style="margin:0 4px">${esc(r)}</span>` + (i < path.length - 1 ? '<span style="color:var(--muted)">→</span>' : "")).join("");
    chainHTML = `<div class="chain-wrap"><div class="chain"><div class="ent-node root"><span class="node-role">起点 / TOPIC</span><span class="node-name">${esc(res.topic || "实体")}</span></div><div class="rel-link" style="flex-basis:auto;min-width:150px"><span class="rel-line" style="width:40px"></span>${rels}<span class="rel-line" style="width:40px"></span></div><div class="ent-node answer"><span class="node-role">终点 / ANSWER</span><span class="node-name">${isCandView ? "候选答案集" : (answers[0] || "—")}</span></div></div></div>`;
  } else {
    chainHTML = `<div class="empty-state"><p>没有可展开的有效骨架</p><span>所有候选关系路径都在知识图谱中失效</span></div>`;
  }
  const bscore = cand ? cand.final_score : (res.candidates[0] ? res.candidates[0].final_score : null);
  const evContrast = cand ? cand.ev_contrast : (res.features ? res.features.ev_contrast : 0);
  const pathModeLabel = isCandView ? "候选查看 · 非最终决策" : (abstain ? "最高候选骨架 · 证据不足未采信" : "最终决策路径");
  const caption = `<div class="path-caption">
      <span>骨架 <b>${path.length ? path.join(" → ") : "∅"}</b></span>
      <span>${pathModeLabel} · 评分 <b>${fmt(bscore, 3)}</b> · 证据边距 <b>${signed(evContrast)}</b></span>
    </div>`;
  $("pathZone").innerHTML = chainHTML + caption;

  /* ---- answers ---- */
  let answerHTML = "";
  if (abstain) {
    const th = res.threshold ?? 0.5;
    const conf = res.confidence;
    const ev = res.features ? res.features.ev_contrast : 0;
    answerHTML = `
      <div class="abstain-card">
        <div class="abstain-stamp">拒答<small>ABSTAIN</small></div>
        <div class="abstain-info">
          <div class="t">证据不足，系统选择不作答</div>
          <div class="d">校准置信度 <code>${fmt(conf)}</code> 低于拒答阈值 <code>τ = ${fmt(th)}</code>；最高候选骨架的证据对比边距为 <code>${signed(ev)}</code>，检索到的三元组不足以支持一个确定答案。宁可拒答，也不输出无证据支持的幻觉。</div>
        </div>
      </div>`;
  } else {
    const list = answers || [];
    const shown = list.slice(0, 10);
    const more = Math.max(0, (cand ? cand.n_answers : res.answer_count) - shown.length);
    let chips = shown.map((a, i) => `<span class="answer-chip ${i === 0 ? "primary" : ""}" style="animation-delay:${i * 45}ms">${esc(a)}</span>`).join("");
    if (!chips) chips = `<span class="answer-chip more">该候选路径没有可达答案</span>`;
    if (more > 0) chips += `<span class="answer-chip more">+${more} more</span>`;
    let hint = "";
    if (res.is_example && !isCandView) {
      const gold = res.gold_answers || [];
      if (res.is_unanswerable) {
        hint = `<div class="gold-hint"><span class="bad">✗ 应拒答样本被作答（幻觉）</span><span>测试集：不可答（${esc((res.gold_path || []).join(" → "))}）</span></div>`;
      } else {
        const got = new Set(res.answers || []);
        const hit = gold.filter((g) => got.has(g)).length;
        const verdict = hit === gold.length ? `<span class="ok">✓ 命中全部标注</span>` : (hit > 0 ? `<span>△ 命中 ${hit}/${gold.length}</span>` : `<span class="bad">✗ 未命中标注</span>`);
        hint = `<div class="gold-hint">${verdict}<span>测试集标注：<span class="gold-val">${esc(gold.slice(0, 6).join(" | "))}${gold.length > 6 ? " …" : ""}</span></span><span>路径：${esc((res.gold_path || []).join(" → "))}</span></div>`;
      }
    } else if (res.is_example && isCandView) {
      hint = `<div class="gold-hint"><span>正在查看候选 #${String(candIdx + 1).padStart(2, "0")} 的可达答案；最终决策仍为 #01。</span></div>`;
    } else if (!isCandView && res.mode !== "full" && res.is_unanswerable) {
      hint = `<div class="gold-hint"><span class="bad">当前关闭了证据校验或校准，因此系统对不可答样本仍然作答。</span></div>`;
    }
    const label = isCandView ? "候选路径答案 / CANDIDATE ANSWERS" : "答案 / ANSWER";
    answerHTML = `
      <div class="ans-head">
        <span class="ans-label">${label}</span>
        <span class="ans-count">可达 <b>${cand ? cand.n_answers : res.answer_count}</b> 个实体 · 展示 ${Math.min(10, list.length)} 个</span>
      </div>
      <div class="answer-list">${chips}</div>${hint}`;
  }
  $("answerZone").innerHTML = answerHTML;

  /* ---- evidence metrics ---- */
  const f = res.features || {};
  const stats = res.stats || {};
  const calibrated = res.threshold !== null && res.threshold !== undefined;
  const confLabel = calibrated ? "校准置信度" : "原始置信度";
  const confValue = calibrated ? res.confidence : res.confidence_raw;
  const evDisabled = res.mode === "no_evidence" || res.mode === "hybrid";
  const expansions = stats.expansions !== undefined ? stats.expansions : "—";
  const evals = stats.unique_evals !== undefined ? stats.unique_evals : "—";
  const metrics = [
    { label: confLabel, value: fmt(confValue, 3), sub: calibrated ? `raw ${fmt(res.confidence_raw, 3)} · τ ${fmt(res.threshold, 2)}` : "未启用校准器", accent: calibrated },
    { label: "证据对比边距", value: evDisabled ? "—" : signed(evContrast), sub: evDisabled ? "对比式检索增强已关闭" : `evidence cosine ${fmt(f.ev_sim, 3)}`, accent: false },
    { label: "候选骨架 / 评估", value: `${res.candidates.length}`, sub: `扩展 ${expansions} · 唯一评估 ${evals}`, accent: false },
    { label: "推理耗时", value: `${fmt(res.server_ms, 0)}`, unit: "ms", sub: `管线 ${fmt(stats.latency_ms, 1)} ms · hop ${path.length}`, accent: false },
  ];
  $("evidenceRow").innerHTML = metrics.map((m, i) => `
    <div class="metric ${m.accent ? "accent" : ""}" style="animation-delay:${i * 70}ms">
      <div class="m-label">${esc(m.label)}</div>
      <div class="m-value">${esc(m.value)}${m.unit ? `<small>${m.unit}</small>` : ""}</div>
      <div class="m-sub">${esc(m.sub)}</div>
    </div>`).join("");
}

function renderCandidates(res) {
  const list = res.candidates || [];
  const maxN = 5;
  const scores = list.slice(0, maxN).map((c) => c.final_score);
  const top = Math.max(...scores, -1e9);
  const bottom = Math.min(...scores, top - 0.001);
  const rows = list.slice(0, maxN).map((c, i) => {
    const w = top === bottom ? 100 : Math.max(14, 100 * (c.final_score - bottom) / (top - bottom));
    return `<button class="cand-row ${i === 0 ? "final" : ""} ${state.selectedCand === i ? "selected" : ""}" data-cand="${i}" type="button" title="查看该候选骨架的可达答案">
        <span class="cand-rank">${String(i + 1).padStart(2, "0")}</span>
        <span class="cand-path">${relPathHTML(c.path)}</span>
        <span class="cand-meta">${fmt(c.final_score, 2)} · ${c.n_answers} ans</span>
        <span class="cand-bar"><i style="--w:${w}%"></i></span>
      </button>`;
  }).join("");
  let banner = "";
  if (state.selectedCand !== null) {
    banner = `<div class="final-banner"><span>正在查看候选 #${String(state.selectedCand + 1).padStart(2, "0")} · 非最终决策</span><button id="backFinal" type="button">回到最终决策</button></div>`;
  }
  const more = list.length > maxN ? `<div class="cand-more">仅显示前 ${maxN} 条 · 共 ${list.length} 条候选骨架</div>` : "";
  $("candList").innerHTML = rows + banner + more;
  $("candList").querySelectorAll(".cand-row").forEach((el) => {
    el.addEventListener("click", () => {
      state.selectedCand = Number(el.dataset.cand);
      renderCandidates(state.currentResult);
      renderCenter(state.currentResult, state.selectedCand);
      $("verdict").textContent = `候选查看 · #${String(state.selectedCand + 1).padStart(2, "0")}`;
      $("verdict").className = "verdict";
    });
  });
  const back = $("backFinal");
  if (back) {
    back.addEventListener("click", () => {
      state.selectedCand = null;
      renderCandidates(state.currentResult);
      renderCenter(state.currentResult, null);
      $("verdict").textContent = state.currentResult.abstain ? "证据不足 · ABSTAIN" : `已作答 · ${state.currentResult.answer_count} ANS`;
      $("verdict").className = "verdict " + (state.currentResult.abstain ? "abstained" : "answered");
    });
  }
}

function renderCalibration(res) {
  const host = $("calib");
  if (res.threshold === null || res.threshold === undefined) {
    const rawv = Number(res.confidence_raw);
    host.innerHTML = `
      <div class="calib-title"><span>置信度校准</span><b>当前模式未启用</b></div>
      <div class="calib-decision">原始后验置信度 <b>${fmt(rawv, 3)}</b>，未经过 Logistic 校准，也未启用 τ 拒答。</div>
      <div class="calib-feats">margin ${fmt((res.features||{}).score_margin, 2)} · step-H ${fmt((res.features||{}).step_entropy, 2)} · type-match ${fmt((res.features||{}).type_match, 2)}</div>`;
    return;
  }
  const th = Number(res.threshold);
  const raw = Math.max(0, Math.min(1, Number(res.confidence_raw)));
  const cal = Math.max(0, Math.min(1, Number(res.confidence)));
  const ticks = [];
  for (let i = 0; i <= 10; i++) {
    const major = i % 5 === 0;
    ticks.push(`<span class="ruler-tick ${major ? "major" : ""}" style="left:${i * 10}%">${major ? `<span>${(i / 10).toFixed(1)}</span>` : ""}</span>`);
  }
  const f = res.features || {};
  const decision = res.abstain
    ? `<b>${fmt(cal, 3)}</b> &lt; τ <b>${fmt(th, 2)}</b> → <span class="no">拒答（证据不足）</span>`
    : `<b>${fmt(cal, 3)}</b> ≥ τ <b>${fmt(th, 2)}</b> → <span class="go">作答</span>`;
  host.innerHTML = `
    <div class="calib-title"><span>置信度校准</span><b>raw ${fmt(raw, 3)} → cal ${fmt(cal, 3)}</b></div>
    <div class="ruler" role="img" aria-label="置信度刻度：校准值 ${fmt(cal, 2)}，阈值 ${fmt(th, 2)}">
      <span class="ruler-track"></span>
      ${ticks.join("")}
      <span class="ruler-zone" style="left:${th * 100}%;width:${(1 - th) * 100}%"></span>
      <span class="ruler-thresh" style="left:${th * 100}%" data-th="τ ${fmt(th, 2)}"></span>
      <span class="ruler-mark raw show" style="left:${raw * 100}%" title="原始置信度 ${fmt(raw, 3)}"></span>
      <span class="ruler-mark cal show" style="left:${cal * 100}%" title="校准置信度 ${fmt(cal, 3)}"></span>
    </div>
    <div class="ruler-legend">
      <span class="lg-raw"><i></i>原始置信</span>
      <span class="lg-cal"><i></i>校准置信</span>
      <span>τ = ${fmt(th, 2)}</span>
    </div>
    <div class="calib-decision">${decision}</div>
    <div class="calib-feats">margin ${fmt(f.score_margin, 2)} · step-H ${fmt(f.step_entropy, 2)} · type-match ${fmt(f.type_match, 2)} · cand ${res.candidates.length}</div>`;
}

function renderPrior(res) {
  const host = $("priorBox");
  const top = res.prior_top || [];
  const items = top.slice(0, 4);
  const src = res.prior_source === "cache"
    ? `来源：模板级 LLM 先验缓存（${state.status ? state.status.llm_templates : "—"} 个模板 · Qwen2.5-1.5B-Instruct）`
    : (res.prior_source === "llm"
      ? "来源：在线 Qwen2.5-1.5B-Instruct 少样本目标关系分类"
      : "来源：词面回退（新模板未命中 LLM 缓存，后台加载模型中）");
  host.innerHTML = `
    <div class="prior-title"><span>大模型语义引导</span><b>target relation</b></div>
    <div class="prior-step">
      <div class="ps-head"><span>目标关系先验 · 9 类</span><span>${res.target_type ? "top-1 " + esc(res.target_type) : ""}</span></div>
      ${items.map((it) => `<div class="prior-row">
          <span class="pr-name" title="${esc(it.relation)}">${esc(it.relation)}</span>
          <span class="pr-bar"><i style="--w:${Math.max(3, Math.round(it.prob * 100))}%"></i></span>
          <span class="pr-val">${fmt(it.prob, 2)}</span>
        </div>`).join("")}
    </div>
    <div class="prior-source">${esc(src)}</div>`;
}

window.addEventListener("DOMContentLoaded", boot);
