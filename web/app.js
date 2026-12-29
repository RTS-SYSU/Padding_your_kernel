import {mountWorkspace, pending, present, presentLayers, go, openAnalysis, reason, focusAnswer, revealAdvanced} from "./workspace.js";
import {showOrderEvidence, timingBounds} from "./evidence.js";
import {layerBrief} from "./observations.js";
import {createAudit} from "./audit.js";
import {LaunchEditor, label, launchName, liveLimit} from "./launch.js";

const $ = (selector) => document.querySelector(selector);
const form = $("#inputs");
const preset = $("#preset");
const launch = $("#launch");
const state = $("#run-state");
const error = $("#form-error");
const conditions = $("#conditions");
const mapForm = $("#map-inputs");
const editor = $("#access-json");
const modeButtons = [$("#preset-mode"), $("#maps-mode")];
let presetResult = null;
let mapsResult = null;
let loadedPresetInput = null;
const boot = JSON.parse($("#bootstrap").textContent);
mountWorkspace(boot.version);
const field = (name) => form.elements.namedItem(name);
const dims = (pair) => pair[1] === 1 ? String(pair[0]) : pair.join(" × ");
const loading = (message) => { state.textContent = message; state.hidden = false; };
const layerNames = ["第一层 · 地址与访存请求", "第二层 · 缓存与复用",
  "第三层 · 执行组织与等待", "第四层 · 地址翻译与 DRAM"];
let lastResult;
let busy = false;
function setText(selector, value) {
  $(selector).textContent = value;
}

function element(tag, className, text) {
  const node = document.createElement(tag);
  if (className) node.className = className;
  if (text !== undefined) node.textContent = text;
  return node;
}

const numbers = new Intl.NumberFormat("zh-CN");

function counterCell(values, paired, change = false) {
  const cell = element("td");
  for (const index of paired ? [0, 1] : [0]) {
    const count = values[index];
    const sign = change && count > 0 ? "+" : "";
    const span = element("span", "", count == null ? "—" : sign + numbers.format(BigInt(count)));
    if (change && count != null && BigInt(count) !== 0n) span.className = "changed";
    cell.append(span);
  }
  return cell;
}

function renderAudit({audit = [], quality = [], archive, archive_error}) {
  const area = $("#counter-audit");
  area.replaceChildren();
  const orders = {forward: "正序", reverse: "逆序", original: "原布局"};
  const problems = [];
  if (audit.length) {
    const counts = element("p", "counter-counts");
    counts.append(element("strong", "", "每次启动的有效字段"));
    for (const item of audit) {
      const name = orders[item.order] + (item.order === "original" ? "" : " pad" + item.pad);
      const passes = item.passes == null ? "趟数未知" : item.passes + " 趟";
      const ok = !item.error && item.valid === item.required && item.passes === 1;
      counts.append(element("span", ok ? "" : "warning",
        name + "　" + item.valid + "/" + item.required + " · " + passes));
      if (item.error) problems.push(name + " · " + item.error);
      if (item.missing?.length) problems.push(name + " 缺失字段 · " + item.missing.join("、"));
      if (item.invalid?.length) problems.push(name + " 无效字段 · " + item.invalid.join("、"));
    }
    area.append(counts);
  }
  for (const {order, issues} of quality) {
    for (const issue of issues) problems.push(orders[order] + " · " + issue);
  }
  if (problems.length) {
    const more = element("details");
    more.append(element("summary", "warning", "查看采集异常与分析限制（" + problems.length + " 项）"));
    for (const reason of problems) more.append(element("p", "", reason));
    area.append(more);
  } else if (quality.length) {
    area.append(element("p", "", "计数条件检查未发现异常。"));
  }
  if (archive) area.append(element("p", "", "本地存档 · " + archive));
  if (archive_error) area.append(element("p", "warning", "存档异常 · " + archive_error));
}

function renderCounters(data) {
  const counters = data.counters;
  const status = counters?.status || "unavailable";
  const rows = counters?.rows || [];
  const names = {ok: "采集完成", partial: "部分可用", unavailable: "无法采集"};
  const paired = data.pad > 0;
  const area = $("#counter-table");
  renderAudit(counters || {});
  $("#counter-status").dataset.status = status;
  setText("#counter-status", "Nsight Compute · " + names[status]);
  const table = element("table");
  const header = table.createTHead().insertRow();
  const labels = !rows.length ? ["项目", "结果"] : paired
    ? ["指标", "采集顺序", "pad0", "pad" + data.pad, "变化（候选 − pad0）"]
    : ["指标", "原布局"];
  for (const label of labels) {
    const cell = element("th", "", label);
    cell.scope = "col";
    header.append(cell);
  }
  const body = table.createTBody();
  if (status !== "ok" || !rows.length) {
    const row = body.insertRow();
    const info = element("td", "counter-note", counters?.message || "本次没有可用的硬件计数。");
    info.colSpan = labels.length - 1;
    row.append(element("th", "", "采集状态"), info);
  }
  for (const item of rows) {
    const row = body.insertRow();
    const title = element("th", "", item.label);
    title.scope = "row";
    row.append(title);
    if (paired) {
      const order = element("td", "order");
      order.append(element("span", "", "正序 · pad0 先"),
                   element("span", "", "逆序 · pad" + data.pad + " 先"));
      row.append(order);
    }
    row.append(counterCell(item.baseline, paired));
    if (paired) {
      const changes = item.candidate.map((value, i) =>
        value == null || item.baseline[i] == null ? null : BigInt(value) - BigInt(item.baseline[i]));
      row.append(counterCell(item.candidate, true), counterCell(changes, true, true));
    }
  }
  area.replaceChildren(table);
}

function syncConditions() {
  // Hidden fields must neither block validation nor leak old values.
  function show(selector, enabled) {
    const group = $(selector);
    group.hidden = !enabled;
    for (const input of group.querySelectorAll("input, select")) input.disabled = !enabled;
  }
  const target = Boolean(boot.presets[preset.value].target);
  const mapping = target && field("mapping").checked;
  const coverage = target && field("target_read_coverage").checked;
  const translation = target && field("translation").checked;
  const model = translation && field("capacity").value !== "";
  show("#conditions", target);
  show("#mapping-options", mapping);
  show("#supply-options", coverage);
  show("#replacement", mapping && coverage);
  field("eviction_min").max = field("ways").value;
  show("#supply-fields", coverage && field("supply").checked);
  show("#translation-fields", translation);
  show("#translation-model", model);
  show("#interference-field", model && field("warp_order").checked);
  const enabled = conditions.querySelectorAll("input:enabled:checked").length;
  setText("#condition-state", enabled ? "("+enabled+")" : "");
  $('[data-item="assumptions"]').disabled = !target;
  if (!target) $('[data-item="hardware"]').click();
  $("#has-settings").hidden=!enabled && field("base").value==="0" && field("sector_bytes").value==="32" &&
    field("line_bytes").value==="128";
}

function assumptions() {
  const opts = {};
  const checked = name => !field(name).disabled && field(name).checked;
  const number = name => field(name).valueAsNumber;
  if (checked("mapping")) {
    opts.mapping = {indexing: "modulo", groups: number("groups"), ways: number("ways"), slices: number("slices"), line_bytes: number("mapping_line_bytes")};
    if (field("slice_capacity").value !== "") opts.slice_capacity = number("slice_capacity");
  }
  if (checked("target_read_coverage")) opts.target_read_coverage = true;
  if (!field("eviction_min").disabled && field("eviction_min").value !== "") {
    opts.eviction_min = number("eviction_min");
  }
  if (checked("supply")) {
    opts.supply = {domains: number("domains"), capacity_bytes: number("capacity_bytes"),
                   extra_first_hits: [0, 0]};
  }
  if (checked("fixed_warp_assignment")) opts.fixed_warp_assignment = true;
  if (checked("translation")) {
    const tr = {window_bytes: number("window_bytes")};
    if (field("capacity").value !== "") {
      tr.capacity = number("capacity");
      if (checked("cold")) tr.initial_hits = 0;
      if (checked("warp_order")) tr.order = "warp";
      for (const key of ["interference", "external_windows"]) {
        if (!field(key).disabled && field(key).value !== "") tr[key] = number(key);
      }
    }
    opts.translation = tr;
  }
  return opts;
}

const controls = new LaunchEditor(form);
const history = new Map();
const storageKey = "padding.worksheet.v1";
let activeRow = null;
let currentSaved = null;
let saved = [];
let storageError = "";
try {
  const entries = JSON.parse(localStorage.getItem(storageKey) || "[]");
  if (!Array.isArray(entries)) throw new Error();
  saved = entries.filter(e => typeof e?.name === "string" && Object.hasOwn(boot.presets, e.values?.preset)
    && ["block", "grid"].every(key => Array.isArray(e.values[key]) && e.values[key].length === 2
      && e.values[key].every(Number.isSafeInteger)));
  if (saved.length !== entries.length) throw new Error();
} catch {
  storageError = "无法读取本浏览器的保存项。仍可计算补量和验证当前配置。";
}

function launchOptions(value = "0") {
  const spec = boot.presets[preset.value];
  launch.replaceChildren();
  function group(label, items) {
    if (!items.length) return;
    const node = element("optgroup");
    node.label = label;
    for (const [title, key] of items) node.append(new Option(title, key));
    launch.append(node);
  }
  group("启动预设 · 保留当前数据", spec.launches.map((opt, i) => [controls.title(opt, i), String(i)]));
  if (spec.custom_launch || spec.resizable || value === "custom") {
    launch.add(new Option("自定义配置", "custom"));
  }
  group("我的配置 · 恢复全部参数", saved.flatMap((item, i) => item.values.preset === preset.value
    ? [[item.name, "saved-" + i]] : []));
  const recent = [...history.values()].filter(r => r.values.preset === preset.value).reverse();
  group("本页记录 · 恢复参数与结果", recent.map(r => [
    r.name + " · " + launchName(r.values), "record-" + r.id]));
  launch.value = value;
  launch.disabled = launch.options.length === 1;
}

function restoreConditions(opts = {}) {
  const tr = opts.translation;
  const flags = {mapping: opts.mapping, supply: opts.supply, translation: tr,
    fixed_warp_assignment: opts.fixed_warp_assignment, target_read_coverage: opts.target_read_coverage,
    cold: tr?.initial_hits === 0, warp_order: tr?.order === "warp"};
  const values = {groups: opts.mapping?.groups, ways: opts.mapping?.ways, slices: opts.mapping?.slices,
    mapping_line_bytes: opts.mapping?.line_bytes, slice_capacity: opts.slice_capacity,
    eviction_min: opts.eviction_min, domains: opts.supply?.domains, capacity_bytes: opts.supply?.capacity_bytes,
    window_bytes: tr?.window_bytes, capacity: tr?.capacity, interference: tr?.interference,
    external_windows: tr?.external_windows};
  for (const input of conditions.querySelectorAll("input")) {
    if (input.type === "checkbox") input.checked = Boolean(flags[input.name]);
    else input.value = values[input.name] ?? "";
  }
  syncConditions();
}

function loadPreset(name, entry, choice = "0") {
  preset.value = name;
  const spec = boot.presets[name];
  const values = entry?.values ?? {};
  const scalar = {f4: "FP32", i4: "INT32", u4: "UINT32"}[spec.dtype] || spec.dtype;
  const target = spec.target ? spec.target + " · " + scalar : "无独立行距";
  $("#scope").replaceChildren(new Option("单核 · " + target));
  setText("#kernel-id", spec.suite + " / " + spec.kernel + (spec.source ? " · " + spec.source : ""));
  setText("#launch-limit", [spec.reason, spec.stage_parameter ? "" : spec.note].filter(Boolean).join(" "));
  setText("#launch-help", spec.kernel + " · " + target);
  for (const [key, initial] of Object.entries({base: 0, max_pad: 64, sector_bytes: 32, line_bytes: 128})) {
    field(key).value = values[key] ?? initial;
    field(key).disabled = !spec.target;
  }
  controls.load(spec, values, entry?.mode);
  restoreConditions(values.conditions);
  launchOptions(choice);
  configNote(choice.startsWith("saved-") ? entry : null);
}

function payload() {
  const request = {preset: preset.value, ...controls.values()};
  if (boot.presets[preset.value].target) {
    for (const key of ["rows", "width", "max_pad", "sector_bytes", "line_bytes"]) {
      request[key] = field(key).valueAsNumber;
    }
    request.base = field("base").value;
    const opts = assumptions();
    if (Object.keys(opts).length) request.conditions = opts;
  }
  return request;
}

function configNote(item = null, message = "") {
  currentSaved = item;
  const note = message || (item ? "已载入「" + item.name + "」。修改不会覆盖保存项。" : storageError);
  $("#active-config").hidden = !note;
  setText("#config-note", note);
  $("#delete-config").hidden = !item;
}

const dialog = $("#config-dialog");
let deleting = false;
function openDialog(remove) {
  deleting = remove;
  const name = $("#config-name");
  $("#config-error").hidden = true;
  $("#config-label").hidden = name.disabled = remove;
  setText("#config-title", remove ? "删除保存项" : "保存配置");
  setText("#confirm-config", remove ? "删除" : "保存");
  setText("#config-description", remove ? "删除「" + currentSaved.name + "」？本页的计算和实验记录仍会保留。" :
    "参数保存在当前浏览器和工作台地址下。再次载入时，可重新计算或选择真机验证。");
  name.value = remove ? "" : (label(activeRow.values) + " · " + launchName(activeRow.values)).slice(0, 48);
  dialog.showModal();
  if (!remove) name.select();
}

$("#cancel-config").addEventListener("click", () => dialog.close());
$("#delete-config").addEventListener("click", () => openDialog(true));
$("#config-form").addEventListener("submit", event => {
  event.preventDefault();
  try {
    if (storageError) throw new Error(storageError);
    const name = $("#config-name").value.trim();
    const entry = deleting ? null : {name, values: activeRow.values, mode: controls.mode.value};
    if (!deleting && !name) throw new Error("请填写配置名称。");
    if (!deleting && saved.some(s => s.values.preset === preset.value && s.name === name))
      throw new Error("该算子已有同名配置，请使用其他名称。");
    const next = deleting ? saved.filter(s => s !== currentSaved) : [...saved, entry];
    if (JSON.stringify(JSON.parse(localStorage.getItem(storageKey) || "[]")) !== JSON.stringify(saved))
      throw new Error("其他窗口已修改保存项。请先下载需要保留的记录，再刷新页面。");
    localStorage.setItem(storageKey, JSON.stringify(next));
    saved = next;
    if (activeRow) {
      activeRow.name = entry?.name ?? activeRow.defaultName;
      showRow(activeRow);
    }
    configNote(entry, deleting ? "已删除保存项。当前参数仍可编辑。" : "已保存「" + name + "」。");
    launchOptions(deleting ? "custom" : "saved-" + (saved.length - 1));
    dialog.close();
  } catch (failure) {
    setText("#config-error", failure.name === "QuotaExceededError" ? "存储空间不足，请先删除不用的保存项。" : failure.message);
    $("#config-error").hidden = false;
  }
});

function renderMeasurement(data) {
  const m = data.measurement;
  const paired = m.rounds > 0;
  const table = element("table");
  const body = table.createTBody();
  const rows = paired ? [
    ["pad0 耗时中位数", m.baseline_us.toFixed(3) + " µs"],
    ["pad" + data.pad + " 耗时中位数", m.candidate_us.toFixed(3) + " µs"],
    ["配对节时中位数", m.saved_us.toFixed(3) + " µs"],
  ] : [["原布局单次校验耗时", m.baseline_check_us.toFixed(3) + " µs"]];
  if (paired && m.process_saved_pct) {
    rows.push(["各进程节时率中位数", m.process_saved_pct.map(x => x.toFixed(3) + "%").join(" / ")]);
  }
  rows.push(["GPU", m.device.device]);
  for (const [name, value] of rows) {
    const row = body.insertRow();
    row.append(element("th", "", name), element("td", "", value));
  }
  $("#timing").replaceChildren(table);
  const checks = $("#timing-evidence");
  checks.replaceChildren();
  checks.hidden = !data.timing_sensitivity;
  if (!checks.hidden) timingBounds(checks, data.timing_sensitivity);
  if (paired && m.paired_range_us) {
    $("#timing").append(element("p", "limits", "配对节时范围 " +
      m.paired_range_us.map(x => x.toFixed(3)).join(" 至 ") + " µs。" + m.explanation));
  }
}

function clearResults() {
  lastResult = null;
  pending();
  for (const id of ["#receipt-switch", "#pad-result", "#map-proof", "#measurement", "#counters", "#explanation"]) {
    $(id).hidden = true;
  }
}

function renderComparison(data) {
  // The proof lists the baseline and the selected layout, not a dense pad array.
  const {layouts} = data.stability;
  const table = element("table");
  const head = table.createTHead().insertRow();
  for (const title of ["选值指标", ...layouts.map(item => "pad" + item.pad)]) {
    const cell = element("th", "", title);
    cell.scope = "col";
    head.append(cell);
  }
  const body = table.createTBody();
  const metrics = ["warp 读扇区", "warp 写扇区", "线程去重读扇区合计", "线程去重写扇区合计",
    "warp 读缓存行", "warp 写缓存行", "D · 二进制低位", "D · 组取模", "D · 片取模", "D · 组异或", "D · 片异或"];
  const fields = ["binary", "group_mod", "slice_mod", "group_xor", "slice_xor"];
  const declarations=data.access_proof.geometries;
  const labels=metrics.slice(0,7);
  for (const [index] of declarations.entries()) {
    labels.push(...metrics.slice(7).map(t=>declarations.length>1?"结构 "+(index+1)+" · "+t:t));
  }
  labels.forEach((title, i) => {
    const row = body.insertRow();
    const name = element("th", "", title);
    name.scope = "row";
    row.append(name);
    for (const item of layouts) {
      const d=item.resource_D;
      const group=d.per_geometry?.[Math.floor((i-7)/4)] ?? d;
      const value=i<6 ? item.six[i] : i===6 ? d.binary : group[fields[1+((i-7)%4)]];
      row.append(element("td","",numbers.format(value)));
    }
  });
  $("#bound-table").replaceChildren(table);
}

const pitchAudit = createAudit({request, saveJSON, element, messageFor, current: () => lastResult});
function renderAccess(data) {
  pitchAudit.reset(data);
  const proof = data.access_proof;
  const input = data.access_input;
  const notes = $("#map-notes");
  $("#map-proof").hidden = false;
  $("#access-status").hidden = data.pad !== 0;
  $("#download-input").hidden = !input;
  $("#download-maps").hidden = false;

  notes.replaceChildren();
  if (!input) {
    setText("#map-summary", "无独立行距");
    notes.append(element("p", "", data.reason));
    return;
  }
  setText("#map-summary", (data.parameters?.preset || input.matrix.name || "自定义表达式")+" · pad"+data.pad+" · "+reason(proof) + " · Grid " + dims(input.grid) + " · Block " + dims(input.block) +
    " · " + proof.maps + " 种访存映射 · 行距 " + numbers.format(data.pitch_elements) + " 个元素" +
    " · 补量上限 "+data.max_pad);
  for (const sentence of proof.notes) notes.append(element("p", "", sentence));
  renderComparison(data);
  const v = proof.V;
  setText("#projection-info", "S = " + data.sector_bytes + " B，L = " + data.line_bytes +
    " B。表中前六项为全启动合计。线程扇区总数按读写分别保护。" +
    (v.per_request ? "每个请求的扇区和行计数均未增长。" :
     v.role_transport ? "有请求增长，同一映射内仍可逐对配平。" : "存在请求增长，具体代价见上方证明。"));
  const hasReads = input.accesses.some(op => op.kind === "ld");
  const growth = proof.window_delta_B == null
    ? numbers.format(proof.window_delta_lower_B) + " 至 " + numbers.format(proof.window_delta_upper_B)
    : numbers.format(proof.window_delta_B);
  setText("#window-proof", hasReads
    ? "Q 比较各请求规模的最坏读足迹和各预算的最坏放置缺口。允许增量 " +
      numbers.format(proof.allowance_lines) + " 行（" + numbers.format(proof.allowance_bytes) +
      " B）。同一请求子集的最大足迹增长为 " + growth + " B。"
    : "无目标读请求，读额度为零。");
  const declarations=proof.geometries.map(h=>h.groups+" 组、"+h.ways+" 路、"+h.slices+" 片");
  setText("#spread-info", (declarations.length ?
    (data.geometry_basis==="reference"?"参考结构":"声明结构")+"为 "+declarations.join(" 和 ")+"。":
    "未声明组片结构，保留二进制低位保护。")+
    "请求量等价时，读界 Q 与集中度 D 均不增，且 Q 或具名组片项至少一项下降，才构成资源严格改善。");
}

function syncJobs() {
  const invalid = !$("#launch-error").hidden || !!form.querySelector(":invalid");
  const draft = !invalid && !activeRow && boot.presets[preset.value].target ? payload() : null;
  const limit = activeRow?.limit || (draft ? liveLimit(draft) : "");
  $("#run").disabled = busy || invalid || Boolean(limit);
  $("#profile").disabled = busy || !presetResult || Boolean(limit);
  for (const id of ["#run-limit", "#live-limit"]) {
    setText(id, limit);
    $(id).hidden = !limit;
  }
}

function render(data) {
  const custom = !data.parameters;
  setText("#pad-value", data.pad ?? data.access_proof.label);
  renderAccess(data);
  $("#pad-unit").hidden = data.pad === null;
  $("#pad-result").classList.toggle("limited", data.pad === null);
  const units = $("#selection-units");
  units.hidden = !data.stability || (data.sector_bytes === 32 && data.line_bytes === 128);
  if (!units.hidden) {
    units.textContent = "选值按 " + data.sector_bytes + " B 扇区和 " + data.line_bytes +
      " B 缓存行计算。";
  }
  const compare = !custom && data.pad > 0;
  const m = data.measurement;
  const showRatio = compare && m?.rounds > 0 && Number.isFinite(m.speedup) && m.speedup > 0;
  const badge = $("#pad-speedup");
  badge.hidden = !showRatio;
  badge.textContent = "";
  const bar = $("#pad-result");
  bar.dataset.direction = showRatio ? m.direction : "";
  if (showRatio) {
    const ratio = m.speedup.toFixed(4) + "×";
    badge.textContent = m.direction === "faster"
      ? "实测加速 " + ratio
      : "实测" + m.verdict + " · 加速比 " + ratio;
    if (Number.isFinite(m.saved_pct)) badge.textContent += " · 节时率 " +
      (m.saved_pct > 0 ? "+" : "") + m.saved_pct.toFixed(2) + "%";
  }
  bar.hidden = false;
  lastResult = data;
  present(data);
  if (custom) {
    mapsResult = data;
    for (const id of ["#measurement", "#counters", "#explanation"]) $(id).hidden = true;
    return;
  }
  presetResult = data;
  syncJobs();
  if (m) renderMeasurement(data);
  if (data.counters || m) renderCounters(data);
  $("#measurement").hidden = !m;
  $("#counters").hidden = !data.counters;
  $("#explanation").hidden = false;
  const mode = m ? "真机实验" : data.counters ? "仅采硬件计数" : "静态推导，尚无本次实测";
  setText("#layer-context", mode + " · " + data.kernel);
  const items=data.layers.map((text,i)=>layerBrief(data,i,layerNames[i],text));
  $("#layers").replaceChildren(...items);
  showOrderEvidence($("#layer-evidence"),data.four_layers);
  presentLayers(data);
}

async function request(path, data) {
  const response = await fetch(path, data === undefined ? {} : {
    method: "POST", headers: {"Content-Type":"application/json"}, body: typeof data === "string" ? data : JSON.stringify(data)
  });
  const json = await response.json();
  if (!response.ok) throw new Error(json.error || "请求失败，请检查本地服务。");
  return json;
}

function messageFor(failure) {
  return failure instanceof TypeError ? "连接服务失败，请检查本地服务。" : failure.message;
}

function showError(failure) {
  error.textContent = messageFor(failure);
  error.hidden = false;
  state.hidden = true;
}

function lock(value) {
  busy = form.inert = value;
  for (const control of modeButtons) control.disabled = value;
  syncJobs();
}

function forgetExport() {
  // Never silently replace a caller's hand-edited coordinates.
  if (loadedPresetInput !== null && editor.value === loadedPresetInput) {
    editor.value = "";
    mapsResult = loadedPresetInput = null;
  }
}

function rowKey(values) {
  // Preserve addresses larger than Number.MAX_SAFE_INTEGER.
  const base = values.base;
  if (base && /^(?:0[xX][a-fA-F0-9]{1,16}|[0-9]{1,20})$/.test(base))
    return JSON.stringify({...values, base: String(BigInt(base))});
  return JSON.stringify(values);
}

function showRow(row, kind = row.latest) {
  activeRow = row;
  render(row[kind]);
  $("#receipt-switch").hidden = !row.timing && !row.profile;
  setText("#receipt-title", row.name + " · " + label(row.analysis.parameters) + " · " + launchName(row.values));
  $("#view-timing").hidden = !row.timing || kind === "timing";
  $("#view-profile").hidden = !row.profile || kind === "profile";
}

function dirty() {
  forgetExport();
  activeRow = presetResult = null;
  clearResults();
  syncJobs();
  error.hidden = state.hidden = true;
  if (!$("#launch-error").hidden || form.querySelector(":invalid")) return;
  const previous = history.get(rowKey(payload()));
  if (previous) showRow(previous);
}

function reopen(row) {
  if (busy) return;
  loadPreset(row.values.preset, row, "record-" + row.id);
  dirty();
  if (row.latest === "analysis") {
    go("calculate");
    focusAnswer();
  } else openAnalysis();
}

function configurationName(p) {
  const spec = boot.presets[p.preset];
  const origin = spec.launches[0];
  const pos = spec.stage_parameter;
  const original = p.width === spec.width && p.rows === spec.rows &&
    (!pos || p[pos.key] === pos.default) && !p.conditions && !p.sector_bytes && !p.line_bytes &&
    p.base === 0 && p.max_pad === 64 && launchName(p) === launchName(origin);
  if (original) return "原始配置";
  const count = [...history.values()].filter(r => r.values.preset === p.preset && r.defaultName !== "原始配置").length;
  return "配置 " + (count + 1);
}

async function calculate(action = "initial") {
  if (busy || !$("#launch-error").hidden || !form.reportValidity()) return;
  const values = payload();
  const key = rowKey(values);
  let row = history.get(key);
  error.hidden = true;
  if (!row) {
    lock(true);
    loading("正在按当前配置计算补量…");
    try {
      const report = await request("/api/analyze", values);
      const p = report.parameters;
      const id = history.size + 1;
      const defaultName = configurationName(p);
      const name = currentSaved?.name || defaultName;
      const limit = report.pad == null && report.target ? "未取得可用补量。" : liveLimit(p);
      row = {values, id, name, defaultName, mode: controls.mode.value, analysis: report,
        latest: "analysis", limit};
      history.set(key, row);
      launchOptions(launch.value);
    } catch (failure) {
      showError(failure);
      return;
    } finally {
      lock(false);
    }
  }
  state.hidden = true;
  row.mode = controls.mode.value;
  showRow(row);
  if (action === "calculate") focusAnswer();
  if (action === "save") openDialog(false);
  return row;
}

async function deviceJob(row, kind, progress) {
  const endpoint = kind === "profile" ? "/api/profile" : "/api/run";
  // Post the validated snapshot, not the editor's current controls.
  let job = await request(endpoint, row.analysis.parameters);
  while (job.status === "running") {
    progress(job.message);
    await new Promise(resolve => setTimeout(resolve, 500));
    job = await request("/api/jobs/" + job.id);
  }
  if (job.status !== "done") throw new Error(job.message || "任务未完成。");
  const result = job.result;
  if (JSON.stringify(result.parameters) !== JSON.stringify(row.analysis.parameters) || result.pad !== row.analysis.pad)
    throw new Error("返回配置或补量与提交记录不一致，已拒绝该结果。");
  return result;
}

async function runJob(row, kind) {
  if (busy || !row || row.limit || form.hidden) return;
  if (row !== activeRow || rowKey(payload()) !== rowKey(row.values)) return dirty();
  lock(true);
  error.hidden = true;
  const title = kind === "profile" ? "独立采集" : "真机验证";
  const progress = text => loading(title + " · " + row.values.preset + " · " + text);
  try {
    progress("正在校验配置与选值证明…");
    const report = await deviceJob(row, kind, progress);
    row[kind] = report;
    row.latest = kind;
    showRow(row);
    if (kind === "timing") openAnalysis();
  } catch (failure) {
    const kept = row[kind] ? "已保留上次成功记录。" : "";
    showError(new Error(title + "失败。" + messageFor(failure) + kept));
  } finally {
    state.hidden = true;
    lock(false);
  }
}

for (const suite of ["PolyBench/GPU", "Rodinia"]) {
  const group = element("optgroup");
  group.label = suite;
  for (const [name, data] of Object.entries(boot.presets)) {
    if (data.suite === suite) group.append(new Option(name, name));
  }
  preset.append(group);
}
loadPreset("BICG");
preset.addEventListener("change", () => { loadPreset(preset.value); dirty(); });
launch.addEventListener("change", () => {
  const value = launch.value;
  if (value.startsWith("saved-")) {
    loadPreset(preset.value, saved[Number(value.slice(6))], value);
  } else if (value.startsWith("record-")) {
    const row = [...history.values()].find(r => r.id === Number(value.slice(7)));
    return reopen(row);
  } else {
    configNote();
    if (value === "custom") {
      const input = controls.spec.custom_launch ? field("block_x") : field("width");
      input.focus();
      input.select();
    } else controls.useLaunch(Number(value));
  }
  dirty();
});
$("#reset-config").addEventListener("click", () => { loadPreset(preset.value); dirty(); });
$("#accept-advanced").addEventListener("click",() => {
  const invalid=$("#advanced").querySelector("input:invalid");
  if (invalid) { revealAdvanced(invalid); invalid.reportValidity(); return; }
  $("#advanced").close();
});
$("#reset-advanced").addEventListener("click",() => {
  for (const [key,value] of Object.entries({base:0, sector_bytes:32, line_bytes:128})) field(key).value=value;
  restoreConditions();
  configNote();
  launchOptions("custom");
  dirty();
});
$("#save-config").addEventListener("click", () => calculate("save"));
$("#view-timing").addEventListener("click", () => showRow(activeRow, "timing"));
$("#view-profile").addEventListener("click", () => showRow(activeRow, "profile"));
form.addEventListener("input", event => {
  if (event.target === preset || event.target === launch) return;
  configNote();
  if (event.target.closest("#advanced")) syncConditions();
  controls.refresh(event.target.name);
  if (launch.value !== "custom" || ["width", "rows"].includes(event.target.name)) launchOptions("custom");
  dirty();
});
form.addEventListener("invalid", event => {
  if (!event.target.closest("#advanced")) return;
  if ($("#advanced").querySelector("input:invalid")===event.target) revealAdvanced(event.target);
}, true);
form.addEventListener("submit", async event => {
  event.preventDefault();
  if ($("#advanced").open) { $("#accept-advanced").click(); return; }
  const id = event.submitter?.id;
  if (id === "run") {
    // Validate edits before submitting exactly one resolved launch.
    const row = await calculate("verify");
    if (row) await runJob(row, "timing");
  } else if (id === "profile") await runJob(activeRow, "profile");
  else await calculate(id || "calculate");
});

function editMaps() {
  mapsResult = null;
  editor.removeAttribute("aria-invalid");
  clearResults();
  error.hidden = state.hidden = true;
}

function formatAccess(input) {
  // Keep matrix dimensions and the address maps visible in the same viewport.
  const entry = v => {
    if (Array.isArray(v)) return "[" + v.map(x => JSON.stringify(x)).join(", ") + "]";
    if (v && typeof v === "object") {
      const pairs = Object.entries(v).map(([k, x]) => JSON.stringify(k) + ": " + JSON.stringify(x));
      return "{" + pairs.join(", ") + "}";
    }
    return JSON.stringify(v);
  };
  const lines = Object.entries(input).map(([key, value]) => {
    const encoded = key === "accesses"
      ? "[\n    " + value.map(entry).join(",\n    ") + "\n  ]" : entry(value);
    return "  " + JSON.stringify(key) + ": " + encoded;
  });
  return "{\n" + lines.join(",\n") + "\n}";
}

async function workWithMaps(load) {
  if (busy) return;
  const unlock = [...mapForm.elements, ...modeButtons].filter(control => !control.disabled);
  busy = true;
  for (const control of unlock) control.disabled = true;
  error.hidden = true;
  loading(load ? "正在读取预设的访存映射…" : "正在核对访存映射与选值依据…");
  try {
    if (load) {
      const input = presetResult?.access_input || await request("/api/accesses", payload());
      editor.value = formatAccess(input);
      loadedPresetInput = editor.value;
      editor.scrollTop = 0;
      editMaps();
    } else {
      clearResults();
      const data = await request("/api/analyze", editor.value);
      if (!data.access_input || data.parameters) throw new Error("请输入独立访存映射。");
      render(data);
      focusAnswer();
    }
  } catch (failure) {
    error.textContent = failure instanceof TypeError ? "连接服务失败，请检查本地服务。" : failure.message;
    error.hidden = false;
    if (!load) editor.setAttribute("aria-invalid", "true");
  } finally {
    state.hidden = true;
    for (const control of unlock) control.disabled = false;
    busy = false;
    if (editor.hasAttribute("aria-invalid")) editor.focus();
  }
}

function switchMode(custom) {
  if (busy || custom === form.hidden) return;
  form.hidden = custom;
  mapForm.hidden = !custom;
  modeButtons[0].setAttribute("aria-pressed", String(!custom));
  modeButtons[1].setAttribute("aria-pressed", String(custom));
  clearResults();
  error.hidden = state.hidden = true;
  const saved = custom ? mapsResult : presetResult;
  if (!custom && activeRow) showRow(activeRow);
  else if (saved) render(saved);
  if (!custom) return;
  const target = boot.presets[preset.value].target;
  $("#load-maps").disabled = !target;
  setText("#load-maps", target ? "载入 " + preset.value + " 当前配置" : "当前预设无独立行距");
  if (!editor.value && target) workWithMaps(true);
}

modeButtons[0].addEventListener("click", () => switchMode(false));
modeButtons[1].addEventListener("click", () => switchMode(true));
$("#load-maps").addEventListener("click", () => workWithMaps(true));
mapForm.addEventListener("input", editMaps);
mapForm.addEventListener("submit", event => {
  event.preventDefault();
  workWithMaps(false);
});

function saveJSON(value, prefix) {
  const file = new Blob([JSON.stringify(value, null, 2)], {type: "application/json"});
  const link = element("a");
  link.href = URL.createObjectURL(file);
  link.download = prefix + "-" + Date.now() + ".json";
  link.click();
  setTimeout(() => URL.revokeObjectURL(link.href), 1000);
}

function downloadReport(event) {
  if (!lastResult) return;
  const input = event.currentTarget.id === "download-input";
  const suffix = lastResult.measurement ? "" : lastResult.counters ? "-profile" : "-static";
  const name = lastResult.parameters?.preset || "matrix";
  saveJSON(input ? lastResult.access_input : lastResult, name + (input ? "-accesses" : suffix));
}
$("#export-short").addEventListener("click",downloadReport);
$("#download-input").addEventListener("click", downloadReport);
$("#download-maps").addEventListener("click", downloadReport);
$("#download").addEventListener("click", downloadReport);
$("#download-analysis").addEventListener("click", downloadReport);
calculate();
