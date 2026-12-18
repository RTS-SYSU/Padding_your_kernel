const $ = (selector) => document.querySelector(selector);
const form = $("#inputs");
const preset = $("#preset");
const launch = $("#launch");
const state = $("#run-state");
const error = $("#form-error");
const conditions = $("#conditions");
const boot = JSON.parse($("#bootstrap").textContent);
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

function launchOptions(selected = 0) {
  const spec = boot.presets[preset.value];
  launch.replaceChildren();
  const rows = Number(field("rows").value);
  for (const [index, opt] of spec.launches.entries()) {
    const grid = spec.resizable && rows > 0 ? [Math.ceil(rows / opt.block[0]), 1] : opt.grid;
    const title = "grid " + dims(grid) + " · block " + dims(opt.block);
    launch.add(new Option(title + (index === 0 ? "（默认）" : ""), index));
  }
  if (spec.custom_launch) launch.add(new Option("自定义一维启动", "custom"));
  launch.value = String(selected);
  launch.disabled = launch.options.length === 1;
  if (launch.value !== "custom") applyLaunch();
}

function applyLaunch() {
  const spec = boot.presets[preset.value];
  const opt = spec.launches[launch.value];
  if (opt) {
    field("block").value = dims(opt.block);
    field("grid").value = spec.resizable ? Math.ceil(Number(field("rows").value)/opt.block[0]) : dims(opt.grid);
  } else {
    $(".advanced").open = true;
    field("block").focus();
    field("block").select();
  }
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
  const modulo = field("indexing").value === "modulo";
  const coverage = target && field("target_read_coverage").checked;
  const translation = target && field("translation").checked;
  const model = translation && field("capacity").value !== "";
  show("#conditions", target);
  show("#mapping-options", mapping);
  show("#mapping-xor", mapping && !modulo);
  show("#mapping-modulo", mapping && modulo);
  show("#supply-options", coverage);
  show("#supply-fields", coverage && field("supply").checked);
  show("#translation-fields", translation);
  show("#translation-model", model);
  show("#interference-field", model && field("warp_order").checked);
  const enabled = conditions.querySelectorAll("input:enabled:checked").length;
  setText("#condition-state", enabled ? "· 已勾选 " + enabled + " 项" : "· 可选");
}

function assumptions() {
  const opts = {};
  const checked = name => !field(name).disabled && field(name).checked;
  const number = name => field(name).valueAsNumber;
  if (checked("mapping")) {
    opts.mapping = field("indexing").value === "modulo"
      ? {indexing: "modulo", groups: number("groups"), ways: number("ways"), line_bytes: number("line_bytes")}
      : "l1_xor_256x4_128b";
  }
  if (checked("target_read_coverage")) opts.target_read_coverage = true;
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

function loadPreset(name) {
  const spec = boot.presets[name];
  const scalar = {f4: "FP32", i4: "INT32", u4: "UINT32"}[spec.dtype];
  const target = spec.target ? spec.target + " · " + scalar : "无独立行距";
  $("#scope").replaceChildren(new Option("单核 · " + target));
  setText("#kernel-id", spec.suite + " / " + spec.kernel + (spec.source ? " · " + spec.source : ""));
  setText("#launch-limit", [spec.reason, spec.note].filter(Boolean).join(" "));
  setText("#launch-help", spec.kernel + " · " + target);
  for (const key of ["rows", "width"]) {
    const input = field(key);
    input.value = spec[key] ?? "";
    input.disabled = !spec.target;
    input.readOnly = !spec.resizable;
    input.max = spec.resizable ? spec.max_dim : 2147483647;
    input.placeholder = spec.target ? "" : "不适用";
  }
  for (const name of ["block","grid"]) {
    const input = field(name);
    input.type = spec.custom_launch ? "number" : "text";
    input.readOnly = !spec.custom_launch;
    input.min = 1;
    input.max = name === "block" ? 1024 : 1048576;
  }
  field("base").value = "0";
  field("max_pad").value = "64";
  field("base").disabled = field("max_pad").disabled = !spec.target;
  field("indexing").value = "l1_xor_256x4_128b";
  for (const input of conditions.querySelectorAll("input")) {
    if (input.type === "checkbox") input.checked = false;
    else {
      input.value = input.defaultValue;
      input.max = Number.MAX_SAFE_INTEGER;
    }
  }
  syncConditions();
  launchOptions();
}

function payload() {
  const spec = boot.presets[preset.value];
  const request = {preset: preset.value};
  if (spec.target) {
    for (const key of ["rows","width","max_pad","base"]) request[key] = field(key).value;
    const opts = assumptions();
    if (Object.keys(opts).length) request.conditions = opts;
  }
  if (spec.custom_launch) {
    request.block = field("block").value;
    request.grid = field("grid").value;
  } else {
    Object.assign(request, spec.launches[launch.value]);
  }
  return request;
}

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
  rows.push(["GPU", m.device.device]);
  for (const [name, value] of rows) {
    const row = body.insertRow();
    row.append(element("th", "", name), element("td", "", value));
  }
  $("#timing").replaceChildren(table);
}

function clearResults() {
  lastResult = null;
  for (const id of ["#pad-result", "#measurement", "#counters", "#explanation"]) {
    $(id).hidden = true;
  }
}

function render(data) {
  setText("#pad-value", data.pad ?? "不适用");
  $("#pad-unit").hidden = data.pad === null;
  $("#pad-result").classList.toggle("limited", data.pad === null);
  // Older servers can still send an unresolved verdict for a single layout.
  const compare = data.pad > 0;
  $("#pad-prior").hidden = $("#prior-reason").hidden = !compare;
  setText("#prior-verdict", compare ? (data.pre_run?.verdict ?? "未加载") : "");
  setText("#prior-reason", compare ? (data.pre_run?.explanation ?? "请重启本地服务以加载事前判断。") : "");
  const m = data.measurement;
  const showRatio = compare && m?.rounds > 0 && Number.isFinite(m.speedup) && m.speedup > 0;
  const badge = $("#pad-speedup");
  badge.hidden = !showRatio;
  badge.textContent = "";
  const bar = $("#pad-result");
  const priorDirection = compare ? data.pre_run?.direction : null;
  bar.dataset.direction = showRatio ? m.direction : (priorDirection ?? "");
  if (showRatio) {
    const ratio = m.speedup.toFixed(4) + "×";
    badge.textContent = m.direction === "faster"
      ? "实测加速 " + ratio
      : "实测" + m.verdict + " · 加速比 " + ratio;
  }
  bar.hidden = false;
  if (m) renderMeasurement(data);
  if (data.counters || m) renderCounters(data);
  $("#measurement").hidden = !m;
  $("#counters").hidden = !(data.counters || m);
  $("#download-analysis").hidden = Boolean(m);
  setText("#download-analysis", data.counters ? "下载计数报告" : "下载静态报告");
  setText("#layer-context", (m ? "真机实验" : data.counters ? "仅采硬件计数" : "静态分析") +
    " · " + data.parameters.preset + " · " + data.kernel);
  const items = data.layers.map((text, i) => {
    const li = element("li");
    li.append(element("h3", "", layerNames[i]), element("p", "", text));
    return li;
  });
  $("#layers").replaceChildren(...items);
  lastResult = data;
  $("#explanation").hidden = false;
}

async function request(path, data) {
  const response = await fetch(path, data === undefined ? {} : {
    method: "POST", headers: {"Content-Type":"application/json"}, body: JSON.stringify(data)
  });
  const json = await response.json();
  if (!response.ok) throw new Error(json.error || "请求失败，请检查本地服务。");
  return json;
}

async function execute(endpoint) {
  if (busy) return;
  const values = payload();
  const unlock = Array.from(form.elements).filter(control => !control.disabled);
  busy = true;
  for (const control of unlock) control.disabled = true;
  error.hidden = true;
  clearResults();
  loading(endpoint === "/api/profile" ? "正在准备采集硬件计数，跳过配对计时…" :
    endpoint ? "正在准备真机实验…" :
    values.conditions?.mapping ? "正在计算补量和缓存组映射…" : "正在计算补量…");
  try {
    // Show the static comparison even when the user goes straight to a run.
    render(await request("/api/analyze", values));
    if (endpoint) {
      let job = await request(endpoint, values);
      while (job.status === "running") {
        loading(job.message);
        await new Promise(resolve => setTimeout(resolve, 450));
        job = await request("/api/jobs/" + job.id);
      }
      if (job.status !== "done") throw new Error(job.message);
      render(job.result);
    }
    state.hidden = true;
    if (endpoint) $("#pad-result").scrollIntoView({block: "start"});
  } catch (failure) {
    error.textContent = failure instanceof TypeError ? "连接或结果解析失败，请检查本地服务。" : failure.message;
    error.hidden = false;
    state.hidden = true;
  } finally {
    for (const control of unlock) control.disabled = false;
    busy = false;
  }
}

function dirty() {
  clearResults();
  loading("参数已更改，请重新计算、采集计数或启动真机实验。");
  error.hidden = true;
}

for (const suite of ["PolyBench/GPU", "Rodinia"]) {
  const group = element("optgroup");
  group.label = suite;
  for (const [name, data] of Object.entries(boot.presets)) {
    if (data.suite === suite) group.append(new Option(name, name));
  }
  preset.append(group);
}
preset.value = "BICG";
loadPreset(preset.value);
preset.addEventListener("change", () => { loadPreset(preset.value); dirty(); });
launch.addEventListener("change", () => { applyLaunch(); dirty(); });
field("rows").addEventListener("input", () => {
  if (launch.value !== "custom") launchOptions(launch.value);
});
for (const name of ["block", "grid"]) {
  field(name).addEventListener("input", () => {
    launch.value = "custom";
    if (name === "block") field("grid").value = "";
  });
}
form.addEventListener("input", dirty);
conditions.addEventListener("input", syncConditions);
form.addEventListener("invalid", event => {
  const advanced = event.target.closest("details");
  if (advanced) advanced.open = true;
}, true);
form.addEventListener("submit", event => {
  event.preventDefault();
  const action = event.submitter?.id;
  execute(action === "profile" ? "/api/profile" : action === "run" ? "/api/run" : null);
});
function downloadReport() {
  if (!lastResult) return;
  const file = new Blob([JSON.stringify(lastResult, null, 2)], {type:"application/json"});
  const link = element("a");
  link.href = URL.createObjectURL(file);
  const suffix = lastResult.measurement ? "-" : lastResult.counters ? "-profile-" : "-static-";
  link.download = lastResult.parameters.preset + suffix + Date.now() + ".json";
  link.click();
  setTimeout(() => URL.revokeObjectURL(link.href), 1000);
}
$("#download").addEventListener("click", downloadReport);
$("#download-analysis").addEventListener("click", downloadReport);
execute();
