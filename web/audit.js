// Read-only structural comparisons. Neither execution nor timing uses this form.
const fmt = value => new Intl.NumberFormat("zh-CN").format(value);
const names = {
  unchanged: "原布局", one_element: "加一元素", sector_aligned: "扇区对齐",
  line_aligned: "缓存行对齐", one_line: "加一缓存行", odd_lines: "奇数个缓存行",
  requested: "附加", selected: "推荐"
};
const dimensions = {
  warp_sectors_ld: "warp 读扇区", warp_sectors_st: "warp 写扇区",
  thread_sectors_ld: "线程读扇区", thread_sectors_st: "线程写扇区",
  warp_lines_ld: "warp 读行", warp_lines_st: "warp 写行"
};
const fields = {
  binary: "二进制", group_mod: "组取模", slice_mod: "片取模",
  group_xor: "组异或", slice_xor: "片异或"
};

function evidence(row, proof, base) {
  if (proof?.type === "role_deficit") {
    const gates = proof.frontier.map(([s, h]) => "扇区 ≥ " + s + " 且行 ≥ " + h).join("，或");
    return (proof.direction === "ld" ? "读" : "写") + "映射 #" + (proof.role + 1) + " 中，" +
      gates + "。供给 " + fmt(proof.baseline) + "，需求 " + fmt(proof.candidate) +
      "，至少 " + fmt(proof.minimum_unmatched) + " 条无法匹配。";
  }
  if (proof?.type === "placement_deficit") {
    return (proof.family === "mod" ? "取模" : "带内置换") + "，每组 " + proof.ways +
      " 路、每片 " + proof.slice_lines + " 行可用时，最坏缺口 " +
      fmt(proof.baseline) + " → " + fmt(proof.candidate) + " 行。";
  }
  if (proof?.type === "cardinality_deficit" && row.first !== "V") {
    return (proof.at === "full" ? "完整读窗口" : "至多 " + proof.at + " 条请求") +
      "，最坏足迹多 " + fmt(proof.allowance_lower_bound_lines) + " 行。";
  }
  if (row.V?.increases) {
    return Object.entries(row.V.increases).map(([k, pair]) =>
      (dimensions[k] || k) + " " + pair.map(fmt).join(" → ")).join("，");
  }
  if (row.V?.method === "sum_of_CTA_unions") {
    return "warp 读行下界 " + fmt(row.V.candidate_warp_lines_lower) +
      "，已超过原布局 " + fmt(row.V.baseline_warp_lines) + "。";
  }
  if (!row.pad) return "保留物理行距 " + fmt(row.pitch_elements) + " 个元素。";
  if (row.D && base.D) {
    const vector = obj => [obj.binary,...(obj.per_geometry??[obj]).flatMap(d=>
      [d.group_mod,d.slice_mod,d.group_xor,d.slice_xor])];
    const old=vector(base.D), after=vector(row.D);
    const changes=old.flatMap((v,i)=>{
      const name=Object.values(fields)[i ? 1+(i-1)%4:0];
      const scope=i && after.length>5 ? "结构 "+Math.ceil(i/4)+" " : "";
      return v===after[i]?[]:[scope+name+" "+v+" → "+after[i]];
    });
    return changes.length ? changes.join("，") : "集中度各项与原布局相同。";
  }
  return "见下载的逐项证据。";
}

function label(row) {
  if (row.R_candidate && row.D_vs_base==="equal" && row.V?.relation==="equivalent")
    return "Q 严格改善";
  const wording = {identity:"基准",V:"V 未通过",Q:"Q₀ 足迹增长",placement:"Q₀ 放置缺口增长",
    V_strict:"V 严格改善",D_strict:"D 严格改善",D_binary_only:"仅二进制改善",
    D_equal:"V、D 持平",D_unprotected:"D 有分量增长"};
  return wording[row.first] || row.first;
}

function comparison(row) {
  const other = "pad" + row.by;
  if (row.reason === "chosen") return "本阶段选中";
  if (row.reason === "minimum") return "保留最小代表。";
  if (row.reason === "storage") return other+" 分配更少，节省 "+fmt(row.extra_bytes)+" B。";
  if (row.reason === "allowance") return other+" 的读额度更小，为 "+fmt(row.other_lines)+" 行。";
  const labels={V:"请求量", R:"读界或集中度", totals:"块内合计", growth:"块内增长"};
  return other+" 的"+(labels[row.reason] || row.reason)+"严格改善。";
}

export function createAudit({request, saveJSON, element, messageFor, current}) {
  const node = id => document.getElementById("audit-" + id);
  const field = node("pad"), run = node("run"), status = node("status");
  const download = node("export"), report = node("report");
  let sequence = 0, result;

  function clear() {
    ++sequence;
    result = null;
    download.hidden = report.hidden = true;
    run.disabled = field.disabled = false;
    status.textContent = "";
    node("rows").replaceChildren();
    node("ties").replaceChildren();
    node("ranks").open = false;
  }

  function render(data) {
    const p = data.access_proof, info = data.comparisons;
    const gaps = new Map(info.witnesses.map(item => [item.pad, item]));
    const table = element("table");
    const head = table.createTHead().insertRow();
    for (const text of ["补量", "来源", "对原布局", "关键证据", "额外字节"]) {
      const cell = element("th", "", text);
      cell.scope = "col";
      head.append(cell);
    }
    const body = table.createTBody();
    for (const row of info.rows) {
      const tr = body.insertRow();
      const selected = row.pad === data.pad;
      const id = element("th", "", "pad" + row.pad);
      id.scope = "row";
      tr.classList.toggle("audit-choice", selected);
      const rules = row.rules.map(k => names[k] || k).join("、");
      tr.append(id, element("td","",rules), element("td","",label(row)),
        element("td","",evidence(row, gaps.get(row.pad), info.rows[0])),
        element("td","",fmt(row.extra_storage_bytes)));
    }
    node("rows").replaceChildren(table);
    const outside = Object.entries(info.outside_limit).map(([k,n]) => names[k] + "（" + n + "）");
    node("note").textContent = "对照以原布局为基准。最终选值还考虑重复读、位置、写独占和块内共享，允许的读增量为 " + fmt(p.allowance_lines) +
      " 行。对照不参与推荐，也不表示实际快慢。" +
      (outside.length ? " 超出上限已略过 " + outside.join("、") + "。" : "");
    status.textContent = "V 主值 " + p.primary_pad + " → Q、D 参照 " + p.reference_pad +
      " → H 后 " + p.after_H + " → 最终 " + data.pad;
    const votes = info.decisions;
    node("ranks").hidden = !votes.length;
    if (votes.length) {
      const ledger = element("table");
      const first = ledger.createTHead().insertRow();
      for (const caption of ["阶段", "补量", "读额度（行）", "本阶段结果"]) {
        const cell = element("th", "", caption);
        cell.scope = "col";
        first.append(cell);
      }
      const group = ledger.createTBody();
      for (const vote of votes) {
        for (const item of vote.rows) {
          const tr = group.insertRow();
          const stage = ({R:"Q 与 D",supplement:"位置与独占",block_footprint:"块内足迹",co_location:"共享关系"})[vote.stage] || vote.stage;
          tr.classList.toggle("audit-choice", item.reason === "chosen");
          const name = element("th", "", "pad" + item.pad);
          name.scope = "row";
          tr.append(element("td","",stage), name, element("td","",item.allowance_lines == null ? "—" : fmt(item.allowance_lines)),
            element("td","",comparison(item)));
        }
      }
      node("ties").replaceChildren(ledger);
    }
    report.hidden = download.hidden = false;
  }

  field.addEventListener("input", clear);
  run.addEventListener("click", async () => {
    const origin = current();
    if (!origin?.access_input || !field.reportValidity()) return;
    clear();
    const active = sequence;
    const args = {config: origin.parameters || origin.access_input};
    if (field.value !== "") args.pad = field.valueAsNumber;
    field.disabled = run.disabled = true;
    status.textContent = "正在复算当前配置与对照补量…";
    try {
      const data = await request("/api/audit", args);
      if (active !== sequence || current() !== origin) return;
      if (data.pad !== origin.pad) throw new Error("推荐值发生变化，请先重新选值。");
      render(data);
      result = data;
    } catch (failure) {
      if (active === sequence) status.textContent = messageFor(failure);
    } finally {
      if (active === sequence) field.disabled = run.disabled = false;
    }
  });
  field.addEventListener("keydown", event => {
    if (event.key === "Enter") {
      event.preventDefault();
      run.click();
    }
  });
  download.addEventListener("click", () => {
    if (result) saveJSON(result, "padding-audit");
  });
  return {reset(data) {
    clear();
    field.value = "";
    field.max = String(data.max_pad ?? data.access_input?.max_pad ?? 64);
    field.placeholder = "0 – " + field.max;
  }};
}
