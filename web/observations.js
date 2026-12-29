// The optional report viewer never posts uploaded bytes or changes the selected layout.
const $ = selector => document.querySelector(selector);
const orders = {forward:"正序", reverse:"逆序"};
const direction = {increase:"增加",decrease:"减少",equal:"相同",opposite:"两序相反",unresolved:"未定"};
const timing = {faster:"加速",slower:"减速",unresolved:"方向未定"};
const format = value => {
  if (typeof value==="number" && !Number.isSafeInteger(value)) return "请核对原始精度";
  if (typeof value==="bigint" || Number.isSafeInteger(value) ||
      (typeof value==="string" && /^-?[0-9]+$/.test(value))) return BigInt(value).toLocaleString("zh-CN");
  return "未提供";
};
const interval = xs => Array.isArray(xs) && xs.length===2 ? "["+xs.map(format).join(", ")+"]" : "未定";
function node(name,value,klass="") {
  const item=document.createElement(name);
  if(value!==undefined) item.textContent=value;
  if(klass) item.className=klass;
  return item;
}
function table(headings, rows, caption) {
  const box=node("div",undefined,"table-region");
  box.tabIndex=0;
  box.setAttribute("role","region");
  box.setAttribute("aria-label",caption);
  const grid=node("table");
  const head=grid.createTHead().insertRow();
  for (const name of headings) {
    const cell=node("th",name);
    cell.scope="col";
    head.append(cell);
  }
  const body=grid.createTBody();
  for (const row of rows) {
    const cells=body.insertRow();
    const title=node("th",row[0]);
    title.scope="row";
    cells.append(title,...row.slice(1).map(t=>node("td",t)));
  }
  box.append(grid);
  return box;
}

// Values in this table come directly from this configuration's projection.
// Raw counters remain separate, even when they happen to equal a logical count.
export function layerBrief(data,index,label,description) {
  const li=node("li");
  li.append(node("h3",label));
  const geometry=data.geometry;
  if (!data.pad || !geometry?.flows) {
    li.append(node("p",description));
    return li;
  }
  const rows=[];
  function add(name,a,b) {
    if (a==null || b==null) return;
    const change=BigInt(b)-BigInt(a);
    rows.push([name,format(a),format(b),(change>0n?"+":"")+format(change)]);
  }
  for (const [k,flow] of Object.entries(geometry.flows)) {
    const kind=k==="ld"?"读":"写";
    for(const [unit,name] of [["32","扇区"],["128","行"]]) {
      const {baseline:a,candidate:b,instructions:s}=flow[unit];
      if (index===0) add(kind+name+"触及总数",a.touches,b.touches);
      if (index===1) add(kind+"涉及的不同"+name+"数",a.unique,b.unique);
      if (index===2) rows.push([kind+name,format(s.fewer),format(s.same),format(s.more)]);
    }
  }
  if(index===1 && data.four_layers?.cache?.reuse?.baseline) {
    const {baseline:a,candidate:b}=data.four_layers.cache.reuse;
    add("块内首次读扇区",a.cta_first,b.cta_first);
    add("块内重复读扇区",a.cta_repeat,b.cta_repeat);
  }
  if (index===3) {
    add("虚拟 4 KiB 窗口",...geometry.virtual_4k);
    add("额外分配字节",0,data.access_proof.extra_storage_bytes);
  }
  const notes=[
    "目标 "+data.target+" 的逻辑触及按 32 B 扇区与 128 B 行统计。机器指令的分组与执行次数仍需核实。",
    "块内首次与重复按扇区区分。重复触及只说明有复用机会，是否命中还取决于实际驻留情况。",
    "按每条逻辑请求触及的单位数分组。静态变化不能直接换算为等待周期。",
    "虚拟窗口数描述地址跨度。地址翻译与内存服务耗时仍需独立证据。"
  ];
  if(index===1 && !data.four_layers?.cache?.reuse?.baseline)
    notes[1]="目标没有读请求，写入涉及的不同区间数不能直接换算为写回量。";
  const headings=index===2?["请求类别","减少","持平","增加"]:["静态投影","pad0","pad"+data.pad,"变化"];
  if(rows.length) li.append(table(headings,rows,label+" · 逻辑投影"));
  li.append(node("p",notes[index],"limits"));
  const detail=node("details");
  detail.append(node("summary",data.counters?"完整推导与观测":"完整推导"),node("p",description));
  li.append(detail);
  return li;
}

export function waitTables(root,link) {
  root.replaceChildren();
  root.hidden=true;
  if(!link?.orders) return;
  const rows=[],notes=[];
  for (const [key, label] of Object.entries(orders)) {
    const sample=link.orders[key];
    if (!sample) continue;
    if (sample.excluded || !sample.fields?.X) {
      notes.push(label+"未满足同一捕获内的计数条件。");
      continue;
    }
    for (const [field,name] of [["X","汇总计数"],["fixed_X","固定归属"]]) {
      const result=sample.fields[field];
      if (!result) continue;
      rows.push([label+" · "+name, interval(result.delta), direction[result.direction] || "未定",
        direction[result.per_issue_sign] || "未定"]);
    }
    const fixed=sample.basis==="fixed_X"?"在固定归属条件下，":"中，";
    const check=sample.quantities?.tests?.traffic;
    if(check?.bounded_rejected) notes.push(label+fixed+"仅用发射、读写、各级命中与缺失、DRAM 流量的有界增长假设仍差至少 "+
      format(check.integer_shortfall)+" 个调度器周期。");
    const first=sample.source?.min_first_hits_if_target;
    if(first!=null) notes.push(label+fixed+"若由目标缺失的数量变化支撑这段差距，低等待一侧至少需要 "+
      format(first)+" 次块内首次命中。");
  }
  if (!rows.length && !notes.length) return;
  root.hidden=false;
  root.append(node("h3","多 warp 同时长等待"));
  const layout=node("div",undefined,"wait-layout");
  const facts=node("div",undefined,"wait-facts");
  if (rows.length) {
    root.append(node("p","X 统计至少两个 warp 同时活跃且全员长等待的调度器周期。差值为补量后减去原布局。"));
    layout.append(table(["顺序与条件","ΔX 周期范围","方向","按发射周期归一"],rows,"同时等待的差值与方向"));
  }
  layout.append(facts);
  root.append(layout);
  if(rows.some(row=>row[0].includes("固定归属"))) {
    facts.append(node("p","固定归属假定每个 warp 始终在同一个调度器上。使用每块上限时，还假定块始终属于同一 SM。","limits"));
  }
  if (rows.length) {
    const joint=link.joint?.fixed_X || link.joint?.X;
    const limits=link.joint?.fixed_X?"固定归属下的":"";
    facts.prepend(node("p",joint ? limits+"两序合看，X "+(direction[joint.direction]||"方向未定")+
      "。交叉对照的差值范围为 "+interval(joint.all_cross)+"。" : "缺少可合并的两序证据，仅按顺序分别展示。"));
  }
  if (notes.length) {
    const detail=node("details");
    detail.append(node("summary","核对计数假设与来源"));
    for(const t of notes) detail.append(node("p",t));
    facts.append(detail);
  }
  facts.append(node("p","等待区间不能直接换算为耗时，也不能单独确定延迟来自哪个操作数。","limits"));
}

const groups=[
  ["全局访存",[["G","全局读扇区"],["S","全局写扇区"],["T","目标读扇区"],["O","其他读扇区"]]],
  ["缓存与复用",[["M","L1 读缺失"],["Q","L2 读查询"],["D","L2 读缺失"]]],
  ["执行与等待",[["J","发射活跃周期"],["E","未发射周期"],["L","长等待 warp 周期"]]],
  ["翻译与内存服务",[["DR","DRAM 读字节"],["DW","DRAM 写字节"]]]
];

function reportView(report) {
  if (!Number.isSafeInteger(report?.pad) || report.pad<=0 || report.selection_affected!==false ||
      !report.orders || !report.chain || !report.wait_link || !report.rationale ||
      report.rationale.pad!==report.pad || report.input_sha256!==report.rationale.input_sha256 ||
      !/^[a-f0-9]{64}$/.test(report.record_sha256) ||
      !Object.keys(orders).some(key=>report.orders[key])) {
    throw new Error("请选择由 explain 生成的四层 JSON 报告。");
  }
  const panel=node("div");
  const title=node("div",undefined,"section-heading");
  const heading=node("h2","四层报告 · pad"+report.pad);
  heading.id="import-title";
  const back=node("button","返回当前配置","secondary");
  back.type="button";
  back.id="return-current";
  back.addEventListener("click",()=>{
    $("#imported").hidden=true;
    $("#imported").replaceChildren();
    const available=!$("#pad-result").hidden && !$("#inputs").hidden;
    $("#layers-body").hidden=!available;
    $("#layers-empty").hidden=available;
    $("#top").focus();
  });
  title.append(heading,back);
  const t=report.timing;
  const estimate=Number.isFinite(t?.speedup) ? "，实测加速比 "+t.speedup.toFixed(4)+"×" : "";
  const tools=node("div",undefined,"report-tools");
  tools.append(node("p","已导入 · 目标 "+(report.target ?? "未指定")+" · "+
    (timing[report.chain.timing] || "无可绑定计时")+estimate,"context"));
  const buttons=node("div",undefined,"switch report-switch");
  buttons.setAttribute("role","group");
  buttons.setAttribute("aria-label","查看导入的证据层");
  const content=node("div",undefined,"record");
  function show(index) {
    [...buttons.children].forEach((button,i)=>button.setAttribute("aria-pressed",String(i===index)));
    const [label,metrics]=groups[index];
    const rows=[],notes=[];
    for (const [k,name] of Object.entries(orders)) {
      const sample=report.orders[k];
      if(!sample?.values || sample.excluded) {
        notes.push(name+"计数缺失或未通过核对。");
        continue;
      }
      for (const [id,caption] of metrics) {
        const pair=sample.values[id];
        if(!Array.isArray(pair) || pair.length!==2) continue;
        rows.push([name+" · "+caption, format(pair[0]), format(pair[1]), format(sample.delta?.[id])]);
      }
      if(index===1) notes.push(name+"目标 L1 读缺失差值 "+
        interval(report.chain.by_order?.[k]?.target_misses)+"。");
    }
    content.replaceChildren();
    if (index===0) {
      const binding=report.chain.static_correspondence ? "已核对声明中的静态分组，实际路径仍依赖声明。" :
        "指令分组尚未完整核实。分源合计吻合不能证明逐条请求对应。";
      const invariants=Object.entries(report.wait_link.geometry || {}).map(([k,v])=>
        (k==="line"?"缓存行":"扇区")+"的标签与偏移"+(v.equivalent?"可":"未证明可")+"通过重命名保持");
      notes.push(binding);
      if (invariants.length) notes.push("逻辑地址中，"+invariants.join("，")+"。");
    }
    if(index===2) {
      const sign=report.chain.waiting_vs_time;
      notes.push(sign==="direction_supported"?"等待与耗时的方向一致，仍无法确定耗时中有多少来自等待。":
        "当前记录无法确认两序的等待变化与耗时一致。");
    }
    if(index===3) notes.push("流量变化无法独立识别地址翻译延迟或带宽瓶颈。");
    if(rows.length) {
      const grid=table(["计数","pad0","pad"+report.pad,"变化"],rows,label);
      if(index===2 && report.wait_link?.orders) {
        const detail=node("details");
        detail.append(node("summary","发射、未发射与等待原始计数"),grid);
        content.append(detail);
      } else content.append(grid);
    }
    if(index===2) {
      const extra=node("div",undefined,"import-wait");
      waitTables(extra,report.wait_link);
      content.append(extra);
    }
    for(const item of notes) content.append(node("p",item));
  }
  groups.forEach(([label],i)=>{
    const button=node("button",label);
    button.type="button";
    button.addEventListener("click",()=>show(i));
    buttons.append(button);
  });
  tools.append(buttons);
  panel.append(title,tools,content);
  const details=node("details");
  details.append(node("summary","查看报告来源"),node("p","仅展示文件中的结论。请使用 explain 和原始材料重新核验。"),
    node("p","输入摘要 "+report.input_sha256),node("p","记录摘要 "+report.record_sha256));
  panel.append(details);
  show(0);
  return panel;
}

export function installReader() {
  const dialog=$("#import-dialog"), error=$("#import-error"), input=$("#import-file"), trigger=$("#import-go");
  dialog.addEventListener("close",()=>{error.hidden=true; input.value="";});
  trigger.addEventListener("click",async()=>{
    const file=input.files[0];
    error.hidden=true;
    trigger.disabled=true;
    try {
      if(!file) throw new Error("请先选择一份 JSON 报告。");
      const record=JSON.parse((await file.text()).replace(/^\uFEFF/,""));
      if (!dialog.open || input.files[0]!==file) return;
      const panel=reportView(record);
      const host=$("#imported");
      host.replaceChildren(panel);
      host.hidden=false;
      $("#layers-body").hidden=$("#layers-empty").hidden=true;
      dialog.close();
      $("#top").focus();
    } catch(failure) {
      error.hidden=false;
      error.textContent=failure instanceof SyntaxError || failure instanceof TypeError ?
        "无法识别报告格式。请使用 explain 生成的 JSON。" : failure.message;
    } finally {trigger.disabled=false;}
  });
}
