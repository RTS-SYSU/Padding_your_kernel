import {mountChart} from "./layout.js";
import {installReader, waitTables} from "./observations.js";

const $ = selector => document.querySelector(selector);
const all = selector => [...document.querySelectorAll(selector)];
const pages = {calculate:"补量计算", proof:"选值依据", layers:"四层解释"};
const num = n => n.toLocaleString("zh-CN");
const text = (tag,value) => {
  const el = document.createElement(tag);
  el.textContent = value;
  return el;
};
const draw = mountChart();
const compact = matchMedia("(max-width: 63.99rem)");
function pane(target) {
  $(".workspace").dataset.pane=target;
  for (const el of all("[data-pane-target]")) {
    el.setAttribute("aria-pressed",String(el.dataset.paneTarget===target));
  }
}
const storage = bytes => {
  const n = BigInt(bytes);
  for (const [scale,label] of [[1073741824n," GiB"],[1048576n," MiB"],[1024n," KiB"]]) {
    if (n && n % scale === 0n) return num(n/scale)+label;
  }
  return num(n)+" B";
};

function currentPage() {
  const page=location.hash.slice(1);
  return Object.hasOwn(pages,page) ? page : "calculate";
}

function show(page, focus=true) {
  for(const item of all("[data-page]")) item.hidden=item.dataset.page!==page;
  for(const a of all(".nav a")) {
    if(a.dataset.go===page) a.setAttribute("aria-current","page");
    else a.removeAttribute("aria-current");
  }
  document.title=pages[page]+" · Padding your kernel";
  $("#page-name").textContent="CUDA 行尾补量 · "+pages[page];
  if (focus) {
    $("#top").focus({preventScroll:true});
    window.scrollTo(0,0);
  }
}

export function go(page) {
  if(currentPage()!==page) window.history.pushState(null,"","#"+page);
  show(page);
}

export function choosePart(group, part) {
  const node = $('[data-sections="'+group+'"]');
  for (const item of node.querySelectorAll("button")) {
    const id = item.dataset.item;
    item.setAttribute("aria-pressed", String(id===part));
    $('[data-part="'+id+'"]').hidden=id!==part;
  }
}

function switchLayer(index) {
  all("#layer-switch button").forEach((el,i)=>el.setAttribute("aria-pressed",String(index===i)));
  all("#layers li").forEach((el,i)=>{ el.hidden=i!==index; });
  for (const target of [$("#layer-evidence"), $("#wait-evidence")]) {
    target.hidden=index!==2 || !target.childElementCount;
  }
}

export function mountWorkspace(version) {
  const stats=$(".launch-info");
  const placeStats=()=>{
    if(compact.matches) $("#launch-info .dialog-body").append(stats);
    else $("#active-config").before(stats);
  };
  compact.addEventListener("change",placeStats);
  placeStats();
  for (const el of all("[data-pane-target]")) {
    el.addEventListener("click",()=>pane(el.dataset.paneTarget));
  }
  $("#version").textContent="Padding your kernel  "+version+"   /   本机工作台";
  for(const link of all("[data-go]")) {
    link.addEventListener("click",event=>{
      if(event.ctrlKey || event.metaKey || event.button) return;
      event.preventDefault();
      go(link.dataset.go);
    });
  }
  for (const el of all("[data-dialog]")) {
    el.addEventListener("click",()=>$("#"+el.dataset.dialog).showModal());
  }
  for (const el of all("[data-close]")) el.addEventListener("click",()=>el.closest("dialog").close());
  for (const group of all("[data-sections]")) for (const item of group.querySelectorAll("button")) {
    item.addEventListener("click",()=>choosePart(group.dataset.sections,item.dataset.item));
  }
  for(const layer of all("#layer-switch button")) {
    layer.addEventListener("click",()=>switchLayer(Number(layer.dataset.layer)));
  }
  $(".skip").addEventListener("click",event=>{
    event.preventDefault();
    $("#top").focus();
  });
  window.addEventListener("popstate",()=>show(currentPage()));
  installReader();
  $("#open-analysis").addEventListener("click",openAnalysis);
  show(currentPage(),false);
  pending(true);
}

export function openAnalysis() {
  if (!$("#imported").hidden) $("#return-current")?.click();
  go("layers");
}

export function reason(proof) {
  if (proof.status === "not_applicable") return "—";
  if(proof.zero_comparison?.excluded?.length && !proof.reasons?.length) return "原布局有位置优势";
  const labels = {V: "请求量 V", Q: "读界 Q", D: "集中度 D", H: "重复读 H", position: "行内位置", exclusive_write: "写行独占",
    block_footprint: "块内足迹", co_location: "共享关系"};
  return proof.reasons?.map(k => labels[k] || k).join("、") || "保留原布局";
}

export function pending(initial=false) {
  pane("setup");
  $('[data-pane-target="answer"]').disabled=true;
  $('[data-pane-target="answer"]').textContent=initial?"计算中…":"查看结果";
  $("#pending").hidden=false;
  $("#pending-title").textContent=initial?"正在计算补量":"等待计算";
  $("#pending-message").textContent=initial?"根据访存映射和启动配置计算。":"按当前输入计算，查看行距和选值依据。";
  $("#export-short").disabled=true;
  $("#proof-empty").hidden=false;
  $("#layers-empty").hidden=!$("#imported").hidden;
  $("#layers-body").hidden=true;
  $("#layers-prompt").textContent="请先计算补量，或导入已有的四层报告。";
}

function summary(data) {
  const r=data.rationale;
  if(!r) return data.reason;
  if(!data.pad) {
    if(!data.max_pad) return "补量上限为 0，仅有原布局可选。";
    if(r.excluded_by_zero.length) return "原布局对相应候选有重复读位置优势，其余候选未通过。保留当前行距。";
    return "给定范围内没有满足当前证明条件的非零补量，保留原行距。";
  }
  const w=r.qualification;
  let message;
  if(w.position) {
    const [a,b]=w.position.peaks;
    message="至多 "+num(w.position.at)+" 条请求时，最忙行内位置的扇区触及上界从 "+num(a)+" 降至 "+num(b)+"。";
  } else if(w.H) message="重复读取相同坐标的 warp 在行内位置上的峰值严格降低。";
  else if(w.exclusive_write) message="补量后，每条目标写入行只由一个线程块使用。";
  else if(w.block_footprint) message="每条请求的合计持平，按块去重后有更小的访问足迹。";
  else if(w.co_location) message="原有共享坐标没有拆分，新增了可证明的合并。";
  else if(w.V) message="同一映射内的请求量严格降低，最坏读界不增加。";
  else if(w.Q && w.D) message="请求量等价，最坏读界和资源集中度均有严格改善。";
  else if(w.Q) message="请求量等价，读足迹或放置缺口严格降低，集中度不增。";
  else message="请求量等价，组或片的集中度降低，读界不增加。";
  if(r.choice==="storage") {
    const opts=r.frontier.length<=3 ? r.frontier.map(x=>"pad"+x).join("、")+" 均保留" : "剩余 "+r.frontier.length+" 个候选";
    return message+opts+"，取占用更小的 pad"+data.pad+"。";
  }
  return message+"实际收益需用配对计时验证。";
}

function path(data) {
  const root=$("#decision-path");
  root.replaceChildren(text("h3","候选与取舍"));
  if(!data.rationale) return;
  const stages={V:"请求量 V",R:"读界 Q 与集中度 D",H:"重复读位置 H",supplement:"位置与写独占",block_footprint:"块内去重足迹",co_location:"共享关系"};
  const list=document.createElement("ol");
  for(const step of data.rationale.steps) {
    const row=document.createElement("li");
    const pills=step.frontier.slice(0,6).map(p=>"pad"+p);
    if(step.frontier.length>6) pills.push("等 "+step.frontier.length+" 个");
    row.append(text("strong",stages[step.stage] || step.stage),text("b","pad"+step.chosen),
      text("span",step.considered.length+" 个代表参与，保留 "+pills.join("、")+
        (step.decision==="storage"?"，取较小补量。":"。")));
    list.append(row);
  }
  if(!list.childElementCount) list.append(text("li","整块读足迹已排除正补量。"));
  root.append(list);
  const conflicts=data.rationale.steps.at(-1)?.rivals?.filter(r=>r.relations?.includes("QD_incomparable")) ?? [];
  if(conflicts.length) {
    const details=text("details","");
    details.append(text("summary","为何保留多个候选"));
    const fields={permutation:"带内置换缺口",mod:"取模放置缺口",cardinality:"读足迹",group_mod:"组取模",
      group_xor:"组异或",slice_mod:"片取模",slice_xor:"片异或",binary:"二进制低位"};
    const explain=v=>{
      let budget=v.ways==null?"":"（"+v.ways+" 路、每片 "+num(v.slice_lines)+" 行）";
      if(v.requests!=null) budget=v.requests==="full"?"（整块）":"（至多 "+num(v.requests)+" 条请求）";
      const scope=data.access_proof.geometries.length>1 && v.geometry!=null?"结构 "+(v.geometry+1)+" 的":"";
      return v.axis+" · "+scope+(fields[v.field]||v.field)+budget+" "+num(v.before)+" → "+num(v.after);
    };
    for(const r of conflicts) {
      const better=r.resource.cheaper_for_rival[0], worse=r.resource.dearer_for_rival[0];
      if(!better || !worse) continue;
      details.append(text("p","从 pad"+r.relative_to+" 改为 pad"+r.pad+"，"+explain(better)+"，"+
        explain(worse)+"。两者互不支配，pad"+r.relative_to+" 少分配 "+storage(r.more_bytes)+"。"));
    }
    if(details.childElementCount>1) root.append(details);
  }
  root.append(text("p","只列出实际进入比较的代表。取得充分依据后可跳过后续阶段。"));
}

export function present(data) {
  $('[data-pane-target="answer"]').disabled=false;
  $('[data-pane-target="answer"]').textContent=data.pad==null?"查看结果":"查看结果 · pad"+data.pad;
  $("#pending").hidden=$("#proof-empty").hidden=true;
  $("#export-short").disabled=false;
  const applicable=!!data.access_input;
  $("#layout-plot").hidden=$("#pad-label").hidden=!applicable;
  for(const d of all(".metrics dl")) d.hidden=!applicable;
  $("#pitch").textContent=applicable?num(data.pitch_elements)+" 元素":"";
  $("#allocation").textContent=applicable?storage(data.access_proof.extra_storage_bytes):"";
  $("#qualifier").textContent=applicable ? reason(data.access_proof) : "无独立行距";
  $("#decision-short").textContent=summary(data);
  if (applicable) draw(data);
  path(data);
  choosePart("proof","reasoning");
  for (const btn of all('[data-sections="proof"] button')) btn.disabled=!applicable;
  const preset=data.parameters?.preset;
  $("#open-analysis").hidden=!preset;
  $("#open-analysis").firstChild.textContent=data.measurement || data.counters?"查看实测 ":"四层解释 ";
  $("#layers-body").hidden=!preset || !$("#imported").hidden;
  $("#layers-empty").hidden=!!preset || !$("#imported").hidden;
  if(!preset) $("#layers-prompt").textContent="自定义输入只做静态选值。可导入 explain 的四层报告，或切回算子预设。";
  $("#analysis-config").textContent=(preset || "")+(data.pad==null?" · 原布局":data.pad?" · pad0 与 pad"+data.pad:" · pad0");
  $("#download").hidden=!data.measurement;
  $("#download-analysis").hidden=!!data.measurement || !data.counters;
  $("#experiment-tabs").hidden=!data.measurement && !data.counters;
  $('[data-item="events"]').hidden=!data.measurement;
  $('[data-item="counts"]').hidden=!data.counters;
  choosePart("results",data.measurement?"events":"logic");
}

export function presentLayers(data) {
  waitTables($("#wait-evidence"),data.four_layers?.wait_link);
  switchLayer(0);
}

export function revealAdvanced(target) {
  const dialog=$("#advanced");
  choosePart("settings",target.closest("#conditions")?"assumptions":"hardware");
  if(!dialog.open) dialog.showModal();
}

export function focusAnswer() {
  if(currentPage()==="calculate" && compact.matches && !$("#pad-result").hidden) {
    pane("answer");
    $("#answer").focus({preventScroll:true});
    window.scrollTo(0,0);
  }
}
