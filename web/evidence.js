// Pure local viewer. All names, notes and counter values are inserted as text.
const numberFormat = new Intl.NumberFormat("en-US");
let english = false;
const text = (zh, en) => english ? en : zh;
const integer = v => typeof v === "bigint" || Number.isSafeInteger(v) ||
  (typeof v === "string" && /^-?[0-9]+$/.test(v));
const num = v => integer(v) ? numberFormat.format(BigInt(v)) : "—";
const sign = v => integer(v) ? (BigInt(v) > 0n ? "+" : "") + num(v) : "—";
const delta = a => a?.length === 2 && a.every(integer) ? BigInt(a[1]) - BigInt(a[0]) : null;
const interval = a => a?.length === 2 ? "[" + a.map(sign).join(", ") + "]" : "—";
const modes = ["forward", "reverse"];
const dims = s => s?.join(" × ") || "—";
const yn = b => b === true ? text("是", "Yes") : b === false ? text("否", "No") : "—";
const agree = b => b === true ? text("相容", "Compatible") :
  b === false ? text("排除", "Excluded") : "—";
const orderName = k => k === "forward" ? text("正序", "Forward") : text("逆序", "Reverse");
const el = (tag, label, css) => {
  const node = document.createElement(tag);
  if (css) node.className = css;
  if (label != null) node.textContent = label;
  return node;
};
const note = (s, emphasis = false) => el("p", s, emphasis ? "ev-note ev-key" : "ev-note");
const fold = s => {
  const box = el("details", null, "ev-fold");
  box.append(el("summary", s));
  return box;
};

function table(headers, rows, title, highlights = []) {
  const region = el("div", null, "ev-scroll");
  region.tabIndex = 0;
  region.setAttribute("role", "region");
  region.setAttribute("aria-label",title);
  const t = el("table", null, "ev-grid");
  const tr = t.createTHead().insertRow();
  for (const label of headers) {
    const head = el("th", label);
    head.scope = "col";
    tr.append(head);
  }
  const body = t.createTBody();
  for (const [i,items] of rows.entries()) {
    const row = body.insertRow();
    if (highlights.includes(i)) row.className = "ev-selected";
    for (const [j,cell] of items.entries()) {
      const field = el(j ? "td" : "th", cell ?? "—");
      if (!j) field.scope = "row";
      row.append(field);
    }
  }
  region.append(t);
  return region;
}

function exclusion(k) {
  const labels = {
    target_shape_unverified:text("矩阵形状未核对","Unverified shape"),
    different_layout_decision:text("实际补量与选值不符","Layout differs from the decision"),
    grid_mismatch:text("网格不一致","Grid mismatch"),
    block_mismatch:text("线程块不一致","Block mismatch"),
    grid_folding_undeclared:text("未声明三维网格的展开方式","Missing 3D grid mapping"),
    physical_target_incompatible:text("目标分配范围不符","Incompatible allocation range"),
    sector_phase_unverified:text("目标扇区相位不同或不完整","Missing or different target phase"),
    element_size_mismatch:text("实发声明的元素大小不同","Different declared element size"),
    line_phase_or_unit_unverified:text("无法在同一缓存行大小和相位下核对分组。","Line phase or line granularity differs."),
    different_sector_unit:text("扇区大小不同","Sector unit mismatch"),
    cache_excluded:text("缺失前提不足","Cache evidence unverified"),
    missing_l2_misses:text("缺少 L2 缺失量","Missing L2 misses"),
    cta_counts_unverified:text("未确认 CTA 计数","CTA counts unverified"),
    invalid_l2_data:text("L2 数据不一致","Invalid L2 data"),
    joint_under_target_coverage:text("目标缺失和等待量同增","Target misses and waits grew"),
    unqualified_order: text("有顺序未通过采集核验", "An order failed capture checks"),
    two_orders_required: text("需要正逆两序", "Both orders are required"),
    absolute_addresses_differ_or_unknown: text("两序绝对基址不同或不完整", "Base addresses differ or are incomplete"),
    cta_restored: text("存在 CTA 恢复", "CTA restoration"),
    cta_restoration_unverified: text("无法排除 CTA 恢复", "Restoration status unknown"),
    single_pass_unverified: text("无法确认单趟采集", "Single pass unverified"),
    no_target_read: text("目标只写", "Write-only target"),
    issued_totals_mismatch: text("实发投影与整核计数不符", "Projected totals disagree"),
    missing_issued_projection: text("缺少独立实发投影", "Independent issue projection absent"),
    missing_counter_data: text("缺少源计数", "Source counters missing"),
    invalid_execution_totals: text("执行计数不一致", "Invalid execution counts"),
    no_confirmed_slowdown: text("未确认减速", "No resolved slowdown"),
    execution_excluded: text("未通过执行条件", "Execution conditions not met"),
    unequal_issue: text("发射周期不同", "Issue counts differ"),
    capture_failed: text("采集失败", "Capture failed"),
    run_identity_unverified: text("两序身份未核实", "Run identity unverified")
  };
  return Object.hasOwn(labels,k) ? labels[k] : k;
}

function models() {
  return {
    base:text("只用基础量","Base only"),total:text("加总缺失","Total misses"),
    target:text("加目标缺失","Target misses"),other:text("加其他缺失","Other misses"),
    split:text("两来源分列","Split misses")
  };
}

function common(box, value) {
  if (!value || value.excluded) {
    box.append(note(text("跨序检验未启用。","Cross-order test skipped. ") +
      exclusion(value?.excluded || "two_orders_required")));
    return;
  }
  const rs = [], marks = [];
  const names = models();
  const levels = {whole:text("整核","Kernel"),count:text("分源","Issued"),
    first:text("加首次条件","First-touch")};
  for (const [key,title] of Object.entries(levels)) {
    const group = value[key];
    if (!group) continue;
    for (const [k,record] of Object.entries(group.models)) {
      const radii = record.frontier.map(b => "(" + b.radius.map(num).join(", ") + ")").join("  ");
      if (record.excluded_only_together) marks.push(rs.length);
      rs.push([title+" · "+names[k], ...record.per_order.map(agree), agree(record.compatible),
        agree(record.equal_input_compatible),radii]);
    }
  }
  box.append(note(text(
    "四个观测点分别是两序中的 pad0 和候选。每一列响应分别使用同一个逐坐标非减函数，E 和 L 共用缺失分配。最后放宽到只要求相同输入得到相同输出。",
    "The same nondecreasing rule for each response must work at all four observations. E and L share the miss allocation. The weaker check only requires equal inputs to have equal outputs.")));
  box.append(table([text("输入","Inputs"), orderName("forward"),orderName("reverse"),
    text("共同单调","One rule"),text("仅同输入一致","Equal input"),text("单调所需改变量 (E, L)","Min. radii (E, L)")],
    rs,text("跨序相容性","Order consistency"),marks));
  if (marks.length) box.append(note(text(
    "标记的行各自通过两序，合并四点后出现矛盾。","Shaded rows pass separately but fail jointly."),true));
  box.append(note(text(
    "改变量表示各次观测最多允许偏移多少才能恢复相容，单位依次为周期和 warp 周期。列出所有非支配组合。未设噪声阈值，不把两项相加。",
    "Radii are minimum per-observation allowances in cycles and warp cycles. All nondominated pairs are shown. No noise threshold or sum of unlike units is used.")));
}

function metricTable(rows,fields,pad,label) {
  const headers=[text("观测量","Metric")];
  const included=modes.filter(k=>rows[k]);
  for (const k of included) headers.push(orderName(k)+" · 0","pad"+pad,"Δ");
  if (included.length===2) headers.push(text("两序方向","Both orders"));
  const data=fields.map(([name,key])=>{
    const row=[name],changes=[];
    for (const k of included) {
      const item=rows[k], pair=item.counters?.[key] ?? item.wait?.[key];
      const d=delta(pair);
      row.push(num(pair?.[0]), num(pair?.[1]), sign(d));
      changes.push(!item.excluded ? d : null);
    }
    if (changes.length===2) {
      const [a,b]=changes;
      row.push(a===null || b===null ? "—" : a*b<0n ? text("反号","Reversal") :
        a===0n && b===0n ? text("均不变","Unchanged") :
        a*b===0n ? text("含零差","Includes zero") :
        a>0n ? text("均增加","Both up") : text("均减少","Both down"));
    }
    return row;
  });
  return table(headers,data,label);
}

function heading(k) {
  const titles=[
    text("全局请求","Global requests"),text("缓存与缺失来源","Cache and miss sources"),
    text("执行与等待","Execution and waiting"),text("地址翻译与内存服务","Translation and memory service")
  ];
  const h=el("h3",null,"ev-subhead");
  h.append(el("span","0"+(k+1)),document.createTextNode(titles[k]));
  return h;
}

function sourceTable(cases) {
  const title=text("目标与其他源的实发投影","Issued projection by operand group");
  const cells=[];
  for (const [mode,order] of cases) {
    const items=order.projection?.issued;
    if (!items) continue;
    for (const [i,p] of Object.keys(items).sort((a,b)=>Number(a)-Number(b)).entries()) {
      const m=order.issued.matched[i];
      cells.push([orderName(mode)+" · pad"+p,...items[p].map(num),yn(m.read&&m.write)]);
    }
  }
  if (!cells.length) return note(text("没有独立的指令投影，只保留整核计数。","No independent issue projection. Only kernel totals are available."));
  return table([text("布局","Layout"),text("目标读","Target LD"),text("其他读","Other LD"),
    text("目标写","Target ST"),text("其他写","Other ST"),text("两向总量吻合","Totals match")],cells,title);
}

function missTable(cases) {
  const box=x=>x ? "["+x.map(num).join(", ")+"]" : "—";
  const rows=cases.map(([mode,r])=>{
    const a=r.issued||{};
    return [orderName(mode),box(a.count_box?.[0]),box(a.count_box?.[1]),
      interval(a.count_delta),interval(a.conditional_delta),
      exclusion(a.excluded||a.conditional_excluded)||text("已核对","Checked")];
  });
  return table([text("顺序","Order"),text("pad0 目标缺失","pad0 misses"),
    text("候选目标缺失","Padded misses"),"Δm",text("首次条件下 Δm","First-touch Δm"),
    text("前提","Conditions")],rows,text("目标缺失区间","Target miss intervals"));
}

function detailsByOrder(cases) {
  const box=fold(text("逐序检查缺失分配和响应假设","Per-order allocations and response assumptions"));
  const rows=[];
  const labels=models();
  for (const [k,r] of cases) {
    for (const [name,entry] of Object.entries(r.whole||{})) {
      rows.push([orderName(k)+" · "+text("整核","Kernel")+" · "+labels[name], "—",
        agree(entry.joint),agree(entry.all_monotone),"—"]);
    }
    for (const [key,premise] of [["count",text("计数","Counts")],["first",text("首次","First")]]) {
      for (const [which,entry] of Object.entries(r[key]||{})) {
        const region=entry.delta_m.map(interval).join(" ∪ ") || "∅";
        rows.push([orderName(k)+" · "+premise+" · "+labels[which], agree(entry.separate),
          agree(entry.joint),agree(entry.all_monotone),region]);
      }
    }
  }
  if (!rows.length) return null;
  box.append(note(text(
    "基础量是发射周期 J、整核或两来源读以及整核写扇区数。原条件要求各项非负、随计数不减、单位贡献不增。单独检验允许 E 和 L 分别选取缺失分配，联合要求共用。末列仅在原条件下成立。",
    "Base inputs are J, total or split read sectors and all write sectors. The original test assumes nonnegative nondecreasing contributions with nonincreasing unit cost. Separate tests allow different allocations for E and L. The joint test uses one allocation. The set at right is for this original test.")));
  box.append(table([text("条件","Assumption"),text("单独","Separate"),text("联合","Joint"),
    text("只要求单调","Monotone"),text("联合允许的 Δm","Allowed joint Δm")],rows,
    text("两点联合相容性","Joint two-point compatibility")));
  return box;
}


function sourceInfo(d) {
  const detail=fold(text("核对来源、地址和 SHA-256","Sources, addresses and SHA-256"));
  const entries=el("dl",null,"ev-source");
  function add(k,v) {
    if (v!==null&&v!==undefined) entries.append(el("dt",k),el("dd",v));
  }
  const id=d.identity;
  add(text("核函数","Kernel"),id.kernel);
  add(text("设备","Device"),id.device?.device);
  add(text("镜像","Binary"),id.cubin);
  add(text("种子","Seed"),id.seed);
  add(text("计时收据","Timing receipts"),d.timing?.records_sha256);
  add(text("共同种子输入摘要一致","Seed input matched"),d.timing ? yn(d.timing.input_digest_verified) : null);
  add(text("参考镜像已核对","Reference verified"),yn(d.timing_reference_verified));
  add(text("投影声明","Projection"),d.projection_sha256 ?? d.instructions_sha256);
  add(text("实发分组来源","Issued labels"),d.request_binding?.transition_source);
  add(text("分组投影摘要","Label projection SHA-256"),d.request_binding?.projection_sha256);
  add(text("指令声明摘要","Instruction SHA-256"),d.request_binding?.instructions_sha256);
  for (const [k,order] of Object.entries(d.orders)) {
    const name=orderName(k)+" · ";
    add(name+"log",order.hashes?.log_sha256);
    add(name+"CSV",order.hashes?.csv_sha256);
    add(name+text("采集次序","Capture order"),order.order?.map(p=>"pad"+p).join(" → "));
    add(name+text("投影依据","Basis"),order.projection?.source);
    add(name+text("重建依据","Grouping source"),order.projection?.transition_source);
    if (order.timer_addresses) {
      add(name+text("与计时绝对基址相同","Same addresses as timer"),yn(order.timer_addresses.equal_bases));
      add(name+text("与计时 mod 4096 相同","Same mod 4096 as timer"),yn(order.timer_addresses.equal_mod_4096));
    }
    for (const [key,v] of Object.entries(order.bases||{})) add(name+key,"0x"+BigInt(v).toString(16));
  }
  detail.append(entries);
  return detail;
}

function bindings(root,data) {
  if (!data) return;
  if (data.excluded) {
    root.append(note(text("未建立选值与投影的一致性。","Selection and projection could not be linked. ")+exclusion(data.excluded),true));
    return;
  }
  const summary=fold(text("从逻辑请求到实发分组","From logical requests to issued groups"));
  const rows=[],grouping=[],messages=new Set(),sources=new Set();
  let changed=false;
  const statuses={
    same:text("总数相同","Same totals"),
    uniform_possible:text("可同比缩放","Proportional"),
    nonuniform_required:text("同比不成立","Not proportional"),
    unexpected_direction:text("方向不符","Unexpected"),
    no_positive_weights:text("正重数不相容","Incompatible"),
    all_omitted:text("全部未出现","All absent")
  };
  for (const [key,entry] of Object.entries(data.orders)) {
    if (entry.excluded) {
      messages.add(orderName(key)+" · "+exclusion(entry.excluded));
      continue;
    }
    if (!entry.qualified) sources.add(orderName(key)+(entry.capture_exclusion ?
      " · "+exclusion(entry.capture_exclusion) : " · "+exclusion("issued_totals_mismatch")));
    for (const d of ["ld","st"]) {
      const v=entry[d];
      if (!v || v.status==="absent") continue;
      const label=orderName(key)+" · "+d.toUpperCase();
      const pair=a=>a.map(num).join(" → ");
      const uniform=v.uniform_factor==null?"":" × "+v.uniform_factor;
      rows.push([label,pair(v.logical),pair(v.issued),yn(v.same_delta),
        (statuses[v.status]||v.status)+uniform,v.minimum_ratio??"—"]);
      changed=changed||!v.same_totals;
      if (v.additional_copies_relaxation===false)
        messages.add(text("仅增加相同分组的副本无法解释这些总量。","Adding unchanged copies alone is impossible."));
      if (v.extra_requests?.attained_by?.length) {
        const proof=v.extra_requests.attained_by.map(([a,b,n])=>num(n)+" × ("+a+", "+b+")").join(" + ");
        messages.add(text("若只允许额外复制，单看扇区总量至少要增加 ","Sector totals alone would require at least ")+
          num(v.extra_requests.lower)+text(" 条请求。可复算的组合为 "," extra requests. An attaining example is ")+proof+".");
      }
      if (v.labels_excluded) messages.add(exclusion(v.labels_excluded));
      const x=v.paired_labels;
      if (x) {
        const b=x.joint;
        grouping.push([label,num(b.logical),num(b.issued),num(b.max_unchanged),
          num(b.min_edits),yn(b.extra_only_possible),yn(b.resampling_possible)]);
        changed=changed||BigInt(b.min_edits)>0n;
      }
    }
  }
  summary.open=changed||!rows.length;
  if (sources.size) summary.append(note([...sources].join(" / ")+text("。以下投影的代数核对不恢复计数资格。",
    ". Comparing the projections below cannot requalify these orders."),true));
  if (rows.length) {
    summary.append(table([text("目标","Target"),text("逻辑扇区","Logical sectors"),
      text("实发投影","Issued projection"),text("差值相同","Same Δ"),text("同比重数","Uniform weight"),
      text("最小重数比","Least spread")],rows,text("两布局绝对量","Two-layout totals")));
    summary.append(note(text(
      "先比较两布局的绝对触及数。最后一列允许每条逻辑请求有不同正实数权重，两个布局共用这组权重。表中给出解释这些投影所需的最小重数比（最大权重除以最小权重）。相容仍无法确定实际分组。",
      "Absolute target counts are checked in both layouts. The last column is the smallest possible max/min ratio of positive real weights shared by the two layouts. Compatibility cannot establish the issued groups.")));
  }
  if (data.grid_folding) messages.add(text("已声明的网格展开为 ","Declared grid folding is ")+data.grid_folding+".");
  for (const s of messages) summary.append(note(s));
  if (grouping.length) {
    summary.append(table([text("目标","Target"),text("逻辑请求","Logical"),text("实发请求","Issued"),
      text("最多相同","Max. retained"),text("最少编辑","Min. edits"),text("只增加副本","Add only"),text("允许删与复制","Remove and copy")],
      grouping,text("分组计数的配对","Paired group counts")));
    summary.append(note(text(
      "每个标签保留两布局各自的扇区数和行数。允许任意一一配对。替换、插入或删除一个标签各计一次。最后两列只对标签多重集判定，不能恢复具体指令、lane 或执行顺序。",
      "A label records the sectors and lines touched in both layouts. Pairings are unrestricted. Each substitution, insertion or deletion costs one edit. The final columns test only label multisets, without identifying instruction sites, lanes or order.")));
  }
  root.append(summary);
}

function accounting(root,doc) {
  const a=doc.accounting;
  if (!a) return;
  const box=fold(text("求解成本与布局复用","Selection cost and layout reuse"));
  const grid=el("dl",null,"ev-source");
  const add=(k,v)=>grid.append(el("dt",k),el("dd",v));
  const ms=v=>(v/1e6).toFixed(3)+" ms";
  add(text("一次选值墙钟","One host solve"),ms(a.select_ns));
  add(text("附加对照墙钟","Controls only"),ms(a.audit_additional_ns));
  add(text("额外存储","Extra storage"),num(a.extra_bytes)+" B · "+(100*a.pad/a.width).toFixed(3)+"%");
  if (a.event_us) {
    add(text("每轮事件中位数的中位数","Median of round medians"),a.event_us.map(v=>v.toFixed(4)+" μs").join(" → "));
    add(text("配对节时中位数","Median paired saving"),a.saved_us.toFixed(4)+" μs");
    add(text("每进程节时中位数","Process medians"),a.process_saved_us.map(v=>v.toFixed(4)+" μs").join(" / "));
    if (a.reuse!=null) add(text("条件复用次数","Conditional launches"),num(a.reuse));
  }
  add(text("规范化输入相同","Same normalized map"),doc.equivalent_stages.join(", "));
  add(text("规范化输入摘要","Normalized input SHA-256"),doc.normalized_key);
  box.append(grid,note(text(
    "同一原始输入只计一次主机求值。排除启动进程、读文件和布局转换。仅在三个进程方向均为加速时，以配对差中位数 d > 0、一次求解 C、无布局转换和其他成本为前提，列出满足 Nd > C 的最小整数 N。事件计时限于这个核。",
    "A single observed host solve per serialized input excludes process startup, file I/O and conversion. If all processes agree on a speedup, N is the smallest integer with Nd > C for median paired saving d, solve time C and no other costs. Events time this kernel only.")));
  root.append(box);
}

function serviceChecks(root,cases) {
  const rows=[];
  const yes=b=>b==null?"—":b?text("排除","Excluded"):text("未排除","Not excluded");
  const frac=a=>a?a.map(num).join(" / "):"—";
  for (const [k,o] of cases) {
    const cap=o.service;
    if (!cap||o.excluded) continue;
    for (const [key,label] of [["active_max",text("活动周期峰值","Peak active cycles")],["empty",text("未发射周期","No-issue cycles")]]) {
      const x=cap[key];
      if (!x?.totals) continue;
      for (const model of ["M","RM","HM"]) {
        rows.push([orderName(k)+" · "+label,model,frac(x.ratio),frac(x.totals[model]?.growth_cap),
          yes(x.totals[model]?.excluded),frac(x[model]?.growth_cap),yes(x[model]?.excluded)]);
      }
    }
  }
  if (!rows.length) return;
  const check=fold(text("核对 L2 服务量与固定单价假设","L2 service and fixed unit costs"));
  check.open=true;
  check.append(note(text(
    "这一表的 M 是 L2 读缺失，R 是读查询，H 是读命中。固定、非负单价模型下，响应增幅不能超过所列分量与常数项允许的幅度。缺少有效分母时不判定。",
    "In this table M denotes L2 read misses, R queries and H hits. Under fixed nonnegative costs, growth cannot exceed the bound from the listed terms and a constant. Missing denominators leave the test open.")));
  check.append(table([text("顺序与响应","Order and response"),text("项","Terms"),text("比值","Ratio"),
    text("总量界","Totals cap"),text("总量","Totals"),text("实例界","Instance cap"),text("实例","Instances")],
    rows,text("服务上界","Service bounds")));
  root.append(check);
}

function renderDiagnosis(root,d) {
  const orders=d.orders, pad=d.identity.pad;
  const cases=modes.filter(k=>orders[k]).map(k=>[k,orders[k]]);
  const errors=cases.filter(([,r])=>r.excluded);
  const support=d.wait_summary;
  const source=d.common_response;
  root.append(heading(0));
  root.append(note(text("Δ 均为候选减原布局。逆序先采候选，表格仍按布局对齐。原数包含失格记录，推断只用通过核验的顺序。",
    "Δ always means padded minus baseline. The reverse pass ran the padded layout first. Excluded observations are retained and omitted from inference.")));
  if (errors.length) root.append(note(errors.map(([k,r])=>orderName(k)+" · "+exclusion(r.excluded)).join(" / "),true));
  root.append(metricTable(orders,[[text("读扇区 G","Read sectors G"),"global_read"],
    [text("写扇区 W","Write sectors W"),"global_write"]],pad,text("整核全局请求","Global sectors")));
  const group=fold(text("核对目标、其他操作数与实发总量","Check target, other operands and issued totals"));
  group.append(sourceTable(cases),note(text(
    "读写总量均吻合只支持声明与观测一致。不同指令分组也可能得到相同总量。",
    "Matching totals are consistent with the declaration. Other groupings can produce the same totals.")));
  root.append(group);
  bindings(root,d.request_binding);
  root.append(heading(1));
  root.append(metricTable(orders,[[text("L1 读缺失 M","L1 read misses M"),"l1_miss"],
    [text("L2 读查询","L2 reads"),"l2_read"],[text("L2 读缺失","L2 read misses"),"l2_miss"]],pad,"L1 / L2"));
  root.append(missTable(cases),note(text(
    "若目标读 T、其他读 O 和整核缺失 M 口径一致，目标缺失 m 在 [max(0, M−O), min(T, M)] 内。区间含零差时无法判定严格方向。",
    "With verified target T, other O and total misses M, target misses m lie in [max(0, M−O), min(T, M)]. A difference interval containing zero has no strict direction.")));
  root.append(heading(2));
  root.append(metricTable(orders,[[text("发射周期 J","Issue cycles J"),"J"],
    [text("未发射周期 E","No-issue cycles E"),"E"],[text("长等待 L · warp 周期","Long wait L · warp cycles"),"L"]],
    pad,text("执行和等待","Execution and waiting")));
  if (support) {
    root.append(note(text(
      support.eligible+" 个顺序合格。"+(d.timing && d.timing.direction!=="unresolved" ?
      support.support+" 个顺序的 E、L、E/J 和 L/J 与实测耗时严格同向，其中 "+support.strict_support+" 个顺序发射周期相同。" :
      "计时方向不可用，保留等待变化，不判断耗时支持。"),
      support.eligible+" eligible orders. "+(d.timing && d.timing.direction!=="unresolved" ?
      support.support+" agree with elapsed time in E, L, E/J and L/J. "+support.strict_support+" also have equal J." :
      "Timing direction unavailable. Wait deltas are observations only."))));
  }
  const per=detailsByOrder(cases);
  if (per) root.append(per);
  const together=fold(text("两序能否共用一个解释","Can both orders share a response?"));
  common(together,source);
  together.open=Boolean(source?.count?.models?.split?.excluded_only_together ||
    source?.whole?.models?.total?.excluded_only_together);
  root.append(together,heading(3));
  root.append(metricTable(orders,[[text("DRAM 读 · B","DRAM read · B"),"dram_read"],
    [text("DRAM 写 · B","DRAM written · B"),"dram_write"]],pad,"DRAM"));
  const eq=d.contrast?.equal_bases;
  root.append(note(text(
    "两序全部虚拟基址相同 · "+yn(eq)+"。流量差不能单独识别带宽瓶颈、地址翻译或服务延迟。换序反号时方向未定。",
    "All virtual bases match across orders · "+yn(eq)+". Traffic cannot alone identify bandwidth, translation or service time. A sign reversal leaves the direction unresolved.")));
  const service=cases.map(([k,v])=>[orderName(k),exclusion(v.excluded||v.service?.reason) ||
    (v.service ? text("见逐项检验","See individual checks") : "—"),
    yn(v.timer_addresses?.equal_bases),yn(v.timer_addresses?.equal_mod_4096)]);
  root.append(table([text("顺序","Order"),text("服务量检验","Service test"),
    text("与计时同地址","Same bases as timer"),text("与计时同 4 KiB 相位","Same 4 KiB phase")],
    service,text("服务量前提","Service premises")));
  serviceChecks(root,cases);
  root.append(sourceInfo(d));
}

export function showOrderEvidence(node,data) {
  english=false;
  node.replaceChildren();
  node.hidden=!data?.orders?.length;
  if (node.hidden) return;
  const box=fold("逐序核对等待与整核计数");
  const rows=data.orders.map(v=>{
    const t=v.count_hypotheses;
    return [orderName(v.order),v.excluded || t?.excluded ? exclusion(v.excluded || t.excluded) : "通过",
      sign(delta(t?.observations?.M)),sign(delta(v.wait?.E)),sign(delta(v.wait?.L)),
      agree(t?.whole?.total?.joint)];
  });
  box.append(table(["顺序","采集","ΔL1 读缺失","ΔE（周期）","ΔL（warp 周期）","非负次线性模型"],
    rows,"分序计数"));
  box.append(note("Δ 是候选减原布局。发射周期、整核读写和缺失是此表的输入。模型相容不能确认因果。"));
  common(box,data.common_response);
  node.append(box);
}


function verdict(doc) {
  const k=doc.diagnosis?.timing?.direction;
  if (k==="faster") return text("加速","Faster");
  if (k==="slower") return text("减速","Slower");
  if (k==="unresolved") return text("方向未定","Unresolved");
  if (doc.pad===null) return text("不适用","Inapplicable");
  if (doc.pad===0) return text("保留原布局","Unchanged");
  return text("无配对计时","No paired timing");
}

function rule(k) {
  const names = {
    position:text("行内位置","Position"), exclusive_write:text("写独占","Exclusive write"),
    H:text("重复读 H","Repeated reads H"),D:text("集中度 D","Dispersion D"),
    Q:text("读界 Q","Read envelope Q"), block_footprint:text("块内足迹","Block footprint"),
    co_location:text("块内共享","Co-location"),
    V:text("请求量 V","Request order V"),pad0:text("保留原布局","Retain layout")
  };
  return Object.hasOwn(names,k) ? names[k] : k;
}
function selection(root,pad,s) {
  const p=s.access_proof, c=s.comparisons;
  const box=fold(text("为什么选择 pad","Why pad")+pad);
  box.open=!root.dataset.measured;
  box.append(note((p.reasons.length ? p.reasons.map(rule).join(" + ") : rule("pad0"))+
    "   ·   V → "+p.primary_pad+(p.geometries ? "   /   (Q,D) → " : "   /   D → ")+p.reference_pad+"   /   H → "+p.after_H+
    text("   /   最终 ","   /   Final ")+pad,true));
  box.append(note(text("读额度 ","Read allowance ")+num(p.allowance_lines)+text(" 行，额外分配 "," lines. Extra storage ")+num(p.extra_storage_bytes)+" B."));
  if (!english) {
    for (const line of p.notes||[]) box.append(note(line));
  }
  const final=s.rationale?.steps?.at(-1);
  for(const rival of final?.rivals||[]) {
    if(!rival.relations?.includes("QD_incomparable")) continue;
    const r=rival.resource;
    const change=v=>v.axis+" "+v.field+" "+num(v.before)+" → "+num(v.after);
    box.append(note("pad"+rival.relative_to+" → pad"+rival.pad+" · "+
      change(r.cheaper_for_rival[0])+" / "+change(r.dearer_for_rival[0])+
      text("。两者互不支配，新增分配相差 ",". Incomparable. Allocation difference ")+num(rival.more_bytes)+" B."));
  }
  const rules = {
    one_line:text("加一缓存行","Add one line"),unchanged:text("原布局","Original"),
    one_element:text("加一元素","Add one"),sector_aligned:text("扇区对齐","Sector aligned"),
    line_aligned:text("整行对齐","Line aligned"), odd_lines:text("奇数行距","Odd line count"),
    selected:text("推荐","Selected"),requested:text("指定","Requested")
  };
  const display=c.rows.map(r=>["pad"+r.pad, r.rules.map(k=>rules[k]||k).join(" / "),
    yn(r.V?.allowed),yn(r.Q0?.allowed),r.D ?
    [num(r.D.binary), ...(r.D.per_geometry ?? [r.D]).map(g=>
      ["group_mod","slice_mod","group_xor","slice_xor"].map(k=>num(g[k])).join(" · "))].join(" / ") : "—",
    num(r.extra_storage_bytes)]);
  box.append(table([text("补量","Pad"),text("来源","Rule"),"V","Q₀","D",text("额外字节","Extra bytes")],
    display,text("静态对照","Static comparisons"),[c.rows.findIndex(r=>r.pad===pad)]));
  box.append(note(text("相对 pad0 比较。D 依次为二进制、组取模、片取模、组异或、片异或。Q₀ 要求零读额度。未通过 Q₀ 时还可能有带额度证明。",
    "Relative to pad0. D lists binary, group and slice modulo, group and slice XOR. Q₀ assumes zero allowance. A bounded-cost proof can still apply.")));
  for (const w of c.witnesses) {
    const label="pad"+w.pad+" · ";
    if (w.type==="role_deficit") {
      const f=w.frontier.map(([x,y])=>"(S ≥ "+x+", L ≥ "+y+")").join(" ∪ ");
      box.append(note(label+f+text(" 内至少 "," has at least ")+num(w.minimum_unmatched)+text(" 条请求无法配对。"," unmatched requests.")));
    } else if (w.type==="placement_deficit") {
      box.append(note(label+text("放置缺口 ","Placement deficit ")+num(w.baseline)+" → "+num(w.candidate)+
        text(" 行"," lines")+" · "+w.family+" / "+w.ways+text(" 路"," ways")+" / "+num(w.slice_lines)+text(" 行每片"," lines per slice")));
    } else if (w.type==="cardinality_deficit") {
      box.append(note(label+text("覆盖量所需读额度至少 ","Read allowance at least ")+num(w.allowance_lower_bound_lines)+text(" 行。"," lines.")));
    }
  }
  const ranked=[];
  for (const a of c.decisions) for (const r of a.rows) {
    const causes={
      chosen:text("本阶段选中","Stage winner"),allowance:text("额度较高","Higher allowance"),
      storage:text("新增存储较多","Higher allocation"),minimum:text("最小代表","Minimum representative"),
      R:text("Q 与 D 联合受支配","Dominated on (Q,D)"),totals:text("块内合计较高","Greater block totals"),
      growth:text("块内增长较大","Greater block growth"),
      integer:text("整数较大","Larger integer"),V:text("V 受支配","Dominated in V"), D:text("D 受支配","Dominated in D")
    };
    ranked.push([a.stage==="supplement" ? text("补充证明","Supplement") : a.stage,
      r.pad,num(r.allowance_lines),causes[r.reason] || r.reason, r.by==null ? "—" : "pad"+r.by]);
  }
  if (ranked.length) {
    const detail=fold(text("候选的决胜过程","Decision trace"));
    detail.append(table([text("阶段","Stage"),"pad",text("额度（行）","Lines"),text("结果","Outcome"),text("胜者","Beaten by")],
      ranked,text("候选决胜","Ranking")));
    box.append(detail);
  }
  root.append(box);
}

function describeScope(key) {
  const t={
    original:text("原始组","Original"),holdout:text("外部首批","External I"),
    expanded:text("外部扩展","External II"),launch:text("启动对照","Launch contrast"),
    local:text("本地报告","Local record")
  };
  return t[key]||key;
}

function contrastDirection(key) {
  const labels={
    faster:text("加速","Faster"),slower:text("减速","Slower"),
    higher:text("相对收益提高","Larger effect"),lower:text("相对收益降低","Smaller effect"),
    unresolved:text("方向未定","Unresolved")
  };
  return labels[key] ?? "—";
}

const speed=v=>Number.isFinite(v) ? v.toFixed(5)+"×" : "—";
const percent=v=>Number.isFinite(v) ? (v>0?"+":"")+v.toFixed(2)+"%" : "—";
const versus=r=>"p"+r.candidate+" / p"+r.baseline;

export function timingBounds(root,data) {
  if (!data) return;
  const title=text("三次事件读数与快慢判断","Timing sensitivity to individual events");
  const box=fold(title);
  const savings=x=>{
    // Divide with integers before formatting. A visible sign must never
    // depend on rounding a very small nonzero to 0.000%.
    const a=BigInt(x[0]), b=BigInt(x[1]), v=b-a;
    if (!v) return "0%";
    const prefix=v>0n?"+":"−";
    const u=v>0n?v:-v;
    const pct=u*100000n/b;
    if (!pct) return prefix+"<0.001%";
    const digits=(pct*2n+1n)*b<=2n*u*100000n ? pct+1n : pct;
    return prefix+(digits/1000n)+"."+String(digits%1000n).padStart(3,"0")+"%";
  };
  const direction=contrastDirection;
  const conclusion=data.exact_direction==="unresolved" ?
    text("原始三进程未定，不寻找能使结果转正或转负的替换。","Unresolved across processes. No favorable replacements are sought.") :
    data.minimum_replacements==null ?
    text("在此条件下，全部替换仍保持原方向。","All such replacements retain the direction.") :
    text("最少替换 "+data.minimum_replacements+" 条读数即可使至少一个进程失去原严格方向。",
      "As few as "+data.minimum_replacements+" event replacement(s) can break the strict direction in one process.");
  box.append(note(text("每轮每个布局三条读数，至少保留其中两条，另一条可改成任意正数。末列给出节时率中位数的精确可达范围，显示值已舍入。",
    "Retain at least two of the three readings for each layout in each round. The third may be any positive value. The last column shows sharp bounds on median savings, rounded for display.")));
  box.append(table([text("种子","Seed"),text("节时率","Saving"),text("原布局先","Baseline first"),
    text("候选先","Candidate first"),text("可达范围","Attainable range")],
    data.processes.map(p=>[num(p.seed),savings(p.median),savings(p.baseline_first),savings(p.candidate_first),
    "["+savings(p.range[1])+", "+savings(p.range[0])+"]"]),title));
  if (!data.matches_reported) box.append(note(text(
    "精确有理数方向与原浮点判定不同。保留原记录，以下边界按输入精确值分析。",
    "Exact ratios differ in direction from the original floating-point calculation. Bounds use exact inputs. The recorded verdict is retained."),true));
  box.append(note(text("按进程和先后共六组 · ","Six process-by-order groups · ")+direction(data.split_order_direction)+"   /   "+
    text("精确计算 · ","Exact calculation · ")+direction(data.exact_direction),true));
  box.append(note(conclusion+" "+text("这是敏感性检验，不能据此认定某次实际读数有误，也不涵盖整组偏差。",
    "This is a sensitivity bound. It does not establish a measurement error or account for shifts of entire triplets.")));
  const example=data.processes.find(p=>p.break_witness?.edits.length===data.minimum_replacements);
  if (example) {
    const details=fold(text("复核最少替换 · 种子 ","Verify a minimum edit · seed ")+example.seed);
    const witness=example.break_witness;
    const rows=witness.edits.map(e=>[e.round+1,"pad"+e.pad,e.event+1,e.us.join(" / ")]);
    details.append(table([text("轮次","Round"),text("布局","Layout"),text("第几次","Reading"),
      text("替换时间 · μs","Substitute · μs")],rows,text("替换证人","A minimizing edit")));
    details.append(note(text("按计时原序从 1 编号。JSON 索引从 0 开始。替换后该进程节时率 ",
      "Rounds and readings start at 1 here and 0 in JSON. Edited process saving ")+savings(witness.resulting_ratio)));
    box.append(details);
  }
  root.append(box);
}

export function showLaunchProof(root,proof,expanded=false) {
  if (!proof) return;
  const title=text("同一访存图能否共用一个补量","Can the launches use a common pad?");
  const box=fold(title);
  box.open=expanded;
  const decisions=proof.decisions, front=proof.before_integer, family=proof.tied_V_Q0_and_selected_D;
  const format=values=>values.length ? values.map(v=>"pad"+v).join(", ") : text("无","None");
  const launches=proof.launches;
  const summary=decisions.common.length ?
    text("各启动推荐相同 · ","Same choice for all launches · ")+format(decisions.common) :
    text("固定一个整数至少有 "+decisions.minimum_conflicts+" / "+launches.length+" 项与原推荐不同。",
       "One fixed integer disagrees with at least "+decisions.minimum_conflicts+" of "+launches.length+" choices.");
  box.append(note(summary,true));
  box.append(table(["#", "Grid", "Block", text("补量","Choice"), text("依据","Reason"),
    text("额度（行）","Allowance"),text("末步决胜前","Before final tie")],
    launches.map((r,i)=>[i+1,dims(r.grid),dims(r.block),"pad"+r.pad,
      r.reasons.length?r.reasons.map(rule).join(" + "):rule("pad0"),
      num(r.allowance_lines),r.frontier.map(num).join(", ")]),title));
  box.append(note(text(
    "保留先前决定，放宽最后取最小整数这一步。共同候选 · ",
    "Keep earlier decisions and relax only the last integer tie. Common candidates · ")+format(front.common)));
  if (front.conflict) {
    box.append(note(text("去掉其中任一项即解除该子组冲突 · ","One irreducible conflict · ")+
      front.conflict.map(i=>"#"+(i+1)).join(", ")+text("。整组最少仍冲突 "+front.minimum_conflicts+" 项。",
        ". At least "+front.minimum_conflicts+" launches still disagree across the entire group.")));
  }
  if (family.common) {
    box.append(note(text(
      "另查结构。允许中性布局，要求每个启动相对原布局 V 等价、通过 Q₀ 且各项 D 均不超过本启动的推荐。共同补量 · ",
      "Separate structural test. Allow neutral layouts with V equivalent to the baseline, Q₀ and all D values at most those of each launch’s own choice. Shared pads · ")+format(family.common),true));
    box.append(note(text(
      "任何符合者都在每个 D 改善启动的提议中。提议交集 · ",
      "A qualifying pad must be proposed by every D-improving launch. Intersection · ")+format(family.candidates)));
    const rejects=family.checks.filter(x=>x.failed.length);
    if (rejects.length) {
      const detail=fold(text("哪些启动阻止共用","Which launches prevent reuse"));
      detail.append(table(["#","pad",text("失败项","Violations"),text("放置缺口（行）","Placement deficit"),
        text("相对推荐增大的 D","D increased vs choice")],rejects.map(r=>{
        const d=r.witness;
        return [r.index+1,r.pad,r.failed.map(k=>k==="Q0"?"Q₀":k).join(" / "),
          d?.type==="placement_deficit"?num(d.baseline)+" → "+num(d.candidate):"—",
          Object.entries(r.D_increases??{}).map(([k,v])=>k+" "+v.map(num).join(" → ")).join(", ")||"—"];
      }),text("不相容条件","Failed conditions")));
      box.append(detail);
    }
  }
  const m=proof.obligations;
  if (m?.minimal_conflicts?.length) {
    const detail=fold(text("最少需要哪些条件就能证明冲突","Minimal conflicting conditions"));
    const names={
      placement_mod:text("取模放置","Modulo placement"),placement_permutation:text("置换放置","Permutation placement"),
      binary:text("二进制","Binary"),group_mod:text("组取模","Group mod"),slice_mod:text("片取模","Slice mod"),
      group_xor:text("组异或","Group XOR"),slice_xor:text("片异或","Slice XOR")
    };
    detail.append(note(text(
      "各启动固定 V 等价和最坏读覆盖量不增。重新核对整个整数域后，留下 ",
      "All launches require tied V and non-increasing worst read coverage. The original integer domain then leaves ")+
      format(m.failures.map(r=>r.pad))+text("。去掉所有放置约束、保留各项 D 后的共同解 · ",
      ". All five D bounds, without placement · ")+format(m.without_placement)));
    const rows=m.minimal_conflicts.map(r=>[
      r.required.map(k=>names[k]).join(" + "),
      r.required.map(k=>names[k]+" → pad"+r.drop[k]).join(", ")
    ]);
    detail.append(table([text("任一组已足够排除","Each set is sufficient"),text("只去掉其中一项后可行","Remove one term to admit")],
      rows,text("最小冲突与删除见证","Minimal conflicts and deletion witnesses")));
    detail.append(note(text("只针对本组全部启动和原推荐的指标上界。每行仅保留所列条件及两个固定前提。下载记录可核对每个补量在何处失败。",
      "Each row keeps the two fixed premises and the listed conditions only, across all launches at the original bounds. Download the record to inspect each violation.")));
    box.append(detail);
  }
  box.append(note(text(
    "仅比较相同目标映射、活动域、硬件声明和上限。冲突只在列明的条件下成立，不能推断实际运行时间或全部数学可行性。",
    "The target map, active domain, hardware declaration and limit are fixed. Conflicts apply to the stated conditions only. Runtime and other feasibility rules remain open.")));
  root.append(box);
}

function launchComparisons(root,d) {
  if (!d) return;
  const title=text("同一工作量，两个启动与三种布局","Same work, two launches and three layouts");
  const box=fold(title);
  box.open=true;
  const blocks=d.arms.map(a=>dims(a.parameters.block));
  box.append(note(text(
    "默认、改选启动各 "+d.rounds+" 轮。选值分别为 pad"+d.arms[0].pad+"、pad"+d.arms[1].pad+
    "。奇数行距直接给 pad"+d.arms[1].odd_lines+"。表中加速比为每轮对照耗时除以候选耗时，再取中位数。",
    "Each launch has "+d.rounds+" rounds. Default and alternate choices are pad"+d.arms[0].pad+" and pad"+d.arms[1].pad+
    ". Odd pitch gives pad"+d.arms[1].odd_lines+". Speedup is the median of per-round reference time divided by candidate time.")));
  const rows=d.comparisons.map(r=>[blocks[r.arm],versus(r),speed(r.speedup),contrastDirection(r.direction),
    r.process_saved_pct.map(percent).join(" / "),speed(r.baseline_first),speed(r.candidate_first)]);
  const primary=d.comparisons.findIndex(r=>r.arm===1 && r.baseline===0 && r.candidate===d.arms[1].pad);
  box.append(table(["Block",text("候选 / 对照","Candidate / Ref"),text("加速比","Speedup"),
    text("三进程方向","By process"),text("每进程节时率","Saving by process"),
    text("对照先","Ref first"),text("候选先","Candidate first")],rows,title,[primary]));
  box.append(note(text(
    "每个进程独立取配对节时率中位数。只有三者严格同号才判方向。每个布局对单独核算，中位数之间不能连乘。下方硬件计数只覆盖高亮行。",
    "Direction requires three process medians of paired savings with the same strict sign. Medians of separate comparisons cannot be chained. Only the highlighted pair has counters below.")));
  box.append(table([text("与 pad0 比较","Against pad0"), text("加速比之比","Ratio of speedups"),
    text("方向","Direction"),text("按进程","By process"),text("默认先","Default first"),
    text("改选先","Alternate first")],d.interactions.map(r=>["pad"+r.pad,speed(r.ratio),contrastDirection(r.direction),
    r.process.map(speed).join(" / "),speed(r.default_first),speed(r.other_first)]),
    text("启动与补量的相互作用","Interaction of launch and padding")));
  box.append(note(text(
    "同一轮内用改选启动的加速比除以默认启动的加速比，再取中位数。比值大于 1 仅表示相对收益提高，单个启动仍可能减速。",
    "Each ratio divides the alternate speedup by the default speedup within a round. A median above one indicates a larger relative effect. Either launch can still slow down.")));
  root.append(box);
}

function placementComparisons(root,d) {
  if (!d) return;
  const title=text("独立干预 · 仅移动辅助操作数 ","Separate intervention · moved only ")+d.operand;
  const box=fold(title);
  const gaps=d.relative_bytes.map(x=>(x/(2**20))+" MiB");
  const axis=d.operand+" − "+d.target;
  box.append(note(text(
    "同一进程、同一输入和镜像，改变 "+axis+" 的虚拟基址间隔。两批复用相同的 "+d.seeds+" 个种子，共 48 轮。与上面的默认计时分开统计。",
    "The virtual base gap "+axis+" changed within a process with fixed input and image. Two batches reuse "+d.seeds+" seeds for 48 rounds. These are separate from the default timing.")));
  const rows=d.results.map(r=>[versus(r),...r.positions.map(p=>percent(p.saved_pct)+" · "+contrastDirection(p.direction)),
    speed(r.interaction),r.per_process.map(speed).join(" / ")]);
  box.append(table([text("候选 / 对照","Candidate / Ref"),...gaps,text("加速比之比","Ratio of speedups"),
    text("按进程","By process")],rows,title));
  box.append(note(text(
    "两列节时率相对各自同位置的对照。最后两列按轮计算第二间隔对第一间隔的加速比之比。该干预检验对辅助布局的敏感性，无法单独确定物理路由或缓存组映射。",
    "Savings use the reference at the same gap. The ratio divides the second gap’s speedup by the first within a round. This tests sensitivity to auxiliary placement. Physical routing and cache mapping remain unidentified.")));
  root.append(box);
}

function renderPage(root,doc) {
  root.replaceChildren();
  const d=doc.diagnosis, sel=doc.selection;
  const config=sel?.access_input;
  const tag=doc.pad===null ? "" : "pad"+doc.pad;
  const top=el("div",null,"ev-head");
  const title=el("div");
  title.append(el("p",describeScope(doc.scope),"ev-cap"),el("h2",doc.name));
  top.append(title);
  if (tag) top.append(el("span",tag,"ev-pad"));
  const state=el("div",verdict(doc),"ev-state");
  if (d?.timing) state.append(el("strong",d.timing.speedup.toFixed(4)+"×"));
  state.dataset.verdict=d?.timing?.direction||"";
  top.append(state);
  const facts=[d?.identity?.kernel,
    config?.matrix ? dims([config.matrix.rows,config.matrix.width]) : null,
    doc.pad!==null && (d||config) ? "grid "+dims(d?.identity.grid ?? config?.grid) : null,
    doc.pad!==null && (d||config) ? "block "+dims(d?.identity.block ?? config?.block) : null,
    d?.timing ? d.timing.rounds+text(" 轮配对"," paired rounds") : null
  ];
  root.append(top,el("p",facts.filter(Boolean).join("    /    "),"ev-meta"));
  root.dataset.measured=d?"true":"";
  if (sel) selection(root,doc.pad,sel);
  accounting(root,doc);
  showLaunchProof(root,doc.launch_proof);
  launchComparisons(root,doc.contrast);
  placementComparisons(root,doc.intervention);
  timingBounds(root,d?.timing?.sensitivity);
  if (d) renderDiagnosis(root,d);
  else if (doc.pad===null) root.append(note(text("无独立的物理行距，本项不参加选值。","No independent physical pitch. Excluded from selection.")));
  else root.append(note(doc.pad===0 ? text("保留原布局，未把自比记为一次真机加速。","The original pitch was retained. No measured win is imputed.") :
    text("这是运行前的数学选择。未附带真机计时。","Static mathematical decision. No timing observation supplied.")));
}

export function startReview() {
  const $=key=>document.getElementById("ev-"+key);
  const records=JSON.parse($("records").textContent);
  const multiple=records.length>1;
  const aggregate=$("aggregate") ? JSON.parse($("aggregate").textContent) : null;
  const overview=-2;
  let index=aggregate?overview:Math.max(0,records.findIndex(r=>r.diagnosis));
  const launches=records.filter(r=>r.scope==="launch").length;
  const historical=records.length-launches;
  const verified=records.filter(r=>r.diagnosis&&r.scope!=="launch").length;
  const root=$("page");
  const filters=[
    ["all","全部记录","All records",()=>true],
    ["historical","历史非零","Historical nonzero",r=>r.scope!=="launch" && r.pad>0],
    ["launch","启动对照","Launch contrasts",r=>r.scope==="launch"],
    ["zero","保留 pad0","Unchanged",r=>r.pad===0],
    ["out","不适用","Inapplicable",r=>r.pad===null],
    ["faster","历史加速","Faster · historical",r=>r.scope!=="launch" && r.diagnosis?.timing?.direction==="faster"],
    ["slower","历史减速","Slower · historical",r=>r.scope!=="launch" && r.diagnosis?.timing?.direction==="slower"],
    ["unresolved","历史未定","Unresolved · historical",r=>r.scope!=="launch" && r.diagnosis?.timing?.direction==="unresolved"],
    ["choices","有启动交集核对","Launch compatibility",r=>Boolean(r.launch_proof)],
    ["stable","替换后仍同向","Stable with replacements",r=>{
      const x=r.diagnosis?.timing?.sensitivity;
      return x?.matches_reported&&x.all_replacements_direction!=="unresolved";
    }],
    ["placement","辅助布局干预","Auxiliary placement",r=>Boolean(r.intervention)],
    ["labels","有实发分组","Issued groups",r=>Boolean(r.diagnosis?.request_binding?.transition_source)],
    ["cross","合并两序后新排除","New joint conflicts",r=>{
      const d=r.diagnosis?.common_response;
      return ["whole","count","first"].some(key=>Object.values(d?.[key]?.models||{}).some(m=>m.excluded_only_together));
    }]
  ];
  const key=r=>r.name+" / "+describeScope(r.scope)+(r.pad===null?"":" / pad"+r.pad);
  function show(i) {
    index=i;
    if (i<0 && i!==overview) {
      $("save").disabled=true;
      root.replaceChildren(note(text("没有匹配项，请调整筛选条件。","No matches. Adjust the filters.")));
      return;
    }
    $("save").disabled=false;
    if (i===overview && aggregate) {
      showOverview(root,aggregate,selectFilter);
      $("save").textContent=text("下载总览","Save summary");
    } else {
      renderPage(root,records[i]);
      $("save").textContent=text("下载记录","Save JSON");
    }
    $("home").setAttribute("aria-pressed",String(i===overview));
    if (multiple) {
      for (const item of $("items").children) {
        item.setAttribute("aria-current",String(Number(item.dataset.index)===i));
      }
      $("picker").value=String(i);
    }
  }
  function selectFilter(key) {
    $("find").value="";
    $("filter").value=key;
    index=key==="all"&&aggregate?overview:-1;
    filter();
    if (root.getBoundingClientRect().top<0) root.scrollIntoView({block:"start"});
  }
  function filter() {
    if (!multiple) return show(0);
    const query=$("find").value.trim().toLowerCase();
    const matches=filters.find(a=>a[0]===$("filter").value)?.[3] ?? (()=>true);
    const rows=records.map((r,i)=>[r,i]).filter(([r])=>matches(r)&&
      (key(r)+" "+(r.diagnosis?.identity?.kernel??"")).toLowerCase().includes(query));
    $("items").replaceChildren();
    $("picker").replaceChildren();
    const home=aggregate&&!query&&$("filter").value==="all";
    if (home) $("picker").append(new Option(text("研究总览","Study overview"),String(overview)));
    for (const [record,i] of rows) {
      const item=el("button");
      item.type="button";
      item.dataset.index=String(i);
      item.append(el("span",record.name),el("small",record.pad===null?"—":"p"+record.pad));
      item.title=key(record)+" · "+verdict(record);
      item.setAttribute("aria-label",item.title);
      item.addEventListener("click",()=>{
        show(i);
        if (root.getBoundingClientRect().top<0) root.scrollIntoView({block:"start"});
      });
      $("items").append(item);
      $("picker").append(new Option(key(record),String(i)));
    }
    $("count").textContent=rows.length+" / "+records.length;
    $("picker").disabled=!rows.length;
    show((home&&index===overview)||rows.some(([,i])=>i===index) ? index : rows[0]?.[1] ?? -1);
  }
  function language() {
    document.documentElement.lang=english?"en":"zh-CN";
    $("home").hidden=!aggregate;
    $("home").textContent=text("总览","Overview");
    $("locale").textContent=english?"中文":"English";
    $("title").textContent=text("行尾补量与四层证据","Row padding and evidence");
    $("save").textContent=text("下载记录","Save JSON");
    $("print").textContent=text("打印","Print");
    $("find-label").textContent=text("查找算子","Find a stage");
    $("find").placeholder=text("名称、核函数或 pad","Name, kernel or pad");
    $("filter-label").textContent=text("范围","Scope");
    $("pick-label").textContent=text("记录","Record");
    $("info").textContent=multiple ?
      text(historical+" 个默认阶段  ·  "+verified+" 项配对计时  ·  另有 "+launches+" 项启动对照",
        historical+" default stages  ·  "+verified+" paired timings  ·  "+launches+" separate launch contrasts") :
      text("本地离线复核","Offline review");
    const previous=$("filter").value;
    $("filter").replaceChildren();
    for (const [v,zh,en,f] of filters) {
      const n=records.filter(f).length;
      if (n) $("filter").append(new Option(text(zh,en)+"  ·  "+n,v));
    }
    if (previous) $("filter").value=previous;
    filter();
  }
  $("home").onclick=()=>selectFilter("all");
  $("locale").onclick=()=>{english=!english;language();};
  $("save").onclick=()=>{
    const record=records[index];
    const data=index===overview ? aggregate : multiple ? record : record.diagnosis && !record.selection ? record.diagnosis : record.selection && !record.diagnosis ? record.selection : record;
    const u=URL.createObjectURL(new Blob([JSON.stringify(data,null,2)],{type:"application/json"}));
    const link=el("a");
    link.href=u;
    link.download=index===overview ? "padding-overview.json" : "padding-record-"+(index+1)+".json";
    link.click();
    setTimeout(()=>URL.revokeObjectURL(u),2000);
  };
  let closed=[];
  window.addEventListener("beforeprint",()=>{
    for (const panel of root.querySelectorAll("details:not([open])")) {
      closed.push(panel);
      panel.open=true;
    }
  });
  window.addEventListener("afterprint",()=>{
    for (const panel of closed) panel.open=false;
    closed=[];
  });
  $("print").onclick=()=>window.print();
  $("find").oninput=filter;
  $("filter").onchange=filter;
  $("picker").onchange=()=>show(Number($("picker").value));
  $("aside").hidden=!multiple;
  $("main").classList.toggle("ev-one",!multiple);
  language();
}
