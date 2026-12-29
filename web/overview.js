// Optional, offline only. All counts are derived from this receipt archive.
function showOverview(root,s,go) {
  const title=text("默认选值与实测结果","Choices and measurements");
  const a=s.scope, z=s.stable, d=s.speed.all.directions_by_stage;
  const heading=label=>root.append(el("h3",label,"ev-subhead"));
  root.replaceChildren(el("p",text("研究总览","Study overview"),"ev-cap"),el("h2",title));
  root.append(note(text(
    a.total+" 个阶段中，"+a.eligible+" 个有独立可调的行距，对应 "+a.distinct+" 份规范化输入。"+
    (a.eligible-a.paired)+" 个保留 pad0。其余 "+a.paired+" 个均与原布局配对计时。另行开展的启动对照单列。",
    "Of "+a.total+" stages, "+a.eligible+" allow an independent pitch, representing "+a.distinct+
    " normalized maps. "+(a.eligible-a.paired)+" retain pad0. All "+a.paired+
    " nonzero choices were timed against pad0. Launch contrasts remain separate.")));
  const strip=el("div",null,"ev-strip");
  for (const kind of ["faster","slower","unresolved"]) {
    const button=el("button",null,"ev-band");
    button.type="button";
    button.dataset.kind=kind;

    button.append(el("b",d[kind]),el("span",contrastDirection(kind)));
    button.addEventListener("click",()=>go(kind));
    strip.append(button);
  }
  root.append(strip);
  const fixed=(x)=>Number(x).toFixed(4)+"×";
  const labels={original:text("原始组","Original"), external:text("外部合并","External"), all:text("全部阶段","All stages")};
  const rows=["original","external","all"].map(k=>{
    const v=s.speed[k], o=v.directions_by_stage;
    return [labels[k],v.stage.n,v.stage.nonzero,[o.faster,o.slower,o.unresolved].join(" / "),
      fixed(v.stage.measured),fixed(v.stage.all_with_pad0_equal_one)];
  });
  const n=s.speed.all.normalized;
  rows.push([text("规范化后等权","Equal by map"),n.n,n.nonzero,"—",fixed(n.measured),fixed(n.all_with_pad0_equal_one)]);
  root.append(table([text("口径","Scope"),text("适用","Eligible"),text("非零","Nonzero"),
    text("快 / 慢 / 未定","Faster / Slower / Open"),text("非零几何均值","Nonzero GM"),
    text("含 pad0","Incl. pad0")],rows,title,[2]));
  root.append(note(text(
    "加速比先按配对轮次取中位数，再作几何平均。末列将保留原值视为 1。规范化行先在同一输入内等权，再给每个输入相同权重。结果限于目标核，不含求解和重排。",
    "Each speedup is a median of paired ratios. The last column assigns one to unchanged layouts. The final row averages logs within a normalized map, then weights each map equally. These are kernel-only results, excluding host analysis and repacking.")));
  const buttons=(items)=>{
    const area=el("div",null,"ev-links");
    for(const [id,zh,en] of items) {
      const b=el("button",text(zh,en));
      b.type="button"; b.onclick=()=>go(id);
      area.append(b);
    }
    root.append(area);
  };
  heading(text("计时对单条读数的敏感性","Sensitivity to individual readings"));
  root.append(note(text(
    "在每轮每布局三条事件读数中，保留至少两条，允许另一条变成任意正数。仍保持同向的有 "+
    z.faster.length+" 个加速和 "+z.slower.length+" 个减速阶段。前者只有 "+z.positive_maps+" 份不同目标映射。",
    "Retain two of three times per layout and round. Allow the third to take any positive value. "+
    z.faster.length+" gains and "+z.slower.length+" regressions keep their direction. The gains represent "+z.positive_maps+" distinct target maps."),true));
  root.append(note(text(
    "其中 "+z.strict_wait.join("、")+" 两个顺序均有同向等待证据且发射周期相等，合计 "+z.strict_maps+" 份目标映射。该检查不代替原判定，也不能排除整组读数共同偏移。",
    z.strict_wait.join(", ")+" also have aligned wait changes with equal issue cycles in both orders, representing "+z.strict_maps+
    " target map(s). This check leaves recorded verdicts intact and cannot cover common shifts of entire triplets.")));
  buttons([["stable","逐项看稳定方向","Stable signs"],["historical","查看全部计时","All timings"],["placement","查看辅助布局干预","Auxiliary placement"]]);
  heading(text("简单行距建议经过哪些保护","Which guards constrain simple pitches?"));
  const controls=[
    ["one_element","加一元素","Add one"],["sector_aligned","扇区对齐","Sector aligned"],
    ["line_aligned","缓存行对齐","Line aligned"],["one_line","多加一缓存行","Add one line"],
    ["odd_lines","奇数整行距","Odd line count"]
  ].map(([k,zh,en])=>{
    const r=s.controls[k];
    return [text(zh,en),r.checked,r.positive,r.equal,r.V,r.Q0];
  });
  root.append(table([text("建议","Proposal"),text("域内","In range"),text("非零","Nonzero"),
    text("与推荐相同","Same pad"),text("首阻 V","V first"),text("首阻 Q₀","Q₀ first")],controls,text("静态对照","Static controls")));
  root.append(note(text(
    "最后两列只记相对 pad0 首个已知障碍。通过 V 和 Q₀ 不等于被选中。未通过 Q₀ 仍可有带额度证明。没有对应计时的补量未估算速度。",
    "Last columns show the first known obstruction relative to pad0. Passing both guards does not ensure selection. A bounded allowance can admit other layouts. No missing timing is estimated.")));
  const l=s.launches;
  root.append(note(text(
    "去重后 "+l.comparable+" 组同一访存图共有 "+l.launches+" 个启动。"+l.different+" 组改选，放宽末次整数决胜后仍有 "+l.no_last_tie_compromise+
    " 组无交集。仅看适用零额度核对的 "+l.D_groups+" 个改选组，"+l.D_incompatible+" 组无法同时保留 V 等价、Q₀ 和各自推荐的 D 分量上界。",
    l.comparable+" fixed maps contain "+l.launches+" distinct launches. Choices differ in "+l.different+" groups and "+l.no_last_tie_compromise+
    " groups have no overlap even before the final integer tie. Of "+l.D_groups+" changing groups eligible for the zero-allowance test, "+l.D_incompatible+
    " cannot jointly preserve tied V, Q₀ and each choice’s D bounds.")));
  buttons([["choices","查看启动交集","Launch comparisons"],["launch","两组真机对照","Two device contrasts"],["zero","保留原值","Unchanged"]]);
  heading(text("四层证据能排除什么","What the evidence excludes"));
  const c=s.orders.conditions, source=s.binding;
  root.append(note(text(
    "逻辑与独立实发投影的两布局绝对量有 "+source.same_absolute+" / "+a.paired+" 项相同，仅看差量则为 "+source.same_delta+
    " 项。核对两个采集顺序时，有 "+s.orders.excluded.unqualified_order+" 项采集失格，另有 "+s.orders.excluded.absolute_addresses_differ_or_unknown+
    " 项虚拟基址不一致或未核实。其余可检验共同响应。",
    "Logical and issued target totals match on both layouts in "+source.same_absolute+" / "+a.paired+" cases, compared with "+source.same_delta+
    " matching changes. Two-order tests exclude "+s.orders.excluded.unqualified_order+" cases with invalid captures and "+
    s.orders.excluded.absolute_addresses_differ_or_unknown+" with unverified or different bases.")));
  const counts=[["whole_total","整核 + 总缺失","Kernel + total misses"],["count_split","分源 + 缺失分列","Sources + split misses"],
    ["first_split","再加首次条件","Add first-touch bounds"]].map(([k,zh,en])=>{
    const r=c[k];
    return [text(zh,en),r.eligible,r.both_separately,r.together,r.deterministic];
  });
  root.append(table([text("模型","Model"),text("合格","Eligible"),text("分开均相容","Both separately"),
    text("共同单调","Joint monotonicity"),text("仅共同确定性","Determinism only")],counts,text("按顺序核对","Order checks")));
  root.append(note(text(
    "两种响应分别为未发射周期和长等待 warp 周期。共同检验要求两序使用同一个响应规律，同一组缺失同时解释两者。相容只能保留假设。流量变化无法单独定位延迟原因。",
    "No-issue cycles and long-wait warp cycles have separate response functions shared by both orders. One miss allocation must explain both. Compatibility leaves assumptions open. Traffic alone cannot locate a latency cause.")));
  buttons([["cross","跨序新排除项","New joint conflicts"],["labels","实发分组核对","Issued groups"]]);
  const cost=s.host;
  heading(text("一次求值的成本","One-time selection cost"));
  root.append(note(text(
    "对 "+cost.maps+" 份去名输入各运行一次，主机选值墙钟中位数 "+(cost.median_select_ns/1e6).toFixed(2)+" ms。仅在方向为加速且忽略重排等开销时，以每次配对节时中位数计算，覆盖一次求值需 "+num(cost.min_reuse)+" 至 "+num(cost.max_reuse)+" 次复用。单个算子可展开成本明细。",
    "One host solve for each of "+cost.maps+" serialized inputs had a median wall time of "+(cost.median_select_ns/1e6).toFixed(2)+" ms. For favorable directions alone, median paired savings would need "+num(cost.min_reuse)+" to "+num(cost.max_reuse)+" launches to cover this cost with no repacking or other overheads.")));
}
