// Render from the selected expression. No catalogue names, device measurements or fixed launch sizes.
const $ = selector => document.querySelector(selector);
const ns = "http://www.w3.org/2000/svg";
const num = x => x.toLocaleString("zh-CN");
const svg = (tag, attrs, text) => {
  const node = document.createElementNS(ns, tag);
  for (const [key, value] of Object.entries(attrs)) node.setAttribute(key, String(value));
  if (text !== undefined) node.textContent = text;
  return node;
};
const word = (x, y, text, anchor = "start", className = "") =>
  svg("text", {x, y, "text-anchor":anchor, class:className}, text);

function legend(swatch, text) {
  const node = document.createElement("span");
  node.className = swatch;
  node.textContent = text;
  return node;
}

function cells(root, x, y, width, count, padded = false) {
  const stride = width / count;
  const gap = Math.min(3, stride / 6);
  for (let i=0; i<count; i++) {
    root.append(svg("rect", {x:x+i*stride, y, width:stride-gap, height:17, rx:2.5,
      fill:padded ? "url(#hatch)" : "var(--plot-cell)"}));
  }
}

function tail(root, width, rows, pad, space) {
  const left = 35;
  const total = space - left;
  const cols = Math.max(8, Math.floor(total / 20));
  // Both segments are labelled. The ellipsis suppresses logical cells in very wide rows.
  const end = pad ? Math.max(1, Math.min(Math.ceil(cols * .23), pad)) : 0;
  const actual = Math.min(cols - end, width);
  const small = actual + end;
  const pitch = Math.min(38, total / small);
  const bar = Math.min(total, pitch * small);
  const extra = pitch * end;
  const center = left + (bar - extra)/2;
  const start = left + bar - extra;
  const skip = actual < width;
  const h = 37;
  root.append(word(center, 14, "W = " + num(width), "middle"));
  if (pad) root.append(word(start+extra/2, 14, "+" + pad, "middle","mint"));
  for (const [a, b, on] of [[left, start - 3, false], [start + 2, start + extra - 3, true]]) {
    if (!pad && on) continue;
    root.append(svg("path", {d:"M"+a+" 29v-5H"+b+"v5", fill:"none", stroke:on ? "var(--fill)" : "var(--plot-cell)"}));
  }
  for (let r=0; r<rows; r++) {
    const y = h + r*25;
    root.append(word(1,y+13,"r"+r));
    if (skip) {
      const leading = Math.floor((actual-1)/2);
      cells(root, left, y, pitch*leading, leading);
      const trailing = actual-leading-1;
      cells(root, start-pitch*trailing,y,pitch*trailing,trailing);
      root.append(word(left+pitch*(leading+.5)-1,y+11,"···","middle"));
    } else cells(root, left,y,pitch*actual,actual);
    if (pad) cells(root, start+2,y,extra-2,end,true);
  }
  return [legend("key-data", "逻辑数据"), ...(pad ? [legend("key-extra","行尾补量")] : []),
    legend("key-hint","行距示意，非等比例")];
}

function offsets(root, matrix, rows, pad, line, space) {
  const {width, element_bytes:size = 4, base = 0} = matrix;
  const x = 37, span = space-x-53;
  root.append(word(1,15,"行"), word(x,15,"0"), word(x+span/2,15,line/2+" B","middle"),
    word(x+span,15,line+" B","end"));
  const labels = [];
  for (let r=0; r<rows; r++) {
    const y = 40+r*25;
    const offset = p => Number((BigInt(base)+BigInt(r)*BigInt(size)*BigInt(width+p))%BigInt(line));
    const a=offset(0), b=offset(pad);
    labels.push("行 "+r+" 从 "+a+" 到 "+b+" 字节");
    const mark = v => x + span*v/line;
    root.append(word(1,y+5,"r"+r),svg("rect",{x,y:y-5,width:span,height:10,rx:3,fill:"var(--plot-dark)"}));
    for (const i of [0,.25,.5,.75,1]) {
      root.append(svg("path",{d:"M"+(x+i*span)+" "+(y-6)+"v12",stroke:"var(--plot-cell)"}));
    }
    root.append(svg("line",{x1:mark(a),x2:mark(b),y1:y,y2:y,stroke:"var(--fill)","stroke-width":2}),
      svg("circle",{cx:mark(a),cy:y,r:7,fill:"var(--ink)",stroke:"var(--paper)","stroke-width":1.8}),
      svg("rect",{x:mark(b)-4,y:y-4,width:8,height:8,rx:1.25,fill:"var(--fill)"}),
      word(space-1,y+5,b+" B","end","mint"));
  }
  root.setAttribute("aria-label","行首在 "+line+" 字节缓存行中的偏移。" + labels.join("。"));
  return [legend("key-old","原布局"),legend("key-now","补量后"),legend("key-hint","行首偏移量 / B")];
}

export function mountChart() {
  const host=$("#plot-area");
  const buttons=[...$("#chart-modes").querySelectorAll("button")];
  let view="tail", lastWidth=0, data;
  function draw() {
    if (!data?.access_input || !host.clientWidth) { lastWidth=0; return; }
    lastWidth = host.clientWidth;
    const w = Math.max(232, lastWidth);
    const m = data.access_input.matrix, p = data.pad;
    const rows=Math.min(4,m.rows);
    const root=svg("svg", {viewBox:"0 0 "+w+" "+(39+rows*25), width:w, height:39+rows*25,
      role:"img", "aria-label":"行距示意图。每行 "+num(m.width)+" 个逻辑元素，末尾补 "+p+" 个元素。"});
    const defs = svg("defs", {});
    const pattern = svg("pattern", {id:"hatch",width:6,height:6,patternUnits:"userSpaceOnUse"});
    pattern.append(svg("rect",{width:6,height:6,fill:"var(--fill)"}),
      svg("path",{d:"M-1 1L1 -1M0 6L6 0M5 7L7 5",stroke:"var(--strong)","stroke-width":1.2}));
    defs.append(pattern);
    root.append(defs);
    const items=view==="tail" ? tail(root,m.width,rows,p,w) : offsets(root,m,rows,p,data.line_bytes,w);
    host.replaceChildren(root);
    $("#chart-key").replaceChildren(...items);
  }
  buttons.forEach(button=>button.addEventListener("click",()=>{
    view=button.dataset.chart;
    for(const item of buttons) item.setAttribute("aria-pressed",String(button===item));
    draw();
  }));
  new ResizeObserver(()=>{ if (host.clientWidth!==lastWidth) draw(); }).observe(host);
  return value=>{ data=value; draw(); };
}
