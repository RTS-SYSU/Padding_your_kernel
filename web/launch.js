// Preview only. The Python adapter validates every draft again, including
// the actual launch sent to the isolated timing and counter workers.
const fmt = new Intl.NumberFormat("zh-CN");
const axes = ["x", "y"];
const dimensions = pair => pair[1] === 1 ? String(pair[0]) : pair.join(" × ");
const valid = pair => pair.every(v => Number.isSafeInteger(v) && v > 0);

export class LaunchEditor {
  constructor(form) {
    this.form = form;
    this.mode = form.querySelector("#grid-mode");
  }

  field(name) { return this.form.elements.namedItem(name); }
  read(key) { return axes.map(a => this.field(key + "_" + a).valueAsNumber); }

  write(key, pair) {
    axes.forEach((a, i) => { this.field(key + "_" + a).value = pair[i] ?? ""; });
  }

  load(spec, values = {}, mode) {
    this.spec = spec;
    const {policy, stage_parameter: position} = spec;
    for (const name of ["width", "rows"]) {
      const input = this.field(name);
      input.disabled = !spec.target;
      input.readOnly = !spec.resizable;
      input.min = spec.min_dim;
      input.max = spec.resizable ? (name === "width" ? spec.max_width : spec.max_dim) : 2147483647;
      input.step = spec.step;
      input.value = values[name] ?? spec[name] ?? "";
      input.placeholder = spec.target ? "" : "不适用";
    }
    const input = this.field("position");
    input.disabled = !position;
    document.querySelector("#position").hidden = !position;
    if (position) {
      document.querySelector("#position-label").textContent = position.label;
      input.min = position.min;
      input.value = values[position.key] ?? position.default;
    }
    axes.forEach((a, i) => { this.field("block_" + a).readOnly = i >= policy.axes; });
    this.mode.replaceChildren();
    if (policy.grid_rule === "cover") {
      this.mode.add(new Option("自动覆盖", "auto"));
      this.mode.add(new Option("手动输入", "manual"));
      // An original overlaunch may differ from the smallest covering grid.
      const origin = spec.launches[0];
      if (origin.grid.some((g, i) => g !== Math.ceil(policy.extent[i] / origin.block[i]))) {
        this.mode.add(new Option("原始 Grid", "original"));
      }
    } else {
      const fixed = policy.grid_rule === "fixed";
      this.mode.add(new Option(fixed ? "原始固定" : "精确覆盖", fixed ? "fixed" : "exact"));
    }
    this.mode.disabled = this.mode.options.length < 2;
    if (values.block) {
      this.write("block", values.block);
      this.write("grid", values.grid);
      const manual = values.grid.some((v, i) => v !== this.required()[i]);
      if (policy.grid_rule === "cover") this.mode.value = mode || (manual ? "manual" : "auto");
      if (!this.mode.value) this.mode.selectedIndex = 0;
      this.refresh();
    } else {
      this.useLaunch(0);
    }
  }

  extent() {
    if (!this.spec.resizable) return this.spec.policy.extent;
    const rows = this.field("rows").valueAsNumber;
    return this.spec.policy.axes === 1 ? [rows, 1] : [this.field("width").valueAsNumber, rows];
  }

  required(block = this.read("block")) {
    const extent = this.extent();
    if (!extent) return this.spec.launches[0].grid;
    if (!valid(block) || !valid(extent)) return [];
    return extent.map((n, i) => Math.ceil(n / block[i]));
  }

  useLaunch(index) {
    const {block, grid} = this.spec.launches[index];
    this.write("block", block);
    this.write("grid", grid);
    if (this.spec.policy.grid_rule === "cover") {
      this.mode.value = index === 0 && this.mode.options.length === 3 ? "original" : "auto";
    }
    this.refresh();
  }

  title(item, index) {
    const grid = this.spec.resizable ? this.required(item.block) : item.grid;
    const label = index === 0 ? "原始 Block" : "Block";
    return label + " " + dimensions(item.block) + " · Grid " + (grid.length ? dimensions(grid) : "—");
  }

  issue() {
    const {policy, resizable, stage_parameter: pos, max_elements, step, min_dim, max_width, max_dim} = this.spec;
    const width = this.field("width").valueAsNumber;
    const rows = this.field("rows").valueAsNumber;
    if (resizable) {
      if (!valid([width, rows])) return "请输入正整数行数和宽度。";
      if (width > max_width || rows > max_dim || Math.min(width, rows) < min_dim)
        return "宽度范围 " + min_dim + "–" + max_width + "，行数范围 " + min_dim + "–" + max_dim + "。";
      if (width % step || rows % step) return "行数与宽度都须为 " + step + " 的倍数。";
      if (width * rows > max_elements) return "总元素数不能超过 " + fmt.format(max_elements) + "。";
    }
    if (pos) {
      if (pos.key === "k" && width > rows) return "当前 QR 阶段要求行数不小于宽度。";
      const v = this.field("position");
      if (!v.validity.valid) return pos.label + " 须是 " + v.min + " 到 " + v.max + " 之间的整数。";
    }
    const [x, y] = this.read("block");
    const [gx, gy] = this.read("grid");
    if (!valid([x, y]) || x * y > 1024) return "Block 各轴须为正整数，每块最多 1024 个线程。";
    if (policy.block_sum && x + y > policy.block_sum)
      return "当前工具要求 Block X + Y ≤ " + policy.block_sum + "。";
    if (policy.grid_rule === "fixed") return "";
    if (policy.grid_rule === "exact" && this.extent().some((n, i) => n % [x, y][i]))
      return "Block 各轴须整除计算区域 " + dimensions(this.extent()) + "。";
    if (!valid([gx, gy])) return "请输入正整数 Grid。";
    const required = this.required();
    if (gx < required[0] || gy < required[1]) return "Grid 覆盖不足，至少需要 " + dimensions(required) + "。";
    if (gy > 65535 || gx * gy * x * y > policy.max_threads)
      return "Grid Y 至多 65535，总线程数不能超过 " + fmt.format(policy.max_threads) + "。";
    return "";
  }

  refresh(changed = "") {
    const {policy, stage_parameter: pos} = this.spec;
    if (pos) this.field("position").max = pos.key === "k" ? Math.max(0, Number(this.field("width").value) - 1) : pos.max;
    if (this.mode.value === "original" && changed.startsWith("block_")) this.mode.value = "auto";
    const required = this.required();
    if (this.mode.value === "original") this.write("grid", this.spec.launches[0].grid);
    if (["auto", "exact"].includes(this.mode.value)) {
      const split = this.mode.value === "exact" && this.extent().some((n, i) => n % this.read("block")[i]);
      this.write("grid", split ? [] : required);
    }
    axes.forEach((a, i) => {
      this.field("grid_" + a).readOnly = this.mode.value !== "manual" || i >= policy.axes;
    });
    const [x, y] = this.read("block");
    const [gx, gy] = this.read("grid");
    const stats = {"thread-count": x * y, "warp-count": Math.ceil(x * y / 32),
      "block-count": gx * gy, "launch-count": gx * gy * x * y};
    for (const [id, value] of Object.entries(stats)) {
      document.getElementById(id).textContent = valid([value]) ? fmt.format(value) : "—";
    }
    document.querySelector("#min-grid").textContent = policy.grid_rule === "cover" && required.length
      ? "最小覆盖 Grid " + dimensions(required) : "";
    const alert = document.querySelector("#launch-error");
    alert.textContent = this.issue();
    alert.hidden = !alert.textContent;
  }

  values() {
    const problem = this.issue();
    if (problem) throw new Error(problem);
    const position = this.spec.stage_parameter;
    const p = {block: this.read("block"), grid: this.read("grid")};
    if (position) p[position.key] = this.field("position").valueAsNumber;
    return p;
  }
}

export function liveLimit(p) {
  if (p.base != null && !/^(?:0[xX][a-fA-F0-9]{1,16}|[0-9]{1,20})$/.test(p.base))
    return "请输入有效的十进制或十六进制基址。";
  if (BigInt(p.base ?? 0) % 4096n !== 0n) return "仅静态计算。真机实验的基址须是 4096 B 的倍数。";
  if (4096 % (p.line_bytes ?? 128)) return "仅静态计算。真机实验要求缓存行大小能整除 4096 B。";
  return "";
}

export function label(p) {
  const position = p.k != null ? " · k=" + p.k : p.slice != null ? " · i=" + p.slice : "";
  return p.preset + (p.rows ? " · " + p.rows + " 行 × " + p.width + " 列" : "") + position;
}

export function launchName(p) {
  return "Grid " + dimensions(p.grid) + " · Block " + dimensions(p.block);
}
