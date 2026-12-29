// Run via browser_workbench.py against its loopback-only fake GPU fixture.
const assert = require("node:assert/strict");
const {chromium} = require("playwright");
const path = require("node:path");
const fs = require("node:fs/promises");

async function main() {
  const url = process.argv[2];
  const browser = await chromium.launch({executablePath: process.env.CHROME_PATH || undefined});
  const page = await browser.newPage({viewport: {width: 1440, height: 900}, locale: "zh-CN"});
  const errors = [], jobs = [];
  page.setDefaultTimeout(20000);
  page.on("pageerror", error => { errors.push(error.message); console.error(error); });
  page.on("request", req => {
    const route = new URL(req.url()).pathname;
    if (["/api/run", "/api/profile"].includes(route)) jobs.push({route, ...req.postDataJSON()});
  });
  const loc = sel => page.locator(sel);
  const click = sel => loc(sel).click();
  const fill = (name, value) => loc('[name="' + name + '"]').fill(String(value));
  const expectValue = async (name, value) => assert.equal(await loc('[name="' + name + '"]').inputValue(), String(value));
  const choose = name => loc("#preset").selectOption(name);
  const idle = () => loc("#inputs:not([inert])").waitFor({state: "attached"});
  const pad = async value => {
    await idle();
    if (await loc("#form-error").isVisible()) throw Error(await loc("#form-error").innerText());
    assert.equal(await loc("#pad-value").textContent(), String(value));
  };
  const visit = name => click('.nav [data-go="' + name + '"]');
  const calculate = async value => {
    await click("#calculate");
    await pad(value);
  };
  const shot = async file => {
    if (process.env.WORKBENCH_SHOTS) await page.screenshot({
      path: path.join(process.env.WORKBENCH_SHOTS, file + ".png"), fullPage: true});
  };
  try {
    await page.goto(url);
    await pad(16);
    assert.match(await loc("#map-summary").textContent(), /行内位置/);
    assert.match(await loc("#window-proof").textContent(), /8,192 行/);
    assert.doesNotMatch(await loc("#window-proof").textContent(), /null|undefined/);
    assert.equal(await loc("#bound-table tbody tr").count(), 11);
    assert.match(await loc("#spread-info").textContent(), /256 组、4 路、4 片/);
    assert.deepEqual(await loc(".nav a").allTextContents().then(a => a.map(t => t.trim())),
      ["补量计算", "选值依据", "四层解释"]);
    assert.equal(await loc("#add-comparison, #copy-config, #config-comparison").count(), 0);
    assert.equal(await loc("#calculate + #run").count(), 1);
    assert.equal((await loc("#run").textContent()).trim(), "真机验证");
    await shot("initial");
    await visit("proof");
    await click("[data-item=alternates]");
    await loc("#audit-pad").fill("48");
    await click("#audit-run");
    await loc("#audit-report").waitFor();
    assert.match(await loc("#audit-status").innerText(), /最终 16/);
    assert.match(await loc("#audit-rows .audit-choice").innerText(), /pad16/);
    assert.match(await loc("#audit-rows").innerText(), /附加/);
    assert.doesNotMatch(await loc("#audit-rows").innerText(), /undefined|null|NaN/);
    await click("#audit-ranks > summary");
    assert.match(await loc("#audit-ties").innerText(), /分配更少/);
    assert.equal(jobs.length, 0);
    if (process.env.WORKBENCH_SHOTS) {
      await loc("#pitch-audit").screenshot({path: path.join(process.env.WORKBENCH_SHOTS, "audit.png")});
    }
    await page.setViewportSize({width: 360, height: 760});
    assert.ok(await page.evaluate(() => document.documentElement.scrollWidth <= innerWidth));
    assert.ok(await loc("#audit-rows").evaluate(x => x.scrollWidth >= x.clientWidth));
    await page.setViewportSize({width: 1440, height: 900});
    await loc("#audit-pad").fill("65");
    assert.equal(await loc("#audit-report").isVisible(), false);
    assert.equal(await loc("#audit-pad").evaluate(x => x.checkValidity()), false);
    await visit("calculate");
    assert.equal(await loc("#preset option").count(), 44);
    const presets = await page.evaluate(() => JSON.parse(document.querySelector("#bootstrap").textContent).presets);
    for (const [name, spec] of Object.entries(presets)) {
      await choose(name);
      const actual = await page.evaluate(() => {
        const f = document.querySelector("#inputs");
        const xy = k => ["x", "y"].map(a => f.elements.namedItem(k + "_" + a).valueAsNumber);
        return {block: xy("block"), grid: xy("grid"), ok: f.checkValidity() && document.querySelector("#launch-error").hidden};
      });
      assert.deepEqual(actual, {...spec.launches[0], ok: true}, name);
    }
    await choose("kmeans");
    await expectValue("grid_x", 1936);
    await loc("#grid-mode").selectOption("auto");
    await expectValue("grid_x", 1930);
    await loc("#grid-mode").selectOption("manual");
    await fill("grid_x", 1900);
    await fill("block_x", 128);
    await expectValue("grid_x", 1900);
    assert.match(await loc("#launch-error").innerText(), /3860/);
    await click("#reset-config");
    await expectValue("grid_x", 1936);
    await choose("cfd");
    await fill("block_x", 512);
    assert.match(await loc("#launch-error").innerText(), /整除/);
    await fill("block_x", 96);
    await expectValue("grid_x", 1012);
    await choose("hotspot3D");
    await fill("block_x", 31);
    assert.match(await loc("#launch-error").innerText(), /整除/);
    await choose("3DCONV");
    await loc("#launch").selectOption("1");
    await expectValue("block_x", 16);
    await expectValue("grid_x", 16);
    await loc("#launch").selectOption("0");
    await calculate(0);
    await click("#launch-detail");
    await click("#launch-info .primary");
    await fill("block_x", 16);
    await fill("block_y", 16);
    await expectValue("grid_x", 16);
    await expectValue("grid_y", 16);
    await calculate(32);
    await fill("position", 255);
    assert.match(await loc("#launch-error").innerText(), /254/);
    await fill("position", 2);
    await calculate(32);
    await click("#reset-config");
    await expectValue("position", 1);
    await pad(0);
    await choose("srad");
    await fill("width", 2000);
    await fill("rows", 2000);
    await expectValue("grid_x", 125);
    assert.equal(await loc('[name="block_x"]').getAttribute("readonly"), "");
    await calculate(0);
    await choose("GRAMSCHM");
    await fill("position", 31);
    await calculate(32);
    await click("#save-config");
    await loc("#config-name").fill("QR 第 31 列");
    await click("#confirm-config");
    await click("#reset-config");
    await expectValue("position", 0);
    await loc("#launch").selectOption({label: "QR 第 31 列"});
    await expectValue("position", 31);
    await pad(32);
    await click("#maps-mode");
    await loc("#map-inputs button.primary").click();
    await loc("#pad-result").waitFor();
    assert.equal(await loc("#pad-value").textContent(), "32");
    assert.equal(await loc("#run").isVisible(), false);
    await click("#preset-mode");
    await pad(32);
    await choose("MVT");
    await fill("width", 7);
    await fill("rows", 2);
    await fill("block_x", 1);
    await loc("#grid-mode").selectOption("manual");
    await fill("grid_x", 3);
    await click("[data-dialog=advanced]");
    await click("[data-item=assumptions]");
    await click('[name="translation"]');
    await fill("window_bytes", 4096);
    await fill("capacity", 16);
    await click('[name="warp_order"]');
    await fill("interference", 0);
    await click("#accept-advanced");
    await click("#save-config");
    await loc("#config-name").fill("manual+conditions");
    await click("#confirm-config");
    await choose("bfs");
    await calculate("不适用");
    await choose("MVT");
    await click("[data-dialog=advanced]");
    await click("[data-item=hardware]");
    await fill("base", 4);
    await click("#accept-advanced");
    await fill("max_pad", 0);
    assert.ok(await loc("#run").isDisabled());
    assert.ok(await loc("#run-limit").isVisible());
    await calculate(0);
    assert.ok(await loc("#run").isDisabled());
    assert.match(await loc("#live-limit").textContent(), /4096/);
    assert.equal(jobs.length, 0);
    for (const w of [1440, 1024, 820, 768, 390, 320]) {
      await page.setViewportSize({width: w, height: 900});
      const metrics = await page.evaluate(() => ({
        width: document.documentElement.scrollWidth,
        clipped: [...document.querySelectorAll("input, select, button")].filter(el =>
          el.clientWidth && el.scrollWidth > el.clientWidth + 3 && !el.closest(".table-region"))
          .map(el => el.id || el.name)
      }));
      assert.ok(metrics.width <= w, JSON.stringify({w, ...metrics}));
      if (metrics.clipped.length) console.log("check controls", w, metrics.clipped);
      if ([1024, 390, 320].includes(w)) await shot("layout-" + w);
    }
    await page.setViewportSize({width: 1280, height: 850});
    await page.reload();
    await pad(16);
    await choose("MVT");
    await loc("#launch").selectOption({label: "manual+conditions"});
    await expectValue("grid_x", 3);
    await expectValue("window_bytes", 4096);
    await expectValue("interference", 0);
    assert.equal(await loc("#grid-mode").inputValue(), "manual");
    assert.equal(await loc('[name="warp_order"]').isChecked(), true);
    await click("#calculate");
    await pad(1);
    await click("#run");
    await idle();
    assert.equal(jobs.length, 1);
    assert.equal(jobs[0].conditions.translation.order, "warp");
    assert.equal(jobs[0].conditions.translation.interference, 0);
    assert.deepEqual(jobs[0].grid, [3, 1]);
    assert.equal(await loc("#timing").isVisible(), true);
    jobs.length = 0;
    await visit("calculate");
    await choose("GRAMSCHM");
    await loc("#launch").selectOption({label: "QR 第 31 列"});
    await expectValue("position", 31);
    await calculate(32);
    await click("#delete-config");
    await click("#confirm-config");
    assert.equal(await loc("#launch option").filter({hasText: /^QR 第 31 列$/}).count(), 0);
    await click("#run");
    await pad(32);
    assert.equal(jobs.length, 1);
    assert.equal(jobs[0].preset, "GRAMSCHM");
    assert.equal(jobs[0].k, 31);
    assert.equal(await loc("#measurement").isVisible(), true);
    assert.equal(await loc("#timing tr").count(), 5);
    await click("#timing-evidence summary");
    assert.match(await loc("#timing-evidence").innerText(), /全部替换仍保持原方向/);
    assert.equal(await loc("#timing-evidence tbody tr").count(), 3);
    assert.match(await loc("#timing").innerText(), /各进程节时率中位数/);
    assert.match(await loc("#timing").innerText(), /15\.000% \/ 15\.000% \/ 15\.000%/);
    const downloaded = page.waitForEvent("download");
    await click("#download");
    const result = JSON.parse(await fs.readFile(await (await downloaded).path(), "utf8"));
    assert.equal(result.measurement.rounds, 24);
    assert.equal(result.parameters.k, 31);
    await visit("calculate");
    assert.match(await loc("#pad-speedup").innerText(), /1.1765×/);
    await click("#open-analysis");
    await click("#profile");
    await idle();
    assert.deepEqual(jobs.map(q => q.route), ["/api/run", "/api/profile"]);
    assert.equal(jobs[1].k, 31);
    assert.equal(await loc("#measurement").isVisible(), false);
    await click("#view-timing");
    assert.equal(await loc("#timing").isVisible(), true);
    await click("#view-profile");
    assert.equal(await loc("#measurement").isVisible(), false);
    // One click validates the edited launch and submits only its resolved parameters.
    await visit("calculate");
    await choose("GEMM");
    await fill("block_x", 24);
    await expectValue("grid_x", 22);
    await click("#run");
    await idle();
    assert.equal(jobs.length, 3);
    assert.equal(jobs[2].preset, "GEMM");
    assert.deepEqual(jobs[2].block, [24, 8]);
    assert.match(await loc("#form-error").innerText(), /模拟单项失败/);
    assert.ok(await loc("#run").isEnabled());
    assert.equal(await loc("#pad-speedup").isVisible(), false);
    await choose("3DCONV");
    await click("#run");
    await pad(0);
    assert.equal(jobs.length, 4);
    assert.equal(jobs[3].preset, "3DCONV");
    assert.match(await loc("#timing").innerText(), /原布局单次校验耗时/);
    assert.deepEqual(errors, []);
    await require("./accessibility.cjs")(browser, url);
    console.log("PASS: launch editor, persistence, direct verification, independent receipts and recovery");
  } catch (error) {
    console.error((await loc("body").innerText()).slice(0, 1250));
    await shot("failed");
    throw error;
  } finally {
    await browser.close();
  }
}
main().catch(error => { console.error(error); process.exitCode = 1; });
