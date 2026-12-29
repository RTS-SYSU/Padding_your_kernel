// Run against the same loopback-only stub server as the interaction suite.
const assert = require("node:assert/strict");
const axe = require("axe-core");

module.exports = async function accessibility(browser, url) {
  const page = await browser.newPage({locale: "zh-CN", reducedMotion: "reduce",
    viewport: {width: 1280, height: 720}});
  const errors = [], submissions = [];
  const loc = selector => page.locator(selector);
  const visit = id => loc('.nav [data-go="' + id + '"]').click();
  const press = key => page.keyboard.press(key);
  page.setDefaultTimeout(15000);
  page.on("pageerror", e => errors.push(e.message));
  page.on("request", r => {
    if (r.method() === "POST") submissions.push(new URL(r.url()).pathname);
  });
  let scans = 0;
  async function scan(title, fit = false) {
    const metrics = await page.evaluate(() => [innerWidth, innerHeight,
      document.documentElement.scrollWidth, document.documentElement.scrollHeight]);
    assert.ok(metrics[0] >= metrics[2], title + " horizontal overflow " + metrics);
    if (fit) assert.ok(metrics[1] >= metrics[3], title + " vertical overflow " + metrics);
    const violations = await page.evaluate(async source => {
      const engine = Function(source + ";return axe;")();
      const data = await engine.run(document, {
        runOnly: ["wcag2a","wcag2aa","wcag21a","wcag21aa","wcag22aa","best-practice"]
      });
      return data.violations.map(v => ({id:v.id, nodes:v.nodes.slice(0,5).map(n => n.target),
        summary:v.nodes[0].failureSummary}));
    }, axe.source);
    assert.deepEqual(violations, [], title + " " + JSON.stringify(violations));
    scans++;
  }
  async function keyboardTo(selector) {
    for (let i=0; i<48; i++) {
      await press("Tab");
      if (await loc(selector).evaluate(e => document.activeElement === e)) {
        assert.equal(await loc(selector).evaluate(e => e.matches(":focus-visible") &&
          getComputedStyle(e).outlineStyle !== "none"), true, selector);
        return;
      }
    }
    assert.fail("Keyboard cannot reach " + selector);
  }
  try {
    await page.goto(url);
    await loc("#pad-result").waitFor();
    await scan("desktop", true);
    await keyboardTo(".skip");
    await press("Enter");
    await keyboardTo('[data-dialog="advanced"]');
    await press("Enter");
    await loc("#advanced[open]").waitFor();
    await scan("dialog");
    await keyboardTo('[data-item="assumptions"]');
    await press("Space");
    await scan("optional conditions");
    await press("Escape");
    assert.equal(await loc('[data-dialog="advanced"]').evaluate(el => el === document.activeElement), true);
    await loc('[name="block_x"]').click();
    assert.equal(await loc('[name="block_x"]').evaluate(el=>el===document.activeElement),true);
    await visit("proof");
    await scan("decision");
    await loc("#decision-path summary").click();
    assert.match(await loc("#decision-path").innerText(), /片异或.*带内置换缺口/);
    await loc("[data-item=measurements]").click();
    await scan("geometry");
    await visit("layers");
    await scan("layers");
    await loc('[data-layer="2"]').click();
    await scan("execution");
    await visit("calculate");
    await page.goBack();
    await loc('.nav [data-go="layers"][aria-current="page"]').waitFor();
    await page.goForward();
    await loc("#inputs").waitFor();
    await page.setViewportSize({width:640, height:360}); // 1280x720 at 200% equivalent.
    await scan("compact");
    await page.setViewportSize({width:390, height:844});
    await scan("phone settings",true);
    await loc("#calculate").click();
    await loc("#answer").waitFor();
    await scan("phone result",true);
    await loc('[data-chart="offset"]').click();
    await page.waitForFunction(()=>document.querySelector("#plot-area svg")?.ariaLabel.includes("偏移"));
    assert.match(await loc("#plot-area svg").getAttribute("aria-label"), /到 64 字节/);
    await loc('[data-pane-target="setup"]').click();
    await loc("#maps-mode").click();
    await loc("#access-json").waitFor();
    await loc("#access-json").fill('{"matrix":');
    await loc("#map-inputs .primary").click();
    await loc('#access-json[aria-invalid="true"]').waitFor();
    await scan("invalid expression");
    // Declaring no set or slice assumptions still permits a strict read bound.
    const map = {matrix:{rows:2,width:8,base:"0x20000000000000"},block:[64,1],grid:[1,1],
      accesses:[{kind:"ld",row:"1",col:"3+tx//32"}], max_pad:1, sector_bytes:4,line_bytes:16,geometries:[]};
    await loc("#access-json").fill(JSON.stringify(map));
    await loc("#map-inputs .primary").click();
    await loc("#answer").waitFor();
    assert.equal(await loc("#pad-value").textContent(),"1");
    assert.match(await loc("#qualifier").textContent(),/Q/);
    await page.waitForFunction(()=>document.querySelector("#plot-area svg")?.ariaLabel.includes("到 4 字节"));
    await page.setViewportSize({width:320, height:780});
    await scan("320px result");
    await visit("proof");
    await loc("[data-item=measurements]").click();
    assert.equal(await loc("#bound-table tbody tr").count(),7);
    await scan("320px metrics");
    await visit("layers");
    const before = submissions.length;
    await loc("#layers-empty [data-dialog=import-dialog]").click();
    await scan("import");
    const upload = obj => loc("#import-file").setInputFiles({
      name:"report.json",mimeType:"application/json",buffer:Buffer.from(JSON.stringify(obj))
    });
    await upload({pad:1});
    await loc("#import-go").click();
    await loc("#import-error").waitFor();
    // Synthetic viewing fixture. The CLI independently checks the source artifacts.
    const hash="a".repeat(64);
    await upload({pad:1, selection_affected:false,target:"<b>test</b>", record_sha256:hash,
      input_sha256:hash, rationale:{pad:1,input_sha256:hash}, chain:{timing:"unresolved"},
      orders:{forward:{values:{G:[2,2]},delta:{G:0}}},
      wait_link:{orders:{forward:{fields:{X:{delta:[-1,2],direction:"unresolved"}}}}}});
    await loc("#import-go").click();
    await loc("#imported").waitFor();
    assert.equal(await loc("#imported b").count(),0);
    await loc("#imported .report-switch button").nth(2).click();
    await scan("imported waiting");
    assert.match(await loc(".import-wait").innerText(),/\[-1, 2\]/);
    await loc("#return-current").click();
    assert.equal(submissions.length,before);
    await visit("calculate");
    assert.equal(await loc("#pad-value").textContent(),"1");
    await loc('[data-pane-target="setup"]').click();
    await loc("#preset-mode").click();
    await scan("320px preset");
    const calc = await loc("#calculate").boundingBox();
    const run = await loc("#run").boundingBox();
    assert.ok(run.x >= calc.x + calc.width && Math.abs(calc.y - run.y) < 1);
    assert.equal(run.height, calc.height);
    await loc("#calculate").focus();
    await press("Tab");
    assert.ok(await loc("#run").evaluate(el => el === document.activeElement));
    await loc("#launch-detail").click();
    await scan("320px launch details");
    await press("Escape");
    assert.deepEqual(errors,[]);
    assert.equal(submissions.some(p=>p==="/api/run" || p==="/api/profile"),false);
    console.log("PASS: "+scans+" axe scans, keyboard, reflow, report import and isolated map editing");
  } finally { await page.close(); }
};
