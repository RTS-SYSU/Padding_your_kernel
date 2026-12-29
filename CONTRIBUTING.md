# 开发与测试

使用 Python 3.10 或更新版本，在仓库根目录执行以下命令。离线测试不需要 GPU。

```sh
python -m pip install -e .
python -B -m unittest discover -s tests -v
padding-your-kernel analyze --config configs/mvt.json
```

- `web/` 包含页面资源和源码启动入口。
- `src/padding_your_kernel/` 包含命令行、HTTP 服务、计算、CUDA 运行与硬件计数采集。
- `configs/` 提供命令行输入示例。
- `tests/` 覆盖默认值、启动边界、计时判定、计数解析和接口错误。

分开核对普通选择、只读对照和独立诊断。对照返回值移除 `comparisons` 后应与普通选择完全相同。测试要覆盖掩码中的空位、重数、基址、正逆采集和被排除的观测。重建的目标量与辅助量必须有独立依据。`tests/test_binding.py`、`test_order_consistency.py` 和 `test_transport_gap.py` 提供了可直接运行的小域核对。仅修改显示文本时仍应检查本地 HTML 是否可以在断网状态下打开。

前端使用 Tailwind CSS，设计令牌见 `tailwind.config.cjs` 与 `ui/workbench.css`。主题和基础组件在构建时编译为随包分发的 `web/style.css`。结果、对比、证据视图在 `web/experiment.css` 中复用这些令牌。运行工作台无需 npm、网络字体或 CDN。

~~~sh
npm ci --ignore-scripts
npm run build:css
npm run test:browser
~~~

提交界面更改时同时提交重新生成的 CSS。浏览器测试使用 Playwright 和 axe-core。请通过 `CHROME_PATH` 指定本地 Chrome 或使用已安装的 Playwright Chromium。测试检查跳转、键盘焦点、弹窗、320 像素重排、紧凑布局、报告导入及可检测的无障碍规则。自动扫描不能代替屏幕阅读器实测。

可选的浏览器验收用例需要 Node.js 和 Chromium。运行 `python -B tests/browser_workbench.py`，需要指定浏览器时通过 `CHROME_PATH` 提供可执行文件路径。用例在本机回环端口使用真实页面和静态选值，真机任务由测试执行器模拟。检查 44 个原始启动、配置保存与恢复、启动约束、当前配置提交、错误恢复和报告归属。设置 `WORKBENCH_SHOTS` 可把检查截图写到指定的本地目录。

新增算子时，请同时更新配置清单、本地源码适配器、来源声明和[支持范围](docs/tool.md)，为默认配置和不合法的启动参数添加测试。网页真机任务只接受内置算子和受限参数。自定义[标量映射](docs/accesses.md)只进入静态分析。选值路径不得读取镜像清单、时间、计数或预先选好的补量。

每个有独立行距的新预设都应能导出匿名映射。请核实更换标签、移除数据集和改变解释条件均不改变结果。优化证明路径时，用小规模输入核对请求配对、读足迹和放置包络、各结构的 D、块内共享、证明优先级与额度。简式只有在其坐标前提成立时才能使用。不能按算子名评分、指定读步或用 pad0 代替失败的推导。

不要提交数据集源码、原始输入、本机输出、编译产物或性能分析记录。
