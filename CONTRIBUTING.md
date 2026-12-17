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

新增算子时，请同时更新配置清单、本地源码适配器、来源声明和[支持范围](docs/tool.md)，为默认配置和不合法的启动参数添加测试。网页接口只接受内置算子及其数值参数。

不要提交数据集源码、原始输入、本机输出、编译产物或性能分析记录。
