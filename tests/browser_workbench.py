"""Optional real-browser acceptance test. No CUDA device or NCU launches."""
from pathlib import Path
import subprocess
import sys
from threading import Thread
from time import sleep

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'src'))

from padding_your_kernel.live import Jobs, profile
from padding_your_kernel.server import Server
from test_server import measure, receipt


def fake_run(params, progress):
    progress("离线测试执行中")
    sleep(0.15)
    if params["preset"] == "GEMM":
        raise RuntimeError("模拟单项失败")
    return measure(params, progress, runner=receipt)


def fake_profile(params, progress):
    def collect(*args, **kwargs):
        return dict(status="unavailable", message="offline test", rows=[], samples=[], single_pass=False)
    return profile(params, progress, collector=collect)


if __name__ == "__main__":
    with Server(0, Jobs(fake_run, profiler=fake_profile)) as server:
        Thread(target=server.serve_forever, daemon=True).start()
        try:
            subprocess.run(["node", str(Path(__file__).with_name("workbench.cjs")),
                            f"http://127.0.0.1:{server.server_port}"], check=True, timeout=200)
        finally:
            server.shutdown()
