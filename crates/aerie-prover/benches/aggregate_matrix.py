"""Run the clear and zero-knowledge aggregate benchmark cases on macOS.

Each case runs the ignored test `full_aggregate_case` under `/usr/bin/time -l`,
writes one log per case, and stops the case at 50 GiB of resident memory.
"""

import argparse
import json
import os
from pathlib import Path
import signal
import subprocess
import time

TEST = "protocol::pcs::aggregate_bench::full_aggregate_case"
RSS_LIMIT_KIB = 50 * 1024 * 1024
MATRIX = [
    f"{kind}:{degree}:{records}"
    for degree, sizes in [
        (512, [16, 256, 1024, 4096, 32768, 65536]),
        (1024, [16, 1024, 32768, 65536]),
    ]
    for records in sizes
    for kind in ("clear", "zk")
]


def binary():
    command = [
        "cargo", "test", "--release", "--locked", "-p", "aerie-prover", "--lib",
        "--features", "pcs-bench", "--no-run", "--message-format=json",
    ]
    output = subprocess.check_output(command, text=True)
    for line in output.splitlines():
        event = json.loads(line)
        if event.get("reason") == "compiler-artifact" and event.get("executable"):
            target = event["target"]
            if target["name"] == "aerie_prover" and event["profile"]["test"]:
                return event["executable"]
    raise RuntimeError("aggregate benchmark executable not found")


def host(log):
    subprocess.run(["/usr/bin/uptime"], stdout=log, check=True)
    subprocess.run(["/usr/sbin/sysctl", "vm.swapusage"], stdout=log, check=True)


def run_case(executable, case, directory):
    case_path = directory / case.replace(":", "-")
    pid_path = case_path.with_suffix(".pid")
    pid_path.unlink(missing_ok=True)
    env = dict(os.environ, AERIE_AGGREGATE_CASE=case)
    with case_path.with_suffix(".log").open("w", buffering=1) as log:
        print(f"case={case} started={time.strftime('%Y-%m-%d %H:%M:%S %z')}", file=log)
        host(log)
        child = subprocess.Popen(
            [
                "/usr/bin/time", "-l", "/bin/sh", "-c",
                'echo "$$" > "$1"; shift; exec "$@"', "aggregate-rss",
                str(pid_path), executable, "--ignored", "--exact", TEST, "--nocapture",
            ],
            env=env, stdout=log, stderr=log,
        )
        ceiling = False
        peak = 0
        while child.poll() is None:
            if pid_path.exists():
                pid_text = pid_path.read_text().strip()
                if pid_text:
                    pid = int(pid_text)
                    sample = subprocess.run(
                        ["/bin/ps", "-o", "rss=", "-p", str(pid)],
                        capture_output=True, text=True, check=False,
                    )
                    if sample.returncode == 0 and sample.stdout.strip():
                        rss = int(sample.stdout)
                        peak = max(peak, rss)
                        if rss >= RSS_LIMIT_KIB:
                            print(f"rss_guard_kib={rss} limit_kib={RSS_LIMIT_KIB}", file=log)
                            try:
                                os.kill(pid, signal.SIGKILL)
                                ceiling = True
                            except ProcessLookupError:
                                pass
                            break
            time.sleep(0.25)
        status = child.wait()
        print(f"status={status} sampled_peak_kib={peak} rss_ceiling={ceiling}", file=log)
        host(log)
    pid_path.unlink(missing_ok=True)
    print(f"{case} status={status} rss_ceiling={ceiling} log={case_path.with_suffix('.log')}", flush=True)
    return status == 0 and not ceiling


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("log_directory", type=Path)
    parser.add_argument("cases", nargs="*")
    parser.add_argument("--executable", type=Path, help="use an already built release test binary")
    options = parser.parse_args()
    options.log_directory.mkdir(parents=True, exist_ok=True)
    executable = str(options.executable.resolve()) if options.executable else binary()
    statuses = [run_case(executable, case, options.log_directory) for case in options.cases or MATRIX]
    return 0 if all(statuses) else 1


if __name__ == "__main__":
    raise SystemExit(main())
