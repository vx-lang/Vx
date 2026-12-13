# Validates the wgmma work of the pull request on the two GPUs the review used.
#
# The review of the block matmul asks for three things a macOS checkout cannot
# check: ptxas must accept the wgmma PTX for sm_90a, the sums must be right on
# a real A100 and H200, and the bands must keep one warp from adding a product
# of another warp twice. This script runs all three. Run it with:
#
#   modal run scripts/tools/validate_wgmma_on_gpus.py            # both GPUs
#   modal run scripts/tools/validate_wgmma_on_gpus.py --only h200
#
# The image is the Linux build box of docker/Dockerfile.build on a CUDA 13.1
# base, so ptxas is 13.1, the version the reviewer gave the PTX to. The source
# is this checkout, copied into the image at /vx and built in release mode.

import modal
import subprocess
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]

# The Linux packages of docker/Dockerfile.build, plus the CUDA 13.1 toolkit of
# the base image. LLVM 22 comes from apt.llvm.org, because Ubuntu's own
# repositories lag the version that mlir-sys pins.
PACKAGES = [
    "z3", "build-essential", "ninja-build", "cmake", "pkg-config", "git",
    "curl", "ca-certificates", "gnupg", "libffi-dev", "zlib1g-dev",
    "libzstd-dev", "libedit-dev", "libxml2-dev", "lsb-release",
    "software-properties-common", "wget",
]

LLVM_PACKAGES = [
    "llvm-22", "llvm-22-dev", "llvm-22-tools", "clang-22", "lld-22",
    "libmlir-22-dev", "mlir-22-tools", "libpolly-22-dev",
]

image = (
    modal.Image.from_registry("nvidia/cuda:13.1.0-devel-ubuntu24.04", add_python="3.12")
    # The base image ships an apt repo of NVIDIA packages, whose mirror was
    # mid-sync at one build and failed every apt-get update with "File has
    # unexpected size". The toolkit of the base image is all this build needs,
    # so the repo goes away before the first apt-get update.
    .run_commands("rm -f /etc/apt/sources.list.d/cuda*.list")
    .apt_install(*PACKAGES)
    .run_commands(
        "wget -O /tmp/llvm.sh https://apt.llvm.org/llvm.sh && chmod +x /tmp/llvm.sh"
        " && /tmp/llvm.sh 22 && apt-get update"
        f" && apt-get install -y --no-install-recommends {' '.join(LLVM_PACKAGES)}"
        " && rm -rf /var/lib/apt/lists/* /tmp/llvm.sh",
        "curl --proto '=https' --tlsv1.2 -sSf https://sh.rustup.rs"
        " | sh -s -- -y --profile minimal --default-toolchain stable --no-modify-path",
    )
    # The checkout, without the trees that a build makes or a clone fetches:
    # target/ is 14 GB here, and .git, .cargo and .rustup stay on the host.
    .add_local_dir(
        str(REPO),
        "/vx",
        copy=True,
        ignore=lambda path: path.name in {
            "target", ".git", ".cargo", ".rustup", ".claude", ".gemini",
            ".vscode", ".opencode", "__pycache__", "venv", "venv-ane",
            "node_modules", "config.local",
        },
    )
    .run_commands(
        # The build box recipe of docker/Dockerfile.runtime: setup.sh writes
        # config.local, and the release build is the one the review numbers name.
        "cd /vx && ./setup.sh && . ./config.local && cargo build --release"
        " && cargo build --release -p vx_std_core",
        "cd /vx && . ./config.local && ./target/release/vxc examples/docker_smoke.vx"
        " | grep -qx 24",
        "ptxas --version | head -1",
    )
)

app = modal.App("vx-wgmma-validation")

# Block matmul programs for the four wgmma kinds, in the shape of
# tests/optimizations/pass/block_matmul.vx. All the tiles hold 1.0, so each
# sum is the count of the K loop, and a program that loads and computes
# wrongly prints a different number than its CHECK line.
WGMMA_PROGRAMS = {
    "wgmma_bf16_single": (
        # One wgmma step of bf16. Each sum is 16.
        """
fn run(out : &mut Tensor<f32, [1, 128, 8], Memory::HBM>, weights : &Tensor<bf16, [16, 8], Memory::HBM>) -> void {
  spawn on(Topology::Device) {
    for blk in 0..1 across blocks {
      let mut sa = unsafe { Tensor<bf16, [128, 16], Memory::SMEM>::uninit() };
      for i in 0..128 across lanes {
        for k in 0..16 {
          sa[i][k] = 1.0;
        }
      }
      out[blk] = (sa as f32) @ (weights as f32);
    }
  }
  return;
}
fn main() -> i32 {
  let mut d_out = transfer(Tensor<f32, [1, 128, 8]>::fill(0.0), Memory::HBM);
  let d_weights = transfer(Tensor<bf16, [16, 8]>::fill(1.0), Memory::HBM);
  run(&mut d_out, &d_weights);
  let h_out = transfer(d_out, Memory::CPU_DRAM);
  let mut all = 0.0;
  for i in 0..128 {
    for j in 0..8 {
      all = all + h_out[0][i][j];
    }
  }
  println!("first {} sum of all {}", h_out[0][0][0], all);
  return 0;
}
// CHECK: {{^}}first 16 sum of all 8192{{$}}
"""
    ),
    "wgmma_bf16_k32": (
        # Two wgmma steps of bf16: scaleD 0, then scaleD 1. The second step
        # reads the sums of the first from the accumulator registers.
        """
fn run(out : &mut Tensor<f32, [1, 128, 8], Memory::HBM>, weights : &Tensor<bf16, [32, 8], Memory::HBM>) -> void {
  spawn on(Topology::Device) {
    for blk in 0..1 across blocks {
      let mut sa = unsafe { Tensor<bf16, [128, 32], Memory::SMEM>::uninit() };
      for i in 0..128 across lanes {
        for k in 0..32 {
          sa[i][k] = 1.0;
        }
      }
      out[blk] = (sa as f32) @ (weights as f32);
    }
  }
  return;
}
fn main() -> i32 {
  let mut d_out = transfer(Tensor<f32, [1, 128, 8]>::fill(0.0), Memory::HBM);
  let d_weights = transfer(Tensor<bf16, [32, 8]>::fill(1.0), Memory::HBM);
  run(&mut d_out, &d_weights);
  let h_out = transfer(d_out, Memory::CPU_DRAM);
  let mut all = 0.0;
  for i in 0..128 {
    for j in 0..8 {
      all = all + h_out[0][i][j];
    }
  }
  println!("first {} sum of all {}", h_out[0][0][0], all);
  return 0;
}
// CHECK: {{^}}first 32 sum of all 16384{{$}}
"""
    ),
    "wgmma_f16_single": (
        # One wgmma step of f16. Each sum is 16.
        """
fn run(out : &mut Tensor<f32, [1, 128, 8], Memory::HBM>, weights : &Tensor<f16, [16, 8], Memory::HBM>) -> void {
  spawn on(Topology::Device) {
    for blk in 0..1 across blocks {
      let mut sa = unsafe { Tensor<f16, [128, 16], Memory::SMEM>::uninit() };
      for i in 0..128 across lanes {
        for k in 0..16 {
          sa[i][k] = 1.0;
        }
      }
      out[blk] = (sa as f32) @ (weights as f32);
    }
  }
  return;
}
fn main() -> i32 {
  let mut d_out = transfer(Tensor<f32, [1, 128, 8]>::fill(0.0), Memory::HBM);
  let d_weights = transfer(Tensor<f16, [16, 8]>::fill(1.0), Memory::HBM);
  run(&mut d_out, &d_weights);
  let h_out = transfer(d_out, Memory::CPU_DRAM);
  let mut all = 0.0;
  for i in 0..128 {
    for j in 0..8 {
      all = all + h_out[0][i][j];
    }
  }
  println!("first {} sum of all {}", h_out[0][0][0], all);
  return 0;
}
// CHECK: {{^}}first 16 sum of all 8192{{$}}
"""
    ),
    "wgmma_e4m3_single": (
        # The wgmma of fp8 takes no transpose operands, and K is 32.
        """
fn run(out : &mut Tensor<f32, [1, 128, 8], Memory::HBM>, weights : &Tensor<f8e4m3, [32, 8], Memory::HBM>) -> void {
  spawn on(Topology::Device) {
    for blk in 0..1 across blocks {
      let mut sa = unsafe { Tensor<f8e4m3, [128, 32], Memory::SMEM>::uninit() };
      for i in 0..128 across lanes {
        for k in 0..32 {
          sa[i][k] = 1.0;
        }
      }
      out[blk] = (sa as f32) @ (weights as f32);
    }
  }
  return;
}
fn main() -> i32 {
  let mut d_out = transfer(Tensor<f32, [1, 128, 8]>::fill(0.0), Memory::HBM);
  let d_weights = transfer(Tensor<f8e4m3, [32, 8]>::fill(1.0), Memory::HBM);
  run(&mut d_out, &d_weights);
  let h_out = transfer(d_out, Memory::CPU_DRAM);
  let mut all = 0.0;
  for i in 0..128 {
    for j in 0..8 {
      all = all + h_out[0][i][j];
    }
  }
  println!("first {} sum of all {}", h_out[0][0][0], all);
  return 0;
}
// CHECK: {{^}}first 32 sum of all 16384{{$}}
"""
    ),
    "wgmma_accumulate": (
        # A wgmma whose product is added to sums in memory, four times. The
        # store after the wait reads the registers that the wgmma wrote.
        """
fn run(out : &mut Tensor<f32, [1, 128, 8], Memory::HBM>, weights : &Tensor<bf16, [16, 8], Memory::HBM>) -> void {
  spawn on(Topology::Device) {
    for blk in 0..1 across blocks {
      let mut sa = unsafe { Tensor<bf16, [128, 16], Memory::SMEM>::uninit() };
      for i in 0..128 across lanes {
        for k in 0..16 {
          sa[i][k] = 1.0;
        }
      }
      for _step in 0..4 {
        out[blk] = out[blk] + (sa as f32) @ (weights as f32);
      }
    }
  }
  return;
}
fn main() -> i32 {
  let mut d_out = transfer(Tensor<f32, [1, 128, 8]>::fill(0.0), Memory::HBM);
  let d_weights = transfer(Tensor<bf16, [16, 8]>::fill(1.0), Memory::HBM);
  run(&mut d_out, &d_weights);
  let h_out = transfer(d_out, Memory::CPU_DRAM);
  let mut all = 0.0;
  for i in 0..128 {
    for j in 0..8 {
      all = all + h_out[0][i][j];
    }
  }
  println!("first {} sum of all {}", h_out[0][0][0], all);
  return 0;
}
// CHECK: {{^}}first 64 sum of all 32768{{$}}
"""
    ),
}


def run_line(line: str) -> tuple[bool, str]:
    """Runs one RUN line of a fixture, the way compile_test.rs does."""
    command = (
        "set -o pipefail; "
        ". /vx/config.local; "
        "export PATH=/vx/target/release:$PATH; "
        f"timeout 900 bash -c {shell_quote(line)}"
    )
    process = subprocess.run(
        ["bash", "-c", command], capture_output=True, text=True, cwd="/vx"
    )
    output = process.stdout + process.stderr
    return process.returncode == 0, output


def shell_quote(text: str) -> str:
    return "'" + text.replace("'", "'\\''") + "'"


def run_fixture(path: Path, results: list) -> None:
    """Runs every RUN line of a fixture, and records one result for each."""
    lines = [
        l.split("RUN:", 1)[1].strip()
        for l in path.read_text().splitlines()
        if l.lstrip().startswith("// RUN:")
    ]
    for number, line in enumerate(lines, start=1):
        line = line.replace("%s", str(path)).replace("%t", f"/tmp/vx_check_{path.stem}")
        ok, output = run_line(line)
        results.append((f"{path.name} RUN {number}", ok, output))


def emit_and_check_ptx(
    source: str, program: Path, machine: str, wgmma: bool, arch: str, results: list
) -> None:
    """Gives the PTX of a program to ptxas for `arch`, as the reviewer did."""
    ptx = f"/tmp/vx_check_{program.stem}_{arch}.ptx"
    command = (
        f". /vx/config.local && export PATH=/vx/target/release:$PATH"
        f" && {'VX_WGMMA=1 ' if wgmma else ''}vxc {program}"
        f" --host default --machine {machine} --emit-ptx -o {ptx}"
        f" && ptxas -arch={arch} {ptx} -o /dev/null"
    )
    ok, output = run_line(command)
    results.append((f"ptxas {arch}: {source}", ok, output))


def write_variant_programs() -> list[Path]:
    """Writes the wgmma programs of this file to /tmp, ready to compile."""
    directory = Path("/tmp/vx_validation")
    directory.mkdir(parents=True, exist_ok=True)
    paths = []
    for name, text in WGMMA_PROGRAMS.items():
        path = directory / f"{name}.vx"
        path.write_text(text)
        paths.append(path)
    return paths


@app.function(image=image, timeout=3600, gpu="A100-80GB")
def validate_a100() -> None:
    _validate("A100")


@app.function(image=image, timeout=3600, gpu="H200")
def validate_h200() -> None:
    _validate("H200")


def _validate(gpu_label: str) -> None:
    gpu = subprocess.run(["nvidia-smi", "--query-gpu=name", "--format=csv,noheader"],
                         capture_output=True, text=True).stdout.strip()
    version = subprocess.run(["/vx/target/release/vxc", "--version"],
                             capture_output=True, text=True).stdout.strip()
    print(f"GPU {gpu_label}: {gpu}")
    print(f"vxc: {version}")

    results: list[tuple[str, bool, str]] = []
    optimizations = Path("/vx/tests/optimizations/pass")

    if gpu_label == "A100":
        # The mma.sync path, where the sums are in memory: the bands keep each
        # warp on its own 16 rows. The fixture without a GPU run checks the
        # MLIR; the two runs here check the sums on the real GPU.
        run_fixture(optimizations / "block_matmul_that_accumulates_gives_each_sum_once.vx", results)
        run_fixture(optimizations / "lane_matmuls_on_tensor_cores.vx", results)
        # The wgmma PTX check of block_matmul.vx, which the review pins to %rd.
        run_fixture(optimizations / "block_matmul.vx", results)
        # ptxas accepts the mma.sync PTX of the A100.
        emit_and_check_ptx(
            "block_matmul.vx", optimizations / "block_matmul.vx",
            "fleet/a100-80.vx", wgmma=False, arch="sm_80", results=results,
        )
        emit_and_check_ptx(
            "block_matmul_that_accumulates_gives_each_sum_once.vx",
            optimizations / "block_matmul_that_accumulates_gives_each_sum_once.vx",
            "fleet/a100-80.vx", wgmma=False, arch="sm_80", results=results,
        )
    else:
        # The two fixtures the review read its sums from. Both run on the H200
        # of the review, and both carry their own PTX checks.
        run_fixture(optimizations / "lane_matmul_sums_in_memory_reg_stay_in_registers.vx", results)
        run_fixture(optimizations / "lane_matmuls_of_a_tile_in_hbm_give_the_sums.vx", results)
        # The bands fixture on the H200 as well, on the machine file of the GPU.
        for codegen in ["", "--legacy-codegen"]:
            command = (
                f"vxc tests/optimizations/pass/"
                f"block_matmul_that_accumulates_gives_each_sum_once.vx {codegen}"
                f" --host default --machine fleet/h200.vx --run 2>&1 | FileCheck"
                f" tests/optimizations/pass/"
                f"block_matmul_that_accumulates_gives_each_sum_once.vx"
                f" --implicit-check-not=Error"
            )
            ok, output = run_line(command)
            results.append((f"accumulate on H200{codegen}", ok, output))

        # ptxas 13.1 accepts the wgmma PTX of every kind for sm_90a.
        programs = write_variant_programs()
        emit_and_check_ptx(
            "block_matmul.vx", optimizations / "block_matmul.vx",
            "fleet/h100-sxm.vx", wgmma=True, arch="sm_90a", results=results,
        )
        for program in programs:
            emit_and_check_ptx(
                program.name, program, "fleet/h200.vx", wgmma=True,
                arch="sm_90a", results=results,
            )
        # The wgmma kernels load, and each gives the sums of its CHECK line.
        for program in programs:
            ok, output = run_line(
                f"VX_WGMMA=1 vxc {program} --host default --machine fleet/h200.vx"
                f" --run 2>&1 | FileCheck {program}"
            )
            results.append((f"{program.stem} on H200", ok, output))

    failures = [(name, output) for name, ok, output in results if not ok]
    for name, ok, _ in results:
        print(f"{'PASS' if ok else 'FAIL'}  {name}")
    if failures:
        for name, output in failures:
            print(f"\n=== {name} ===\n{output}")
        raise RuntimeError(f"{len(failures)} of {len(results)} checks failed on {gpu_label}")
    print(f"All {len(results)} checks passed on {gpu_label}.")


@app.local_entrypoint()
def main(only: str = ""):
    gpus = ["A100", "H200"] if only == "" else [only.upper()]
    for gpu in gpus:
        if gpu == "A100":
            validate_a100.remote()
        elif gpu == "H200":
            validate_h200.remote()
        else:
            raise ValueError(f"no GPU job for {gpu}: use a100 or h200")
