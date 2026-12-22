"""Contracts for install.py wheel selection and scripts/check_install.py."""

import importlib.util
from pathlib import Path

import pytest

REPO = Path(__file__).resolve().parents[2]


def _load(name: str, path: Path):
    spec = importlib.util.spec_from_file_location(name, path)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


install = _load("pytc_install", REPO / "install.py")
check_install = _load("pytc_check_install", REPO / "scripts" / "check_install.py")
gpu_install = _load("pytc_gpu_install", REPO / "scripts" / "install_gpu.py")


def test_gpu_profile_uses_bundled_mednext_and_specialized_train_libs():
    deps = gpu_install.gpu_requirements()
    infer_deps = gpu_install.gpu_requirements(profile="infer")
    assert any(dep.startswith("pytorch-lightning>=") for dep in deps)
    for profile in ("gpu", "train", "infer"):
        requirements = gpu_install.gpu_requirements(profile=profile)
        assert not any(dep.startswith("monai") for dep in requirements)
        for extra in (
            "opencv-python-headless",
            "scikit-image",
            "scipy",
            "kimimaro",
            "edt",
            "fill-voids",
            "fastmorph",
            "crackle-codec",
            "mahotas",
            "pytc-bench",
            "matplotlib",
            "nibabel",
            "optuna",
        ):
            found = any(
                dep.startswith(f"{extra}>=") or dep.startswith(f"{extra} @ ")
                for dep in requirements
            )
            assert found == (profile != "infer"), f"{extra} mismatch for profile={profile}"
        for required in ("tifffile>=2021.11.2", "connected-components-3d", "fastremap"):
            assert any(dep.startswith(required) for dep in requirements)
        assert any(dep.startswith("tensorboard") for dep in requirements) == (profile != "infer")
    assert any(dep.startswith("tensorboard>=") for dep in deps)
    assert all("mednext" not in dep.lower() for dep in deps)
    dockerfile = (REPO / "docker" / "Dockerfile").read_text()
    assert "MedNeXt.git" not in dockerfile
    for extra in ("neuroglancer", "waterz", "abiss"):
        assert extra not in " ".join(deps).lower()
        assert extra not in " ".join(infer_deps).lower()


def test_gpu_install_uses_source_profile_and_checks_target_env(monkeypatch):
    commands = []
    monkeypatch.setattr(install, "check_conda", lambda: True)
    monkeypatch.setattr(install, "get_current_conda_env", lambda: "worker")
    monkeypatch.setattr(install, "run_streamed", lambda command: commands.append(command) or 0)

    assert install.install_pytorch_connectomics(
        env_name="worker", install_type="gpu", skip_prompts=True, cpu_only=True
    )
    assert len(commands) == 3
    assert all(" -n worker " in command for command in commands)
    assert "pip install torch torchvision" in commands[0]
    assert "install_gpu.py" in commands[1]
    assert "check_install.py" in commands[2] and "--gpu" in commands[2]


def test_gpu_check_does_not_probe_full_profile(monkeypatch):
    monkeypatch.setattr(check_install.sys, "path", list(check_install.sys.path))
    monkeypatch.setattr(check_install.importlib, "import_module", lambda name: object())
    train_checks = {item["check"] for item in check_install.check_imports(gpu=True)}
    infer_checks = {item["check"] for item in check_install.check_imports(profile="infer")}
    for profile in ("gpu", "train", "infer"):
        checks = {item["check"] for item in check_install.check_imports(profile=profile)}
        assert checks == (infer_checks if profile == "infer" else train_checks)
        for module in (
            "cc3d",
            "fastremap",
            "tifffile",
            "connectomics.models.architectures.mednext",
            "connectomics.augment",
            "connectomics.runtime.cli",
            "connectomics.training.lightning.model",
            "connectomics.inference.manager",
        ):
            assert "import " + module in checks
        for module in (
            "cv2",
            "skimage",
            "scipy",
            "kimimaro",
            "edt",
            "fill_voids",
            "fastmorph",
            "crackle",
            "mahotas",
            "pytc_bench",
            "matplotlib",
            "nibabel",
            "optuna",
        ):
            assert ("import " + module in checks) == (profile != "infer")
        assert "import monai" not in checks
    assert "import connectomics.augment" in train_checks
    assert "import tensorboard" in train_checks
    assert "import tensorboard" not in infer_checks
    assert "import connectomics.models.architectures.mednext" in infer_checks
    assert "import neuroglancer" not in train_checks
    assert "import neuroglancer" not in infer_checks
    assert {"monai", "kimimaro", "skimage", "mahotas", "cv2"}.isdisjoint(check_install.CORE_MODULES)
    assert "connectomics.augment" in check_install.CORE_MODULES


def test_dockerfile_targets_for_snemi_train_infer_decode():
    dockerfile = (REPO / "docker" / "Dockerfile").read_text()
    assert "FROM base AS base-prune" not in dockerfile
    assert "FROM scratch AS base-slim" not in dockerfile
    infer_stage = dockerfile.split("FROM base AS gpu-infer", 1)[1].split(
        "FROM ubuntu:24.04 AS abiss-build", 1
    )[0]
    decode_stage = dockerfile.split("FROM ubuntu:24.04 AS cpu-decode", 1)[1].split(
        "FROM abiss-build AS abiss-full", 1
    )[0]
    abiss_full_stage = dockerfile.split("FROM abiss-build AS abiss-full", 1)[1].split(
        "FROM gpu-infer AS gpu-train", 1
    )[0]
    train_stage = dockerfile.split("FROM gpu-infer AS gpu-train", 1)[1].split(
        "FROM gpu-train AS gpu-runtime", 1
    )[0]
    assert "g++" in infer_stage
    assert "--profile infer" in infer_stage
    assert "cpp_builder.get_cpp_compiler()" in dockerfile
    assert "check_worker.py infer" in infer_stage
    assert "--profile train" in train_stage
    assert "waterz.git" not in dockerfile
    assert '"waterz"' in dockerfile
    assert "-DEXTRACT_SIZE=ON" in abiss_full_stage
    assert "--target ws acme agg" in abiss_full_stage
    assert "COPY --from=abiss-full /opt/abiss/build-full/ws /opt/abiss/build/ws" in train_stage
    assert "COPY --from=abiss-full /opt/abiss/build-full/acme /opt/abiss/build/acme" in train_stage
    assert "COPY --from=abiss-full /opt/abiss/build-full/agg /opt/abiss/build/agg" in train_stage
    assert "COPY --from=abiss-build /opt/abiss/build64/ws64 /opt/abiss/build64/ws64" in train_stage
    assert "check_worker.py train" in train_stage
    assert "check_training_pipelines.py" in train_stage.split("RUN ! ldd /opt/abiss/build/ws")[1]
    assert "/opt/abiss/build/ws" in decode_stage
    assert "/opt/abiss/build64/ws64" in decode_stage
    assert "acme" not in decode_stage and "agg" not in decode_stage
    assert "pip install" not in decode_stage
    assert "COPY --from=decoder-deps /opt/decoder" in decode_stage
    assert "connectomics.decoding.abiss_runner" in decode_stage
    assert "connectomics.metrics.nerl" in decode_stage
    assert "cuda" not in decode_stage.lower()
    for env_var in (
        "XDG_CACHE_HOME=/tmp/.cache",
        "MPLCONFIGDIR=/tmp/matplotlib",
        "TRITON_CACHE_DIR=/tmp/triton",
        "TORCHINDUCTOR_CACHE_DIR=/tmp/torchinductor",
    ):
        assert env_var in dockerfile
    assert "/outputs" in dockerfile


def test_check_environment_reports_cxx_compiler(monkeypatch):
    monkeypatch.setattr(
        check_install.subprocess,
        "run",
        lambda *a, **k: type("R", (), {"returncode": 0, "stdout": "ok", "stderr": ""})(),
    )
    monkeypatch.setattr(check_install.shutil, "which", lambda name: None)
    env_checks = {item["check"]: item for item in check_install.check_environment()}
    assert env_checks["c++ compiler"]["required"] is False
    assert env_checks["c++ compiler"]["ok"] is False
    assert "g++" in env_checks["c++ compiler"]["detail"]


@pytest.mark.parametrize(
    "driver_cuda, expected",
    [
        ("13.2", "cu130"),  # never guess an untested newer index
        ("13.0", "cu130"),
        ("12.9", "cu128"),
        ("12.8", "cu128"),
        ("12.7", "cu126"),
        ("12.4", "cu118"),  # cu124 is frozen at torch 2.6; do not select it
        ("11.8", "cu118"),
        ("11.7", None),
        ("garbage", None),
    ],
)
def test_driver_cuda_maps_to_newest_compatible_wheel(driver_cuda, expected):
    assert install.cuda_to_pytorch(driver_cuda) == expected


def test_wheel_table_is_ordered_newest_first():
    versions = [v for v, _ in install.PYTORCH_CUDA_WHEELS]
    assert versions == sorted(versions, reverse=True)


@pytest.mark.parametrize(
    "arch_list, capability, expected",
    [
        (["sm_75", "sm_80", "sm_86", "sm_90", "sm_100", "sm_120"], (12, 0), True),
        (["sm_50", "sm_60", "sm_70", "sm_75", "sm_80", "sm_86", "sm_90"], (12, 0), False),
        (["sm_80", "sm_90"], (8, 9), True),  # same-major SASS runs on a newer minor
        (["sm_100"], (12, 0), False),  # different major: not binary compatible
        (["sm_80", "compute_90"], (12, 0), True),  # PTX JIT-compiles forward
        (["compute_90"], (8, 6), False),  # PTX does not run on an older device
        (["sm_90a"], (9, 0), True),
    ],
)
def test_wheel_supports_device(arch_list, capability, expected):
    assert check_install.wheel_supports_device(arch_list, *capability) is expected


def test_libgl_import_error_points_to_headless_opencv():
    hint = check_install._hint_for_import_error(
        "cv2", "ImportError: libGL.so.1: cannot open shared object file"
    )
    assert "opencv-python-headless" in hint
