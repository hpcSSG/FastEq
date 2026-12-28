"""Create a private Python overlay for an existing Symmetrix-XL 0.3.0 install."""

import argparse
from importlib.util import find_spec
from pathlib import Path
import shutil
import tempfile

HOOK = "attempt = device_plan.build_attempt(self.jit_compiler_backend)"
OPERATOR_DIR = Path(__file__).resolve().parents[3] / "turbo" / "mace"
OVERLAY_FILES = ("fasteq_direct.py", "conv_tile.cuh", "r1_warp.cuh")
CLASS = '''

class FastEqSymmetrix(Symmetrix):
    """Frozen MP-0 medium on sm90 with the FastEq Horner direct R1 profile."""

    def __init__(self, model_file, *, fasteq_r1_mode="horner", **kwargs):
        if fasteq_r1_mode != "horner":
            raise ValueError("Only the MP-0 Horner profile is supported")
        from .fasteq_direct import configure_tile32
        configure_tile32()
        self.fasteq_r1_mode = fasteq_r1_mode
        for name, value in dict(execution_pipeline="whole-module", streamed_edges="direct",
                                dtype="float32", execution_profile="speed").items():
            if kwargs.setdefault(name, value) != value:
                raise ValueError(f"FastEq requires {name}={value}")
        super().__init__(model_file, **kwargs)
        from .fasteq_direct import check_loaded
        check_loaded(self)
'''


def patch_calculator(source):
    lines = [line for line in source.splitlines() if line.strip() == HOOK]
    if len(lines) != 1 or "FastEqSymmetrix" in source or "fasteq_r1_mode" in source:
        raise ValueError("Expected the original XL 0.3.0 calculator")
    line = lines[0]
    indent = line[: -len(HOOK)]
    hook = [
        line,
        indent + 'if getattr(self, "fasteq_r1_mode", None):',
        indent + "    from .fasteq_direct import customize",
        indent + "    attempt = customize(self, attempt, device_plan)",
    ]
    return source.replace(line, "\n".join(hook), 1) + CLASS


def prepare(source, output):
    source = source.resolve(strict=True)
    output = output.resolve()
    if output.is_relative_to(source):
        raise ValueError("Keep the overlay outside the installed package")
    target = output / "symmetrix"
    if target.exists() or target.is_symlink():
        raise FileExistsError(target)
    patched = patch_calculator((source / "calculator.py").read_text(encoding="utf-8"))
    compile(patched, "calculator.py", "exec")
    output.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=output) as stage:
        package = Path(stage) / "symmetrix"
        package.mkdir()
        for path in source.iterdir():
            if path.name not in ("calculator.py", "__pycache__", *OVERLAY_FILES):
                (package / path.name).symlink_to(path, target_is_directory=path.is_dir())
        (package / "calculator.py").write_text(patched, encoding="utf-8")
        for name in OVERLAY_FILES:
            shutil.copyfile(OPERATOR_DIR / name, package / name)
        package.rename(target)
    return target


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--source",
        type=Path,
        help="Directory containing symmetrix/calculator.py (the symmetrix directory)",
    )
    parser.add_argument("--output", required=True, type=Path, help="New PYTHONPATH entry")
    args = parser.parse_args()
    if args.source is None:
        spec = find_spec("symmetrix")
        if spec is None or not spec.origin:
            parser.error("Install Symmetrix-XL 0.3.0 or pass --source")
        args.source = Path(spec.origin).parent
    print(prepare(args.source, args.output))


if __name__ == "__main__":
    main()
