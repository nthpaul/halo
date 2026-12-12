"""Run an answer's untrusted code: refuse risky source before it runs, then run it in a capped, isolated subprocess.

Neither layer is a sandbox on its own (Python has none in-process). The static check keeps an answer inside numpy and
math; the subprocess gets an empty working directory, no inherited environment, memory, CPU and file-size limits, and
its whole process group is killed when it ends. Callers build every scoring input before the run, so a file the
answer still manages to write changes nothing.
"""

import ast
import contextlib
import functools
import os
import resource
import signal
import subprocess
import sys
import tempfile

ALLOWED_IMPORTS = frozenset({"math", "numpy"})
FORBIDDEN_NAMES = frozenset(
    {
        "open",
        "exec",
        "eval",
        "compile",
        "getattr",
        "setattr",
        "delattr",
        "globals",
        "locals",
        "vars",
        "__import__",
        "breakpoint",
        "input",
        "memoryview",
        "help",
        "license",
        "copyright",
        "credits",
    }
)
# Public attributes that lead out of numpy and math: file I/O, numpy submodules holding os/sys/ctypes, stdlib modules
# re-exported as attributes, and frame or generator internals that reach the runner's globals.
FORBIDDEN_ATTRIBUTES = frozenset(
    {
        "DataSource",
        "dump",
        "dumps",
        "fromfile",
        "fromregex",
        "genfromtxt",
        "load",
        "loadtxt",
        "memmap",
        "open",
        "save",
        "savetxt",
        "savez",
        "savez_compressed",
        "tofile",
        "char",
        "core",
        "ctypeslib",
        "f2py",
        "lib",
        "ma",
        "rec",
        "testing",
        "tests",
        "conftest",
        "bltns",
        "builtins",
        "codecs",
        "ctypes",
        "fileinput",
        "gc",
        "glob",
        "importlib",
        "inspect",
        "io",
        "marshal",
        "mmap",
        "multiprocessing",
        "operator",
        "os",
        "pathlib",
        "pickle",
        "platform",
        "posix",
        "runpy",
        "shutil",
        "signal",
        "socket",
        "subprocess",
        "sys",
        "tempfile",
        "threading",
        "types",
        "ag_frame",
        "cr_frame",
        "f_back",
        "f_builtins",
        "f_code",
        "f_globals",
        "f_locals",
        "gi_code",
        "gi_frame",
        "gi_yieldfrom",
        "tb_frame",
        "tb_next",
    }
)
# Opens every runner run_isolated starts. The answer's builtins lack FORBIDDEN_NAMES, so a name the static check let
# through as a local variable still cannot reach the builtin, and its imports pass the allow-list whatever globals
# they name.
RUNNER_PRELUDE = (
    f"ALLOWED_IMPORTS = {sorted(ALLOWED_IMPORTS)!r}\nFORBIDDEN_NAMES = {sorted(FORBIDDEN_NAMES)!r}\n"
    + r"""
import builtins, json, math, sys
import numpy

def guarded_import(name, globals=None, locals=None, fromlist=(), level=0):
    if level or name.split(".")[0] not in ALLOWED_IMPORTS:
        raise ImportError(f"import of {name!r} is not allowed; use only math and numpy")
    return builtins.__import__(name, globals, locals, fromlist, level)

CANDIDATE_BUILTINS = {k: v for k, v in vars(builtins).items() if k not in FORBIDDEN_NAMES}
CANDIDATE_BUILTINS["__import__"] = guarded_import
"""
)
RUNNER_ENV = {
    "PATH": os.environ.get("PATH", os.defpath),
    # One BLAS thread per answer, so its run time does not depend on how many answers are scored at once.
    "OMP_NUM_THREADS": "1",
    "OPENBLAS_NUM_THREADS": "1",
    "MKL_NUM_THREADS": "1",
}
MEMORY_BYTES = 4 << 30
# Caps every file the answer writes, its stdout and stderr included (the largest weights reply is about 0.7 MB).
FILE_BYTES = 16 << 20


def _attribute_refusal(name: str) -> str | None:
    if name.startswith("_") or name in FORBIDDEN_ATTRIBUTES:
        return f"attribute {name!r} is not allowed"
    return None


def _module_refusal(dotted: str) -> str | None:
    root, *parts = dotted.split(".")
    if root not in ALLOWED_IMPORTS:
        return f"import of {dotted!r} is not allowed; use only math and numpy"
    for part in parts:
        if reason := _attribute_refusal(part):
            return reason
    return None


def _node_refusal(node: ast.AST, bound: set[str]) -> str | None:
    if isinstance(node, ast.Import):
        for alias in node.names:
            if reason := _module_refusal(alias.name):
                return reason
    elif isinstance(node, ast.ImportFrom):
        if node.level:
            return "relative imports are not allowed"
        if reason := _module_refusal(node.module or ""):
            return reason
        for alias in node.names:
            if reason := _attribute_refusal(alias.name):
                return reason
    elif isinstance(node, ast.Name) and node.id in FORBIDDEN_NAMES and node.id not in bound:
        return f"{node.id!r} is not allowed"
    elif isinstance(node, ast.Attribute):
        return _attribute_refusal(node.attr)
    elif isinstance(node, ast.MatchClass):  # `case C(attr=x)` reads attributes the Attribute check never sees
        return "class patterns in match statements are not allowed"
    return None


def _identifiers(node: ast.AST) -> list[str]:
    """Identifiers the node spells, except string literals and a function's name (defining __init__ is harmless)."""
    if isinstance(node, ast.Constant):
        return []
    names = []
    for field, value in ast.iter_fields(node):
        if field == "name" and isinstance(node, ast.FunctionDef | ast.AsyncFunctionDef):
            continue
        names += [v for v in (value if isinstance(value, list) else [value]) if isinstance(v, str)]
    return names


def refusal(code: str) -> str | None:
    """Why `code` may not run, or None. Code that does not parse passes, so the runner reports the syntax error."""
    try:
        tree = ast.parse(code)
    except (SyntaxError, ValueError):
        return None
    nodes = list(ast.walk(tree))
    bound = {n.id for n in nodes if isinstance(n, ast.Name) and not isinstance(n.ctx, ast.Load)}
    bound |= {n.arg for n in nodes if isinstance(n, ast.arg)}
    bound |= {n.name for n in nodes if isinstance(n, ast.FunctionDef | ast.AsyncFunctionDef | ast.ClassDef)}
    for node in nodes:
        if reason := _node_refusal(node, bound):
            return reason
        for name in _identifiers(node):
            if name.startswith("__") and name.strip("_"):
                return f"dunder name {name!r} is not allowed"
    return None


def _limit_resources(timeout: float) -> None:
    if sys.platform == "linux":  # macOS does not enforce RLIMIT_AS, and lowering it can stop the interpreter starting
        resource.setrlimit(resource.RLIMIT_AS, (MEMORY_BYTES, MEMORY_BYTES))
    cpu_seconds = int(timeout) + 2
    resource.setrlimit(resource.RLIMIT_CPU, (cpu_seconds, cpu_seconds))
    resource.setrlimit(resource.RLIMIT_FSIZE, (FILE_BYTES, FILE_BYTES))
    resource.setrlimit(resource.RLIMIT_CORE, (0, 0))


def _kill_group(pid: int) -> None:
    with contextlib.suppress(ProcessLookupError, PermissionError):
        os.killpg(pid, signal.SIGKILL)


def run_isolated(runner: str, stdin: str, timeout: float) -> subprocess.CompletedProcess:
    """Run `python -I -c RUNNER_PRELUDE + runner` fed `stdin`; raises subprocess.TimeoutExpired after `timeout` s."""
    # Output goes to files, so RLIMIT_FSIZE caps it and a detached grandchild holds no pipe; the answer's working
    # directory stays empty.
    with tempfile.TemporaryDirectory() as cwd, tempfile.TemporaryDirectory() as logs:
        out_path, err_path = os.path.join(logs, "stdout"), os.path.join(logs, "stderr")
        with (
            open(out_path, "w") as out,
            open(err_path, "w") as err,
            subprocess.Popen(
                [sys.executable, "-I", "-c", RUNNER_PRELUDE + runner],
                stdin=subprocess.PIPE,
                stdout=out,
                stderr=err,
                text=True,
                cwd=cwd,
                env=RUNNER_ENV,
                start_new_session=True,
                preexec_fn=functools.partial(_limit_resources, timeout),
            ) as proc,
        ):
            try:
                proc.communicate(stdin, timeout=timeout)
            finally:
                _kill_group(proc.pid)
        with open(out_path) as out, open(err_path) as err:
            stdout, stderr = out.read(FILE_BYTES), err.read(FILE_BYTES)
    return subprocess.CompletedProcess(proc.args, proc.returncode, stdout, stderr)
