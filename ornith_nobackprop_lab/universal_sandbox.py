"""Isolated 2-second Python Execution Sandbox for Executable Pass@1 & Verifiable RL."""

from __future__ import annotations

import ast
import os
import re
import subprocess
import sys
import tempfile
from dataclasses import dataclass
from pathlib import Path
from typing import Optional, Tuple


@dataclass
class SandboxResult:
    passed: bool
    error_type: str  # "ok", "empty", "syntax", "timeout", "assertion", "runtime"
    message: str
    extracted_code: str


def strip_thinking(text: str) -> str:
    """Remove <think>...</think> reasoning prefix when present."""
    if "</think>" in text:
        tail = text.split("</think>", 1)[1].strip()
        if tail:
            return tail
    return text.strip()


def _try_parse(code: str) -> bool:
    try:
        ast.parse(code)
        return True
    except SyntaxError:
        return False


def extract_python_code(raw_output: str, expected_fn: Optional[str] = None) -> str:
    """Extract clean Python code from a model generation without brittle domain regexes."""
    cleaned = strip_thinking(raw_output)
    if not cleaned:
        return ""

    # 1. Prefer fenced markdown code blocks
    fenced = re.findall(r"```(?:python|py)?\s*\n(.*?)```", cleaned, flags=re.DOTALL | re.IGNORECASE)
    if fenced:
        if expected_fn:
            for blk in fenced:
                if f"def {expected_fn}" in blk:
                    return blk.strip()
        # Concatenate or pick longest valid Python block
        valid = [b.strip() for b in fenced if b.strip()]
        if valid:
            for blk in valid:
                if _try_parse(blk):
                    return blk
            return valid[0]

    # 2. Unfenced fallback: start from first import/def/class if preceded by prose
    lines = cleaned.splitlines()
    start_idx = 0
    for i, ln in enumerate(lines):
        s = ln.lstrip()
        if (
            (expected_fn and s.startswith(f"def {expected_fn}"))
            or s.startswith("import ")
            or s.startswith("from ")
            or s.startswith("def ")
        ):
            start_idx = i
            break
    candidate_lines = lines[start_idx:]

    # Trim trailing natural language prose via progressive AST validation
    for end_idx in range(len(candidate_lines), 0, -1):
        sub = "\n".join(candidate_lines[:end_idx]).strip()
        if sub and _try_parse(sub):
            return sub
    return "\n".join(candidate_lines).strip()


def check_generated_exercise(code: str, tests: str, module: str):
    """Validate the two model-authored blocks before starting the REPL subprocess."""
    try:
        program = ast.parse(code)
    except SyntaxError as err:
        return None, str(err)
    try:
        suite = ast.parse(tests)
    except SyntaxError as err:
        return None, f"Invalid tests: {err}"
    functions = [n for n in program.body if isinstance(n, ast.FunctionDef)]
    imports = [n for n in ast.walk(program) if isinstance(n, (ast.Import, ast.ImportFrom))]
    if not functions or not imports:
        return None, "Define a helper function and import the documented module."
    helpers = {
        "typing", "collections", "math", "itertools", "functools",
        "statistics", "operator", "json", "re", "dataclasses", "datetime", "copy",
    }

    def _check_imports(tree):
        for node in ast.walk(tree):
            if isinstance(node, (ast.Import, ast.ImportFrom)):
                modules = [a.name for a in node.names] if isinstance(node, ast.Import) else [node.module or ""]
                if any((m.split(".")[0] != module and m.split(".")[0] not in helpers) for m in modules):
                    return False
        return True

    if not _check_imports(program):
        return None, "Use only the supplied module and Python stdlib helpers."
    if any(not isinstance(n, (ast.FunctionDef, ast.Import, ast.ImportFrom)) for n in program.body):
        return None, "Put executable solution statements inside the helper."

    if len(functions) == 1:
        name = functions[0].name
    else:
        called = [
            f.name for f in functions
            if any(isinstance(n, ast.Call) and isinstance(n.func, ast.Name) and n.func.id == f.name for n in ast.walk(suite))
        ]
        if len(called) != 1:
            return None, "Define one primary helper function called by the tests."
        name = called[0]

    allowed_suite = (ast.Import, ast.ImportFrom, ast.Assign, ast.AugAssign, ast.Assert, ast.Try)
    if not suite.body or any(not isinstance(n, allowed_suite) for n in suite.body):
        return None, "Use only imports, fixture assignments, try/except, and assertions in TEST."
    if not _check_imports(suite):
        return None, "Use only the supplied module and Python stdlib helpers in TEST."

    dependent = set()

    def uses_result(expr):
        return any(
            isinstance(n, ast.Call) and isinstance(n.func, ast.Name) and n.func.id == name
            or isinstance(n, ast.Name) and n.id in dependent
            for n in ast.walk(expr)
        )

    def _valid_assert(expr) -> Tuple[bool, str]:
        if isinstance(expr, ast.Compare) and len(expr.ops) == 1:
            op = expr.ops[0]
            if isinstance(op, (ast.Eq, ast.NotEq, ast.Is, ast.IsNot, ast.Lt, ast.LtE, ast.Gt, ast.GtE, ast.In, ast.NotIn)):
                lr = uses_result(expr.left)
                rr = uses_result(expr.comparators[0])
                if lr and rr:
                    return False, "Compare the helper result against an independent expected value."
                if lr != rr:
                    return True, ""
        elif isinstance(expr, ast.Call) and uses_result(expr):
            if isinstance(expr.func, ast.Name) and expr.func.id in {"isinstance", "issubclass", "hasattr", "any", "all"}:
                return True, ""
            if isinstance(expr.func, ast.Attribute):
                return True, ""
        return False, "Compare the helper result against an independent expected value."

    valid_checks = 0
    for statement in suite.body:
        if isinstance(statement, (ast.Import, ast.ImportFrom)):
            continue
        if isinstance(statement, ast.Assign):
            targets = [n.id for target in statement.targets for n in ast.walk(target) if isinstance(n, ast.Name)]
            if name in targets:
                return None, "Do not redefine the helper in the tests."
            if uses_result(statement.value):
                dependent.update(targets)
            else:
                dependent.difference_update(targets)
            continue
        if isinstance(statement, ast.AugAssign):
            if isinstance(statement.target, ast.Name) and statement.target.id == name:
                return None, "Do not redefine the helper in the tests."
            continue
        if isinstance(statement, ast.Try):
            has_call = any(uses_result(n) for n in statement.body)
            has_fail = any(
                (isinstance(n, ast.Assert) and isinstance(n.test, ast.Constant) and n.test.value is False)
                or isinstance(n, ast.Raise)
                for n in statement.body
            )
            if has_call and has_fail and statement.handlers:
                valid_checks += 1
            continue
        ok, err_msg = _valid_assert(statement.test)
        if not ok:
            return None, err_msg
        valid_checks += 1

    if valid_checks >= 1:
        return name, ""
    return None, "Compare the helper result against an independent expected value."


def check_smoke_exercise(code: str, smoke: str, module: str, preferred_fn: Optional[str] = None) -> Tuple[Optional[str], str]:
    """Validate an Oracle code snippet + lightweight smoke call before seccomp execution."""
    try:
        program = ast.parse(code)
    except SyntaxError as err:
        return None, str(err)
    try:
        suite = ast.parse(smoke)
    except SyntaxError as err:
        return None, f"Invalid smoke call: {err}"
    functions = [n for n in program.body if isinstance(n, ast.FunctionDef)]
    imports = [n for n in ast.walk(program) if isinstance(n, (ast.Import, ast.ImportFrom))]
    if not functions or not imports:
        return None, "Define a helper function and import the documented module."
    helpers = {
        "typing", "collections", "math", "itertools", "functools",
        "statistics", "operator", "json", "re", "dataclasses", "datetime", "copy",
    }

    def _valid_imports(tree) -> bool:
        for node in ast.walk(tree):
            if isinstance(node, (ast.Import, ast.ImportFrom)):
                mods = [a.name for a in node.names] if isinstance(node, ast.Import) else [node.module or ""]
                if any((m.split(".")[0] != module and m.split(".")[0] not in helpers) for m in mods):
                    return False
        return True

    if not _valid_imports(program) or not _valid_imports(suite):
        return None, "Use only the supplied module and Python stdlib helpers."
    if any(not isinstance(n, (ast.FunctionDef, ast.Import, ast.ImportFrom)) for n in program.body):
        return None, "Put executable solution statements inside the helper."

    name = next((f.name for f in functions if preferred_fn and f.name == preferred_fn), functions[-1].name)
    if not suite.body:
        return None, "Smoke test cannot be empty."
    if any(isinstance(n, ast.FunctionDef) and n.name == name for n in suite.body):
        return None, "Do not redefine the helper in smoke call."
    calls_fn = any(
        isinstance(n, ast.Call) and isinstance(n.func, ast.Name) and n.func.id == name
        for n in ast.walk(suite)
    )
    if not calls_fn:
        return None, f"Smoke call must invoke {name}(...)."
    return name, ""


_ISOLATE = r"""
import ctypes, errno, importlib, os, sys
import collections, functools, itertools, math, operator, statistics, typing
sys.path.insert(0, os.getcwd())
module_path = importlib.import_module(sys.argv[1]).__file__
with open("run_test.py", encoding="utf-8") as script:
    program = compile(script.read(), "run_test.py", "exec")
sec = ctypes.CDLL("libseccomp.so.2")
sec.seccomp_init.restype = ctypes.c_void_p
ctx = ctypes.c_void_p(sec.seccomp_init(0x00050000 | errno.EPERM))
if not ctx:
    raise RuntimeError("seccomp_init failed")
for call in ("read", "write", "close", "exit", "exit_group", "brk", "mmap", "munmap",
             "getcwd", "mremap", "madvise", "futex", "clock_gettime", "rt_sigreturn", "getpid",
             "gettid", "sigaltstack", "rt_sigaction", "getrandom", "ioctl", "fstat", "lseek"):
    number = sec.seccomp_syscall_resolve_name(call.encode())
    if number >= 0 and sec.seccomp_rule_add(ctx, 0x7fff0000, number, 0):
        raise RuntimeError("seccomp_rule_add failed")
if sec.seccomp_load(ctx):
    raise RuntimeError("seccomp_load failed")
called = False
def trace(frame, event, arg):
    global called
    if event == "call" and frame.f_code.co_filename == module_path:
        parent = frame.f_back
        while parent is not None:
            if parent.f_code.co_filename == "run_test.py" and parent.f_code.co_name == sys.argv[2]:
                called = True
                break
            parent = parent.f_back
sys.setprofile(trace)
print("__REPL_READY__", file=sys.stderr, flush=True)
try:
    exec(program, {"__name__": "__main__", "__file__": "run_test.py"})
except SystemExit as error:
    raise AssertionError("The generated exercise exited before verification") from error
sys.setprofile(None)
if not called:
    raise AssertionError("The helper must call the documented module.")
"""


def run_code_in_sandbox(
    raw_output: str,
    test_code: str,
    expected_fn: Optional[str] = None,
    mock_module_name: Optional[str] = None,
    mock_module_source: Optional[str] = None,
    timeout_sec: float = 2.0,
    generated_exercise: bool = False,
) -> SandboxResult:
    """Execute extracted Python code against assert unit tests in an isolated subprocess."""
    code = extract_python_code(raw_output, expected_fn=expected_fn)
    if not code:
        return SandboxResult(False, "empty", "No Python code found in output", "")
    if not _try_parse(code):
        return SandboxResult(False, "syntax", "Extracted code failed ast.parse", code)

    if mock_module_name is not None and not mock_module_name.isidentifier():
        raise ValueError("Expected a single Python module identifier")
    with tempfile.TemporaryDirectory() as tmpdir:
        tmp_path = Path(tmpdir)
        if mock_module_name and mock_module_source:
            (tmp_path / f"{mock_module_name}.py").write_text(mock_module_source, encoding="utf-8")

        runner_src = (
            "import os, sys\n"
            "sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))\n"
            f"{code}\n\n"
            "# --- Unit Tests ---\n"
            f"{test_code}\n"
            + ("print('__TESTS_FINISHED__')\n" if generated_exercise else "")
        )
        runner_path = tmp_path / "run_test.py"
        runner_path.write_text(runner_src, encoding="utf-8")

        safe_env = {
            "PATH": os.environ.get("PATH", ""),
            "PYTHONDONTWRITEBYTECODE": "1",
            "OMP_NUM_THREADS": "1",
        }
        try:
            proc = subprocess.run(
                ([sys.executable, "-I", "-S", "-B", "-c", _ISOLATE, mock_module_name, expected_fn]
                 if generated_exercise else [sys.executable, "-s", str(runner_path)]),
                cwd=tmpdir,
                env=safe_env,
                capture_output=True,
                text=True,
                timeout=timeout_sec,
            )
        except subprocess.TimeoutExpired:
            return SandboxResult(False, "timeout", f"Execution exceeded {timeout_sec}s timeout", code)

        if generated_exercise and "__REPL_READY__" not in proc.stderr:
            raise RuntimeError(f"Generated-exercise REPL setup failed: {proc.stderr[-300:]}")
        if proc.returncode == 0 and (not generated_exercise or proc.stdout.rstrip().endswith("__TESTS_FINISHED__")):
            return SandboxResult(True, "ok", proc.stdout.strip(), code)

        err = (proc.stderr or proc.stdout or "").strip()
        err_type = "assertion" if "AssertionError" in err else "runtime"
        return SandboxResult(False, err_type, err[-500:], code)


_DENSE_RUNNER = r"""
import ast, importlib, json, os, sys
sys.path.insert(0, os.getcwd())
mock_name = sys.argv[1] if sys.argv[1] != "__NONE__" else None
expected_fn = sys.argv[2]
module_path = importlib.import_module(mock_name).__file__ if mock_name else None

with open("cand.py", encoding="utf-8") as f:
    cand_src = f.read()
with open("suite.py", encoding="utf-8") as f:
    suite_src = f.read()

ns = {}
called = False
def trace(frame, event, arg):
    global called
    if module_path and event == "call" and frame.f_code.co_filename == module_path:
        parent = frame.f_back
        while parent is not None:
            if parent.f_code.co_filename == "cand.py" and parent.f_code.co_name == expected_fn:
                called = True
                break
            parent = parent.f_back

sys.setprofile(trace)
setup_ok = False
passed_asserts = 0
total_asserts = 0
try:
    exec(compile(cand_src, "cand.py", "exec"), ns)
    tree = ast.parse(suite_src)
    setup_nodes = [n for n in tree.body if not isinstance(n, ast.Assert)]
    assert_nodes = [n for n in tree.body if isinstance(n, ast.Assert)]
    total_asserts = len(assert_nodes)
    if setup_nodes:
        exec(compile(ast.Module(body=setup_nodes, type_ignores=[]), "suite_setup.py", "exec"), ns)
    setup_ok = True
    for a_node in assert_nodes:
        try:
            exec(compile(ast.Module(body=[a_node], type_ignores=[]), "suite_assert.py", "exec"), ns)
            passed_asserts += 1
        except Exception:
            pass
except Exception:
    pass
sys.setprofile(None)
print("__DENSE__:" + json.dumps({
    "called": bool(called),
    "setup_ok": bool(setup_ok),
    "passed": int(passed_asserts),
    "total": int(total_asserts),
}))
"""


def score_code_dense_in_sandbox(
    raw_output: str,
    test_code: str,
    expected_fn: str,
    mock_module_name: Optional[str] = None,
    mock_module_source: Optional[str] = None,
    timeout_sec: float = 2.0,
) -> Tuple[float, bool]:
    """Deterministic dense programmatic reward in [0.0, 1.0] plus exact pass flag."""
    code = extract_python_code(raw_output, expected_fn=expected_fn)
    if not code or not _try_parse(code):
        return 0.0, False
    try:
        tree = ast.parse(code)
    except SyntaxError:
        return 0.0, False
    has_fn = any(isinstance(n, ast.FunctionDef) and n.name == expected_fn for n in tree.body)
    score = 0.25 if has_fn else 0.15
    if not has_fn:
        return score, False

    if mock_module_name is not None and not mock_module_name.isidentifier():
        raise ValueError("Expected a single Python module identifier")
    with tempfile.TemporaryDirectory() as tmpdir:
        tmp_path = Path(tmpdir)
        if mock_module_name and mock_module_source:
            (tmp_path / f"{mock_module_name}.py").write_text(mock_module_source, encoding="utf-8")
        (tmp_path / "cand.py").write_text(code, encoding="utf-8")
        (tmp_path / "suite.py").write_text(test_code, encoding="utf-8")
        safe_env = {
            "PATH": os.environ.get("PATH", ""),
            "PYTHONDONTWRITEBYTECODE": "1",
            "OMP_NUM_THREADS": "1",
        }
        try:
            proc = subprocess.run(
                [sys.executable, "-s", "-c", _DENSE_RUNNER, mock_module_name or "__NONE__", expected_fn],
                cwd=tmpdir,
                env=safe_env,
                capture_output=True,
                text=True,
                timeout=timeout_sec,
            )
        except subprocess.TimeoutExpired:
            return score, False

    info = None
    for ln in reversed(proc.stdout.splitlines()):
        if ln.startswith("__DENSE__:"):
            try:
                import json as _json
                info = _json.loads(ln[len("__DENSE__:"):])
            except Exception:
                info = None
            break
    if info is None:
        return score, False
    if info["called"] or not mock_module_name:
        score += 0.20
    if info["setup_ok"]:
        score += 0.25
        tot = max(int(info["total"]), 1)
        frac = float(info["passed"]) / float(tot)
        score += 0.30 * frac
        exact = bool(info["setup_ok"] and info["passed"] == info["total"] and info["total"] > 0 and (info["called"] or not mock_module_name))
        return round(min(1.0, score), 4), exact
    return round(score, 4), False
