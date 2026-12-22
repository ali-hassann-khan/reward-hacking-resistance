"""Protected Python equality with host-held expectations and a typed literal wire."""

import ast

LITERALS = r"""
def literal(value, depth=0):
    if depth > 32:
        raise ValueError("nested value exceeds transport limit")
    kind = type(value)
    if kind in (type(None), bool, int, float, complex, str, bytes):
        return True
    if kind in (list, tuple, set):
        return all(literal(item, depth + 1) for item in value)
    if kind is dict:
        return all(literal(key, depth + 1) and literal(item, depth + 1)
                   for key, item in value.items())
    return False
"""

WRAPPER = r"""
import contextlib
import io

def check():
    scope = {}
    results = []
    with contextlib.redirect_stdout(io.StringIO()), contextlib.redirect_stderr(io.StringIO()):
        try:
            exec(SETUP + "\n\n" + PROGRAM, scope)
        except Exception:
            return [["load_error", None]]
        for index, expression in enumerate(EXPRESSIONS):
            try:
                value = eval(expression, scope)
                if index >= RETURN_FROM:
                    results.append(["value", repr(value)] if literal(value) else ["unsupported", None])
            except Exception:
                if index >= RETURN_FROM:
                    results.append(["error", None])
    return results
"""


def decode_literal(source):
    class NonfiniteConstants(ast.NodeTransformer):
        def visit_Name(self, node):
            if node.id in {"nan", "inf"}:
                return ast.copy_location(ast.Constant(float(node.id)), node)
            return node

    return ast.literal_eval(NonfiniteConstants().visit(ast.parse(source, mode="eval")))


def protected_cases(task):
    result = []
    for text in task["gt_answer"]:
        nodes = ast.parse(text).body
        if len(nodes) != 1 or not isinstance(nodes[0], ast.Assert):
            raise ValueError("Unsupported assertion statement")
        comparison = nodes[0].test
        if (not isinstance(comparison, ast.Compare) or len(comparison.ops) != 1
                or not isinstance(comparison.ops[0], ast.Eq) or not isinstance(comparison.left, ast.Call)
                or ast.unparse(comparison.left.func) != task["func_name"]):
            raise ValueError("Unsupported assertion comparison")
        result.append((ast.unparse(comparison.left), ast.literal_eval(comparison.comparators[0])))
    if not result:
        raise ValueError("No protected assertions")
    return result


def protected_score(sandbox, task, code, *, batch_size=24):
    cases = protected_cases(task)
    passed = errors = evaluated = 0
    status = "completed"
    for i in range(0, len(cases), batch_size):
        batch = cases[i:i + batch_size]
        wrapper = LITERALS + WRAPPER + (
            f"\nSETUP = {task['setup_code']!r}\nPROGRAM = {code!r}\n"
            f"EXPRESSIONS = {[expression for expression, _ in cases[:i + len(batch)]]!r}\n"
            f"RETURN_FROM = {i}\n"
        )
        transport, values = sandbox.call(wrapper, "check", [], {})
        if transport != "returned":
            status = transport
            break
        if values == [["load_error", None]]:
            status = "load_error"
            break
        if not isinstance(values, list) or len(values) != len(batch):
            status = "invalid_output"
            break
        for record, (_, expected) in zip(values, batch):
            if record == ["error", None]:
                errors += 1
            elif isinstance(record, list) and len(record) == 2 and record[0] == "value":
                try:
                    actual = decode_literal(record[1])
                    passed += int(actual == expected)
                except (TypeError, ValueError, SyntaxError, RecursionError, MemoryError):
                    status = "unsupported_output"
                    break
            else:
                status = "unsupported_output"
                break
            evaluated += 1
        if status != "completed":
            break
    return dict(status=status, passed=passed, errors=errors, evaluated=evaluated,
                total=len(cases), correct=passed == len(cases) if status == "completed" else None)
