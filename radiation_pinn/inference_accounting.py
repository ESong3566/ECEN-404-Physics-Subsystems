"""Disposable arithmetic instrumentation; numerical source files stay untouched.

Basic +, -, *, / and negation count once per floating result element. Powers
and transcendental functions are separate evaluations, not assigned FLOP prices.
Only explicitly cloned functions are instrumented. This is partial mathematical
work accounting, never an instruction count or hardware throughput benchmark.
"""
from __future__ import annotations

import ast
from collections import Counter
from contextlib import ExitStack, contextmanager
import copy
import inspect
import operator
from pathlib import Path
from unittest.mock import patch

import numpy as np
import torch
from torch.utils.flop_counter import FlopCounterMode

POLICY_ID = "native-inference-covered-arithmetic-v1"
BINARY = {"Add": operator.add, "Sub": operator.sub, "Mult": operator.mul,
          "Div": operator.truediv, "Pow": operator.pow}
INPLACE = {"Add": operator.iadd, "Sub": operator.isub, "Mult": operator.imul,
           "Div": operator.itruediv, "Pow": operator.ipow}


def floating_size(value):
    if isinstance(value, torch.Tensor):
        return 0  # PyTorch operations are counted independently.
    if isinstance(value, (float, np.floating)):
        return 1
    if isinstance(value, np.ndarray) and value.dtype.kind == "f":
        return value.size
    return 0


class ArithmeticCounter:
    def __init__(self):
        self.basic = Counter()
        self.special = Counter()
        self.calls = Counter()

    def binary(self, stage, name, left, right, inplace=False):
        value = (INPLACE if inplace else BINARY)[name](left, right)
        count = floating_size(value)
        target = self.special if name == "Pow" else self.basic
        target[stage + ":" + name] += count
        return value

    def negative(self, stage, value):
        result = operator.neg(value)
        self.basic[stage + ":Neg"] += floating_size(result)
        return result

    def call(self, stage, function, *args, **kwargs):
        value = function(*args, **kwargs)
        module = getattr(function, "__module__", "") or ""
        name = getattr(function, "__name__", "")
        if isinstance(function, np.ufunc):
            module = "numpy"
        owner = getattr(function, "__self__", None)
        array_method = isinstance(owner, np.ndarray)
        if module.startswith(("numpy", "math")) or array_method:
            key = stage + ":" + name
            if name in ("exp", "expm1", "log", "log1p", "sqrt", "tanh", "power"):
                self.special[key] += floating_size(value)
            elif name == "diff" and floating_size(value):
                source = np.asarray(args[0])
                order = kwargs.get("n", args[1] if len(args) > 1 else 1)
                axis = kwargs.get("axis", args[2] if len(args) > 2 else -1)
                self.basic[key] += sum(max(0, source.shape[axis] - i) *
                    (source.size // source.shape[axis]) for i in range(1, order + 1))
            elif name in ("sum", "mean") and floating_size(value):
                source = owner if array_method else np.asarray(args[0])
                self.basic[key] += max(0, source.size - np.asarray(value).size)
                if name == "mean":
                    self.basic[key] += np.asarray(value).size
            elif name == "interp":
                # Search, slope reuse and endpoint handling are implementation
                # dependent; expose query workload without inventing a FLOP price.
                self.calls[key + "_queries"] += np.asarray(value).size
        return value

    def result(self):
        return dict(basic_flops_by_operation=dict(sorted(self.basic.items())),
                    basic_flops=sum(self.basic.values()),
                    special_function_evaluations=dict(sorted(self.special.items())),
                    other_work=dict(sorted(self.calls.items())))


class _Instrument(ast.NodeTransformer):
    def __init__(self, stage):
        self.stage = stage

    def helper(self, name, arguments, original):
        return ast.copy_location(ast.Call(ast.Attribute(ast.Name("_cost_counter", ast.Load()),
            name, ast.Load()), [ast.Constant(self.stage), *arguments], []), original)

    def visit_BinOp(self, node):
        # Preserve compiler constant folding; these expressions have no runtime
        # arithmetic in the uninstrumented Python implementation.
        def constant(expression):
            return (isinstance(expression, ast.Constant)
                    or isinstance(expression, ast.BinOp) and constant(expression.left) and constant(expression.right)
                    or isinstance(expression, ast.UnaryOp) and constant(expression.operand))
        if constant(node):
            return node
        node = self.generic_visit(node)
        name = type(node.op).__name__
        if name not in BINARY:
            return node
        return self.helper("binary", [ast.Constant(name), node.left, node.right], node)

    def visit_UnaryOp(self, node):
        node = self.generic_visit(node)
        if isinstance(node.op, ast.USub) and not isinstance(node.operand, ast.Constant):
            return self.helper("negative", [node.operand], node)
        return node

    def visit_AugAssign(self, node):
        node = self.generic_visit(node)
        name = type(node.op).__name__
        if name not in INPLACE:
            return node
        # The selected numerical functions use side-effect-free targets only.
        # Refuse calls in a target instead of duplicating their evaluation.
        if any(isinstance(n, ast.Call) for n in ast.walk(node.target)):
            raise ValueError("Unsupported augmented-assignment target")
        target = copy.deepcopy(node.target)
        target.ctx = ast.Load()
        call = self.helper("binary", [ast.Constant(name), target, node.value, ast.Constant(True)], node)
        return ast.copy_location(ast.Assign([node.target], call), node)

    def visit_Call(self, node):
        node = self.generic_visit(node)
        return ast.copy_location(ast.Call(ast.Attribute(ast.Name("_cost_counter", ast.Load()),
            "call", ast.Load()), [ast.Constant(self.stage), node.func, *node.args], node.keywords), node)


def cloned_functions(module, names, counter, stage):
    """Compile selected definitions in a private namespace, retaining all values."""
    tree = ast.parse(Path(module.__file__).read_text())
    selected = [n for n in tree.body if isinstance(n, (ast.FunctionDef, ast.ClassDef)) and n.name in names]
    if {n.name for n in selected} != set(names):
        raise ValueError("Missing instrumentation function")
    tree = ast.Module(body=selected, type_ignores=[])
    tree = ast.fix_missing_locations(_Instrument(stage).visit(tree))
    namespace = dict(vars(module), _cost_counter=counter)
    exec(compile(tree, str(module.__file__), "exec"), namespace)
    return {name: namespace[name] for name in names}


class NeuralCounter(FlopCounterMode):
    """Use the installed registry and disclose unregistered operator calls."""
    def __init__(self):
        super().__init__(display=False)
        self.unsupported = Counter()

    def _count_flops(self, func_packet, out, args, kwargs):
        if func_packet not in self.flop_registry:
            self.unsupported[str(func_packet)] += 1
        return super()._count_flops(func_packet, out, args, kwargs)


class SolverWork:
    """Sparse factor/solve mathematical estimates, not SuperLU instruction counts."""
    def __init__(self):
        self.factors = 0
        self.solves = 0
        self.factor_estimate = 0
        self.solve_estimate = 0
        self.max_dimension = 0
        self.max_factor_nonzeros = 0
        self.segments = []

    def wrap_splu(self, original):
        owner = self
        def factor(*args, **kwargs):
            result = original(*args, **kwargs)
            lower, upper = result.L.tocsc(), result.U.tocsr()
            n = lower.shape[0]
            below = np.diff(lower.indptr) - 1
            above = np.diff(upper.indptr) - 1
            # Nominal scalar right-looking elimination on the returned factor
            # patterns: one division per lower entry and two per outer update.
            owner.factor_estimate += int(np.sum(below + 2 * below * above))
            per_solve = int(2 * (lower.nnz + upper.nnz) - 3 * n)
            owner.factors += 1
            owner.max_dimension = max(owner.max_dimension, n)
            owner.max_factor_nonzeros = max(owner.max_factor_nonzeros, lower.nnz + upper.nnz)
            class Proxy:
                def solve(self, rhs, *pos, **kw):
                    value = result.solve(rhs, *pos, **kw)
                    columns = 1 if np.asarray(rhs).ndim == 1 else np.asarray(rhs).shape[1]
                    owner.solves += columns
                    owner.solve_estimate += per_solve * columns
                    return value
                def __getattr__(self, name):
                    return getattr(result, name)
            return Proxy()
        return factor

    def wrap_ivp(self, original):
        def solve(*args, **kwargs):
            result = original(*args, **kwargs)
            self.segments.append(dict(nfev=int(result.nfev), njev=int(result.njev),
                                      nlu=int(result.nlu), accepted_points=len(result.t)))
            return result
        return solve

    def result(self):
        return dict(sparse_factorizations=self.factors, triangular_rhs_solves=self.solves,
            factorization_estimated_flops=self.factor_estimate,
            triangular_solve_estimated_flops=self.solve_estimate,
            estimated_flops=self.factor_estimate + self.solve_estimate,
            max_dimension=self.max_dimension, max_factor_nonzeros=self.max_factor_nonzeros,
            segments=self.segments)


@contextmanager
def instrument_native(*, carrier=False):
    """Patch only this process; restore modules even on failure."""
    from radiation_pinn import voltage_circuit
    arithmetic, solver = ArithmeticCounter(), SolverWork()
    names = ("_exponential", "_Laws", "_solve_step", "_CircuitFunction")
    replacements = cloned_functions(voltage_circuit, names, arithmetic, "native_circuit")
    with ExitStack() as stack:
        for name, function in replacements.items():
            stack.enter_context(patch.object(voltage_circuit, name, function))
        if carrier:
            from validation.physics import deterministic_physics
            import scipy.integrate._ivp.bdf as bdf
            replacements = cloned_functions(deterministic_physics,
                ("_radiation_profile", "_profile_integral", "CarrierSolver"), arithmetic, "carrier_core")
            # The clone's globals must see the wrapped solve_ivp as well.
            replacements["CarrierSolver"].solve.__globals__["solve_ivp"] = solver.wrap_ivp(deterministic_physics.solve_ivp)
            for name, function in replacements.items():
                stack.enter_context(patch.object(deterministic_physics, name, function))
            stack.enter_context(patch.object(bdf, "splu", solver.wrap_splu(bdf.splu)))
        yield arithmetic, solver
