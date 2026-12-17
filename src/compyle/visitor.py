import ast
from typing import Any
import warnings

from mlir import ir
from mlir.dialects import builtin, func, llvm, scf

import rich

from . import dialect as py, util

class MLIRVisitor(ast.NodeVisitor):

    env: dict[str, ir.Value]

    def __init__(self, context: ir.Context, func=None):
        self.context = context
        self.func = func
        py.Python.load()  # use python MLIR dialext
        self.env = {}  # ssa variables
        self.callees = {}

        self.i64 = ir.IntegerType.get_signless(64)
        self.py_object = py.PyObject.get()
        self.pointer = llvm.PointerType.get()

    def generic_visit(self, node):
        rich.print(f"TODO: {ast.dump(node, indent=4)}")
        super().generic_visit(node)

    ##% visitors %##

    def visit_AnnAssign(self, node):
        if node.value is not None:  # TODO: what about type hints?
            self.assign_target(node.target, self.visit(node.value))

    def visit_Assign(self, node):
        value = self.visit(node.value)
        for target in node.targets:
            self.assign_target(target, value)

    def assign_target(self, target: ast.AST, value):
        if isinstance(target, ast.Name):
            self.env[target.id] = value
        elif isinstance(target, (ast.List, ast.Tuple)):
            value = iter(value)  # Or die trying. Don't assign non-primitives yet
            for element, item in zip(target.elts, value):
                self.assign_target(element, item)
        elif isinstance(target, ast.Attribute):
            owner = self.visit(target.value)
            py.setattr_op(owner, ir.StringAttr.get(target.attr, value))

    def visit_Attribute(self, node):
        if isinstance(node.ctx, ast.Load):
            return py.getattribute_op(
                self.visit(node.value),
                ir.StringAttr.get(node.attr),
                self.py_object,
            )

    def visit_AugAssign(self, node):
        left = self.env[node.target.id]  # not visit, which won't read an `ast.Store()``
        right = self.visit(node.value)
        if left is None or right is None:
            return  # TODO
        match node.op:
            case ast.Add():
                result = py.iadd_op(left, right, result=self.py_object).result
            case ast.Mult():
                result = py.imul_op(left, right, result=self.py_object).result
            case ast.LShift():
                result = py.ilshift_op(left, right, result=self.py_object).result
            case ast.RShift():
                result = py.irshift_op(left, right, result=self.py_object).result
            case ast.BitXor():
                result = py.ixor_op(left, right, result=self.py_object).result
            case _:
                raise ValueError(node.op)
        self.env[node.target.id] = result

    operator = {
        ast.Add: py.AddOp,
        ast.Sub: py.SubtractOp,
        ast.Mult: py.MultiplyOp,
        ast.MatMult: py.MatrixMultiplyOp,
        ast.Div: py.TrueDivideOp,
        ast.Mod: py.RemainderOp,
        ast.Pow: py.PowerOp,
        ast.LShift: py.LshiftOp,
        ast.RShift: py.RshiftOp,
        ast.BitOr: py.OrOp,
        ast.BitXor: py.XorOp,
        ast.BitAnd: py.AndOp,
        ast.FloorDiv: py.FloorDivideOp,
    }

    def visit_BinOp(self, node):
        lhs = self.visit(node.left)
        rhs = self.visit(node.right)
        if lhs is None or rhs is None:
            return  # TODO
        dtype = self.operator[type(node.op)]  # or die trying
        (result,) = util.concrete_results(dtype)
        return dtype(lhs, rhs, result=result).result

    def visit_Call(self, node):
        """We need to look up the actual callee and somehow inject it into the MLIR."""
        if self.func is None:
            return
        if self.func.__closure__:
            warnings.warn("compyle does not handle function closures")

        # get real callee
        name = node.func.id
        if name in self.func.__globals__:
            self.callees[name] = self.func.__globals__[name]
        elif name in self.func.__builtins__:
            self.callees[name] = self.func.__builtins__[name]
        else:
            raise NameError(name)

        inputs = [self.visit(arg) for arg in node.args]
        input_types = [arg.type for arg in inputs]
        with ir.InsertionPoint(util.get_root_namespace()):
            signature = ir.FunctionType.get(
                inputs=input_types,
                results=[self.py_object],
            )
            stub = func.FuncOp(name, signature)
            stub.attributes["sym_visibility"] = ir.StringAttr.get("private")
            stub.attributes["llvm.emit_c_interface"] = ir.UnitAttr.get()

        return func.CallOp([self.py_object], name, inputs).result

    def visit_Constant(self, node):
        value = ir.StringAttr.get(value=str(node.value))
        # if type(node.value) is int:  # danger - subclasses can override builtins
        #     return py.ConstIntOp(value=value, result=self.bigint)
        return py.ConstantOp(value=value, result=self.py_object).result

    def visit_For(self, node):
        # For now, I simply interpret a small choice of python builtins
        carried_names = set(
            child.id
            for region in node.body
            for child in ast.walk(region)
            if isinstance(child, ast.Name) and isinstance(child.ctx, ast.Store)
        ).intersection(self.env)
        carried_values = lambda: [self.env[name] for name in carried_names]
        carried_types = lambda: [value.type for value in carried_values()]
        print("debug", carried_names)

        loop = py.ForOp(self.visit(node.iter), carried_values(), carried_types())
        loop.body.blocks.append(self.py_object, *carried_types())
        with ir.InsertionPoint(body := loop.body.blocks[0]):
            if isinstance(node.target, ast.Name):
                # TODO: scf-like induction variable?
                self.env[node.target.id] = body.arguments[0]
            for name, arg in zip(carried_names, body.arguments[1:]):
                self.env[name] = arg
            for child in node.body:
                self.visit(child)
            py.YieldControlOp(args=carried_values())
        # in python, vars defined inside loops exist outside the loops too.
        self.env.update(zip(carried_names, loop.results))

    def visit_FunctionDef(self, node):
        signature = ir.FunctionType.get(
            inputs=[self.pointer for _ in node.args.args],
            results=[self.pointer],
            context=self.context,
        )
        func_op = func.FuncOp(node.name, signature)

        restore_env = self.env.copy()
        with ir.InsertionPoint(func_body := func_op.add_entry_block()):
            for ast_arg, mlir_arg in zip(node.args.args, func_body.arguments):
                # self.env[ast_arg.arg] = mlir_arg
                self.env[ast_arg.arg] = builtin.UnrealizedConversionCastOp(
                    [self.py_object],
                    [mlir_arg],
                ).result

            for child in node.body:
                self.visit(child)
        self.env = restore_env

    def visit_List(self, node):
        return [self.visit(element) for element in node.elts]

    def visit_Module(self, node):
        """Maybe in the future I can compile modules at a time."""
        return super().generic_visit(node)

    def visit_Name(self, node):
        """A var name use, needs `value` for assignment."""
        match node.ctx:
            case ast.Load():
                return self.env[node.id]  # most recent assignment
            case ast.Store():
                ...  # self.env[node.id] set in the assignment expression

    def visit_Return(self, node):
        if node.value is None:
            func.ReturnOp([])
        else:
            pointer = builtin.UnrealizedConversionCastOp(
                [self.pointer],
                [self.visit(node.value)],
            ).result
            func.ReturnOp([pointer])

    def visit_Tuple(self, node):
        return tuple(self.visit(element) for element in node.elts)

    unaryop = {
        ast.Invert: py.InvertOp,
        ast.Not: py.NotOp,
        ast.UAdd: py.NegativeOp,
        ast.USub: py.PositiveOp,
    }

    def visit_UnaryOp(self, node: ast.UnaryOp) -> Any:
        operand = self.visit(node.operand)
        dtype = self.unaryop[type(node.op)]  # or die trying
        (result,) = util.concrete_results(dtype)
        return dtype(operand, result=result).result
