import ast
import warnings

from mlir import ir
from mlir.dialects import func, llvm, scf

import rich

from . import dialect as py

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
        self.int = py.PyInt.get()
        self.pointer = llvm.PointerType.get()

    def generic_visit(self, node):
        rich.print(f"TODO: {ast.dump(node, indent=4)}")
        super().generic_visit(node)

    @staticmethod
    def get_root_namespace():
        op = ir.InsertionPoint.current.block.owner
        while op.parent:
            op = op.parent
        return op.regions[0].blocks[0]

    @staticmethod
    def get_enclosing_namespace():
        op = ir.InsertionPoint.current.block.owner
        while op:
            if isinstance(op, func.FuncOp) or op.name in {
                "func.func",
                "builtin.module",
            }:
                return op.regions[0].blocks[0]
            op = op.parent
        raise ValueError(f"unowned op: {ir.InsertionPoint.current.block.owner.name}")

    def get_carried_names(self, *nodes: ast.AST) -> set[str]:
        """Names defined outside loop but used inside loop."""

        return set(
            child.id
            for node in nodes
            for child in ast.walk(node)
            if isinstance(child, ast.Name) and isinstance(child.ctx, ast.Store)
        ).intersection(self.env)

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

    def visit_BinOp(self, node):
        lhs = self.visit(node.left)
        rhs = self.visit(node.right)
        if lhs is None or rhs is None:
            return  # TODO
        match node.op:
            case ast.Add():
                return py.AddOp(lhs, rhs, result=self.py_object).result
            case ast.Mult():
                return py.mul_op(lhs, rhs, result=self.py_object).result
            case ast.LShift():
                return py.lshift_op(lhs, rhs, result=self.py_object).result
            case ast.RShift():
                return py.rshift_op(lhs, rhs, result=self.py_object).result
            case ast.BitXor():
                return py.xor_op(lhs, rhs, result=self.py_object).result
            case ast.BitAnd():
                return py.and_op(lhs, rhs, result=self.py_object).result
            case ast.Add():
                ...
            case ast.And():
                ...
            case ast.AnnAssign():
                ...
            case ast.Assert():
                ...
            case ast.Assign():
                ...
            case ast.AsyncFor():
                ...
            case ast.AsyncFunctionDef():
                ...
            case ast.AsyncWith():
                ...
            case ast.Attribute():
                ...
            case ast.AugAssign():
                ...
            case ast.Await():
                ...
            case ast.BinOp():
                ...
            case ast.BitAnd():
                ...
            case ast.BitOr():
                ...
            case ast.BitXor():
                ...
            case ast.BoolOp():
                ...
            case ast.Break():
                ...
            case ast.Call():
                ...
            case ast.ClassDef():
                ...
            case ast.Compare():
                ...
            case ast.Constant():
                ...
            case ast.Continue():
                ...
            case ast.Del():
                ...
            case ast.Delete():
                ...
            case ast.Dict():
                ...
            case ast.DictComp():
                ...
            case ast.Div():
                ...
            case ast.Eq():
                ...
            case ast.ExceptHandler():
                ...
            case ast.Expr():
                ...
            case ast.Expression():
                ...
            case ast.FloorDiv():
                ...
            case ast.For():
                ...
            case ast.FormattedValue():
                ...
            case ast.FunctionDef():
                ...
            case ast.FunctionType():
                ...
            case ast.GeneratorExp():
                ...
            case ast.Global():
                ...
            case ast.Gt():
                ...
            case ast.GtE():
                ...
            case ast.If():
                ...
            case ast.IfExp():
                ...
            case ast.Import():
                ...
            case ast.ImportFrom():
                ...
            case ast.In():
                ...
            case ast.Interactive():
                ...
            case ast.Interpolation():
                ...
            case ast.Invert():
                ...
            case ast.Is():
                ...
            case ast.IsNot():
                ...
            case ast.JoinedStr():
                ...
            case ast.LShift():
                ...
            case ast.Lambda():
                ...
            case ast.List():
                ...
            case ast.ListComp():
                ...
            case ast.Load():
                ...
            case ast.Lt():
                ...
            case ast.LtE():
                ...
            case ast.MatMult():
                ...
            case ast.Match():
                ...
            case ast.MatchAs():
                ...
            case ast.MatchClass():
                ...
            case ast.MatchMapping():
                ...
            case ast.MatchOr():
                ...
            case ast.MatchSequence():
                ...
            case ast.MatchSingleton():
                ...
            case ast.MatchStar():
                ...
            case ast.MatchValue():
                ...
            case ast.Mod():
                ...
            case ast.Module():
                ...
            case ast.Mult():
                ...
            case ast.Name():
                ...
            case ast.NamedExpr():
                ...
            case ast.Nonlocal():
                ...
            case ast.Not():
                ...
            case ast.NotEq():
                ...
            case ast.NotIn():
                ...
            case ast.Or():
                ...
            case ast.ParamSpec():
                ...
            case ast.Pass():
                ...
            case ast.Pow():
                ...
            case ast.RShift():
                ...
            case ast.Raise():
                ...
            case ast.Return():
                ...
            case ast.Set():
                ...
            case ast.SetComp():
                ...
            case ast.Slice():
                ...
            case ast.Starred():
                ...
            case ast.Store():
                ...
            case ast.Sub():
                ...
            case ast.Subscript():
                ...
            case ast.TemplateStr():
                ...
            case ast.Try():
                ...
            case ast.TryStar():
                ...
            case ast.Tuple():
                ...
            case ast.TypeAlias():
                ...
            case ast.TypeIgnore():
                ...
            case ast.TypeVar():
                ...
            case ast.TypeVarTuple():
                ...
            case ast.UAdd():
                ...
            case ast.USub():
                ...
            case ast.UnaryOp():
                ...
            case ast.While():
                ...
            case ast.With():
                ...
            case ast.Yield():
                ...
            case ast.YieldFrom():
                ...
            case ast.alias():
                ...
            case ast.arg():
                ...
            case ast.arguments():
                ...
            case ast.boolop():
                ...
            case ast.cmpop():
                ...
            case ast.comprehension():
                ...
            case ast.excepthandler():
                ...
            case ast.expr():
                ...
            case ast.expr_context():
                ...
            case ast.keyword():
                ...
            case ast.match_case():
                ...
            case ast.mod():
                ...
            case ast.operator():
                ...
            case ast.pattern():
                ...
            case ast.stmt():
                ...
            case ast.type_ignore():
                ...
            case ast.type_param():
                ...
            case ast.unaryop():
                ...
            case ast.withitem():
                ...
        raise ValueError(node.op)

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

        with ir.InsertionPoint(self.get_root_namespace()):
            signature = ir.FunctionType.get(
                inputs=[arg.type for arg in inputs],
                results=[self.py_object],
            )
            stub = func.FuncOp(name, signature)
            stub.attributes["sym_visibility"] = ir.StringAttr.get("private")
            stub.attributes["llvm.emit_c_interface"] = ir.UnitAttr.get()

        return func.CallOp([self.int], name, inputs).result

    def concrete_type(self, constraint):
        if constraint is py.PyObject:
            return self.py_object
        if constraint == ir.IntegerType[32]:
            return ir.IntegerType.get_signless(32)
        if constraint == ir.IntegerType[64]:
            return ir.IntegerType.get_signless(64)
        raise ValueError(constraint)

    def declare_capi_functions(self):
        with ir.InsertionPoint(self.get_root_namespace()):
            for op in py.Python.operations:
                print(op, flush=True)
                if name := getattr(op, "cpython_name", None):
                    print(op, name, flush=True)

                    signature = ir.FunctionType.get(
                        inputs=[
                            self.concrete_type(arg)
                            for operand in op.cpython_args
                            for arg in op.__annotations__[operand].__args__
                        ],
                        results=[
                            self.concrete_type(arg)
                            for arg in op.__annotations__["result"].__args__
                        ],
                    )

                    stub = func.FuncOp(name, signature)
                    stub.attributes["sym_visibility"] = ir.StringAttr.get("private")
                    stub.attributes["llvm.emit_c_interface"] = ir.UnitAttr.get()

    def visit_Constant(self, node):
        value = ir.StringAttr.get(value=str(node.value))
        # if type(node.value) is int:  # danger - subclasses can override builtins
        #     return py.ConstIntOp(value=value, result=self.bigint)
        return py.ConstantOp(value=value, result=self.py_object)

    def visit_For(self, node):
        # For now, I simply interpret a small choice of python builtins
        carried = self.get_carried_names(*node.body)
        iter_args = [self.env[name] for name in carried]

        match node.iter:
            case ast.Call(func=ast.Name(id="range")):
                # hand-craft the function signature? Maybe this should be done elsewhere
                args = [self.visit(arg) for arg in node.iter.args]
                if len(args) == 1:
                    args.insert(0, self.visit(ast.Constant(0)))
                if len(args) == 2:
                    args.append(self.visit(ast.Constant(1)))
                loop = scf.ForOp(*args, iter_args=iter_args)
            case _:
                raise TypeError(node.iter)

        with ir.InsertionPoint(loop.body):
            if isinstance(node.target, ast.Name):
                self.env[node.target.id] = loop.induction_variable
            for name, arg in zip(carried, loop.inner_iter_args):
                self.env[name] = arg
            for child in node.body:
                self.visit(child)
            scf.YieldOp([self.env[name] for name in carried])

        # in python, vars defined inside loops exist outside the loops too.
        self.env.update(zip(carried, loop.results))

    def visit_FunctionDef(self, node):
        signature = ir.FunctionType.get(
            inputs=[self.py_object for _ in node.args.args],
            results=[self.py_object],
            context=self.context,
        )
        func_op = func.FuncOp(node.name, signature)

        restore_env = self.env.copy()
        with ir.InsertionPoint(func_body := func_op.add_entry_block()):
            for ast_arg, mlir_arg in zip(node.args.args, func_body.arguments):
                self.env[ast_arg.arg] = mlir_arg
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
            func.ReturnOp([self.visit(node.value)])

    def visit_Tuple(self, node):
        return tuple(self.visit(element) for element in node.elts)
