import ast
import warnings

from mlir import ir
from mlir.dialects import arith, func, llvm, scf

import rich

from .dialect import Python, PyObject


class MLIRVisitor(ast.NodeVisitor):

    env: dict[str, ir.Value]

    def __init__(self, context: ir.Context, func=None):
        self.context = context
        self.func = func
        Python.load()  # use python MLIR dialext
        self.dtypes = {
            "int": ir.IntegerType.get_signless(64),
            "py_object": PyObject.get(),
            "pointer": llvm.PointerType.get(),
        }
        self.env = {}  # ssa variables
        self.callees = {}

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

    def visit_AugAssign(self, node):
        left = self.env[node.target.id]  # not visit, which won't read an `ast.Store()``
        right = self.visit(node.value)
        if left is None or right is None:
            return  # TODO
        match node.op:
            case ast.Add():
                result = arith.AddIOp(left, right, results=[self.dtypes["int"]]).result
            case ast.Mult():
                result = arith.MulIOp(left, right, results=[self.dtypes["int"]]).result
            case ast.RShift():
                result = arith.ShLIOp(left, right, results=[self.dtypes["int"]]).result
            case ast.BitXor():
                result = arith.XOrIOp(left, right, results=[self.dtypes["int"]]).result
            case _:
                raise ValueError(node.op)
        self.env[node.target.id] = result

    def visit_BinOp(self, node):
        left = self.visit(node.left)
        right = self.visit(node.right)
        if left is None or right is None:
            return  # TODO
        match node.op:
            case ast.Add():
                return arith.AddIOp(left, right, results=[self.dtypes["int"]]).result
            case ast.Mult():
                return arith.MulIOp(left, right, results=[self.dtypes["int"]]).result
            case ast.LShift():
                return arith.ShLIOp(left, right, results=[self.dtypes["int"]]).result
            case ast.RShift():
                return arith.ShRUIOp(left, right, results=[self.dtypes["int"]]).result
            case ast.BitXor():
                return arith.XOrIOp(left, right, results=[self.dtypes["int"]]).result
            case ast.BitAnd():
                return arith.AndIOp(left, right, results=[self.dtypes["int"]]).result
            case _:
                raise ValueError(node.op)

    def visit_Call(self, node):
        """We need to look up the actual callee and somehow inject it into the MLIR."""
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
                # results=[self.dtypes["py_object"]],
                results=[self.dtypes["int"]],
            )
            stub = func.FuncOp(name, signature)
            stub.attributes["sym_visibility"] = ir.StringAttr.get("private")
            stub.attributes["llvm.emit_c_interface"] = ir.UnitAttr.get()

        return func.CallOp([self.dtypes["int"]], name, inputs).result

    def visit_Constant(self, node):
        match node:
            case ast.Constant(value=int(value)):
                return arith.ConstantOp(value=value, result=self.dtypes["int"])
            case _:
                raise ValueError(node)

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
            inputs=[self.dtypes[arg.annotation.id] for arg in node.args.args],
            results=[self.dtypes[node.returns.id]],
            context=self.context,
        )
        func_op = func.FuncOp(node.name, signature)
        # func_op.attributes["llvm.emit_c_interface"] = ir.UnitAttr.get()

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
