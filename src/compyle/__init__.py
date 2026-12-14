import ast

from mlir import ir
from mlir.dialects import arith, func, llvm, scf

import rich

from .dialect import Python, PyObject

class MLIRVisitor(ast.NodeVisitor):

    env: dict[str, ir.Value]

    def __init__(self, context: ir.Context, src=None):
        self.context = context
        Python.load()  # use python MLIR dialext
        self.dtypes = {
            "int": ir.IntegerType.get_signless(64),
            "py_object": PyObject.get(),
            "pointer": llvm.PointerType.get(),
        }
        self.env = {}  # ssa variables

    def generic_visit(self, node):
        rich.print(f"TODO: {ast.dump(node, indent=4)}")
        super().generic_visit(node)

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
        return (
            set(
                target.id
                for node in nodes
                for child in ast.walk(node)
                if isinstance(child, ast.Assign)
                for target in child.targets
            )
            | set(
                child.target.id
                for node in nodes
                for child in ast.walk(node)
                if isinstance(child, ast.AugAssign)
            )
        ) & set(
            self.env
        )  # only include vars defined outside loop

    ##% visitors %##

    def visit_AnnAssign(self, node):
        if node.value is not None:
            self.env[target.id] = value
        # TODOL what about type hints?

    def visit_Assign(self, node):
        value = self.visit(node.value)
        for target in node.targets:
            self.env[target.id] = value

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
            case _:
                raise ValueError(node.op)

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

        self._mlir_ciface(node)

    def _mlir_ciface(self, node):
        """_mlir_ciface_{name} wrapper for python ctypes"""
        signature = ir.FunctionType.get(
            inputs=[self.dtypes["pointer"]] * (len(node.args.args) + 1),
            results=[],
            context=self.context,
        )
        func_op = func.FuncOp(f"_mlir_ciface_{node.name}", signature)
        args = {}
        with ir.InsertionPoint(func_body := func_op.add_entry_block()):
            result = func.CallOp(
                [self.dtypes[node.returns.id]],
                node.name,
                [
                    llvm.LoadOp(self.dtypes[arg.annotation.id], pointer)
                    for arg, pointer in zip(node.args.args, func_body.arguments)
                ],
            )
            # last arg was a pointer to the return value
            llvm.StoreOp(result, func_body.arguments[-1])
            func.ReturnOp([])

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
