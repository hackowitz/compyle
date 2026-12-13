
import ast

from mlir import ir
from mlir.dialects import func, scf

import rich

from . import dialect as pyalect


class MLIRVisitor(ast.NodeVisitor):

    env: dict[str, ir.Value]

    def __init__(self, context: ir.Context, src=None):
        self.context = context
        self.src = src
        pyalect.Int.load()
        self.i32 = ir.IntegerType.get_signless(32)
        self.i64 = ir.IntegerType.get_signless(64)
        self.bigint = pyalect.IntType.get()
        self.dtypes = {
            'int': self.bigint,
        }
        self.env = {}  # ssa variables

    def generic_visit(self, node):
        if self.src is not None:
            rich.print(
                'TODO:', ast.dump(node, indent=4),
                'source:',
                ast.get_source_segment(self.src, node),
                sep='\n',
            )
        super().generic_visit(node)

    @staticmethod
    def get_enclosing_namespace():
        op = ir.InsertionPoint.current.block.owner
        while op:
            if isinstance(op, func.FuncOp) or op.name in {"func.func", "builtin.module"}:
                return op.regions[0].blocks[0]
            op = op.parent
        raise ValueError(f"unowned op: {ir.InsertionPoint.current.block.owner.name}")

    ##% visitors %##

    def visit_Assign(self, node):
        value = self.visit(node.value)
        for target in node.targets:
            self.env[target.id] = value

    def visit_AugAssign(self, node):
        left = self.visit(node.target)
        right = self.visit(node.value)
        if left is None or right is None:
            return # TODO
        match node.op:
            case ast.Add():
                result = pyalect.AddIOp(left, right, result=self.bigint).result
            case ast.Mult():
                result = pyalect.MulIOp(left, right, result=self.bigint).result
            case _:
                raise ValueError(node.op)
        self.env[node.target.id] = result

    def visit_BinOp(self, node):
        left = self.visit(node.left)
        right = self.visit(node.right)
        if left is None or right is None:
            return # TODO
        match node.op:
            case ast.Add():
                return pyalect.AddIOp(left, right, result=self.bigint).result
            case ast.Mult():
                return pyalect.MulIOp(left, right, result=self.bigint).result
            case _:
                raise ValueError(node.op)

    def visit_Constant(self, node):
        match node:
            case ast.Constant(value=int(value)):
                return pyalect.ConstantOp(ir.StringAttr.get(str(value)), result=self.bigint)
            case _:
                raise ValueError(node)

    def visit_For(self, node):
        # For now, I simply interpret a small choice of python builtins
        target = self.visit(node.target)
        match node.iter:
            case ast.Call(func=ast.Name(id='range')):
                # hand-craft the function signature? Maybe this should be done elsewhere
                args = [self.visit(arg) for arg in node.iter.args]
                if len(args) == 1:
                    args.insert(0, self.visit(ast.Constant(0)))
                if len(args) == 2:
                    args.append(self.visit(ast.Constant(1)))
                loop = scf.ForOp(*args)
            case _:
                raise TypeError(node.iter)
        with ir.InsertionPoint(loop.body):
            for child in node.body:
                self.visit(child)
            scf.YieldOp([])

    def visit_FunctionDef(self, node):
        signature = ir.FunctionType.get(
            inputs=[
                self.dtypes[arg.annotation.id]
                for arg in node.args.args
            ],
            results=[
                self.dtypes[node.returns.id]
            ],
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
