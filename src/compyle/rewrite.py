import ast

from mlir import ir
from mlir.dialects import arith, func, llvm, builtin, scf
from mlir.rewrite import (
    RewritePatternSet,
    TypeConverter,
    ConversionTarget,
    ConversionConfig,
    RewritePatternSet,
    apply_patterns_and_fold_greedily,
    apply_partial_conversion,
)

from . import dialect as py, util

I64_MIN = -(1 << 63)
I64_MAX = (1 << 63) - 1


def defining_op(value):
    """Return the producing OpView, or None for a block argument."""
    if isinstance(value, ir.BlockArgument):
        return None
    return value.owner.opview


def lower_magic_to_func(op, adaptor, converter, rewriter) -> bool:
    """python.AddOp(%a, %b) becomes func.call @PyNumber_Add(%a, %b)"""
    match op:
        case py.Python.Operation(cpython_name=name):
            with rewriter.ip:
                util.declare_capi_function(op)
                # print("lower_magic_to_func", flush=True)
                # print("    from:", op, flush=True)
                call = func.CallOp(
                    [
                        converter.convert_type(result.type)
                        for result in op.operation.results
                    ],
                    name,
                    list(adaptor.operands),
                    loc=op.location,
                )
                # print("      to:", call, flush=True)
                pyobject = builtin.UnrealizedConversionCastOp(
                    list(op.results.types),
                    list(call.results),
                    loc=op.location,
                )
                # print("    then cast:", pyobject)
                rewriter.replace_op(op, pyobject)
            return False  # rewrite succeeded
    return True  # no rewrite


def convert_py_magics_to_func(module_op, pass_):
    pointer = llvm.PointerType.get()
    py_object = py.PyObject.get()

    # local function closure ensures python objects are not garbage collected during C calls
    def pyobject_to_pointer(t: py.PyObject) -> llvm.PointerType:
        return pointer if t == py_object else t

    # explicitly allow py_object to be lowered 1:1 to an LLVM pointer
    converter = TypeConverter()
    converter.add_conversion(pyobject_to_pointer)

    patterns = RewritePatternSet()
    for op in py.Python.operations:
        patterns.add_conversion(op, lower_magic_to_func, converter)

    target = ConversionTarget()
    for op in py.Python.operations:
        target.add_illegal_op(op)

    config = ConversionConfig()
    config.build_materializations = False

    apply_partial_conversion(module_op, target, patterns.freeze(), config)


def lower_py_constant(op, rewriter):
    """Lower an i64-range Python integer literal to PyLong_FromLongLong."""
    try:
        text = ir.StringAttr(op.value).value
        value = ast.literal_eval(text)
    except ValueError, TypeError:
        return True  # Not a supported integer literal.

    if not I64_MIN <= value <= I64_MAX:
        return True  # Needs arbitrary-precision construction.

    i64 = ir.IntegerType.get_signless(64)

    with rewriter.ip:
        number = arith.ConstantOp(
            value=ir.IntegerAttr.get(i64, value), result=i64, loc=op.location
        )
        util.declare_capi_function(py.FromLongLongOp)
        call = func.CallOp(
            [llvm.PointerType.get()],
            "PyLong_FromLongLong",
            [number.result],
            loc=op.location,
        )
        pyobject = builtin.UnrealizedConversionCastOp(
            list(op.results.types),
            list(call.results),
            loc=op.location,
        )
        # FIXME: and then figure out how to play nice with GC
    rewriter.replace_op(op, pyobject)
    return None  # Rewrite succeeded.


def convert_py_constant_to_arith(module_op, pass_):
    patterns = RewritePatternSet()
    patterns.add(py.ConstantOp, lower_py_constant)
    apply_patterns_and_fold_greedily(module_op, patterns.freeze())


def convert_py_object_to_llvm(module_op, pass_):

    pointer = llvm.PointerType.get()
    py_object = py.PyObject.get()

    # local function closure ensures python objects are not garbage collected during C calls
    def pyobject_to_pointer(t: py.PyObject) -> llvm.PointerType:
        return pointer if t == py_object else t

    # explicitly allow py_object to be lowered 1:1 to an LLVM pointer
    converter = TypeConverter()
    converter.add_conversion(pyobject_to_pointer)

    # TODO: I'm still not exactly sure what happens here
    patterns = RewritePatternSet()
    patterns.add_conversion(
        py.Python.Operation, replace_pyobjects_with_pointers, converter
    )

    target = ConversionTarget()
    target.add_illegal_op(py.Python.Operation)  # does this include all subclasses?

    config = ConversionConfig()
    config.build_materializations = False

    apply_partial_conversion(module_op, target, patterns.freeze(), config)


def replace_pyobjects_with_pointers(op, adaptor, converter, rewriter) -> bool:
    """The callable to use for matching and rewriting, which takes an operation,
    its adaptor, the type converter and a pattern rewriter.

    The match is considered successful iff the callable returns a falsy value.
    """

    operands = list(adaptor.operands)
    result_types = [
        converter.convert_type(result.type) for result in op.operation.results
    ]
    if any(t is None for t in result_types):
        return True  # Conversion failed; no rewrite performed.

    if isinstance(op, py.Python.Operation):
        with rewriter.ip:
            return False  # TODO: replace instance attributes from PyObject to llvm.PointerType
            # Can I change it inpace or do I have to rewriter.replace(..., op, new)?
            # DO I have to change the class type hints to allow either type?
    return True  # no rewrite


def lower_py_for(op, rewriter):
    """
    "py.for"(%4, %2, %1) ({
    ^bb0(%arg1: !py.object, %arg2: !py.object, %arg3: !py.object):
      %6 = "py.add"(%1, %2) : (!py.object, !py.object) -> !py.object
      "py.cf_yield"(%6, %2) {operandSegmentSizes = array<i32: 2>} : (!py.object, !py.object) -> ()
    }) {operandSegmentSizes = array<i32: 1, 2>} : (!py.object, !py.object, !py.object) -> ()
    """
    print("py.for->scf:", flush=True)
    carried_types = [carried.type for carried in op.carried]
    result_types = [
        *carried_types,
        op.body.blocks[0].arguments[0].type,  # PyObject loop variable
    ]

    with rewriter.ip:
        # PyAPI_FUNC(PyObject *) PyObject_GetIter(PyObject *);
        iterator = py.GetIterOp(
            op.iterable, result=py.PyObject.get(), loc=op.location
        ).result
        loop = scf.WhileOp(
            results_=result_types,
            inits=list(op.carried),
            loc=op.location,
        )

    # The loop condition gets the next iterator element and breaks on nullptr
    before = loop.before.blocks.append(*carried_types)
    with ir.InsertionPoint(before):
        loop_value = py.NextOp(iterator, result=py.PyObject.get(), loc=op.location)
        ok = py.IsNotNULLOp(loop_value.result, result=ir.IntegerType.get(1))
        scf.ConditionOp(ok.result, [*before.arguments, loop_value], loc=op.location)

    after = loop.after.blocks.append(*result_types)
    with ir.InsertionPoint(after):
        clone_with_ssa_mapping(op, after)
    rewriter.replace_op(op, list(loop.results)[:-1])


def clone_with_ssa_mapping(for_op, block):
    old_body = for_op.body.blocks[0]
    old_ops = list(old_body.operations)

    if not old_ops:
        return

    body_ops = [view.operation for view in old_ops[:-1]]

    old_args = list(old_body.arguments)
    new_args = list(block.arguments)

    if len(old_args) != len(new_args):
        raise ValueError("py.for and scf.while body argument counts differ")

    # [*items, *carried] -> [*carried, *items]
    nitems = 1  # iterators yield a single pyobject (even if it's a tuple)
    value_map = {
        **dict(zip(old_args[:nitems], new_args[-nitems:])),
        **dict(zip(old_args[nitems:], new_args[:-nitems])),
    }

    with ir.InsertionPoint(block):
        for old_op in body_ops:
            new_op = old_op.clone()
            for i, operand in enumerate(list(new_op.operands)):
                new_op.operands[i] = value_map.get(operand, operand)
            value_map.update(zip(old_op.results, new_op.results))

        old_yield = old_ops[-1].operation
        # if not isinstance(old_yield, py.YieldControlOp):
        #     raise ValueError("py.for body must end in py.yield")

        # Map the values that py.yield passed to the next iteration.
        scf.YieldOp([value_map.get(value, value) for value in old_yield.operands])


def convert_py_for_to_scf(module_op, pass_):
    patterns = RewritePatternSet()
    patterns.add(py.ForOp, lower_py_for)
    apply_patterns_and_fold_greedily(module_op, patterns.freeze())
