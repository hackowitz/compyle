module {
  llvm.func @fib(%arg0: i64) -> i64 {
    %0 = llvm.mlir.constant(0 : i64) : i64
    %1 = llvm.mlir.constant(1 : i64) : i64
    llvm.br ^bb1(%1, %0, %1 : i64, i64, i64)
  ^bb1(%2: i64, %3: i64, %4: i64):  // 2 preds: ^bb0, ^bb2
    %5 = llvm.icmp "slt" %2, %arg0 : i64
    llvm.cond_br %5, ^bb2, ^bb3
  ^bb2:  // pred: ^bb1
    %6 = llvm.add %4, %3 : i64
    %7 = llvm.add %2, %1 overflow<nsw> : i64
    llvm.br ^bb1(%7, %4, %6 : i64, i64, i64)
  ^bb3:  // pred: ^bb1
    llvm.return %4 : i64
  }
}
