// RUN: dataflow-scheduler-opt --ktir-legality-check -split-input-file -verify-diagnostics %s | FileCheck %s

// A re-run: the orchestration module, the unnamed child of the top-level
// module, is not KTIR and is not checked. A loop with iter_args in it passes,
// and the IR is left exactly as it was.

// CHECK-LABEL: {{^}}module {
// CHECK-NEXT:    module {
// CHECK-NEXT:      func.func @kernel(%[[ARG:.*]]: index) {
// CHECK-NEXT:        %[[C0:.*]] = arith.constant 0 : index
// CHECK-NEXT:        %[[C4:.*]] = arith.constant 4 : index
// CHECK-NEXT:        %[[C1:.*]] = arith.constant 1 : index
// CHECK-NEXT:        %{{.*}} = scf.for %{{.*}} = %[[C0]] to %[[C4]] step %[[C1]] iter_args(%[[ACC:.*]] = %[[ARG]]) -> (index) {
// CHECK-NEXT:          func.call @prog(%[[ACC]]) : (index) -> ()
// CHECK-NEXT:          %[[NEXT:.*]] = arith.addi %[[ACC]], %[[C1]] : index
// CHECK-NEXT:          scf.yield %[[NEXT]] : index
// CHECK-NEXT:        }
// CHECK-NEXT:        return
// CHECK-NEXT:      }
// CHECK-NEXT:      func.func private @prog(index)
// CHECK-NEXT:    }
// CHECK-NEXT:    module @prog {
// CHECK-NEXT:      func.func @prog(%{{.*}}: index) {
// CHECK-NEXT:        return
// CHECK-NEXT:      }
// CHECK-NEXT:    }
// CHECK-NEXT:  {{^}}}
module {
  module {
    func.func @kernel(%arg0: index) {
      %c0 = arith.constant 0 : index
      %c4 = arith.constant 4 : index
      %c1 = arith.constant 1 : index
      %r = scf.for %i = %c0 to %c4 step %c1 iter_args(%acc = %arg0) -> index {
        func.call @prog(%acc) : (index) -> ()
        %next = arith.addi %acc, %c1 : index
        scf.yield %next : index
      }
      return
    }
    func.func private @prog(index)
  }
  module @prog {
    func.func @prog(%a: index) {
      return
    }
  }
}

// -----

// A program module next to the orchestration module is still checked: it is
// where a new kernel is.

module {
  module {
    func.func @kernel(%arg0: tensor<4xf16>) {
      func.call @prog(%arg0) : (tensor<4xf16>) -> ()
      return
    }
    func.func private @prog(tensor<4xf16>)
  }
  module @prog {
    func.func @prog(%arg0: tensor<4xf16>) {
      %c0 = arith.constant 0 : index
      %c4 = arith.constant 4 : index
      %c1 = arith.constant 1 : index
      // expected-error @+1 {{V1 does not support scf.for with loop-carried arguments (iter_args)}}
      %r = scf.for %i = %c0 to %c4 step %c1 iter_args(%acc = %arg0) -> tensor<4xf16> {
        scf.yield %acc : tensor<4xf16>
      }
      return
    }
  }
}

// -----

// Only a direct child of the top-level module is the orchestration module. An
// unnamed module nested deeper is checked.

module {
  module @prog {
    module {
      func.func @inner() {
        // expected-error @+1 {{V1 does not support scf.while loops}}
        scf.while : () -> () {
          %false = arith.constant false
          scf.condition(%false)
        } do {
          scf.yield
        }
        return
      }
    }
  }
}
