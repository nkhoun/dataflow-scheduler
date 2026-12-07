// RUN: dataflow-scheduler-opt -pass-pipeline="builtin.module(ktdflowering-to-dfir)" %s | FileCheck %s

// A kernel passing its programs values it computed itself from its roots -- its
// arguments and loop variables -- rather than the roots themselves. Each such
// value is a symbol derived from the roots, declared where the kernel computes
// it: the arithmetic is already there, next to what it reads, so nothing is
// rebuilt. A definition is one operator over symbols and constants, so a value
// computed in several steps is a symbol per step, and a step one value shares
// with another keeps the one declaration.
//
// From a program's side, its argument is then what the kernel passed, and the
// program declares it with that symbol's id, the way it would a root's.

// CHECK-LABEL:   func.func @test(
// CHECK-SAME:      %[[A:[^:]+]]: index)
// CHECK-DAG:       %[[C3:.*]] = arith.constant 3 : index
// CHECK-DAG:       %[[C2:.*]] = arith.constant 2 : index
// CHECK-DAG:       %[[C1:.*]] = arith.constant 1 : index
// CHECK-DAG:       %[[C0:.*]] = arith.constant 0 : index
// CHECK:           symbol.create_id %[[A]] {symbol_id = -1 : si64} : index
// CHECK-NEXT:      scf.for %[[I:.*]] = %[[C0]] to %[[C3]] step %[[C1]] {
// CHECK-NEXT:        symbol.create_id %[[I]] {symbol_id = -2 : si64} : index
// `i * 2`, passed as it is...
// CHECK-NEXT:        %[[X:.*]] = arith.muli %[[I]], %[[C2]] : index
// CHECK-NEXT:        symbol.create_id %[[X]] {symbol_id = -3 : si64} : index
// ... and `a + i * 2`, which reads it, so -3 is its step and only the sum is new.
// CHECK-NEXT:        %[[Y:.*]] = arith.addi %[[A]], %[[X]] : index
// CHECK-NEXT:        symbol.create_id %[[Y]] {symbol_id = -4 : si64} : index
// CHECK-NEXT:        func.call @sched_0(%[[X]], %[[Y]]) : (index, index) -> ()
// CHECK-NEXT:      }
// CHECK-NOT:       symbol.create_id

// CHECK-LABEL:   module @sched_0 {
// CHECK-NEXT:      func.func private @sched_0(%[[PX:[^:]+]]: index, %[[PY:[^:]+]]: index) attributes {grid = [2]} {
// CHECK-DAG:       %[[C64000:.*]] = arith.constant 64000 : index
// CHECK-DAG:       %[[C64:.*]] = arith.constant 64 : index
// CHECK-DAG:       %[[DDR:.*]] = dataflow.get_unit {name = "ddr", type = "ddr"} : index
// CHECK:           symbol.create_id %[[PX]] {symbol_id = -3 : si64} : index
// CHECK-NEXT:      symbol.create_id %[[PY]] {symbol_id = -4 : si64} : index
// What the program computes over them is derived from them in turn.
// CHECK-NEXT:      %[[XB:.*]] = arith.addi %[[PX]], %[[C64000]] : index
// CHECK-NEXT:      %[[XB_WORDS:.*]] = arith.divsi %[[XB]], %[[C64]] : index
// CHECK-NEXT:      symbol.create_id %[[XB_WORDS]] {symbol_id = -5 : si64} : index
// CHECK-NEXT:      %[[Y_WORDS:.*]] = arith.divsi %[[PY]], %[[C64]] : index
// CHECK-NEXT:      symbol.create_id %[[Y_WORDS]] {symbol_id = -6 : si64} : index
// CHECK:           %[[SYM_X:.*]] = symbol.create_symbol {SymbolId = -5 : i64} : index
// CHECK-NEXT:      dataflow.get_logical_memory_view %[[DDR]], %[[SYM_X]]
// CHECK-NEXT:      %[[SYM_Y:.*]] = symbol.create_symbol {SymbolId = -6 : i64} : index
// CHECK-NEXT:      dataflow.get_logical_memory_view %[[DDR]], %[[SYM_Y]]
// CHECK-NOT:       symbol.create_id

#set = affine_set<(d0, d1, d2, d3) : (d0 >= 0, -d0 + 11 >= 0, d1 >= 0, -d1 >= 0, d2 >= 0, -d2 + 63 >= 0, d3 >= 0, -d3 + 63 >= 0)>
module {
  ktdf_arch.device @sample_device attributes {} import("../../../../Dialect/KTDFArch/sample_device.mlir")
  module {
    func.func @test(%A: index) attributes {grid = [2]} {
      %c0 = arith.constant 0 : index
      %c1 = arith.constant 1 : index
      %c2 = arith.constant 2 : index
      %c3 = arith.constant 3 : index
      scf.for %i = %c0 to %c3 step %c1 {
        %x = arith.muli %i, %c2 : index
        %y = arith.addi %A, %x : index
        func.call @sched_0(%x, %y) : (index, index) -> ()
      }
      return
    }
    func.func private @sched_0(index, index)
  }
  module @sched_0 {
    func.func private @sched_0(%x: index, %y: index) attributes {grid = [2]} {
      %0 = dataflow.get_unit {core = 0 : i32, name = "C0-MNILU", type = "MNILU"} : index
      %1 = dataflow.get_unit {core = 1 : i32, name = "C1-MNILU", type = "MNILU"} : index
      %2 = dataflow.get_unit {core = 0 : i32, name = "C0-L1LU", type = "L1LU"} : index
      %3 = dataflow.get_unit {core = 1 : i32, name = "C1-L1LU", type = "L1LU"} : index
      %4 = dataflow.get_unit {core = 0 : i32, name = "C0-SFU", type = "SFU"} : index
      %5 = dataflow.get_unit {core = 1 : i32, name = "C1-SFU", type = "SFU"} : index
      %6 = dataflow.get_unit {core = 0 : i32, name = "C0-L1SU", type = "L1SU"} : index
      %7 = dataflow.get_unit {core = 1 : i32, name = "C1-L1SU", type = "L1SU"} : index
      %c0 = arith.constant 0 : index
      %c1 = arith.constant 1 : index
      %c2 = arith.constant 2 : index
      %c3 = arith.constant 3 : index
      %c4 = arith.constant 4 : index
      %c6 = arith.constant 6 : index
      %c12 = arith.constant 12 : index
      %c64 = arith.constant 64 : index
      %c128 = arith.constant 128 : index
      %c4096 = arith.constant 4096 : index
      %c64000 = arith.constant 64000 : index
      %tile = ktdp.get_compute_tile_id : index
      %m_mnilu = uniform.def_immutable_mapping([%c0 -> %0], [%c1 -> %1]) : index
      %mnilu = uniform.query_map(map:%m_mnilu, key:%tile) : index
      %m_l1lu = uniform.def_immutable_mapping([%c0 -> %2], [%c1 -> %3]) : index
      %l1lu = uniform.query_map(map:%m_l1lu, key:%tile) : index
      %m_sfu = uniform.def_immutable_mapping([%c0 -> %4], [%c1 -> %5]) : index
      %sfu = uniform.query_map(map:%m_sfu, key:%tile) : index
      %m_l1su = uniform.def_immutable_mapping([%c0 -> %6], [%c1 -> %7]) : index
      %l1su = uniform.query_map(map:%m_l1su, key:%tile) : index
      %xb = arith.addi %x, %c64000 : index
      %v0 = ktdp.construct_memory_view %xb, sizes: [12, 1, 64, 64], strides: [4096, 4096, 64, 1] {coordinate_set = #set, memory_space = #ktdp.memory_space<global>} : memref<12x1x64x64xf16>
      %msc0 = memref.memory_space_cast %v0 : memref<12x1x64x64xf16> to memref<12x1x64x64xf16, "DDR">
      %rc0 = memref.reinterpret_cast %msc0 to offset: [%c0], sizes: [12, 1, 64, 64], strides: [4096, 4096, 64, 1] : memref<12x1x64x64xf16, "DDR"> to memref<12x1x64x64xf16, strided<[4096, 4096, 64, 1], offset: ?>, "DDR">
      %v1 = ktdp.construct_memory_view %y, sizes: [12, 1, 64, 64], strides: [4096, 4096, 64, 1] {coordinate_set = #set, memory_space = #ktdp.memory_space<global>} : memref<12x1x64x64xf16>
      %msc1 = memref.memory_space_cast %v1 : memref<12x1x64x64xf16> to memref<12x1x64x64xf16, "DDR">
      %rc1 = memref.reinterpret_cast %msc1 to offset: [%c0], sizes: [12, 1, 64, 64], strides: [4096, 4096, 64, 1] : memref<12x1x64x64xf16, "DDR"> to memref<12x1x64x64xf16, strided<[4096, 4096, 64, 1], offset: ?>, "DDR">
      ktdf_lowering.execute_on %mnilu, %l1lu, %sfu, %l1su {
        %l1 = builtin.unrealized_conversion_cast %c128 : index to memref<12x1x64x64xf16, "L1">
        ktdf_lowering.execute_on %mnilu {
          scf.for %r = %c0 to %c12 step %c1 {
            scf.for %s = %c0 to %c64 step %c1 {
              ktdf.data_transfer from %rc0[%r, %c0, %s, %c0] size [1, 1, 1, 64] to %l1[%c0, %c0, %c0, %c0] size [1, 1, 1, 64] {dataflow_scheduler.access_granularity = 64 : i64} : memref<12x1x64x64xf16, strided<[4096, 4096, 64, 1], offset: ?>, "DDR">, memref<12x1x64x64xf16, "L1">
              ktdf.data_transfer from %rc1[%r, %c0, %s, %c0] size [1, 1, 1, 64] to %l1[%c0, %c0, %c0, %c0] size [1, 1, 1, 64] {dataflow_scheduler.access_granularity = 64 : i64} : memref<12x1x64x64xf16, strided<[4096, 4096, 64, 1], offset: ?>, "DDR">, memref<12x1x64x64xf16, "L1">
            } {loop_type = #ktdf.loop_type<parallel_loop>}
          } {loop_type = #ktdf.loop_type<parallel_loop>}
          memref.dealloc %l1 : memref<12x1x64x64xf16, "L1">
        }
      }
      return
    }
  }
}

