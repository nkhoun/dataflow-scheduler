// RUN: dataflow-scheduler-opt -pass-pipeline="builtin.module(ktdflowering-to-dfir)" %s | FileCheck %s

// A re-run. An earlier run scheduled @old and declared the symbols it reads:
// the kernel's first argument is -1 and a value computed from it is -2, and
// @old holds a symbol -7. The caller has since reduced @old to what it runs and
// added a new program, @sched_0, read through the kernel's second argument.
//
// The ids already in use are taken. The old argument keeps -1 and is not
// declared again: @old reads it by that id. New ids start below the lowest id
// anywhere in the module, -7, so the new argument is -8 and what is derived
// from it -9 and -10. @old is left as it is.

// The whole orchestration module: every symbol declaration and every call.
// CHECK:           ktdf_arch.device @sample_device
// CHECK-NEXT:      module {
// CHECK-NEXT:        func.func @test(%[[OLD:.*]]: index, %[[NEW:.*]]: index) attributes {grid = [2]} {
// CHECK-NEXT:          %[[C64:.*]] = arith.constant 64 : index
// CHECK-NEXT:          symbol.create_id %[[NEW]] {symbol_id = -8 : si64} : index
// CHECK-NEXT:          symbol.create_id %[[OLD]] {symbol_id = -1 : si64} : index
// CHECK-NEXT:          %[[OLD_WORDS:.*]] = arith.divsi %[[OLD]], %[[C64]] : index
// CHECK-NEXT:          symbol.create_id %[[OLD_WORDS]] {symbol_id = -2 : si64} : index
// CHECK-NEXT:          %{{.*}} = call @old(%[[OLD]]) : (index) -> index
// CHECK-NEXT:          call @sched_0(%[[NEW]]) : (index) -> ()
// CHECK-NEXT:          return
// CHECK-NEXT:        }
// CHECK-NEXT:        func.func private @old(index) -> index
// CHECK-NEXT:        func.func private @sched_0(index)
// CHECK-NEXT:      }

// CHECK-LABEL:   module @old {
// CHECK-NEXT:      func.func @old(%[[ARG:.*]]: index) -> index {
// CHECK-NEXT:        symbol.create_id %[[ARG]] {symbol_id = -1 : si64} : index
// CHECK-NEXT:        symbol.create_symbol {SymbolId = -7 : i64} : index
// CHECK-NEXT:        return

// CHECK-LABEL:   func.func private @sched_0(
// CHECK:           symbol.create_id %arg0 {symbol_id = -8 : si64} : index
// CHECK-NEXT:      %[[WORDS_0:.*]] = arith.divsi %arg0, %{{.*}} : index
// CHECK-NEXT:      symbol.create_id %[[WORDS_0]] {symbol_id = -9 : si64} : index
// CHECK:           symbol.create_id %{{.*}} {symbol_id = -10 : si64} : index
// CHECK:           symbol.create_symbol {SymbolId = -9 : i64} : index
// CHECK-NEXT:      symbol.create_symbol {SymbolId = -10 : i64} : index

#set = affine_set<(d0, d1, d2, d3) : (d0 >= 0, -d0 + 11 >= 0, d1 >= 0, -d1 >= 0, d2 >= 0, -d2 + 63 >= 0, d3 >= 0, -d3 + 63 >= 0)>
module {
  ktdf_arch.device @sample_device attributes {} import("../../../../Dialect/KTDFArch/sample_device.mlir")
  module {
    func.func @test(%old_base: index, %base_0: index) attributes {grid = [2]} {
      symbol.create_id %old_base {symbol_id = -1 : si64} : index
      %c64 = arith.constant 64 : index
      %old_words = arith.divsi %old_base, %c64 : index
      symbol.create_id %old_words {symbol_id = -2 : si64} : index
      %r = call @old(%old_base) : (index) -> index
      call @sched_0(%base_0) : (index) -> ()
      return
    }
    func.func private @old(index) -> index
    func.func private @sched_0(index)
  }
  module @old {
    func.func @old(%arg0: index) -> index {
      symbol.create_id %arg0 {symbol_id = -1 : si64} : index
      %s = symbol.create_symbol {SymbolId = -7 : i64} : index
      return %s : index
    }
  }
  module @sched_0 {
    func.func private @sched_0(%base: index) attributes {grid = [2]} {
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
      %c12 = arith.constant 12 : index
      %c64 = arith.constant 64 : index
      %c128 = arith.constant 128 : index
      %c24576 = arith.constant 24576 : index
      %tile = ktdp.get_compute_tile_id : index
      %m_mnilu = uniform.def_immutable_mapping([%c0 -> %0], [%c1 -> %1]) : index
      %mnilu = uniform.query_map(map:%m_mnilu, key:%tile) : index
      %m_l1lu = uniform.def_immutable_mapping([%c0 -> %2], [%c1 -> %3]) : index
      %l1lu = uniform.query_map(map:%m_l1lu, key:%tile) : index
      %m_sfu = uniform.def_immutable_mapping([%c0 -> %4], [%c1 -> %5]) : index
      %sfu = uniform.query_map(map:%m_sfu, key:%tile) : index
      %m_l1su = uniform.def_immutable_mapping([%c0 -> %6], [%c1 -> %7]) : index
      %l1su = uniform.query_map(map:%m_l1su, key:%tile) : index
      // Each core's share of the tensor, from the grid element it runs as.
      %shift = arith.muli %tile, %c24576 : index
      %shifted = arith.addi %base, %shift : index
      %10 = ktdp.construct_memory_view %shifted, sizes: [12, 1, 64, 64], strides: [4096, 4096, 64, 1] {coordinate_set = #set, memory_space = #ktdp.memory_space<global>} : memref<12x1x64x64xf16>
      %msc = memref.memory_space_cast %10 : memref<12x1x64x64xf16> to memref<12x1x64x64xf16, "DDR">
      %rc = memref.reinterpret_cast %msc to offset: [0], sizes: [12, 1, 64, 64], strides: [4096, 4096, 64, 1] : memref<12x1x64x64xf16, "DDR"> to memref<12x1x64x64xf16, strided<[4096, 4096, 64, 1]>, "DDR">
      %cast = memref.cast %rc : memref<12x1x64x64xf16, strided<[4096, 4096, 64, 1]>, "DDR"> to memref<12x1x64x64xf16, strided<[4096, 4096, 64, 1], offset: ?>, "DDR">
      ktdf_lowering.execute_on %mnilu, %l1lu, %sfu, %l1su {
        %l1 = builtin.unrealized_conversion_cast %c128 : index to memref<12x1x64x64xf16, "L1">
        ktdf_lowering.execute_on %mnilu {
          scf.for %arg1 = %c0 to %c12 step %c1 {
            scf.for %arg2 = %c0 to %c64 step %c1 {
              ktdf.data_transfer from %cast[%arg1, %c0, %arg2, %c0] size [1, 1, 1, 64] to %l1[%c0, %c0, %c0, %c0] size [1, 1, 1, 64] {dataflow_scheduler.access_granularity = 64 : i64} : memref<12x1x64x64xf16, strided<[4096, 4096, 64, 1], offset: ?>, "DDR">, memref<12x1x64x64xf16, "L1">
            } {loop_type = #ktdf.loop_type<parallel_loop>}
          } {loop_type = #ktdf.loop_type<parallel_loop>}
          memref.dealloc %l1 : memref<12x1x64x64xf16, "L1">
        }
      }
      return
    }
  }
}
