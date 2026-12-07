// RUN: dataflow-scheduler-opt -pass-pipeline="builtin.module(ktdflowering-to-dfir)" -allow-unregistered-dialect %s | FileCheck %s

// Tests verifying double-buffering mode dispatch:
//   BufferFirst (L1LU) — subi placed at yield; iter_arg init = offset_0 (128)
//   BufferLast  (MNILU) — subi placed at loop-body top; iter_arg init = offset_1 (98432)

// CHECK-LABEL: func.func private @mode_a
// CHECK:         %[[C98560_A:.*]] = arith.constant 98560 : index
// CHECK:         %[[C128_A:.*]] = arith.constant 128 : index
// CHECK:         dataflow.program_unit iter_arg : {{.*}} -> ({{.*}}) : {
// Mode A: outer iter_arg initialized to offset_0 (128).
// CHECK:           scf.for {{.*}} iter_args(%[[OUTER_A:.*]] = %[[C128_A]]) -> (index)
// Mode A: inner iter_arg cascaded from outer iter_arg.
// CHECK:             scf.for {{.*}} iter_args(%[[INNER_A:.*]] = %[[OUTER_A]]) -> (index)
// Mode A: get_logical_memory_view uses the iter_arg directly.
// CHECK:               %[[VIEW_A:.*]] = dataflow.get_logical_memory_view {{.*}}, %[[INNER_A]] {{.*}}
// Mode A: the transfer out of the selected buffer reads the view.
// CHECK:               agen.vector_load %[[VIEW_A]]
// CHECK:               dataflow.send
// Mode A: subi uses the precomputed constant (not an addi).
// CHECK-NEXT:          %[[SUBI_A:.*]] = arith.subi %[[C98560_A]], %[[INNER_A]] : index
// CHECK-NEXT:          scf.yield %[[SUBI_A]] : index

// CHECK-LABEL: func.func private @mode_b
// CHECK:         %[[C98560_B:.*]] = arith.constant 98560 : index
// CHECK:         %[[C98432_B:.*]] = arith.constant 98432 : index
// CHECK:         dataflow.program_unit iter_arg : {{.*}} -> ({{.*}}) : {
// Mode B: outer iter_arg initialized to offset_1 (98432).
// CHECK:           scf.for {{.*}} iter_args(%[[OUTER_B:.*]] = %[[C98432_B]]) -> (index)
// Mode B: inner iter_arg cascaded from outer iter_arg.
// CHECK:             scf.for {{.*}} iter_args(%[[INNER_B:.*]] = %[[OUTER_B]]) -> (index)
// Mode B: subi is the FIRST op in the inner loop body (loop-body top).
// CHECK-NEXT:          %[[SUBI_B:.*]] = arith.subi %[[C98560_B]], %[[INNER_B]] : index
// Mode B: get_logical_memory_view uses the subi result (not the iter_arg).
// CHECK-NEXT:          %[[VIEW_B:.*]] = dataflow.get_logical_memory_view {{.*}}, %[[SUBI_B]] {{.*}}
// Mode B: the transfer into the selected buffer writes the view.
// CHECK:               agen.composite_load_and_store src:{{.*}} dst:%[[VIEW_B]]
// Mode B: yield carries the subi result.
// CHECK:               scf.yield %[[SUBI_B]] : index

#set_ddr = affine_set<(d0, d1, d2, d3) : (d0 >= 0, -d0 + 11 >= 0, d1 == 0, d2 >= 0, -d2 + 63 >= 0, d3 >= 0, -d3 + 63 >= 0)>

module {
  ktdf_arch.device @sample_device attributes {} import("../../../../Dialect/KTDFArch/sample_device.mlir")
  // Mode A: L1LU uses BufferFirst — subi at yield (end of loop body),
  // iter_arg initialized to offset_0 (the smaller offset, 128). The L1LU
  // reads the selected buffer into a FIFO to the SFU.
  func.func private @mode_a() attributes {grid = [2]} {
    %0 = dataflow.get_unit {core = 0 : i32, name = "C0-L1LU", type = "L1LU"} : index
    %1 = dataflow.get_unit {core = 1 : i32, name = "C1-L1LU", type = "L1LU"} : index
    %2 = dataflow.get_unit {core = 0 : i32, name = "C0-SFU", type = "SFU"} : index
    %3 = dataflow.get_unit {core = 1 : i32, name = "C1-SFU", type = "SFU"} : index
    %c128 = arith.constant 128 : index
    %c98432 = arith.constant 98432 : index
    %c0 = arith.constant 0 : index
    %c1 = arith.constant 1 : index
    %c12 = arith.constant 12 : index
    %c64 = arith.constant 64 : index
    %tile = ktdp.get_compute_tile_id : index
    %m_lu = uniform.def_immutable_mapping([%c0 -> %0], [%c1 -> %1]) : index
    %lu = uniform.query_map(map:%m_lu, key:%tile) : index
    %m_sfu = uniform.def_immutable_mapping([%c0 -> %2], [%c1 -> %3]) : index
    %sfu = uniform.query_map(map:%m_sfu, key:%tile) : index
    ktdf_lowering.execute_on %lu, %sfu {
      %view0 = builtin.unrealized_conversion_cast %c128 : index to memref<12x1x64x64xf16, "L1">
      %view1 = builtin.unrealized_conversion_cast %c98432 : index to memref<12x1x64x64xf16, "L1">
      %fifo = ktdf.fifo.allocate() -> !ktdf.fifo.slot<"L1LU" -> "SFU", 64xf16>
      ktdf_lowering.execute_on %lu {
        scf.for %i = %c0 to %c12 step %c1 {
          scf.for %j = %c0 to %c64 step %c1 {
            %phase = ktdf.buffer_phase(%i, %j) {num_phases = 2 : i64} : index
            %sel = ktdf.select_memref %phase[%view0, %view1] : memref<12x1x64x64xf16, "L1">
            ktdf.data_transfer from %sel[%i, %c0, %j, %c0] size [1, 1, 1, 64] to %fifo size [64] : memref<12x1x64x64xf16, "L1">, !ktdf.fifo.slot<"L1LU" -> "SFU", 64xf16>
          } {loop_type = #ktdf.loop_type<parallel_loop>}
        } {loop_type = #ktdf.loop_type<parallel_loop>}
      }
    }
    return
  }

  // Mode B: MNILU uses BufferLast — subi at loop-body top (first op),
  // iter_arg initialized to offset_1 (the larger offset, 98432). The MNILU
  // writes the selected buffer from DDR.
  func.func private @mode_b() attributes {grid = [2]} {
    %0 = dataflow.get_unit {core = 0 : i32, name = "C0-MNILU", type = "MNILU"} : index
    %1 = dataflow.get_unit {core = 1 : i32, name = "C1-MNILU", type = "MNILU"} : index
    %c128 = arith.constant 128 : index
    %c98432 = arith.constant 98432 : index
    %c0 = arith.constant 0 : index
    %c1 = arith.constant 1 : index
    %c12 = arith.constant 12 : index
    %c64 = arith.constant 64 : index
    %c1024 = arith.constant 1024 : index
    %tile = ktdp.get_compute_tile_id : index
    %m_li = uniform.def_immutable_mapping([%c0 -> %0], [%c1 -> %1]) : index
    %li = uniform.query_map(map:%m_li, key:%tile) : index
    %src = ktdp.construct_memory_view %c1024, sizes: [12, 1, 64, 64], strides: [4096, 4096, 64, 1] {coordinate_set = #set_ddr, memory_space = #ktdp.memory_space<global>} : memref<12x1x64x64xf16>
    %src_ddr = memref.memory_space_cast %src : memref<12x1x64x64xf16> to memref<12x1x64x64xf16, "DDR">
    ktdf_lowering.execute_on %li {
      %view0 = builtin.unrealized_conversion_cast %c128 : index to memref<12x1x64x64xf16, "L1">
      %view1 = builtin.unrealized_conversion_cast %c98432 : index to memref<12x1x64x64xf16, "L1">
      ktdf_lowering.execute_on %li {
        scf.for %i = %c0 to %c12 step %c1 {
          scf.for %j = %c0 to %c64 step %c1 {
            %phase = ktdf.buffer_phase(%i, %j) {num_phases = 2 : i64} : index
            %sel = ktdf.select_memref %phase[%view0, %view1] : memref<12x1x64x64xf16, "L1">
            ktdf.data_transfer from %src_ddr[%i, %c0, %j, %c0] size [1, 1, 1, 64] to %sel[%i, %c0, %j, %c0] size [1, 1, 1, 64] {dataflow_scheduler.access_granularity = 64 : i64} : memref<12x1x64x64xf16, "DDR">, memref<12x1x64x64xf16, "L1">
          } {loop_type = #ktdf.loop_type<parallel_loop>}
        } {loop_type = #ktdf.loop_type<parallel_loop>}
      }
    }
    return
  }
}
