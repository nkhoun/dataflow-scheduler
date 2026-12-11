// RUN: dataflow-scheduler-opt -pass-pipeline="builtin.module(strip-mine-phased-parallel,ktdflowering-to-dfir)" -split-input-file %s | FileCheck %s

// A buffer phase over the iterations of a ktdf.parallel. The parallel is
// strip-mined into its instances and an scf.for over the iterations each runs,
// 8 / 2 here, and the phase toggles over those: the loop carries the address
// from offset_0 (128) and yields offset_0 + offset_1 - address. The L1LU reads
// the selected buffer into a FIFO to the SFU.

// CHECK-LABEL: func.func private @parallel_phase
// CHECK-DAG:     %[[SUM:.+]] = arith.constant 98560 : index
// CHECK-DAG:     %[[C4:.+]] = arith.constant 4 : index
// CHECK-DAG:     %[[C128:.+]] = arith.constant 128 : index
// One unit per unit type, none nested in another: the L1LU's holds the loop.
// CHECK:         dataflow.program_unit
// CHECK-NOT:     dataflow.program_unit
// CHECK:         scf.for %{{.+}} = %{{.+}} to %[[C4]] step %{{.+}} iter_args(%[[AT:.+]] = %[[C128]]) -> (index) {
// CHECK-NEXT:      %[[VIEW:.+]] = dataflow.get_logical_memory_view %{{.+}}, %[[AT]]
// CHECK-NEXT:      agen.vector_load %[[VIEW]]
// CHECK:           dataflow.send
// CHECK-NEXT:      %[[NEXT:.+]] = arith.subi %[[SUM]], %[[AT]] : index
// CHECK-NEXT:      scf.yield %[[NEXT]] : index
// CHECK:         dataflow.program_unit
// CHECK-NOT:     dataflow.program_unit
// CHECK-NOT:     ktdf.

module {
  ktdf_arch.device @sample_device attributes {} import("../../../../Dialect/KTDFArch/sample_device.mlir")
  func.func private @parallel_phase() attributes {grid = [2]} {
    %0 = dataflow.get_unit {core = 0 : i32, name = "C0-L1LU", type = "L1LU"} : index
    %1 = dataflow.get_unit {core = 1 : i32, name = "C1-L1LU", type = "L1LU"} : index
    %2 = dataflow.get_unit {core = 0 : i32, name = "C0-SFU", type = "SFU"} : index
    %3 = dataflow.get_unit {core = 1 : i32, name = "C1-SFU", type = "SFU"} : index
    %c128 = arith.constant 128 : index
    %c98432 = arith.constant 98432 : index
    %c0 = arith.constant 0 : index
    %c1 = arith.constant 1 : index
    %c8 = arith.constant 8 : index
    %tile = ktdp.get_compute_tile_id : index
    %m_lu = uniform.def_immutable_mapping([%c0 -> %0], [%c1 -> %1]) : index
    %lu = uniform.query_map(map:%m_lu, key:%tile) : index
    %m_sfu = uniform.def_immutable_mapping([%c0 -> %2], [%c1 -> %3]) : index
    %sfu = uniform.query_map(map:%m_sfu, key:%tile) : index
    ktdf_lowering.execute_on %lu, %sfu {
      %view0 = builtin.unrealized_conversion_cast %c128 : index to memref<64xf16, "L1">
      %view1 = builtin.unrealized_conversion_cast %c98432 : index to memref<64xf16, "L1">
      %fifo = ktdf.fifo.allocate() -> !ktdf.fifo.slot<"L1LU" -> "SFU", 64xf16>
      ktdf_lowering.execute_on %lu {
        ktdf.parallel (%i, %inst) = (%c0) to (%c8) step (%c1) distribute(num_instances = 2) {
          %phase = ktdf.buffer_phase(%i) {num_phases = 2 : i64} : index
          %sel = ktdf.select_memref %phase[%view0, %view1] : memref<64xf16, "L1">
          ktdf.data_transfer from %sel[%c0] size [64] to %fifo size [64] : memref<64xf16, "L1">, !ktdf.fifo.slot<"L1LU" -> "SFU", 64xf16>
          ktdf.parallel_yield
        }
      }
    }
    return
  }
}

// -----

// As many iterations as instances: each instance runs one, so the loops it
// would toggle over fold away and the one iteration reads offset_0 (128).

// CHECK-LABEL: func.func private @one_each
// CHECK:         %[[C128:.+]] = arith.constant 128 : index
// CHECK:         dataflow.program_unit
// CHECK-NOT:     dataflow.program_unit
// CHECK-NOT:     scf.for
// CHECK:         %[[VIEW:.+]] = dataflow.get_logical_memory_view %{{.+}}, %[[C128]]
// CHECK-NEXT:    agen.vector_load %[[VIEW]]
// CHECK-NOT:     arith.subi
// CHECK:         dataflow.send
// CHECK:         dataflow.program_unit
// CHECK-NOT:     dataflow.program_unit
// CHECK-NOT:     ktdf.

module {
  ktdf_arch.device @sample_device attributes {} import("../../../../Dialect/KTDFArch/sample_device.mlir")
  func.func private @one_each() attributes {grid = [2]} {
    %0 = dataflow.get_unit {core = 0 : i32, name = "C0-L1LU", type = "L1LU"} : index
    %1 = dataflow.get_unit {core = 1 : i32, name = "C1-L1LU", type = "L1LU"} : index
    %2 = dataflow.get_unit {core = 0 : i32, name = "C0-SFU", type = "SFU"} : index
    %3 = dataflow.get_unit {core = 1 : i32, name = "C1-SFU", type = "SFU"} : index
    %c128 = arith.constant 128 : index
    %c98432 = arith.constant 98432 : index
    %c0 = arith.constant 0 : index
    %c1 = arith.constant 1 : index
    %c2 = arith.constant 2 : index
    %tile = ktdp.get_compute_tile_id : index
    %m_lu = uniform.def_immutable_mapping([%c0 -> %0], [%c1 -> %1]) : index
    %lu = uniform.query_map(map:%m_lu, key:%tile) : index
    %m_sfu = uniform.def_immutable_mapping([%c0 -> %2], [%c1 -> %3]) : index
    %sfu = uniform.query_map(map:%m_sfu, key:%tile) : index
    ktdf_lowering.execute_on %lu, %sfu {
      %view0 = builtin.unrealized_conversion_cast %c128 : index to memref<64xf16, "L1">
      %view1 = builtin.unrealized_conversion_cast %c98432 : index to memref<64xf16, "L1">
      %fifo = ktdf.fifo.allocate() -> !ktdf.fifo.slot<"L1LU" -> "SFU", 64xf16>
      ktdf_lowering.execute_on %lu {
        ktdf.parallel (%i, %inst) = (%c0) to (%c2) step (%c1) distribute(num_instances = 2) {
          %phase = ktdf.buffer_phase(%i) {num_phases = 2 : i64} : index
          %sel = ktdf.select_memref %phase[%view0, %view1] : memref<64xf16, "L1">
          ktdf.data_transfer from %sel[%c0] size [64] to %fifo size [64] : memref<64xf16, "L1">, !ktdf.fifo.slot<"L1LU" -> "SFU", 64xf16>
          ktdf.parallel_yield
        }
      }
    }
    return
  }
}
