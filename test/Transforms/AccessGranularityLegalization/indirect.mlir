// RUN: dataflow-scheduler-opt --access-granularity-legalization %s | FileCheck %s

// Verify that AccessGranularityLegalizationPass annotates
// ktdf.ind_data_transfer with `dataflow_scheduler.access_granularity` and never
// widens it.
//
// MNILU / MNISU: word_size = 64 bytes for "DDR", access_granularity for "DDR":
// a single access of 1 word.
// For f16 (2 bytes/elem), 32 elements = 64 bytes = 1 word, so the smallest
// access that covers the transfer is {size_in_words = 1}:
//   granule_elements = 64 / 2 = 32

ktdf_arch.device @sample_device attributes {mem_space_mapping = #ktdf_arch.map<"DDR" = "DDR", "L1" = "L1">} import("../../Dialect/KTDFArch/sample_device.mlir")

// ---------------------------------------------------------------------------
// Gather in an MNILU stage: the Load feature with the dir_src memory space.
// ---------------------------------------------------------------------------
// CHECK-LABEL: func.func @gather
// CHECK:       ktdf.ind_data_transfer
// CHECK-NEXT:    ind_src = %{{.*}}[%{{.*}}]
// CHECK-NEXT:    dir_src = %{{.*}}[%{{.*}}] size [32]
// CHECK-NEXT:    ind_dst = none
// CHECK-NEXT:    dir_dst = %{{.*}}[%{{.*}}] size [32]
// CHECK-NEXT:    {dataflow_scheduler.access_granularity = 32 : i64}

module {
  func.func @gather(%iab: memref<32xi32, "IAB">, %src: memref<64xf16, "DDR">) {
    %c0 = arith.constant 0 : index
    ktdf.pipeline {
      %p:2 = ktdf.private -> (memref<32xf16, "L1">, !ktdf.token) {
        %buf = memref.alloc() : memref<32xf16, "L1">
        %t = ktdf.create_token : !ktdf.token
        ktdf.private_yield %buf, %t : memref<32xf16, "L1">, !ktdf.token
      }
      ktdf.stage depends_in(none) depends_out(%p#1) {
        ktdf.ind_data_transfer
            ind_src = %iab[%c0]
            dir_src = %src[%c0] size [32]
            ind_dst = none
            dir_dst = %p#0[%c0] size [32]
            : memref<32xi32, "IAB">, memref<64xf16, "DDR">, none, memref<32xf16, "L1">
      } {applicable_units = ["MNILU"]}
    }
    return
  }
}


// ---------------------------------------------------------------------------
// Gather into a FIFO slot: only dir_src needs to be a memref.
// ---------------------------------------------------------------------------
// CHECK-LABEL: func.func @gather_to_fifo
// CHECK:       ktdf.ind_data_transfer
// CHECK:       {dataflow_scheduler.access_granularity = 32 : i64}

module {
  func.func @gather_to_fifo(%iab: memref<32xi32, "IAB">, %src: memref<64xf16, "DDR">) {
    %c0 = arith.constant 0 : index
    ktdf.pipeline {
      %p:2 = ktdf.private -> (!ktdf.fifo.slot<"MNILU" -> "SFU", 32xf16>, !ktdf.token) {
        %slot = ktdf.fifo.allocate() -> !ktdf.fifo.slot<"MNILU" -> "SFU", 32xf16>
        %t = ktdf.create_token : !ktdf.token
        ktdf.private_yield %slot, %t : !ktdf.fifo.slot<"MNILU" -> "SFU", 32xf16>, !ktdf.token
      }
      ktdf.stage depends_in(none) depends_out(%p#1) {
        ktdf.ind_data_transfer
            ind_src = %iab[%c0]
            dir_src = %src[%c0] size [32]
            ind_dst = none
            dir_dst = %p#0 size [32]
            : memref<32xi32, "IAB">, memref<64xf16, "DDR">, none, !ktdf.fifo.slot<"MNILU" -> "SFU", 32xf16>
      } {applicable_units = ["MNILU"]}
    }
    return
  }
}


// ---------------------------------------------------------------------------
// Scatter in an MNISU stage: the Store feature with the dir_dst memory space.
// ---------------------------------------------------------------------------
// CHECK-LABEL: func.func @scatter
// CHECK:       ktdf.ind_data_transfer
// CHECK-NEXT:    ind_src = none
// CHECK-NEXT:    dir_src = %{{.*}}[%{{.*}}] size [32]
// CHECK-NEXT:    ind_dst = %{{.*}}[%{{.*}}]
// CHECK-NEXT:    dir_dst = %{{.*}}[%{{.*}}] size [32]
// CHECK-NEXT:    {dataflow_scheduler.access_granularity = 32 : i64}

module {
  func.func @scatter(%iab: memref<32xi32, "IAB">, %dst: memref<64xf16, "DDR">) {
    %c0 = arith.constant 0 : index
    ktdf.pipeline {
      %p:2 = ktdf.private -> (memref<32xf16, "L1">, !ktdf.token) {
        %buf = memref.alloc() : memref<32xf16, "L1">
        %t = ktdf.create_token : !ktdf.token
        ktdf.private_yield %buf, %t : memref<32xf16, "L1">, !ktdf.token
      }
      ktdf.stage depends_in(%p#1) depends_out(none) {
        ktdf.ind_data_transfer
            ind_src = none
            dir_src = %p#0[%c0] size [32]
            ind_dst = %iab[%c0]
            dir_dst = %dst[%c0] size [32]
            : none, memref<32xf16, "L1">, memref<32xi32, "IAB">, memref<64xf16, "DDR">
      } {applicable_units = ["MNISU"]}
    }
    return
  }
}


// ---------------------------------------------------------------------------
// No unambiguous unit: the stage has two applicable units, so the transfer is
// left unannotated.
// ---------------------------------------------------------------------------
// CHECK-LABEL: func.func @ambiguous_unit
// CHECK:       ktdf.ind_data_transfer
// CHECK-NOT:   dataflow_scheduler.access_granularity

module {
  func.func @ambiguous_unit(%iab: memref<32xi32, "IAB">, %src: memref<64xf16, "DDR">) {
    %c0 = arith.constant 0 : index
    ktdf.pipeline {
      %p:2 = ktdf.private -> (memref<32xf16, "L1">, !ktdf.token) {
        %buf = memref.alloc() : memref<32xf16, "L1">
        %t = ktdf.create_token : !ktdf.token
        ktdf.private_yield %buf, %t : memref<32xf16, "L1">, !ktdf.token
      }
      ktdf.stage depends_in(none) depends_out(%p#1) {
        ktdf.ind_data_transfer
            ind_src = %iab[%c0]
            dir_src = %src[%c0] size [32]
            ind_dst = none
            dir_dst = %p#0[%c0] size [32]
            : memref<32xi32, "IAB">, memref<64xf16, "DDR">, none, memref<32xf16, "L1">
      } {applicable_units = ["MNILU", "MNISU"]}
    }
    return
  }
}
