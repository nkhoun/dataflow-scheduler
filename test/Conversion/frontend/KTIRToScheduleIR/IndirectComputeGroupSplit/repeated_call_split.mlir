// The orchestrator may call a split function any number of times. Verify that
// the function is split once -- one @local_schedule_0_idx_to_addr module, one
// forward declaration of it, one rewritten gather -- and that every call to
// @local_schedule_0 is preceded by its own @local_schedule_0_idx_to_addr call,
// which forwards that call's operands. The calls share the one address buffer:
// each refills it just before the call that reads it.
//
// The third call sits in a loop and passes a base computed from the loop
// variable, which is how a kernel launching a program from a loop looks after
// compute-group-extraction. Its idx_to_addr call goes in the loop body too, so
// the buffer is refilled on every iteration.
//
// RUN: dataflow-scheduler-opt --indirect-compute-group-split %s | FileCheck %s

// CHECK-LABEL: func.func @orchestrator
// CHECK-SAME:      %[[A:[a-z0-9_]+]]: index, %[[B:[a-z0-9_]+]]: index, %[[S:[a-z0-9_]+]]: index
// CHECK:         call @local_schedule_0_idx_to_addr(%[[A]], %[[S]]) : (index, index) -> ()
// CHECK-NEXT:    call @local_schedule_0(%[[A]], %[[S]]) : (index, index) -> ()
// CHECK-NEXT:    call @local_schedule_0_idx_to_addr(%[[B]], %[[S]]) : (index, index) -> ()
// CHECK-NEXT:    call @local_schedule_0(%[[B]], %[[S]]) : (index, index) -> ()
// CHECK:         scf.for %[[I:[a-z0-9_]+]] =
// CHECK:           %[[BASE:.*]] = arith.addi %[[A]], %{{.*}} : index
// CHECK-NEXT:      call @local_schedule_0_idx_to_addr(%[[BASE]], %[[S]]) : (index, index) -> ()
// CHECK-NEXT:      call @local_schedule_0(%[[BASE]], %[[S]]) : (index, index) -> ()
// CHECK:         }
// CHECK-NEXT:    return
// CHECK:         func.func private @local_schedule_0(index, index)
// CHECK-NEXT:    func.func private @local_schedule_0_idx_to_addr(index, index)
// CHECK-NOT:     func.func private @local_schedule_0_idx_to_addr

// CHECK-LABEL: module @local_schedule_0_idx_to_addr {
// CHECK:         func.func @local_schedule_0_idx_to_addr(%{{.*}}: index, %{{.*}}: index)
// CHECK:           spyreop.idx32toaddr
// CHECK-NOT:   module @local_schedule_0_idx_to_addr
// CHECK-LABEL: module @local_schedule_0 {
// CHECK:         ktdp_lowering.construct_indirect_access_tile
// CHECK-NOT:     ktdp.construct_indirect_access_tile
// CHECK-NOT:   module @local_schedule_0_idx_to_addr

#map  = affine_map<(d0, d1, d2, d3) -> (d0, d1, d2, d3)>
#set  = affine_set<(d0, d1) : (d0 >= 0, -d0 + 1 >= 0, d1 >= 0, -d1 + 31 >= 0)>
#set1 = affine_set<(d0, d1, d2) : (d0 >= 0, -d0 + 63 >= 0, d1 >= 0, -d1 + 1 >= 0, d2 >= 0, -d2 + 63 >= 0)>
#set2 = affine_set<(d0, d1, d2, d3) : (d0 >= 0, -d0 + 1 >= 0, d1 >= 0, -d1 + 31 >= 0, d2 >= 0, -d2 + 1 >= 0, d3 >= 0, -d3 + 63 >= 0)>

module {
  ktdf_arch.device @sample_device attributes {mem_space_mapping = #ktdf_arch.map<#ktdp.memory_space<global> = "DDR", #ktdp.memory_space<ct_local> = "L1">} import("../../../../Dialect/KTDFArch/sample_device.mlir")

  module {
    // (%base_a, %base_b, %row_stride)
    func.func @orchestrator(%arg0: index, %arg1: index, %arg2: index) attributes {grid = [1]} {
      %c0 = arith.constant 0 : index
      %c1 = arith.constant 1 : index
      %c4 = arith.constant 4 : index
      %c8192 = arith.constant 8192 : index
      call @local_schedule_0(%arg0, %arg2) : (index, index) -> ()
      call @local_schedule_0(%arg1, %arg2) : (index, index) -> ()
      scf.for %i = %c0 to %c4 step %c1 {
        %off = arith.muli %i, %c8192 : index
        %base = arith.addi %arg0, %off : index
        func.call @local_schedule_0(%base, %arg2) : (index, index) -> ()
      }
      return
    }
    func.func private @local_schedule_0(index, index)
  }

  module @local_schedule_0 {
    // %arg0 = base address of the data tensor, %arg1 = its dynamic stride
    // along the indirect dimension (D = 0).
    func.func @local_schedule_0(%arg0: index, %arg1: index) attributes {grid = [1]} {
      %c0     = arith.constant 0     : index
      %c100   = arith.constant 100   : index
      %c500   = arith.constant 500   : index
      %c10000 = arith.constant 10000 : index

      // The data base is a computation over the function argument.
      %data_base = arith.addi %arg0, %c500 : index

      // Index memref: static base and strides.
      %desc_0 = ktdp.construct_memory_view %c100, sizes: [2, 32], strides: [32, 1] {
        coordinate_set = #set,
        memory_space = #ktdp.memory_space<global>
      } : memref<2x32xsi32>

      // Data memref: base = %data_base, stride[0] = %arg1 (dynamic).
      %desc_1 = ktdp.construct_memory_view %data_base, sizes: [64, 2, 64], strides: [%arg1, 4096, 1] {
        coordinate_set = #set1,
        memory_space = #ktdp.memory_space<global>
      } : memref<64x2x64xf16>

      // Output memref.
      %desc_2 = ktdp.construct_memory_view %c10000, sizes: [2, 32, 2, 64], strides: [4096, 128, 64, 1] {
        coordinate_set = #set2,
        memory_space = #ktdp.memory_space<global>
      } : memref<2x32x2x64xf16>

      %tmp1 = ktdp.construct_indirect_access_tile intermediate_variables(%arg5, %arg6, %arg7, %arg8)
          %desc_1[ind(%desc_0[%c0 + %arg5, %c0 + %arg6]), (%c0 + %arg7), (%arg8)]
          {variables_space_order = #map, variables_space_set = #set2}
          : memref<64x2x64xf16>, memref<2x32xsi32> -> !ktdp.access_tile<2x32x2x64xindex>

      %tmp1_0 = ktdp.load %tmp1 : !ktdp.access_tile<2x32x2x64xindex> -> tensor<2x32x2x64xf16>

      %at_out = ktdp.construct_access_tile %desc_2[%c0, %c0, %c0, %c0] {
        access_tile_order = #map,
        access_tile_set = #set2
      } : memref<2x32x2x64xf16> -> !ktdp.access_tile<2x32x2x64xindex>
      ktdp.store %tmp1_0, %at_out : tensor<2x32x2x64xf16>, !ktdp.access_tile<2x32x2x64xindex>
      return
    }
  }
}
