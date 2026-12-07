// RUN: dataflow-scheduler-opt -ktir-to-dfir -split-input-file "%s" | FileCheck "%s"

// Re-entry: the pipeline runs again on a module an earlier run scheduled and
// that was then lowered further, so it no longer contains DFIR, with a new KTIR
// program added. The earlier run's symbols are still declared (ids -1 to -6 are
// in use).
// The new program, @new_prog, is written in extracted form: a named program
// module of its own, with a declaration and a call in the existing kernel.
//
// The earlier programs and their declarations are left as they are, nothing is
// moved into another module, and @new_prog is scheduled as on a first run. Its
// new symbols are numbered below the lowest id in use, -6.

// A new program reading an argument an earlier one already reads: the argument
// keeps the id it was declared as, -1, and is not declared again. What the new
// program derives from it is -7 and -8.

// CHECK-LABEL:   func.func @Add_155(
// CHECK-SAME:      %[[A0:.*]]: index, %[[A1:.*]]: index)
// CHECK-NEXT:      symbol.create_id %[[A0]] {symbol_id = -1 : si64} : index
// CHECK-NEXT:      symbol.create_id %[[A1]] {symbol_id = -2 : si64} : index
// CHECK-NOT:       symbol.create_id
// CHECK:           call @new_prog(%[[A0]]) : (index) -> ()
// CHECK-NOT:     module @local_schedule_2
// The programs an earlier run scheduled come through as they went in.
// CHECK-LABEL:   module @local_schedule_0 {
// CHECK-NEXT:      func.func @local_schedule_0(%[[P0:.*]]: index) -> tensor<2048xi8> {
// CHECK-NEXT:        arith.constant 49152 : index
// CHECK-NEXT:        arith.constant 128 : index
// CHECK-NEXT:        symbol.create_id %[[P0]] {symbol_id = -1 : si64} : index
// CHECK-NEXT:        arith.divsi
// CHECK-NEXT:        symbol.create_id %{{.*}} {symbol_id = -3 : si64} : index
// CHECK-NEXT:        arith.addi
// CHECK-NEXT:        arith.divsi
// CHECK-NEXT:        symbol.create_id %{{.*}} {symbol_id = -4 : si64} : index
// CHECK-NEXT:        tensor.empty() : tensor<2048xi8>
// CHECK-NEXT:        return
// CHECK-NEXT:      }
// CHECK-NEXT:    }
// CHECK-NEXT:    module @local_schedule_1 {
// CHECK-NEXT:      func.func @local_schedule_1(%[[P1:.*]]: index) -> tensor<2048xi8> {
// CHECK-NEXT:        arith.constant 49152 : index
// CHECK-NEXT:        arith.constant 128 : index
// CHECK-NEXT:        symbol.create_id %[[P1]] {symbol_id = -2 : si64} : index
// CHECK-NEXT:        arith.divsi
// CHECK-NEXT:        symbol.create_id %{{.*}} {symbol_id = -5 : si64} : index
// CHECK-NEXT:        arith.addi
// CHECK-NEXT:        arith.divsi
// CHECK-NEXT:        symbol.create_id %{{.*}} {symbol_id = -6 : si64} : index
// CHECK-NEXT:        tensor.empty() : tensor<2048xi8>
// CHECK-NEXT:        return
// CHECK-NEXT:      }
// CHECK-NEXT:    }
// CHECK-NEXT:    module @new_prog {
// CHECK:             func.func @new_prog(%[[N:.*]]: index) {
// CHECK:               symbol.create_id %[[N]] {symbol_id = -1 : si64} : index
// CHECK-NEXT:          %[[W0:.*]] = arith.divsi %[[N]]
// CHECK-NEXT:          symbol.create_id %[[W0]] {symbol_id = -7 : si64} : index
// CHECK:               symbol.create_id %{{.*}} {symbol_id = -8 : si64} : index
// CHECK:               dataflow.program_unit
// CHECK:               symbol.create_symbol {SymbolId = -7 : i64} : index
// CHECK-NEXT:          symbol.create_symbol {SymbolId = -8 : i64} : index
// CHECK-NOT:         ktdp.

#map = affine_map<(d0, d1, d2) -> (d0, d1, d2)>
#map1 = affine_map<(d0, d1, d2, d3) -> (d1, d2, d3)>
#map2 = affine_map<(d0, d1, d2, d3) -> (d0, d1, d2, d3)>
#set = affine_set<(d0, d1, d2) : (d0 >= 0, -d0 + 5 >= 0, d1 >= 0, -d1 + 63 >= 0, d2 >= 0, -d2 + 63 >= 0)>
#set1 = affine_set<(d0, d1, d2, d3) : (d0 >= 0, -d0 >= 0, d1 >= 0, -d1 + 5 >= 0, d2 >= 0, -d2 + 63 >= 0, d3 >= 0, -d3 + 63 >= 0)>
module {
  module {
    func.func @Add_155(%arg0: index, %arg1: index) attributes {grid = [2]} {
      symbol.create_id %arg0 {symbol_id = -1 : si64} : index
      symbol.create_id %arg1 {symbol_id = -2 : si64} : index
      %0 = call @local_schedule_0(%arg0) : (index) -> tensor<2048xi8>
      %1 = call @local_schedule_1(%arg1) : (index) -> tensor<2048xi8>
      call @new_prog(%arg0) : (index) -> ()
      return
    }
    func.func private @new_prog(index)
    func.func private @local_schedule_0(index) -> tensor<2048xi8>
    func.func private @local_schedule_1(index) -> tensor<2048xi8>
  }
  ktdf_arch.device @sample_device attributes {mem_space_mapping = #ktdf_arch.map<#ktdp.memory_space<global> = "DDR", #ktdp.memory_space<ct_local> = "L1">} import("../Dialect/KTDFArch/sample_device.mlir")
  module @local_schedule_0 {
    func.func @local_schedule_0(%arg0: index) -> tensor<2048xi8> {
      %c49152 = arith.constant 49152 : index
      %c128 = arith.constant 128 : index
      symbol.create_id %arg0 {symbol_id = -1 : si64} : index
      %0 = arith.divsi %arg0, %c128 : index
      symbol.create_id %0 {symbol_id = -3 : si64} : index
      %1 = arith.addi %arg0, %c49152 : index
      %2 = arith.divsi %1, %c128 : index
      symbol.create_id %2 {symbol_id = -4 : si64} : index
      %3 = tensor.empty() : tensor<2048xi8>
      return %3 : tensor<2048xi8>
    }
  }
  module @local_schedule_1 {
    func.func @local_schedule_1(%arg0: index) -> tensor<2048xi8> {
      %c49152 = arith.constant 49152 : index
      %c128 = arith.constant 128 : index
      symbol.create_id %arg0 {symbol_id = -2 : si64} : index
      %0 = arith.divsi %arg0, %c128 : index
      symbol.create_id %0 {symbol_id = -5 : si64} : index
      %1 = arith.addi %arg0, %c49152 : index
      %2 = arith.divsi %1, %c128 : index
      symbol.create_id %2 {symbol_id = -6 : si64} : index
      %3 = tensor.empty() : tensor<2048xi8>
      return %3 : tensor<2048xi8>
    }
  }
  module @new_prog {
    func.func @new_prog(%arg0: index) attributes {grid = [2]} {
      %0 = ktdp.get_compute_tile_id : index
      %c49152 = arith.constant 49152 : index
      %1 = arith.muli %0, %c49152 : index
      %2 = arith.addi %arg0, %1 : index
      %3 = ktdp.construct_memory_view %2, sizes: [6, 64, 64], strides: [4096, 64, 1] {coordinate_set = #set, memory_space = #ktdp.memory_space<global>} : memref<6x64x64xf16>
      %c0 = arith.constant 0 : index
      %4 = ktdp.construct_access_tile %3[%c0, %c0, %c0] {access_tile_order = #map, access_tile_set = #set} : memref<6x64x64xf16> -> !ktdp.access_tile<6x64x64xindex>
      %c113152 = arith.constant 113152 : index
      %5 = ktdp.construct_memory_view %c113152, sizes: [6, 64, 64], strides: [4096, 64, 1] {coordinate_set = #set, memory_space = #ktdp.memory_space<global>} : memref<6x64x64xf16>
      %6 = ktdp.construct_access_tile %5[%c0, %c0, %c0] {access_tile_order = #map, access_tile_set = #set} : memref<6x64x64xf16> -> !ktdp.access_tile<6x64x64xindex>
      %7 = ktdp.load %4 : <6x64x64xindex> -> tensor<6x64x64xf16>
      %8 = ktdp.load %6 : <6x64x64xindex> -> tensor<6x64x64xf16>
      %9 = tensor.empty() : tensor<1x6x64x64xf16>
      %10 = linalg.generic {indexing_maps = [#map1, #map1, #map2], iterator_types = ["parallel", "parallel", "parallel", "parallel"]} ins(%7, %8 : tensor<6x64x64xf16>, tensor<6x64x64xf16>) outs(%9 : tensor<1x6x64x64xf16>) {
      ^bb0(%in: f16, %in_0: f16, %out: f16):
        %13 = arith.addf %in, %in_0 : f16
        linalg.yield %13 : f16
      } -> tensor<1x6x64x64xf16>
      %c162304 = arith.constant 162304 : index
      %11 = ktdp.construct_memory_view %c162304, sizes: [1, 6, 64, 64], strides: [24576, 4096, 64, 1] {coordinate_set = #set1, memory_space = #ktdp.memory_space<global>} : memref<1x6x64x64xf16>
      %12 = ktdp.construct_access_tile %11[%c0, %c0, %c0, %c0] {access_tile_order = #map2, access_tile_set = #set1} : memref<1x6x64x64xf16> -> !ktdp.access_tile<1x6x64x64xindex>
      ktdp.store %10, %12 : tensor<1x6x64x64xf16>, <1x6x64x64xindex>
      return
    }
  }
}

// -----

// A new program reading a new argument of the kernel: the argument is a new
// root, -7, and what the new program derives from it -8 and -9. The arguments
// an earlier run declared keep -1 and -2.

// CHECK-LABEL:   func.func @Add_155(
// CHECK-SAME:      %[[A0:.*]]: index, %[[A1:.*]]: index, %[[A2:.*]]: index)
// CHECK-NEXT:      symbol.create_id %[[A2]] {symbol_id = -7 : si64} : index
// CHECK-NEXT:      symbol.create_id %[[A0]] {symbol_id = -1 : si64} : index
// CHECK-NEXT:      symbol.create_id %[[A1]] {symbol_id = -2 : si64} : index
// CHECK-NOT:       symbol.create_id
// CHECK:           call @new_prog(%[[A2]]) : (index) -> ()
// The programs an earlier run scheduled come through as they went in.
// CHECK-LABEL:   module @local_schedule_0 {
// CHECK-NEXT:      func.func @local_schedule_0(%[[P0:.*]]: index) -> tensor<2048xi8> {
// CHECK-NEXT:        arith.constant 49152 : index
// CHECK-NEXT:        arith.constant 128 : index
// CHECK-NEXT:        symbol.create_id %[[P0]] {symbol_id = -1 : si64} : index
// CHECK-NEXT:        arith.divsi
// CHECK-NEXT:        symbol.create_id %{{.*}} {symbol_id = -3 : si64} : index
// CHECK-NEXT:        arith.addi
// CHECK-NEXT:        arith.divsi
// CHECK-NEXT:        symbol.create_id %{{.*}} {symbol_id = -4 : si64} : index
// CHECK-NEXT:        tensor.empty() : tensor<2048xi8>
// CHECK-NEXT:        return
// CHECK-NEXT:      }
// CHECK-NEXT:    }
// CHECK-NEXT:    module @local_schedule_1 {
// CHECK-NEXT:      func.func @local_schedule_1(%[[P1:.*]]: index) -> tensor<2048xi8> {
// CHECK-NEXT:        arith.constant 49152 : index
// CHECK-NEXT:        arith.constant 128 : index
// CHECK-NEXT:        symbol.create_id %[[P1]] {symbol_id = -2 : si64} : index
// CHECK-NEXT:        arith.divsi
// CHECK-NEXT:        symbol.create_id %{{.*}} {symbol_id = -5 : si64} : index
// CHECK-NEXT:        arith.addi
// CHECK-NEXT:        arith.divsi
// CHECK-NEXT:        symbol.create_id %{{.*}} {symbol_id = -6 : si64} : index
// CHECK-NEXT:        tensor.empty() : tensor<2048xi8>
// CHECK-NEXT:        return
// CHECK-NEXT:      }
// CHECK-NEXT:    }
// CHECK-NEXT:    module @new_prog {
// CHECK:             func.func @new_prog(%[[N:.*]]: index) {
// CHECK:               symbol.create_id %[[N]] {symbol_id = -7 : si64} : index
// CHECK-NEXT:          %[[W0:.*]] = arith.divsi %[[N]]
// CHECK-NEXT:          symbol.create_id %[[W0]] {symbol_id = -8 : si64} : index
// CHECK:               symbol.create_id %{{.*}} {symbol_id = -9 : si64} : index
// CHECK:               dataflow.program_unit
// CHECK:               symbol.create_symbol {SymbolId = -8 : i64} : index
// CHECK-NEXT:          symbol.create_symbol {SymbolId = -9 : i64} : index
// CHECK-NOT:         ktdp.

#map = affine_map<(d0, d1, d2) -> (d0, d1, d2)>
#map1 = affine_map<(d0, d1, d2, d3) -> (d1, d2, d3)>
#map2 = affine_map<(d0, d1, d2, d3) -> (d0, d1, d2, d3)>
#set = affine_set<(d0, d1, d2) : (d0 >= 0, -d0 + 5 >= 0, d1 >= 0, -d1 + 63 >= 0, d2 >= 0, -d2 + 63 >= 0)>
#set1 = affine_set<(d0, d1, d2, d3) : (d0 >= 0, -d0 >= 0, d1 >= 0, -d1 + 5 >= 0, d2 >= 0, -d2 + 63 >= 0, d3 >= 0, -d3 + 63 >= 0)>
module {
  module {
    func.func @Add_155(%arg0: index, %arg1: index, %arg2: index) attributes {grid = [2]} {
      symbol.create_id %arg0 {symbol_id = -1 : si64} : index
      symbol.create_id %arg1 {symbol_id = -2 : si64} : index
      %0 = call @local_schedule_0(%arg0) : (index) -> tensor<2048xi8>
      %1 = call @local_schedule_1(%arg1) : (index) -> tensor<2048xi8>
      call @new_prog(%arg2) : (index) -> ()
      return
    }
    func.func private @new_prog(index)
    func.func private @local_schedule_0(index) -> tensor<2048xi8>
    func.func private @local_schedule_1(index) -> tensor<2048xi8>
  }
  ktdf_arch.device @sample_device attributes {mem_space_mapping = #ktdf_arch.map<#ktdp.memory_space<global> = "DDR", #ktdp.memory_space<ct_local> = "L1">} import("../Dialect/KTDFArch/sample_device.mlir")
  module @local_schedule_0 {
    func.func @local_schedule_0(%arg0: index) -> tensor<2048xi8> {
      %c49152 = arith.constant 49152 : index
      %c128 = arith.constant 128 : index
      symbol.create_id %arg0 {symbol_id = -1 : si64} : index
      %0 = arith.divsi %arg0, %c128 : index
      symbol.create_id %0 {symbol_id = -3 : si64} : index
      %1 = arith.addi %arg0, %c49152 : index
      %2 = arith.divsi %1, %c128 : index
      symbol.create_id %2 {symbol_id = -4 : si64} : index
      %3 = tensor.empty() : tensor<2048xi8>
      return %3 : tensor<2048xi8>
    }
  }
  module @local_schedule_1 {
    func.func @local_schedule_1(%arg0: index) -> tensor<2048xi8> {
      %c49152 = arith.constant 49152 : index
      %c128 = arith.constant 128 : index
      symbol.create_id %arg0 {symbol_id = -2 : si64} : index
      %0 = arith.divsi %arg0, %c128 : index
      symbol.create_id %0 {symbol_id = -5 : si64} : index
      %1 = arith.addi %arg0, %c49152 : index
      %2 = arith.divsi %1, %c128 : index
      symbol.create_id %2 {symbol_id = -6 : si64} : index
      %3 = tensor.empty() : tensor<2048xi8>
      return %3 : tensor<2048xi8>
    }
  }
  module @new_prog {
    func.func @new_prog(%arg0: index) attributes {grid = [2]} {
      %0 = ktdp.get_compute_tile_id : index
      %c49152 = arith.constant 49152 : index
      %1 = arith.muli %0, %c49152 : index
      %2 = arith.addi %arg0, %1 : index
      %3 = ktdp.construct_memory_view %2, sizes: [6, 64, 64], strides: [4096, 64, 1] {coordinate_set = #set, memory_space = #ktdp.memory_space<global>} : memref<6x64x64xf16>
      %c0 = arith.constant 0 : index
      %4 = ktdp.construct_access_tile %3[%c0, %c0, %c0] {access_tile_order = #map, access_tile_set = #set} : memref<6x64x64xf16> -> !ktdp.access_tile<6x64x64xindex>
      %c113152 = arith.constant 113152 : index
      %5 = ktdp.construct_memory_view %c113152, sizes: [6, 64, 64], strides: [4096, 64, 1] {coordinate_set = #set, memory_space = #ktdp.memory_space<global>} : memref<6x64x64xf16>
      %6 = ktdp.construct_access_tile %5[%c0, %c0, %c0] {access_tile_order = #map, access_tile_set = #set} : memref<6x64x64xf16> -> !ktdp.access_tile<6x64x64xindex>
      %7 = ktdp.load %4 : <6x64x64xindex> -> tensor<6x64x64xf16>
      %8 = ktdp.load %6 : <6x64x64xindex> -> tensor<6x64x64xf16>
      %9 = tensor.empty() : tensor<1x6x64x64xf16>
      %10 = linalg.generic {indexing_maps = [#map1, #map1, #map2], iterator_types = ["parallel", "parallel", "parallel", "parallel"]} ins(%7, %8 : tensor<6x64x64xf16>, tensor<6x64x64xf16>) outs(%9 : tensor<1x6x64x64xf16>) {
      ^bb0(%in: f16, %in_0: f16, %out: f16):
        %13 = arith.addf %in, %in_0 : f16
        linalg.yield %13 : f16
      } -> tensor<1x6x64x64xf16>
      %c162304 = arith.constant 162304 : index
      %11 = ktdp.construct_memory_view %c162304, sizes: [1, 6, 64, 64], strides: [24576, 4096, 64, 1] {coordinate_set = #set1, memory_space = #ktdp.memory_space<global>} : memref<1x6x64x64xf16>
      %12 = ktdp.construct_access_tile %11[%c0, %c0, %c0, %c0] {access_tile_order = #map2, access_tile_set = #set1} : memref<1x6x64x64xf16> -> !ktdp.access_tile<1x6x64x64xindex>
      ktdp.store %10, %12 : tensor<1x6x64x64xf16>, <1x6x64x64xindex>
      return
    }
  }
}
