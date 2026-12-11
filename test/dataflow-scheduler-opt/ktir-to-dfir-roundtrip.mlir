// The pipeline run again on its own output: KTIR in, DFIR out, and that DFIR
// run through the pipeline a second time. The second run changes nothing, so
// checking the first run's output covers both.
//
// Every call, symbol.create_id and symbol.create_symbol is checked, and any
// other fails the test, as does a KTIR load or store left in the output.
//
// The second run reads the first run's output from stdin, where the device's
// relative import is resolved from the working directory, hence the cd.
// RUN: dataflow-scheduler-opt -ktir-to-dfir %s > %t.once.mlir
// RUN: FileCheck %s --implicit-check-not="call @" \
// RUN:   --implicit-check-not=symbol.create_id \
// RUN:   --implicit-check-not=symbol.create_symbol \
// RUN:   --implicit-check-not=ktdp.load --implicit-check-not=ktdp.store \
// RUN:   < %t.once.mlir
// RUN: cd %S && dataflow-scheduler-opt -ktir-to-dfir < %t.once.mlir > %t.twice.mlir
// RUN: diff %t.once.mlir %t.twice.mlir

// The kernel declares the argument it passes to the program as -1.
// CHECK-LABEL:   func.func @Add_155(
// CHECK-SAME:      %[[A0:.*]]: index)
// CHECK-NEXT:      symbol.create_id %[[A0]] {symbol_id = -1 : si64} : index
// CHECK-NEXT:      call @local_schedule_0(%[[A0]]) : (index) -> ()
// CHECK-NEXT:      return

// The program declares the argument as -1, and its base address for tile 0
// and for tile 1, divided by 64, as -2 and -3.
// CHECK-LABEL:   module @local_schedule_0 {
// CHECK:           func.func @local_schedule_0(%[[P0:.*]]: index) {
// CHECK-NEXT:        %[[C64:.*]] = arith.constant 64 : index
// CHECK-NEXT:        %[[C49152:.*]] = arith.constant 49152 : index
// CHECK-NEXT:        symbol.create_id %[[P0]] {symbol_id = -1 : si64} : index
// CHECK-NEXT:        %[[T0:.*]] = arith.divsi %[[P0]], %[[C64]] : index
// CHECK-NEXT:        symbol.create_id %[[T0]] {symbol_id = -2 : si64} : index
// CHECK-NEXT:        %[[ADDR1:.*]] = arith.addi %[[P0]], %[[C49152]] : index
// CHECK-NEXT:        %[[T1:.*]] = arith.divsi %[[ADDR1]], %[[C64]] : index
// CHECK-NEXT:        symbol.create_id %[[T1]] {symbol_id = -3 : si64} : index
// CHECK-NEXT:        call @local_schedule_0_body() : () -> ()
// CHECK-NEXT:        return

// The body's first unit loads from DDR at -2 on core 0 and -3 on core 1.
// CHECK:           func.func @local_schedule_0_body()
// CHECK-DAG:         %[[MNILU0:.*]] = dataflow.get_unit {core = 0 : i32, corelet = 0 : i32, name = "C0-mnilu", type = "mnilu"} : index
// CHECK-DAG:         %[[MNILU1:.*]] = dataflow.get_unit {core = 1 : i32, corelet = 0 : i32, name = "C1-mnilu", type = "mnilu"} : index
// CHECK-DAG:         %[[DDR:.*]] = dataflow.get_unit {name = "ddr", type = "ddr"} : index
// CHECK:             dataflow.program_unit iter_arg : %[[IT:.*]] -> (%[[MNILU0]], %[[MNILU1]]) : {
// CHECK:               %[[S2:.*]] = symbol.create_symbol {SymbolId = -2 : i64} : index
// CHECK-NEXT:          %[[S3:.*]] = symbol.create_symbol {SymbolId = -3 : i64} : index
// CHECK-NEXT:          %[[MAP:.*]] = uniform.def_immutable_mapping([%[[MNILU0]] -> %[[S2]]], [%[[MNILU1]] -> %[[S3]]]):index
// CHECK-NEXT:          %[[ADDR:.*]] = uniform.query_map(map:%[[MAP]], key:%[[IT]]) : index
// CHECK-NEXT:          dataflow.get_logical_memory_view %[[DDR]], %[[ADDR]]

// The units are not wrapped in units again: five in all.
// CHECK-COUNT-4:     dataflow.program_unit
// CHECK-NOT:         dataflow.program_unit

#map = affine_map<(d0, d1, d2) -> (d0, d1, d2)>
#map1 = affine_map<(d0, d1, d2, d3) -> (d1, d2, d3)>
#map2 = affine_map<(d0, d1, d2, d3) -> (d0, d1, d2, d3)>
#set = affine_set<(d0, d1, d2) : (d0 >= 0, -d0 + 5 >= 0, d1 >= 0, -d1 + 63 >= 0, d2 >= 0, -d2 + 63 >= 0)>
#set1 = affine_set<(d0, d1, d2, d3) : (d0 >= 0, -d0 >= 0, d1 >= 0, -d1 + 5 >= 0, d2 >= 0, -d2 + 63 >= 0, d3 >= 0, -d3 + 63 >= 0)>
module {
  ktdf_arch.device @sample_device attributes {mem_space_mapping = #ktdf_arch.map<#ktdp.memory_space<global> = "DDR", #ktdp.memory_space<ct_local> = "L1">} import("../Dialect/KTDFArch/sample_device.mlir")
  func.func @Add_155(%arg0: index) attributes {grid = [2]} {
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
