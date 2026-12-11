// Re-entry: the input is partly scheduled, and the pipeline schedules only what
// is not.
//
// - @local_schedule_0 is DFIR, as the pipeline emits it. It declares -1, -6
//   and -7: the lowest id in use is -7, in a program rather than the kernel,
//   and -4 and -5 are unused.
// - @reads_declared_arg and @reads_undeclared_arg are KTIR, each a named
//   program module with a declaration and a call in the kernel.
// - The kernel declares %arg0 as -1. Only the kernel calls programs, and each
//   program calls only its own body.
//
// @local_schedule_0 comes through as it went in. Each KTIR program is
// scheduled as on a first run, and the ids it adds are numbered below the
// lowest id in use, -7, not after the three ids in use. Running the output
// through the pipeline again changes nothing, so both runs' outputs are
// checked the same way.
//
// Every call, symbol.create_id and symbol.create_symbol is checked, and any
// other fails the test, as does any KTIR (ktdp or linalg) op left in the output.
//
// The second run reads from stdin, where the device's relative import is
// resolved from the working directory, hence the cd.
// RUN: dataflow-scheduler-opt -ktir-to-dfir %s > %t.once.mlir
// RUN: FileCheck %s --implicit-check-not="call @" \
// RUN:   --implicit-check-not=symbol.create_id \
// RUN:   --implicit-check-not=symbol.create_symbol \
// RUN:   --implicit-check-not="{{ktdp\.[a-z_]+ }}" --implicit-check-not=linalg. \
// RUN:   < %t.once.mlir
// RUN: cd %S && dataflow-scheduler-opt -ktir-to-dfir < %t.once.mlir \
// RUN:   | FileCheck %s --implicit-check-not="call @" \
// RUN:       --implicit-check-not=symbol.create_id \
// RUN:       --implicit-check-not=symbol.create_symbol \
// RUN:       --implicit-check-not="{{ktdp\.[a-z_]+ }}" --implicit-check-not=linalg.

// The attributes @local_schedule_0 uses, defined at the top of the output.
// They are matched by content: their alias numbers depend on the whole module.
// CHECK-DAG: #[[$ATTR_0:.+]] = affine_map<(d0, d1, d2) -> (d0 * 4096 + d1 * 64 + d2)>
// CHECK-DAG: #[[$ATTR_1:.+]] = affine_map<(d0, d1, d2, d3, d4) -> (d0 * 128 + d1 * 64 + d2 * 64 + d3 * 64 + d4)>
// CHECK-DAG: #[[$ATTR_2:.+]] = affine_map<(d0, d1, d2) -> (d0, d1, d2)>
// CHECK-DAG: #[[$ATTR_3:.+]] = affine_map<(d0) -> (0, 0, d0 * 32)>
// CHECK-DAG: #[[$ATTR_4:.+]] = affine_map<(d0, d1, d2, d3, d4) -> (d0, d1, d2, d3, d4)>
// CHECK-DAG: #[[$ATTR_5:.+]] = affine_map<(d0) -> (0, 0, 0, 0, d0 * 32)>
// CHECK-DAG: #[[$ATTR_6:.+]] = affine_map<(d0) -> (d0)>
// CHECK-DAG: #[[$ATTR_7:.+]] = affine_map<(d0, d1, d2, d3, d4, d5) -> (d0 * 128 + d1 * 64 + d2 * 64 + d3 * 64 + d4 * 64 + d5)>
// CHECK-DAG: #[[$ATTR_8:.+]] = affine_map<(d0, d1, d2, d3, d4, d5) -> (d0, d1, d2, d3, d4, d5)>
// CHECK-DAG: #[[$ATTR_9:.+]] = affine_map<(d0, d1, d2, d3) -> (d0 * 24576 + d1 * 4096 + d2 * 64 + d3)>
// CHECK-DAG: #[[$ATTR_10:.+]] = affine_map<(d0) -> (0, 0, 0, 0, 0, d0 * 32)>
// CHECK-DAG: #[[$ATTR_11:.+]] = affine_map<(d0, d1, d2, d3) -> (d0, d1, d2, d3)>
// CHECK-DAG: #[[$ATTR_12:.+]] = affine_map<(d0) -> (0, 0, 0, d0 * 32)>
// CHECK-DAG: #[[$ATTR_13:.+]] = affine_set<(d0, d1, d2) : (d0 == 0, d1 == 0, d2 >= 0, -d2 + 31 >= 0)>
// CHECK-DAG: #[[$ATTR_14:.+]] = affine_set<(d0, d1, d2, d3, d4) : (d0 == 0, d1 == 0, d2 == 0, d3 == 0, d4 >= 0, -d4 + 31 >= 0)>
// CHECK-DAG: #[[$ATTR_15:.+]] = affine_set<(d0) : (d0 >= 0, -d0 + 1 >= 0)>
// CHECK-DAG: #[[$ATTR_16:.+]] = affine_set<(d0, d1, d2, d3, d4) : (d0 == 0, d1 == 0, d2 == 0, d3 == 0, d4 >= 0, -d4 + 63 >= 0)>
// CHECK-DAG: #[[$ATTR_17:.+]] = affine_set<(d0, d1, d2, d3, d4, d5) : (d0 == 0, d1 == 0, d2 == 0, d3 == 0, d4 == 0, d5 >= 0, -d5 + 63 >= 0)>
// CHECK-DAG: #[[$ATTR_18:.+]] = affine_set<(d0, d1, d2, d3, d4, d5) : (d0 == 0, d1 == 0, d2 == 0, d3 == 0, d4 == 0, d5 >= 0, -d5 + 31 >= 0)>
// CHECK-DAG: #[[$ATTR_19:.+]] = affine_set<(d0, d1, d2, d3) : (d0 == 0, d1 == 0, d2 == 0, d3 >= 0, -d3 + 31 >= 0)>

// @reads_declared_arg gets %arg0, which the kernel declares as -1: it keeps -1
// and is not declared again. @reads_undeclared_arg gets %arg1, which has no
// declaration: the kernel declares it as -8.
// CHECK-LABEL:   func.func @Add_155(
// CHECK-SAME:      %[[A0:.*]]: index, %[[A1:.*]]: index)
// CHECK-NEXT:      symbol.create_id %[[A1]] {symbol_id = -8 : si64} : index
// CHECK-NEXT:      symbol.create_id %[[A0]] {symbol_id = -1 : si64} : index
// CHECK-NEXT:      call @local_schedule_0(%[[A0]]) : (index) -> ()
// CHECK-NEXT:      call @reads_declared_arg(%[[A0]]) : (index) -> ()
// CHECK-NEXT:      call @reads_undeclared_arg(%[[A1]]) : (index) -> ()
// CHECK-NEXT:      return

// @local_schedule_0 as it went in, every line. It declares its base address
// for tile 0 and for tile 1, divided by 64, as -6 and -7, and its first unit
// loads from DDR at -6 on core 0 and -7 on core 1.
// CHECK-LABEL:   module @local_schedule_0 {
// CHECK-NEXT:           func.func private @local_schedule_0_body()
// CHECK-NEXT:           func.func @local_schedule_0(%[[VAL_0:.*]]: index) {
// CHECK-NEXT:             %[[CONSTANT_0:.*]] = arith.constant 64 : index
// CHECK-NEXT:             %[[CONSTANT_1:.*]] = arith.constant 49152 : index
// CHECK-NEXT:             symbol.create_id %[[VAL_0]] {symbol_id = -1 : si64} : index
// CHECK-NEXT:             %[[DIVSI_0:.*]] = arith.divsi %[[VAL_0]], %[[CONSTANT_0]] : index
// CHECK-NEXT:             symbol.create_id %[[DIVSI_0]] {symbol_id = -6 : si64} : index
// CHECK-NEXT:             %[[ADDI_0:.*]] = arith.addi %[[VAL_0]], %[[CONSTANT_1]] : index
// CHECK-NEXT:             %[[DIVSI_1:.*]] = arith.divsi %[[ADDI_0]], %[[CONSTANT_0]] : index
// CHECK-NEXT:             symbol.create_id %[[DIVSI_1]] {symbol_id = -7 : si64} : index
// CHECK-NEXT:             call @local_schedule_0_body() : () -> ()
// CHECK-NEXT:             return
// CHECK-NEXT:           }
// CHECK-NEXT:           module {
// CHECK-NEXT:             func.func @local_schedule_0_body() attributes {grid = [2]} {
// CHECK-NEXT:               %[[CONSTANT_2:.*]] = arith.constant 2304 : index
// CHECK-NEXT:               %[[CONSTANT_3:.*]] = arith.constant 128 : index
// CHECK-NEXT:               %[[CONSTANT_4:.*]] = arith.constant 1280 : index
// CHECK-NEXT:               %[[CONSTANT_5:.*]] = arith.constant 1024 : index
// CHECK-NEXT:               %[[CONSTANT_6:.*]] = arith.constant 768 : index
// CHECK-NEXT:               %[[CONSTANT_7:.*]] = arith.constant 512 : index
// CHECK-NEXT:               %[[CONSTANT_8:.*]] = arith.constant 256 : index
// CHECK-NEXT:               %[[CONSTANT_9:.*]] = arith.constant 113152 : index
// CHECK-NEXT:               %[[CONSTANT_10:.*]] = arith.constant 162304 : index
// CHECK-NEXT:               %[[CONSTANT_11:.*]] = arith.constant 2 : index
// CHECK-NEXT:               %[[CONSTANT_12:.*]] = arith.constant 3 : index
// CHECK-NEXT:               %[[CONSTANT_13:.*]] = arith.constant 32 : index
// CHECK-NEXT:               %[[CONSTANT_14:.*]] = arith.constant 1 : index
// CHECK-NEXT:               %[[CONSTANT_15:.*]] = arith.constant 0 : index
// CHECK-NEXT:               %[[GET_UNIT_0:.*]] = dataflow.get_unit {core = 0 : i32, corelet = 0 : i32, name = "C0-mnilu", type = "mnilu"} : index
// CHECK-NEXT:               %[[GET_UNIT_1:.*]] = dataflow.get_unit {core = 1 : i32, corelet = 0 : i32, name = "C1-mnilu", type = "mnilu"} : index
// CHECK-NEXT:               %[[GET_UNIT_2:.*]] = dataflow.get_unit {core = 0 : i32, corelet = 0 : i32, name = "C0-mnisu", type = "mnisu"} : index
// CHECK-NEXT:               %[[GET_UNIT_3:.*]] = dataflow.get_unit {core = 1 : i32, corelet = 0 : i32, name = "C1-mnisu", type = "mnisu"} : index
// CHECK-NEXT:               %[[GET_UNIT_4:.*]] = dataflow.get_unit {core = 0 : i32, corelet = 0 : i32, name = "C0-l1lu-CL0", type = "l1lu"} : index
// CHECK-NEXT:               %[[GET_UNIT_5:.*]] = dataflow.get_unit {core = 1 : i32, corelet = 0 : i32, name = "C1-l1lu-CL0", type = "l1lu"} : index
// CHECK-NEXT:               %[[GET_UNIT_6:.*]] = dataflow.get_unit {core = 0 : i32, corelet = 1 : i32, name = "C0-l1lu-CL1", type = "l1lu"} : index
// CHECK-NEXT:               %[[GET_UNIT_7:.*]] = dataflow.get_unit {core = 1 : i32, corelet = 1 : i32, name = "C1-l1lu-CL1", type = "l1lu"} : index
// CHECK-NEXT:               %[[GET_UNIT_8:.*]] = dataflow.get_unit {core = 0 : i32, corelet = 0 : i32, name = "C0-sfu-CL0", type = "sfu"} : index
// CHECK-NEXT:               %[[GET_UNIT_9:.*]] = dataflow.get_unit {core = 1 : i32, corelet = 0 : i32, name = "C1-sfu-CL0", type = "sfu"} : index
// CHECK-NEXT:               %[[GET_UNIT_10:.*]] = dataflow.get_unit {core = 0 : i32, corelet = 1 : i32, name = "C0-sfu-CL1", type = "sfu"} : index
// CHECK-NEXT:               %[[GET_UNIT_11:.*]] = dataflow.get_unit {core = 1 : i32, corelet = 1 : i32, name = "C1-sfu-CL1", type = "sfu"} : index
// CHECK-NEXT:               %[[GET_UNIT_12:.*]] = dataflow.get_unit {core = 0 : i32, corelet = 0 : i32, name = "C0-l1su-CL0", type = "l1su"} : index
// CHECK-NEXT:               %[[GET_UNIT_13:.*]] = dataflow.get_unit {core = 1 : i32, corelet = 0 : i32, name = "C1-l1su-CL0", type = "l1su"} : index
// CHECK-NEXT:               %[[GET_UNIT_14:.*]] = dataflow.get_unit {core = 0 : i32, corelet = 1 : i32, name = "C0-l1su-CL1", type = "l1su"} : index
// CHECK-NEXT:               %[[GET_UNIT_15:.*]] = dataflow.get_unit {core = 1 : i32, corelet = 1 : i32, name = "C1-l1su-CL1", type = "l1su"} : index
// CHECK-NEXT:               %[[GET_UNIT_16:.*]] = dataflow.get_unit {name = "ddr", type = "ddr"} : index
// CHECK-NEXT:               %[[GET_UNIT_17:.*]] = dataflow.get_unit {core = 0 : i32, name = "C0-l1", type = "l1"} : index
// CHECK-NEXT:               %[[GET_UNIT_18:.*]] = dataflow.get_unit {core = 1 : i32, name = "C1-l1", type = "l1"} : index
// CHECK-NEXT:               dataflow.program_unit iter_arg : %[[VAL_1:.*]] -> (%[[GET_UNIT_0]], %[[GET_UNIT_1]]) : {
// CHECK-NEXT:                 %[[DEF_IMMUTABLE_MAPPING_0:.*]] = uniform.def_immutable_mapping({{\[}}%[[GET_UNIT_0]] -> %[[GET_UNIT_17]]], {{\[}}%[[GET_UNIT_1]] -> %[[GET_UNIT_18]]]):index
// CHECK-NEXT:                 %[[QUERY_MAP_0:.*]] = uniform.query_map(map:%[[DEF_IMMUTABLE_MAPPING_0]], key:%[[VAL_1]]) : index
// CHECK-NEXT:                 %[[CREATE_SYMBOL_0:.*]] = symbol.create_symbol {SymbolId = -6 : i64} : index
// CHECK-NEXT:                 %[[CREATE_SYMBOL_1:.*]] = symbol.create_symbol {SymbolId = -7 : i64} : index
// CHECK-NEXT:                 %[[DEF_IMMUTABLE_MAPPING_1:.*]] = uniform.def_immutable_mapping({{\[}}%[[GET_UNIT_0]] -> %[[CREATE_SYMBOL_0]]], {{\[}}%[[GET_UNIT_1]] -> %[[CREATE_SYMBOL_1]]]):index
// CHECK-NEXT:                 %[[QUERY_MAP_1:.*]] = uniform.query_map(map:%[[DEF_IMMUTABLE_MAPPING_1]], key:%[[VAL_1]]) : index
// CHECK-NEXT:                 %[[GET_LOGICAL_MEMORY_VIEW_0:.*]] = dataflow.get_logical_memory_view %[[GET_UNIT_16]], %[[QUERY_MAP_1]] {layout_map = #[[$ATTR_0]]} : index, index, memref<6x64x64xf16>
// CHECK-NEXT:                 %[[GET_LOGICAL_MEMORY_VIEW_1:.*]] = dataflow.get_logical_memory_view %[[GET_UNIT_16]], %[[CONSTANT_9]] {layout_map = #[[$ATTR_0]]} : index, index, memref<6x64x64xf16>
// CHECK-NEXT:                 %[[FOR_0:.*]]:2 = scf.for %[[VAL_2:.*]] = %[[CONSTANT_15]] to %[[CONSTANT_12]] step %[[CONSTANT_14]] iter_args(%[[VAL_3:.*]] = %[[CONSTANT_6]], %[[VAL_4:.*]] = %[[CONSTANT_8]]) -> (index, index) {
// CHECK-NEXT:                   %[[FOR_1:.*]]:2 = scf.for %[[VAL_5:.*]] = %[[CONSTANT_15]] to %[[CONSTANT_13]] step %[[CONSTANT_14]] iter_args(%[[VAL_6:.*]] = %[[VAL_3]], %[[VAL_7:.*]] = %[[VAL_4]]) -> (index, index) {
// CHECK-NEXT:                     %[[SUBI_0:.*]] = arith.subi %[[CONSTANT_8]], %[[VAL_7]] : index
// CHECK-NEXT:                     %[[SUBI_1:.*]] = arith.subi %[[CONSTANT_4]], %[[VAL_6]] : index
// CHECK-NEXT:                     %[[GET_LOGICAL_MEMORY_VIEW_2:.*]] = dataflow.get_logical_memory_view %[[QUERY_MAP_0]], %[[SUBI_0]] {layout_map = #[[$ATTR_1]]} : index, index, memref<2x2x1x1x64xf16>
// CHECK-NEXT:                     %[[GET_LOGICAL_MEMORY_VIEW_3:.*]] = dataflow.get_logical_memory_view %[[QUERY_MAP_0]], %[[SUBI_1]] {layout_map = #[[$ATTR_1]]} : index, index, memref<2x2x1x1x64xf16>
// CHECK-NEXT:                     scf.for %[[VAL_8:.*]] = %[[CONSTANT_15]] to %[[CONSTANT_11]] step %[[CONSTANT_14]] {
// CHECK-NEXT:                       scf.for %[[VAL_9:.*]] = %[[CONSTANT_15]] to %[[CONSTANT_11]] step %[[CONSTANT_14]] {
// CHECK-NEXT:                         agen.composite_load_and_store src:%[[GET_LOGICAL_MEMORY_VIEW_0]]{{\[}}%[[VAL_2]] * 2 + %[[VAL_8]], %[[VAL_5]] * 2 + %[[VAL_9]], 0] dst:%[[GET_LOGICAL_MEMORY_VIEW_2]]{{\[}}%[[VAL_8]], %[[VAL_9]], 0, 0, 0]
// CHECK-NEXT:                          time_symbols(), load_iv(%[[VAL_10:.*]]:vector<32xf16>)
// CHECK-NEXT:                          {load_order = #[[$ATTR_2]], load_set = #[[$ATTR_13]], load_time_addr_map = #[[$ATTR_3]], store_order = #[[$ATTR_4]], store_set = #[[$ATTR_14]], store_time_addr_map = #[[$ATTR_5]], time_order = #[[$ATTR_6]], time_set = #[[$ATTR_15]]}
// CHECK-NEXT:                         {
// CHECK-NEXT:                           agen.yield
// CHECK-NEXT:                         } : memref<6x64x64xf16>, memref<2x2x1x1x64xf16>
// CHECK-NEXT:                         agen.composite_load_and_store src:%[[GET_LOGICAL_MEMORY_VIEW_1]]{{\[}}%[[VAL_2]] * 2 + %[[VAL_8]], %[[VAL_5]] * 2 + %[[VAL_9]], 0] dst:%[[GET_LOGICAL_MEMORY_VIEW_3]]{{\[}}%[[VAL_8]], %[[VAL_9]], 0, 0, 0]
// CHECK-NEXT:                          time_symbols(), load_iv(%[[VAL_10]]:vector<32xf16>)
// CHECK-NEXT:                          {load_order = #[[$ATTR_2]], load_set = #[[$ATTR_13]], load_time_addr_map = #[[$ATTR_3]], store_order = #[[$ATTR_4]], store_set = #[[$ATTR_14]], store_time_addr_map = #[[$ATTR_5]], time_order = #[[$ATTR_6]], time_set = #[[$ATTR_15]]}
// CHECK-NEXT:                         {
// CHECK-NEXT:                           agen.yield
// CHECK-NEXT:                         } : memref<6x64x64xf16>, memref<2x2x1x1x64xf16>
// CHECK-NEXT:                       }
// CHECK-NEXT:                     }
// CHECK-NEXT:                     %[[DEF_IMMUTABLE_MAPPING_2:.*]] = uniform.def_immutable_mapping({{\[}}%[[GET_UNIT_0]] -> %[[GET_UNIT_4]]], {{\[}}%[[GET_UNIT_1]] -> %[[GET_UNIT_5]]]):index
// CHECK-NEXT:                     %[[QUERY_MAP_2:.*]] = uniform.query_map(map:%[[DEF_IMMUTABLE_MAPPING_2]], key:%[[VAL_1]]) : index
// CHECK-NEXT:                     %[[DEF_IMMUTABLE_MAPPING_3:.*]] = uniform.def_immutable_mapping({{\[}}%[[GET_UNIT_0]] -> %[[GET_UNIT_6]]], {{\[}}%[[GET_UNIT_1]] -> %[[GET_UNIT_7]]]):index
// CHECK-NEXT:                     %[[QUERY_MAP_3:.*]] = uniform.query_map(map:%[[DEF_IMMUTABLE_MAPPING_3]], key:%[[VAL_1]]) : index
// CHECK-NEXT:                     dataflow.sync_send %[[QUERY_MAP_2]] {wait_immediately_for_async_transfers = true} : index
// CHECK-NEXT:                     dataflow.sync_send %[[QUERY_MAP_3]] {wait_immediately_for_async_transfers = true} : index
// CHECK-NEXT:                     dataflow.sync_recv %[[QUERY_MAP_2]] : index
// CHECK-NEXT:                     dataflow.sync_recv %[[QUERY_MAP_3]] : index
// CHECK-NEXT:                     scf.yield %[[SUBI_1]], %[[SUBI_0]] : index, index
// CHECK-NEXT:                   }
// CHECK-NEXT:                   scf.yield %[[VAL_11:.*]]#0, %[[VAL_11]]#1 : index, index
// CHECK-NEXT:                 }
// CHECK-NEXT:               }
// CHECK-NEXT:               dataflow.program_unit iter_arg : %[[VAL_12:.*]] -> (%[[GET_UNIT_4]], %[[GET_UNIT_5]], %[[GET_UNIT_6]], %[[GET_UNIT_7]]) : {
// CHECK-NEXT:                 %[[DEF_IMMUTABLE_MAPPING_4:.*]] = uniform.def_immutable_mapping({{\[}}%[[GET_UNIT_4]] -> %[[GET_UNIT_17]]], {{\[}}%[[GET_UNIT_5]] -> %[[GET_UNIT_18]]], {{\[}}%[[GET_UNIT_6]] -> %[[GET_UNIT_17]]], {{\[}}%[[GET_UNIT_7]] -> %[[GET_UNIT_18]]]):index
// CHECK-NEXT:                 %[[QUERY_MAP_4:.*]] = uniform.query_map(map:%[[DEF_IMMUTABLE_MAPPING_4]], key:%[[VAL_12]]) : index
// CHECK-NEXT:                 %[[FOR_2:.*]]:2 = scf.for %[[VAL_13:.*]] = %[[CONSTANT_15]] to %[[CONSTANT_12]] step %[[CONSTANT_14]] iter_args(%[[VAL_14:.*]] = %[[CONSTANT_7]], %[[VAL_15:.*]] = %[[CONSTANT_15]]) -> (index, index) {
// CHECK-NEXT:                   %[[FOR_3:.*]]:2 = scf.for %[[VAL_16:.*]] = %[[CONSTANT_15]] to %[[CONSTANT_13]] step %[[CONSTANT_14]] iter_args(%[[VAL_17:.*]] = %[[VAL_14]], %[[VAL_18:.*]] = %[[VAL_15]]) -> (index, index) {
// CHECK-NEXT:                     %[[DEF_IMMUTABLE_MAPPING_5:.*]] = uniform.def_immutable_mapping({{\[}}%[[GET_UNIT_4]] -> %[[CONSTANT_15]]], {{\[}}%[[GET_UNIT_5]] -> %[[CONSTANT_15]]], {{\[}}%[[GET_UNIT_6]] -> %[[CONSTANT_3]]], {{\[}}%[[GET_UNIT_7]] -> %[[CONSTANT_3]]]):index
// CHECK-NEXT:                     %[[QUERY_MAP_5:.*]] = uniform.query_map(map:%[[DEF_IMMUTABLE_MAPPING_5]], key:%[[VAL_12]]) : index
// CHECK-NEXT:                     %[[ADDI_1:.*]] = arith.addi %[[VAL_18]], %[[QUERY_MAP_5]] : index
// CHECK-NEXT:                     %[[GET_LOGICAL_MEMORY_VIEW_4:.*]] = dataflow.get_logical_memory_view %[[QUERY_MAP_4]], %[[ADDI_1]] {layout_map = #[[$ATTR_1]]} : index, index, memref<2x2x1x1x64xf16>
// CHECK-NEXT:                     %[[DEF_IMMUTABLE_MAPPING_6:.*]] = uniform.def_immutable_mapping({{\[}}%[[GET_UNIT_4]] -> %[[CONSTANT_15]]], {{\[}}%[[GET_UNIT_5]] -> %[[CONSTANT_15]]], {{\[}}%[[GET_UNIT_6]] -> %[[CONSTANT_3]]], {{\[}}%[[GET_UNIT_7]] -> %[[CONSTANT_3]]]):index
// CHECK-NEXT:                     %[[QUERY_MAP_6:.*]] = uniform.query_map(map:%[[DEF_IMMUTABLE_MAPPING_6]], key:%[[VAL_12]]) : index
// CHECK-NEXT:                     %[[ADDI_2:.*]] = arith.addi %[[VAL_17]], %[[QUERY_MAP_6]] : index
// CHECK-NEXT:                     %[[GET_LOGICAL_MEMORY_VIEW_5:.*]] = dataflow.get_logical_memory_view %[[QUERY_MAP_4]], %[[ADDI_2]] {layout_map = #[[$ATTR_1]]} : index, index, memref<2x2x1x1x64xf16>
// CHECK-NEXT:                     %[[DEF_IMMUTABLE_MAPPING_7:.*]] = uniform.def_immutable_mapping({{\[}}%[[GET_UNIT_4]] -> %[[GET_UNIT_0]]], {{\[}}%[[GET_UNIT_5]] -> %[[GET_UNIT_1]]], {{\[}}%[[GET_UNIT_6]] -> %[[GET_UNIT_0]]], {{\[}}%[[GET_UNIT_7]] -> %[[GET_UNIT_1]]]):index
// CHECK-NEXT:                     %[[QUERY_MAP_7:.*]] = uniform.query_map(map:%[[DEF_IMMUTABLE_MAPPING_7]], key:%[[VAL_12]]) : index
// CHECK-NEXT:                     dataflow.sync_send %[[QUERY_MAP_7]] {wait_immediately_for_async_transfers = true} : index
// CHECK-NEXT:                     dataflow.sync_recv %[[QUERY_MAP_7]] : index
// CHECK-NEXT:                     scf.for %[[VAL_19:.*]] = %[[CONSTANT_15]] to %[[CONSTANT_11]] step %[[CONSTANT_14]] {
// CHECK-NEXT:                       %[[VECTOR_LOAD_0:.*]] = agen.vector_load %[[GET_LOGICAL_MEMORY_VIEW_4]]{{\[}}%[[CONSTANT_15]], %[[VAL_19]], 0, 0, 0] {load_order = #[[$ATTR_4]], load_set = #[[$ATTR_16]]} : memref<2x2x1x1x64xf16>, vector<64xf16>
// CHECK-NEXT:                       %[[DEF_IMMUTABLE_MAPPING_8:.*]] = uniform.def_immutable_mapping({{\[}}%[[GET_UNIT_4]] -> %[[GET_UNIT_8]]], {{\[}}%[[GET_UNIT_5]] -> %[[GET_UNIT_9]]], {{\[}}%[[GET_UNIT_6]] -> %[[GET_UNIT_10]]], {{\[}}%[[GET_UNIT_7]] -> %[[GET_UNIT_11]]]):index
// CHECK-NEXT:                       %[[QUERY_MAP_8:.*]] = uniform.query_map(map:%[[DEF_IMMUTABLE_MAPPING_8]], key:%[[VAL_12]]) : index
// CHECK-NEXT:                       dataflow.send %[[QUERY_MAP_8]], %[[VECTOR_LOAD_0]] : vector<64xf16>
// CHECK-NEXT:                       %[[VECTOR_LOAD_1:.*]] = agen.vector_load %[[GET_LOGICAL_MEMORY_VIEW_5]]{{\[}}%[[CONSTANT_15]], %[[VAL_19]], 0, 0, 0] {load_order = #[[$ATTR_4]], load_set = #[[$ATTR_16]]} : memref<2x2x1x1x64xf16>, vector<64xf16>
// CHECK-NEXT:                       %[[DEF_IMMUTABLE_MAPPING_9:.*]] = uniform.def_immutable_mapping({{\[}}%[[GET_UNIT_4]] -> %[[GET_UNIT_8]]], {{\[}}%[[GET_UNIT_5]] -> %[[GET_UNIT_9]]], {{\[}}%[[GET_UNIT_6]] -> %[[GET_UNIT_10]]], {{\[}}%[[GET_UNIT_7]] -> %[[GET_UNIT_11]]]):index
// CHECK-NEXT:                       %[[QUERY_MAP_9:.*]] = uniform.query_map(map:%[[DEF_IMMUTABLE_MAPPING_9]], key:%[[VAL_12]]) : index
// CHECK-NEXT:                       dataflow.send %[[QUERY_MAP_9]], %[[VECTOR_LOAD_1]] : vector<64xf16>
// CHECK-NEXT:                     }
// CHECK-NEXT:                     %[[SUBI_2:.*]] = arith.subi %[[CONSTANT_4]], %[[VAL_17]] : index
// CHECK-NEXT:                     %[[SUBI_3:.*]] = arith.subi %[[CONSTANT_8]], %[[VAL_18]] : index
// CHECK-NEXT:                     scf.yield %[[SUBI_2]], %[[SUBI_3]] : index, index
// CHECK-NEXT:                   }
// CHECK-NEXT:                   scf.yield %[[VAL_20:.*]]#0, %[[VAL_20]]#1 : index, index
// CHECK-NEXT:                 }
// CHECK-NEXT:               }
// CHECK-NEXT:               dataflow.program_unit iter_arg : %[[VAL_21:.*]] -> (%[[GET_UNIT_8]], %[[GET_UNIT_9]], %[[GET_UNIT_10]], %[[GET_UNIT_11]]) : {
// CHECK-NEXT:                 scf.for %[[VAL_22:.*]] = %[[CONSTANT_15]] to %[[CONSTANT_12]] step %[[CONSTANT_14]] {
// CHECK-NEXT:                   scf.for %[[VAL_23:.*]] = %[[CONSTANT_15]] to %[[CONSTANT_13]] step %[[CONSTANT_14]] {
// CHECK-NEXT:                     scf.for %[[VAL_24:.*]] = %[[CONSTANT_15]] to %[[CONSTANT_11]] step %[[CONSTANT_14]] {
// CHECK-NEXT:                       %[[DEF_IMMUTABLE_MAPPING_10:.*]] = uniform.def_immutable_mapping({{\[}}%[[GET_UNIT_8]] -> %[[GET_UNIT_4]]], {{\[}}%[[GET_UNIT_9]] -> %[[GET_UNIT_5]]], {{\[}}%[[GET_UNIT_10]] -> %[[GET_UNIT_6]]], {{\[}}%[[GET_UNIT_11]] -> %[[GET_UNIT_7]]]):index
// CHECK-NEXT:                       %[[QUERY_MAP_10:.*]] = uniform.query_map(map:%[[DEF_IMMUTABLE_MAPPING_10]], key:%[[VAL_21]]) : index
// CHECK-NEXT:                       %[[RECEIVE_0:.*]] = dataflow.receive %[[QUERY_MAP_10]] : vector<64xf16>
// CHECK-NEXT:                       %[[DEF_IMMUTABLE_MAPPING_11:.*]] = uniform.def_immutable_mapping({{\[}}%[[GET_UNIT_8]] -> %[[GET_UNIT_4]]], {{\[}}%[[GET_UNIT_9]] -> %[[GET_UNIT_5]]], {{\[}}%[[GET_UNIT_10]] -> %[[GET_UNIT_6]]], {{\[}}%[[GET_UNIT_11]] -> %[[GET_UNIT_7]]]):index
// CHECK-NEXT:                       %[[QUERY_MAP_11:.*]] = uniform.query_map(map:%[[DEF_IMMUTABLE_MAPPING_11]], key:%[[VAL_21]]) : index
// CHECK-NEXT:                       %[[RECEIVE_1:.*]] = dataflow.receive %[[QUERY_MAP_11]] : vector<64xf16>
// CHECK-NEXT:                       %[[BINARY_0:.*]] = vectorchain.binary %[[RECEIVE_0]], %[[RECEIVE_1]] {binary_op = #vectorchain<binary_operator add>, op_specific_map = #[[$ATTR_6]]} : vector<64xf16>, vector<64xf16>, vector<64xf16>
// CHECK-NEXT:                       %[[DEF_IMMUTABLE_MAPPING_12:.*]] = uniform.def_immutable_mapping({{\[}}%[[GET_UNIT_8]] -> %[[GET_UNIT_12]]], {{\[}}%[[GET_UNIT_9]] -> %[[GET_UNIT_13]]], {{\[}}%[[GET_UNIT_10]] -> %[[GET_UNIT_14]]], {{\[}}%[[GET_UNIT_11]] -> %[[GET_UNIT_15]]]):index
// CHECK-NEXT:                       %[[QUERY_MAP_12:.*]] = uniform.query_map(map:%[[DEF_IMMUTABLE_MAPPING_12]], key:%[[VAL_21]]) : index
// CHECK-NEXT:                       dataflow.send %[[QUERY_MAP_12]], %[[BINARY_0]] : vector<64xf16>
// CHECK-NEXT:                     }
// CHECK-NEXT:                   }
// CHECK-NEXT:                 }
// CHECK-NEXT:               }
// CHECK-NEXT:               dataflow.program_unit iter_arg : %[[VAL_25:.*]] -> (%[[GET_UNIT_12]], %[[GET_UNIT_13]], %[[GET_UNIT_14]], %[[GET_UNIT_15]]) : {
// CHECK-NEXT:                 %[[DEF_IMMUTABLE_MAPPING_13:.*]] = uniform.def_immutable_mapping({{\[}}%[[GET_UNIT_12]] -> %[[GET_UNIT_17]]], {{\[}}%[[GET_UNIT_13]] -> %[[GET_UNIT_18]]], {{\[}}%[[GET_UNIT_14]] -> %[[GET_UNIT_17]]], {{\[}}%[[GET_UNIT_15]] -> %[[GET_UNIT_18]]]):index
// CHECK-NEXT:                 %[[QUERY_MAP_13:.*]] = uniform.query_map(map:%[[DEF_IMMUTABLE_MAPPING_13]], key:%[[VAL_25]]) : index
// CHECK-NEXT:                 %[[FOR_4:.*]] = scf.for %[[VAL_26:.*]] = %[[CONSTANT_15]] to %[[CONSTANT_12]] step %[[CONSTANT_14]] iter_args(%[[VAL_27:.*]] = %[[CONSTANT_5]]) -> (index) {
// CHECK-NEXT:                   %[[FOR_5:.*]] = scf.for %[[VAL_28:.*]] = %[[CONSTANT_15]] to %[[CONSTANT_13]] step %[[CONSTANT_14]] iter_args(%[[VAL_29:.*]] = %[[VAL_27]]) -> (index) {
// CHECK-NEXT:                     %[[DEF_IMMUTABLE_MAPPING_14:.*]] = uniform.def_immutable_mapping({{\[}}%[[GET_UNIT_12]] -> %[[CONSTANT_15]]], {{\[}}%[[GET_UNIT_13]] -> %[[CONSTANT_15]]], {{\[}}%[[GET_UNIT_14]] -> %[[CONSTANT_3]]], {{\[}}%[[GET_UNIT_15]] -> %[[CONSTANT_3]]]):index
// CHECK-NEXT:                     %[[QUERY_MAP_14:.*]] = uniform.query_map(map:%[[DEF_IMMUTABLE_MAPPING_14]], key:%[[VAL_25]]) : index
// CHECK-NEXT:                     %[[ADDI_3:.*]] = arith.addi %[[VAL_29]], %[[QUERY_MAP_14]] : index
// CHECK-NEXT:                     %[[GET_LOGICAL_MEMORY_VIEW_6:.*]] = dataflow.get_logical_memory_view %[[QUERY_MAP_13]], %[[ADDI_3]] {layout_map = #[[$ATTR_7]]} : index, index, memref<2x2x1x1x1x64xf16>
// CHECK-NEXT:                     scf.for %[[VAL_30:.*]] = %[[CONSTANT_15]] to %[[CONSTANT_11]] step %[[CONSTANT_14]] {
// CHECK-NEXT:                       %[[DEF_IMMUTABLE_MAPPING_15:.*]] = uniform.def_immutable_mapping({{\[}}%[[GET_UNIT_12]] -> %[[GET_UNIT_8]]], {{\[}}%[[GET_UNIT_13]] -> %[[GET_UNIT_9]]], {{\[}}%[[GET_UNIT_14]] -> %[[GET_UNIT_10]]], {{\[}}%[[GET_UNIT_15]] -> %[[GET_UNIT_11]]]):index
// CHECK-NEXT:                       %[[QUERY_MAP_15:.*]] = uniform.query_map(map:%[[DEF_IMMUTABLE_MAPPING_15]], key:%[[VAL_25]]) : index
// CHECK-NEXT:                       %[[RECEIVE_2:.*]] = dataflow.receive %[[QUERY_MAP_15]] : vector<64xf16>
// CHECK-NEXT:                       agen.vector_store %[[RECEIVE_2]], %[[GET_LOGICAL_MEMORY_VIEW_6]]{{\[}}%[[CONSTANT_15]], %[[VAL_30]], 0, 0, 0, 0] {store_order = #[[$ATTR_8]], store_set = #[[$ATTR_17]]} : memref<2x2x1x1x1x64xf16>, vector<64xf16>
// CHECK-NEXT:                     }
// CHECK-NEXT:                     %[[DEF_IMMUTABLE_MAPPING_16:.*]] = uniform.def_immutable_mapping({{\[}}%[[GET_UNIT_12]] -> %[[GET_UNIT_2]]], {{\[}}%[[GET_UNIT_13]] -> %[[GET_UNIT_3]]], {{\[}}%[[GET_UNIT_14]] -> %[[GET_UNIT_2]]], {{\[}}%[[GET_UNIT_15]] -> %[[GET_UNIT_3]]]):index
// CHECK-NEXT:                     %[[QUERY_MAP_16:.*]] = uniform.query_map(map:%[[DEF_IMMUTABLE_MAPPING_16]], key:%[[VAL_25]]) : index
// CHECK-NEXT:                     dataflow.sync_send %[[QUERY_MAP_16]] {wait_immediately_for_async_transfers = true} : index
// CHECK-NEXT:                     dataflow.sync_recv %[[QUERY_MAP_16]] : index
// CHECK-NEXT:                     %[[SUBI_4:.*]] = arith.subi %[[CONSTANT_2]], %[[VAL_29]] : index
// CHECK-NEXT:                     scf.yield %[[SUBI_4]] : index
// CHECK-NEXT:                   }
// CHECK-NEXT:                   scf.yield %[[FOR_5]] : index
// CHECK-NEXT:                 }
// CHECK-NEXT:               }
// CHECK-NEXT:               dataflow.program_unit iter_arg : %[[VAL_31:.*]] -> (%[[GET_UNIT_2]], %[[GET_UNIT_3]]) : {
// CHECK-NEXT:                 %[[DEF_IMMUTABLE_MAPPING_17:.*]] = uniform.def_immutable_mapping({{\[}}%[[GET_UNIT_2]] -> %[[GET_UNIT_17]]], {{\[}}%[[GET_UNIT_3]] -> %[[GET_UNIT_18]]]):index
// CHECK-NEXT:                 %[[QUERY_MAP_17:.*]] = uniform.query_map(map:%[[DEF_IMMUTABLE_MAPPING_17]], key:%[[VAL_31]]) : index
// CHECK-NEXT:                 %[[GET_LOGICAL_MEMORY_VIEW_7:.*]] = dataflow.get_logical_memory_view %[[GET_UNIT_16]], %[[CONSTANT_10]] {layout_map = #[[$ATTR_9]]} : index, index, memref<1x6x64x64xf16>
// CHECK-NEXT:                 %[[FOR_6:.*]] = scf.for %[[VAL_32:.*]] = %[[CONSTANT_15]] to %[[CONSTANT_12]] step %[[CONSTANT_14]] iter_args(%[[VAL_33:.*]] = %[[CONSTANT_4]]) -> (index) {
// CHECK-NEXT:                   %[[FOR_7:.*]] = scf.for %[[VAL_34:.*]] = %[[CONSTANT_15]] to %[[CONSTANT_13]] step %[[CONSTANT_14]] iter_args(%[[VAL_35:.*]] = %[[VAL_33]]) -> (index) {
// CHECK-NEXT:                     %[[SUBI_5:.*]] = arith.subi %[[CONSTANT_2]], %[[VAL_35]] : index
// CHECK-NEXT:                     %[[GET_LOGICAL_MEMORY_VIEW_8:.*]] = dataflow.get_logical_memory_view %[[QUERY_MAP_17]], %[[SUBI_5]] {layout_map = #[[$ATTR_7]]} : index, index, memref<2x2x1x1x1x64xf16>
// CHECK-NEXT:                     %[[DEF_IMMUTABLE_MAPPING_18:.*]] = uniform.def_immutable_mapping({{\[}}%[[GET_UNIT_2]] -> %[[GET_UNIT_12]]], {{\[}}%[[GET_UNIT_3]] -> %[[GET_UNIT_13]]]):index
// CHECK-NEXT:                     %[[QUERY_MAP_18:.*]] = uniform.query_map(map:%[[DEF_IMMUTABLE_MAPPING_18]], key:%[[VAL_31]]) : index
// CHECK-NEXT:                     %[[DEF_IMMUTABLE_MAPPING_19:.*]] = uniform.def_immutable_mapping({{\[}}%[[GET_UNIT_2]] -> %[[GET_UNIT_14]]], {{\[}}%[[GET_UNIT_3]] -> %[[GET_UNIT_15]]]):index
// CHECK-NEXT:                     %[[QUERY_MAP_19:.*]] = uniform.query_map(map:%[[DEF_IMMUTABLE_MAPPING_19]], key:%[[VAL_31]]) : index
// CHECK-NEXT:                     dataflow.sync_send %[[QUERY_MAP_18]] {wait_immediately_for_async_transfers = true} : index
// CHECK-NEXT:                     dataflow.sync_send %[[QUERY_MAP_19]] {wait_immediately_for_async_transfers = true} : index
// CHECK-NEXT:                     dataflow.sync_recv %[[QUERY_MAP_18]] : index
// CHECK-NEXT:                     dataflow.sync_recv %[[QUERY_MAP_19]] : index
// CHECK-NEXT:                     scf.for %[[VAL_36:.*]] = %[[CONSTANT_15]] to %[[CONSTANT_11]] step %[[CONSTANT_14]] {
// CHECK-NEXT:                       scf.for %[[VAL_37:.*]] = %[[CONSTANT_15]] to %[[CONSTANT_11]] step %[[CONSTANT_14]] {
// CHECK-NEXT:                         agen.composite_load_and_store src:%[[GET_LOGICAL_MEMORY_VIEW_8]]{{\[}}%[[VAL_36]], %[[VAL_37]], 0, 0, 0, 0] dst:%[[GET_LOGICAL_MEMORY_VIEW_7]][0, %[[VAL_32]] * 2 + %[[VAL_36]], %[[VAL_34]] * 2 + %[[VAL_37]], 0]
// CHECK-NEXT:                          time_symbols(), load_iv(%[[VAL_38:.*]]:vector<32xf16>)
// CHECK-NEXT:                          {load_order = #[[$ATTR_8]], load_set = #[[$ATTR_18]], load_time_addr_map = #[[$ATTR_10]], store_order = #[[$ATTR_11]], store_set = #[[$ATTR_19]], store_time_addr_map = #[[$ATTR_12]], time_order = #[[$ATTR_6]], time_set = #[[$ATTR_15]]}
// CHECK-NEXT:                         {
// CHECK-NEXT:                           agen.yield
// CHECK-NEXT:                         } : memref<2x2x1x1x1x64xf16>, memref<1x6x64x64xf16>
// CHECK-NEXT:                       }
// CHECK-NEXT:                     }
// CHECK-NEXT:                     scf.yield %[[SUBI_5]] : index
// CHECK-NEXT:                   }
// CHECK-NEXT:                   scf.yield %[[FOR_7]] : index
// CHECK-NEXT:                 }
// CHECK-NEXT:               }
// CHECK-NEXT:               return
// CHECK-NEXT:             }
// CHECK-NEXT:           }
// CHECK-NEXT:         }

// @reads_declared_arg declares its base address for tile 0 and for tile 1,
// divided by 64, as -9 and -10, and its first unit loads from DDR at -9 on
// core 0 and -10 on core 1. Its units are not wrapped again.
// CHECK-LABEL:   module @reads_declared_arg {
// CHECK:           func.func @reads_declared_arg(%[[DARG:.*]]: index) {
// CHECK-NEXT:        %[[DC64:.*]] = arith.constant 64 : index
// CHECK-NEXT:        %[[DC49152:.*]] = arith.constant 49152 : index
// CHECK-NEXT:        symbol.create_id %[[DARG]] {symbol_id = -1 : si64} : index
// CHECK-NEXT:        %[[DT0:.*]] = arith.divsi %[[DARG]], %[[DC64]] : index
// CHECK-NEXT:        symbol.create_id %[[DT0]] {symbol_id = -9 : si64} : index
// CHECK-NEXT:        %[[DADDR1:.*]] = arith.addi %[[DARG]], %[[DC49152]] : index
// CHECK-NEXT:        %[[DT1:.*]] = arith.divsi %[[DADDR1]], %[[DC64]] : index
// CHECK-NEXT:        symbol.create_id %[[DT1]] {symbol_id = -10 : si64} : index
// CHECK-NEXT:        call @reads_declared_arg_body() : () -> ()
// CHECK-NEXT:        return
// CHECK:           func.func @reads_declared_arg_body()
// CHECK-DAG:         %[[DMNILU0:.*]] = dataflow.get_unit {core = 0 : i32, corelet = 0 : i32, name = "C0-mnilu", type = "mnilu"} : index
// CHECK-DAG:         %[[DMNILU1:.*]] = dataflow.get_unit {core = 1 : i32, corelet = 0 : i32, name = "C1-mnilu", type = "mnilu"} : index
// CHECK-DAG:         %[[DDDR:.*]] = dataflow.get_unit {name = "ddr", type = "ddr"} : index
// CHECK:             dataflow.program_unit iter_arg : %[[DIT:.*]] -> (%[[DMNILU0]], %[[DMNILU1]]) : {
// CHECK:               %[[DS0:.*]] = symbol.create_symbol {SymbolId = -9 : i64} : index
// CHECK-NEXT:          %[[DS1:.*]] = symbol.create_symbol {SymbolId = -10 : i64} : index
// CHECK-NEXT:          %[[DMAP:.*]] = uniform.def_immutable_mapping([%[[DMNILU0]] -> %[[DS0]]], [%[[DMNILU1]] -> %[[DS1]]]):index
// CHECK-NEXT:          %[[DADDR:.*]] = uniform.query_map(map:%[[DMAP]], key:%[[DIT]]) : index
// CHECK-NEXT:          dataflow.get_logical_memory_view %[[DDDR]], %[[DADDR]]
// CHECK-COUNT-4:     dataflow.program_unit
// CHECK-NOT:         dataflow.program_unit

// @reads_undeclared_arg does the same from %arg1, with -11 and -12.
// CHECK-LABEL:   module @reads_undeclared_arg {
// CHECK:           func.func @reads_undeclared_arg(%[[UARG:.*]]: index) {
// CHECK-NEXT:        %[[UC64:.*]] = arith.constant 64 : index
// CHECK-NEXT:        %[[UC49152:.*]] = arith.constant 49152 : index
// CHECK-NEXT:        symbol.create_id %[[UARG]] {symbol_id = -8 : si64} : index
// CHECK-NEXT:        %[[UT0:.*]] = arith.divsi %[[UARG]], %[[UC64]] : index
// CHECK-NEXT:        symbol.create_id %[[UT0]] {symbol_id = -11 : si64} : index
// CHECK-NEXT:        %[[UADDR1:.*]] = arith.addi %[[UARG]], %[[UC49152]] : index
// CHECK-NEXT:        %[[UT1:.*]] = arith.divsi %[[UADDR1]], %[[UC64]] : index
// CHECK-NEXT:        symbol.create_id %[[UT1]] {symbol_id = -12 : si64} : index
// CHECK-NEXT:        call @reads_undeclared_arg_body() : () -> ()
// CHECK-NEXT:        return
// CHECK:           func.func @reads_undeclared_arg_body()
// CHECK-DAG:         %[[UMNILU0:.*]] = dataflow.get_unit {core = 0 : i32, corelet = 0 : i32, name = "C0-mnilu", type = "mnilu"} : index
// CHECK-DAG:         %[[UMNILU1:.*]] = dataflow.get_unit {core = 1 : i32, corelet = 0 : i32, name = "C1-mnilu", type = "mnilu"} : index
// CHECK-DAG:         %[[UDDR:.*]] = dataflow.get_unit {name = "ddr", type = "ddr"} : index
// CHECK:             dataflow.program_unit iter_arg : %[[UIT:.*]] -> (%[[UMNILU0]], %[[UMNILU1]]) : {
// CHECK:               %[[US0:.*]] = symbol.create_symbol {SymbolId = -11 : i64} : index
// CHECK-NEXT:          %[[US1:.*]] = symbol.create_symbol {SymbolId = -12 : i64} : index
// CHECK-NEXT:          %[[UMAP:.*]] = uniform.def_immutable_mapping([%[[UMNILU0]] -> %[[US0]]], [%[[UMNILU1]] -> %[[US1]]]):index
// CHECK-NEXT:          %[[UADDR:.*]] = uniform.query_map(map:%[[UMAP]], key:%[[UIT]]) : index
// CHECK-NEXT:          dataflow.get_logical_memory_view %[[UDDR]], %[[UADDR]]
// CHECK-COUNT-4:     dataflow.program_unit
// CHECK-NOT:         dataflow.program_unit

#map = affine_map<(d0, d1, d2) -> (d0 * 4096 + d1 * 64 + d2)>
#map1 = affine_map<(d0, d1, d2, d3, d4) -> (d0 * 128 + d1 * 64 + d2 * 64 + d3 * 64 + d4)>
#map2 = affine_map<(d0, d1, d2) -> (d0, d1, d2)>
#map3 = affine_map<(d0) -> (0, 0, d0 * 32)>
#map4 = affine_map<(d0, d1, d2, d3, d4) -> (d0, d1, d2, d3, d4)>
#map5 = affine_map<(d0) -> (0, 0, 0, 0, d0 * 32)>
#map6 = affine_map<(d0) -> (d0)>
#map7 = affine_map<(d0, d1, d2, d3, d4, d5) -> (d0 * 128 + d1 * 64 + d2 * 64 + d3 * 64 + d4 * 64 + d5)>
#map8 = affine_map<(d0, d1, d2, d3, d4, d5) -> (d0, d1, d2, d3, d4, d5)>
#map9 = affine_map<(d0, d1, d2, d3) -> (d0 * 24576 + d1 * 4096 + d2 * 64 + d3)>
#map10 = affine_map<(d0) -> (0, 0, 0, 0, 0, d0 * 32)>
#map11 = affine_map<(d0, d1, d2, d3) -> (d0, d1, d2, d3)>
#map12 = affine_map<(d0) -> (0, 0, 0, d0 * 32)>
#set = affine_set<(d0, d1, d2) : (d0 == 0, d1 == 0, d2 >= 0, -d2 + 31 >= 0)>
#set1 = affine_set<(d0, d1, d2, d3, d4) : (d0 == 0, d1 == 0, d2 == 0, d3 == 0, d4 >= 0, -d4 + 31 >= 0)>
#set2 = affine_set<(d0) : (d0 >= 0, -d0 + 1 >= 0)>
#set3 = affine_set<(d0, d1, d2, d3, d4) : (d0 == 0, d1 == 0, d2 == 0, d3 == 0, d4 >= 0, -d4 + 63 >= 0)>
#set4 = affine_set<(d0, d1, d2, d3, d4, d5) : (d0 == 0, d1 == 0, d2 == 0, d3 == 0, d4 == 0, d5 >= 0, -d5 + 63 >= 0)>
#set5 = affine_set<(d0, d1, d2, d3, d4, d5) : (d0 == 0, d1 == 0, d2 == 0, d3 == 0, d4 == 0, d5 >= 0, -d5 + 31 >= 0)>
#set6 = affine_set<(d0, d1, d2, d3) : (d0 == 0, d1 == 0, d2 == 0, d3 >= 0, -d3 + 31 >= 0)>
#k_map = affine_map<(d0, d1, d2) -> (d0, d1, d2)>
#k_map1 = affine_map<(d0, d1, d2, d3) -> (d1, d2, d3)>
#k_map2 = affine_map<(d0, d1, d2, d3) -> (d0, d1, d2, d3)>
#k_set = affine_set<(d0, d1, d2) : (d0 >= 0, -d0 + 5 >= 0, d1 >= 0, -d1 + 63 >= 0, d2 >= 0, -d2 + 63 >= 0)>
#k_set1 = affine_set<(d0, d1, d2, d3) : (d0 >= 0, -d0 >= 0, d1 >= 0, -d1 + 5 >= 0, d2 >= 0, -d2 + 63 >= 0, d3 >= 0, -d3 + 63 >= 0)>
module {
  module {
    func.func @Add_155(%arg0: index, %arg1: index) attributes {grid = [2]} {
      symbol.create_id %arg0 {symbol_id = -1 : si64} : index
      call @local_schedule_0(%arg0) : (index) -> ()
      call @reads_declared_arg(%arg0) : (index) -> ()
      call @reads_undeclared_arg(%arg1) : (index) -> ()
      return
    }
    func.func private @local_schedule_0(index)
    func.func private @reads_declared_arg(index)
    func.func private @reads_undeclared_arg(index)
  }
  ktdf_arch.device @sample_device attributes {mem_space_mapping = #ktdf_arch.map<#ktdp.memory_space<global> = "DDR", #ktdp.memory_space<ct_local> = "L1">} import("../Dialect/KTDFArch/sample_device.mlir")
  module @local_schedule_0 {
    func.func private @local_schedule_0_body()
    func.func @local_schedule_0(%arg0: index) {
      %c64 = arith.constant 64 : index
      %c49152 = arith.constant 49152 : index
      symbol.create_id %arg0 {symbol_id = -1 : si64} : index
      %0 = arith.divsi %arg0, %c64 : index
      symbol.create_id %0 {symbol_id = -6 : si64} : index
      %1 = arith.addi %arg0, %c49152 : index
      %2 = arith.divsi %1, %c64 : index
      symbol.create_id %2 {symbol_id = -7 : si64} : index
      call @local_schedule_0_body() : () -> ()
      return
    }
    module {
      func.func @local_schedule_0_body() attributes {grid = [2]} {
        %c2304 = arith.constant 2304 : index
        %c128 = arith.constant 128 : index
        %c1280 = arith.constant 1280 : index
        %c1024 = arith.constant 1024 : index
        %c768 = arith.constant 768 : index
        %c512 = arith.constant 512 : index
        %c256 = arith.constant 256 : index
        %c113152 = arith.constant 113152 : index
        %c162304 = arith.constant 162304 : index
        %c2 = arith.constant 2 : index
        %c3 = arith.constant 3 : index
        %c32 = arith.constant 32 : index
        %c1 = arith.constant 1 : index
        %c0 = arith.constant 0 : index
        %0 = dataflow.get_unit {core = 0 : i32, corelet = 0 : i32, name = "C0-mnilu", type = "mnilu"} : index
        %1 = dataflow.get_unit {core = 1 : i32, corelet = 0 : i32, name = "C1-mnilu", type = "mnilu"} : index
        %2 = dataflow.get_unit {core = 0 : i32, corelet = 0 : i32, name = "C0-mnisu", type = "mnisu"} : index
        %3 = dataflow.get_unit {core = 1 : i32, corelet = 0 : i32, name = "C1-mnisu", type = "mnisu"} : index
        %4 = dataflow.get_unit {core = 0 : i32, corelet = 0 : i32, name = "C0-l1lu-CL0", type = "l1lu"} : index
        %5 = dataflow.get_unit {core = 1 : i32, corelet = 0 : i32, name = "C1-l1lu-CL0", type = "l1lu"} : index
        %6 = dataflow.get_unit {core = 0 : i32, corelet = 1 : i32, name = "C0-l1lu-CL1", type = "l1lu"} : index
        %7 = dataflow.get_unit {core = 1 : i32, corelet = 1 : i32, name = "C1-l1lu-CL1", type = "l1lu"} : index
        %8 = dataflow.get_unit {core = 0 : i32, corelet = 0 : i32, name = "C0-sfu-CL0", type = "sfu"} : index
        %9 = dataflow.get_unit {core = 1 : i32, corelet = 0 : i32, name = "C1-sfu-CL0", type = "sfu"} : index
        %10 = dataflow.get_unit {core = 0 : i32, corelet = 1 : i32, name = "C0-sfu-CL1", type = "sfu"} : index
        %11 = dataflow.get_unit {core = 1 : i32, corelet = 1 : i32, name = "C1-sfu-CL1", type = "sfu"} : index
        %12 = dataflow.get_unit {core = 0 : i32, corelet = 0 : i32, name = "C0-l1su-CL0", type = "l1su"} : index
        %13 = dataflow.get_unit {core = 1 : i32, corelet = 0 : i32, name = "C1-l1su-CL0", type = "l1su"} : index
        %14 = dataflow.get_unit {core = 0 : i32, corelet = 1 : i32, name = "C0-l1su-CL1", type = "l1su"} : index
        %15 = dataflow.get_unit {core = 1 : i32, corelet = 1 : i32, name = "C1-l1su-CL1", type = "l1su"} : index
        %16 = dataflow.get_unit {name = "ddr", type = "ddr"} : index
        %17 = dataflow.get_unit {core = 0 : i32, name = "C0-l1", type = "l1"} : index
        %18 = dataflow.get_unit {core = 1 : i32, name = "C1-l1", type = "l1"} : index
        dataflow.program_unit iter_arg : %arg0 -> (%0, %1) : {
          %19 = uniform.def_immutable_mapping([%0 -> %17], [%1 -> %18]):index
          %20 = uniform.query_map(map:%19, key:%arg0) : index
          %21 = symbol.create_symbol {SymbolId = -6 : i64} : index
          %22 = symbol.create_symbol {SymbolId = -7 : i64} : index
          %23 = uniform.def_immutable_mapping([%0 -> %21], [%1 -> %22]):index
          %24 = uniform.query_map(map:%23, key:%arg0) : index
          %25 = dataflow.get_logical_memory_view %16, %24 {layout_map = #map} : index, index, memref<6x64x64xf16>
          %26 = dataflow.get_logical_memory_view %16, %c113152 {layout_map = #map} : index, index, memref<6x64x64xf16>
          %27:2 = scf.for %arg1 = %c0 to %c3 step %c1 iter_args(%arg2 = %c768, %arg3 = %c256) -> (index, index) {
            %28:2 = scf.for %arg4 = %c0 to %c32 step %c1 iter_args(%arg5 = %arg2, %arg6 = %arg3) -> (index, index) {
              %29 = arith.subi %c256, %arg6 : index
              %30 = arith.subi %c1280, %arg5 : index
              %31 = dataflow.get_logical_memory_view %20, %29 {layout_map = #map1} : index, index, memref<2x2x1x1x64xf16>
              %32 = dataflow.get_logical_memory_view %20, %30 {layout_map = #map1} : index, index, memref<2x2x1x1x64xf16>
              scf.for %arg7 = %c0 to %c2 step %c1 {
                scf.for %arg8 = %c0 to %c2 step %c1 {
                  agen.composite_load_and_store src:%25[%arg1 * 2 + %arg7, %arg4 * 2 + %arg8, 0] dst:%31[%arg7, %arg8, 0, 0, 0]
                   time_symbols(), load_iv(%arg9:vector<32xf16>)
                   {load_order = #map2, load_set = #set, load_time_addr_map = #map3, store_order = #map4, store_set = #set1, store_time_addr_map = #map5, time_order = #map6, time_set = #set2}
                  {
                    agen.yield
                  } : memref<6x64x64xf16>, memref<2x2x1x1x64xf16>
                  agen.composite_load_and_store src:%26[%arg1 * 2 + %arg7, %arg4 * 2 + %arg8, 0] dst:%32[%arg7, %arg8, 0, 0, 0]
                   time_symbols(), load_iv(%arg9:vector<32xf16>)
                   {load_order = #map2, load_set = #set, load_time_addr_map = #map3, store_order = #map4, store_set = #set1, store_time_addr_map = #map5, time_order = #map6, time_set = #set2}
                  {
                    agen.yield
                  } : memref<6x64x64xf16>, memref<2x2x1x1x64xf16>
                }
              }
              %33 = uniform.def_immutable_mapping([%0 -> %4], [%1 -> %5]):index
              %34 = uniform.query_map(map:%33, key:%arg0) : index
              %35 = uniform.def_immutable_mapping([%0 -> %6], [%1 -> %7]):index
              %36 = uniform.query_map(map:%35, key:%arg0) : index
              dataflow.sync_send %34 {wait_immediately_for_async_transfers = true} : index
              dataflow.sync_send %36 {wait_immediately_for_async_transfers = true} : index
              dataflow.sync_recv %34 : index
              dataflow.sync_recv %36 : index
              scf.yield %30, %29 : index, index
            }
            scf.yield %28#0, %28#1 : index, index
          }
        }
        dataflow.program_unit iter_arg : %arg0 -> (%4, %5, %6, %7) : {
          %19 = uniform.def_immutable_mapping([%4 -> %17], [%5 -> %18], [%6 -> %17], [%7 -> %18]):index
          %20 = uniform.query_map(map:%19, key:%arg0) : index
          %21:2 = scf.for %arg1 = %c0 to %c3 step %c1 iter_args(%arg2 = %c512, %arg3 = %c0) -> (index, index) {
            %22:2 = scf.for %arg4 = %c0 to %c32 step %c1 iter_args(%arg5 = %arg2, %arg6 = %arg3) -> (index, index) {
              %23 = uniform.def_immutable_mapping([%4 -> %c0], [%5 -> %c0], [%6 -> %c128], [%7 -> %c128]):index
              %24 = uniform.query_map(map:%23, key:%arg0) : index
              %25 = arith.addi %arg6, %24 : index
              %26 = dataflow.get_logical_memory_view %20, %25 {layout_map = #map1} : index, index, memref<2x2x1x1x64xf16>
              %27 = uniform.def_immutable_mapping([%4 -> %c0], [%5 -> %c0], [%6 -> %c128], [%7 -> %c128]):index
              %28 = uniform.query_map(map:%27, key:%arg0) : index
              %29 = arith.addi %arg5, %28 : index
              %30 = dataflow.get_logical_memory_view %20, %29 {layout_map = #map1} : index, index, memref<2x2x1x1x64xf16>
              %31 = uniform.def_immutable_mapping([%4 -> %0], [%5 -> %1], [%6 -> %0], [%7 -> %1]):index
              %32 = uniform.query_map(map:%31, key:%arg0) : index
              dataflow.sync_send %32 {wait_immediately_for_async_transfers = true} : index
              dataflow.sync_recv %32 : index
              scf.for %arg7 = %c0 to %c2 step %c1 {
                %35 = agen.vector_load %26[%c0, %arg7, 0, 0, 0] {load_order = #map4, load_set = #set3} : memref<2x2x1x1x64xf16>, vector<64xf16>
                %36 = uniform.def_immutable_mapping([%4 -> %8], [%5 -> %9], [%6 -> %10], [%7 -> %11]):index
                %37 = uniform.query_map(map:%36, key:%arg0) : index
                dataflow.send %37, %35 : vector<64xf16>
                %38 = agen.vector_load %30[%c0, %arg7, 0, 0, 0] {load_order = #map4, load_set = #set3} : memref<2x2x1x1x64xf16>, vector<64xf16>
                %39 = uniform.def_immutable_mapping([%4 -> %8], [%5 -> %9], [%6 -> %10], [%7 -> %11]):index
                %40 = uniform.query_map(map:%39, key:%arg0) : index
                dataflow.send %40, %38 : vector<64xf16>
              }
              %33 = arith.subi %c1280, %arg5 : index
              %34 = arith.subi %c256, %arg6 : index
              scf.yield %33, %34 : index, index
            }
            scf.yield %22#0, %22#1 : index, index
          }
        }
        dataflow.program_unit iter_arg : %arg0 -> (%8, %9, %10, %11) : {
          scf.for %arg1 = %c0 to %c3 step %c1 {
            scf.for %arg2 = %c0 to %c32 step %c1 {
              scf.for %arg3 = %c0 to %c2 step %c1 {
                %19 = uniform.def_immutable_mapping([%8 -> %4], [%9 -> %5], [%10 -> %6], [%11 -> %7]):index
                %20 = uniform.query_map(map:%19, key:%arg0) : index
                %21 = dataflow.receive %20 : vector<64xf16>
                %22 = uniform.def_immutable_mapping([%8 -> %4], [%9 -> %5], [%10 -> %6], [%11 -> %7]):index
                %23 = uniform.query_map(map:%22, key:%arg0) : index
                %24 = dataflow.receive %23 : vector<64xf16>
                %25 = vectorchain.binary %21, %24 {binary_op = #vectorchain<binary_operator add>, op_specific_map = #map6} : vector<64xf16>, vector<64xf16>, vector<64xf16>
                %26 = uniform.def_immutable_mapping([%8 -> %12], [%9 -> %13], [%10 -> %14], [%11 -> %15]):index
                %27 = uniform.query_map(map:%26, key:%arg0) : index
                dataflow.send %27, %25 : vector<64xf16>
              }
            }
          }
        }
        dataflow.program_unit iter_arg : %arg0 -> (%12, %13, %14, %15) : {
          %19 = uniform.def_immutable_mapping([%12 -> %17], [%13 -> %18], [%14 -> %17], [%15 -> %18]):index
          %20 = uniform.query_map(map:%19, key:%arg0) : index
          %21 = scf.for %arg1 = %c0 to %c3 step %c1 iter_args(%arg2 = %c1024) -> (index) {
            %22 = scf.for %arg3 = %c0 to %c32 step %c1 iter_args(%arg4 = %arg2) -> (index) {
              %23 = uniform.def_immutable_mapping([%12 -> %c0], [%13 -> %c0], [%14 -> %c128], [%15 -> %c128]):index
              %24 = uniform.query_map(map:%23, key:%arg0) : index
              %25 = arith.addi %arg4, %24 : index
              %26 = dataflow.get_logical_memory_view %20, %25 {layout_map = #map7} : index, index, memref<2x2x1x1x1x64xf16>
              scf.for %arg5 = %c0 to %c2 step %c1 {
                %30 = uniform.def_immutable_mapping([%12 -> %8], [%13 -> %9], [%14 -> %10], [%15 -> %11]):index
                %31 = uniform.query_map(map:%30, key:%arg0) : index
                %32 = dataflow.receive %31 : vector<64xf16>
                agen.vector_store %32, %26[%c0, %arg5, 0, 0, 0, 0] {store_order = #map8, store_set = #set4} : memref<2x2x1x1x1x64xf16>, vector<64xf16>
              }
              %27 = uniform.def_immutable_mapping([%12 -> %2], [%13 -> %3], [%14 -> %2], [%15 -> %3]):index
              %28 = uniform.query_map(map:%27, key:%arg0) : index
              dataflow.sync_send %28 {wait_immediately_for_async_transfers = true} : index
              dataflow.sync_recv %28 : index
              %29 = arith.subi %c2304, %arg4 : index
              scf.yield %29 : index
            }
            scf.yield %22 : index
          }
        }
        dataflow.program_unit iter_arg : %arg0 -> (%2, %3) : {
          %19 = uniform.def_immutable_mapping([%2 -> %17], [%3 -> %18]):index
          %20 = uniform.query_map(map:%19, key:%arg0) : index
          %21 = dataflow.get_logical_memory_view %16, %c162304 {layout_map = #map9} : index, index, memref<1x6x64x64xf16>
          %22 = scf.for %arg1 = %c0 to %c3 step %c1 iter_args(%arg2 = %c1280) -> (index) {
            %23 = scf.for %arg3 = %c0 to %c32 step %c1 iter_args(%arg4 = %arg2) -> (index) {
              %24 = arith.subi %c2304, %arg4 : index
              %25 = dataflow.get_logical_memory_view %20, %24 {layout_map = #map7} : index, index, memref<2x2x1x1x1x64xf16>
              %26 = uniform.def_immutable_mapping([%2 -> %12], [%3 -> %13]):index
              %27 = uniform.query_map(map:%26, key:%arg0) : index
              %28 = uniform.def_immutable_mapping([%2 -> %14], [%3 -> %15]):index
              %29 = uniform.query_map(map:%28, key:%arg0) : index
              dataflow.sync_send %27 {wait_immediately_for_async_transfers = true} : index
              dataflow.sync_send %29 {wait_immediately_for_async_transfers = true} : index
              dataflow.sync_recv %27 : index
              dataflow.sync_recv %29 : index
              scf.for %arg5 = %c0 to %c2 step %c1 {
                scf.for %arg6 = %c0 to %c2 step %c1 {
                  agen.composite_load_and_store src:%25[%arg5, %arg6, 0, 0, 0, 0] dst:%21[0, %arg1 * 2 + %arg5, %arg3 * 2 + %arg6, 0]
                   time_symbols(), load_iv(%arg7:vector<32xf16>)
                   {load_order = #map8, load_set = #set5, load_time_addr_map = #map10, store_order = #map11, store_set = #set6, store_time_addr_map = #map12, time_order = #map6, time_set = #set2}
                  {
                    agen.yield
                  } : memref<2x2x1x1x1x64xf16>, memref<1x6x64x64xf16>
                }
              }
              scf.yield %24 : index
            }
            scf.yield %23 : index
          }
        }
        return
      }
    }
  }
  module @reads_declared_arg {
    func.func @reads_declared_arg(%arg0: index) attributes {grid = [2]} {
      %0 = ktdp.get_compute_tile_id : index
      %c49152 = arith.constant 49152 : index
      %1 = arith.muli %0, %c49152 : index
      %2 = arith.addi %arg0, %1 : index
      %3 = ktdp.construct_memory_view %2, sizes: [6, 64, 64], strides: [4096, 64, 1] {coordinate_set = #k_set, memory_space = #ktdp.memory_space<global>} : memref<6x64x64xf16>
      %c0 = arith.constant 0 : index
      %4 = ktdp.construct_access_tile %3[%c0, %c0, %c0] {access_tile_order = #k_map, access_tile_set = #k_set} : memref<6x64x64xf16> -> !ktdp.access_tile<6x64x64xindex>
      %c113152 = arith.constant 113152 : index
      %5 = ktdp.construct_memory_view %c113152, sizes: [6, 64, 64], strides: [4096, 64, 1] {coordinate_set = #k_set, memory_space = #ktdp.memory_space<global>} : memref<6x64x64xf16>
      %6 = ktdp.construct_access_tile %5[%c0, %c0, %c0] {access_tile_order = #k_map, access_tile_set = #k_set} : memref<6x64x64xf16> -> !ktdp.access_tile<6x64x64xindex>
      %7 = ktdp.load %4 : <6x64x64xindex> -> tensor<6x64x64xf16>
      %8 = ktdp.load %6 : <6x64x64xindex> -> tensor<6x64x64xf16>
      %9 = tensor.empty() : tensor<1x6x64x64xf16>
      %10 = linalg.generic {indexing_maps = [#k_map1, #k_map1, #k_map2], iterator_types = ["parallel", "parallel", "parallel", "parallel"]} ins(%7, %8 : tensor<6x64x64xf16>, tensor<6x64x64xf16>) outs(%9 : tensor<1x6x64x64xf16>) {
      ^bb0(%in: f16, %in_0: f16, %out: f16):
        %13 = arith.addf %in, %in_0 : f16
        linalg.yield %13 : f16
      } -> tensor<1x6x64x64xf16>
      %c162304 = arith.constant 162304 : index
      %11 = ktdp.construct_memory_view %c162304, sizes: [1, 6, 64, 64], strides: [24576, 4096, 64, 1] {coordinate_set = #k_set1, memory_space = #ktdp.memory_space<global>} : memref<1x6x64x64xf16>
      %12 = ktdp.construct_access_tile %11[%c0, %c0, %c0, %c0] {access_tile_order = #k_map2, access_tile_set = #k_set1} : memref<1x6x64x64xf16> -> !ktdp.access_tile<1x6x64x64xindex>
      ktdp.store %10, %12 : tensor<1x6x64x64xf16>, <1x6x64x64xindex>
      return
    }
  }
  module @reads_undeclared_arg {
    func.func @reads_undeclared_arg(%arg0: index) attributes {grid = [2]} {
      %0 = ktdp.get_compute_tile_id : index
      %c49152 = arith.constant 49152 : index
      %1 = arith.muli %0, %c49152 : index
      %2 = arith.addi %arg0, %1 : index
      %3 = ktdp.construct_memory_view %2, sizes: [6, 64, 64], strides: [4096, 64, 1] {coordinate_set = #k_set, memory_space = #ktdp.memory_space<global>} : memref<6x64x64xf16>
      %c0 = arith.constant 0 : index
      %4 = ktdp.construct_access_tile %3[%c0, %c0, %c0] {access_tile_order = #k_map, access_tile_set = #k_set} : memref<6x64x64xf16> -> !ktdp.access_tile<6x64x64xindex>
      %c113152 = arith.constant 113152 : index
      %5 = ktdp.construct_memory_view %c113152, sizes: [6, 64, 64], strides: [4096, 64, 1] {coordinate_set = #k_set, memory_space = #ktdp.memory_space<global>} : memref<6x64x64xf16>
      %6 = ktdp.construct_access_tile %5[%c0, %c0, %c0] {access_tile_order = #k_map, access_tile_set = #k_set} : memref<6x64x64xf16> -> !ktdp.access_tile<6x64x64xindex>
      %7 = ktdp.load %4 : <6x64x64xindex> -> tensor<6x64x64xf16>
      %8 = ktdp.load %6 : <6x64x64xindex> -> tensor<6x64x64xf16>
      %9 = tensor.empty() : tensor<1x6x64x64xf16>
      %10 = linalg.generic {indexing_maps = [#k_map1, #k_map1, #k_map2], iterator_types = ["parallel", "parallel", "parallel", "parallel"]} ins(%7, %8 : tensor<6x64x64xf16>, tensor<6x64x64xf16>) outs(%9 : tensor<1x6x64x64xf16>) {
      ^bb0(%in: f16, %in_0: f16, %out: f16):
        %13 = arith.addf %in, %in_0 : f16
        linalg.yield %13 : f16
      } -> tensor<1x6x64x64xf16>
      %c162304 = arith.constant 162304 : index
      %11 = ktdp.construct_memory_view %c162304, sizes: [1, 6, 64, 64], strides: [24576, 4096, 64, 1] {coordinate_set = #k_set1, memory_space = #ktdp.memory_space<global>} : memref<1x6x64x64xf16>
      %12 = ktdp.construct_access_tile %11[%c0, %c0, %c0, %c0] {access_tile_order = #k_map2, access_tile_set = #k_set1} : memref<1x6x64x64xf16> -> !ktdp.access_tile<1x6x64x64xindex>
      ktdp.store %10, %12 : tensor<1x6x64x64xf16>, <1x6x64x64xindex>
      return
    }
  }
}
