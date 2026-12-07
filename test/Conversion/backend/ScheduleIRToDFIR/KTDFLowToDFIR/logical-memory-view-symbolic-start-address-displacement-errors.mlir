// RUN: dataflow-scheduler-opt -pass-pipeline="builtin.module(ktdflowering-to-dfir)" -verify-diagnostics %s

// What may displace a symbolic address. The tile a program reads sits at an
// offset into the view it is taken from, and that offset is part of the address a
// symbol has to stand for -- so it has to be a number this can work out here:
// a constant, or an expression over the grid element's own tile id and constants.
//
// An offset that is neither has no value to write down for any grid element, and
// the address would resolve to nothing at runtime. So it is reported here, on
// whatever computes it.

#set = affine_set<(d0, d1, d2, d3) : (d0 >= 0, -d0 + 11 >= 0, d1 >= 0, -d1 >= 0, d2 >= 0, -d2 + 63 >= 0, d3 >= 0, -d3 + 63 >= 0)>
module {
  ktdf_arch.device @sample_device attributes {} import("../../../../Dialect/KTDFArch/sample_device.mlir")
  module {
    func.func @test(%base: index) attributes {grid = [2]} {
      call @sched_0(%base) : (index) -> ()
      return
    }
    func.func private @sched_0(index)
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
      %tile = ktdp.get_compute_tile_id : index
      %m_mnilu = uniform.def_immutable_mapping([%c0 -> %0], [%c1 -> %1]) : index
      %mnilu = uniform.query_map(map:%m_mnilu, key:%tile) : index
      %m_l1lu = uniform.def_immutable_mapping([%c0 -> %2], [%c1 -> %3]) : index
      %l1lu = uniform.query_map(map:%m_l1lu, key:%tile) : index
      %m_sfu = uniform.def_immutable_mapping([%c0 -> %4], [%c1 -> %5]) : index
      %sfu = uniform.query_map(map:%m_sfu, key:%tile) : index
      %m_l1su = uniform.def_immutable_mapping([%c0 -> %6], [%c1 -> %7]) : index
      %l1su = uniform.query_map(map:%m_l1su, key:%tile) : index
      // A bitwise and of the tile id: a number per core in principle, but not
      // one written as arithmetic a symbol's definition can be read back from,
      // so there is nothing to work the offset out with.
      // expected-error @below {{displaced by an offset that depends on a run input, a loop variable or anything else only known while the program runs, is not supported}}
      %shift = arith.andi %tile, %c128 : index
      %10 = ktdp.construct_memory_view %base, sizes: [12, 1, 64, 64], strides: [4096, 4096, 64, 1] {coordinate_set = #set, memory_space = #ktdp.memory_space<global>} : memref<12x1x64x64xf16>
      %msc = memref.memory_space_cast %10 : memref<12x1x64x64xf16> to memref<12x1x64x64xf16, "DDR">
      %rc = memref.reinterpret_cast %msc to offset: [%shift], sizes: [6, 1, 64, 64], strides: [4096, 4096, 64, 1] : memref<12x1x64x64xf16, "DDR"> to memref<6x1x64x64xf16, strided<[4096, 4096, 64, 1], offset: ?>, "DDR">
      ktdf_lowering.execute_on %mnilu, %l1lu, %sfu, %l1su {
        %l1 = builtin.unrealized_conversion_cast %c128 : index to memref<6x1x64x64xf16, "L1">
        ktdf_lowering.execute_on %mnilu {
          scf.for %arg1 = %c0 to %c12 step %c1 {
            scf.for %arg2 = %c0 to %c64 step %c1 {
              ktdf.data_transfer from %rc[%arg1, %c0, %arg2, %c0] size [1, 1, 1, 64] to %l1[%c0, %c0, %c0, %c0] size [1, 1, 1, 64] : memref<6x1x64x64xf16, strided<[4096, 4096, 64, 1], offset: ?>, "DDR">, memref<6x1x64x64xf16, "L1">
            } {loop_type = #ktdf.loop_type<parallel_loop>}
          } {loop_type = #ktdf.loop_type<parallel_loop>}
          memref.dealloc %l1 : memref<6x1x64x64xf16, "L1">
        }
      }
      return
    }
  }
}
