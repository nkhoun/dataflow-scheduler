//===-- ProgramModules.h ----------------------------------------*- c++ -*-===//
//
// Part of the Dataflow Scheduler project.
//
// Licensed under the Apache License, Version 2.0 (the "License");
// you may not use this file except in compliance with the License.
// You may obtain a copy of the License at
//
//     http://www.apache.org/licenses/LICENSE-2.0
//
// Unless required by applicable law or agreed to in writing, software
// distributed under the License is distributed on an "AS IS" BASIS,
// WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
// See the License for the specific language governing permissions and
// limitations under the License.
//
//===----------------------------------------------------------------------===//
//
// This file declares what the scheduler decides about the child modules of the
// top-level module: which one is the orchestration module, and which one an op
// is in.
//
//===----------------------------------------------------------------------===//

#ifndef DATAFLOW_SCHEDULER_UTILS_PROGRAMMODULES_H_
#define DATAFLOW_SCHEDULER_UTILS_PROGRAMMODULES_H_

#include <mlir/IR/BuiltinOps.h>
#include <mlir/Support/LLVM.h>

namespace scheduler {

/// Whether \p module is the orchestration module: the one child of the
/// top-level module that carries no name.
bool isOrchestratorModule(mlir::ModuleOp module);

/// The child module of the top-level module that \p op is in, or is, or null
/// when it is in none. A lowered program nests a module of its own inside its
/// program module, so the nearest enclosing module is not always the one.
mlir::ModuleOp getChildOfTopmostModule(mlir::Operation* op);

}  // namespace scheduler

#endif  // DATAFLOW_SCHEDULER_UTILS_PROGRAMMODULES_H_
