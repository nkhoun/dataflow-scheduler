//===-- ProgramModules.cpp --------------------------------------*- c++ -*-===//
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

#include "dataflow-scheduler/Utils/ProgramModules.h"

namespace scheduler {

bool isOrchestratorModule(mlir::ModuleOp module) {
  return !module.getSymName().has_value();
}

mlir::ModuleOp getChildOfTopmostModule(mlir::Operation* op) {
  auto module = mlir::dyn_cast<mlir::ModuleOp>(op);
  if (!module) module = op->getParentOfType<mlir::ModuleOp>();
  while (module) {
    auto parent = module->getParentOfType<mlir::ModuleOp>();
    if (parent && !parent->getParentOp()) return module;
    module = parent;
  }
  return nullptr;
}

}  // namespace scheduler
