// SPDX-License-Identifier: MPL-2.0
#pragma once
#include "asset_io.h"
#include "io.h"
#include "motion_plugin.h"
#include <variant>

namespace anima {
/// Optional anima::workflow module. Recipes orchestrate double-precision assets;
/// the underlying float/double numerical APIs remain independently callable.
using WorkflowValue =
    std::variant<ImportedAsset, ContactTrack, ContactSchedule, FeatureDatabase, EvaluationResult>;
enum class WorkflowKind { Motion, Contacts, Schedule, Features, Measurements };
WorkflowKind workflow_kind(const WorkflowValue &value);
struct WorkflowNode {
  std::string id, operation;
  std::vector<std::string> inputs;
  Json parameters = Json::object();
};
struct WorkflowExport {
  std::string node;
  std::filesystem::path path;
  bool write_bvh_companion = false;
  bool single_clip = false;
};
struct WorkflowRecipe {
  std::vector<WorkflowNode> nodes;
  std::vector<WorkflowExport> exports;
};
Json encode(const WorkflowRecipe &recipe);
WorkflowRecipe decode_workflow(const Json &document);
struct WorkflowContext {
  std::filesystem::path directory;
  std::filesystem::path resolve(const std::string &path) const;
};
using WorkflowInputs = std::vector<std::shared_ptr<const WorkflowValue>>;
struct WorkflowResult {
  WorkflowValue value;
  Json diagnostics = Json::object();
};
struct WorkflowOperation {
  std::string description;
  std::vector<WorkflowKind> inputs;
  WorkflowKind output = WorkflowKind::Motion;
  std::function<void(const Json &)> validate_parameters;
  std::function<WorkflowResult(const WorkflowContext &, const Json &, const WorkflowInputs &)> run;
};
/// Directional derivative in caller-defined coordinates for this operation's value.
/// Empty input vectors represent inactive dependencies. Parameter keys are JSON pointers.
using WorkflowDirections = std::map<std::string, double>;
using WorkflowPushforward = std::function<Eigen::VectorXd(
    const Json &, const WorkflowInputs &, const WorkflowValue &,
    const std::vector<Eigen::VectorXd> &, const WorkflowDirections &)>;
struct WorkflowParameter {
  std::string node, path; // JSON pointer, e.g. "/speed".
  double step = 0; // Central difference step in the parameter's units. Zero selects automatically.
};
struct WorkflowJacobian {
  Eigen::VectorXd value;
  Eigen::MatrixXd jacobian; // One column per supplied parameter, in order.
};
/// Register application code explicitly. Recipe files cannot load executable
/// libraries. Callbacks own captured state and must declare every data dependency.
class WorkflowRegistry {
public:
  void add(const std::string &name, WorkflowOperation operation);
  void set_pushforward(const std::string &operation, WorkflowPushforward derivative);
  const WorkflowPushforward &pushforward(const std::string &operation) const;
  const WorkflowOperation &at(const std::string &name) const;
  std::vector<std::string> names() const;

private:
  std::map<std::string, WorkflowOperation> operations_;
  std::map<std::string, WorkflowPushforward> derivatives_;
};
WorkflowRegistry builtin_workflow_operations();
/// Register an explicitly loaded binary motion method by its exported name.
void register_motion_plugin(WorkflowRegistry &, MotionPlugin);
struct WorkflowStageRun {
  std::string node, operation;
  bool cached = false;
  double seconds = 0;
  Json diagnostics = Json::object();
};
struct WorkflowRun {
  std::map<std::string, std::shared_ptr<const WorkflowValue>> outputs;
  std::vector<WorkflowStageRun> stages;
  Json exports = Json::object(); // Format-specific export diagnostics.
};
Json encode(const WorkflowRun &run);
/// Lazy, single-threaded dependency graph. Updates validate before committing and
/// invalidate transitive dependents. Only requested outputs are recomputed.
/// Returned snapshots remain valid after later edits. Enable track_file_inputs() to observe changes
/// to file content. Call invalidate(source_id) after changing application-owned callback state.
/// Authored schedules are independent inputs, never silently redetected.
class Workflow {
public:
  Workflow(WorkflowRecipe recipe, WorkflowRegistry registry = builtin_workflow_operations(),
           std::filesystem::path directory = {});
  const WorkflowRecipe &recipe() const { return recipe_; }
  void update(const WorkflowNode &node);
  void set_parameters(const std::string &id, const Json &parameters);
  void invalidate(const std::string &id);
  bool dirty(const std::string &id) const;
  /// When enabled, evaluate checks the contents of the requested nodes' file
  /// dependencies before reusing cached outputs. Use watch_files for additional
  /// dependencies such as external textures or application-specific files.
  void track_file_inputs(bool enabled = true) { track_files_ = enabled; }
  void watch_files(const std::string &id, std::vector<std::filesystem::path> files);
  /// Bind an in-memory source to an input_motion node; bindings are not saved in
  /// recipes. Binding a new source invalidates its dependents.
  void bind_motion(const std::string &id, const ImportedAsset &asset);
  WorkflowRun evaluate(const std::vector<std::string> &outputs);
  /// Forward-mode chain rule through each affected operation. Register local
  /// derivative rules for the selected output coordinates. Inactive branches
  /// need no rule. An opaque active operation is reported by name.
  Eigen::VectorXd
  pushforward(const std::string &output,
              const std::map<std::string, WorkflowDirections> &parameter_seeds,
              const std::map<std::string, Eigen::VectorXd> &source_seeds = {}) const;
  /// Central numerical derivatives of a selected observation for deterministic
  /// callbacks and differentiable parameters. Evaluates working copies of the
  /// recipe. Discontinuous choices can make a derivative step-dependent.
  WorkflowJacobian
  parameter_jacobian(const std::string &output, const std::vector<WorkflowParameter> &,
                     const std::function<Eigen::VectorXd(const WorkflowValue &)> &observe) const;

private:
  friend WorkflowRun export_workflow(Workflow &, const std::filesystem::path &, bool);
  void validate_recipe(const WorkflowRecipe &) const;
  std::size_t index(const std::string &id) const;
  std::shared_ptr<const WorkflowValue> compute(const std::string &, WorkflowRun &,
                                               std::set<std::string> &);
  WorkflowRecipe recipe_;
  WorkflowRegistry registry_;
  WorkflowContext context_;
  bool track_files_ = false;
  std::map<std::string, std::vector<std::filesystem::path>> extra_files_;
  using FileVersions = std::map<std::filesystem::path, std::pair<std::uintmax_t, std::uint64_t>>;
  std::map<std::string, FileVersions> file_versions_;
  std::vector<std::filesystem::path> input_files(const WorkflowNode &, bool discover) const;
  FileVersions file_versions(const WorkflowNode &) const;
  std::map<std::string, std::shared_ptr<const WorkflowValue>> cache_, bindings_;
  std::map<std::string, Json> diagnostics_;
};
/// Evaluate declared exports, then write them. Relative export paths resolve
/// against output_directory. A failed save preserves earlier output files.
WorkflowRun export_workflow(Workflow &workflow, const std::filesystem::path &output_directory);
/// Include workflow-run.json in the same save when write_run_report is true.
WorkflowRun export_workflow(Workflow &workflow, const std::filesystem::path &output_directory,
                            bool write_run_report);
} // namespace anima
