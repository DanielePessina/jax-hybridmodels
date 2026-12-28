# API Reference

The public surface is split across the pages below, grouped by concern. The modelling workflow is re-exported at the top level, so `from jaxhybridmodels import MLPPredictor` works like `from jaxhybridmodels.predictors import MLPPredictor`. Lower-level pieces (kernels, penalties, losses, transforms, registries, UI) are imported from their submodule; each entry shows its import line.

## [Models and Results](/api/model)

[`HybridModel`](/api/model#hybridmodel), [`FitResult`](/api/model#fitresult), [`FitHistory`](/api/model#fithistory), [`PredictionResult`](/api/model#predictionresult), [`ExperimentPrediction`](/api/model#experimentprediction)

## [Data: Experiments, Channels, Datasets](/api/data)

[`ChannelObs`](/api/data#channelobs), [`Experiment`](/api/data#experiment), [`Signal`](/api/data#signal), [`make_experiment`](/api/data#make_experiment), [`experiment_from_array`](/api/data#experiment_from_array), [`experiments_from_dataframe`](/api/data#experiments_from_dataframe), [`experiments_from_long_dataframe`](/api/data#experiments_from_long_dataframe), [`BucketPayload`](/api/data#bucketpayload), [`Dataset`](/api/data#dataset), [`make_dataset`](/api/data#make_dataset), [`make_bootstrap_dataset`](/api/data#make_bootstrap_dataset), [`split_dataset`](/api/data#split_dataset), [`describe_buckets`](/api/data#describe_buckets)

## [Predictors: Trainable Components](/api/predictors)

[`Predictor`](/api/predictors#predictor), [`BoundScaler`](/api/predictors#boundscaler), [`BoundedPredictor`](/api/predictors#boundedpredictor), [`Parameter`](/api/predictors#parameter), [`Constant`](/api/predictors#constant), [`Frozen`](/api/predictors#frozen), [`MLPPredictor`](/api/predictors#mlppredictor), [`KANPredictor`](/api/predictors#kanpredictor), [`NeuralNPolynomial`](/api/predictors#neuralnpolynomial), [`reinitialize`](/api/predictors#reinitialize), [`reinitialize_pytree`](/api/predictors#reinitialize_pytree)

## [Penalties: Gradient-Safe Bound Handling](/api/penalties)

[`PenaltyPointSource`](/api/penalties#penaltypointsource), [`bounded_predictor_paths`](/api/penalties#bounded_predictor_paths), [`resolve_penalty_points`](/api/penalties#resolve_penalty_points), [`attach_penalty_state`](/api/penalties#attach_penalty_state), [`bound_penalty`](/api/penalties#bound_penalty), [`box_grid`](/api/penalties#box_grid), [`box_violation`](/api/penalties#box_violation), [`clip_ste`](/api/penalties#clip_ste), [`data_penalty_points`](/api/penalties#data_penalty_points), [`length_mask_keep`](/api/penalties#length_mask_keep), [`penalty_integral`](/api/penalties#penalty_integral), [`penalty_vector_field`](/api/penalties#penalty_vector_field), [`select_penalty_points`](/api/penalties#select_penalty_points), [`soft_inverse`](/api/penalties#soft_inverse), [`soft_logit`](/api/penalties#soft_logit), [`softclip`](/api/penalties#softclip), [`strip_penalty_state`](/api/penalties#strip_penalty_state), [`trajectory_saturation_penalty`](/api/penalties#trajectory_saturation_penalty), [`validate_penalty_points`](/api/penalties#validate_penalty_points)

## [Transforms: Squash Shapes and Axis Warps](/api/transforms)

[`Squash`](/api/transforms#squash), [`SQUASHES`](/api/transforms#squashes), [`register_squash`](/api/transforms#register_squash), [`Warp`](/api/transforms#warp), [`WARPS`](/api/transforms#warps), [`register_warp`](/api/transforms#register_warp)

## [Solver: ODE Integration](/api/solver)

[`SolverConfig`](/api/solver#solverconfig), [`SOLVER_REGISTRY`](/api/solver#solver_registry), [`register_solver`](/api/solver#register_solver), [`ADJOINT_REGISTRY`](/api/solver#adjoint_registry), [`register_adjoint`](/api/solver#register_adjoint)

## [Training: Optax & Evosax Loops](/api/training)

[`Objective`](/api/training#objective), [`OptaxTrainingConfig`](/api/training#optaxtrainingconfig), [`TrainingPhase`](/api/training#trainingphase), [`train_with_optax`](/api/training#train_with_optax), [`EvosaxTrainingConfig`](/api/training#evosaxtrainingconfig), [`train_with_evosax`](/api/training#train_with_evosax), [`register_algorithm`](/api/training#register_algorithm)

## [Training Kernels: Build Your Own Loop](/api/kernels)

[`apply_length_mask`](/api/kernels#apply_length_mask), [`predict_bucket_obs`](/api/kernels#predict_bucket_obs), [`build_bucket_step`](/api/kernels#build_bucket_step), [`build_score_bucket`](/api/kernels#build_score_bucket), [`build_penalty_step`](/api/kernels#build_penalty_step), [`build_apply_update`](/api/kernels#build_apply_update)

## [Losses: Masked & Balanced Objectives](/api/losses)

[`masked_mse`](/api/losses#masked_mse), [`masked_mle`](/api/losses#masked_mle), [`per_experiment_mse`](/api/losses#per_experiment_mse), [`per_experiment_mle`](/api/losses#per_experiment_mle), [`LOSS_REGISTRY`](/api/losses#loss_registry), [`resolve_loss_fn`](/api/losses#resolve_loss_fn), [`loss_pooling`](/api/losses#loss_pooling), [`Pooling`](/api/losses#pooling), [`POOLING_KINDS`](/api/losses#pooling_kinds)

## [Trainable Masks: Freezing Leaves](/api/trainable)

[`default_trainable`](/api/trainable#default_trainable), [`trainable_mask`](/api/trainable#trainable_mask), [`freeze_mask`](/api/trainable#freeze_mask), [`count_trainable_params`](/api/trainable#count_trainable_params)

## [Prediction: Forward Simulation](/api/prediction)

[`predict_ensemble`](/api/prediction#predict_ensemble), [`evaluate_predictor`](/api/prediction#evaluate_predictor)

## [Metrics: Per-Channel Evaluation](/api/metrics)

[`ChannelMetrics`](/api/metrics#channelmetrics), [`compute_metrics`](/api/metrics#compute_metrics), [`print_metrics`](/api/metrics#print_metrics)

## [Profiles: Time-Varying Inputs](/api/profiles)

[`Profile`](/api/profiles#profile), [`constant_profile`](/api/profiles#constant_profile), [`step_profile`](/api/profiles#step_profile), [`ramp_profile`](/api/profiles#ramp_profile), [`piecewise_linear_profile`](/api/profiles#piecewise_linear_profile)

## [Schedules: Epoch-Scaled Annealing](/api/schedules)

[`annealing_schedule`](/api/schedules#annealing_schedule)

## [Serialise: Save & Load Runs](/api/serialise)

[`save`](/api/serialise#save), [`load`](/api/serialise#load), [`SavedRun`](/api/serialise#savedrun), [`save_dataset`](/api/serialise#save_dataset), [`load_dataset`](/api/serialise#load_dataset), [`save_predictors`](/api/serialise#save_predictors), [`load_predictors`](/api/serialise#load_predictors)

## [UI: Training Dashboards](/api/ui)

[`TrainingUI`](/api/ui#trainingui), [`EvosaxUI`](/api/ui#evosaxui), [`SilentUI`](/api/ui#silentui), [`PlainTrainingUI`](/api/ui#plaintrainingui), [`PlainEvosaxUI`](/api/ui#plainevosaxui), [`RichTrainingUI`](/api/ui#richtrainingui), [`RichEvosaxUI`](/api/ui#richevosaxui)

## [RNG: Named-Fold Keys](/api/rng)

[`fold`](/api/rng#fold)

## [Inference: Log-Density, Fisher, Laplace and Profiles](/api/inference)

[`make_problem`](/api/inference#make_problem), [`InferenceProblem`](/api/inference#inferenceproblem), [`OptimizeResult`](/api/inference#optimizeresult), [`ExperimentRanking`](/api/inference#experimentranking), [`FisherResult`](/api/inference#fisherresult), [`LaplaceResult`](/api/inference#laplaceresult), [`DerivedQuantity`](/api/inference#derivedquantity), [`ProfileResult`](/api/inference#profileresult), [`flat_prior`](/api/inference#flat_prior)

## [PEtab SciML Import](/api/petab)

[`load_petab`](/api/petab#load_petab), [`PetabProblem`](/api/petab#petabproblem), [`GraphNetwork`](/api/petab#graphnetwork)
