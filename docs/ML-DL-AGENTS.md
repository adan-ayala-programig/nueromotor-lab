# ML/DL Engineering & Multi-Agent Runtime

## 1. Release scope

This document describes the implementation in `Neuromotor-juice-1.html`. The application is delivered as a single HTML/CSS/JavaScript client. It does not assume a remote API, database, training service, authentication provider, or connected external agent tools.

The application exposes six views:

1. **Dashboard** — session summary, performance indicators, and quick access to motor input.
2. **Training Workspace** — reference clock/metronome, L/R input channels, task controls, and visualizations.
3. **Modules** — coordination and polyrhythm exercises.
4. **Performance Analytics** — timing analysis, session history, the applied Feature Engineering example, and feature-selection walkthrough.
5. **Agent Execution Workspace** — orchestrator, specialized agents, staged workflow, logical tool registry, audit log, and human-approved deliverable.
6. **System Parameters** — calibration, accessibility, and adaptive-controller settings.

## 2. Event contract and data provenance

The application differentiates original motor records from derived data.

### 2.1 Motor event

The UI's computational contract identifies these motor-event fields:

- `eventId`, `sessionId`, `ts`, `channel`.
- `expectedTs?`, `errorMs|null`, `itiMs`.
- `evaluable`, `matchStatus`.

### 2.2 Stimulus event

The expected-stimulus contract identifies:

- `stimulusId`, `sessionId`, `expectedTs`, `channel`.
- `BPM`, `ratio`, `accent`, `responseDeadline`.

A response is included in timing metrics only when it has valid stimulus correspondence. Unmatched responses are retained, but they are not assigned an artificial zero timing error. Feature extraction operates on derived windows; it must not rewrite raw motor records.

## 3. Feature Engineering: 34-dimensional schema

The `deriveFeatureVector(events, context)` extractor builds an ordered feature vector using `FEATURE_NAMES`, which is derived from the order of `MODEL_REPORT.feature_importances`. Per-channel timing errors are normalized by the corresponding channel period. The resulting vector contains 34 values: 14 for channel L, 14 for channel R, and six combined/context features.

### 3.1 Per-channel features

The following 14 measures are calculated independently for **L** and **R**:

| Feature suffix | Computational interpretation |
|---|---|
| `signed_error_norm_mean` | Mean signed timing error normalized by the channel period; negative indicates anticipation and positive indicates delay. |
| `mae_norm` | Normalized mean absolute timing error. |
| `rmse_norm` | Normalized root mean squared timing error. |
| `p90_abs_error_norm` | 90th percentile of normalized absolute timing error. |
| `cv_iti` | Coefficient of variation of inter-tap intervals. |
| `rmssd_iti_norm` | Root mean square of successive ITI differences, normalized by the channel period. |
| `phase_locking_value` | Circular concentration of normalized timing-phase errors. |
| `anchor_coherence_mae_norm` | Mean absolute error on anchor accents; falls back to all evaluable errors when no anchor accents are present. |
| `anticipatory_ratio` | Fraction of signed timing errors below zero. |
| `error_correction_gain_alpha` | Bounded coefficient derived from the relationship between the current error and the next error change. |
| `fatigue_rmse_slope` | Linear slope across local RMSE windows. This is a descriptive within-session variability indicator, not a direct physiological measurement. |
| `strong_beat_mae_norm` | Mean absolute error on strong beats; falls back to all evaluable errors when none are marked strong. |
| `weak_beat_mae_norm` | Mean absolute error on weak beats; falls back to all evaluable errors when none are marked weak. |
| `completion_rate` | Matched-response rate for expected stimuli whose response deadline has elapsed. |

### 3.2 Combined/context features

Six additional dimensions complete the vector:

1. `bilateral_error_asymmetry` — relative difference between the channel MAEs.
2. `bilateral_cv_asymmetry` — relative difference between channel ITI coefficients of variation.
3. `ratio_complexity` — complexity derived from the polyrhythmic ratio and its least common multiple.
4. `rpe_efficiency_index` — expected-stimulus coverage adjusted by perceived exertion (RPE).
5. `total_omission_count` — matured expected stimuli that were not matched.
6. `total_double_tap_count` — recorded double-tap count.

### 3.3 Ordering, missing values, and versioning

- `FEATURE_SCHEMA_HASH = 67326705e20d59ba`.
- The vector's column order is the `FEATURE_NAMES` array derived from `MODEL_REPORT.feature_importances`.
- Values that cannot be computed are emitted as zero to preserve the derived vector shape; this fallback is part of the current implementation and must be accounted for by any training/inference parity check.
- The applied UI example uses an illustrative bimanual 3:4 exercise at 80 BPM with eight consecutive responses.
- Feature-selection checkboxes and relative-importance bars are an educational candidate-set visualization. They do not run statistical feature selection or fit a new model in the browser.

## 4. Model metadata and ONNX inference

### 4.1 Expected model artifacts

The file input recognizes model roles from these names:

| Role | Recognized artifact name |
|---|---|
| Motor-state classifier | `motor_state_clf.onnx` |
| RMSE regressor | `rmse_forecaster.onnx` |
| Anomaly detector | `anomaly_iforest.onnx` |
| Sequence model | `sequence_fatigue_dl.onnx` |

ONNX weight files are not included in the repository's HTML release. ONNX Runtime Web is loaded on demand from jsDelivr and creates sessions with the WASM execution provider.

### 4.2 Canonical feature adapter

The canonical inference path expects:

```js
window.NRL_INTELLIGENCE_ADAPTER.extractSessionFeatures({
  events,
  context,
  expectedFeatureSchemaHash
});
```

The adapter must return exactly 34 finite values and the canonical schema hash:

```js
{
  featureSchemaHash: "67326705e20d59ba",
  values: [/* exactly 34 finite numeric values */]
}
```

The page validates the hash, vector length, and numeric finiteness before creating a Float32 tensor with shape `[1, 34]`. If the adapter is absent or the contract fails, inference is deliberately stopped. The browser's approximate feature preview is not substituted for canonical model inputs.

The current inference loop skips the sequence model and executes the classifier, regressor, and anomaly session when present. Model output interpretation follows the current output parser; production integrations must verify each exported model's actual input/output names, tensor shapes, class order, and semantics.

### 4.3 Important implementation boundary

The Agent Workspace's `SHARED_TOOLS.evaluateModelAndDrift()` computes a threshold-based state label and a heuristic uncertainty value from local analytics and preview outliers. Its `engine` label changes when an ONNX artifact is loaded, but that method does not itself consume the latest ONNX prediction. Therefore, an ONNX artifact being loaded must not be interpreted as proof that the agent workflow's displayed state label is an ONNX prediction. Connecting the agent report to canonical inference output is a separate integration task.

### 4.4 Static model report

`MODEL_REPORT` embeds model/version identifiers, a dataset SHA-256, reported Group K-Fold split count, classification/forecast metrics, feature importances, drift reference values, and artifact names. These are static metadata in the HTML. They are not recalculated at page load and are not an independent validation of the participant's local dataset. The MLOps manifest distinguishes the embedded model report from the hash computed for local browser sessions.

## 5. Adaptive controller and contextual learning

### 5.1 Evaluation windows

Adaptive evaluation runs on blocks of eight motor events. Before a timing-based progression can be proposed, the current implementation requires:

- Eight evaluable responses with valid stimulus correspondence.
- An active reference clock where synchronization/completion is necessary.
- Sufficient measurements to compare timing error, ITI regularity, and response coverage.

Unmatched responses are retained but cannot justify precision-based progression. The controller considers personal baselines, stable/unstable windows, tolerance, cooldown, and hysteresis to reduce rapid oscillation.

### 5.2 LinUCB contextual bandit

The contextual bandit is experimental and declared as **LinUCB 8D**. Its five action identifiers are:

- `maintain_current`
- `advance_bpm`
- `regress_bpm`
- `progress_ratio`
- `regress_ratio`

The action score combines estimated reward and an uncertainty/exploration term. After a pending action receives a subsequent eight-event window, the reward update considers change in mean absolute error, ITI regularity, task complexity, and an RPE-based effort penalty. The arm parameters and decision history are stored locally; the retained history is capped at 250 observations.

### 5.3 Safe Action Masking and human approval

Candidate actions are filtered by stability/regression conditions, perceived exertion, tempo and ratio bounds, and cooldown. The outcome is a proposal, not an automatic workspace mutation: the user must approve the proposed configuration. The agent workflow similarly separates producing a deliverable from applying it.

These software guardrails are not clinical guarantees and do not replace professional oversight in rehabilitation settings.

## 6. Multi-agent execution workspace

### 6.1 Topology

The catalog contains one orchestrator and nine specialized agents:

| Agent | Responsibility |
|---|---|
| Neuroinformatics Agent | Validate observation windows, stimulus-response matching, and L/R metrics. |
| Data Analysis Agent | Analyze longitudinal trends, RMSE slope, and channel asymmetry. |
| ML Engineering Agent | Review model/statistical output, uncertainty, and drift indicators. |
| Adaptive Learning Agent | Evaluate LinUCB 8D proposals and Safe Action Masking. |
| Training Design Agent | Structure the pedagogical or training protocol and exercise blocks. |
| Rhythm Composition Agent | Build deterministic polyrhythmic configurations with a uint32 seed. |
| Music Director Agent | Check musical coherence, accents, groove stage, and continuity. |
| Research Agent | Provide scientific context and documentation. |
| Quality Assurance Agent | Audit RPE rules, raw-log preservation, and reproducibility. |

The interface renders a nine-step workflow, per-agent state, staged progress, and a deliverable for review.

### 6.2 Tool Registry: actual scope

The registry displays ten logical categories: File System, Dataset, Model Inference, Model Training, Audio Processing, MIDI, Analytics, Experiment Tracking, Research, and Backup.

The current `SHARED_TOOLS` implementation performs local operations for:

- Querying live motor events and locally saved sessions.
- Calculating longitudinal analytics.
- Producing a statistical/threshold-based state assessment and preview outlier count.
- Generating and validating deterministic polyrhythmic patterns.
- Auditing RPE, raw-log preservation, reference-clock isolation, and deterministic seeds.

Registry names describe logical capabilities. They do not prove a network connection or availability of external training, research, filesystem, or backup services. The current orchestration runs in the page's JavaScript runtime.

### 6.3 Audit trail and approval

Each recorded tool call includes an identifier, timestamp, agent, logical tool category, summary, and hash of the audit payload. The orchestrator prepares a training/composition proposal, contextual research note, and report. The UI can:

- Approve and load the proposed configuration into the Training Workspace.
- Export a verifiable Markdown report.
- Export JSON traceability data.

Applying a deliverable stops an active training engine before loading the new configuration.

## 7. Procedural polyrhythm and music engines

The polyrhythm generator validates its configuration, calculates the common cycle using the LCM, derives subdivision resolution, calculates cycle duration, and generates channel events. Its configuration includes ratio, tempo, reference mode/beats, resolution multiplier, channel phases, accent patterns, event density, transformation rules, and deterministic seed.

The page exposes three browser-side engine interfaces:

- `NRLProceduralMusicEngine` — rebuild composition, read composition/diagnostics, and enable/disable music layers.
- `NRLModularAudioEngine` — diagnostics, sample loading, mix updates, composition events, and WAV export.
- `NRLAccentGrooveEngine` — accent patterns, deterministic transformations, and groove evolution.

Expressive accompaniment timing is separated from the dry reference-clock route used for training stimuli. Musical accompaniment must not alter the expected timestamps used to evaluate motor responses.

## 8. Storage, accessibility, and privacy

- Session history, procedural configuration, adaptive state, and bandit history are stored in browser `localStorage`.
- Data remains local to the browser/device in this version. There is no authentication, first-party API, or multi-device synchronization layer in the repository.
- Accessibility controls include high contrast, enlarged touch targets, interface scale, L/R key rebinding, timing tolerance, and input debounce.
- Timing can vary with browser scheduling, operating-system input polling, keyboard/touch hardware, and device latency.

## 9. Scientific responsibility and limitations

The application distinguishes:

1. **Behavioral measurement:** timestamps captured from keyboard or touch input.
2. **Computational indicators:** ITI, CV, signed asynchrony, RMSE, and differences between assigned input channels.
3. **Interpretive hypotheses:** possible performance trends that require context and further validation.

Relative L/R difference describes the assigned input channels; it does not measure cerebral hemispheric activity. Within-session variability indicators are not a direct measurement of neuromuscular fatigue and are not a diagnosis. UI examples and embedded model metrics do not demonstrate therapeutic efficacy.

## 10. Checklist for real model/service integration

Before connecting a backend or deploying production inference:

- Version the canonical extractor and test parity for all 34 features against the training pipeline.
- Verify schema hash, column order, units, normalization, missing-value behavior, and ONNX input/output contracts.
- Supply approved ONNX artifacts and test inference with boundary cases.
- Validate metrics and calibration out of sample using participant-level splits; prevent leakage between sessions from the same participant.
- Track model version, dataset provenance, seed, validation split, and artifact hashes.
- Define real backend/tool contracts before replacing the local Tool Registry functions.
- Retain human approval and independent ethical/clinical review for rehabilitation use cases.
