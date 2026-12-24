<!--

This source file is part of the PocketTSLM open-source project

SPDX-FileCopyrightText: 2023 Schmiedmayer Lab and the project authors (see CONTRIBUTORS.md)

SPDX-License-Identifier: MIT

-->

# PocketTSLM

[![Build and Test](https://github.com/SchmiedmayerLab/PocketTSLM/actions/workflows/ci.yml/badge.svg)](https://github.com/SchmiedmayerLab/PocketTSLM/actions/workflows/ci.yml)
[![REUSE status](https://api.reuse.software/badge/github.com/SchmiedmayerLab/PocketTSLM)](https://api.reuse.software/info/github.com/SchmiedmayerLab/PocketTSLM)
[![License: MIT](https://img.shields.io/badge/License-MIT-blue.svg)](LICENSE.md)

**PocketTSLM** runs a soft-prompt time-series language model (OpenTSLM-SP) fully on-device with MLX Swift: the encoder, the projector and the LLM all execute on an iPhone, so physiological time series (ECG, EEG) can be interpreted in natural language without sending health data off the device. This repository holds the PocketTSLM Swift package, a demo app with the paper's accuracy evaluations and benchmarks, a command-line eval runner for the Mac, and the Python↔Swift parity tests.

The repository contains code only. Model weights and evaluation data are restored with `scripts/fetch_assets.sh`.

## Repository layout

- `Package.swift` and `Sources/PocketTSLM/`: the Swift package, with checkpoint loading, prompt assembly, the encoder and projector, the embedding-primed Llama, generation, the dataset readers and the accuracy evaluation.
- `Sources/pockettslm-cli/`: `pockettslm-cli eval`, which runs the accuracy evaluations on a Mac.
- `Tests/PocketTSLMTests/`: unit and parity tests, their fixtures and the fixture generators.
- `Tests/UITests/`: the demo app (`UITests.xcodeproj`, target `TestApp`, shown as "PocketTSLM Demo"), with on-device inference, accuracy evaluations and benchmarks.
- `baselines/`: evaluation outputs that later changes must reproduce.
- `benchmark-results/`: reference benchmark outputs from our run.
- `scripts/`: asset restore and dataset export helpers.
- `tools/`: the checkpoint converter and its task presets.

## Requirements

- macOS with Xcode 26 and an Apple-silicon iPhone, for the latency and memory numbers. MLX needs a real Metal GPU; in the simulator the app falls back to the CPU, which is only good for diagnostics.
- For the demo app, a patched [Grove](https://github.com/SchmiedmayerLab/Grove) 0.1.7 next to this repository, at `../Grove-0.1.7-patched`. Grove 0.1.x's `Package.swift` fails to type-check in time on some Macs; the patch splits one `targets +=` statement into five and changes nothing else. Until a fixed Grove release exists:
  ```
  git clone --branch 0.1.7 https://github.com/SchmiedmayerLab/Grove.git ../Grove-0.1.7-patched
  ```
  then put a `]` and a new `targets += [` before each of the four last targets in the `#if canImport(Darwin)` block of its `Package.swift`.
- Access to [`meta-llama/Llama-3.2-1B`](https://huggingface.co/meta-llama/Llama-3.2-1B), which is gated. The app downloads it on first launch, at the revision the checkpoints pin.

## Using the package

Add the package, and mlx-swift-examples for `LLMModelFactory`, to your target. Until the repository is published, add PocketTSLM by local path; SwiftPM then names it after its folder:

```swift
dependencies: [
    .package(path: "../PocketTSLM"),
    .package(url: "https://github.com/ml-explore/mlx-swift-examples", .upToNextMinor(from: "2.29.1"))
],
// in the target:
dependencies: [
    .product(name: "PocketTSLM", package: "PocketTSLM"),
    .product(name: "MLXLLM", package: "mlx-swift-examples"),
    .product(name: "MLXLMCommon", package: "mlx-swift-examples")
]
```

Register the patched Llama before the first model load, load the base model and a checkpoint, and answer an input:

```swift
import MLXLLM
import MLXLMCommon
import PocketTSLM

registerModelTypes()
let base = try await LLMModelFactory.shared.loadContainer(configuration: ModelConfiguration(directory: llamaFolder))
let model = try TSLM(base: base, checkpoint: TSLMCheckpoint(directory: checkpointFolder))
let answer = try await model.generate(TSLMInput(
    series: ECG.twelveLeads(fromLeadI: voltages, samplingRate: 512),
    context: [
        "clinicalContext": "Single-lead ambulatory ECG recording (Lead I equivalent, replicated across the standard 12 leads).",
        "question": "Is the cardiac rhythm shown in this ECG consistent with atrial fibrillation?"
    ],
    answerOptions: ["yes", "no"]
))
```

The checkpoint's `config.json` holds the task's prompt templates, whose placeholders `context` fills. A second checkpoint on the same base model swaps its LoRA adapter in. `checkpoint.prompt(for:)` shows the prompt an input becomes, and `model.generate(prompt)` also reports positions, timings and peak memory, with the series as soft prompt or, for the paper's baseline, as text (`seriesAs: .text`). The package uses Grove's MLX stack, mlx-swift 0.29.1, mlx-swift-examples 2.29.1 and swift-transformers 1.0, so it links into Grove apps.

## Model files and data

The checkpoints are conversions of the OpenTSLM-SP releases on Hugging Face, `OpenTSLM/llama-3.2-1b-sleep-sp` and `OpenTSLM/llama-3.2-1b-ecg-sp`. `tools/convert_checkpoint.py` writes a checkpoint folder with `encoder.safetensors`, `projector.safetensors` and `lora.safetensors` (byte for byte the weights of the paper's app), a `config.json` with the task's prompts, and a model card:

```bash
uv run tools/convert_checkpoint.py --input model_checkpoint.pt --out <folder>/llama-3.2-1b-ecg-sp-mlx --task ecg-qa
```

The demo app bundles the checkpoints from `Tests/UITests/Checkpoints/` and the evaluation data from `Tests/UITests/EvalData/`, which git ignores. Restore them with

```bash
scripts/fetch_assets.sh --checkpoints <folder with llama-3.2-1b-{sleep,ecg}-sp-mlx> <source>
```

where `<source>` is laid out like the paper artifact's `PocketTSLM/Supporting Files`, with the Sleep-EDF exports (`sleep_cot.csv`, `sleep_cot_test20.csv`) and the ECG-QA exports (`ecg_qa_cot_test.csv`, `ecg_qa_template_answers.json`, `ecg_qa_waveforms/`) in `OpenTSLM/`. The script checks every file against `scripts/assets.sha256`.

## Running the app

1. Open `Tests/UITests/UITests.xcodeproj` and select the `TestApp` scheme.
2. Choose your development team under *Signing & Capabilities*. Do not commit it.
3. Duplicate the scheme, untick *Shared*, and add the environment variable `HF_TOKEN` with a Hugging Face token whose account has accepted the Llama 3.2 license. Never commit the token. The first launch downloads the 2.5 GB base model into the app's Documents folder.
4. Run on the iPhone.

The task sheet offers single-sample runs (*EEG sample*, *ECG sample*, *My Watch ECG*). Under *Evaluations and benchmarks* it has the accuracy evaluations on 20 test samples each (*EEG eval (20)*, *ECG eval (20)*), the context-economics benchmarks (*EEG bench*, *ECG bench*) and repeated runs (*EEG var (5×)*, *ECG var (5×)*). Evaluations and benchmarks write JSON reports to the app's Documents folder: `opentslm_sleep_eval.json` and `opentslm_ecg_eval.json` with every generated output, `opentslm_context_economics[_ecg].json`, and `opentslm_repeated_{eeg,ecg}.json`.

## Evaluations on the Mac

`pockettslm-cli eval` runs a checkpoint's accuracy evaluation as the app does and writes the same report JSON. Build it with Xcode, which compiles MLX's Metal shaders, and run the binary from the build folder, `<DerivedData>/Build/Products/Debug/pockettslm-cli`:

```bash
xcodebuild -scheme pockettslm-cli -destination 'platform=macOS,arch=arm64,name=My Mac' build
pockettslm-cli eval --base <Llama-3.2-1B folder> --checkpoint Tests/UITests/Checkpoints/llama-3.2-1b-sleep-sp-mlx \
    --data Tests/UITests/EvalData --output opentslm_sleep_eval.json
```

`baselines/macos-mlx-0.29.1/` holds the outputs of both evaluations on the current MLX stack, which a run must reproduce exactly. `baselines/macos-mlx-0.21.3/` holds them on the paper's stack, and its README shows how to compare a run with them.

## Reproducing the paper

**Parity tests (§3).** Component-level Python↔Swift parity (encoder, projector, fused pipeline, RoPE, tokenizer, text serializer) against committed fixtures, no Python needed. Run them through Xcode, which compiles MLX's Metal shaders; `swift test` on the command line cannot:

```bash
xcodebuild test -scheme PocketTSLM-Package -destination 'platform=macOS,arch=arm64,name=My Mac'
```

- The encoder and projector tests use small modules with seeded random weights.
- The tokenizer test reads Meta's tokenizer from the Hugging Face cache (`~/.cache/huggingface/hub`, the revision the checkpoints pin) or from the folder in `POCKETTSLM_TOKENIZER_DIR`, and is skipped without it.
- The real-weight ECG tests run the converted ECG checkpoint and only run with `POCKETTSLM_INTEGRATION=1`, which `xcodebuild` passes on as `TEST_RUNNER_POCKETTSLM_INTEGRATION=1`. They take the checkpoint from `POCKETTSLM_ECG_CHECKPOINT`, else from `Tests/UITests/Checkpoints/`, else from Hugging Face.
- `Tests/PocketTSLMTests/generate_parity_fixtures.py` regenerates the encoder, projector and real-weight fixtures from the MLX Python reference.

Tolerances are max 1e-4 / mean 1e-5 (1e-3 for RoPE). The tests cover the pipeline that feeds the greedy decode (`Sources/PocketTSLM/LLM/Generation.swift`); the baselines check the decode end to end.

**Benchmark (§4).** Run the app on an iPhone and tap **EEG bench** / **ECG bench**: each sweeps time-series tokens, time-to-first-token, and peak memory, and writes `opentslm_context_economics[_ecg].json` to the app's Documents folder. Our reference outputs (iPhone Air, iOS 26.4.1) are in `benchmark-results/`.

## Contributing

Contributions to this project are welcome. Please make sure to read the [contribution guidelines](https://github.com/SchmiedmayerLab/.github/blob/main/CONTRIBUTING.md) and the [contributor covenant code of conduct](https://github.com/SchmiedmayerLab/.github/blob/main/CODE_OF_CONDUCT.md) first. You can find a list of contributors in the [CONTRIBUTORS.md](CONTRIBUTORS.md) file.

## License

This project is licensed under the MIT License. See [LICENSE.md](LICENSE.md) for more information.

## Citation

If you use this software, please cite it using the metadata in [CITATION.cff](CITATION.cff), which GitHub surfaces through the [*Cite this repository*](https://docs.github.com/en/repositories/managing-your-repositorys-settings-and-features/customizing-your-repository/about-citation-files) button.

## Our Research

For more information, visit the [Schmiedmayer Lab GitHub organization](https://github.com/SchmiedmayerLab).

![Schmiedmayer Lab](https://raw.githubusercontent.com/SchmiedmayerLab/.github/main/assets/footer-light.png#gh-light-mode-only)
![Schmiedmayer Lab](https://raw.githubusercontent.com/SchmiedmayerLab/.github/main/assets/footer-dark.png#gh-dark-mode-only)
