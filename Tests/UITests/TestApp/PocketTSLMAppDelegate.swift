//
// This source file is part of the PocketTSLM open-source project
//
// SPDX-FileCopyrightText: 2026 Schmiedmayer Lab and the project authors (see CONTRIBUTORS.md)
//
// SPDX-License-Identifier: MIT
//

import Grove
import GroveHealthKit
import HealthKit
import SwiftUI


class PocketTSLMAppDelegate: GroveAppDelegate {
    override var configuration: Configuration {
        Configuration(standard: HealthyStandard()) {
            HealthDataInterpreter()
            OpenTSLMInferenceService()
            HealthKitECGFetcher()

            if HKHealthStore.isHealthDataAvailable() {
                HealthKit()
            }
        }
    }
}

actor HealthyStandard: Standard, HealthKitConstraint {
    func handleNewSamples<Sample>(
        _ addedSamples: some Collection<Sample> & Sendable,
        ofType sampleType: SampleType<Sample>
    ) async throws -> HealthKitAnchorCommitAction? {
        nil
    }

    func handleDeletedObjects<Sample>(
        _ deletedObjects: some Collection<HKDeletedObject> & Sendable,
        ofType sampleType: SampleType<Sample>,
        deletedAfter: Date?
    ) async throws -> HealthKitAnchorCommitAction? {
        nil
    }
}
