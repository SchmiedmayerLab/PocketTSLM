//
// This source file is part of the PocketTSLM open-source project
//
// SPDX-FileCopyrightText: 2026 Schmiedmayer Lab and the project authors (see CONTRIBUTORS.md)
//
// SPDX-License-Identifier: MIT
//

import XCTest


final class LaunchTests: XCTestCase {
    @MainActor
    func testLaunch() {
        let app = XCUIApplication()
        // The app skips its setup in previews. The setup downloads a gated model, which this test does not need.
        app.launchEnvironment["XCODE_RUNNING_FOR_PREVIEWS"] = "1"
        app.launch()

        XCTAssert(app.navigationBars["PocketTSLM"].waitForExistence(timeout: 30))
        XCTAssertFalse(app.staticTexts["Setup failed"].exists)
    }
}
