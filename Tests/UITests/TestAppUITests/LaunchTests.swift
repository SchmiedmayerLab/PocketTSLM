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
        app.launchArguments = ["--skip-model-setup"]
        app.launch()

        XCTAssert(app.navigationBars["PocketTSLM"].waitForExistence(timeout: 30))
    }
}
