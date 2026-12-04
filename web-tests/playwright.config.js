import { defineConfig } from "@playwright/test";
export default defineConfig({
  testDir: ".",
  testMatch: "site.spec.js",
  workers: 2,
  timeout: 30000,
  use: {
    baseURL: "http://127.0.0.1:3021",
    browserName: "chromium",
    channel: process.env.AMBIT_BROWSER_CHANNEL,
  },
  webServer: {
    command: "python3 -m http.server 3021 --bind 127.0.0.1 --directory ../docs",
    url: "http://127.0.0.1:3021",
    reuseExistingServer: !process.env.CI,
  },
});
