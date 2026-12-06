import { test, expect } from "@playwright/test";
import AxeBuilder from "@axe-core/playwright";
import fs from "node:fs";
import path from "node:path";

for (const width of [320, 390, 768, 1440]) {
  test(`pages and metadata at ${width}px`, async ({ page }) => {
    await page.setViewportSize({ width, height: 900 });
    for (const route of [
      "/",
      "/guide.html",
      "/compare.html",
      "/faq.html",
      "/benchmarks.html",
    ]) {
      await page.goto(route);
      await page.evaluate(() => document.fonts.ready);
      await expect(page.locator("h1")).toHaveCount(1);
      await expect(
        page.locator('.footer-links a[href="compare.html"]'),
      ).toBeVisible();
      await expect(
        page.locator('.footer-links a[href="faq.html"]'),
      ).toBeVisible();
      await expect(page.locator("link[rel=canonical]")).toHaveAttribute(
        "href",
        /https:\/\/lab-ambient.github.io\/ambit\//,
      );
      expect(
        await page.evaluate(
          () => document.documentElement.scrollWidth <= innerWidth,
        ),
      ).toBe(true);
      expect((await new AxeBuilder({ page }).analyze()).violations).toEqual([]);
    }
  });
}

test("all availability combinations retain explicit validity", async ({
  page,
}) => {
  await page.goto("/");
  const a = page.locator("[data-input=a]"),
    b = page.locator("[data-input=b]");
  await expect(page.locator("#demo-status")).toHaveText("valid");
  await a.click();
  await expect(page.locator("#mask-code")).toHaveText("[false, true]");
  await expect(page.locator("#demo-status")).toHaveText("valid");
  await b.click();
  await expect(page.locator("#demo-status")).toHaveText("unavailable");
  await expect(page.locator("#demo-valid")).toHaveText("valid: false");
  await a.click();
  await expect(page.locator("#mask-code")).toHaveText("[true, false]");
  await expect(page.locator("#demo-status")).toHaveText("valid");
  expect((await new AxeBuilder({ page }).analyze()).violations).toEqual([]);
});

test("keyboard tabs, selected-code copy and clipboard failure", async ({
  page,
  context,
}) => {
  await context.grantPermissions(["clipboard-read", "clipboard-write"]);
  await page.goto("/");
  await page.getByRole("tab", { name: "CLI", exact: true }).focus();
  await page.keyboard.press("ArrowRight");
  await expect(
    page.getByRole("tab", { name: "C++", exact: true }),
  ).toBeFocused();
  await expect(page.locator("#panel-cpp")).toBeVisible();
  await page.getByRole("button", { name: "Copy code" }).click();
  expect(await page.evaluate(() => navigator.clipboard.readText())).toContain(
    "ambit::Runtime",
  );
  await page.getByRole("tab", { name: "HTTP", exact: true }).click();
  await expect(page.locator("#interface-note")).toContainText(
    "Authentication and TLS are not included",
  );
  await page.evaluate(() => {
    navigator.clipboard.writeText = async () => {
      throw Error("denied");
    };
  });
  await page.getByRole("button", { name: "Copy code" }).click();
  await expect(page.getByRole("status")).toContainText("copy it manually");
  await page.getByRole("tab", { name: "HTTP", exact: true }).focus();
  await page.keyboard.press("Home");
  await expect(
    page.getByRole("tab", { name: "CLI", exact: true }),
  ).toHaveAttribute("aria-selected", "true");
});

test("motion is pausable, suspends offscreen and honors reduced motion", async ({
  page,
}) => {
  await page.goto("/");
  const figure = page.locator(".flow-figure");
  await expect(figure).toHaveAttribute("data-motion", "running");
  await page.getByRole("button", { name: "Pause signals" }).click();
  await expect(figure).toHaveAttribute("data-motion", "paused");
  await page.getByRole("button", { name: "Resume signals" }).click();
  await page.locator(".site-footer").scrollIntoViewIfNeeded();
  await expect(figure).toHaveAttribute("data-motion", "paused");
  await figure.scrollIntoViewIfNeeded();
  await expect(figure).toHaveAttribute("data-motion", "running");
  await page.emulateMedia({ reducedMotion: "reduce" });
  await expect(
    page.getByRole("button", { name: "Reduced motion" }),
  ).toBeDisabled();
  expect(
    await page
      .locator(".packet")
      .first()
      .evaluate((e) => getComputedStyle(e).animationName),
  ).toBe("none");
});

test("local links and shared brand assets resolve", async () => {
  const root = path.resolve("../docs");
  for (const file of [
    "index.html",
    "guide.html",
    "compare.html",
    "faq.html",
    "benchmarks.html",
  ]) {
    const html = fs.readFileSync(path.join(root, file), "utf8");
    for (const [, url] of html.matchAll(/(?:href|src)="([^"#]+)"/g)) {
      if (/^(https?:|mailto:)/.test(url)) continue;
      expect(fs.existsSync(path.resolve(root, url.split("#")[0]))).toBe(true);
    }
    expect(html).toContain("assets/ambit-mark.svg");
    expect(html).toContain("assets/ambit-social.png");
  }
});

test("benchmark visualizations retain both platforms and the matched manual control", async ({
  page,
}) => {
  const summary = JSON.parse(
    fs.readFileSync("../benchmarks/summary.json", "utf8"),
  );
  expect(summary.fusion).toHaveLength(20);
  expect(summary.native).toHaveLength(10);
  await page.goto("/");
  const section = page.locator(".benchmark-section");
  await expect(section.locator(".benchmark-bar-row")).toHaveCount(10);
  for (const platform of ["macos", "linux"]) {
    const card = section.locator(
      `.benchmark-platform[data-platform="${platform}"]`,
    );
    for (const arm of [
      "manual_concat_clean",
      "manual_concat_dropout",
      "ambit_concat_dropout",
      "ambit_gated_dropout",
      "ambit_latent_dropout",
    ]) {
      const rows = summary.fusion.filter(
        (r) => r.record === "fusion-" + platform && r.arm === arm,
      );
      const mean =
        rows.reduce((s, r) => s + r.single_loss_mean, 0) / rows.length;
      await expect(card).toContainText((100 * mean).toFixed(2) + "%");
    }
  }
  await expect(section).toContainText(
    "manual-dropout control matches Ambit concat",
  );
  await section
    .getByRole("link", { name: "Explore every result and runtime cost" })
    .click();
  await expect(page.locator("table")).toHaveCount(7);
  await expect(page.locator("#native-tensors")).toContainText("Checked ORT");
  await expect(page.locator("main")).toContainText(
    "not a per-framework memory comparison",
  );
  for (const row of summary.native) {
    await expect(page.locator("main")).toContainText(
      row.ambit_p50_ms.toFixed(6),
    );
    await expect(page.locator("main")).toContainText(
      row.direct_p50_ms.toFixed(6),
    );
  }
});
