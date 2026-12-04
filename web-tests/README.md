# Website checks

The public site is plain HTML/CSS/JavaScript in `docs/`. These development-only dependencies
are separate from the SDK and Runtime. Use Node 22+ and Python 3 to run:

```sh
cd web-tests
npm ci
npx playwright install chromium
npm test
```

Checks cover 320–1440px layouts, every public page, accessibility, local links, metadata,
validity states, keyboard-operated integration tabs, clipboard success/failure and motion
controls. Playwright starts a local static server on port 3021.
