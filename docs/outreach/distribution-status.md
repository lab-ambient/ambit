# Distribution and search status

Updated December 3, 2026. Submission is not the same as approval, publication or search indexing.

| Destination | Status | Evidence / next step |
| --- | --- | --- |
| GitHub repository discovery | Updated | Descriptive About text, ten relevant topics and project homepage |
| GitHub Pages | Published | https://lab-ambient.github.io/ambit/ — overview, guide, comparison and FAQ verified HTTP 200 |
| LibHunt | Published; website update pending | https://www.libhunt.com/r/ambit — submission automatically approved. The Apache License 2.0 label is now correctly recognized as OSI-approved. The new project website was submitted as a separate metadata update and awaits approval. |
| IndexNow | Accepted for validation | HTTP 202 for the four public HTML pages; not evidence of indexing or ranking |
| DevHunt | Awaiting account sign-in | A sign-in link was sent to the maintainer-provided contact address; the platform requires opening it in the same browser before the submission form |
| DEV Community | Not submitted | Sign-in required; AI-assisted promotional content is restricted by its guidelines |
| Hacker News | Not submitted | Official rules prohibit generated post text and automated posting; maintainer must write and submit personally |
| FindOpenSource.dev | Not submitted | Current directory asks for at least 100 stars; not an appropriate early-stage target |
| OpenSourceAlternative.to / .dev | Not submitted | Require a meaningful proprietary-product replacement; Ambit is not positioned as one |
| Awesome Multimodal AI | Not submitted | Contribution rules reject self-promotion and may decline early-stage additions |
| SaaSHub | Not submitted | Submission guidance requests human submission; do not bypass it |

## Search implementation

- Plain HTML pages with descriptive titles and descriptions, one H1 per page and semantic navigation.
- Canonical URLs, Open Graph/Twitter card metadata, the approved banner and mobile layout.
- SoftwareSourceCode/WebPage/FAQPage JSON-LD matching visible content; no fabricated ratings or reviews.
- XML sitemap and a public IndexNow key scoped to /ambit/.
- Optional llms.txt source map with explicit supported capabilities and limitations.
- Evidence links to source code, the implementation roadmap and a specific passing CI run.

No robots.txt was placed under /ambit/: crawlers read robots.txt at the host root. No search ranking, AI citation or rich-result eligibility is guaranteed. llms.txt is a convenience source map, not a proven ranking mechanism. Search Console/Bing Webmaster ownership and reporting remain account-dependent.

## Sources checked

- https://developers.google.com/search/docs/fundamentals/ai-optimization-guide
- https://www.indexnow.org/documentation
- https://news.ycombinator.com/newsguidelines.html
- https://dev.to/guidelines-for-ai-assisted-articles-on-dev/
- https://devhunt.org/the-story
- https://findopensource.dev/submit
- https://opensourcealternative.to/submit
- https://opensourcealternative.dev/submit/
- https://github.com/brandonhimpfen/awesome-multimodal-ai/blob/main/CONTRIBUTING.md

Continue with the authenticated DevHunt form before expanding to additional account-gated platforms. Record the final listing URL and review state after submission. No paid placements or bulk messaging have been purchased or sent.
