# Appendix H: License guide

You found code, a model, or a dataset. May you use it? This page gives you a short path to a first answer.

**This is not legal advice.** Licenses and laws differ and change. If money, other people's data, or a company is involved, ask an expert.

## 1. Four things, four licenses

One project can have four different licenses. Check each one that you use.

| Part | Example | Where to look |
|---|---|---|
| Code | the training script | the file `LICENSE` in the repository |
| Weights | the downloaded model | the page of the model, and any file named `LICENSE` next to the weights |
| Data | the videos | the page of the dataset, and the source of the videos |
| Output | the clips that the model makes | the license of the weights often says what you may do with them |

The most common mistake is to read only the license of the code.

## 2. May I use this? A short path

Go from top to bottom, and stop at the first "no".

1. **Is there a license at all?** No: you have no clear permission. Link to it, write your own version, or ask the authors.
2. **Does it allow your purpose?** Look for "non-commercial" or "research only". Work for a company is usually commercial, even if the product is free.
3. **Does it allow your region?** Some licenses exclude whole countries. This can also count for the countries of your **users**.
4. **Is there a limit on size?** Some licenses need a special permission above a certain yearly revenue or number of users.
5. **What must you do in return?** Often: keep the license text, name the authors, say what you changed. Sometimes: publish your own work under the same license.
6. **Is anything forbidden?** Some licenses list uses that are not allowed, such as watching people or making false news.
7. **Was it built from something else?** A model that was adapted from another one also carries the terms of the first one.

Then write down the answer, the date, and the exact version. A license can change for the next version.

## 3. Common licenses in simple words

| License | Commercial use? | What you must do |
|---|---|---|
| MIT, BSD | yes | keep the license text |
| Apache-2.0 | yes | keep the license text and notices, and say what you changed |
| CC0 | yes | nothing. Naming the source is still polite |
| CC BY 4.0 | yes | name the authors, link to the license, and say what you changed |
| CC BY-SA 4.0 | yes | the same, and share changed versions under the same license |
| CC BY-NC 4.0 | **no** | the same as CC BY, but only for non-commercial use |
| A license with its own name | read it all | it often has limits for regions, revenue, or uses |
| No license | **no clear permission** | ask the authors |

The names tell you little. "Open" in the title of a project does not mean that you may use it as you like.

## 4. By region and purpose

| Your situation | Watch out for |
|---|---|
| You learn at home | Nearly everything with a license is fine. Be careful when you publish your weights |
| You publish a model or a course | Non-commercial parts limit everybody who builds on your work |
| You work for a company | Non-commercial parts are out. Check the limits on revenue |
| You or your users live in the EU, the UK, or South Korea | Some large video models exclude these regions |
| You or your users live in the United States | At least one large video model excludes this region, too |
| Your data shows real people | Laws on personal data and on faces and voices apply, whatever the license says |

Our list of [license traps](../../docs/resources.md#15-license-traps) names the projects behind these rows, with links. Check the date on that page, because licenses change.

## 5. How this course does it

- Our code is under Apache-2.0. Our text and pictures are under CC BY 4.0.
- We never copy code without a license, or with non-commercial terms. We link to it and write our own.
- Each pretrained part that you can load has an entry in `flowworld/components.toml`: its source, its exact version, its license, and its limits. A test checks this list.
- Each dataset has a card. [The CoinRun card](../../data/cards/coinrun.md) is an example with credits for each picture.

You can copy this system for your own project. It takes a few minutes for each part, and it saves you from bad surprises.

## 6. Exercise

Choose one model from the [resource list](../../docs/resources.md#7-video-vaes-3d-tokens-and-full-models). Follow the path in section 2, and write one line for each step. Which step was the hardest to answer?
