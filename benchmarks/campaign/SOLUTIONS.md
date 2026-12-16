# Solution explorer

[Home](../../README.md) · [Research index](RESEARCH-INDEX.md) · [Reported gains and failures](NOTEBOOKS.md) · [Code graphs](README.md)

Start with a decision you could change. For example, when two satellite segmentation models disagree, should you combine logits or probabilities before choosing a cutoff?

```bash
python -m rigorml solutions --contest kelp-wanted
python -m rigorml solutions "energy demand cold start" --limit 3
python -m rigorml solutions --method catboost --kind primary --limit 4 --json
python -m rigorml solutions --stage validation --exclude titanic --html validation.html
python -m rigorml solutions --html solutions.html
```

Open the HTML file locally. Search by team, task or method, then click a contest to compare ranks. The export contains every match after filtering. The CLI limits printed results. Files are created exclusively, so pick a new filename to save another view. It works offline until you follow a source link. The CLI also expands common Russian terms such as `сегментация облаков`.

![The explorer compares three satellite segmentation entries and suggests one local test per team](../../assets/explorer.png)

## Read one contest

The [Kelp Wanted organizer table](https://github.com/drivendataorg/kelp-wanted/blob/8a64163e1c9ede82bf69dbed0f9ee27a074fb7d5/README.md#L25-L29) describes three distinct choices. The comparisons below are our transfer proposals.

| Team | Reported step | Matched test to run |
|---|---|---|
| Team Epoch IV | Combine logits before fitting a threshold | Compare with probability averaging on the same checkpoints. Tune each cutoff inside development |
| xultaeculcis | Sample tiles according to scene content | Vary the sampling mix while holding training steps fixed. Measure false positives on empty tiles |
| ouranos | Filter predictions by land and water | Apply the same mask to fixed predictions. Count lost true positives near the coast |

Keep all crops from a scene together. If the deployment question is generalization to new regions, withhold whole regions. A leaderboard gap mixes many changes and cannot identify the effect of one feature.

## Evidence and coverage

| Source | Count | What you can infer |
|---|---:|---|
| [DrivenData winners](https://github.com/drivendataorg/competition-winners/tree/c5daf064000f042159d11a9fe45e93db4eab4e2e) | 36 teams, 12 contests | Organizer-reported approaches for ranks 1–3, with [36 proposed controls](solutions/paths.json). The image similarity entry uses the matching track |
| [Meta Kaggle](https://www.kaggle.com/datasets/kaggle/meta-kaggle/versions/2431) | 2,661 ranked primary posts | Final placement, discussion link and verified text fingerprint. The [50 patterns](solutions/methods.tsv) match 6,801 distinct post–method pairs across 2,077 posts |
| [Community directory](https://github.com/faridrashidi/kaggle-solutions/blob/32fd5cba5ea3e17802c56fd080f2b273b68f35c9/data/competitions.yml) | 804 additional URLs, including 278 code links | Leads with a community rank. Check the original placement, availability and licensing. [MIT notice](solutions/NOTICE.txt) |

The register has **3,501 materials across 627 contests**, representing 2,960 distinct contest and rank pairs. A team can link multiple files. Teams can tie. Counts overlap with the larger research index. Do not add them up as separate implementations. The directory import encountered 55 disagreements on a reused URL. A primary rank takes precedence. Ambiguous directory-only records are dropped.

For a primary post, one match per method has a one-based normalized line number and SHA-256. A question mark flags nearby language about failure or omission. Read the passage to determine intent. The [63 earlier comparisons](effects-c84.json) and [12 new comparisons](solutions/contrasts-2431.json) appear next to the relevant posts with their evaluation panels. The green comparison boxes propose new local experiments.

## How agents should use it

1. Freeze the task, evaluation population, cutoffs and budget. For a blind study, lock the plan before opening related solutions. Use the same exclusions in every command. Excluding a contest filters its records before ranking and export. This does not detect aliases or cross-references in other contests.
2. Start with `brief` or `investigate`. They only surface organizer paths for specific matches, and suppress these suggestions when given unavailable inputs or exclusions. Paper-only briefs stay separate.
3. Inspect source lines and code. Contrast at least two teams. Distinguish shared choices from a change that one team tested against a control.
4. Choose one comparison and estimate paired uncertainty. Record regressions and cost together with gains.

The [12 fixture queries](solutions/queries.json) found the intended organizer contest first in every case. The tests exercise known examples and exclusions. They do not measure blind retrieval quality. The new rules found matches in 711 posts with empty earlier drafts. Twelve posts matched only the original rules, which are still available in the research index.

## Rebuild and verify

```bash
python -m rigorml solutions --verify
python -m unittest benchmarks.campaign.tests.test_solution_register
```

The optional source rebuild uses PyYAML 6.0.3. Recreate `openers.json` with the [primary source audit](NOTEBOOKS.md). Read the exact directory revision above and save each pinned DrivenData README under `ORGANIZERS/SLUG.md` using the links in `paths.json`. Keep original posts and third-party code outside the checkout.

```bash
python -m benchmarks.campaign.solution_register openers.json competitions.yml ORGANIZERS /tmp/register.json.gz
```

The compiler verifies organizer row hashes, the directory bytes and the primary topic, placement and text hash against the existing SQLite snapshot. Compare its uncompressed digest with `solutions --verify`. The public index stores links, original analysis and fingerprints.


## Refresh the competition sources

The December release uses [Meta Kaggle version 2431](https://www.kaggle.com/datasets/kaggle/meta-kaggle/versions/2431). Download the four CSV tables listed in the [manifest](solutions/meta-2431.json) to a private directory. Keep the uncompressed names. The compiler verifies their bytes and opens the first post only when the team, competition forum and topic agree. It checks the cited spans of the new manual comparisons. Use an empty output path.

```bash
python -m benchmarks.campaign.refresh_solutions /path/to/private/tables /tmp/register-new.json.gz
python -m rigorml solutions --verify
python -m rigorml solutions --contest playground-series-s6e11 --json
```

Compare the two uncompressed digests. The bundled snapshot contains source links, ranks, classifications and hashes. The 2,665 qualifying links yielded 2,663 available first posts. Two normalized texts repeated an earlier text. The 2,661 retained posts include 186 new URLs. Three previously indexed URLs dropped out of the active set. The earlier index remains available via `read_catalog(historical=True)` in `ml_system.campaign.solutions`.

The scanner ignores URLs and requires complete pattern matches at word boundaries. When a line flags a possible failure, that occurrence takes priority for review. A match can still refer to prior work. Check the original description before using a method. For an example, see the [ten frozen tasks and the Wunder review](../system/auto/retrospective/README.md).
