# What changed in the evidence library?

An experiment, a citation and a line of code answer different questions. One discussion can support several claims. Count its source once when assessing corroboration. Keep the individual observations for follow-up tests.

## Compare two revisions offline

From a checkout with the system requirements, export an inventory and keep the printed receipt separately. The optional program audit examines the larger archive of notebook metadata. It has a separate fingerprint. It is not included in the decision-card receipt.

```bash
python -m rigorml auto catalog --programs --save /tmp/evidence-before.json
# After updating the checkout, replace SAVED_DIGEST with the previous receipt.
python -m rigorml auto catalog --programs --previous /tmp/evidence-before.json \
  --expect SAVED_DIGEST --save /tmp/evidence-after.json
```

The delta lists additions, removals and changed fields. A new interpretation can change a local card while its source stays the same. An altered version, program digest, result file or available license notice warrants a new review. The previous receipt is checked before exporting the next file. Existing snapshots are never overwritten.

## Latest competition refresh

The [December update](../../campaign/SOLUTIONS.md#refresh-the-competition-sources) brought the inventory to **8,010 records from 2,814 source keys**. At that point the searchable index had 7,963 entries. Three more [multichannel transfer comparisons](multichannel/README.md) bring the searchable total to 7,966. It includes 6,801 mentions across 2,077 discussions and 75 reviewed changes from 55 reports. These categories overlap. Re-indexing added 1,067 record IDs, removed 421 and changed 102 in place. A new line locator or a changed extraction rule can change these IDs even on an old discussion.

## Earlier snapshot on December 16, 2026

[Recorded comparison](source-audit.json) · [Code](../../../ml_system/auto/catalog.py) · [Program audit](../../../ml_system/auto/programs.py)

| Evidence group | Records | Source keys within group | Version or excerpt hints | License hints |
|---|---:|---:|---:|---:|
| Competition mentions | 6,167 | 1,927 | 6,167 | 0 |
| Reviewed methods outside the code supplement | 504 | 240 | 191 | 0 |
| Searchable notebooks | 414 | 414 | 414 | 0 |
| Organizer sources | 68 | 12 | 68 | 0 |
| Author reports | 63 | 47 | 63 | 0 |
| Papers | 58 | 58 | 58 | 58 |
| Pinned implementations and one interface | 46 | 46 | 46 | 29 |
| Measurements | 28 | 11 | 28 | 0 |
| Reader study datasets | 16 | 16 | 16 | 16 |

There were **7,364 records and 2,662 source keys** across groups. Counts within groups overlap. The searchable idea index contained 7,317 entries. Of the 46 code references, 15 also appear as extracted methods. The check joins those only when the identifier, title, source and mechanism agree. Another 31 references and 16 study datasets extend this audit beyond the idea index. No new independent votes are inferred from this join.

The baseline was reconstructed from [v1.8.0](https://github.com/moti4k/RigorML/tree/v1.8.0) by applying the same identity rules to its available search records and method cards. The audit added 117 records and changed the metadata of 22 existing references. Nineteen had changed rights hints and five gained fingerprints for unclassified license files, with two references in both counts. The 58 newly indexed paper entries include previously known readings. The previous-version check measures coverage of the index and its metadata. It cannot date discovery or prove score improvements. Rebuilding the current snapshot with a different Python hash seed returned an empty delta.

**What a key establishes.** URL fragments are dropped for document identity. GitHub commit pins and arXiv revisions are separated from the document path. Local reports are hashed under the benchmark directory. An excerpt digest covers only the cited excerpt. A normalized notebook hash groups repeated code. Mirrors on different sites and closely related datasets can still be counted separately. Missing evidence stays unknown.

## Larger notebook archive

The archive had the same fingerprint in both checkouts. Its 85,627 source records have stored byte digests. Normalization gives 85,295 programs, including 39,614 with at least one graph edge. Only 1,152 source records have an explicit notebook version, and none has a recorded license hint in this archive. The audit verifies the indexed relationships and fingerprints. It does not retrieve all original notebooks, verify their current availability or authorize redistribution.

## Recheck upstream references

The offline commands do not call a network service. The following optional commands make public requests. The first uses the authenticated GitHub CLI on github.com. The second reads public arXiv listings with a pause between requests. Review the output before modifying the catalogue. Both checks leave source files untouched.

```bash
python -m benchmarks.system.auto.source_review --github
python -m benchmarks.system.auto.source_review --arxiv
```

The [pinned code records](../../../ml_system/methods.json) matched all 46 implementation SHA-256 digests. The [GitHub license endpoint](https://docs.github.com/en/rest/licenses/licenses#get-the-license-for-a-repository) returned a recognized repository-level identifier for 29 commits, an unclassified file for eight and HTTP 404 for nine. A 404 only describes the response. The repository result can miss file-specific terms. Previously recorded hints for skforecast and NeuralForecast were retained as history because the pinned requests returned NOASSERTION. Check the original files and dependencies before reuse.

The [58 paper listings](../../../ml_system/auto/paper_listings.json) retain the previously pinned PDF digest and the latest observed version number and notice URL. These fields are separate because a current listing may refer to a different PDF. The paper check only compares listing metadata. Use the existing PDF digest and page checks for quoted evidence. A link to an arXiv distribution agreement does not specify a reusable code license.
