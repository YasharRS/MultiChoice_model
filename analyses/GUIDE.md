# Working with the analysis catalog

[Browse all records](README.md) · [R10 replay](../publication/r10/README.md) · [Data access](../research/r10_review/REPRODUCIBILITY.md)

The catalog groups the human and model analyses by question. The same file may support multiple records. Counts describe topics, follow-ups and references. They do not count independent experiments. The record IDs are stable across status changes.

## Reading the evidence

- **Reported** means an interpretation is documented in the record or an accompanying report.
- **Review needed** identifies existing numerical output that needs a focused interpretation.
- **Follow-up** and **In progress** identify open questions and active work. Once an interpretation is available, move the record to **Reported**, as in [N01](01_behavior/N01_figure4_cow/analysis.md).
- **Proposed** denotes optional new research. These records carry no claim of a completed experiment.
- **Reference** and **History** separate verification material and development trials from the fitted results.

All ten repeats were retained. Interpret changes using the direction specified in each record. The Figure 3 analysis uses Wang minus human, while some statistical reviews use human minus Wang. R10 is the frozen reference. These comparisons describe fits on the existing images and participants.

## Public files

The catalog includes numerical summaries, English reports, public analysis code links and unchanged PDF plots. Reproduction of individual-level analyses requires authorized records. Human trial records, credentials, local source manifests, trained starting checkpoints and stimulus photographs are excluded. The four figures that contain photographs (1, 2, S1 and S12) and the full manuscript remain under separate access controls. The underlying analyses are indexed in A05, A11 and A14. See [A02](08_sources/A02_manuscript/analysis.md) for the interpretation guides.

Local paths and rendering metadata were removed from selected JSON exports. The task estimates were preserved. The [snapshot register](snapshots.json) stores SHA-256 digests of the public files. The statistical audit describes earlier versions where relevant.

## Updating the catalog

1. Use the existing record for an update. For a new topic, copy [the template](tools/template.md) into a directory such as `01_behavior/A36_example/analysis.md`. Give it a unique ID that matches its folder. Use English in every public record, report and label.
2. Describe the question and unit of analysis. When interpretation is complete, change the status to `Reported`, replace the `Next step` heading with `Finding` and document the result and limits.
3. Put one relative Markdown link per line under `## Evidence`. For example, use `- [Replay guide](<../../../publication/r10/README.md>)`. Add only reviewed public summaries or plots to `files/`. Register their digests in `snapshots.json`. Retain existing snapshots under their original names.
4. Run `python -B refresh.py` here with Python 3.10 or later. On Windows, [Refresh.cmd](Refresh.cmd) rebuilds and opens the offline view. The generated `README.md` and `index.html` are derived from the records. Run `python -B refresh.py --check` to check the published views and all snapshot hashes without modifying the files.
5. Review the changes before publishing. For record edits and new records that use existing evidence, [Sync.cmd](Sync.cmd) runs the checks, commits the records and indexes to the model repository, pushes to `main`, and verifies the remote revision. It runs only when invoked. New attachments, code changes and report revisions need a reviewed Git commit and push. The helper stops if it finds such files, staged work or diverging revisions.

The catalog is a record of analyses. Simulation status and selected model parameters continue to come from the research controllers and their verification records.
