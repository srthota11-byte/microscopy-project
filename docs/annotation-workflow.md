# Correcting nuclei for lab-specific training

1. Open an ND2 and select its native Z plane in the local inspector.
2. Analyze with watershed or explicitly load StarDist and analyze. The current
   prediction becomes a starting draft, never an automatically accepted label.
3. Expand **Correct DAPI / nuclei masks for training**. Choose crop size and
   full-frame X/Y origin, then **Start correction crop**.
4. Use the editor's tool menu:
   - **Select label**: click an object to populate its label ID.
   - **Add polygon**: click around a missing nucleus, then Apply edit.
   - **Redraw selected label**: select its ID first, outline its complete intended
     boundary and apply. Overlap with other labels is rejected.
   - **Merge clicked labels**: click the pieces of one nucleus, then apply.
     Redraw afterward if the missing pixels between fragments need inclusion.
   - **Delete clicked label**: click a false object and apply.
   - **Split with line**: drag across one merged object past both boundaries and
     apply. The operation preserves foreground, assigning the cut pixels to the
     nearest resulting piece. Redraw a boundary if that assignment is unsuitable.
   - **Undo last edit**: restores one prior mask; up to 20 undos retained.
5. Inspect the entire crop, including missed objects and background. Enter
   reviewer initials and the actual mouse ID. Select development, validation or
   test. All crops and slices from one mouse must use one partition; saving a
   conflicting partition for that mouse in the same annotation folder is rejected.
6. Confirm review and save. A new annotation directory contains native `image.tif`,
   integer `labels.tif` and `case.json` with source hash, plane/crop coordinates,
   reviewer, partition and edit log. Download the ZIP if needed. Originals and
   automatic predictions remain untouched. Further edits require review again.

Keep one annotation root for the project so the mouse-partition guard can see all
saved cases. Changing mouse IDs or separate roots can bypass grouping; review
those assignments before training. Saved files are reviewed crops, not full-plane
references with presumed negative pixels outside the crop.

Start with representative dense, sparse, bright and dim crops. Correct every
nucleus within a crop rather than only easy objects. Define treatment of partial
edge nuclei consistently with the mentor. These user-reviewed annotations can be
used for development; independent review is useful for validation/test examples.

This release creates correction data. It does not start training automatically or
claim a fine-tuned model exists. The next training step will use development
examples only, choose parameters on validation mice and evaluate once on reserved
test mice. Annotation volume needed depends on the observed learning curve.
