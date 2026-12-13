# Figure and analysis revision, 14 December 2026

This directory adds the final-size vector figure workflow, the scripts used for the independent eight-block confirmation, prospective inversion and free-text peer experiments, and a paired statistical summary. It leaves the earlier snapshot intact.

## Render the manuscript figures

Unpack `revision_inputs.zip` in this directory. Run `python retype.py` with PyMuPDF 1.26.7 and Matplotlib. Use ARIAL_DIR to locate your local Arial.ttf, Arial Bold.ttf and Arial Italic.ttf. On macOS the script defaults to the system supplemental fonts. The symbol fallback is Matplotlib's DejaVu Sans. The eleven original masters in `sources/` map to five main figures, two parts of Extended Data Fig. 1, and Extended Data Figs. 2–5. Include the output PDFs at native size. Labels start at 5.10 pt, with 8 pt panel letters.

## Analyses

Run `python statistics_check.py` with NumPy and SciPy after unpacking the inputs. The CSV lists within-pair differences, pointwise 95% paired t intervals and two-sided nominal P values. Sign tests are reported separately. Sampling streams are averaged within preparation blocks.

For the historical plot build use `python rebuild_main_and_ed1.py` and `python make_pub_figures.py` from this directory. Their intermediate layouts predate the final-size label pass. The frozen vector masters are the inputs to the final pass. The GPU experiment scripts require separate checkpoints, datasets and the validation modules in the review package. See each script's argument parser. Cross-architecture scripts and derived tables are in the archive. No model weights, endpoint arrays or manuscript files are included here.
