# Kaggle publication (Linked Model Creator badge)

## What is confirmed
Kaggle's official progression page lists **Linked Model Creator**: *"Created a model from a link to a
remote URL, Github repository, or Google Cloud Storage bucket."* The *API Model Creator* badge is separate
(CLI/API uploads do **not** count as linked). The badge is only earned when Kaggle shows it on your profile.

## What is NOT confirmed
I could not retrieve Kaggle's detailed "import from link" documentation (the docs page returned no
content here), so I have not verified whether a GitHub link imports the whole repository, a sub-directory
or a single file, nor the exact framework requirements. Verify these in the Kaggle UI before relying on it.

## Prepared source
`kaggle_model/` is self-contained: the fitted sklearn pipeline (`careerpath_model.joblib`), metadata,
`inference.py`, pinned `requirements.txt`, a model README, and the vendored `careerpath_ai/` package
(required to unpickle the pipeline). Standalone inference was verified with the package uninstalled.
Rebuild with `python scripts/build_kaggle_bundle.py` after retraining.

## Procedure (do this yourself in the browser)
1. Push this repo to GitHub (public) so Kaggle can reach it.
2. Kaggle -> **+ Create -> New Model** (https://www.kaggle.com/models?new=true).
3. Fill in title/slug (e.g. `careerpath-ai-learning-stage`), description, visibility.
4. Add a variation: framework **Scikit-learn**, and choose the **link / GitHub import** option for files.
   Point it at `https://github.com/alokxyadav/careerpath-ai`. If the UI lets you choose a path/branch, use
   `kaggle_model/`; if it imports the whole repo, the model file is at `kaggle_model/careerpath_model.joblib`
   (also `models/`).
5. Set license (MIT), add usage notes, and wait for processing.
6. Check your Kaggle profile for the badge; allow time for it to appear.

Fallback if linked import rejects the file layout: upload the `kaggle_model/` contents via the UI/CLI to
get a valid model page, then re-import by link. Do not claim the badge until Kaggle displays it.
