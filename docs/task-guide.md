# Task Guide
 
This document defines the tasks of each member and the rules that keep all parts compatible. Each member reads Sections 1 to 4 and the section of their own part.
 
The project decisions are in [`project-direction.md`](project-direction.md). If the two documents disagree, `project-direction.md` wins and the team lead (VK) must be told.
 
**Contents**
 
1. [Project in short](#1-project-in-short)
2. [Rules for everyone](#2-rules-for-everyone)
3. [Owners and files](#3-owners-and-files)
4. [Shared files and their format](#4-shared-files-and-their-format)
5. [VK: repository, features, slides (second half)](#5-vk-repository-features-slides-second-half)
6. [D: evaluation, feature selection, classification](#6-d-evaluation-feature-selection-classification)
7. [AK: PCA and clustering](#7-ak-pca-and-clustering)
8. [L: data analysis, slides (first half)](#8-l-data-analysis-slides-first-half)
9. [H: figures, error analysis, Q&A sheet](#9-h-figures-error-analysis-qa-sheet)
10. [K: report](#10-k-report)
11. [Result form](#11-result-form)
 
---
 
## 1. Project in short
 
**Goal:** recognize 11 hand-drawn circuit symbols from the strokes of each drawing.
 
**Pipeline:** drawings (JSON) → cleaning → landmark features → feature selection or PCA → kNN and random forest → evaluation.
 
| Set | People | Drawings | Use |
|---|---|---|---|
| Development | P1–P5 | 1,636 after cleaning | All analysis, choices and tuning |
| Final test | P6–P7 | 658 expected, to be confirmed with the loader | One final evaluation, run once |
 
**Methods used**
 
| Part | Methods | Scores |
|---|---|---|
| Dimension reduction | PCA | Variance kept |
| Feature selection | Variance filter, random forest importance | — |
| Classification (main part) | kNN, random forest | Accuracy, confusion matrix |
| Clustering (optional) | k-means, AHC with complete linkage | Davies-Bouldin, Accuracy, NMI |
 
**Not used:** SVM, DBSCAN, perceptron, neural networks, deep learning, image or pixel features. AI assistants often suggest them because they are common. They must not be added.
 
---
 
## 2. Rules for everyone
 
### 2.1 Data rules
 
These rules protect the results. Breaking one of them makes the results wrong, even if the code runs.
 
1. **P6 and P7 are the final test.** No choice, threshold, figure or statistic about features may use them. The only exceptions are the number of drawings and the final test itself.
2. **Split by person, never at random.** Do not use `train_test_split` or ordinary k-fold on the drawings. Drawings of the same person are similar, so a random split gives scores that are too high.
3. **Leave-one-person-out:** 5 folds on P1–P5. Each fold trains on four people and validates on the fifth.
4. **Fit on the training part only.** Standardization, feature selection and PCA are fitted on the four training people of each fold, then applied to the fifth.
5. **Only the features of the feature table are model inputs** (Section 4.1). Never use `id`, `person`, `round` or `device_pair` as input. `label` is the answer to predict, not an input.
6. **Never edit the raw JSON files.** Always load drawings with `src/load_data.py`.
7. **Never invent a result.** Every number in the report and slides must come from code that was run. A missing number is written as `[MISSING: owner]`.
 
### 2.2 Privacy rules
 
The repository is public. The drawings are private.
 
- Everything that contains drawings or one row per drawing stays in `data/`, which Git ignores. This includes the raw JSON, the feature tables, the prediction files and pictures of drawings.
- `figures/` is public. It holds only charts of totals or averages, the PCA and clustering plots, and the pipeline diagram.
- Contributors are named only by their codes, P1–P7. No real names.
- Clear the output of a notebook before a commit if it shows drawings or table rows.
- Private files are shared only in the private team folder. Only D downloads and uses `features_test.csv`. The steps to download and save the files are in `AGENTS.md`, Section 5. Result forms are shared only in the team's Google Docs file. Its link is never written in this repository.
- Run `git status` before each commit. If a file from `data/` is listed, stop and tell VK.
 
### 2.3 Code rules
 
- Language: Python, with `numpy`, `pandas`, `scikit-learn` and `matplotlib`. Ask VK before adding another library.
- Write the simplest code that does the task. No extra options, classes or features.
- Use `random_state=0` wherever a method is random, so that results can be repeated.
- Run scripts from the root folder of the repository, for example `python src/pca.py`.
- Do not write feature names in the code. The feature list can change (see Section 4.1).
- Save figures from code with `savefig`, at 300 dpi or as PDF. No screenshots.
- Write axis names, units and a legend on each chart.
 
### 2.4 Git rules
 
- One task = one branch, created from the newest `main`. Changes reach `main` through a pull request.
- Branch name: `type/short-task`, in lowercase, without the name of the member. Example: `feat/pca`.
- Change only the files listed for that member in Section 3.
- Commit message: `type(scope): summary`, where type is `feat`, `fix`, `docs` or `chore`. Example: `feat(pca): add variance plot`.
- The full Git steps are in `AGENTS.md`, Section 4.
 
### 2.5 No waiting
 
- If a shared file is not final, work with its latest version and run the code again later.
- If a shared file does not exist yet, write the code with a small invented table in the same format. Delete that table and all its results afterwards. They never go into the report or slides.
 
### 2.6 Fixed choices and free choices
 
The fixed choices keep the parts compatible and the results comparable. The owner makes the free choices on P1–P5, without asking VK, and writes the values tried and the reason in the result form.
 
| Fixed for everyone | Free for the owner |
|---|---|
| Columns and names of the shared files (Section 4) | Names and layout inside the owner's own scripts |
| Libraries (Section 2.3) | Functions used from these libraries |
| kNN and random forest on the three inputs (Section 6) | D: k, settings of the random forest, limit of the variance filter, number of features kept, variance kept by PCA (80–90%) |
| K = 11 for k-means and AHC (Section 7) | AK: other values of K, as an extra |
| Data rules (Section 2.1) | Chart types, colors and order of the work |
 
---
 
## 3. Owners and files
 
| Member | Files owned |
|---|---|
| **VK** | `AGENTS.md`, `.gitignore`, `docs/`, `src/load_data.py`, `src/features.py`, `src/draw_landmarks.py` |
| **D** | `src/classification.py` |
| **AK** | `src/pca.py`, `src/clustering.py` |
| **L** | `src/data_analysis.py` |
| **H** | `src/error_analysis.py`, pipeline figure |
| **K** | Report (Overleaf) |
 
VK and L share the slides. Files in `figures/` belong to the member whose code creates them.
 
---
 
## 4. Shared files and their format
 
Three things pass between members. Only the team lead (VK) can change their format.
 
| Shared item | From | Used by |
|---|---|---|
| Feature table | VK | D, AK, L |
| Prediction files | D | H |
| Result form (Section 11) | Everyone except K | K, VK, L, H |
 
### 4.1 Feature table
 
- `data/features_dev.csv`: P1–P5, 1,636 rows.
- `data/features_test.csv`: P6–P7. **Used only by D, only for the final test.**
 
One row for each drawing. The first five columns are always the same, with the names used in the raw JSON:
 
| Column | Meaning |
|---|---|
| `id` | Drawing ID, for example `P3_r1_0148` |
| `person` | `P1` to `P7` |
| `round` | Drawing round |
| `device_pair` | Device used |
| `label` | Correct symbol. The text is kept exactly as in the JSON |
| all other columns | Features, numbers only. The list is in `project-direction.md`, Section 4 |
 
**Every column after the first five is a feature.** Code must select the features by this rule, not by name. A simple version of the table is shared first. The final version replaces it with the same first five columns but different features, so the same code runs again without changes.
 
### 4.2 Prediction files
 
- `data/predictions_dev.csv`: predictions of the leave-one-person-out folds.
- `data/predictions_test.csv`: predictions of the final test.
 
| Column | Meaning |
|---|---|
| `id`, `person`, `label` | Same as in the feature table |
| `model` | `knn` or `random_forest` |
| `predicted` | Symbol given by the model |
 
Each file holds one chosen setup for each model. `predictions_dev.csv` therefore has 1,636 × 2 = 3,272 rows.
 
### 4.3 Raw drawings
 
`load_drawings(folder, people)` in `src/load_data.py` returns the cleaned drawings and the list of removed ones. Useful fields of one drawing:
 
- `id`, `label`, `person`, `round`, `device_pair`
- `canvas`: width and height
- `strokes`: list of strokes. Each stroke has `points`, a list of `[x, y, t]`
 
---
 
## 5. VK: repository, features, slides (second half)
 
**Goal:** keep one shared, safe repository, and turn each cleaned drawing into one row of numbers that describes its structure.
 
### Tasks
 
1. **Repository.** Set up the shared repository and keep it safe, working and up to date:
   - **Structure:** `src/` for code, `docs/` for documents, `figures/` for public charts, `data/` for private files.
   - **Privacy:** `.gitignore` blocks `data/`, Python cache files and virtual environments. It is in place before any other file is added.
   - **Protection:** `main` is protected. Changes enter only through a pull request.
   - **Shared loader:** `src/load_data.py` is the only way to read the drawings, so all members work on the same cleaned data.
   - **Documents:** `project-direction.md` and this guide are updated when a decision changes, and all members are told.
   - **Review:** each pull request is checked before it is merged. It changes only the files of its owner, contains no private data, runs without errors and passes the "Done when" list of its part.
   - **Final version:** all scripts on `main` run in order and give the numbers used in the report and slides.
2. **Simple feature table.** A few easy features, such as number of strokes, total length and width/height ratio. Save both files of Section 4.1.
3. **Landmark cleaning:** normalize the size, snap almost-touching strokes, smooth before finding corners, ignore landmarks inside switch dots. The thresholds are in `project-direction.md`, Section 3.3.
4. **Landmark features.** Endpoints, junctions, corners, dots, and ratios derived from them. `src/draw_landmarks.py` draws them for a check by eye.
5. **Final feature table**, in the same format. After it is shared, the features no longer change.
6. **Slides, second half:** features, methods, results, discussion, conclusion.
 
### Watch out for
 
- Choose all thresholds and the feature list on P1–P5 only.
- Set distance thresholds as a fraction of the drawing size, not in pixels. Drawing sizes vary a lot.
- Do not delete short strokes. The dots of a switch are often strokes of length 0.
- Snapping and smoothing must not destroy those dots or small parts such as arrowheads.
- Avoid division by zero in ratios. The table must have no empty or infinite values.
- Landmark detection is not in the lecture slides. Present it as the team's own feature definition.
 
### Done when
 
- [ ] No file from `data/` appears in the repository or in its history.
- [ ] `main` is protected, and all scripts on it run without errors.
- [ ] `python src/load_data.py data` prints `kept: 1636 | removed: 14`.
- [ ] `features_dev.csv` has 1,636 rows, unique `id` values, only P1–P5 and no empty values.
- [ ] `features_test.csv` has only P6–P7 and the same columns in the same order.
- [ ] Each feature has a one-line definition in the result form, and the form is in the shared Google Docs file.
 
---
 
## 6. D: evaluation, feature selection, classification
 
**Goal:** compare kNN and random forest fairly, choose the settings on P1–P5, then test once on P6–P7.
 
**Lectures:** `4 - Classification.pdf` (cross-validation p. 14, kNN p. 17 and 19, confusion matrix p. 53), `5 - Ensemble Models.pdf` (random forest p. 8 and 12, decision tree p. 9, 10 and 15), `2 - Feature Selection.pdf` (variance p. 16, random forest importance p. 29).
 
### Tasks
 
1. **Evaluation code.** Leave-one-person-out with 5 folds, grouped by `person`. In scikit-learn: `LeaveOneGroupOut`.
2. **Three inputs to compare**, all fitted inside each training fold:
 
   | Input | Steps, in this order |
   |---|---|
   | A. All features | standardize |
   | B. Selected features | variance filter → standardize → keep the most important features (random forest importance) |
   | C. PCA | standardize → PCA keeping 80–90% of the variance |
 
3. **Two models** on each input: kNN and random forest. This gives 6 results.
4. **Tuning on P1–P5.** Try a short list of values: k for kNN (the lecture mentions 1, 3, 5, 10), number of trees and number of features per split for random forest, number of features kept for input B. Keep the values with the best mean accuracy over the 5 folds. Write down all values tried.
5. **Results on P1–P5.** For each of the 6 cases: accuracy of each fold, mean and standard deviation. For the best setup of each model: confusion matrix.
6. **Save `data/predictions_dev.csv`** for the best setup of each model.
7. **Final test, once.** After all settings are fixed, fit the best setup of each model on all of P1–P5 and predict P6–P7. Save `data/predictions_test.csv`, accuracy and confusion matrix.
8. **Running time.** Measure training time and prediction time of both models on the same computer. Write down the computer used.
 
### Watch out for
 
- **Variance filter before standardization.** After standardization every feature has variance 1, so the filter would do nothing. Use it only to remove features that are almost constant.
- Use a scikit-learn `Pipeline`, so that every step is fitted on the training people only. Never call `fit` on the full table before the folds.
- Do not wait for the PCA work of AK. PCA inside the folds is one step of the pipeline. AK studies and explains PCA separately.
- The settings are chosen on the same folds that give the P1–P5 score, so that score can be slightly too high. The final test is the fair score. Say this in the result form.
- **After the final test, nothing may change**, even if the result is lower than expected. A lower score on new people is a normal result to discuss.
- Confusion matrix: rows are the correct symbols, columns are the predicted symbols, as in the lecture.
- kNN has almost no training time but is slower at prediction (lecture 4, p. 19). Check whether the measured times agree.
- The decision tree is explained as the building block of random forest. It is not a third model to compare.
 
### Done when
 
- [ ] Each fold validates on exactly one person, and that person is not in the training part.
- [ ] `predictions_dev.csv` has 3,272 rows, and each `id` appears once for each model.
- [ ] The accuracy computed again from `predictions_dev.csv` over all rows matches the total of the confusion matrix of that model.
- [ ] Running the script twice gives the same accuracy.
- [ ] The final test was run once, after the settings were written down.
- [ ] Charts are in `figures/`, and the result form is in the shared Google Docs file.
 
---
 
## 7. AK: PCA and clustering
 
**Goal:** explain the structure of the features with PCA. Then, as an optional part, check whether the symbols form natural groups.
 
**Lectures:** `2 - Statistics and PCA.pdf` (covariance p. 9 and 12, PCA objective p. 24, steps p. 27, number of eigenvectors p. 29), `3 - Clustering.pdf` (AHC p. 14 and 17, k-means p. 27, 28, 33 and 34, scores p. 44 and 49).
 
**Data:** `data/features_dev.csv` only.
 
### Part 1: PCA (required)
 
1. Standardize the features on P1–P5, then apply PCA. For this descriptive study, all of P1–P5 is used together. The result is not used to train the models.
2. Follow the five steps of the lecture: center the data, covariance matrix, eigenvectors, choose the components, project. scikit-learn may be used, but each step must be explained.
3. Plot the variance explained by each component and the cumulative variance. Mark the number of components needed for 80% and for 90%.
4. Plot the drawings on the first two components, with one color for each symbol.
5. For the first two components, list the features with the largest weights and explain what they describe.
 
### Part 2: clustering (optional)
 
It is included in the project only if it is finished in time. No other member waits for it.
 
1. Use the standardized features of P1–P5. **Do not give the labels to the algorithms.**
2. k-means with K = 11, the number of symbols. Run it with many random starts (`n_init=10` or more), as the result depends on the initialization.
3. AHC with complete linkage and Euclidean distance, cut at 11 clusters.
   Other values of K are an optional extra. Compare them with Davies-Bouldin, not with Accuracy.
4. Score both methods with Davies-Bouldin, Accuracy and NMI in one table.
5. Say which symbols are grouped well and which are mixed.
 
### Watch out for
 
- Without standardization, features with large values would dominate PCA and the distances.
- Davies-Bouldin: lower is better. Accuracy and NMI: higher is better.
- **Clustering Accuracy is not classification accuracy.** Cluster numbers have no meaning, so `accuracy_score` gives a wrong result. Use the lecture formula (p. 49): for each cluster, count its most frequent symbol, add these counts, divide by the number of drawings.
- Accuracy usually rises when K rises, because small clusters are purer. Compare k-means and AHC only at the same K.
- **NMI:** the lecture divides by a square root. In scikit-learn, use `normalized_mutual_info_score(..., average_method="geometric")`. The default setting uses another formula.
- On the 2D plot, overlapping symbols do not prove that classification is impossible. Only two components are shown.
 
### Done when
 
- [ ] The explained variance of all components adds up to 100%.
- [ ] The number of components for 80% and 90% is written in the result form.
- [ ] If clustering is done: with K = 11, every drawing belongs to one of 11 clusters, and labels are used only in the scores.
- [ ] Charts are in `figures/`, and the result form is in the shared Google Docs file.
 
---
 
## 8. L: data analysis, slides (first half)
 
**Goal:** describe the dataset with simple numbers and clear charts.
 
**Lectures:** `2 - Statistics and PCA.pdf` (questions about the data p. 5 and 6, mean and variance p. 8, correlation p. 16), `2 - Data Preparation and Analysis.pdf`.
 
### Tasks
 
1. **Number of drawings** (from `src/load_data.py`, no feature table needed):
   - for each symbol, each person and each device pair;
   - before and after cleaning, with the reasons for removal.
 
   For P6–P7, count the drawings only. Do nothing else with them.
2. **Drawing statistics on P1–P5:** strokes per drawing and points per drawing. Give the mean, standard deviation, minimum and maximum for each symbol.
3. **Feature statistics on P1–P5** (from `data/features_dev.csv`): mean and standard deviation of each feature. List the features that are almost constant and the pairs that are strongly correlated.
4. **Short comments.** One or two sentences for each table or chart. Example questions: Is the number of drawings balanced between symbols? Which symbols need the most strokes?
5. **Slides, first half:** template, introduction, project process, data analysis.
 
### Watch out for
 
- Do not remove features or drawings. Only report what is found. D selects features inside the folds.
- Do not standardize before computing the mean and standard deviation. After standardization they are always 0 and 1.
- Use bar charts for counts. Avoid 3D charts and pie charts with 11 parts.
- Slides use short bullet points and large text. The whole talk is 10 minutes, so the first half is about 5 minutes.
- Use only facts from `project-direction.md`, this guide or the result forms.
 
### Done when
 
- [ ] The P1–P5 counts add up to 1,636 in every table.
- [ ] Each table and chart has a short comment.
- [ ] Charts are in `figures/`, and the result form is in the shared Google Docs file.
- [ ] The first half of the slides can be presented without reading long text.
 
---
 
## 9. H: figures, error analysis, Q&A sheet
 
**Goal:** show how the project works and where the models make mistakes.
 
### Tasks
 
1. **Pipeline figure:** drawings → cleaning → landmark features → feature selection or PCA → kNN and random forest → evaluation. Mark clearly that P1–P5 are used for development and P6–P7 only for the final test. Save it as `figures/pipeline.pdf` or a 300 dpi PNG.
2. **Error analysis on P1–P5**, from `data/predictions_dev.csv`:
   - keep the rows where `predicted` is different from `label`;
   - count the errors for each pair (correct symbol, predicted symbol);
   - list the 5 most frequent pairs for each model;
   - list the number of errors for each person.
3. **Pictures of errors.** For the most frequent pairs, draw 2 or 3 wrongly classified drawings from their strokes. Above each picture write: ID, correct symbol, predicted symbol. Save them in `data/error_pictures/`, never in `figures/`.
4. **Comment on each pair.** One sentence on the visible reason, for example a missing gap or an open circle. If no reason is visible, say so.
5. **Final test errors.** Repeat tasks 2 to 4 with `data/predictions_test.csv` when it exists. The result is only described. Nothing in the models changes.
6. **Q&A sheet.** Collect the questions and answers of all result forms on one page, grouped by topic, with the owner of each answer.
 
### Watch out for
 
- In the drawings, y grows downward. Use `ax.invert_yaxis()` and `ax.set_aspect("equal")`, or the symbol appears upside down or stretched.
- Draw each stroke separately. Do not connect the end of one stroke to the start of the next.
- A stroke of length 0 is a dot. A line plot does not show it, so draw it with a marker.
- Find each drawing by its `id`. Do not rely on row order.
- Do not train any model. All predictions come from the files of D.
 
### Done when
 
- [ ] For each model, the number of errors matches the accuracy: errors = drawings × (1 − accuracy), with the accuracy computed over all rows of the file.
- [ ] The pictures look like normal circuit symbols, and the dots are visible.
- [ ] `git status` shows no picture of a drawing.
- [ ] The result form is in the shared Google Docs file, and the Q&A sheet is shared with the team.
 
---
 
## 10. K: report
 
**Goal:** one complete and consistent report in English, written in LaTeX on Overleaf, with at least 6 pages.
 
### Structure
 
| Chapter | Content | Source |
|---|---|---|
| 1. Introduction | Context, motivation, definition of key terms, similar works, at least 3 measurable objectives, contribution of each member, structure of the report | `project-direction.md`, this guide |
| 2. Proposed method | Problem, input and output, pipeline figure, cleaning, landmark features | VK, H |
| 3. Methodology | Theory of PCA, feature selection, kNN, decision tree and random forest, clustering if included | Lectures, D, AK |
| 4. Experiments and results | Data statistics, protocol, settings tried, comparison tables, confusion matrices, final test, running time, error analysis, discussion | L, D, AK, H |
| 5. Conclusion and perspectives | What was achieved, difficulties, future work | All result forms |
| References | Books, journals and published articles | — |
 
If the lecturer gives a template, the template wins.
 
### Tasks
 
1. Create the outline with all chapters. Write `[MISSING: owner]` where a result is not available.
2. Write Chapters 1 to 3 first. They do not depend on the results.
3. Fill Chapter 4 from the result forms. Keep the numbers exactly as given.
4. Write the discussion and the conclusion from the real results.
5. Ask each member to check the part about their own work.
6. Check the captions, spelling and grammar of the whole report with a tool such as Grammarly. Correct the language only, never a number.
 
### Writing rules
 
- Write paragraphs, not bullet lists. Use "we" or the passive voice, never "I".
- Simple, neutral and precise sentences. No words such as "the best", "amazing" or "perfect".
- Present tense for general facts, past tense for what was done and found, future tense for future work.
- Write an acronym in full the first time: "Principal Component Analysis (PCA)".
- Figure caption below the figure. Table caption above the table. Both end with a period.
- Mention every figure and table in the text.
- No source code. No screenshots. No real names for P1–P7.
- Use the names and formulas of the lectures.
- A website is not a reference. Use BibTeX and one consistent format.
 
### Watch out for
 
- **AI assistants often invent references.** Check that each article or book really exists, with the same title, authors and year, before adding it.
- AI assistants also invent numbers and conclusions. Compare every number with the result form.
- Do not copy text from the Internet, the lectures or another report. Rewrite the idea and cite the source.
- Landmark features are not in the lectures. Write "our feature definition".
- Leave-one-person-out is k-fold cross-validation in which each fold is one person. Explain it this way.
- Report the score on P1–P5 and the score on P6–P7 separately. Never average them.
- If clustering is not included, remove it from every chapter.
 
### Done when
 
- [ ] The report has at least 6 pages, and no `[MISSING: ...]` remains.
- [ ] Every number matches a result form.
- [ ] The report covers: introduction, motivation and contribution; project process; data analysis with statistics; experiments with protocol and running time; evaluation, comparison and perspectives.
- [ ] Each member has checked the part about their own work.
- [ ] Captions, spelling and grammar are checked.
 
---
 
## 11. Result form
 
Everyone except K writes one form, in English, about half a page. It is written while working, then added to the shared Google Docs file so that everyone can read it. K uses it for the report, VK and L for the slides, and H for the Q&A sheet.
 
```
Member:
Part:
 
1. What was done
2. How it was done (method, settings, data used)
3. Results (tables or figures, with file names)
4. One or two observations
5. Problems or limits
6. Two possible Q&A questions, with answers
```
 
Write only what was really done. If a task is not finished, say so.
