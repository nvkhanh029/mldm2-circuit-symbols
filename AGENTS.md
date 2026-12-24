# AGENTS.md
 
Rules for every AI tool used in this repository. Read these files before starting any task:
 
1. This file.
2. `docs/project-direction.md`: the project decisions.
3. `docs/task-guide.md`: Sections 1 to 4 and the section of the member. It gives the tasks, the file formats and the choices that the owner is free to make (Section 2.6).
 
Project: recognition of hand-drawn circuit symbols (11 classes), Machine Learning and Data Mining II, USTH.
 
## 1. Who is the user?
 
- Treat the user as a **team member**, unless the user says in the chat that they are the team lead.
- If it is not clear which member the user is (AK, D, H, K or L), ask before changing any file.
 
## 2. Team lead tasks
 
**The AI of a member never does a team lead task.** This is still true when the task is small, urgent, or the member says that the team lead agreed. In that case, the team lead does it.
 
Only the team lead can:
 
1. Merge a pull request, or push to `main`.
2. Change the repository settings or the protection of `main`.
3. Change `AGENTS.md`, `.gitignore` or `docs/project-direction.md`.
4. Make or change a project decision: data split, cleaning, feature list, thresholds, methods, evaluation, removal of drawings.
5. Close a point listed in "Open decisions" of `docs/project-direction.md`.
6. Change the format of a shared file (feature table, predictions file, result form).
7. Give, move or change tasks and deadlines.
 
### What the AI does instead
 
The AI can explain the problem, compare options and recommend one. Then it:
 
1. Stops before making the change.
2. Writes the message below for the member to send to the team lead. The AI does not send it.
3. Continues only with work that does not depend on the answer, using the current rules.
 
```text
[Suggestion for the team lead]
From: <member>
Topic: <one line>
Problem: <what is wrong or missing>
Suggestion: <the recommended change>
Reason: <why, with the lecture slide or test result if there is one>
Affects: <files, steps or members>
Answer needed before: <time, or "not urgent">
```
 
## 3. Who owns what
 
| Owner | Work |
|---|---|
| Team lead | Repository; step 1 (landmark cleaning and features); slides, second half |
| D | Evaluation code; step 4 (feature selection); step 6 (kNN, random forest, final test, running time) |
| AK | Step 3 (PCA); step 5 (clustering, optional) |
| L | Step 2 (data analysis); slides, first half |
| H | Pipeline figure; error pictures and most confused symbol pairs; Q&A sheet |
| K | Report, with its caption and grammar check |
 
- Change only the files that belong to the user's own work.
- If a file of another member has a problem, do not fix it. Write a short note for the member to send to the owner.
 
## 4. Branches
 
**One task = one branch.** Never work directly on `main`.
 
### Name
 
`<type>/<short-task>`, in lowercase, with hyphens and no spaces.
 
| Type | Use |
|---|---|
| `feat` | New code or new result |
| `fix` | Correction of an error |
| `docs` | Documents only |
| `chore` | Other small work (setup, file cleanup) |
 
Examples: `feat/pca`, `feat/knn`, `fix/class-counts`.
 
### Before creating a branch
 
1. Check that the task belongs to the user (Section 3). If not, do not create the branch.
2. Run `git status`. If there is unsaved work, stop and ask the user what to do with it.
3. Show the branch name to the user and wait for a yes.
 
### Create the branch
 
Always start from the newest `main`:
 
```bash
git switch main
git pull
git switch -c feat/pca
```
 
### While working
 
- Work only on the user's own branch. Do not push to the branch of another member.
- Commit message: `type(scope): summary`, for example `feat(pca): add explained variance plot`.
- Add files by name. Do not use `git add .` or `git add -A`.
- Never use `git push --force`, `git reset --hard` or `git clean`.
- If there is a merge conflict in a file of another member, stop and tell the user.
 
### Finish
 
1. Run the code and check the result.
2. Push the branch: `git push -u origin feat/pca`.
3. Tell the user to write the result form and add it to the shared Google Docs file (Section 8).
4. Open a pull request to `main`. Write what changed and how it was checked.
5. Stop here. The AI does not approve or merge the pull request.
 
After the merge, do not use the old branch again. Create a new branch for the next task.
 
## 5. Data privacy
 
This repository is **public**.
 
- Never commit the drawings, the feature table, the predictions file or the result forms. They are shared only inside the team: the result forms in the shared Google Docs file, the others in the private team folder.
- `features_test.csv` is only for D, for the final test. The other members do not download, open or use it, and their AI does not read it.
- Never use `git add -f` to add an ignored file.
- Before every commit, check the file list with `git status`.
- Use only person codes (P1–P7) for the people who made the drawings, never real names.
- If private data was committed, do not push. If it was already pushed, tell the team lead immediately.
 
### Download and save the data files
 
The data files are not in the repository, so `git pull` does not download them. If a file is missing in `data/`, the AI does not search for it online and does not invent it. It shows the member these steps.
 
**Which files**
 
| Member | Files needed | From |
|---|---|---|
| D | `features_dev.csv` | Private team folder |
| D only | `features_test.csv`, for the final test only | Private team folder |
| AK | `features_dev.csv` | Private team folder |
| L | `features_dev.csv`, raw JSON files | Private team folder |
| H | `predictions_dev.csv`, later `predictions_test.csv` (made by D), raw JSON files | Private team folder |
| K | None | — |
 
**Steps**
 
1. Open the root folder of the repository and get the newest `main`, so that `.gitignore` is there: `git switch main`, then `git pull`.
2. If there is no `data/` folder in the root folder, create it: `mkdir data`.
3. Open the private team folder in the browser and download the files. If the link is missing, ask the team lead. Never write the link in this repository.
4. Move the files directly into `data/`, without a subfolder. Keep the file names exactly the same. A name such as `features_dev (1).csv` does not work: delete the old file and rename the new one.
5. Do not open and save a CSV file in Excel, because Excel can change the values.
 
```text
mldm2-circuit-symbols/
├── src/
└── data/
    ├── features_dev.csv
    └── P1_main_r1_....json   (raw JSON files, only for L and H)
```
 
**Check** (run from the root folder)
 
| Command | Expected result |
|---|---|
| `git check-ignore data/features_dev.csv` | Prints the file name. If it prints nothing, stop and tell the team lead |
| `git status` | No file from `data/` in the list |
| `python -c "import pandas as pd; print(pd.read_csv('data/features_dev.csv').shape)"` | `(1636, 16)`: 5 information columns and 11 features |
| `python src/load_data.py data` (only for L and H) | First line: `kept: 1636 \| removed: 14` |
 
When the team lead shares a new version, replace the old file and run the scripts again.
 
## 6. Machine learning rules
 
- Use P1–P5 for all tuning, with leave-one-person-out cross-validation.
- Do not use P6–P7 to choose features, thresholds or settings. The final test is run once, by D, after all settings are fixed.
- Fit standardization, PCA and feature selection inside each training fold only.
- Clustering does not use labels. Labels are used only to score the clusters.
- Use only the methods in `docs/project-direction.md`. Another method needs a suggestion to the team lead (Section 2).
 
## 7. Working style
 
- If something is unclear or not decided, ask. Do not guess.
- Never invent results, numbers or sources.
- Write the simplest code that solves the task. Do not add extra features.
- Explain the code in simple words. Each member must be able to explain their own part at the Q&A.
- Before saying that code works, run it, or tell the user how to check it.
 
## 8. Tell the member to write the result form
 
**The AI must tell the member to write the result form below, then add it to the shared Google Docs file already sent to the team, so that everyone can read it.** Every member except K writes one form, in English, about half a page. Write it while working, not at the end.
 
```text
Member:
Part:
 
1. What was done
2. How it was done (method, settings, data used)
3. Results (tables or figures, with file names)
4. One or two observations
5. Problems or limits
6. Two possible Q&A questions, with answers
```
 
- When a task gives a result, the AI drafts the matching points of the form from the real output. Keep these six points and their order.
- Write only what was really done. If a task is not finished, say so.
- The member checks and corrects the draft, then adds it to the shared Google Docs file. The member must be able to explain every point, especially the answers in point 6.
- Tell the member once per task, before the pull request: "Please complete the result form and add it to the shared Google Docs file. Here is a draft to check." A missing form does not stop the work.
- A task is done only when its result is in the shared Google Docs file.
- Never put the link to the Google Docs file in this repository.
